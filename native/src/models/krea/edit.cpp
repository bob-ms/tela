#include "models/krea/edit.h"

#include "models/krea/config.h"
#include "models/krea/regional.h"
#include "models/wan_vae/image.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tela::models::krea::edit {
namespace {

using media::ImageSize;
constexpr int k_grid_px = Config::patch * wan_vae::ImageVae::spatial_ratio;
constexpr double k_crop_tolerance = .08;

ImageSize patch_grid(ImageSize size) {
  if (size.w <= 0 || size.h <= 0 || size.w % k_grid_px || size.h % k_grid_px)
    throw std::runtime_error("Krea edit: expected positive image dimensions on the patch grid");
  return {size.h / k_grid_px, size.w / k_grid_px};
}

int fitted_side(double pixels, int cap) {
  return std::clamp(int(pixels) / k_grid_px * k_grid_px, k_grid_px, cap);
}

void append_positions(std::vector<float>& positions, ImageSize size, float frame, float y_offset, float x_offset) {
  for (int y = 0; y < size.h; ++y) {
    for (int x = 0; x < size.w; ++x) {
      positions.push_back(frame);
      positions.push_back(float(y) + y_offset);
      positions.push_back(float(x) + x_offset);
    }
  }
}

}

Fitted fit(media::RgbView input, ImageSize target) {
  (void)patch_grid(target);
  const auto [h, w] = input.size;
  if (h <= 0 || w <= 0) throw std::runtime_error("Krea edit: invalid input image dimensions");
  const double height_scale = double(target.h) / h, width_scale = double(target.w) / w;
  const double inside = std::min(height_scale, width_scale);
  const bool near = h * inside >= target.h * (1. - k_crop_tolerance) &&
                    w * inside >= target.w * (1. - k_crop_tolerance);
  const ImageSize fitted = near ? target :
      ImageSize{fitted_side(h * inside, target.h), fitted_side(w * inside, target.w)};
  const double scale = near ? std::max(height_scale, width_scale) : inside;
  const int ch = int(std::clamp(std::nearbyint(fitted.h / scale), 1., double(h)));
  const int cw = int(std::clamp(std::nearbyint(fitted.w / scale), 1., double(w)));
  const engine::PixelBox rect{(w - cw) / 2, (h - ch) / 2, cw, ch};
  auto pixels = regional::crop(input.pixels, {w, h}, rect);
  if (fitted != ImageSize{ch, cw}) pixels = media::resize_bicubic_aa({pixels, {ch, cw}}, fitted);
  for (float& value : pixels) value = std::clamp(value, 0.f, 1.f);
  return {rect, fitted, std::move(pixels)};
}

Layout layout(ImageSize target, ImageSize source, ImageSize reference, int text_rows, bool reference_beside) {
  const auto t = patch_grid(target), a = patch_grid(source);
  const auto b = reference == ImageSize{} ? ImageSize{} : patch_grid(reference);
  if (text_rows < 0 || a.h > t.h || a.w > t.w || b.h > t.h || b.w > t.w)
    throw std::runtime_error("Krea edit: reference grids do not fit target");
  const std::int64_t a_end = text_rows + std::int64_t(a.h) * a.w;
  const std::int64_t b_end = a_end + std::int64_t(b.h) * b.w;
  const std::int64_t t_end = b_end + std::int64_t(t.h) * t.w;
  if (t_end > std::numeric_limits<int>::max()) throw std::runtime_error("Krea edit: too many sequence rows");
  Layout out{{0, text_rows}, {text_rows, int(a_end)}, {int(a_end), int(b_end)}, {int(b_end), int(t_end)}, {}};
  out.positions.reserve(std::size_t(t_end) * 3);
  out.positions.resize(std::size_t(text_rows) * 3);
  append_positions(out.positions, a, 1.f, (t.h - a.h) * .5f, (t.w - a.w) * .5f);
  append_positions(out.positions, b, 2.f, (t.h - b.h) * .5f, reference_beside ? float(t.w) : (t.w - b.w) * .5f);
  append_positions(out.positions, t, 0.f, 0.f, 0.f);
  return out;
}

}
