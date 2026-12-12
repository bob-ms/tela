#include "models/krea/face.h"

#include "models/common/fit.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tela::models::krea::face {
namespace {

using media::ImageSize;
constexpr int k_crop_multiple = 16;

int crop_edge(double edge, int limit) { return int(std::clamp(edge, 0., double(limit))); }

int snap_side(double size) {
  if (!(size >= k_crop_multiple) || size > std::numeric_limits<int>::max())
    throw std::runtime_error("Krea face: crop or upscale has invalid dimensions");
  return int(size) / k_crop_multiple * k_crop_multiple;
}

}

Geometry geometry(Detection box, ImageSize frame, int target, double max_mp) {
  const auto [x0, y0, x1, y1] = box;
  if (frame.w <= 0 || frame.h <= 0 ||
      !std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) || !std::isfinite(y1) ||
      !(x1 > x0) || !(y1 > y0)) {
    throw std::runtime_error("Krea face: invalid detection, canvas or upscale limit");
  }
  const double fw = x1 - x0, fh = y1 - y0;
  const int x = crop_edge(x0 - .60 * fw, frame.w), y = crop_edge(y0 - .50 * fh, frame.h);
  const int w = snap_side(crop_edge(x1 + .60 * fw, frame.w) - x);
  const int h = snap_side(crop_edge(y1 + .30 * fh, frame.h) - y);
  const engine::PixelBox crop{x, y, w, h};
  return {crop, upscale(crop, target, max_mp)};
}

ImageSize upscale(engine::PixelBox crop, int target, double max_mp) {
  const auto [x, y, w, h] = crop;
  if (w <= 0 || h <= 0 || target <= 0 || !std::isfinite(max_mp) || max_mp <= 0)
    throw std::runtime_error("Krea face: invalid crop or upscale limit");
  const double scale = std::min(std::max(1., double(target) / std::min(w, h)),
                                std::sqrt(max_mp * 1.e6 / (double(w) * h)));
  return {snap_side(h * scale), snap_side(w * scale)};
}

std::vector<Pass> plan(std::span<const engine::Character> characters) {
  std::vector<Pass> passes;
  passes.reserve(characters.size());
  for (std::size_t slot = 0; slot < characters.size(); ++slot) {
    const auto& character = characters[slot];
    if (!(character.denoise >= 0. && character.denoise <= 1.))
      throw std::runtime_error("Krea face: denoise must be between zero and one");
    if (character.denoise != 0.) passes.push_back({slot, character.ref, k_seed + slot, character.denoise});
  }
  return passes;
}

void paste(std::span<float> composite, ImageSize frame, media::RgbView matched, engine::PixelBox crop,
           std::span<const float> mask) {
  const auto [x, y, w, h] = crop;
  constexpr int channels = vae::k_rgb_channels;
  if (composite.size() != media::rgb_elements(frame) || matched.pixels.size() != media::rgb_elements(matched.size) ||
      matched.size != ImageSize{h, w} || x < 0 || y < 0 || x > frame.w - w || y > frame.h - h ||
      mask.size() != matched.pixels.size() / channels) {
    throw std::runtime_error("Krea face: invalid crop, composite or mask dimensions");
  }
  for (int row = 0; row < h; ++row) {
    const auto frame_start = (std::size_t(y + row) * frame.w + x) * channels;
    for (int col = 0; col < w; ++col) {
      const auto pixel = std::size_t(row) * w + col;
      const float alpha = mask[pixel], inverse = 1.f - alpha;
      auto* dest = composite.data() + frame_start + std::size_t(col) * channels;
      const auto* src = matched.pixels.data() + pixel * channels;
      for (int c = 0; c < channels; ++c) dest[c] = alpha * src[c] + inverse * dest[c];
    }
  }
}

}
