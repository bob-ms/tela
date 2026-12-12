#include "models/krea/regional.h"

#include "models/common/fit.h"
#include "models/common/image_resize.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tela::models::krea::regional {
namespace {

std::size_t rgb_size(Canvas canvas) {
  if (canvas.width <= 0 || canvas.height <= 0 ||
      std::size_t(canvas.width) > std::numeric_limits<std::size_t>::max() / vae::k_rgb_channels / canvas.height) {
    throw std::runtime_error("Krea regional: invalid RGB dimensions");
  }
  return std::size_t(canvas.width) * canvas.height * vae::k_rgb_channels;
}

template <class T>
std::vector<T> slice(std::span<const T> rgb, Canvas source, engine::PixelBox rect) {
  if (rgb.size() != rgb_size(source)) throw std::runtime_error("Krea regional: expected packed RGB pixels");
  if (rect.x < 0 || rect.y < 0 || rect.w <= 0 || rect.h <= 0 ||
      rect.x > source.width - rect.w || rect.y > source.height - rect.h) {
    throw std::runtime_error("Krea: crop outside RGB canvas");
  }
  const auto stride = std::size_t(source.width) * vae::k_rgb_channels;
  const auto row = std::size_t(rect.w) * vae::k_rgb_channels;
  std::vector<T> out(rgb_size({rect.w, rect.h}));
  for (int y = 0; y < rect.h; ++y) {
    const auto begin = rgb.begin() + std::size_t(y + rect.y) * stride + std::size_t(rect.x) * vae::k_rgb_channels;
    std::copy_n(begin, row, out.begin() + std::size_t(y) * row);
  }
  return out;
}

int scaled_side(int side, double scale, int minimum) {
  const double rounded = std::nearbyint(side * scale);
  if (rounded > std::numeric_limits<int>::max()) throw std::runtime_error("Krea regional: cover dimensions overflow");
  return std::max(minimum, int(rounded));
}

}

std::vector<float> cover(std::span<const float> rgb, Canvas source, Canvas canvas) {
  if (rgb.size() != rgb_size(source)) throw std::runtime_error("Krea regional: expected packed RGB pixels");
  (void)rgb_size(canvas);
  const double scale = std::max(double(canvas.width) / source.width, double(canvas.height) / source.height);
  const Canvas scaled{scaled_side(source.width, scale, canvas.width), scaled_side(source.height, scale, canvas.height)};
  const auto resized = media::resize_bilinear({rgb, {source.height, source.width}}, {scaled.height, scaled.width});
  return slice(std::span<const float>(resized), scaled,
               {(scaled.width - canvas.width) / 2, (scaled.height - canvas.height) / 2, canvas.width, canvas.height});
}

std::vector<std::uint8_t> crop(std::span<const std::uint8_t> rgb, Canvas canvas, int side_px) {
  if (side_px < 0 || 2 * std::int64_t(side_px) >= canvas.width) throw std::runtime_error("Krea regional: invalid crop");
  return crop(rgb, canvas, {side_px, 0, canvas.width - 2 * side_px, canvas.height});
}

std::vector<std::uint8_t> crop(std::span<const std::uint8_t> rgb, Canvas canvas, engine::PixelBox rect) {
  return slice(rgb, canvas, rect);
}

std::vector<float> crop(std::span<const float> rgb, Canvas canvas, engine::PixelBox rect) {
  return slice(rgb, canvas, rect);
}

}
