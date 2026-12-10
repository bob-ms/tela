#include "models/common/image_resize.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace h3::media {
namespace {

constexpr int k_channels = 3;

std::size_t elements(ImageSize size) {
  if (size.h <= 0 || size.w <= 0) throw std::runtime_error("resize: invalid image dimensions");
  return std::size_t(size.h) * size.w * k_channels;
}

void validate(RgbView input, ImageSize size) {
  if (input.pixels.size() != elements(input.size)) throw std::runtime_error("resize: expected packed RGB pixels");
  elements(size);
}

std::size_t offset(ImageSize size, int y, int x) { return (std::size_t(y) * size.w + x) * k_channels; }

std::pair<int, int> area_bin(int i, int in, int out) {
  return {int(std::int64_t(i) * in / out), int((std::int64_t(i + 1) * in + out - 1) / out)};
}

struct Sample {
  int lo, hi;
  float weight;
};

Sample bilinear_sample(int i, int in, int out) {
  const float p = std::max(0.f, (float(in) / out) * (float(i) + .5f) - .5f);
  const int lo = std::min(int(p), in - 1);
  return {lo, std::min(lo + 1, in - 1), p - lo};
}

}

ImageSize cap_long_side(ImageSize size, int max_px) {
  elements(size);
  if (max_px < 0) throw std::runtime_error("resize: negative pixel cap");
  const int longest = std::max(size.h, size.w);
  if (max_px == 0 || longest <= max_px) return size;
  const double scale = double(max_px) / longest;
  return {int(std::nearbyint(size.h * scale)), int(std::nearbyint(size.w * scale))};
}

std::vector<float> resize_area(RgbView input, ImageSize size) {
  validate(input, size);
  if (size.h > input.size.h || size.w > input.size.w) throw std::runtime_error("resize: area expects downscaling");
  std::vector<float> out(elements(size));
  for (int y = 0; y < size.h; ++y) {
    const auto [y0, y1] = area_bin(y, input.size.h, size.h);
    for (int x = 0; x < size.w; ++x) {
      const auto [x0, x1] = area_bin(x, input.size.w, size.w);
      auto* dst = out.data() + offset(size, y, x);
      for (int yy = y0; yy < y1; ++yy) {
        for (int xx = x0; xx < x1; ++xx) {
          const auto* src = input.pixels.data() + offset(input.size, yy, xx);
          for (int c = 0; c < k_channels; ++c) dst[c] += src[c];
        }
      }
      for (int c = 0; c < k_channels; ++c) dst[c] /= float(y1 - y0) * float(x1 - x0);
    }
  }
  return out;
}

std::vector<float> resize_bilinear(RgbView input, ImageSize size) {
  validate(input, size);
  std::vector<float> out(elements(size));
  for (int y = 0; y < size.h; ++y) {
    const auto [y0, y1, wy] = bilinear_sample(y, input.size.h, size.h);
    for (int x = 0; x < size.w; ++x) {
      const auto [x0, x1, wx] = bilinear_sample(x, input.size.w, size.w);
      const auto* top = input.pixels.data() + offset(input.size, y0, x0);
      const auto* bot = input.pixels.data() + offset(input.size, y1, x0);
      const int dx = (x1 - x0) * k_channels;
      auto* dst = out.data() + offset(size, y, x);
      for (int c = 0; c < k_channels; ++c)
        dst[c] = (1.f - wy) * ((1.f - wx) * top[c] + wx * top[c + dx]) + wy * ((1.f - wx) * bot[c] + wx * bot[c + dx]);
    }
  }
  return out;
}

}
