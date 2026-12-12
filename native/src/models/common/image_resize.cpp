#include "models/common/image_resize.h"

#include "models/common/fit.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace tela::media {
namespace {

constexpr int k_channels = vae::k_rgb_channels;

void validate(RgbView input, ImageSize size) {
  if (input.pixels.size() != rgb_elements(input.size)) throw std::runtime_error("resize: expected packed RGB pixels");
  (void)rgb_elements(size);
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

float keys_cubic(float x) {
  x = std::abs(x);
  constexpr float a = -.5f;
  if (x < 1.f) return std::fma(std::fma(a + 2.f, x, -(a + 3.f)) * x, x, 1.f);
  if (x < 2.f) return std::fma(std::fma(std::fma(a, x, -5.f * a), x, 8.f * a), x, -4.f * a);
  return 0.f;
}

struct CubicTaps {
  int start;
  std::vector<float> weights;
};

std::vector<CubicTaps> cubic_taps(int in, int out) {
  const float scale = float(in) / out;
  const float filter_scale = std::max(1.f, scale);
  const float support = 2.f * filter_scale;
  const float inverse = 1.f / filter_scale;
  const auto max_taps = std::int64_t(std::ceil(support)) * 2 + 1;
  std::vector<CubicTaps> taps;
  taps.reserve(out);
  for (int i = 0; i < out; ++i) {
    const float center = float((i + .5) * scale);
    const auto start = std::max(std::int64_t{0}, std::int64_t(center - support + .5));
    const auto end = std::min({std::int64_t(in), std::int64_t(center + support + .5), start + max_taps});
    if (start >= end) throw std::runtime_error("bicubic: empty filter support");
    auto& tap = taps.emplace_back(CubicTaps{int(start), {}});
    tap.weights.reserve(std::size_t(end - start));
    float sum = 0;
    for (auto j = start; j < end; ++j) {
      const float value = keys_cubic(float((float(j) - center + .5) * inverse));
      tap.weights.push_back(value);
      sum += value;
    }
    if (sum != 0) for (float& weight : tap.weights) weight /= sum;
  }
  return taps;
}

template <bool vertical>
std::vector<float> cubic_axis(RgbView input, ImageSize dst, const std::vector<CubicTaps>& taps) {
  const auto src = input.size;
  const std::size_t stride = vertical ? std::size_t(src.w) * k_channels : k_channels;
  std::vector<float> out(rgb_elements(dst));
  for (int y = 0; y < dst.h; ++y) {
    for (int x = 0; x < dst.w; ++x) {
      const auto& tap = taps[vertical ? y : x];
      const auto* src_pixel = input.pixels.data() + offset(src, vertical ? tap.start : y, vertical ? x : tap.start);
      auto* dst_pixel = out.data() + offset(dst, y, x);
      for (int c = 0; c < k_channels; ++c) {
        float value = src_pixel[c] * tap.weights.front();
        constexpr std::size_t k_vector_taps = 4;
        const auto vector_end = 1 + (tap.weights.size() - 1) / k_vector_taps * k_vector_taps;
        std::size_t i = 1;
        for (; i < vector_end; ++i) value += tap.weights[i] * src_pixel[i * stride + c];
        for (; i < tap.weights.size(); ++i) value = std::fma(tap.weights[i], src_pixel[i * stride + c], value);
        dst_pixel[c] = value;
      }
    }
  }
  return out;
}

}

std::size_t rgb_elements(ImageSize size) {
  if (size.h <= 0 || size.w <= 0 ||
      std::size_t(size.w) > std::numeric_limits<std::size_t>::max() / k_channels / size.h) {
    throw std::runtime_error("resize: invalid image dimensions");
  }
  return std::size_t(size.h) * size.w * k_channels;
}

std::vector<float> resize_bicubic_aa(RgbView input, ImageSize size) {
  validate(input, size);
  std::vector<float> columns;
  if (input.size.w != size.w) {
    const auto taps = cubic_taps(input.size.w, size.w);
    columns = cubic_axis<false>(input, {input.size.h, size.w}, taps);
    input = {columns, {input.size.h, size.w}};
  }
  if (input.size.h != size.h) return cubic_axis<true>(input, size, cubic_taps(input.size.h, size.h));
  if (!columns.empty()) return columns;
  return {input.pixels.begin(), input.pixels.end()};
}

ImageSize cap_long_side(ImageSize size, int max_px) {
  rgb_elements(size);
  if (max_px < 0) throw std::runtime_error("resize: negative pixel cap");
  const int longest = std::max(size.h, size.w);
  if (max_px == 0 || longest <= max_px) return size;
  const double scale = double(max_px) / longest;
  return {int(std::nearbyint(size.h * scale)), int(std::nearbyint(size.w * scale))};
}

std::vector<float> resize_area(RgbView input, ImageSize size) {
  validate(input, size);
  if (size.h > input.size.h || size.w > input.size.w) throw std::runtime_error("resize: area expects downscaling");
  std::vector<float> out(rgb_elements(size));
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
  return resize_bilinear(input.pixels, input.size, size, k_channels);
}

std::vector<float> resize_bilinear(std::span<const float> input, ImageSize source, ImageSize size, int channels) {
  auto elements = [channels](ImageSize shape) {
    if (shape.w <= 0 || shape.h <= 0 || channels <= 0 ||
        std::size_t(shape.w) > std::numeric_limits<std::size_t>::max() / channels / shape.h)
      throw std::runtime_error("bilinear: invalid feature map dimensions");
    return std::size_t(shape.w) * shape.h * channels;
  };
  if (input.size() != elements(source)) throw std::runtime_error("bilinear: unexpected feature map dimensions");
  std::vector<float> out(elements(size));
  for (int y = 0; y < size.h; ++y) {
    const auto [y0, y1, wy] = bilinear_sample(y, source.h, size.h);
    for (int x = 0; x < size.w; ++x) {
      const auto [x0, x1, wx] = bilinear_sample(x, source.w, size.w);
      const auto* top = input.data() + (std::size_t(y0) * source.w + x0) * channels;
      const auto* bot = input.data() + (std::size_t(y1) * source.w + x0) * channels;
      const auto dx = std::size_t(x1 - x0) * channels;
      auto* dst = out.data() + (std::size_t(y) * size.w + x) * channels;
      for (int c = 0; c < channels; ++c)
        dst[c] = (1.f - wy) * ((1.f - wx) * top[c] + wx * top[c + dx]) + wy * ((1.f - wx) * bot[c] + wx * bot[c + dx]);
    }
  }
  return out;
}

}
