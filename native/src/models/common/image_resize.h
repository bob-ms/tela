#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tela::media {

struct ImageSize {
  int h = 0, w = 0;
  bool operator==(const ImageSize&) const = default;
};

struct RgbView {
  std::span<const float> pixels;
  ImageSize size;
};

struct Rgb8View {
  std::span<const std::uint8_t> pixels;
  ImageSize size;
};

std::size_t rgb_elements(ImageSize size);
std::vector<std::uint8_t> resize_lanczos(Rgb8View input, ImageSize size);
std::vector<std::uint8_t> resize_bilinear_aa(Rgb8View input, ImageSize size);
std::vector<float> resize_bicubic_aa(RgbView input, ImageSize size);

ImageSize cap_long_side(ImageSize size, int max_px);
std::vector<float> resize_area(RgbView input, ImageSize size);
std::vector<float> resize_bilinear(RgbView input, ImageSize size);
std::vector<float> resize_bilinear(std::span<const float> input, ImageSize source, ImageSize size, int channels);

}
