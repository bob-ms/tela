#pragma once

#include "engine/image_edit.h"
#include "models/common/image_resize.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace h3::models::krea::face {

struct Detection { double x0, y0, x1, y1; };

struct Geometry {
  engine::PixelBox crop;
  media::ImageSize upscale;
};

struct Pass {
  std::size_t slot, ref;
  std::uint64_t seed;
  double denoise;
  bool operator==(const Pass&) const = default;
};

Geometry geometry(Detection box, media::ImageSize frame, int target = 4096, double max_mp = 2.0);
std::vector<Pass> plan(std::span<const engine::Character> characters);
std::vector<float> reinhard(media::RgbView palette, media::RgbView rendered);
void paste(std::span<float> composite, media::ImageSize frame, media::RgbView matched,
           engine::PixelBox crop, std::span<const float> mask);

}
