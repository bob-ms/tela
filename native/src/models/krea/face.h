#pragma once

#include "engine/image_edit.h"
#include "models/common/image_resize.h"
#include "models/facemask/infer.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tela::models::krea::face {

inline constexpr std::uint64_t k_seed = 7;
inline constexpr int k_grounding_px = 768;
inline constexpr float k_subject_weight = .5f;
inline constexpr double k_lora_scale = .7;

struct Detection { double x0, y0, x1, y1; };

struct Geometry {
  engine::PixelBox crop;
  media::ImageSize upscale;
};

struct Mask {
  facemask::Box detection;
  Geometry geometry;
  std::vector<float> alpha;
};

struct Masks {
  std::vector<std::optional<Mask>> slots;
  engine::FaceMaskReport report;
};

struct Pass {
  std::size_t slot;
  std::optional<std::size_t> ref;
  std::uint64_t seed;
  double denoise;
  bool operator==(const Pass&) const = default;
};

Geometry geometry(Detection box, media::ImageSize frame, int target = 4096, double max_mp = 2.0);
media::ImageSize upscale(engine::PixelBox crop, int target = 4096, double max_mp = 2.0);
std::vector<Pass> plan(std::span<const engine::Character> characters);
Masks masks(media::Rgb8View frame, int count, const engine::FaceMaskOptions& options,
            const facemask::Assets& assets, facemask::Execution run);
std::vector<float> reinhard(media::RgbView palette, media::RgbView rendered);
void paste(std::span<float> composite, media::ImageSize frame, media::RgbView matched,
           engine::PixelBox crop, std::span<const float> mask);

}
