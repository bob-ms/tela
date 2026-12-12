#pragma once

#include "engine/image_edit.h"
#include "models/common/image_resize.h"
#include "models/facemask/boxes.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tela::models::facemask {

using Plane = std::vector<std::uint8_t>;

struct MaskLayer {
  Box box;
  engine::PixelBox crop;
  std::span<const std::uint8_t> labels;
  std::span<float> alpha;
};

void separate(MaskLayer first, MaskLayer second, media::ImageSize frame);

std::vector<float> ellipse(std::span<const Box> boxes, std::size_t slot, media::ImageSize frame, engine::PixelBox crop);
std::vector<float> parse(std::span<const Box> boxes, std::size_t slot, media::ImageSize frame, engine::PixelBox crop,
                         std::span<const std::uint8_t> labels, std::span<const Plane> people, bool full_frame = false);

std::vector<std::vector<float>> rasterize(std::span<const Box> boxes, media::ImageSize frame,
                                          std::span<const engine::PixelBox> crops, engine::FaceMaskMode mode,
                                          std::span<const Plane> labels = {}, std::span<const Plane> people = {});

}
