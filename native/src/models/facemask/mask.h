#pragma once

#include "engine/image_edit.h"
#include "models/common/image_resize.h"
#include "models/facemask/boxes.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace h3::models::facemask {

using Plane = std::vector<std::uint8_t>;

std::vector<float> ellipse(std::span<const Box> boxes, std::size_t slot, media::ImageSize frame, engine::PixelBox crop);
std::vector<float> parse(std::span<const Box> boxes, std::size_t slot, media::ImageSize frame, engine::PixelBox crop,
                         std::span<const std::uint8_t> labels, std::span<const Plane> people);

}
