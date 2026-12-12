#pragma once

#include "engine/image_edit.h"
#include "models/common/image_resize.h"

#include <optional>
#include <span>
#include <vector>

namespace tela::models::facemask {

struct Box {
  double x0, y0, x1, y1;
  bool operator==(const Box&) const = default;
};

struct Selection {
  std::vector<std::optional<Box>> slots;
  int extra_faces = 0;
};

Selection select(std::span<const Box> boxes, int count, media::ImageSize frame = {},
                 const engine::FaceMaskOptions& options = {});

}
