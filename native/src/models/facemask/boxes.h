#pragma once

#include <span>
#include <vector>

namespace h3::models::facemask {

struct Box {
  double x0, y0, x1, y1;
  bool operator==(const Box&) const = default;
};

std::vector<Box> select(std::span<const Box> boxes, int count);

}
