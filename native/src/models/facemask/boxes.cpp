#include "models/facemask/boxes.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>

namespace h3::models::facemask {
namespace {

constexpr int k_bystander_ratio = 4;

double area(Box box) {
  return std::max(0., box.x1 - box.x0) * std::max(0., box.y1 - box.y0);
}

double center_x(Box box) { return (box.x0 + box.x1) / 2.; }

std::runtime_error mismatch(std::span<const Box> boxes, int count) {
  auto message = std::format("BobmsFaceMasks expected {} faces, found {}: boxes [", count, boxes.size());
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    const auto [x0, y0, x1, y1] = boxes[i];
    if (i) message += ", ";
    message += std::format("[{}, {}, {}, {}]", int(x0), int(y0), int(x1), int(y1));
  }
  return std::runtime_error(message + ']');
}

bool is_pixel_coordinate(double value) {
  return value >= 0. && value <= std::numeric_limits<int>::max();
}

}

std::vector<Box> select(std::span<const Box> boxes, int count) {
  if (count < 1 || count > 2) throw std::runtime_error("Face masks require one or two characters");
  for (const auto& box : boxes) {
    if (!is_pixel_coordinate(box.x0) || !is_pixel_coordinate(box.y0) ||
        !is_pixel_coordinate(box.x1) || !is_pixel_coordinate(box.y1)) {
      throw std::runtime_error("Face masks received an invalid face box");
    }
  }
  const auto wanted = std::size_t(count);
  if (boxes.size() < wanted) throw mismatch(boxes, count);
  std::vector selected(boxes.begin(), boxes.end());
  if (selected.size() > wanted) {
    std::ranges::stable_sort(selected, std::ranges::greater{}, area);
    if (area(selected[wanted]) * k_bystander_ratio > area(selected[wanted - 1])) throw mismatch(boxes, count);
    selected.resize(wanted);
  }
  std::ranges::stable_sort(selected, std::ranges::less{}, center_x);
  return selected;
}

}
