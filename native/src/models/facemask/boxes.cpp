#include "models/facemask/boxes.h"

#include <algorithm>
#include <array>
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

struct Candidate {
  std::optional<std::size_t> index;
  double distance = 0.;
};

std::vector<Candidate> candidates(std::span<const Box> boxes, engine::FaceRegion region,
                                  media::ImageSize frame, bool allow_fewer) {
  const auto [x0, y0, x1, y1] = region;
  const double cx = (x0 + x1) / 2., cy = (y0 + y1) / 2.;
  std::vector<Candidate> result;
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    const auto& b = boxes[i];
    const double x = (b.x0 + b.x1) / (2. * frame.w), y = (b.y0 + b.y1) / (2. * frame.h);
    if (x0 <= x && x <= x1 && y0 <= y && y <= y1) result.push_back({i, std::hypot(x - cx, y - cy)});
  }
  if (result.empty() && allow_fewer) result.push_back({});
  return result;
}

Selection assign(std::span<const Box> boxes, media::ImageSize frame, const engine::FaceMaskOptions& options) {
  const auto& regions = options.regions;
  std::array<std::vector<Candidate>, 2> choices;
  for (std::size_t i = 0; i < regions.size(); ++i)
    choices[i] = candidates(boxes, regions[i], frame, options.allow_fewer);
  if (regions.size() == 1) choices[1].push_back({});
  double best = std::numeric_limits<double>::infinity(), second = best;
  std::array<std::optional<std::size_t>, 2> slots;
  for (const auto& a : choices[0]) {
    for (const auto& b : choices[1]) {
      if (a.index && a.index == b.index) continue;
      const double cost = a.distance + b.distance;
      if (cost < best) {
        second = best;
        best = cost;
        slots = {a.index, b.index};
      } else second = std::min(second, cost);
    }
  }
  if (!std::isfinite(best) || second == best || second - best < .1 * best)
    throw mismatch(boxes, int(regions.size()));
  Selection result{{}, int(boxes.size())};
  for (std::size_t i = 0; i < regions.size(); ++i) {
    result.slots.push_back(slots[i] ? std::optional{boxes[*slots[i]]} : std::nullopt);
    result.extra_faces -= slots[i].has_value();
  }
  return result;
}

}

Selection select(std::span<const Box> boxes, int count, media::ImageSize frame, const engine::FaceMaskOptions& options) {
  if (count < 1 || count > 2) throw std::runtime_error("Face masks require one or two characters");
  for (const auto& box : boxes) {
    if (!is_pixel_coordinate(box.x0) || !is_pixel_coordinate(box.y0) ||
        !is_pixel_coordinate(box.x1) || !is_pixel_coordinate(box.y1)) {
      throw std::runtime_error("Face masks received an invalid face box");
    }
  }
  const auto wanted = std::size_t(count);
  const bool by_region = !options.regions.empty();
  if (by_region && (options.regions.size() != wanted || frame.w <= 0 || frame.h <= 0))
    throw std::runtime_error("Face regions require a box per character and valid frame dimensions");
  if (boxes.size() < wanted && !options.allow_fewer) throw mismatch(boxes, count);
  std::vector selected(boxes.begin(), boxes.end());
  if (selected.size() > wanted) {
    std::ranges::stable_sort(selected, std::ranges::greater{}, area);
    const double smallest_kept = area(selected[wanted - 1]);
    const auto end = std::find_if(selected.begin() + wanted, selected.end(), [&](Box box) {
      return area(box) * k_bystander_ratio <= smallest_kept;
    });
    selected.erase(end, selected.end());
    if (!by_region && selected.size() > wanted) throw mismatch(boxes, count);
  }
  if (by_region) return assign(selected, frame, options);
  std::ranges::stable_sort(selected, std::ranges::less{}, center_x);
  Selection result{{selected.begin(), selected.end()}};
  result.slots.resize(wanted);
  return result;
}

}
