#include "models/krea/regional.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace tela::models::krea::regional {
namespace {

constexpr double k_base_strength = 1.1;
constexpr double k_seam_feather = .08;

struct Rect { double x0, y0, x1, y1; };

int grid_size(Grid grid) {
  if (grid.rows <= 0 || grid.cols <= 0 || grid.rows > std::numeric_limits<int>::max() / grid.cols) {
    throw std::runtime_error("Krea regional: invalid target grid");
  }
  return grid.rows * grid.cols;
}

Rect pixel_box(const engine::RegionBox& box, Canvas canvas) {
  const double x = std::nearbyint(box.x * canvas.width), y = std::nearbyint(box.y * canvas.height);
  const double x1 = x + std::nearbyint(box.w * canvas.width), y1 = y + std::nearbyint(box.h * canvas.height);
  if (std::max(x1, y1) <= 1.0) return {x, y, x1, y1};
  return {x / canvas.width, y / canvas.height, std::min(1.0, x1 / canvas.width), std::min(1.0, y1 / canvas.height)};
}

std::vector<Rect> boxes_for(const engine::Edits& edits, const Caption& caption, Canvas canvas) {
  if (canvas.width <= 0 || canvas.height <= 0) throw std::runtime_error("Krea regional: invalid canvas");
  if (caption.clauses.empty() || caption.clauses.size() > 2) {
    throw std::runtime_error("Krea regional: expected one or two active clauses");
  }
  std::vector<Rect> boxes;
  for (auto clause : caption.clauses) boxes.push_back(pixel_box(edits.regions.at(clause.slot).box, canvas));
  return boxes;
}

Rect pad(std::span<const Rect> boxes, std::size_t index) {
  const auto [x0, y0, x1, y1] = boxes[index];
  const double px = std::max(.35 * (x1 - x0), .06), py = std::max(.35 * (y1 - y0), .06);
  double left = px, right = px, top = py, bottom = py;
  for (std::size_t j = 0; j < boxes.size(); ++j) {
    if (j == index) continue;
    const auto [ox0, oy0, ox1, oy1] = boxes[j];
    if (oy1 > y0 && oy0 < y1) {
      if (ox1 <= x0) left = std::min(left, (x0 - ox1) / 2.0);
      if (ox0 >= x1) right = std::min(right, (ox0 - x1) / 2.0);
    }
    if (ox1 > x0 && ox0 < x1) {
      if (oy1 <= y0) top = std::min(top, (y0 - oy1) / 2.0);
      if (oy0 >= y1) bottom = std::min(bottom, (oy0 - y1) / 2.0);
    }
  }
  return {std::max(0.0, x0 - left), std::max(0.0, y0 - top), std::min(1.0, x1 + right), std::min(1.0, y1 + bottom)};
}

std::vector<float> feather_axis(int size, double first, double last, double feather) {
  const double lo = first * size, hi = last * size;
  const float width = float(std::max(1.e-3, std::min(feather * size, .5 * (hi - lo))));
  std::vector<float> axis(size);
  for (int i = 0; i < size; ++i) {
    const float t = std::clamp(std::min(float(i) - float(lo), float(hi) - float(i)) / width, 0.f, 1.f);
    axis[i] = t * t * (3.f - 2.f * t);
  }
  return axis;
}

float bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

void visit_box(int start, Grid grid, Rect box, auto mark) {
  const int x0 = int(box.x0 * grid.cols), x1 = std::min(grid.cols, int(box.x1 * grid.cols + .999999));
  const int y0 = int(box.y0 * grid.rows), y1 = std::min(grid.rows, int(box.y1 * grid.rows + .999999));
  for (int y = y0; y < y1; ++y)
    for (int x = x0; x < x1; ++x) mark(start + y * grid.cols + x);
}

}

std::vector<RegionMask> masks(const engine::Edits& edits, const Caption& caption, Canvas canvas, Grid grid) {
  const int size = grid_size(grid);
  const auto boxes = boxes_for(edits, caption, canvas);
  std::vector<RegionMask> out;
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    const auto box = pad(boxes, i);
    const double feather = std::min(k_seam_feather, .30 * std::min(box.x1 - box.x0, box.y1 - box.y0));
    const auto xs = feather_axis(grid.cols, box.x0, box.x1, feather);
    const auto ys = feather_axis(grid.rows, box.y0, box.y1, feather);
    const auto slot = caption.clauses[i].slot;
    auto& region = out.emplace_back(slot, float(edits.regions[slot].look.strength * k_base_strength), std::vector<float>(size));
    for (int y = 0; y < grid.rows; ++y)
      for (int x = 0; x < grid.cols; ++x) region.target[y * grid.cols + x] = ys[y] * xs[x];
  }
  if (out.size() == 2) {
    auto& a = out[0].target;
    auto& b = out[1].target;
    for (int i = 0; i < size; ++i) {
      if (bf16(b[i]) > bf16(a[i])) a[i] = 0.f;
      else b[i] = 0.f;
    }
  }
  return out;
}

std::vector<float> RegionMask::scales(int rows) const {
  if (rows <= 0 || target.empty()) throw std::runtime_error("Krea regional: invalid LoRA row count");
  std::vector<float> out(rows);
  if (out.size() < target.size()) {
    const double sum = std::accumulate(target.begin(), target.end(), 0.0,
                                       [](double total, float weight) { return total + bf16(weight); });
    std::ranges::fill(out, bf16(float(sum / target.size())));
  } else {
    std::ranges::transform(target, out.end() - target.size(), bf16);
  }
  return out;
}

Routing route(const engine::Edits& edits, const Caption& caption, Canvas canvas, Grid grid, Sequence sequence) {
  const int target_rows = grid_size(grid);
  const auto [text, scene, offset] = sequence;
  const auto length = std::int64_t(text) + scene + target_rows;
  if (text <= 0 || scene < 0 || offset < 0 || offset >= text || length > std::numeric_limits<int>::max()) {
    throw std::runtime_error("Krea regional: invalid edit sequence");
  }
  Routing out{{}, std::vector<std::uint8_t>(length), std::vector<std::uint8_t>(length)};
  const int target_start = text + scene;
  const auto boxes = boxes_for(edits, caption, canvas);
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    const auto [begin, end] = caption.clauses[i].tokens;
    if (begin < 0 || end <= begin || end > text - offset) throw std::runtime_error("Krea regional: clause outside text");
    const Span span{offset + begin, offset + end};
    out.spans.push_back(span);
    const auto owner = std::uint8_t(i + 1), flag = std::uint8_t(1u << i);
    for (int token = span.begin; token < span.end; ++token) {
      if (!out.owner[token]) out.owner[token] = owner;
      out.membership[token] |= flag;
    }
    const auto [x0, y0, x1, y1] = boxes[i];
    const double dx = .25 * (x1 - x0), dy = .08 * (y1 - y0);
    visit_box(target_start, grid, {x0 + dx, y0 + dy, x1 - dx, y1 - dy}, [&](int token) {
      if (!out.owner[token]) out.owner[token] = owner;
    });
    visit_box(target_start, grid, boxes[i], [&](int token) { out.membership[token] |= flag; });
  }
  return out;
}

}
