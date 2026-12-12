#include "models/facemask/mask.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace tela::models::facemask {
namespace {

using engine::PixelBox;
using media::ImageSize;

std::size_t index(int x, int y, int stride) { return std::size_t(y) * stride + x; }

void validate(std::span<const Box> boxes, std::size_t slot, ImageSize frame, PixelBox crop) {
  if (slot >= boxes.size() || crop.x < 0 || crop.y < 0 || crop.w <= 0 || crop.h <= 0 ||
      crop.w > frame.w || crop.h > frame.h || crop.x > frame.w - crop.w || crop.y > frame.h - crop.h) {
    throw std::runtime_error("Face masks received an invalid slot or crop");
  }
  for (auto box : boxes) {
    if (!(box.x0 >= 0 && box.x1 > box.x0 && box.x1 <= frame.w &&
          box.y0 >= 0 && box.y1 > box.y0 && box.y1 <= frame.h)) {
      throw std::runtime_error("Face masks received a face box outside the frame");
    }
  }
}

int reflect(int i, int length) {
  if (length == 1) return 0;
  const int period = 2 * (length - 1);
  const int x = std::abs(i % period);
  return std::min(x, period - x);
}

PixelBox blur_support(std::span<const std::uint8_t> plane, ImageSize frame, PixelBox crop, int radius) {
  int x0 = frame.w, y0 = frame.h, x1 = -1, y1 = -1;
  for (int y = std::max(0, crop.y - radius); y < std::min(frame.h, crop.y + crop.h + radius); ++y) {
    const auto row = plane.subspan(index(0, y, frame.w), frame.w);
    const auto first = std::ranges::find_if(row, [](auto value) { return value != 0; });
    if (first == row.end()) continue;
    const auto last = std::ranges::find_if(row | std::views::reverse, [](auto value) { return value != 0; });
    x0 = std::min(x0, int(first - row.begin()));
    x1 = std::max(x1, int(last.base() - row.begin()));
    y0 = std::min(y0, y);
    y1 = y + 1;
  }
  if (y1 < 0) return {};
  const int left = std::max(crop.x, x0 - radius), top = std::max(crop.y, y0 - radius);
  return {left, top, std::max(0, std::min(crop.x + crop.w, x1 + radius) - left),
                     std::max(0, std::min(crop.y + crop.h, y1 + radius) - top)};
}

std::vector<float> gaussian(std::span<const std::uint8_t> plane, ImageSize frame, PixelBox crop,
                            double sigma, bool byte_output = false) {
  const int taps = int(std::nearbyint(sigma * (byte_output ? 6 : 8) + 1)) | 1;
  const int radius = taps / 2;
  std::vector<double> weights(taps);
  double sum = 0;
  for (int i = -radius; i <= radius; ++i) {
    const double value = std::exp(-.5 * (i / sigma) * (i / sigma));
    weights[i + radius] = value;
    sum += value;
  }
  for (auto& value : weights) value /= sum;
  if (byte_output) {
    constexpr int scale = 256;
    double remainder = 0.;
    int used = 0;
    for (int i = 0; i < radius; ++i) {
      const double ideal = weights[i] * scale + remainder;
      const int quantized = int(std::nearbyint(ideal));
      remainder = ideal - quantized;
      used += quantized;
      weights[i] = weights[taps - 1 - i] = double(quantized) / scale;
    }
    weights[radius] = double(scale - 2 * used) / scale;
  }
  std::vector<float> mask(std::size_t(crop.w) * crop.h);
  const auto support = blur_support(plane, frame, crop, radius);
  if (support.w == 0 || support.h == 0) return mask;
  std::vector<float> rows(std::size_t(support.w) * (support.h + 2 * radius));
  for (int row = 0; row < support.h + 2 * radius; ++row) {
    const int y = reflect(support.y + row - radius, frame.h);
    for (int col = 0; col < support.w; ++col) {
      const int x = support.x + col;
      double value = 0;
      for (int i = -radius; i <= radius; ++i)
        value += weights[i + radius] * plane[index(reflect(x + i, frame.w), y, frame.w)];
      rows[index(col, row, support.w)] = float(value);
    }
  }
  for (int y = 0; y < support.h; ++y)
    for (int x = 0; x < support.w; ++x) {
      double value = 0;
      for (int i = 0; i < taps; ++i) value += weights[i] * rows[index(x, y + i, support.w)];
      mask[index(support.x - crop.x + x, support.y - crop.y + y, crop.w)] =
          byte_output ? float(std::floor(value + .5)) / 255.f : float(value);
    }
  return mask;
}

constexpr std::int64_t k_subpixel = 65536;
constexpr auto k_half = k_subpixel / 2;
using Point = std::pair<std::int64_t, std::int64_t>;

int pixel(std::int64_t subpixel) { return int((subpixel + k_half) >> 16); }

bool clip(Point& a, Point& b, ImageSize frame) {
  const auto max_x = frame.w * k_subpixel - 1, max_y = frame.h * k_subpixel - 1;
  auto axis = [](std::int64_t& u, std::int64_t& v, std::int64_t end_u, std::int64_t end_v, std::int64_t limit) {
    const auto bounded = std::clamp(u, std::int64_t{0}, limit);
    if (u == bounded) return;
    v += std::int64_t(double(bounded - u) * double(end_v - v) / double(end_u - u));
    u = bounded;
  };
  if ((a.second < 0 && b.second < 0) || (a.second > max_y && b.second > max_y) ||
      (a.first < 0 && b.first < 0) || (a.first > max_x && b.first > max_x)) return false;
  axis(a.second, a.first, b.second, b.first, max_y);
  axis(b.second, b.first, a.second, a.first, max_y);
  if ((a.first < 0 && b.first < 0) || (a.first > max_x && b.first > max_x)) return false;
  axis(a.first, a.second, b.first, b.second, max_x);
  axis(b.first, b.second, a.first, a.second, max_x);
  return true;
}

void edge(Plane& mask, ImageSize frame, Point a, Point b) {
  if (!clip(a, b, frame)) return;
  const bool flip = std::abs(b.first - a.first) <= std::abs(b.second - a.second);
  if (flip) {
    std::swap(a.first, a.second);
    std::swap(b.first, b.second);
  }
  if (a.first > b.first) std::swap(a, b);
  auto set = [&](int u, int v) {
    const int x = flip ? v : u, y = flip ? u : v;
    if (x >= 0 && x < frame.w && y >= 0 && y < frame.h) mask[index(x, y, frame.w)] = 255;
  };
  const auto major = b.first - a.first;
  const auto step = (b.second - a.second) * k_subpixel / (major | 1);
  set(pixel(b.first), pixel(b.second));
  for (int i = 0; i <= (major >> 16); ++i) set(pixel(a.first) + i, pixel(a.second + i * step));
}

float sin_degree(int degrees) {
  return float(std::round(std::sin(std::numbers::pi * degrees / 180.) * 1e7) / 1e7);
}

Plane convex_fill(std::span<const Point> vertices, ImageSize frame) {
  Plane mask(std::size_t(frame.w) * frame.h);
  if (vertices.empty()) return mask;
  std::vector<int> left(frame.h, frame.w), right(frame.h, -1);
  auto b = vertices.back();
  for (const auto& vertex : vertices) {
    auto a = b;
    b = vertex;
    auto end = b;
    edge(mask, frame, a, end);
    if (a.second > end.second) std::swap(a, end);
    const int y0 = pixel(a.second), y1 = pixel(end.second);
    if (y1 == y0) continue;
    const auto slope = (2 * (end.first - a.first) + y1 - y0) / (2 * (y1 - y0));
    for (int y = std::max(y0, 0); y < std::min(y1, frame.h); ++y) {
      const int x = pixel(a.first + slope * (y - y0));
      left[y] = std::min(left[y], x);
      right[y] = std::max(right[y], x);
    }
  }
  for (int y = 0; y < frame.h; ++y) {
    const int first = std::max(0, left[y]), end = std::min(frame.w, right[y] + 1);
    if (end > first) std::fill_n(mask.begin() + index(first, y, frame.w), end - first, std::uint8_t{255});
  }
  return mask;
}

Plane oval(Box box, ImageSize frame) {
  const float x0 = float(box.x0), x1 = float(box.x1), y0 = float(box.y0), y1 = float(box.y1);
  const int cx = int((x0 + x1) / 2), cy = int((y0 + y1) / 2 - .06f * (y1 - y0));
  const int rx = int(.72f * (x1 - x0)), ry = int(.62f * (y1 - y0));
  const int largest = std::max(rx, ry);
  const int step = largest < 3 ? 90 : largest < 10 ? 30 : largest < 15 ? 18 : 5;
  std::vector<Point> vertices;
  for (int angle = 0; angle < 360; angle += step) {
    vertices.emplace_back(cx * k_subpixel + std::int64_t(std::nearbyint(rx * k_subpixel * double(sin_degree(450 - angle)))),
                          cy * k_subpixel + std::int64_t(std::nearbyint(ry * k_subpixel * double(sin_degree(angle)))));
  }
  return convex_fill(vertices, frame);
}

Plane neighbors(std::span<const Box> boxes, std::size_t slot, ImageSize frame) {
  Plane keep(std::size_t(frame.w) * frame.h);
  for (std::size_t j = 0; j < boxes.size(); ++j) {
    if (j == slot) continue;
    const auto [x0, y0, x1, y1] = boxes[j];
    const double pw = .08 * (x1 - x0), ph = .08 * (y1 - y0);
    const int left = std::max(0, int(x0 - pw)), right = std::min(frame.w - 1, int(x1 + pw));
    for (int y = std::max(0, int(y0 - 2 * ph)); y <= std::min(frame.h - 1, int(y1 + ph)); ++y)
      std::fill_n(keep.begin() + index(left, y, frame.w), right - left + 1, std::uint8_t{1});
  }
  return keep;
}

bool head_label(std::uint8_t value) { return (value >= 1 && value <= 13) || value == 15; }

int coverage(std::span<const std::uint8_t> plane, ImageSize frame, Box face) {
  int count = 0;
  for (int y = int(face.y0); y < int(face.y1); ++y)
    for (int x = int(face.x0); x < int(face.x1); ++x) count += plane[index(x, y, frame.w)] != 0;
  return count;
}

double distance2(Box box, int x, int y) {
  const double dx = x - (box.x0 + box.x1) / 2, dy = y - (box.y0 + box.y1) / 2;
  return dx * dx + dy * dy;
}

Plane other_people(std::span<const Plane> people, std::span<const Box> boxes, std::size_t slot, ImageSize frame,
                   std::span<const std::uint8_t> head) {
  Plane others(head.size());
  if (people.empty()) return others;
  for (const auto& person : people)
    if (person.size() != head.size()) throw std::runtime_error("Face masks expected a full-frame person mask");
  const auto own = std::ranges::max_element(people, {}, [&](const auto& p) { return coverage(p, frame, boxes[slot]); });
  for (auto person = people.begin(); person != people.end(); ++person) {
    if (person == own) continue;
    for (std::size_t i = 0; i < head.size(); ++i) others[i] |= (*person)[i];
  }
  for (std::size_t j = 0; j < boxes.size(); ++j) {
    if (j == slot) continue;
    for (int y = 0; y < frame.h; ++y)
      for (int x = 0; x < frame.w; ++x) {
        const auto i = index(x, y, frame.w);
        if (head[i] && others[i] && (*own)[i] && distance2(boxes[slot], x, y) < distance2(boxes[j], x, y)) others[i] = 0;
      }
  }
  return others;
}

Plane morphology(const Plane& mask, ImageSize size, int side, bool dilate) {
  const int before = side / 2, after = side - before - 1;
  auto filter = [&](const Plane& in, int stride, int rows, int cols, int pitch) {
    Plane out(in.size());
    for (int row = 0; row < rows; ++row) {
      const auto base = std::size_t(row) * pitch;
      auto sample = [&](int n) { return unsigned(in[base + std::size_t(n) * stride] != 0) == unsigned(dilate); };
      int hits = 0;
      for (int n = 0; n < std::min(cols, after); ++n) hits += sample(n);
      for (int n = 0; n < cols; ++n) {
        if (n + after < cols) hits += sample(n + after);
        out[base + std::size_t(n) * stride] = (hits != 0) == dilate;
        if (n >= before) hits -= sample(n - before);
      }
    }
    return out;
  };
  return filter(filter(mask, 1, size.h, size.w, size.w), size.w, size.w, size.h, 1);
}

std::vector<int> components(const Plane& head, ImageSize size, int& count) {
  std::vector<int> labels(head.size());
  std::vector<std::pair<int, int>> pending;
  for (int y = 0; y < size.h; ++y)
    for (int x = 0; x < size.w; ++x) {
      const auto i = index(x, y, size.w);
      if (!head[i] || labels[i]) continue;
      labels[i] = ++count;
      pending.emplace_back(x, y);
      for (std::size_t k = 0; k < pending.size(); ++k) {
        const auto [u, v] = pending[k];
        for (int ny = std::max(0, v - 1); ny <= std::min(size.h - 1, v + 1); ++ny)
          for (int nx = std::max(0, u - 1); nx <= std::min(size.w - 1, u + 1); ++nx) {
            const auto n = index(nx, ny, size.w);
            if (head[n] && labels[n] == 0) {
              labels[n] = count;
              pending.emplace_back(nx, ny);
            }
          }
      }
      pending.clear();
    }
  return labels;
}

void retain_head(Plane& mask, ImageSize frame, Box face) {
  int count = 0;
  const auto labels = components(mask, frame, count);
  if (count <= 1) return;
  int keep = labels[index(int((face.x0 + face.x1) / 2), int((face.y0 + face.y1) / 2), frame.w)];
  if (!keep) {
    std::vector<int> covered(count + 1);
    for (int y = int(face.y0); y < int(face.y1); ++y)
      for (int x = int(face.x0); x < int(face.x1); ++x) ++covered[labels[index(x, y, frame.w)]];
    keep = int(std::max_element(covered.begin() + 1, covered.end()) - covered.begin());
  }
  for (std::size_t i = 0; i < mask.size(); ++i) mask[i] = labels[i] == keep;
}

bool feature_label(std::uint8_t label) {
  return label == 2 || (label >= 4 && label <= 7) || (label >= 10 && label <= 12);
}

std::vector<Point> feature_points(const MaskLayer& mask) {
  const auto [x, y, w, h] = mask.crop;
  const auto [x0, y0, x1, y1] = mask.box;
  const int left = std::clamp(int(std::ceil(x0)) - x, 0, w), right = std::clamp(int(std::ceil(x1)) - x, 0, w);
  const int top = std::clamp(int(std::ceil(y0)) - y, 0, h), bottom = std::clamp(int(std::ceil(y1)) - y, 0, h);
  std::vector<Point> points;
  for (int row = top; row < bottom; ++row) {
    const auto line = mask.labels.subspan(index(left, row, w), right - left);
    const auto first = std::ranges::find_if(line, feature_label);
    if (first == line.end()) continue;
    const auto last = std::ranges::find_if(line | std::views::reverse, feature_label).base() - 1;
    points.emplace_back(left + (first - line.begin()), row);
    if (first != last) points.emplace_back(left + (last - line.begin()), row);
  }
  return points;
}

std::vector<Point> hull(std::vector<Point> points) {
  std::ranges::sort(points);
  std::vector<Point> vertices;
  auto extend = [&](auto points_order) {
    const auto start = vertices.size();
    for (const auto& p : points_order) {
      while (vertices.size() >= start + 2) {
        const auto& a = vertices[vertices.size() - 2];
        const auto& b = vertices.back();
        if ((b.first - a.first) * (p.second - a.second) > (b.second - a.second) * (p.first - a.first)) break;
        vertices.pop_back();
      }
      vertices.push_back(p);
    }
    vertices.pop_back();
  };
  if (points.size() < 2) vertices = std::move(points);
  else {
    extend(std::span(points));
    extend(points | std::views::reverse);
  }
  for (auto& [x, y] : vertices) { x *= k_subpixel; y *= k_subpixel; }
  return vertices;
}

float short_side(Box box) {
  return std::min(float(box.x1) - float(box.x0), float(box.y1) - float(box.y0));
}

Plane core(const MaskLayer& mask, ImageSize frame) {
  constexpr std::uint8_t k_box_core = 1, k_feature_core = 2;
  const float x0 = float(mask.box.x0), y0 = float(mask.box.y0), x1 = float(mask.box.x1), y1 = float(mask.box.y1);
  constexpr float inset = .08f;
  const int left = int(std::ceil(x0 + inset * (x1 - x0))), right = int(std::ceil(x1 - inset * (x1 - x0)));
  const int top = int(std::ceil(y0 + inset * (y1 - y0))), bottom = int(std::ceil(y1 - inset * (y1 - y0)));
  Plane result(std::size_t(frame.w) * frame.h);
  for (int y = top; y < bottom; ++y)
    std::fill_n(result.begin() + index(left, y, frame.w), right - left, k_box_core);
  if (mask.labels.empty()) return result;
  const auto vertices = hull(feature_points(mask));
  if (vertices.empty()) return result;
  const auto [x, y, w, h] = mask.crop;
  const ImageSize size{h, w};
  const int pad = std::max(2, int(std::nearbyint(.03f * short_side(mask.box))));
  const auto features = morphology(convex_fill(vertices, size), size, 2 * pad + 1, true);
  for (int dy = 0; dy < h; ++dy)
    for (int dx = 0; dx < w; ++dx)
      if (features[index(dx, dy, w)]) result[index(x + dx, y + dy, frame.w)] = k_feature_core;
  return result;
}

struct FaceDistance {
  double cx, cy, w, h;
  explicit FaceDistance(Box box) {
    const float x0 = float(box.x0), x1 = float(box.x1), y0 = float(box.y0), y1 = float(box.y1);
    cx = (x0 + x1) / 2.f;
    cy = (y0 + y1) / 2.f;
    w = x1 - x0;
    h = y1 - y0;
  }
  double squared(int x, int y) const {
    const double dx = (x - cx) / w, dy = (y - cy) / h;
    return dx * dx + dy * dy;
  }
};

void feather(std::span<float> alpha, std::span<const std::uint8_t> protected_core,
             std::span<float> distance, ImageSize size, float width) {
  constexpr float axis = .955f, diagonal = 1.3693f;
  const auto visit = [&](int x, int y, int step) {
    const auto i = index(x, y, size.w);
    const int px = x - step, py = y - step;
    if (0 <= px && px < size.w) distance[i] = std::min(distance[i], distance[index(px, y, size.w)] + axis);
    if (0 <= py && py < size.h) {
      const auto row = distance.subspan(index(0, py, size.w), size.w);
      distance[i] = std::min(distance[i], row[x] + axis);
      if (x > 0) distance[i] = std::min(distance[i], row[x - 1] + diagonal);
      if (x + 1 < size.w) distance[i] = std::min(distance[i], row[x + 1] + diagonal);
    }
  };
  for (int y = 0; y < size.h; ++y)
    for (int x = 0; x < size.w; ++x) visit(x, y, 1);
  for (int y = size.h - 1; y >= 0; --y)
    for (int x = size.w - 1; x >= 0; --x) {
      visit(x, y, -1);
      const auto i = index(x, y, size.w);
      if (!protected_core[i] && distance[i] < width) alpha[i] *= distance[i] / width;
    }
}

bool overlaps(std::span<const float> first, std::span<const float> second) {
  for (std::size_t i = 0; i < first.size(); ++i)
    if (first[i] > 0.f && second[i] > 0.f) return true;
  return false;
}

}

void separate(MaskLayer first, MaskLayer second, ImageSize frame) {
  const std::array boxes{first.box, second.box};
  const std::array masks{first, second};
  const auto pixels = std::size_t(frame.w) * frame.h;
  for (std::size_t i = 0; i < masks.size(); ++i) {
    const auto& [box, crop, labels, alpha] = masks[i];
    validate(boxes, i, frame, crop);
    if (alpha.size() != pixels || (!labels.empty() && labels.size() != std::size_t(crop.w) * crop.h))
      throw std::runtime_error("Face mask layers require frame-sized alpha and crop-sized labels");
  }
  if (!overlaps(first.alpha, second.alpha)) return;
  const std::array cores{core(first, frame), core(second, frame)};
  const std::array distances{FaceDistance(first.box), FaceDistance(second.box)};
  const float seam = std::max(2.f, .02f * std::min(short_side(first.box), short_side(second.box)));
  const auto infinity = std::numeric_limits<float>::infinity();
  std::array lost{std::vector<float>(pixels, infinity), std::vector<float>(pixels, infinity)};
  std::array changed{false, false};
  for (int y = 0; y < frame.h; ++y)
    for (int x = 0; x < frame.w; ++x) {
      const auto i = index(x, y, frame.w);
      const auto a = first.alpha[i] > 0.f, b = second.alpha[i] > 0.f;
      const auto c0 = cores[0][i], c1 = cores[1][i];
      if (!(a && b) && !(a && c1) && !(b && c0)) continue;
      const bool first_wins = c0 == c1 ? distances[0].squared(x, y) <= distances[1].squared(x, y) : c0 > c1;
      const auto loser = std::size_t(first_wins);
      auto& alpha = masks[loser].alpha[i];
      if (alpha <= 0.f) continue;
      alpha = 0.f;
      lost[loser][i] = 0.f;
      changed[loser] = true;
    }
  for (std::size_t i = 0; i < masks.size(); ++i)
    if (changed[i]) feather(masks[i].alpha, cores[i], lost[i], frame, seam);
}

std::vector<float> ellipse(std::span<const Box> boxes, std::size_t slot, ImageSize frame, PixelBox crop) {
  validate(boxes, slot, frame, crop);
  const auto box = boxes[slot];
  const float fh = float(box.y1) - float(box.y0);
  auto mask = gaussian(oval(box, frame), frame, crop, .07f * fh, true);
  if (boxes.size() == 1) return mask;
  const auto exclusion = gaussian(neighbors(boxes, slot, frame), frame, crop, .04f * fh);
  for (std::size_t i = 0; i < mask.size(); ++i) mask[i] *= 1.f - exclusion[i];
  return mask;
}

std::vector<float> parse(std::span<const Box> boxes, std::size_t slot, ImageSize frame, PixelBox crop,
                         std::span<const std::uint8_t> labels, std::span<const Plane> people, bool full_frame) {
  validate(boxes, slot, frame, crop);
  if (labels.size() != std::size_t(crop.w) * crop.h) throw std::runtime_error("Face parser labels must match the crop");
  const auto box = boxes[slot];
  const int feather = std::max(2, int(.03 * (box.y1 - box.y0)));
  Plane head(std::size_t(frame.w) * frame.h);
  for (int y = 0; y < crop.h; ++y)
    for (int x = 0; x < crop.w; ++x) head[index(crop.x + x, crop.y + y, frame.w)] = head_label(labels[index(x, y, crop.w)]);
  if (!people.empty()) {
    const auto others = morphology(other_people(people, boxes, slot, frame, head), frame, 2 * feather + 1, true);
    for (std::size_t i = 0; i < head.size(); ++i) head[i] &= !others[i];
  }
  retain_head(head, frame, box);
  const auto output = full_frame ? PixelBox{0, 0, frame.w, frame.h} : crop;
  return gaussian(morphology(head, frame, feather, false), frame, output, .5 * feather);
}

std::vector<std::vector<float>> rasterize(std::span<const Box> boxes, ImageSize frame,
                                          std::span<const PixelBox> crops, engine::FaceMaskMode mode,
                                          std::span<const Plane> labels, std::span<const Plane> people) {
  const bool parsed = mode == engine::FaceMaskMode::parse;
  if (boxes.size() > 2 || boxes.size() != crops.size() || (parsed && boxes.size() != labels.size()))
    throw std::runtime_error("Face masks require geometry and parser labels for each selected face");
  std::vector<std::vector<float>> masks;
  const bool paired = boxes.size() == 2;
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    const PixelBox output = paired ? PixelBox{0, 0, frame.w, frame.h} : crops[i];
    masks.push_back(parsed ? parse(boxes, i, frame, crops[i], labels[i], people, paired) : ellipse(boxes, i, frame, output));
  }
  if (paired) {
    const auto layer = [&](std::size_t slot) {
      return MaskLayer{boxes[slot], crops[slot], parsed ? std::span<const std::uint8_t>(labels[slot]) :
                                                         std::span<const std::uint8_t>{}, masks[slot]};
    };
    separate(layer(0), layer(1), frame);
    for (std::size_t i = 0; i < masks.size(); ++i) {
      const auto [x, y, w, h] = crops[i];
      auto& mask = masks[i];
      std::vector<float> cropped(std::size_t(w) * h);
      for (int row = 0; row < h; ++row)
        std::copy_n(mask.begin() + index(x, y + row, frame.w), w, cropped.begin() + index(0, row, w));
      mask = std::move(cropped);
    }
  }
  for (auto& mask : masks)
    for (auto& value : mask) value = std::clamp(value, 0.f, 1.f);
  return masks;
}

}
