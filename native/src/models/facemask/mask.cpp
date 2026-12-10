#include "models/facemask/mask.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace h3::models::facemask {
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
  std::vector<float> rows(std::size_t(crop.w) * (crop.h + 2 * radius));
  for (int row = 0; row < crop.h + 2 * radius; ++row) {
    const int y = reflect(crop.y + row - radius, frame.h);
    for (int col = 0; col < crop.w; ++col) {
      const int x = crop.x + col;
      double value = 0;
      for (int i = -radius; i <= radius; ++i)
        value += weights[i + radius] * plane[index(reflect(x + i, frame.w), y, frame.w)];
      rows[index(col, row, crop.w)] = float(value);
    }
  }
  std::vector<float> mask(std::size_t(crop.w) * crop.h);
  for (int y = 0; y < crop.h; ++y)
    for (int x = 0; x < crop.w; ++x) {
      double value = 0;
      for (int i = 0; i < taps; ++i) value += weights[i] * rows[index(x, y + i, crop.w)];
      mask[index(x, y, crop.w)] = byte_output ? float(std::floor(value + .5)) / 255.f : float(value);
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

Plane oval(Box box, ImageSize frame) {
  const float x0 = float(box.x0), x1 = float(box.x1), y0 = float(box.y0), y1 = float(box.y1);
  const int cx = int((x0 + x1) / 2), cy = int((y0 + y1) / 2 - .06f * (y1 - y0));
  const int rx = int(.72f * (x1 - x0)), ry = int(.62f * (y1 - y0));
  const int largest = std::max(rx, ry);
  const int step = largest < 3 ? 90 : largest < 10 ? 30 : largest < 15 ? 18 : 5;
  std::vector<Point> vertices;
  for (int angle = 0; angle <= 360; angle += step) {
    vertices.emplace_back(cx * k_subpixel + std::int64_t(std::nearbyint(rx * k_subpixel * double(sin_degree(450 - angle)))),
                          cy * k_subpixel + std::int64_t(std::nearbyint(ry * k_subpixel * double(sin_degree(angle)))));
  }
  Plane mask(std::size_t(frame.w) * frame.h);
  std::vector<int> left(frame.h, frame.w), right(frame.h, -1);
  for (std::size_t i = 1; i < vertices.size(); ++i) {
    auto a = vertices[i - 1], b = vertices[i];
    edge(mask, frame, a, b);
    if (a.second > b.second) std::swap(a, b);
    const int y0 = pixel(a.second), y1 = pixel(b.second);
    if (y1 == y0) continue;
    const auto slope = (2 * (b.first - a.first) + y1 - y0) / (2 * (y1 - y0));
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
                         std::span<const std::uint8_t> labels, std::span<const Plane> people) {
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
  return gaussian(morphology(head, frame, feather, false), frame, crop, .5 * feather);
}

}
