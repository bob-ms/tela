#include "models/facemask/image.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace tela::models::facemask {
namespace {

using media::ImageSize;
constexpr int k_input_px = 640;
constexpr int k_stride = 32;
constexpr int k_proto_scale = 4;
constexpr int k_channels = 3;
constexpr std::uint8_t k_padding = 114;

std::size_t offset(int x, int y, int width, int channels = 1) { return (std::size_t(y) * width + x) * channels; }

ImageSize contain(ImageSize in, ImageSize cap) {
  const double scale = std::min(double(cap.h) / in.h, double(cap.w) / in.w);
  return {std::max(1, int(std::nearbyint(in.h * scale))), std::max(1, int(std::nearbyint(in.w * scale)))};
}

struct LinearTap { int first, second, weight0, weight1; };

LinearTap linear_tap(int index, int in, int out, bool horizontal) {
  constexpr int scale = 1 << 11;
  float x = float((index + .5) * (double(in) / out) - .5);
  const int first = int(std::floor(x));
  x -= first;
  if (horizontal && (first < 0 || first + 1 >= in)) x = 0.f;
  return {std::clamp(first, 0, in - 1), std::clamp(first + 1, 0, in - 1),
          int(std::nearbyint((1.f - x) * scale)), int(std::nearbyint(x * scale))};
}

int linear_byte(media::Rgb8View rgb, LinearTap x, LinearTap y, int channel) {
  auto row = [&](int v) {
    const auto i0 = offset(x.first, v, rgb.size.w, k_channels) + channel;
    const auto i1 = offset(x.second, v, rgb.size.w, k_channels) + channel;
    return (x.weight0 * rgb.pixels[i0] + x.weight1 * rgb.pixels[i1]) >> 4;
  };
  return (((y.weight0 * row(y.first)) >> 16) + ((y.weight1 * row(y.second)) >> 16) + 2) >> 2;
}

std::vector<float> extract(std::span<const float> src, ImageSize size, ImageSize content, int left, int top) {
  std::vector<float> cut(std::size_t(content.h) * content.w);
  for (int y = 0; y < content.h; ++y)
    std::copy_n(src.begin() + offset(left, top + y, size.w), content.w, cut.begin() + offset(0, y, content.w));
  return cut;
}

}

Letterbox letterbox(ImageSize frame) {
  if (frame.w <= 0 || frame.h <= 0) throw std::runtime_error("Face detector needs a nonempty frame");
  const auto content = contain(frame, {k_input_px, k_input_px});
  const int pad_h = (k_input_px - content.h) % k_stride, pad_w = (k_input_px - content.w) % k_stride;
  return {frame, content, {content.h + pad_h, content.w + pad_w}, pad_w / 2, pad_h / 2};
}

std::vector<float> letterbox(media::Rgb8View source, Letterbox plan) {
  if (source.size != plan.frame || source.pixels.size() != media::rgb_elements(plan.frame))
    throw std::runtime_error("Face detector expects packed RGB8 pixels");
  std::vector<float> pixels(media::rgb_elements(plan.canvas), float(k_padding) / 255.f);
  const auto [h, w] = plan.content;
  for (int j = 0; j < h; ++j) {
    const auto y = linear_tap(j, plan.frame.h, h, false);
    for (int i = 0; i < w; ++i) {
      const auto x = linear_tap(i, plan.frame.w, w, true);
      auto* rgb = pixels.data() + offset(i + plan.left, j + plan.top, plan.canvas.w, k_channels);
      for (int c = 0; c < k_channels; ++c) rgb[c] = float(linear_byte(source, x, y, c)) / 255.f;
    }
  }
  return pixels;
}

Box restore(Box box, Letterbox plan) {
  const float sx = float(double(plan.content.w) / plan.frame.w), sy = float(double(plan.content.h) / plan.frame.h);
  auto restore_x = [&](double x) { return std::clamp((float(x) - plan.left) / sx, 0.f, float(plan.frame.w)); };
  auto restore_y = [&](double y) { return std::clamp((float(y) - plan.top) / sy, 0.f, float(plan.frame.h)); };
  return {restore_x(box.x0), restore_y(box.y0), restore_x(box.x1), restore_y(box.y1)};
}

Plane retina(Person person, std::span<const float> prototypes, ImageSize proto, ImageSize frame) {
  const auto coeffs = person.coefficients;
  if (coeffs.empty() || prototypes.size() != std::size_t(proto.h) * proto.w * coeffs.size())
    throw std::runtime_error("Invalid person mask prototype shape");
  std::vector<float> logits(std::size_t(proto.h) * proto.w);
  for (std::size_t i = 0; i < logits.size(); ++i)
    for (std::size_t c = 0; c < coeffs.size(); ++c) logits[i] = std::fma(coeffs[c], prototypes[i * coeffs.size() + c], logits[i]);
  const ImageSize canvas{proto.h * k_proto_scale, proto.w * k_proto_scale};
  const auto content = contain(frame, canvas);
  const int pad = (canvas.h - content.h) | (canvas.w - content.w);
  const int scale = k_proto_scale / std::gcd(k_proto_scale, pad | (pad / 2));
  const ImageSize expanded{proto.h * scale, proto.w * scale};
  if (scale > 1) logits = media::resize_bilinear(logits, proto, expanded, 1);
  const auto trimmed = contain(frame, expanded);
  auto restored = expanded == frame ? std::move(logits)
      : media::resize_bilinear(extract(logits, expanded, trimmed, (expanded.w - trimmed.w) / 2,
                                       (expanded.h - trimmed.h) / 2), trimmed, frame, 1);
  Plane result(restored.size());
  for (int y = int(std::ceil(person.box.y0)); y < int(std::ceil(person.box.y1)); ++y)
    for (int x = int(std::ceil(person.box.x0)); x < int(std::ceil(person.box.x1)); ++x) {
      const auto i = offset(x, y, frame.w);
      result[i] = restored[i] > 0.f;
    }
  return result;
}

std::vector<float> normalize(media::Rgb8View frame, engine::PixelBox crop, ImageSize size, double scale,
                             const std::array<float, 3>& mean, const std::array<float, 3>& deviation) {
  const auto [x, y, w, h] = crop;
  if (x < 0 || y < 0 || w <= 0 || h <= 0 || x > frame.size.w - w || y > frame.size.h - h ||
      frame.pixels.size() != media::rgb_elements(frame.size)) throw std::runtime_error("Invalid face parser crop");
  std::vector<std::uint8_t> rgb(media::rgb_elements({h, w}));
  for (int row = 0; row < h; ++row)
    std::copy_n(frame.pixels.begin() + offset(x, y + row, frame.size.w, k_channels), std::size_t(w) * k_channels,
                rgb.begin() + offset(0, row, w, k_channels));
  const auto resized = media::resize_bilinear_aa({rgb, {h, w}}, size);
  std::vector<float> pixels(resized.size());
  for (std::size_t i = 0; i < resized.size(); ++i) {
    const auto c = i % k_channels;
    const float unit = float(resized[i] * scale);
    pixels[i] = (unit - mean[c]) / deviation[c];
  }
  return pixels;
}

}
