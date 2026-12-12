#include "models/facemask/runtime.h"

#include "core/perf.h"
#include "kernels/norm/norm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <utility>

namespace tela::models::facemask {
namespace {

constexpr int k_scales = 3;
constexpr int k_dfl_bins = 16;
constexpr int k_class_column = 4 * k_dfl_bins;
constexpr int k_mask_coefficients = 32;
constexpr float k_nms_iou = .7f;
constexpr int k_max_detections = 300;
constexpr float k_face_confidence = .4f, k_person_confidence = .3f;

enum class Head { detection, segmentation };

std::string layer(int id) { return std::format("model.{}", id); }

Map silu(const Network& net, Map in, std::string_view name, int stride = 1, int pad = 0) {
  const auto out = net.conv(in, std::string(name) + ".conv", stride, pad);
  if (!net.ctx.is_measuring()) norm::silu(out.data, out.elements(), net.ctx.stream);
  return out;
}

Map pool(const Network& net, Map in) {
  const auto out = net.make(in.size, in.channels);
  if (!net.ctx.is_measuring()) facemask::pool(in, out, net.ctx.stream);
  return out;
}

Map up(const Network& net, Map in) {
  const auto out = net.make({in.size.h * 2, in.size.w * 2}, in.channels);
  if (!net.ctx.is_measuring()) nearest(in, out, net.ctx.stream);
  return out;
}

Map bottleneck(const Network& net, Map in, const std::string& name, bool residual) {
  const auto out = net.make(in.size, in.channels);
  auto scope = net.ctx.scope();
  const auto hidden = silu(net, in, name + ".cv1", 1, 1);
  const auto result = silu(net, hidden, name + ".cv2", 1, 1);
  TELA_CHECK(result.channels == out.channels && result.size == out.size, "Invalid YOLO bottleneck channels");
  if (!net.ctx.is_measuring()) {
    copy_channels(out, result, 0, 0, out.channels, net.ctx.stream);
    if (residual) add(out, in, net.ctx.stream);
  }
  return out;
}

Map c2f(const Network& net, Map in, int id, int blocks, bool residual = false) {
  const auto prefix = layer(id);
  const auto projected = silu(net, in, prefix + ".cv1");
  TELA_CHECK(projected.channels % 2 == 0 && blocks <= 4, "Invalid YOLO split shape");
  const int channels = projected.channels / 2;
  std::array<Map, 6> features{net.make(in.size, channels), net.make(in.size, channels)};
  if (!net.ctx.is_measuring()) {
    copy_channels(features[0], projected, 0, 0, channels, net.ctx.stream);
    copy_channels(features[1], projected, 0, channels, channels, net.ctx.stream);
  }
  for (int i = 0; i < blocks; ++i) {
    features[i + 2] = bottleneck(net, features[i + 1], std::format("{}.m.{}", prefix, i), residual);
  }
  const auto joined = net.concat(std::span(features).first(blocks + 2));
  return silu(net, joined, prefix + ".cv2");
}

Map sppf(const Network& net, Map in) {
  const auto one = silu(net, in, "model.9.cv1");
  const auto two = pool(net, one), three = pool(net, two), four = pool(net, three);
  return silu(net, net.concat(std::array{one, two, three, four}), "model.9.cv2");
}

std::array<Map, k_scales> features(const Network& net, Map x) {
  x = silu(net, x, layer(0), 2, 1);
  x = c2f(net, silu(net, x, layer(1), 2, 1), 2, 2, true);
  const auto small = c2f(net, silu(net, x, layer(3), 2, 1), 4, 4, true);
  const auto medium = c2f(net, silu(net, small, layer(5), 2, 1), 6, 4, true);
  const auto large = sppf(net, c2f(net, silu(net, medium, layer(7), 2, 1), 8, 2, true));
  const auto neck = c2f(net, net.concat(std::array{up(net, large), medium}), 12, 2);
  const auto out0 = c2f(net, net.concat(std::array{up(net, neck), small}), 15, 2);
  const auto out1 = c2f(net, net.concat(std::array{silu(net, out0, layer(16), 2, 1), neck}), 18, 2);
  const auto out2 = c2f(net, net.concat(std::array{silu(net, out1, layer(19), 2, 1), large}), 21, 2);
  return {out0, out1, out2};
}

Map prediction(const Network& net, Map feature, int branch, int scale) {
  const auto prefix = std::format("model.22.cv{}.{}", branch, scale);
  const auto x = silu(net, feature, prefix + ".0", 1, 1);
  return net.conv(silu(net, x, prefix + ".1", 1, 1), prefix + ".2");
}

Map proto(const Network& net, Map feature) {
  const auto x = silu(net, feature, "model.22.proto.cv1", 1, 1);
  const auto expanded = net.linear(x, "model.22.proto.expand");
  const auto out = net.make({x.size.h * 2, x.size.w * 2}, expanded.channels / 4);
  const auto& bias = net.weights.at("model.22.proto.upsample.bias");
  TELA_CHECK(expanded.channels % 4 == 0 && bias.shape == std::vector<std::int64_t>{out.channels},
           "Invalid YOLO mask prototype upsample shape");
  if (!net.ctx.is_measuring()) shuffle2(expanded, out, net.weights.device(bias), net.ctx.stream);
  return silu(net, silu(net, out, "model.22.proto.cv2", 1, 1), "model.22.proto.cv3");
}

struct Raw {
  std::array<std::vector<float>, k_scales> predictions;
  std::array<media::ImageSize, k_scales> shapes;
  std::vector<float> proto;
  media::ImageSize proto_size;
};

Raw forward(Head head, const Network& net, std::span<const float> pixels, media::ImageSize shape) {
  const auto f = features(net, upload(net, shape, pixels));
  Raw raw{};
  for (int i = 0; i < k_scales; ++i) {
    auto scope = net.ctx.scope();
    const auto box = prediction(net, f[i], 2, i), cls = prediction(net, f[i], 3, i);
    TELA_CHECK(box.channels == k_class_column && cls.channels == 1, "Invalid YOLO prediction head shape");
    Map joined{};
    if (head == Head::segmentation) {
      const auto coefficients = prediction(net, f[i], 4, i);
      TELA_CHECK(coefficients.channels == k_mask_coefficients, "Invalid YOLO mask coefficients shape");
      joined = net.concat(std::array{box, cls, coefficients});
    } else {
      joined = net.concat(std::array{box, cls});
    }
    raw.shapes[i] = joined.size;
    if (!net.ctx.is_measuring()) raw.predictions[i] = download(joined, net.ctx.stream);
  }
  if (head == Head::segmentation) {
    const auto prototypes = proto(net, f[0]);
    TELA_CHECK(prototypes.channels == k_mask_coefficients, "Invalid YOLO mask prototype channels");
    raw.proto_size = prototypes.size;
    if (!net.ctx.is_measuring()) raw.proto = download(prototypes, net.ctx.stream);
  }
  return raw;
}

float expectation(std::span<const float, k_dfl_bins> logits) {
  const float peak = *std::ranges::max_element(logits);
  float denominator = 0.f, numerator = 0.f;
  for (int j = 0; j < k_dfl_bins; ++j) {
    const auto value = std::exp(logits[j] - peak);
    numerator += j * value;
    denominator += value;
  }
  return numerator / denominator;
}

Box decode(const float* row, int x, int y, int stride) {
  const auto side = [&](int i) { return expectation(std::span<const float, k_dfl_bins>(row + i * k_dfl_bins, k_dfl_bins)); };
  const float l = x + .5f - side(0), t = y + .5f - side(1);
  const float r = x + .5f + side(2), b = y + .5f + side(3);
  const float cx = (l + r) * .5f * stride, cy = (t + b) * .5f * stride;
  const float w = (r - l) * .5f * stride, h = (b - t) * .5f * stride;
  return {cx - w, cy - h, cx + w, cy + h};
}

float overlap(Box a, Box b) {
  const float intersection = float(std::max(0., std::min(a.x1, b.x1) - std::max(a.x0, b.x0)) *
                                   std::max(0., std::min(a.y1, b.y1) - std::max(a.y0, b.y0)));
  const float area = float((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0));
  return intersection / (area - intersection);
}

struct Candidate { float score; Person person; };

std::vector<Person> suppress(const Raw& raw, Head head, Letterbox plan) {
  const bool mask = head == Head::segmentation;
  const float threshold = mask ? k_person_confidence : k_face_confidence;
  const int extra = mask ? k_mask_coefficients : 0;
  std::vector<Candidate> candidates;
  for (int i = 0; i < k_scales; ++i) {
    const auto [h, w] = raw.shapes[i];
    const auto& rows = raw.predictions[i];
    const int stride = plan.canvas.w / w;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const float* row = rows.data() + (std::size_t(y) * w + x) * (k_class_column + 1 + extra);
        const float score = 1.f / (1.f + std::exp(-row[k_class_column]));
        if (score > threshold) candidates.push_back({score, {decode(row, x, y, stride), {row + k_class_column + 1,
                                                                                       std::size_t(extra)}}});
      }
  }
  std::ranges::stable_sort(candidates, std::ranges::greater{}, &Candidate::score);
  std::vector<Person> keep;
  for (const auto& candidate : candidates) {
    if (std::ranges::any_of(keep, [&](const Person& old) { return overlap(candidate.person.box, old.box) > k_nms_iou; })) continue;
    keep.push_back(candidate.person);
    if (keep.size() == k_max_detections) break;
  }
  for (auto& person : keep) person.box = restore(person.box, plan);
  return keep;
}

Raw infer(Head head, media::Rgb8View image, Letterbox plan, const std::filesystem::path& path, Execution run) {
  TELA_CHECK(!path.empty(), "Krea face masks need the converted YOLO weights under facemask/");
  gpu::DeviceGuard guard(run.device);
  const auto pixels = letterbox(image, plan);
  Weights weights(path);
  return execute(weights, run, [&](const Network& net) { return forward(head, net, pixels, plan.canvas); });
}

}

std::vector<Box> detect(media::Rgb8View image, const std::filesystem::path& path, Execution run) {
  perf::Range range("face_detect");
  const auto plan = letterbox(image.size);
  const auto raw = infer(Head::detection, image, plan, path, run);
  std::vector<Box> boxes;
  for (const auto& result : suppress(raw, Head::detection, plan)) boxes.push_back(result.box);
  std::ranges::stable_sort(boxes, {}, [](Box box) { return box.x0 + box.x1; });
  return boxes;
}

std::vector<Plane> segment(media::Rgb8View image, const std::filesystem::path& path, Execution run) {
  perf::Range range("person_segment");
  const auto plan = letterbox(image.size);
  const auto raw = infer(Head::segmentation, image, plan, path, run);
  std::vector<Plane> masks;
  for (const auto& result : suppress(raw, Head::segmentation, plan)) {
    auto mask = retina(result, raw.proto, raw.proto_size, image.size);
    if (std::ranges::any_of(mask, [](auto pixel) { return pixel != 0; })) masks.push_back(std::move(mask));
  }
  return masks;
}

}
