#include "models/facemask/runtime.h"

#include "core/perf.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>

namespace tela::models::facemask {
namespace {

using Json = nlohmann::json;
constexpr int k_stages = 4;
constexpr float k_norm_epsilon = 1e-5f;

struct Config {
  std::array<int, k_stages> depths, heads, patch_sizes, strides, reduction;
  media::ImageSize input;
  std::array<float, 3> mean, deviation;
  double scale;
};

Config config(const Weights& weights) {
  const auto model = Json::parse(weights.metadata().at("config"));
  const auto processor = Json::parse(weights.metadata().at("processor"));
  TELA_CHECK(model.at("model_type") == "segformer" && model.at("hidden_act") == "gelu" &&
               model.at("reshape_last_stage") == true && processor.at("resample") == 2 &&
               processor.at("do_resize") == true && processor.at("do_rescale") == true &&
               processor.at("do_normalize") == true,
           "Unsupported face parser architecture or processor");
  auto sizes = [&](const char* key, int limit) {
    const auto values = model.at(key).get<std::array<int, k_stages>>();
    TELA_CHECK(std::ranges::all_of(values, [limit](int i) { return i > 0 && i <= limit; }),
             "Unsupported Segformer " + std::string(key));
    return values;
  };
  const auto shape = processor.at("size");
  const auto mean = processor.at("image_mean").get<std::array<float, 3>>();
  const auto deviation = processor.at("image_std").get<std::array<float, 3>>();
  const auto scale = processor.at("rescale_factor").get<double>();
  const media::ImageSize input{shape.at("height"), shape.at("width")};
  TELA_CHECK(input.h > 0 && input.h <= 512 && input.w > 0 && input.w <= 512 && std::isfinite(scale) && scale > 0 &&
               std::ranges::all_of(deviation, [](float v) { return std::isfinite(v) && v > 0; }),
           "Unsupported face parser input size or normalization");
  return {sizes("depths", 64), sizes("num_attention_heads", 16), sizes("patch_sizes", 7), sizes("strides", 4),
          sizes("sr_ratios", 8), input, mean, deviation, scale};
}

Map attend(const Network& net, Map q, Map k, Map v, int heads) {
  TELA_CHECK(q.channels % heads == 0 && k.channels == q.channels && v.channels == q.channels && k.size == v.size,
           "Invalid Segformer attention geometry");
  const auto joined = net.make(q.size, q.channels);
  const int d = q.channels / heads;
  auto scope = net.ctx.scope();
  const auto scores = net.ctx.alloc<float>(q.rows(), k.rows());
  if (!net.ctx.is_measuring()) {
    const float scale = 1.f / std::sqrt(float(d));
    const auto stream = net.ctx.stream;
    const auto [ws, bytes] = net.blas;
    for (int i = 0; i < heads; ++i) {
      linear::sgemm_rm(false, true, q.rows(), k.rows(), d, scale, q.data + i * d, q.channels, k.data + i * d,
                       k.channels, 0.f, scores.data, k.rows(), false, ws, bytes, stream);
      softmax(scores.data, q.rows(), k.rows(), stream);
      linear::sgemm_rm(false, false, q.rows(), d, k.rows(), 1.f, scores.data, k.rows(), v.data + i * d,
                       v.channels, 0.f, joined.data + i * d, joined.channels, false, ws, bytes, stream);
    }
  }
  return joined;
}

void attention(const Network& net, Map x, const std::string& layer, int heads, int reduction) {
  auto scope = net.ctx.scope();
  const auto in = net.norm(x, layer + ".layer_norm_1", k_norm_epsilon);
  const auto attn = layer + ".attention.self";
  const auto q = net.linear(in, attn + ".query");
  const auto kv = reduction > 1 ? net.norm(net.conv(in, attn + ".sr", reduction), attn + ".layer_norm", k_norm_epsilon) : in;
  const auto k = net.linear(kv, attn + ".key"), v = net.linear(kv, attn + ".value");
  const auto out = net.linear(attend(net, q, k, v, heads), layer + ".attention.output.dense");
  TELA_CHECK(out.channels == x.channels, "Invalid Segformer output projection");
  if (!net.ctx.is_measuring()) add(x, out, net.ctx.stream);
}

void mix(const Network& net, Map x, const std::string& layer) {
  auto scope = net.ctx.scope();
  const auto in = net.norm(x, layer + ".layer_norm_2", k_norm_epsilon);
  const auto expand = net.linear(in, layer + ".mlp.dense1");
  const auto spatial = net.depthwise(expand, layer + ".mlp.dwconv.dwconv");
  if (!net.ctx.is_measuring()) norm::gelu_exact(spatial.data, spatial.elements(), net.ctx.stream);
  const auto out = net.linear(spatial, layer + ".mlp.dense2");
  TELA_CHECK(out.channels == x.channels, "Invalid Segformer MLP output shape");
  if (!net.ctx.is_measuring()) add(x, out, net.ctx.stream);
}

Map encode(const Network& net, Map in, int stage, const Config& cfg) {
  const auto suffix = std::to_string(stage);
  const auto embed = "segformer.encoder.patch_embeddings." + suffix;
  const auto projected = net.conv(in, embed + ".proj", cfg.strides[stage], cfg.patch_sizes[stage] / 2);
  const auto x = net.norm(projected, embed + ".layer_norm", k_norm_epsilon);
  for (int i = 0; i < cfg.depths[stage]; ++i) {
    const auto layer = std::format("segformer.encoder.block.{}.{}", stage, i);
    attention(net, x, layer, cfg.heads[stage], cfg.reduction[stage]);
    mix(net, x, layer);
  }
  return net.norm(x, "segformer.encoder.layer_norm." + suffix, k_norm_epsilon);
}

Map decode(const Network& net, std::span<const Map, k_stages> stages) {
  std::array<Map, k_stages> planes{};
  for (int i = 0; i < k_stages; ++i) {
    const auto proj = net.linear(stages[i], std::format("decode_head.linear_c.{}.proj", i));
    auto& dst = planes[k_stages - 1 - i];
    dst = net.make(stages.front().size, proj.channels);
    if (!net.ctx.is_measuring()) bilinear(proj, dst, net.ctx.stream);
  }
  const auto mixed = net.conv(net.concat(planes), "decode_head.linear_fuse");
  if (!net.ctx.is_measuring()) relu(mixed, net.ctx.stream);
  return net.conv(mixed, "decode_head.classifier");
}

Plane classify(const Network& net, const Config& cfg, std::span<const float> input, media::ImageSize size) {
  auto scope = net.ctx.scope();
  auto x = upload(net, cfg.input, input);
  std::array<Map, k_stages> stages{};
  for (int i = 0; i < k_stages; ++i) x = stages[i] = encode(net, x, i, cfg);
  const auto logits = decode(net, stages);
  TELA_CHECK(logits.channels <= 255, "Invalid Segformer number of labels");
  const auto classes = net.ctx.alloc<std::uint8_t>(size.h, size.w);
  if (net.ctx.is_measuring()) return {};
  argmax(logits, size, classes.data, net.ctx.stream);
  Plane labels(std::size_t(size.h) * size.w);
  CUDA_CHECK(cudaMemcpyAsync(labels.data(), classes.data, labels.size(), cudaMemcpyDeviceToHost, net.ctx.stream));
  gpu::sync_download(net.ctx.stream);
  return labels;
}

}

std::vector<Plane> labels(media::Rgb8View image, std::span<const engine::PixelBox> crops,
                          const std::filesystem::path& path, Execution run) {
  perf::Range range("face_parse");
  TELA_CHECK(!path.empty(), "Krea face masks need the converted Segformer weights under facemask/");
  TELA_CHECK(!crops.empty() && crops.size() <= 2, "Segformer needs one or two face crops");
  gpu::DeviceGuard guard(run.device);
  Weights weights(path);
  const auto cfg = config(weights);
  std::vector<std::vector<float>> inputs;
  for (auto crop : crops) inputs.push_back(normalize(image, crop, cfg.input, cfg.scale, cfg.mean, cfg.deviation));
  return execute(weights, run, [&](const Network& net) {
    std::vector<Plane> planes;
    for (std::size_t i = 0; i < crops.size(); ++i)
      planes.push_back(classify(net, cfg, inputs[i], {crops[i].h, crops[i].w}));
    return planes;
  });
}

}
