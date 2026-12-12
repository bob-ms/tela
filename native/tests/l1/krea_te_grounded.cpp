#include "check.h"
#include "core/cuda_raii.h"
#include "models/krea/text.h"
#include "models/qwen3vl/qwen3vl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>

namespace {
using namespace tela;
namespace krea = models::krea;

double distance(const Safetensors& oracle, const std::string& key, std::span<const __nv_bfloat16> actual) {
  const auto expected = check::read<float>(oracle, key);
  check::require(actual.size() == expected.size(), key + ": shape mismatch");
  double err = 0., norm = 0.;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double want = expected[i], delta = double(__bfloat162float(actual[i])) - want;
    err += delta * delta;
    norm += want * want;
  }
  return std::sqrt(err / norm);
}

bool run_case(text_encoder::Encoder& encoder, const std::filesystem::path& root, const std::string& caption,
              const std::string& name, const nlohmann::json& meta, int pictures, cudaStream_t stream) {
  const Safetensors oracle(root / (name + ".safetensors")), fp32(root / (name + "-fp32.safetensors"));
  std::array<std::vector<float>, 2> rgb;
  std::array<media::RgbView, 2> views;
  for (int i = 0; i < pictures; ++i) {
    const auto key = "rgb" + std::to_string(i);
    const auto& dims = oracle.at(key).shape;
    const auto bytes = check::read<std::uint8_t>(oracle, key);
    rgb[i].resize(bytes.size());
    std::ranges::transform(bytes, rgb[i].begin(), [](auto b) { return b / 255.f; });
    views[i] = {rgb[i], {int(dims.at(0)), int(dims.at(1))}};
  }
  text_encoder::VisionFeatures vision;
  const auto start = std::chrono::steady_clock::now();
  const auto out = krea::encode(encoder, caption, std::span(views).first(pictures), meta.at("grounding_px"), stream, &vision);
  std::printf("%s encode %.3f s\n", name.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  check::require(out.layout.ids == check::read<std::int32_t>(oracle, "ids"), name + ": token IDs differ");
  check::require(out.layout.conditioning_begin == meta.at("conditioning_begin").get<std::size_t>(), name + ": prefix length");
  const auto& bars = meta.at("fp32_rel_l2");
  bool within_bars = true;
  const auto compare = [&](const std::string& key, std::span<const __nv_bfloat16> actual) {
    const double rel = distance(oracle, key, actual), ref = distance(fp32, key, actual);
    const double bar = bars.at(key).get<double>();
    std::printf("%s rel_l2=%.7f bar=%.7f vs_fp32=%.7f\n", key.c_str(), rel, bar, ref);
    within_bars &= rel <= bar;
  };
  compare("merged", vision.merged);
  compare("deepstack0", vision.deepstack[0]);
  compare("deepstack1", vision.deepstack[1]);
  compare("deepstack2", vision.deepstack[2]);
  compare("taps", out.taps);
  return within_bars;
}
}

int main() {
  return check::run("krea_te_grounded", [] {
    const auto root = check::data("goldens/krea/stage2/te/manifest.json").parent_path();
    std::ifstream manifest(root / "manifest.json"), prompt(root / "caption.txt");
    const auto cases = nlohmann::json::parse(manifest).at("cases");
    const std::string caption(std::istreambuf_iterator<char>(prompt), {});
    const auto weights = check::data(std::string("krea/") + std::string(krea::k_grounded_encoder));
    const gpu::Stream stream(cudaStreamNonBlocking);
    const auto encoder = text_encoder::open(weights, check::repo("native/assets/qwen2-tokenizer"),
        {.precision = text_encoder::WeightPrecision::bf16, .load_vision = true, .spill_dir = {}, .plato_key = {}});
    const auto& cfg = text_encoder::config(*encoder);
    check::require(cfg.vision_blocks == 24 && cfg.vision_head_dim == 64 && cfg.deepstack_count == 3 &&
                   cfg.deepstack_blocks == std::array{5, 11, 17, 0}, "stock 4B vision configuration");
    const bool single = run_case(*encoder, root, caption, "k2-1024", cases.at("k2-1024"), 1, stream);
    const bool dual = run_case(*encoder, root, caption, "k2-two-768", cases.at("k2-two-768"), 2, stream);
    check::require(single && dual, "grounded encoding exceeds measured Comfy oracle perturbation");
  });
}
