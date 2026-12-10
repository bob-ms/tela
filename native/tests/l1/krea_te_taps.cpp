#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "krea_k1.h"
#include "models/krea/text.h"
#include "models/qwen3vl/qwen3vl.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

namespace {

namespace krea = h3::models::krea;
namespace te = h3::text_encoder;
namespace fs = std::filesystem;
constexpr auto k_stage = "goldens/krea/stage0";
constexpr auto k_scene_te = "krea/Huihui-Qwen3-VL-4B-Instruct-abliterated_";

nlohmann::json te_bar(const fs::path& path) {
  if (!fs::exists(path)) return {};
  std::ifstream in(path);
  const auto report = nlohmann::json::parse(in);
  if (!report.contains("observed_spread") || !report["observed_spread"].contains("te")) return {};
  return report["observed_spread"]["te"];
}

bool measure(std::string_view mode, const fs::path& model, const h3::TensorView& oracle,
             const nlohmann::json& bar, cudaStream_t stream) {
  const auto encoder = te::open(model, check::repo("native/assets/qwen2-tokenizer"), {.load_vision = false});
  const auto& cfg = te::config(*encoder);
  check::require(cfg.hidden == krea::Config::text_width && cfg.layers == 36 && cfg.q_heads == 32 &&
                     cfg.kv_heads == 8 && cfg.ffn == 9728,
                 "expected Qwen3-VL-4B text configuration");
  const auto states = krea::encode(*encoder, krea_k1::prompt, stream);
  const auto* ref = reinterpret_cast<const float*>(oracle.data);
  const std::size_t layer_elems = std::size_t(oracle.shape[2]) * cfg.hidden;
  check::require(states.size() == krea::k_text_taps.size() * layer_elems, "K1 taps shape mismatch");
  for (std::size_t i = 0; i < krea::k_text_taps.size(); ++i) {
    const auto p = test_gpu::compare_parity(states.data() + i * layer_elems, ref + i * layer_elems, layer_elems, true);
    std::printf("%.*s tap %2d relative_l2=%.9g cosine=%.9g\n", int(mode.size()), mode.data(), krea::k_text_taps[i],
                p.rel_l2, p.cosine);
  }
  const auto p = test_gpu::compare_parity(states.data(), ref, states.size(), true);
  std::printf("%.*s aggregate relative_l2=%.9g cosine=%.9g max_abs=%.9g\n",
              int(mode.size()), mode.data(), p.rel_l2, p.cosine, p.max_abs);
  if (bar.empty()) return true;
  const bool inside = p.rel_l2 <= bar.at("relative_l2").get<double>() &&
                      p.cosine >= bar.at("cosine").get<double>() && p.max_abs <= bar.at("max_abs").get<double>();
  std::printf("%.*s %s TE bar\n", int(mode.size()), mode.data(), inside ? "inside" : "outside");
  return inside;
}

}

int main(int argc, char** argv) {
  return check::run("krea_te_taps", [&] {
    const bool bf16_only = argc == 2 && std::string_view(argv[1]) == "--bf16-only";
    check::require(argc == 1 || bf16_only, "usage: test_krea_te_taps [--bf16-only]");
    const auto golden = check::data(fs::path(k_stage) / "2816x1584-base/dump/te.safetensors");
    const auto bf16 = check::data(std::string(k_scene_te) + "bf16.safetensors");
    const h3::Safetensors file(golden);
    const auto& oracle = h3::expect_tensor(file, "taps", h3::Dtype::f32,
        {1, krea::Config::text_layers, std::ssize(krea_k1::ids) - krea_k1::conditioning_begin, krea::Config::text_width});
    const auto bar = te_bar(check::data_root() / k_stage / "bars/bars.json");
    test_gpu::require_cuda();
    auto stream = h3::gpu::Stream::create(true, true);
    if (bar.empty()) std::puts("TE bar unavailable; reporting measurements only");
    else std::printf("TE bar %s\n", bar.dump().c_str());
    const bool bf16_pass = measure("bf16", bf16, oracle, bar, stream);
    bool int8_pass = true;
    if (!bf16_only) {
      const auto int8 = check::data(std::string(k_scene_te) + "int8_convrot.safetensors");
      int8_pass = measure("int8", int8, oracle, bar, stream);
    }
    check::require(bf16_pass && int8_pass, "K1 taps outside the stage-0 TE bar");
  });
}
