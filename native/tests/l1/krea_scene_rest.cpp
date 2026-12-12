#include "core/cuda_raii.h"
#include "krea_frame.h"
#include "krea_k1.h"
#include "krea_rest_bars.h"
#include "models/krea/config.h"
#include "models/krea/options.h"
#include "models/krea/scene.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace krea = tela::models::krea;
using tela::Safetensors;
using tela::read_as;
using Json = nlohmann::json;
using Bf16 = __nv_bfloat16;

using krea_frame::Canvas;
using krea_frame::FrameBar;
using krea_frame::compare_rgb;

template<class T>
test_gpu::Parity compare(const char* label, std::span<const T> got, const std::vector<T>& ref) {
  check::require(got.size() == ref.size() && !ref.empty(), "unexpected parity shape");
  const auto metrics = test_gpu::compare_parity(got.data(), ref.data(), got.size(), true);
  std::printf("%s rel_l2=%.9g cosine=%.9g max_abs=%.9g\n", label, metrics.rel_l2, metrics.cosine, metrics.max_abs);
  return metrics;
}


constexpr int k_rest_steps = krea::Config::scene_steps - 1;

struct Oracle {
  std::vector<float> seam, final;
  std::vector<Bf16> conditioning;
  std::array<std::vector<Bf16>, k_rest_steps> inputs, velocities;
  std::array<float, k_rest_steps> timesteps{};

  explicit Oracle(const fs::path& dump)
      : seam(read_as<float>(Safetensors(dump / "first/sampler.safetensors"), "output")),
        final(read_as<float>(Safetensors(dump / "rest/sampler.safetensors"), "output")) {
    for (int step = 0; step < k_rest_steps; ++step) {
      const Safetensors file(dump / "rest" / std::format("dit-{:03}.safetensors", step));
      inputs[step] = read_as<Bf16>(file, "x");
      velocities[step] = read_as<Bf16>(file, "output");
      timesteps[step] = read_as<float>(file, "timestep").at(0);
      check::require(timesteps[step] == read_as<float>(file, "sigma").at(0), "sigma and DiT timestep differ");
      const auto context = read_as<Bf16>(file, "context");
      if (step == 0) conditioning = context;
      else check::require(std::ranges::equal(conditioning, context), "conditioning changes within the rest pass");
    }
  }
};

bool compare_forwards(krea::Scene& scene, const krea::SceneRequest& request, const Oracle& oracle,
                      std::span<const Bf16> context, krea_rest_bars::Bar bar, cudaStream_t stream) {
  std::array<krea::SceneStep, k_rest_steps> steps;
  for (int i = 0; i < k_rest_steps; ++i) steps[i] = {oracle.timesteps[i], oracle.inputs[i]};
  bool pass = true;
  int evaluated = 0;
  const auto observe = [&](int step, float sigma, std::span<const Bf16> x, std::span<const Bf16> velocity) {
    const int index = step - 1;
    check::require(index == evaluated++ && sigma == oracle.timesteps.at(index), "isolated step timestep or order");
    check::require(std::ranges::equal(x, oracle.inputs.at(index)), "isolated step did not take the oracle input");
    std::printf("step %d sigma=%.9g ", step, double(sigma));
    const auto p = compare("velocity", velocity, oracle.velocities.at(index));
    if (!bar.contains(p.rel_l2, p.cosine)) {
      std::printf("step %d exceeds the plain DiT bar\n", step);
      pass = false;
    }
  };
  (void)scene.render(request, stream, {}, {oracle.seam, observe, context, steps});
  check::require(evaluated == k_rest_steps, "isolated step count");
  return pass;
}

bool compare_trajectory(krea::Scene& scene, const krea::SceneRequest& req, const Oracle& oracle,
                        const fs::path& dump, FrameBar bar, cudaStream_t stream) {
  int next = 1;
  const auto observe = [&](int step, float sigma, std::span<const Bf16> x, std::span<const Bf16> velocity) {
    check::require(step == next++ && sigma == oracle.timesteps.at(step - 1), "trajectory step timestep or order");
    std::printf("step %d sigma=%.9g\n", step, double(sigma));
    const auto input = compare("  input", x, oracle.inputs.at(step - 1));
    if (step == 1) check::require(input.max_abs == 0., "captured seam re-entry differs from ComfyUI");
    compare("  output", velocity, oracle.velocities.at(step - 1));
  };
  const auto got = scene.render(req, stream, {}, {oracle.seam, observe});
  check::require(next == krea::Config::scene_steps, "rest pass step count");
  compare("final latent", std::span<const float>(got.latent), oracle.final);
  std::printf("encode=%.2f ms sample=%.2f ms decode=%.2f ms planned peak=%.2f MiB\n", got.encode_ms, got.sample_ms,
              got.decode_ms, double(got.peak_bytes) / (1 << 20));
  return compare_rgb(got, dump / "render.png", bar);
}

bool run_case(krea::Scene& scene, Canvas size, const fs::path& root, const Json& spread, FrameBar frame, cudaStream_t stream) {
  const auto name = std::format("{}x{}-base", size.width, size.height);
  const auto dump = root / name / "dump";
  const Oracle oracle(dump);
  const krea::SceneRequest req{size.width, size.height, 7, krea_k1::prompt, dump / "noise.safetensors", {}, {}};
  const auto dit_bar = krea_rest_bars::for_case(spread, name);
  std::printf("%s fixed-input forwards with oracle conditioning\n", name.c_str());
  const bool component_pass = compare_forwards(scene, req, oracle, oracle.conditioning, dit_bar, stream);
  std::printf("%s fixed-input forwards with native conditioning\n", name.c_str());
  const bool native_pass = compare_forwards(scene, req, oracle, {}, dit_bar, stream);
  std::printf("%s native conditioning %s the plain DiT bar\n", name.c_str(), native_pass ? "within" : "outside");
  std::printf("%s native trajectory\n", name.c_str());
  return compare_trajectory(scene, req, oracle, dump, frame, stream) && component_pass;
}

}

int main() {
  return test_gpu::run("krea_scene_rest", [] {
    const auto goldens = check::data("goldens/krea/stage0");
    const char* checkpoint = std::getenv("KREA_DIT_WEIGHTS");
    if (!checkpoint) throw check::Skip{"set KREA_DIT_WEIGHTS"};
    const auto bars = Json::parse(std::ifstream(goldens / "bars/bars.json"));
    const auto spread = Json::parse(std::ifstream(goldens / "bars/rest-forward-spread.json"));
    const auto& image = bars.at("observed_spread").at("image");
    const FrameBar frame{image.at("psnr_db").get<double>(), image.at("ssim").get<double>()};
    auto stream = tela::gpu::Stream::create(true, true);
    const char* encoder = std::getenv("KREA_TE_WEIGHTS");
    const auto te = encoder ? fs::path(encoder) :
        check::data(fs::path("krea") / krea::k_scene_encoder);
    krea::Scene scene({checkpoint, te, check::repo("native/assets/qwen2-tokenizer"),
                      check::model("vae/qwen_image_vae.safetensors")});
    const auto filter = tela::os::env_var("KREA_SCENE_CASE");
    check::require(filter.empty() || filter == "1632x1264-base" || filter == "2816x1584-base", "no scene rest case selected");
    const bool small = filter == "2816x1584-base" || run_case(scene, {1632, 1264}, goldens, spread, frame, stream);
    const bool large = filter == "1632x1264-base" || run_case(scene, {2816, 1584}, goldens, spread, frame, stream);
    check::require(small && large, "scene rest pass exceeded the frozen stage-0 bars");
  });
}
