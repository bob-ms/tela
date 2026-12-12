#include "core/cuda_raii.h"
#include "engine/image_edit_parse.h"
#include "krea_frame.h"
#include "models/krea/config.h"
#include "models/krea/scene.h"
#include "models/krea/text.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <fstream>

namespace {

namespace fs = std::filesystem;
namespace krea = tela::models::krea;
using tela::Safetensors;
using tela::read_as;
using Bf16 = __nv_bfloat16;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
constexpr int k_steps = krea::Config::regional_steps;
constexpr int k_caption_start = 578;

Json read(const fs::path& path) { return Json::parse(std::ifstream(path)); }

struct Bar {
  double rel_l2, cosine, max_abs;

  explicit Bar(const Json& bar) : rel_l2(bar.at("relative_l2")), cosine(bar.at("cosine")), max_abs(bar.at("max_abs")) {}
  Bar(double l2, double cos, double abs) : rel_l2(l2), cosine(cos), max_abs(abs) {}

  bool contains(const test_gpu::Parity& p) const {
    return p.rel_l2 <= rel_l2 && p.cosine >= cosine && p.max_abs <= max_abs;
  }
};

Bar forward_bar(const fs::path& root) {
  const auto file = fs::path("regional-forward-spread.json");
  const auto all = root / "bars" / file;
  const auto bar = read(fs::is_regular_file(all) ? all : root / "bars-first" / file)
                      .at("observed_spread").at("dit_regional");
  return Bar(bar);
}

struct Fixture {
  tela::engine::Picture scene;
  tela_picture source;
  tela::engine::Edits edits;
  int width, height;
  std::uint64_t seed;

  Fixture(const fs::path& dir, bool routing) {
    const auto recipe = read(dir / "inputs.json").at("recipe");
    const auto image = fs::path(recipe.at("scene").get<std::string>()).filename();
    scene = tela::engine::read_picture(check::data("goldens/krea/canonical" / image));
    source = {scene.rgb.data(), scene.width, scene.height, 0., 0};
    width = recipe.at("width");
    height = recipe.at("height");
    seed = recipe.at("seed");
    edits = tela::engine::parse_edits({{"regions", recipe.at("characters")}, {"description", recipe.at("description")},
                             {"crop", recipe.at("crop")}, {"routing", routing}}, width, 1);
    for (auto& region : edits.regions)
      region.look.lora = check::model("loras" / fs::path(region.look.lora)).string();
  }
};

struct Oracle {
  std::vector<float> reference;
  std::vector<Bf16> conditioning;
  std::array<std::vector<Bf16>, k_steps> inputs, velocities;
  std::array<krea::SceneStep, k_steps> steps;

  explicit Oracle(const fs::path& dump)
      : reference(read_as<float>(Safetensors(dump / "scene.safetensors"), "normalised")) {
    for (int step = 0; step < k_steps; ++step) {
      const Safetensors file(dump / "rest" / std::format("dit-{:03}.safetensors", step));
      inputs[step] = read_as<Bf16>(file, "x");
      velocities[step] = read_as<Bf16>(file, "output");
      const auto timestep = read_as<float>(file, "timestep").at(0);
      check::require(timestep == read_as<float>(file, "sigma").at(0), "sigma and DiT timestep differ");
      steps[step] = {timestep, inputs[step]};
      auto context = read_as<Bf16>(file, "context");
      if (step == 0) conditioning = std::move(context);
      else check::require(std::ranges::equal(conditioning, context), "conditioning changes within regional sampling");
    }
  }
};

void compare_identity(std::span<const Bf16> velocity, const fs::path& dir) {
  const auto bars = dir.parent_path() / "bars";
  const auto same_card = bars / "P5" / dir.filename() / "rest/dit-000.safetensors";
  const auto rounding = bars / "identity-edit-rounding.json";
  if (!fs::is_regular_file(same_card) || !fs::is_regular_file(rounding)) return;
  const Bar p2(read(rounding).at("observed_spread").at("dit_lora"));
  const auto folded = read_as<Bf16>(Safetensors(same_card), "output");
  check::require(velocity.size() == folded.size(), "identity-fold diagnostic velocity shape mismatch");
  const auto p = test_gpu::compare_parity(velocity.data(), folded.data(), velocity.size(), true);
  std::printf("step 0 vs 5090 fold rel_l2=%.9g cosine=%.9g max_abs=%.9g; P2 %.9g / %.9g / %.9g\n",
              p.rel_l2, p.cosine, p.max_abs, p2.rel_l2, p2.cosine, p2.max_abs);
}

bool compare_forwards(krea::Scene& scene, const krea::RegionalRequest& req, const Oracle& oracle,
                      const fs::path& dir, Bar bar, cudaStream_t stream) {
  int evaluated = 0;
  Bar worst{0., 1., 0.};
  bool pass = true;
  const auto observe = [&](int step, float sigma, std::span<const Bf16> x, std::span<const Bf16> velocity) {
    const auto& ref = oracle.velocities.at(step);
    check::require(step == evaluated++ && sigma == oracle.steps.at(step).timestep &&
                       std::ranges::equal(x, oracle.inputs.at(step)), "regional teacher-forced timestep or input mismatch");
    check::require(ref.size() == velocity.size(), "regional velocity shape mismatch");
    const auto p = test_gpu::compare_parity(velocity.data(), ref.data(), ref.size(), true);
    std::printf("step %d sigma=%.9g rel_l2=%.9g cosine=%.9g max_abs=%.9g\n", step, double(sigma), p.rel_l2, p.cosine, p.max_abs);
    worst = {std::max(worst.rel_l2, p.rel_l2), std::min(worst.cosine, p.cosine), std::max(worst.max_abs, p.max_abs)};
    pass = bar.contains(p) && pass;
    if (step == 0 && dir.filename() == "k2-lf1-s7") compare_identity(velocity, dir);
  };
  scene.render(req, stream, {}, {.observe = observe, .conditioning = oracle.conditioning, .inputs = oracle.steps,
                                 .reference = oracle.reference, .caption_start = k_caption_start});
  check::require(evaluated == k_steps, "regional forward count");
  std::printf("worst rel_l2=%.9g (max %.9g) cosine=%.9g (min %.9g) max_abs=%.9g (max %.9g) %s\n",
              worst.rel_l2, bar.rel_l2, worst.cosine, bar.cosine, worst.max_abs, bar.max_abs, pass ? "PASS" : "FAIL");
  return pass;
}

void save_panel(const tela::engine::RenderResult& got, const fs::path& golden, const fs::path& out) {
  const auto expected = tela::engine::read_picture(golden);
  check::require(got.width == expected.width && got.height == expected.height, "comparison frame dimensions");
  const auto stride = std::size_t(got.width) * 3;
  std::vector<std::uint8_t> panel(2 * stride * got.height);
  for (int row = 0; row < got.height; ++row) {
    std::copy_n(expected.rgb.data() + row * stride, stride, panel.data() + row * stride * 2);
    std::copy_n(got.frames.data() + row * stride, stride, panel.data() + (2 * row + 1) * stride);
  }
  fs::create_directories(out.parent_path());
  tela_outputs image{};
  image.frames = panel.data();
  image.width = 2 * got.width;
  image.height = got.height;
  image.frame_count = 1;
  tela::engine::write_image(image, out);
}

tela::engine::RenderResult timed_render(krea::Scene& scene, const krea::RegionalRequest& req, cudaStream_t stream,
                                     const char* phase) {
  const auto start = Clock::now();
  auto got = scene.render(req, stream);
  const double wall_s = std::chrono::duration<double>(Clock::now() - start).count();
  std::printf("%s wall=%.3f s encode=%.3f s sample=%.3f s decode=%.3f s planned_peak=%.1f MiB\n",
              phase, wall_s, got.encode_ms / 1000., got.sample_ms / 1000., got.decode_ms / 1000.,
              double(got.peak_bytes) / (1 << 20));
  return got;
}

bool run_case(krea::Scene& scene, const fs::path& dir, const krea::Lora& identity, Bar bar, krea_frame::FrameBar frame,
              bool routed, bool profile, cudaStream_t stream) {
  const auto fixture_dir = routed ? dir.parent_path().parent_path() / dir.filename() : dir;
  const Fixture fixture(fixture_dir, routed);
  const auto dump = dir / "dump";
  krea::RegionalRequest req{fixture.width, fixture.height, fixture.seed, fixture.source, fixture.edits,
                            {}, {}, identity};
  std::printf("%s routing=%s\n", dir.filename().string().c_str(), routed ? "on" : "off");
  if (profile) {
    const auto cold = timed_render(scene, req, stream, "cold");
    const auto warm = timed_render(scene, req, stream, "warm");
    check::require(cold.frames == warm.frames, "warm regional render differs from cold");
    return true;
  }
  const auto manifest = read(dir / "manifest.json");
  check::require(manifest.at("runs").at("dump").at("v12_routing_active") == routed, "incorrect routing oracle");
  if (!routed) {
    check::require(manifest.at("routing_ablation_changed_rgb8") == false, "deployed routing ablation changed RGB8");
    check::require(tela::engine::read_picture(dir / "exact/render.png").rgb ==
                       tela::engine::read_picture(dir / "routing-off/render.png").rgb, "deployed ablation differs from exact");
  }
  const Oracle oracle(dump);
  req.noise = dump / "noise.safetensors";
  const bool forwards = compare_forwards(scene, req, oracle, dir, bar, stream);
  const auto got = timed_render(scene, req, stream, "free-running");
  const auto golden = dir / "exact/render.png";
  if (const auto out = tela::os::env_var("KREA_COMPARE_OUT"); !out.empty())
    save_panel(got, golden, fs::path(out) / (dir.filename().string() + ".png"));
  return krea_frame::compare_rgb(got, golden, frame) && forwards;
}

}

int main() {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  return test_gpu::run("krea_regional_keyframe", [] {
    const auto root = check::data("goldens/krea/stage2");
    const auto mode = tela::os::env_var("KREA_REGIONAL_MODE");
    const bool routed = mode == "routed" || mode == "profile-routed";
    const bool profile = mode == "profile" || mode == "profile-routed";
    const auto bar = forward_bar(root);
    const auto image = read(check::data("goldens/krea/stage0/bars/bars.json")).at("observed_spread").at("image");
    const krea_frame::FrameBar frame{image.at("psnr_db"), image.at("ssim")};
    const auto checkpoint = check::model("diffusion_models/Krea 2/realistic/SICK_OLLIE_Krea2-int8_convrot.safetensors");
    const krea::Lora identity{check::model("loras/Krea 2/krea2_identity_edit_v1_2.safetensors"), krea::Config::identity_strength};
    auto stream = tela::gpu::Stream::create(true, true);
    krea::Scene scene({checkpoint, {}, check::repo("native/assets/qwen2-tokenizer"),
                       check::model("vae/qwen_image_vae.safetensors"), 0, 0,
                       check::data(fs::path("krea") / krea::k_grounded_encoder)});
    const auto filter = tela::os::env_var("KREA_REGIONAL_CASE");
    const auto cases = routed ? root / "routed-diagnostic" : root;
    int evaluated = 0;
    bool pass = true;
    for (const auto* name : {"k2-lf1-s7", "k3-lf2b-s7", "k2-lf1-s23", "k3-lf2b-s23"}) {
      if ((!filter.empty() && filter != name) || (routed && std::string_view(name).ends_with("s23"))) continue;
      pass = run_case(scene, cases / name, identity, bar, frame, routed, profile, stream) && pass;
      ++evaluated;
    }
    check::require(evaluated > 0, "no Stage 2 cases selected");
    check::require(pass, "regional keyframe exceeded the measured Stage 2 bars");
  });
}
