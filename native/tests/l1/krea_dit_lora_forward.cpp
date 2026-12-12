#include "core/safetensors.h"
#include "models/krea/config.h"
#include "models/krea/dit.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace krea = tela::models::krea;
using Bf16 = __nv_bfloat16;
using Json = nlohmann::json;
constexpr std::size_t k_mib = 1 << 20;

struct Case {
  std::string_view name, dump;
  bool first;
  bool realism = false;
  bool worst_set = false;
};

constexpr Case k_cases[] = {
    {"1632x1264-rediverse", "stage0/1632x1264-base/dump/first", true},
    {"2816x1584-rediverse", "stage0/2816x1584-base/dump/first", true},
    {"1632x1264-realism-first", "stage0/1632x1264-realism/dump/first", true, true},
    {"1632x1264-realism-rest", "stage0/1632x1264-realism/dump/rest", false, true},
    {"2816x1584-realism-first", "stage0/2816x1584-realism/dump/first", true, true},
    {"2816x1584-realism-rest", "stage0/2816x1584-realism/dump/rest", false, true},
    {"b3rt0", "stage1/b3rt0/dump/rest", false},
    {"mercy", "stage1/mercy/dump/rest", false},
    {"1632x1264-worst-set", "stage0/1632x1264-realism/dump/first", true, true, true},
    {"2816x1584-worst-set", "stage0/2816x1584-realism/dump/first", true, true, true},
};

struct Options {
  fs::path checkpoint, goldens, loras;
  std::string_view selected;
  std::size_t budget_bytes = 0;
};

Options parse(int argc, char** argv) {
  Options opts;
  if (const char* root = std::getenv("H3_DATA")) opts.goldens = fs::path(root) / "goldens/krea";
  if (const char* path = std::getenv("KREA_DIT_WEIGHTS")) opts.checkpoint = path;
  if (const char* root = std::getenv("KREA_LORA_ROOT")) opts.loras = root;
  for (int i = 1; i < argc; ++i) {
    const std::string_view flag(argv[i]);
    check::require(i + 1 < argc, "missing argument for " + std::string(flag));
    const std::string_view value(argv[++i]);
    if (flag == "--case") opts.selected = value;
    else if (flag == "--vram-budget") {
      unsigned mib = 0;
      const auto end = value.data() + value.size();
      const auto [p, error] = std::from_chars(value.data(), end, mib);
      check::require(p == end && error == std::errc{} && mib > 0, "invalid budget in MiB");
      opts.budget_bytes = std::size_t(mib) * k_mib;
    } else throw std::runtime_error("unknown option: " + std::string(flag));
  }
  return opts;
}

void compare(std::string_view name, std::span<const Bf16> got, std::span<const Bf16> expected, const Json& bar) {
  check::require(got.size() == expected.size(), "velocity size mismatch");
  double diff_sq = 0., got_sq = 0., expected_sq = 0., dot = 0., max_abs = 0.;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = float(got[i]), b = float(expected[i]);
    diff_sq += (a - b) * (a - b);
    got_sq += a * a;
    expected_sq += b * b;
    dot += a * b;
    max_abs = std::max(max_abs, std::abs(a - b));
  }
  check::require(got_sq > 0. && expected_sq > 0. && std::isfinite(got_sq) && std::isfinite(expected_sq),
                 "velocity must be finite and nonzero");
  const double rel_l2 = std::sqrt(diff_sq / expected_sq), cosine = dot / std::sqrt(got_sq * expected_sq);
  std::printf("%.*s relative_l2=%.9g cosine=%.9g max_abs=%.9g\n", static_cast<int>(name.size()), name.data(),
              rel_l2, cosine, max_abs);
  check::require(rel_l2 <= bar.at("relative_l2").get<double>() && cosine >= bar.at("cosine").get<double>() &&
                     max_abs <= bar.at("max_abs").get<double>(), "velocity exceeds the frozen LoRA'd DiT bar");
}

void test_case(const Options& opts, const Case& item, krea::Dit& dit, cudaStream_t stream, const Json& bar) {
  using namespace tela;
  const Safetensors golden(opts.goldens / item.dump / "dit-000.safetensors");
  const auto& latent = golden.at("x");
  const auto& context = golden.at("context");
  check::require(latent.shape.size() == 5 && context.shape.size() == 3, "unexpected Krea dump ranks");
  const int height = static_cast<int>(latent.shape[3]), width = static_cast<int>(latent.shape[4]);
  const int text = static_cast<int>(context.shape[1]);
  expect_tensor(golden, "x", Dtype::bf16, {1, krea::Config::latent_channels, 1, height, width});
  expect_tensor(golden, "context", Dtype::bf16, {1, text, krea::Config::text_layers * krea::Config::text_width});
  expect_tensor(golden, "output", Dtype::bf16, latent.shape);
  expect_tensor(golden, "timestep", Dtype::f32, {1});
  const auto timesteps = read_as<float>(golden, "timestep");
  test_gpu::DeviceBuf<Bf16> x(read_as<Bf16>(golden, "x")), ctx(read_as<Bf16>(golden, "context")), out(x.count);
  std::vector<krea::Lora> shared;
  if (item.realism) shared.push_back({opts.loras / "style/Krea2-realism-V2.safetensors", 0.8f});
  if (item.name == "b3rt0" || item.worst_set)
    shared.push_back({opts.loras / "character/b3rt0/b3rt0_lokr_v10_000002500.safetensors", 1.f});
  if (item.name == "mercy") shared.push_back({opts.loras / "character/mercy_OW_krea2_sickollie.safetensors", 1.4f});
  const std::array first{krea::Lora{opts.loras / "rediverse/krea-2-rediverse-comfy.safetensors", 1.f}};
  const bool window = item.first || item.realism;
  const krea::LoraSets sets{shared, window ? std::span<const krea::Lora>(first) : std::span<const krea::Lora>{}};
  const auto resident = dit.prepare({height, width, text}, {ctx.ptr, timesteps}, opts.budget_bytes, stream, sets);
  std::printf("%.*s resident_blocks=%d/%d planned_peak_mib=%.1f\n", static_cast<int>(item.name.size()), item.name.data(),
              resident.resident_blocks, krea::Config::blocks, double(resident.peak_bytes) / k_mib);
  if (opts.budget_bytes > 0) check::require(resident.peak_bytes <= opts.budget_bytes, "DiT exceeds requested VRAM cap");
  std::fflush(stdout);
  const auto evaluate = [&](krea::LoraPass pass) {
    dit.evaluate(x.ptr, out.ptr, 0, pass);
    gpu::sync_download(stream);
    return out.download();
  };
  const auto first_velocity = window ? evaluate(krea::LoraPass::first) : std::vector<Bf16>{};
  const auto rest_velocity = evaluate(krea::LoraPass::rest);
  if (window)
    check::require(!std::ranges::equal(first_velocity, rest_velocity), "first-pass ReDiverse must change velocity on identical input");
  const auto& velocity = item.first ? first_velocity : rest_velocity;
  if (item.worst_set) {
    check::require(std::ranges::all_of(velocity, [](Bf16 v) { return std::isfinite(float(v)); }),
                   "worst-set velocity must be finite");
  } else compare(item.name, velocity, read_as<Bf16>(golden, "output"), bar);
}

}

int main(int argc, char** argv) {
  return test_gpu::run("krea_dit_lora_forward", [&] {
    const auto opts = parse(argc, argv);
    if (opts.checkpoint.empty() || opts.goldens.empty() || opts.loras.empty())
      throw check::Skip{"set KREA_DIT_WEIGHTS, H3_DATA and KREA_LORA_ROOT"};
    const Json bar = Json::parse(std::ifstream(opts.goldens / "stage0/bars/bars.json")).at("observed_spread").at("dit_lora");
    const auto stream = tela::gpu::Stream::create(true, true);
    const auto dit = krea::Dit::load(opts.checkpoint, 0);
    bool ran = false;
    for (const Case& item : k_cases) {
      if ((opts.selected.empty() && item.worst_set) || (!opts.selected.empty() && opts.selected != item.name)) continue;
      test_case(opts, item, *dit, stream, bar);
      ran = true;
    }
    check::require(ran, "unknown LoRA forward case");
  });
}
