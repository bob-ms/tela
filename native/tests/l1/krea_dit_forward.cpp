#include "core/safetensors.h"
#include "krea_rest_bars.h"
#include "models/krea/config.h"
#include "models/krea/dit.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <string_view>

namespace {

namespace fs = std::filesystem;
namespace krea = tela::models::krea;
using Clock = std::chrono::steady_clock;
using BF16 = __nv_bfloat16;
using Json = nlohmann::json;
constexpr std::size_t k_mib = std::size_t(1) << 20;
constexpr std::array<std::string_view, 2> k_cases{"1632x1264-base", "2816x1584-base"};

struct Options {
  fs::path checkpoint, goldens;
  std::string_view selected;
  std::size_t budget_bytes = 0;
};

Options parse(int argc, char** argv) {
  Options result;
  if (const char* root = std::getenv("H3_DATA")) result.goldens = fs::path(root) / "goldens/krea/stage0";
  if (const char* ckpt = std::getenv("KREA_DIT_WEIGHTS")) result.checkpoint = ckpt;
  for (int i = 1; i < argc; ++i) {
    const std::string_view flag(argv[i]);
    check::require(i + 1 < argc, "expected a value for " + std::string(flag));
    const std::string_view value(argv[++i]);
    if (flag == "--checkpoint") result.checkpoint = value;
    else if (flag == "--goldens") result.goldens = value;
    else if (flag == "--case") result.selected = value;
    else if (flag == "--vram-budget") {
      unsigned mib = 0;
      const auto end = value.data() + value.size();
      const auto [p, error] = std::from_chars(value.data(), end, mib);
      check::require(p == end && error == std::errc{} && mib > 0, "--vram-budget expects a positive MiB count");
      result.budget_bytes = std::size_t(mib) * k_mib;
    } else throw std::runtime_error("unknown option: " + std::string(flag));
  }
  check::require(result.selected.empty() || result.selected == k_cases[0] || result.selected == k_cases[1],
                 "--case must name a base case");
  return result;
}

struct Metrics {
  double relative_l2, cosine, max_abs;
};

Metrics compare(std::span<const BF16> got, std::span<const BF16> expected) {
  check::require(got.size() == expected.size() && !got.empty(), "bad velocity comparison shape");
  double diff_sq = 0., got_sq = 0., expected_sq = 0., dot = 0., largest = 0.;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = float(got[i]), b = float(expected[i]), delta = a - b;
    diff_sq += delta * delta;
    got_sq += a * a;
    expected_sq += b * b;
    dot += a * b;
    largest = std::max(largest, std::abs(delta));
  }
  check::require(got_sq > 0. && expected_sq > 0. && std::isfinite(got_sq) && std::isfinite(expected_sq),
                 "velocity must be finite and nonzero");
  return {std::sqrt(diff_sq / expected_sq), std::clamp(dot / std::sqrt(got_sq * expected_sq), -1., 1.), largest};
}

double ms(Clock::time_point since) { return std::chrono::duration<double, std::milli>(Clock::now() - since).count(); }

constexpr int k_steps = krea::Config::scene_steps;

float time(const tela::Safetensors& file) {
  tela::expect_tensor(file, "timestep", tela::Dtype::f32, {1});
  tela::expect_tensor(file, "sigma", tela::Dtype::f32, {1});
  const float timestep = tela::read_as<float>(file, "timestep").front();
  check::require(timestep == tela::read_as<float>(file, "sigma").front(), "scene sigma differs from DiT timestep");
  return timestep;
}

bool test_case(const Options& opts, std::string_view id, krea_rest_bars::Bar bar, krea::Dit& dit, cudaStream_t stream) {
  using namespace tela;
  const auto dump = opts.goldens / id / "dump";
  const auto rest = [&](int step) { return Safetensors(dump / "rest" / std::format("dit-{:03}.safetensors", step - 1)); };
  const auto first = rest(1);
  const auto& latent = first.at("x");
  const auto& context = first.at("context");
  check::require(latent.shape.size() == 5 && context.shape.size() == 3, "unexpected Krea dump ranks");
  const krea::ForwardShape shape{int(latent.shape[3]), int(latent.shape[4]), int(context.shape[1])};
  expect_tensor(first, "x", Dtype::bf16, {1, krea::Config::latent_channels, 1, shape.height, shape.width});
  expect_tensor(first, "context", Dtype::bf16, {1, shape.text_rows, krea::Config::text_layers * krea::Config::text_width});
  const auto conditioning = read_as<BF16>(first, "context");
  std::array<float, k_steps> timesteps;
  timesteps[0] = time(Safetensors(dump / "first/dit-000.safetensors"));
  for (int step = 1; step < k_steps; ++step) timesteps[step] = time(rest(step));
  test_gpu::DeviceBuf<BF16> ctx(conditioning), x(latent.bytes / sizeof(BF16)), out(x.count);
  const auto start = Clock::now();
  const auto residency = dit.prepare(shape, {ctx.ptr, timesteps}, opts.budget_bytes, stream);
  std::printf("%.*s prepare_ms=%.2f resident_blocks=%d/%d planned_peak_mib=%.1f l2_max=%.12g cosine_min=%.12g\n",
              int(id.size()), id.data(), ms(start), residency.resident_blocks, krea::Config::blocks,
              double(residency.peak_bytes) / k_mib, bar.relative_l2, bar.cosine);
  bool pass = true;
  for (int step = 1; step < k_steps; ++step) {
    const auto golden = rest(step);
    expect_tensor(golden, "x", Dtype::bf16, latent.shape);
    expect_tensor(golden, "output", Dtype::bf16, latent.shape);
    expect_tensor(golden, "context", Dtype::bf16, context.shape);
    check::require(std::ranges::equal(read_as<BF16>(golden, "context"), conditioning), "rest conditioning changed");
    const auto input = read_as<BF16>(golden, "x");
    x.upload(input, stream);
    const auto evaluating = Clock::now();
    dit.evaluate(x.ptr, out.ptr, step);
    const auto actual = out.download(stream);
    const double forward_ms = ms(evaluating);
    if (step == 1) {
      dit.evaluate(x.ptr, out.ptr, step);
      check::require(compare(out.download(stream), actual).max_abs == 0., "warm velocity differs from cold velocity");
    }
    const auto got = compare(actual, read_as<BF16>(golden, "output"));
    const bool within = bar.contains(got.relative_l2, got.cosine);
    std::printf("  rest %d timestep=%.8f relative_l2=%.9g cosine=%.9g max_abs=%.9g forward_ms=%.2f %s\n",
                step, double(timesteps[step]), got.relative_l2, got.cosine, got.max_abs, forward_ms, within ? "pass" : "FAIL");
    pass &= within;
  }
  return pass;
}

}

int main(int argc, char** argv) {
  return test_gpu::run("krea_dit_forward", [&] {
    const auto opts = parse(argc, argv);
    if (opts.checkpoint.empty() || opts.goldens.empty()) throw check::Skip{"set KREA_DIT_WEIGHTS and H3_DATA"};
    const auto bar_file = opts.goldens / "bars/rest-forward-spread.json";
    check::require(fs::is_regular_file(bar_file), "rest-forward spread is unavailable");
    const auto spread = Json::parse(std::ifstream(bar_file));
    const auto stream = tela::gpu::Stream::create(true, true);
    const auto dit = krea::Dit::load(opts.checkpoint, 0);
    bool pass = true;
    for (const auto id : k_cases) {
      if (opts.selected.empty() || opts.selected == id)
        pass &= test_case(opts, id, krea_rest_bars::for_case(spread, std::string(id)), *dit, stream);
    }
    check::require(pass, "fixed-input rest velocity exceeds the frozen plain DiT bar");
  });
}
