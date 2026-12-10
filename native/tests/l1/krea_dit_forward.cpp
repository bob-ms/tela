#include "core/safetensors.h"
#include "models/krea/config.h"
#include "models/krea/dit.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>

namespace {

namespace fs = std::filesystem;
namespace krea = h3::models::krea;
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

bool check_bar(const fs::path& path, const Metrics& got) {
  if (fs::exists(path)) {
    const auto bars = Json::parse(std::ifstream(path));
    if (bars.contains("observed_spread") && bars.at("observed_spread").contains("dit")) {
      const auto& bar = bars.at("observed_spread").at("dit");
      check::require(got.relative_l2 <= bar.at("relative_l2").get<double>(), "relative L2 exceeds DiT-forward bar");
      check::require(got.cosine >= bar.at("cosine").get<double>(), "cosine is below DiT-forward bar");
      check::require(got.max_abs <= bar.at("max_abs").get<double>(), "max abs exceeds DiT-forward bar");
      return true;
    }
  }
  return false;
}

double ms(Clock::time_point since) { return std::chrono::duration<double, std::milli>(Clock::now() - since).count(); }

bool test_case(const Options& opts, std::string_view id) {
  using namespace h3;
  const Safetensors golden(opts.goldens / id / "dump/rest/dit-000.safetensors");
  const auto& latent = golden.at("x");
  const auto& context = golden.at("context");
  check::require(latent.shape.size() == 5 && context.shape.size() == 3, "unexpected Krea dump ranks");
  const int height = static_cast<int>(latent.shape[3]), width = static_cast<int>(latent.shape[4]);
  const int text = static_cast<int>(context.shape[1]);
  expect_tensor(golden, "x", Dtype::bf16, {1, krea::Config::latent_channels, 1, height, width});
  expect_tensor(golden, "output", Dtype::bf16, latent.shape);
  expect_tensor(golden, "context", Dtype::bf16, {1, text, krea::Config::text_layers * krea::Config::text_width});
  expect_tensor(golden, "timestep", Dtype::f32, {1});
  expect_tensor(golden, "sigma", Dtype::f32, {1});
  const auto timestep = read_as<float>(golden, "timestep");
  const auto sigma = read_as<float>(golden, "sigma");
  const auto stream = gpu::Stream::create(true, true);
  test_gpu::DeviceBuf<BF16> x(read_as<BF16>(golden, "x")), ctx(read_as<BF16>(golden, "context")), out(x.count);
  const auto start = Clock::now();
  const auto dit = krea::Dit::load(opts.checkpoint, 0);
  const auto load_ms = ms(start);
  const auto residency = dit->prepare({height, width, text}, {ctx.ptr, timestep}, opts.budget_bytes, stream);
  gpu::sync_setup(stream);
  const auto ready_ms = ms(start);
  const auto first = Clock::now();
  dit->evaluate(x.ptr, out.ptr, 0);
  gpu::sync_download(stream);
  const auto cold_ms = ms(first);
  const auto cold = out.download();
  const auto second = Clock::now();
  dit->evaluate(x.ptr, out.ptr, 0);
  gpu::sync_download(stream);
  const auto warm_ms = ms(second);
  const auto warm = out.download();
  const auto got = compare(warm, read_as<BF16>(golden, "output"));
  std::printf("%.*s sigma=%.8f timestep=%.8f relative_l2=%.9g cosine=%.9g max_abs=%.9g\n",
              static_cast<int>(id.size()), id.data(), sigma.front(), timestep.front(), got.relative_l2, got.cosine, got.max_abs);
  std::printf("load_ms=%.2f prepare_ms=%.2f first_forward_ms=%.2f cold_total_ms=%.2f warm_forward_ms=%.2f "
              "resident_blocks=%d/%d planned_peak_mib=%.1f\n", load_ms, ready_ms - load_ms, cold_ms, ready_ms + cold_ms,
              warm_ms, residency.resident_blocks, krea::Config::blocks, double(residency.peak_bytes) / k_mib);
  check::require(compare(warm, cold).max_abs == 0., "warm velocity differs from cold velocity");
  return check_bar(opts.goldens / "bars/bars.json", got);
}

}

int main(int argc, char** argv) {
  return test_gpu::run("krea_dit_forward", [&] {
    const auto opts = parse(argc, argv);
    if (opts.checkpoint.empty() || opts.goldens.empty()) throw check::Skip{"set KREA_DIT_WEIGHTS and H3_DATA"};
    bool bar_available = true;
    if (opts.selected.empty() || opts.selected == k_cases[0]) bar_available &= test_case(opts, k_cases[0]);
    if (opts.selected.empty() || opts.selected == k_cases[1]) bar_available &= test_case(opts, k_cases[1]);
    if (!bar_available) throw check::Skip{"measured velocity, but the DiT-forward bar is unavailable"};
  });
}
