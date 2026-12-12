#include "check.h"
#include "models/krea/config.h"
#include "models/krea/sampler.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <span>
#include <string_view>
#include <vector>

namespace {

using tela::Safetensors;
using tela::read_as;
using namespace tela::models::krea;
namespace fs = std::filesystem;

struct Difference {
  float max_abs = 0.f;
  std::size_t unequal = 0;

  void compare(float actual, float expected) {
    check::require(std::isfinite(actual) && std::isfinite(expected), "nonfinite replay value");
    max_abs = std::max(max_abs, std::abs(actual - expected));
    unequal += std::bit_cast<std::uint32_t>(actual) != std::bit_cast<std::uint32_t>(expected);
  }

  void compare(std::span<const float> actual, std::span<const float> expected) {
    check::require(actual.size() == expected.size(), "replay tensor size mismatch");
    for (std::size_t i = 0; i < actual.size(); ++i) compare(actual[i], expected[i]);
  }
};

struct Pass {
  fs::path dir;
  int step = 0;
  Difference x_diff;
  Difference dit_diff;

  void evaluate(float timestep, std::span<const float> x, std::span<float> velocity) {
    const Safetensors state(dir / std::format("step-{:03}.safetensors", step));
    const Safetensors dit(dir / std::format("dit-{:03}.safetensors", step++));
    check::require(timestep == read_as<float>(state, "sigma").at(0), "sampler sigma mismatch");
    check::require(timestep == read_as<float>(dit, "timestep").at(0), "DiT timestep mismatch");
    x_diff.compare(x, read_as<float>(state, "x"));
    const auto dit_x = read_as<float>(dit, "x");
    check::require(x.size() == dit_x.size(), "DiT input size mismatch");
    for (std::size_t i = 0; i < x.size(); ++i) dit_diff.compare(__bfloat162float(__float2bfloat16_rn(x[i])), dit_x[i]);
    tela::read_into(dit, "output", velocity.data(), velocity.size());
  }
};

void replay(const fs::path& dump) {
  Pass first{dump / "first"}, rest{dump / "rest"};
  const Safetensors first_state(first.dir / "sampler.safetensors"), rest_state(rest.dir / "sampler.safetensors");
  const auto sigmas = sampler::schedule(sampler::Scheduler::beta, 9);
  check::require(sigmas.size() == 10, "expected 9-step scene schedule");
  const auto high = std::span(sigmas).first(2), low = std::span(sigmas).subspan(1);
  check::require(std::ranges::equal(high, read_as<float>(first_state, "sigmas")), "first schedule mismatch");
  check::require(std::ranges::equal(low, read_as<float>(rest_state, "sigmas")), "rest schedule mismatch");

  const auto empty_latent = read_as<float>(first_state, "latent_image");
  const auto noise = read_as<float>(first_state, "noise");
  const auto shape = first_state.at("latent_image").shape;
  check::require(shape.size() == 5 && shape[0] == 1 && shape[1] == Config::latent_channels, "scene latent shape");
  const auto channel_elems = empty_latent.size() / Config::latent_channels;
  const auto evaluate_first = [&](float t, auto x, auto v) { first.evaluate(t, x, v); };
  const auto evaluate_rest = [&](float t, auto x, auto v) { rest.evaluate(t, x, v); };

  auto latent = empty_latent;
  sampler::sample(latent, channel_elems, noise, high, evaluate_first);
  Difference first_out;
  first_out.compare(latent, read_as<float>(first_state, "output"));

  first.step = 0;
  latent = empty_latent;
  sampler::sample_rediverse(latent, channel_elems, noise, sigmas, evaluate_first, evaluate_rest);
  Difference final_out;
  final_out.compare(latent, read_as<float>(rest_state, "output"));
  check::require(first.step == 1 && rest.step == 8, "incorrect pass lengths");

  std::printf("%s max abs: first x=%g DiT x=%g exit=%g; rest x=%g DiT x=%g final=%g\n",
              dump.parent_path().filename().string().c_str(), double(first.x_diff.max_abs),
              double(first.dit_diff.max_abs), double(first_out.max_abs), double(rest.x_diff.max_abs),
              double(rest.dit_diff.max_abs), double(final_out.max_abs));
  check::require(first.x_diff.unequal + first.dit_diff.unequal + first_out.unequal +
                     rest.x_diff.unequal + rest.dit_diff.unequal + final_out.unequal == 0,
                 dump.string() + ": replay is not bit-exact");
}

}

int main() {
  return check::run("krea_sampler_replay", [] {
    const auto root = check::data("goldens/krea/stage0");
    replay(root / "1632x1264-base/dump");
    replay(root / "1632x1264-realism/dump");
    replay(root / "2816x1584-base/dump");
    replay(root / "2816x1584-realism/dump");
  });
}
