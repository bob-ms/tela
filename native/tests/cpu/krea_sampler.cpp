#include "check.h"
#include "core/sha256.h"
#include "models/common/schedule.h"
#include "models/krea/config.h"
#include "models/krea/sampler.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace {

namespace schedules = tela::model::schedule;
using namespace tela::models::krea::sampler;

#include "krea_sampler_fixtures.inc"

constexpr std::size_t k_channel_elems = 2;

void expect_bits(std::span<const float> actual, std::span<const std::uint32_t> expected, const char* name) {
  check::require(actual.size() == expected.size(), std::string(name) + ": size mismatch");
  for (std::size_t i = 0; i < actual.size(); ++i)
    check::require(std::bit_cast<std::uint32_t>(actual[i]) == expected[i],
                   std::string(name) + ": bit mismatch at " + std::to_string(i));
}

template <std::size_t N>
std::array<float, N> floats(const std::array<std::uint32_t, N>& bits) {
  std::array<float, N> out;
  std::ranges::transform(bits, out.begin(), [](auto word) { return std::bit_cast<float>(word); });
  return out;
}

void expect_flux() {
  static_assert(std::endian::native == std::endian::little);
  const auto table = schedules::flux(1.15);
  check::require(table.size() == 10000, "Flux must have 10000 sigmas");
  check::require(tela::Sha256::hex_of(table.data(), table.size() * sizeof(float)) == k_flux_sha256,
                 "Flux table SHA-256 mismatch");
}

void expect_schedules() {
  expect_bits(schedule(Scheduler::beta, 9), k_beta9, "beta 9");
  expect_bits(schedule(Scheduler::simple, 12), k_simple12, "simple 12");
  expect_bits(schedule(Scheduler::simple, 12, 0.75), k_partial12, "simple 12 at 0.75");
  expect_bits(schedule(Scheduler::simple, 12, 0.77), k_truncated12, "simple 12 at 0.77");
  check::require(schedule(Scheduler::simple, 12, 0.0).empty(), "zero denoise must have no sigmas");
  const auto table = schedules::flux(1.15);
  const std::array sparse{table.at(0), table.at(4999), table.at(9998)};
  expect_bits(schedules::beta(sparse, 9), k_deduplicated, "beta repeated indices");
}

void expect_partial() {
  const auto sigmas = floats(k_partial12);
  auto latent = floats(k_encoded);
  int calls = 0;
  sample(latent, k_channel_elems, floats(k_noise), std::span(sigmas).first(2),
         [&](float timestep, std::span<const float> x, std::span<float> v) {
           ++calls;
           expect_bits(x, k_partial_entry, "partial entry");
           expect_bits(std::span(&timestep, 1), std::span(k_partial12).first(1), "DiT timestep");
           std::ranges::copy(floats(k_velocity), v.begin());
         });
  expect_bits(latent, k_partial_exit, "partial exit");
  check::require(calls == 1, "partial pass must evaluate once");
}

void expect_vae_space() {
  constexpr std::size_t channels = tela::models::krea::Config::latent_channels;
  std::array<float, 2 * channels * k_channel_elems> latent{};
  latent[1] = 1.f;
  latent[3] = -1.f;
  to_vae(latent, k_channel_elems);
  check::require(latent[0] == -0.7571f && latent[1] == 2.8184f - 0.7571f, "first channel uses Wan 2.1 mean and std");
  check::require(latent[2] == -0.7089f && latent[3] == -1.4541f - 0.7089f, "second channel uses its own stats");
  check::require(latent[k_channel_elems * (channels - 1)] == -0.2921f, "last channel mean");
  check::require(latent[k_channel_elems * channels] == latent[0], "normalization repeats per batch");
}

void expect_split() {
  const auto sigmas = floats(k_beta9);
  const auto noise = floats(k_noise);
  std::array<float, k_noise.size()> latent{};
  int first_calls = 0, rest_calls = 0;
  const Evaluate first = [&](float timestep, std::span<const float> x, std::span<float> v) {
    ++first_calls;
    expect_bits(x, k_first_entry, "RandomNoise entry");
    check::require(timestep == sigmas.front(), "first DiT timestep");
    std::ranges::copy(floats(k_velocity), v.begin());
  };
  const Evaluate rest = [&](float timestep, std::span<const float> x, std::span<float> v) {
    if (rest_calls == 0) expect_bits(x, k_rest_entry, "DisableNoise seam entry");
    check::require(timestep == sigmas.at(++rest_calls), "rest DiT timestep");
    std::ranges::transform(floats(k_velocity), v.begin(), [](float value) { return -value; });
  };

  sample(latent, k_channel_elems, noise, std::span(sigmas).first(2), first);
  expect_bits(latent, k_first_exit, "first inverse noise scaling");
  latent.fill(0.f);
  sample_rediverse(latent, k_channel_elems, noise, sigmas, first, rest);
  expect_bits(latent, k_rest_exit, "split final latent");
  check::require(first_calls == 2 && rest_calls == 8, "ReDiverse must be attached only to step one");
}

void expect_x0() {
  std::array<float, tela::models::krea::Config::latent_channels * k_channel_elems> latent{};
  auto noise = latent;
  noise.fill(1.f);
  const std::array sigmas{1.f, .5f, 0.f};
  int observed = 0;
  const Evaluate evaluate = [](float, std::span<const float>, std::span<float> velocity) {
    std::ranges::fill(velocity, .25f);
  };
  const Evaluate rest = [](float, std::span<const float>, std::span<float> velocity) {
    std::ranges::fill(velocity, 0.f);
  };
  sample_rediverse(latent, k_channel_elems, noise, sigmas, evaluate, rest, [&](std::span<const float> x0) {
    ++observed;
    check::require(x0.size() == latent.size(), "preview includes every latent channel");
    const float expected = observed == 1 ? .75f : .875f;
    for (float x : x0) check::require(std::abs(x - expected) < 1e-6f, "preview is x - sigma * velocity");
  });
  check::require(observed == 2, "preview observes both ReDiverse passes");
}
}

int main() {
  const int flux = check::run("krea_flux_table", expect_flux);
  const int schedules = check::run("krea_schedules", expect_schedules);
  const int partial = check::run("krea_partial_sampler", expect_partial);
  const int split = check::run("krea_rediverse_sampler", expect_split);
  const int vae = check::run("krea_vae_space", expect_vae_space);
  const int preview = check::run("krea_x0_preview", expect_x0);
  return flux || schedules || partial || split || vae || preview;
}
