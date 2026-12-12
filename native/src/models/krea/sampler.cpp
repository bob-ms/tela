#include "models/krea/sampler.h"

#include "models/common/schedule.h"
#include "models/krea/config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tela::models::krea::sampler {
namespace {

constexpr double k_flux_mu = 1.15;
constexpr std::array<float, Config::latent_channels> k_wan_mean = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f,
};
constexpr std::array<float, Config::latent_channels> k_wan_std = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f,
};

void validate(std::span<float> latent, std::size_t channel_elems, std::span<const float> noise,
              std::span<const float> sigmas) {
  if (latent.empty() || channel_elems == 0 || latent.size() % channel_elems != 0 ||
      latent.size() / channel_elems % Config::latent_channels != 0 || (!noise.empty() && noise.size() != latent.size()))
    throw std::runtime_error("Krea sampler requires matching contiguous Wan latents and noise");
  if (sigmas.size() < 2 || !(sigmas.front() <= 1.f && sigmas.back() >= 0.f && sigmas.back() < 1.f))
    throw std::runtime_error("Krea sampler requires a sigma interval in [0,1] with an exit below 1");
  for (std::size_t step = 0; step + 1 < sigmas.size(); ++step)
    if (!(sigmas[step] > 0.f && sigmas[step] >= sigmas[step + 1]))
      throw std::runtime_error("Krea sampler requires nonincreasing sigmas, positive before each step");
}

void initialize(std::span<float> latent, std::size_t channel_elems, std::span<const float> noise, float sigma) {
  const bool normalize = std::ranges::any_of(latent, [](float x) { return x != 0.f; });
  const float latent_scale = 1.f - sigma;
  for (std::size_t i = 0; i < latent.size(); ++i) {
    const auto channel = i / channel_elems % Config::latent_channels;
    const float clean = normalize ? (latent[i] - k_wan_mean[channel]) / k_wan_std[channel] : latent[i];
    const float perturbed = noise.empty() ? 0.f : sigma * noise[i];
    latent[i] = perturbed + latent_scale * clean;
  }
}

void run_pass(std::span<float> latent, std::size_t channel_elems, std::span<const float> noise,
              std::span<const float> sigmas, const Evaluate& evaluate, std::span<float> velocity,
              const ObserveX0& observe) {
  initialize(latent, channel_elems, noise, sigmas.front());
  for (std::size_t step = 0; step + 1 < sigmas.size(); ++step) {
    const float sigma = sigmas[step];
    evaluate(sigma, latent, velocity);
    const float dt = sigmas[step + 1] - sigma;
    for (std::size_t i = 0; i < latent.size(); ++i) {
      const float x = latent[i];
      const float x0 = x - sigma * velocity[i];
      const float d = (x - x0) / sigma;
      latent[i] = x + d * dt;
      if (observe) velocity[i] = x0;
    }
    if (observe) observe(velocity);
  }
  const float exit_scale = 1.f - sigmas.back();
  for (float& x : latent) x /= exit_scale;
}

}

std::vector<float> schedule(Scheduler kind, int steps, double denoise) {
  if (steps <= 0 || !std::isfinite(denoise)) throw std::runtime_error("invalid Krea steps or denoise");
  if (denoise <= 0.0) return {};
  const double expanded = denoise > 0.9999 ? steps : steps / denoise;
  if (expanded > std::numeric_limits<int>::max()) throw std::runtime_error("Krea denoise schedule is too long");
  const int total = int(expanded);
  static const auto table = model::schedule::flux(k_flux_mu);
  if (kind == Scheduler::simple) return model::schedule::simple(table, total, total - steps);
  auto sigmas = model::schedule::beta(table, total);
  const auto keep = std::size_t(steps) + 1;
  if (sigmas.size() > keep) sigmas.erase(sigmas.begin(), sigmas.end() - std::ptrdiff_t(keep));
  return sigmas;
}

void to_vae(std::span<float> latent, std::size_t channel_elems) {
  if (channel_elems == 0 || latent.size() % channel_elems || latent.size() / channel_elems % Config::latent_channels)
    throw std::runtime_error("Krea normalization requires contiguous Wan latents");
  for (std::size_t i = 0; i < latent.size(); ++i) {
    const auto channel = i / channel_elems % Config::latent_channels;
    latent[i] = latent[i] * k_wan_std[channel] + k_wan_mean[channel];
  }
}

void to_model(std::span<float> latent, std::size_t channel_elems) {
  if (channel_elems == 0 || latent.size() % channel_elems || latent.size() / channel_elems % Config::latent_channels)
    throw std::runtime_error("Krea normalization requires contiguous Wan latents");
  for (std::size_t i = 0; i < latent.size(); ++i) {
    const auto channel = i / channel_elems % Config::latent_channels;
    latent[i] = (latent[i] - k_wan_mean[channel]) / k_wan_std[channel];
  }
}

void sample(std::span<float> latent, std::size_t channel_elems, std::span<const float> noise,
            std::span<const float> sigmas, const Evaluate& evaluate, const ObserveX0& observe) {
  validate(latent, channel_elems, noise, sigmas);
  if (!evaluate) throw std::runtime_error("Krea sampler requires a DiT evaluation");
  std::vector<float> velocity(latent.size());
  run_pass(latent, channel_elems, noise, sigmas, evaluate, velocity, observe);
}

void sample_rediverse(std::span<float> latent, std::size_t channel_elems, std::span<const float> noise,
                      std::span<const float> sigmas, const Evaluate& first, const Evaluate& rest,
                      const ObserveX0& observe) {
  validate(latent, channel_elems, noise, sigmas);
  if (sigmas.size() < 3 || sigmas[1] >= 1.f || noise.empty() || !first || !rest)
    throw std::runtime_error("Krea ReDiverse requires RandomNoise and two passes split below sigma 1");
  std::vector<float> velocity(latent.size());
  run_pass(latent, channel_elems, noise, sigmas.first(2), first, velocity, observe);
  to_vae(latent, channel_elems);
  run_pass(latent, channel_elems, {}, sigmas.subspan(1), rest, velocity, observe);
}

}
