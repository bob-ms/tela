#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace h3::models::krea::sampler {

enum class Scheduler : std::uint8_t { simple, beta };
using Evaluate = std::function<void(float timestep, std::span<const float> x, std::span<float> velocity)>;

std::vector<float> schedule(Scheduler kind, int steps, double denoise = 1.0);
void to_vae(std::span<float> latent, std::size_t channel_elems);
void to_model(std::span<float> latent, std::size_t channel_elems);

void sample(std::span<float> latent, std::size_t channel_elems, std::span<const float> noise,
            std::span<const float> sigmas, const Evaluate& evaluate);
void sample_rediverse(std::span<float> latent, std::size_t channel_elems, std::span<const float> noise,
                      std::span<const float> sigmas, const Evaluate& first, const Evaluate& rest);

}
