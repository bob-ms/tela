#pragma once

#include <cstdint>
#include <span>

namespace h3::torch_randn {

void fill(std::span<float> out, std::uint64_t seed) noexcept;

}
