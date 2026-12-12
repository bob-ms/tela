#include "models/common/torch_randn.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>

namespace tela::torch_randn {
namespace {

constexpr std::size_t k_pairs = 8;
constexpr std::size_t k_block_elems = 2 * k_pairs;
constexpr double k_two_pi = 2.0 * std::numbers::pi;

template <class T>
T uniform(std::mt19937& rng) noexcept {
  constexpr int k_bits = std::numeric_limits<T>::digits;
  constexpr auto k_range = std::uint64_t{1} << k_bits;
  std::uint64_t bits = rng();
  if constexpr (k_bits > 32) bits = (bits << 32) | rng();
  return static_cast<T>(bits & (k_range - 1)) / static_cast<T>(k_range);
}

void fill_small(std::span<float> out, std::mt19937& rng) noexcept {
  for (std::size_t i = 0; i < out.size(); i += 2) {
    const double theta = k_two_pi * uniform<double>(rng);
    const double radius = std::sqrt(-2.0 * std::log1p(-uniform<double>(rng)));
    out[i] = static_cast<float>(radius * std::cos(theta) + 0.0);
    if (i + 1 < out.size()) out[i + 1] = static_cast<float>(radius * std::sin(theta) + 0.0);
  }
}

float avx2_log(float x) noexcept {
  int exponent;
  const float mantissa = std::frexp(x, &exponent);
  x = mantissa - 1.0f;
  if (mantissa < 0.707106781186547524f) {
    x += mantissa;
    --exponent;
  }

  constexpr float k_coeffs[] = {
      7.0376836292e-2f, -1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f,
      1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f, -2.4999993993e-1f, 3.3333331174e-1f,
  };
  float poly = k_coeffs[0];
  for (float coeff : std::span{k_coeffs}.subspan<1>()) poly = std::fma(poly, x, coeff);
  const float e = static_cast<float>(exponent);
  const float square = x * x;
  const float correction = std::fma(poly * x, square, e * -2.12194440e-4f);
  return std::fma(e, 0.693359375f, x + std::fma(-0.5f, square, correction));
}

struct SinCos {
  float sin;
  float cos;
};

SinCos avx2_sincos(float theta) noexcept {
  const int octant = (static_cast<int>(theta * 1.27323954473516f) + 1) & ~1;
  const float q = static_cast<float>(octant);
  float x = std::fma(q, -0.78515625f, theta);
  x = std::fma(q, -2.4187564849853515625e-4f, x);
  x = std::fma(q, -3.77489497744594108e-8f, x);
  const float square = x * x;

  float cos_poly = std::fma(2.443315711809948e-5f, square, -1.388731625493765e-3f);
  cos_poly = std::fma(cos_poly, square, 4.166664568298827e-2f);
  const float cos = std::fma(cos_poly * square, square, -0.5f * square) + 1.0f;

  float sin_poly = std::fma(-1.9515295891e-4f, square, 8.3321608736e-3f);
  sin_poly = std::fma(sin_poly, square, -1.6666654611e-1f);
  const float sin = std::fma(sin_poly * square, x, x);

  const bool swap = (octant & 2) != 0;
  const float sine = swap ? cos : sin;
  const float cosine = swap ? sin : cos;
  return {(octant & 4) != 0 ? -sine : sine, ((octant + 2) & 4) != 0 ? -cosine : cosine};
}

void fill_block(std::span<float, k_block_elems> block, std::mt19937& rng) noexcept {
  std::ranges::generate(block, [&] { return uniform<float>(rng); });
  for (std::size_t i = 0; i < k_pairs; ++i) {
    const float radius = std::sqrt(-2.0f * avx2_log(1.0f - block[i]));
    const auto [sin, cos] = avx2_sincos(static_cast<float>(k_two_pi) * block[k_pairs + i]);
    block[i] = radius * cos + 0.0f;
    block[k_pairs + i] = radius * sin + 0.0f;
  }
}

}

void fill(std::span<float> out, std::uint64_t seed) noexcept {
  std::mt19937 rng(static_cast<std::uint32_t>(seed));
  if (out.size() < k_block_elems) {
    fill_small(out, rng);
    return;
  }
  const auto tail_elems = out.size() % k_block_elems;
  for (std::size_t i = 0; i < out.size() - tail_elems; i += k_block_elems)
    fill_block(std::span<float, k_block_elems>{out.data() + i, k_block_elems}, rng);
  if (tail_elems != 0) {
    rng.discard(tail_elems);
    fill_block(out.last<k_block_elems>(), rng);
  }
}

}
