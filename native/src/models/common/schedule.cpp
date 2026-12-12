#include "models/common/schedule.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace tela::model::schedule {
namespace {

constexpr int k_flux_timesteps = 10000;
constexpr double k_beta_shape = 0.6;

void validate(std::span<const float> table, int steps) {
  if (steps <= 0 || table.empty()) throw std::runtime_error("schedule requires positive steps and a sigma table");
}

double beta_half_cdf(double x, double norm) {
  constexpr double a = k_beta_shape;
  double term = 1.0, sum = 1.0;
  for (int n = 1; n <= std::numeric_limits<double>::digits; ++n) {
    term *= x * ((a + n - 1) * (n - a)) / ((a + n) * n);
    sum += term;
    if (term < std::numeric_limits<double>::epsilon()) break;
  }
  return std::pow(x, a) * (sum * norm);
}

double beta_ppf(double p, double norm) {
  if (p == 1.0 || p == 0.5) return p;
  const double target = std::min(p, 1.0 - p);
  double lo = 0.0, hi = 0.5;
  for (int i = 0; i < std::numeric_limits<double>::digits; ++i) {
    const double x = std::midpoint(lo, hi);
    if (beta_half_cdf(x, norm) < target) lo = x;
    else hi = x;
  }
  const double x = std::midpoint(lo, hi);
  return p > 0.5 ? 1.0 - x : x;
}

std::size_t round_even(double x) {
  const auto base = std::size_t(x);
  const double fraction = x - double(base);
  return base + (fraction > 0.5 || (fraction == 0.5 && base % 2 != 0));
}

}

std::vector<float> flux(double mu) {
  const auto shift = float(std::exp(mu));
  std::vector<float> sigmas(k_flux_timesteps);
  for (int i = 0; i < k_flux_timesteps; ++i) {
    const float t = float(i + 1) / float(k_flux_timesteps);
    const float denominator = shift + (1.f / t - 1.f);
    sigmas[std::size_t(i)] = shift * (1.f / denominator);
  }
  return sigmas;
}

std::vector<float> simple(std::span<const float> table, int steps, int first_step) {
  validate(table, steps);
  if (first_step < 0 || first_step >= steps) throw std::runtime_error("simple schedule requires an active step");
  const double stride = double(table.size()) / steps;
  std::vector<float> sigmas(std::size_t(steps - first_step) + 1);
  for (int i = first_step; i < steps; ++i)
    sigmas[std::size_t(i - first_step)] = table[table.size() - 1 - std::size_t(i * stride)];
  return sigmas;
}

std::vector<float> beta(std::span<const float> table, int steps) {
  validate(table, steps);
  constexpr double a = k_beta_shape;
  const double norm = std::exp(std::lgamma(2.0 * a) - 2.0 * std::lgamma(a)) / a;
  const double stride = 1.0 / steps;
  std::size_t previous = table.size();
  std::vector<float> sigmas;
  sigmas.reserve(std::min(table.size(), std::size_t(steps)) + 1);
  for (int i = 0; i < steps; ++i) {
    const auto index = round_even(beta_ppf(1.0 - i * stride, norm) * double(table.size() - 1));
    if (index != previous) sigmas.push_back(table[index]);
    previous = index;
  }
  sigmas.push_back(0.f);
  return sigmas;
}

}
