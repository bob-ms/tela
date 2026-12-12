#include "models/krea/face.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace tela::models::krea::face {
namespace {

using Triplet = std::array<float, 3>;
using Matrix = std::array<Triplet, 3>;

constexpr Matrix k_rgb_to_lms{{{.3811f, .5783f, .0402f}, {.1967f, .7244f, .0782f}, {.0241f, .1288f, .8444f}}};
constexpr Matrix k_lms_to_rgb{{{4.4679f, -3.5873f, .1193f}, {-1.2186f, 2.3809f, -.1624f}, {.0497f, -.2439f, 1.2045f}}};
constexpr float k_luma = .5773502691896258f;
constexpr float k_alpha = .4082482904638631f;
constexpr float k_beta = .7071067811865476f;
constexpr Matrix k_log_to_lab{{{k_luma, k_luma, k_luma}, {k_alpha, k_alpha, -2 * k_alpha}, {k_beta, -k_beta, 0}}};
constexpr Matrix k_lab_to_log{{{k_luma, k_alpha, k_beta}, {k_luma, k_alpha, -k_beta}, {k_luma, -2 * k_alpha, 0}}};

Triplet multiply(const Matrix& matrix, Triplet v) {
  Triplet out;
  for (int i = 0; i < 3; ++i) out[i] = matrix[i][0] * v[0] + matrix[i][1] * v[1] + matrix[i][2] * v[2];
  return out;
}

std::vector<Triplet> lab_pixels(media::RgbView image) {
  if (image.pixels.size() != media::rgb_elements(image.size))
    throw std::runtime_error("Krea face: Reinhard expects packed RGB pixels");
  std::vector<Triplet> out(image.pixels.size() / 3);
  for (std::size_t i = 0; i < out.size(); ++i) {
    const auto* p = image.pixels.data() + i * 3;
    Triplet rgb{p[0], p[1], p[2]};
    for (auto& value : rgb) if (value == 0) value = 1.f / 255.f;
    auto lms = multiply(k_rgb_to_lms, rgb);
    for (auto& value : lms) value = std::log10(value);
    out[i] = multiply(k_log_to_lab, lms);
  }
  return out;
}

struct CompensatedSum {
  float sum = 0, carry = 0;

  void add(float value) {
    const float adjusted = value - carry;
    const float next = sum + adjusted;
    carry = (next - sum) - adjusted;
    sum = next;
  }
};

struct Stats { Triplet mean, deviation; };

Stats moments(std::span<const Triplet> lab) {
  std::array<CompensatedSum, 3> sum, squares;
  for (const auto& pixel : lab) for (int c = 0; c < 3; ++c) sum[c].add(pixel[c]);
  Stats stats{};
  for (int c = 0; c < 3; ++c) stats.mean[c] = sum[c].sum / float(lab.size());
  for (const auto& pixel : lab) {
    for (int c = 0; c < 3; ++c) {
      const float d = pixel[c] - stats.mean[c];
      squares[c].add(d * d);
    }
  }
  for (int c = 0; c < 3; ++c) stats.deviation[c] = std::sqrt(squares[c].sum / float(lab.size()));
  return stats;
}

}

std::vector<float> reinhard(media::RgbView palette, media::RgbView rendered) {
  const auto ref = moments(lab_pixels(palette));
  const auto lab = lab_pixels(rendered);
  const auto src = moments(lab);
  Triplet ratio;
  for (int c = 0; c < 3; ++c) ratio[c] = ref.deviation[c] / src.deviation[c];
  std::vector<float> out(rendered.pixels.size());
  for (std::size_t i = 0; i < lab.size(); ++i) {
    Triplet aligned;
    for (int c = 0; c < 3; ++c) aligned[c] = (lab[i][c] - src.mean[c]) * ratio[c] + ref.mean[c];
    auto lms = multiply(k_lab_to_log, aligned);
    for (auto& value : lms) value = std::pow(10.f, value);
    const auto rgb = multiply(k_lms_to_rgb, lms);
    for (int c = 0; c < 3; ++c) out[i * 3 + c] = std::clamp(rgb[c], 0.f, 1.f);
  }
  return out;
}

}
