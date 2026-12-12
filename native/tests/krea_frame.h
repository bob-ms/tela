#pragma once

#include "check.h"
#include "engine/media.h"
#include "engine/pipeline.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace krea_frame {

struct Canvas { int width, height; };

using Moments = std::array<double, 5>;
constexpr int k_radius = 5;

inline std::array<double, 2 * k_radius + 1> gaussian() {
  std::array<double, 2 * k_radius + 1> weights;
  double total = 0;
  for (int dx = -k_radius; dx <= k_radius; ++dx) {
    weights[dx + k_radius] = std::exp(-dx * dx / (2. * 1.5 * 1.5));
    total += weights[dx + k_radius];
  }
  for (double& w : weights) w /= total;
  return weights;
}

inline double ssim(std::span<const std::uint8_t> got, std::span<const std::uint8_t> ref, Canvas size) {
  const auto [w, h] = size;
  const auto kernel = gaussian();
  const int cols = w - 2 * k_radius;
  std::vector<Moments> rows(std::size_t(cols) * h);
  double sum = 0.;
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < cols; ++x) {
        Moments m{};
        for (int j = 0; j < int(kernel.size()); ++j) {
          const auto i = (std::size_t(y) * w + x + j) * 3 + c;
          const double a = got[i], b = ref[i], k = kernel[j];
          m[0] += k * a; m[1] += k * b; m[2] += k * a * a; m[3] += k * b * b; m[4] += k * a * b;
        }
        rows[std::size_t(y) * cols + x] = m;
      }
    }
    for (int y = 0; y < h - 2 * k_radius; ++y) {
      for (int x = 0; x < cols; ++x) {
        Moments m{};
        for (int j = 0; j < int(kernel.size()); ++j) {
          const auto& row = rows[std::size_t(y + j) * cols + x];
          for (std::size_t i = 0; i < m.size(); ++i) m[i] += kernel[j] * row[i];
        }
        const auto [a, b, aa, bb, ab] = m;
        constexpr double c1 = (0.01 * 255) * (0.01 * 255), c2 = (0.03 * 255) * (0.03 * 255);
        sum += (2 * a * b + c1) * (2 * (ab - a * b) + c2) /
               ((a * a + b * b + c1) * (aa + bb - a * a - b * b + c2));
      }
    }
  }
  return sum / (3. * cols * (h - 2 * k_radius));
}

struct FrameBar {
  double psnr_db, ssim;
};

inline bool compare_rgb(const tela::engine::RenderResult& got, const std::filesystem::path& expected, FrameBar bar) {
  const auto oracle = tela::engine::read_picture(expected);
  check::require(got.width == oracle.width && got.height == oracle.height && got.frame_count == 1 &&
                     got.frames.size() == oracle.rgb.size(), "unexpected frame geometry");
  double squared = 0.;
  for (std::size_t i = 0; i < got.frames.size(); ++i) {
    const double d = double(got.frames[i]) - oracle.rgb[i];
    squared += d * d;
  }
  const double psnr = 10 * std::log10(255. * 255. * double(got.frames.size()) / squared);
  const double similarity = ssim(got.frames, oracle.rgb, {got.width, got.height});
  std::printf("RGB8 PSNR=%.7f dB (min %.7f) SSIM=%.9f (min %.9f)\n", psnr, bar.psnr_db, similarity, bar.ssim);
  return psnr >= bar.psnr_db && similarity >= bar.ssim;
}

}
