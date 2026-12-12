#include "models/krea/config.h"
#include "models/krea/kernels/dit.h"
#include "test_gpu_utils.h"

#include <array>
#include <cmath>

namespace {

using namespace tela::models::krea;

void test_rope(bool reference) {
  constexpr int text = 2, height = 3, width = 4, pairs = Config::head_dim / 2;
  constexpr int spatial = height * width;
  const int ref_rows = reference ? spatial : 0, rows = text + ref_rows + spatial;
  test_gpu::DeviceBuf<float2> table(rows * pairs);
  table.zero();
  const test_gpu::DeviceBuf<float2> axes_on_device(kernels::rope_axes(height, width, reference));
  kernels::rope(table.ptr, axes_on_device.ptr, text, height, width, nullptr, reference);
  std::vector<float> positions;
  for (int token = 0; token < rows; ++token) {
    const int image = token - text;
    const bool ref = image >= 0 && image < ref_rows;
    const int patch = ref ? image : image - ref_rows;
    positions.insert(positions.end(), {float(ref), patch < 0 ? 0.f : float(patch / width),
                                       patch < 0 ? 0.f : float(patch % width)});
  }
  const auto got = table.download();
  const auto positioned = kernels::positioned_rope(positions);
  for (int i = 0; i < rows * pairs; ++i)
    check::require(got[i].x == positioned[i].x && got[i].y == positioned[i].y, "integer RoPE tables agree");
}

void test_positioned_rope() {
  constexpr int pairs = Config::head_dim / 2;
  const std::array positions{0.f, 0.f, 0.f, 1.f, .5f, 1.5f, 2.f, 1.f, 5.f, 0.f, 1.f, 4.f};
  const auto got = kernels::positioned_rope(positions);
  const std::array axes{32, 48, 48};
  for (int token = 0; token < int(positions.size()) / 3; ++token) {
    int col = 0;
    for (int axis = 0; axis < 3; ++axis) {
      for (int j = 0; j < axes[axis] / 2; ++j, ++col) {
        const double angle = positions[token * 3 + axis] * std::pow(1000., -2. * j / axes[axis]);
        const auto entry = got[token * pairs + col];
        check::require(std::abs(entry.x - std::cos(angle)) < 6e-8 && std::abs(entry.y - std::sin(angle)) < 6e-8,
                       "RoPE keeps fractional aligned offsets and separate beside positions");
      }
    }
  }
}

void test_timestep() {
  const std::vector<float> times{0.f, 0.181581f, 1.f};
  constexpr int dim = 256;
  const test_gpu::DeviceBuf<float> input(times);
  test_gpu::DeviceBuf<__nv_bfloat16> output(times.size() * dim);
  output.zero();
  kernels::timestep(input.ptr, output.ptr, static_cast<int>(times.size()), nullptr);
  const auto got = output.download();
  for (std::size_t row = 0; row < times.size(); ++row) {
    for (int k = 0; k < dim / 2; ++k) {
      const double angle = 1000. * times[row] * std::exp(-std::log(10000.) * k / (dim / 2));
      const float want_cos = __bfloat162float(__float2bfloat16_rn(static_cast<float>(std::cos(angle))));
      const float want_sin = __bfloat162float(__float2bfloat16_rn(static_cast<float>(std::sin(angle))));
      check::require(std::abs(float(got[row * dim + k]) - want_cos) <= 0.004f &&
                         std::abs(float(got[row * dim + dim / 2 + k]) - want_sin) <= 0.004f,
                     "timestep embeds all cosines then all sines");
    }
  }
}

void test_patches() {
  constexpr int height = 3, width = 3, patch = Config::patch;
  constexpr int grid = 2;
  std::vector<__nv_bfloat16> host(Config::latent_channels * height * width);
  for (std::size_t i = 0; i < host.size(); ++i) host[i] = __nv_bfloat16(float(i + 1));
  test_gpu::DeviceBuf<__nv_bfloat16> image(host), tokens(grid * grid * Config::patch_dim), out(host.size());
  kernels::patchify(image.ptr, tokens.ptr, height, width, nullptr);
  const auto packed = tokens.download();
  const auto border = 3 * Config::patch_dim;
  check::require(float(packed[border]) == 9.f && float(packed[border + 1]) == 7.f &&
                     float(packed[border + patch]) == 3.f && float(packed[border + patch + 1]) == 1.f,
                 "the bottom right patch wraps both latent edges");
  kernels::unpatchify(tokens.ptr, out.ptr, height, width, nullptr);
  const auto got = out.download();
  check::require(test_gpu::to_f32(got) == test_gpu::to_f32(host), "unpatchify restores CHW and crops the padding");
}

}

int main() {
  const int rope = test_gpu::run("Krea 3-axis RoPE table", [] { test_rope(false); });
  const int edit_rope = test_gpu::run("Krea edit RoPE table", [] { test_rope(true); });
  const int positioned = test_gpu::run("Krea positioned edit RoPE table", test_positioned_rope);
  const int time = test_gpu::run("Krea sinusoidal timestep", test_timestep);
  const int patches = test_gpu::run("Krea circular patchify and crop", test_patches);
  return rope | edit_rope | positioned | time | patches;
}
