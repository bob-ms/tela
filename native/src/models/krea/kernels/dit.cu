#include "models/krea/kernels/dit.h"

#include "core/check.h"
#include "core/math.h"
#include "models/krea/config.h"

#include <cmath>

namespace tela::models::krea::kernels {
namespace {

using Bf16 = __nv_bfloat16;
constexpr int k_threads = 256;
constexpr int k_pairs = Config::head_dim / 2;
constexpr int k_time_pairs = Config::rope_axis_time / 2;
constexpr int k_row_pairs = Config::rope_axis_row / 2;
constexpr int k_col_pairs = Config::rope_axis_col / 2;

double rope_frequency(int pair, int pairs) {
  return 1. / std::pow(Config::rope_theta, double(pair) / pairs);
}

float2 rope_angle(double angle) {
  return {float(std::cos(angle)), float(std::sin(angle))};
}

__global__ void rope_kernel(float2* __restrict__ table, const float2* __restrict__ axes, int text, int height, int width,
                            int ref_rows) {
  const int token = blockIdx.x, j = threadIdx.x;
  const int image = token - text;
  const bool ref = image < ref_rows;
  const int patch = ref ? image : image - ref_rows;
  float2 cs{1.f, 0.f};
  if (patch >= 0) {
    if (j >= k_time_pairs) {
      const int pair = j - k_time_pairs;
      const int index = pair < k_row_pairs ? patch / width * k_row_pairs + pair :
                        height * k_row_pairs + patch % width * k_col_pairs + pair - k_row_pairs;
      cs = axes[index];
    } else if (ref) {
      cs = axes[height * k_row_pairs + width * k_col_pairs + j];
    }
  }
  table[std::size_t(token) * k_pairs + j] = cs;
}

__global__ void timestep_kernel(const float* __restrict__ time, Bf16* __restrict__ out) {
  constexpr int half = Config::timestep_dim / 2;
  const int k = threadIdx.x;
  const float frequency = expf((-9.210340371976184f * k) / half);
  const float angle = (1000.f * time[blockIdx.x]) * frequency;
  float s, c;
  sincosf(angle, &s, &c);
  Bf16* row = out + std::size_t(blockIdx.x) * Config::timestep_dim;
  row[k] = __float2bfloat16_rn(c);
  row[half + k] = __float2bfloat16_rn(s);
}

template <bool Pack>
__global__ void patches(const Bf16* __restrict__ src, Bf16* __restrict__ dst,
                        int height, int width, int grid_w, int count) {
  const int i = int(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  constexpr int p = Config::patch;
  const int part = i % Config::patch_dim, token = i / Config::patch_dim;
  const int x = token % grid_w * p + part % p;
  const int y = token / grid_w * p + (part / p) % p;
  const int c = part / (p * p);
  if constexpr (Pack) {
    const int wrapped_y = y < height ? y : 0, wrapped_x = x < width ? x : 0;
    dst[i] = src[(std::size_t(c) * height + wrapped_y) * width + wrapped_x];
  } else if (x < width && y < height) {
    dst[(std::size_t(c) * height + y) * width + x] = src[i];
  }
}

__global__ void project_text_kernel(const Bf16* __restrict__ taps, const Bf16* __restrict__ weight,
                                    Bf16* __restrict__ out, std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  constexpr int width = Config::text_width, layers = Config::text_layers;
  const auto base = (i / width) * layers * width + i % width;
  float sum = 0.f;
  for (int j = 0; j < layers; ++j) sum = fmaf(float(taps[base + j * width]), float(weight[j]), sum);
  out[i] = __float2bfloat16_rn(sum);
}

__global__ void affine_kernel(Bf16* __restrict__ x, const Bf16* __restrict__ scale,
                              const Bf16* __restrict__ shift, int cols, int count) {
  const int i = int(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  const int c = i % cols;
  const auto factor = __hadd_rn(__float2bfloat16_rn(1.f), scale[c]);
  x[i] = __hadd_rn(__hmul_rn(x[i], factor), shift[c]);
}

__global__ void gated_residual_kernel(Bf16* __restrict__ x, const Bf16* __restrict__ update,
                                 const Bf16* __restrict__ gate, int cols, int count) {
  const int i = int(blockIdx.x) * k_threads + threadIdx.x;
  if (i < count) x[i] = __hadd_rn(x[i], __hmul_rn(update[i], gate[i % cols]));
}

__global__ void swiglu_kernel(Bf16* __restrict__ gate, const Bf16* __restrict__ up, int count) {
  const int i = int(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  const float g = float(gate[i]);
  gate[i] = __hmul_rn(__float2bfloat16_rn(g / (1.f + expf(-g))), up[i]);
}

template <bool Pack>
void rearrange(const Bf16* src, Bf16* dst, int height, int width, cudaStream_t stream) {
  TELA_CHECK(src && dst && height > 0 && width > 0, "Krea patches: invalid input");
  const int grid_w = div_up(width, Config::patch), grid_h = div_up(height, Config::patch);
  const int count = grid_w * grid_h * Config::patch_dim;
  patches<Pack><<<div_up(count, k_threads), k_threads, 0, stream>>>(src, dst, height, width, grid_w, count);
  CUDA_CHECK(cudaGetLastError());
}

}

std::vector<float2> rope_axes(int patch_rows, int patch_cols, bool reference) {
  TELA_CHECK(patch_rows > 0 && patch_cols > 0, "Krea RoPE: invalid grid");
  const auto spatial_pairs = std::size_t(patch_rows) * k_row_pairs + std::size_t(patch_cols) * k_col_pairs;
  std::vector<float2> axes(spatial_pairs + (reference ? k_time_pairs : 0));
  auto fill = [](float2* dst, int positions, int pairs) {
    for (int j = 0; j < pairs; ++j) {
      const double frequency = rope_frequency(j, pairs);
      for (int p = 0; p < positions; ++p) dst[std::size_t(p) * pairs + j] = rope_angle(p * frequency);
    }
  };
  fill(axes.data(), patch_rows, k_row_pairs);
  fill(axes.data() + std::size_t(patch_rows) * k_row_pairs, patch_cols, k_col_pairs);
  if (reference) {
    for (int j = 0; j < k_time_pairs; ++j) axes[spatial_pairs + j] = rope_angle(rope_frequency(j, k_time_pairs));
  }
  return axes;
}

std::vector<float2> positioned_rope(std::span<const float> positions) {
  constexpr int axes[]{k_time_pairs, k_row_pairs, k_col_pairs};
  TELA_CHECK(positions.size() % std::size(axes) == 0, "Krea RoPE: expected time/y/x triples");
  const auto rows = positions.size() / std::size(axes);
  std::vector<float2> table(rows * k_pairs);
  int begin = 0;
  for (int axis = 0; axis < int(std::size(axes)); ++axis) {
    const int pairs = axes[axis];
    for (int j = 0; j < pairs; ++j) {
      const double frequency = rope_frequency(j, pairs);
      for (std::size_t row = 0; row < rows; ++row)
        table[row * k_pairs + begin + j] = rope_angle(positions[std::size(axes) * row + axis] * frequency);
    }
    begin += pairs;
  }
  return table;
}

void rope(float2* table, const float2* axes, int text_rows, int patch_rows, int patch_cols, cudaStream_t stream,
          bool reference) {
  TELA_CHECK(table && axes && text_rows >= 0 && patch_rows > 0 && patch_cols > 0, "Krea RoPE: invalid input");
  const int target_rows = patch_rows * patch_cols, ref_rows = reference ? target_rows : 0;
  rope_kernel<<<text_rows + ref_rows + target_rows, k_pairs, 0, stream>>>(table, axes, text_rows, patch_rows, patch_cols,
                                                                        ref_rows);
  CUDA_CHECK(cudaGetLastError());
}

void timestep(const float* time, Bf16* out, int count, cudaStream_t stream) {
  TELA_CHECK(time && out && count > 0, "Krea timestep: invalid input");
  timestep_kernel<<<count, Config::timestep_dim / 2, 0, stream>>>(time, out);
  CUDA_CHECK(cudaGetLastError());
}

void patchify(const Bf16* image, Bf16* tokens, int height, int width, cudaStream_t stream) {
  rearrange<true>(image, tokens, height, width, stream);
}

void unpatchify(const Bf16* tokens, Bf16* image, int height, int width, cudaStream_t stream) {
  rearrange<false>(tokens, image, height, width, stream);
}

void project_text(const Bf16* taps, const Bf16* weight, Bf16* out, int rows, cudaStream_t stream) {
  TELA_CHECK(taps && weight && out && rows > 0, "Krea text projection: invalid input");
  const auto count = std::size_t(rows) * Config::text_width;
  project_text_kernel<<<div_up(count, std::size_t(k_threads)), k_threads, 0, stream>>>(taps, weight, out, count);
  CUDA_CHECK(cudaGetLastError());
}

void affine(Bf16* x, const Bf16* scale, const Bf16* shift, int rows, int cols, cudaStream_t stream) {
  TELA_CHECK(x && scale && shift && rows > 0 && cols > 0, "Krea affine: invalid input");
  const int count = rows * cols;
  affine_kernel<<<div_up(count, k_threads), k_threads, 0, stream>>>(x, scale, shift, cols, count);
  CUDA_CHECK(cudaGetLastError());
}

void gated_residual(Bf16* x, const Bf16* update, const Bf16* gate, int rows, int cols, cudaStream_t stream) {
  TELA_CHECK(x && update && gate && rows > 0 && cols > 0, "Krea gated residual: invalid input");
  const int count = rows * cols;
  gated_residual_kernel<<<div_up(count, k_threads), k_threads, 0, stream>>>(x, update, gate, cols, count);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu(Bf16* gate, const Bf16* up, int rows, int cols, cudaStream_t stream) {
  TELA_CHECK(gate && up && rows > 0 && cols > 0, "Krea SwiGLU: invalid input");
  const int count = rows * cols;
  swiglu_kernel<<<div_up(count, k_threads), k_threads, 0, stream>>>(gate, up, count);
  CUDA_CHECK(cudaGetLastError());
}

}
