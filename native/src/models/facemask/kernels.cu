#include "models/facemask/network.h"

#include "core/check.h"
#include "kernels/common/reduce.cuh"

namespace tela::models::facemask {
namespace {

constexpr int k_threads = 128;

int blocks(std::size_t elements) { return int((elements + k_threads - 1) / k_threads); }

__device__ int thread() { return int(blockIdx.x) * blockDim.x + threadIdx.x; }

__device__ int elements(Map map) { return map.size.h * map.size.w * map.channels; }

__device__ float sample(Map map, int x, int y, int c) {
  return map.data[(y * map.size.w + x) * map.channels + c];
}

__device__ float zero_pad(Map map, int x, int y, int c) {
  return x >= 0 && x < map.size.w && y >= 0 && y < map.size.h ? sample(map, x, y, c) : 0.f;
}

__global__ void gather_kernel(Map src, Map dst, int kernel, int stride, int pad, int start, int width) {
  const int i = thread();
  if (i >= elements(dst)) return;
  const int row = start + i / dst.channels, col = i % dst.channels;
  const int taps = kernel * kernel, tap = col % taps;
  dst.data[i] = zero_pad(src, row % width * stride + tap % kernel - pad,
                        row / width * stride + tap / kernel - pad, col / taps);
}

__global__ void depthwise_kernel(Map src, Map dst, const float* __restrict__ weight, const float* __restrict__ bias) {
  const int i = thread();
  if (i >= elements(dst)) return;
  const int c = i % dst.channels, row = i / dst.channels, x = row % dst.size.w, y = row / dst.size.w;
  float value = bias[c];
  #pragma unroll
  for (int tap = 0; tap < 9; ++tap)
    value = fmaf(zero_pad(src, x + tap % 3 - 1, y + tap / 3 - 1, c), weight[9 * c + tap], value);
  dst.data[i] = value;
}

__global__ void bias_kernel(Map dst, const float* __restrict__ values) {
  const int i = thread();
  if (i < elements(dst)) dst.data[i] += values[i % dst.channels];
}

__global__ void add_kernel(Map dst, const float* __restrict__ values) {
  const int i = thread();
  if (i < elements(dst)) dst.data[i] += values[i];
}

__global__ void relu_kernel(Map dst) {
  const int i = thread();
  if (i < elements(dst)) dst.data[i] = fmaxf(dst.data[i], 0.f);
}

__global__ void copy_kernel(Map dst, Map src, int start_dst, int start_src, int plane) {
  const int i = thread();
  if (i >= dst.size.h * dst.size.w * plane) return;
  const int row = i / plane, channel = i % plane;
  dst.data[row * dst.channels + channel + start_dst] = src.data[row * src.channels + channel + start_src];
}

struct Axis { int start, end; float weight; };

__device__ Axis coordinate(int target, int from, int to) {
  const float p = fmaxf(0.f, float(from) / to * (float(target) + .5f) - .5f);
  const int i = min(int(p), from - 1);
  return {i, min(i + 1, from - 1), p - i};
}

__device__ float interpolate(Map src, Axis x, Axis y, int c) {
  const float top = (1.f - x.weight) * sample(src, x.start, y.start, c) + x.weight * sample(src, x.end, y.start, c);
  const float bot = (1.f - x.weight) * sample(src, x.start, y.end, c) + x.weight * sample(src, x.end, y.end, c);
  return (1.f - y.weight) * top + y.weight * bot;
}

template <bool exact>
__global__ void resize_kernel(Map src, Map dst) {
  const int i = thread();
  if (i >= elements(dst)) return;
  const int c = i % dst.channels, row = i / dst.channels, x = row % dst.size.w, y = row / dst.size.w;
  if constexpr (exact) {
    dst.data[i] = interpolate(src, coordinate(x, src.size.w, dst.size.w), coordinate(y, src.size.h, dst.size.h), c);
  } else {
    dst.data[i] = sample(src, x * src.size.w / dst.size.w, y * src.size.h / dst.size.h, c);
  }
}

__global__ void pool_kernel(Map src, Map dst) {
  const int i = thread();
  if (i >= elements(dst)) return;
  const int c = i % dst.channels, row = i / dst.channels, x = row % dst.size.w, y = row / dst.size.w;
  float best = -INFINITY;
  for (int yy = max(0, y - 2); yy <= min(src.size.h - 1, y + 2); ++yy)
    for (int xx = max(0, x - 2); xx <= min(src.size.w - 1, x + 2); ++xx) best = fmaxf(best, sample(src, xx, yy, c));
  dst.data[i] = best;
}

__global__ void shuffle_kernel(Map src, Map dst, const float* __restrict__ bias) {
  const int i = thread();
  if (i >= elements(dst)) return;
  const int c = i % dst.channels, row = i / dst.channels, x = row % dst.size.w, y = row / dst.size.w;
  const int tile = 2 * (y % 2) + x % 2;
  dst.data[i] = sample(src, x / 2, y / 2, c * 4 + tile) + bias[c];
}

__global__ void softmax_kernel(float* __restrict__ scores, int keys) {
  const int row = blockIdx.x, lane = threadIdx.x;
  float* values = scores + std::size_t(row) * keys;
  __shared__ float reductions[k_threads / 32];
  float peak = -INFINITY;
  for (int c = lane; c < keys; c += k_threads) peak = fmaxf(peak, values[c]);
  peak = kernels::block_reduce_max<k_threads>(peak, reductions);
  float sum = 0.f;
  for (int c = lane; c < keys; c += k_threads) {
    const float exp = expf(values[c] - peak);
    values[c] = exp;
    sum += exp;
  }
  sum = kernels::block_reduce_sum<k_threads>(sum, reductions);
  for (int c = lane; c < keys; c += k_threads) values[c] /= sum;
}

__global__ void argmax_kernel(Map src, int height, int width, std::uint8_t* __restrict__ out) {
  const int i = thread();
  if (i >= height * width) return;
  const auto x = coordinate(i % width, src.size.w, width), y = coordinate(i / width, src.size.h, height);
  float best = -INFINITY;
  int id = 0;
  for (int c = 0; c < src.channels; ++c) {
    const float value = interpolate(src, x, y, c);
    if (value > best) {
      best = value;
      id = c;
    }
  }
  out[i] = std::uint8_t(id);
}

}

void gather(Map src, Map columns, int kernel, int stride, int pad, int start, cudaStream_t stream) {
  const int width = (src.size.w + 2 * pad - kernel) / stride + 1;
  gather_kernel<<<blocks(columns.elements()), k_threads, 0, stream>>>(src, columns, kernel, stride, pad, start, width);
  CUDA_CHECK(cudaGetLastError());
}

void depthwise(Map src, Map dst, const float* weight, const float* bias, cudaStream_t stream) {
  depthwise_kernel<<<blocks(dst.elements()), k_threads, 0, stream>>>(src, dst, weight, bias);
  CUDA_CHECK(cudaGetLastError());
}

void bias(Map map, const float* weights, cudaStream_t stream) {
  bias_kernel<<<blocks(map.elements()), k_threads, 0, stream>>>(map, weights);
  CUDA_CHECK(cudaGetLastError());
}

void add(Map dst, Map src, cudaStream_t stream) {
  add_kernel<<<blocks(dst.elements()), k_threads, 0, stream>>>(dst, src.data);
  CUDA_CHECK(cudaGetLastError());
}

void relu(Map map, cudaStream_t stream) {
  relu_kernel<<<blocks(map.elements()), k_threads, 0, stream>>>(map);
  CUDA_CHECK(cudaGetLastError());
}

void copy_channels(Map dst, Map src, int dst_channel, int src_channel, int channels, cudaStream_t stream) {
  copy_kernel<<<blocks(std::size_t(dst.rows()) * channels), k_threads, 0, stream>>>(dst, src, dst_channel, src_channel, channels);
  CUDA_CHECK(cudaGetLastError());
}

void bilinear(Map src, Map dst, cudaStream_t stream) {
  resize_kernel<true><<<blocks(dst.elements()), k_threads, 0, stream>>>(src, dst);
  CUDA_CHECK(cudaGetLastError());
}

void nearest(Map src, Map dst, cudaStream_t stream) {
  resize_kernel<false><<<blocks(dst.elements()), k_threads, 0, stream>>>(src, dst);
  CUDA_CHECK(cudaGetLastError());
}

void pool(Map src, Map dst, cudaStream_t stream) {
  pool_kernel<<<blocks(dst.elements()), k_threads, 0, stream>>>(src, dst);
  CUDA_CHECK(cudaGetLastError());
}

void shuffle2(Map src, Map dst, const float* bias, cudaStream_t stream) {
  shuffle_kernel<<<blocks(dst.elements()), k_threads, 0, stream>>>(src, dst, bias);
  CUDA_CHECK(cudaGetLastError());
}

void softmax(float* scores, int rows, int key_rows, cudaStream_t stream) {
  softmax_kernel<<<rows, k_threads, 0, stream>>>(scores, key_rows);
  CUDA_CHECK(cudaGetLastError());
}

void argmax(Map src, media::ImageSize dst, std::uint8_t* labels, cudaStream_t stream) {
  argmax_kernel<<<blocks(std::size_t(dst.h) * dst.w), k_threads, 0, stream>>>(src, dst.h, dst.w, labels);
  CUDA_CHECK(cudaGetLastError());
}

}
