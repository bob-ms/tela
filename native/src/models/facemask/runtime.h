#pragma once

#include "core/cuda_raii.h"
#include "models/common/vram.h"
#include "models/facemask/infer.h"
#include "models/facemask/network.h"

namespace tela::models::facemask {

inline Map upload(const Network& net, media::ImageSize size, std::span<const float> pixels) {
  const auto input = net.make(size, 3);
  if (!net.ctx.is_measuring()) {
    TELA_CHECK(pixels.size() == input.elements(), "Unexpected face mask input tensor shape");
    CUDA_CHECK(cudaMemcpyAsync(input.data, pixels.data(), pixels.size_bytes(), cudaMemcpyHostToDevice, net.ctx.stream));
  }
  return input;
}

inline std::vector<float> download(Map map, cudaStream_t stream) {
  std::vector<float> pixels(map.elements());
  CUDA_CHECK(cudaMemcpyAsync(pixels.data(), map.data, map.elements() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return pixels;
}

auto execute(Weights& weights, Execution run, auto&& forward) {
  constexpr auto k_workspace_bytes = std::size_t{16} << 20;
  auto measure = nn::Ctx::measure();
  forward(Network{measure, weights, measure.alloc_ws(k_workspace_bytes)});
  const auto bytes = measure.total_bytes();
  const auto available = vram::usable_bytes(run.device, 0, run.cap_bytes);
  TELA_CHECK(vram::sat_add(bytes, weights.bytes()) <= available, "Not enough VRAM for the face mask model");
  Arena scratch;
  scratch.resize(bytes);
  gpu::StreamSyncGuard sync(run.stream);
  weights.upload(run.stream);
  auto ctx = nn::Ctx::over(scratch.at(0), bytes, run.stream);
  return forward(Network{ctx, weights, ctx.alloc_ws(k_workspace_bytes)});
}

}
