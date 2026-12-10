#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>

namespace h3::models::krea {

struct ForwardShape {
  int height = 0, width = 0, text_rows = 0;
};

struct Conditioning {
  const __nv_bfloat16* context = nullptr;
  std::span<const float> timesteps;
};

struct Residency {
  int resident_blocks = 0;
  std::size_t peak_bytes = 0;
};

class Dit {
 public:
  static std::unique_ptr<Dit> load(const std::filesystem::path& path, int device);
  ~Dit();
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;

  Residency prepare(ForwardShape shape, const Conditioning& cond, std::size_t vram_budget_bytes, cudaStream_t stream);
  void evaluate(const __nv_bfloat16* latent, __nv_bfloat16* velocity, int step);

 private:
  struct State;
  explicit Dit(std::unique_ptr<State> state) noexcept;
  std::unique_ptr<State> state_;
};

}
