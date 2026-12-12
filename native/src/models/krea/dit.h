#pragma once

#include "kernels/flash/flash.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>

namespace tela::models::krea {

struct ForwardShape {
  int height = 0, width = 0, text_rows = 0;
};

struct Reference {
  int height, width;
  std::span<const __nv_bfloat16> latent;
};

struct Conditioning {
  const __nv_bfloat16* context = nullptr;
  std::span<const float> timesteps;
  std::span<const Reference> references{};
  std::span<const flash::TokenRoute> routing{};
  std::span<const float> positions{};
  float last_ref_weight = 1.f;
};

struct Lora {
  std::filesystem::path path;
  float strength = 1.f;
  bool operator==(const Lora&) const = default;
};

enum class LoraPass { rest, first };

struct RegionLora {
  Lora file;
  std::span<const float> joint, layerwise, refiner;
};

struct LoraSets {
  std::span<const Lora> shared, first_only;
  std::span<const RegionLora> regions{};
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

  // Acquire both sets in prepare; crossing the seam only selects which factors to use.
  Residency prepare(ForwardShape shape, const Conditioning& cond, std::size_t vram_budget_bytes, cudaStream_t stream,
                    const LoraSets& loras = {});
  void evaluate(const __nv_bfloat16* latent, __nv_bfloat16* velocity, int timestep_index, LoraPass pass = LoraPass::rest);
  void release_request();
  std::optional<std::size_t> parking_bytes() const noexcept;
  void park(cudaStream_t stream);

 private:
  struct State;
  explicit Dit(std::unique_ptr<State> state) noexcept;
  std::unique_ptr<State> state_;
};

}
