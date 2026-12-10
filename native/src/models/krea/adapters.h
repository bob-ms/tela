#pragma once

#include "core/arena.h"
#include "lora/lora.h"
#include "models/krea/dit.h"

#include <array>
#include <optional>

namespace h3::models::krea::adapters {

struct Layer {
  std::vector<lora::Factors> factors, chunks;
  std::size_t shared = 0;
  std::array<std::optional<std::size_t>, 2> shadow;

  void slice_rows(int rows);
  std::span<const lora::Factors> for_pass(LoraPass pass) const {
    return std::span(factors).first(pass == LoraPass::first ? factors.size() : shared);
  }
};

struct Weights {
  std::vector<Layer> layers;
  Arena factors, shadows, scales;
  std::size_t bytes() const { return factors.capacity() + shadows.capacity() + scales.capacity(); }
};

struct View {
  const Weights& weights;
  LoraPass pass;

  const void* codes(std::size_t slot, const void* base) const;
  std::span<const lora::Factors> branch(std::size_t slot, int row_begin = 0) const;
};

struct Plan {
  Weights weights;
  std::vector<std::byte> host;
  std::vector<float> scales;
  std::vector<int> layer_rows;
  std::size_t shadow_bytes = 0, fold_bytes = 0;

  void upload(PinnedUploader& uploader, cudaStream_t stream);
  std::size_t bytes() const { return host.size() + shadow_bytes + scales.size() * sizeof(float); }
};

std::vector<lora::Linear> linears();
lora::KeyPolicy policy() noexcept;
Plan plan(std::span<const lora::Linear> linears, const LoraSets& sets, PinnedUploader& uploader);
void fold(const Weights& weights, std::size_t slot, const linear::Weight& base, std::byte* scratch,
          std::size_t scratch_bytes, cudaStream_t stream);

}
