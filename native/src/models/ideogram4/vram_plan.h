#pragma once

#include "core/math.h"
#include "models/common/vram.h"

#include <numeric>
#include <optional>
#include <vector>

namespace tela::models::ideogram4 {

inline std::optional<vram::RingPlan> plan_block_residency(std::size_t workspace_headroom, std::size_t workspace,
                                                         std::span<const std::size_t> blocks, std::size_t granularity) {
  if (workspace > workspace_headroom) return std::nullopt;
  if (blocks.empty()) return vram::RingPlan{};
  const std::size_t available = workspace_headroom - workspace;
  std::vector<std::size_t> mapped;
  mapped.reserve(blocks.size());
  for (const auto bytes : blocks) mapped.push_back(round_up(bytes, granularity));
  const auto slot_bytes = *std::max_element(blocks.begin(), blocks.end());
  if (std::accumulate(mapped.begin(), mapped.end(), std::size_t{0}) <= available) {
    return vram::RingPlan{static_cast<int>(mapped.size()), 0};
  }
  if (slot_bytes > available) return std::nullopt;
  return vram::pick_ring_plan(available, mapped, slot_bytes, 24.0, 2.5);
}

}
