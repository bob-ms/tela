#include "check.h"
#include "core/sha256.h"
#include "models/common/torch_randn.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <string>
#include <vector>

namespace {

constexpr std::size_t k_edge_elems = 64;

struct Fixture {
  const char* shape;
  std::size_t elems;
  std::uint64_t seed;
  const char* sha256;
  std::array<std::uint32_t, 2 * k_edge_elems> edges;
};

constexpr Fixture k_fixtures[] = {
#include "torch_randn_fixtures.inc"
};

void expect_torch_bits(const Fixture& fixture) {
  static_assert(std::endian::native == std::endian::little);
  const auto label = "seed " + std::to_string(fixture.seed) + ", shape " + fixture.shape;
  std::vector<float> noise(fixture.elems);
  tela::torch_randn::fill(noise, fixture.seed);

  const auto samples = std::min(noise.size(), fixture.edges.size());
  for (std::size_t i = 0; i < samples; ++i) {
    const auto index = i < k_edge_elems ? i : noise.size() - samples + i;
    check::require(std::bit_cast<std::uint32_t>(noise[index]) == fixture.edges[i],
                   label + ": bit mismatch at element " + std::to_string(index));
  }
  check::require(tela::Sha256::hex_of(noise.data(), noise.size() * sizeof(float)) == fixture.sha256,
                 label + ": full tensor SHA-256 mismatch");
}

}

int main() {
  return check::run("torch_randn", [] {
    for (const auto& fixture : k_fixtures) expect_torch_bits(fixture);
  });
}
