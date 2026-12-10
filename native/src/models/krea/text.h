#pragma once

#include "models/krea/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace h3::text_encoder {
struct Encoder;
class Tokenizer;
}

namespace h3::models::krea {

inline constexpr std::array<int, Config::text_layers> k_text_taps{2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35};

struct SceneTokens {
  std::vector<std::int32_t> ids;
  std::size_t conditioning_begin = 0;
};

SceneTokens tokenize(const text_encoder::Tokenizer& tokenizer, std::string_view prompt);
std::vector<__nv_bfloat16> encode(text_encoder::Encoder& encoder, std::string_view prompt, cudaStream_t stream);

}
