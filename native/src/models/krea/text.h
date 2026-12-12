#pragma once

#include "models/common/image_resize.h"
#include "models/krea/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::text_encoder {
struct Encoder;
struct Grid;
struct VisionFeatures;
class Tokenizer;
}

namespace tela::models::krea {

inline constexpr std::array<int, Config::text_layers> k_text_taps{2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35};

struct SceneTokens {
  std::vector<std::int32_t> ids;
  std::size_t conditioning_begin = 0;
};

struct GroundedTokens : SceneTokens {
  std::size_t caption_begin = 0;
  std::vector<std::pair<int, int>> vision_spans;
  std::vector<float> positions;
};

struct GroundedEncoding {
  std::vector<__nv_bfloat16> taps;
  GroundedTokens layout;
};

inline constexpr std::string_view k_grounded_encoder = "qwen3vl_4b_grounded_bf16.safetensors";

SceneTokens tokenize(const text_encoder::Tokenizer& tokenizer, std::string_view prompt);
std::vector<__nv_bfloat16> encode(text_encoder::Encoder& encoder, std::string_view prompt, cudaStream_t stream);
GroundedTokens tokenize(const text_encoder::Tokenizer& tokenizer, std::string_view caption,
                        std::span<const text_encoder::Grid> grids, int merge);
GroundedEncoding encode(text_encoder::Encoder& encoder, std::string_view caption, std::span<const media::RgbView> images,
                        int grounding_px, cudaStream_t stream, text_encoder::VisionFeatures* capture = nullptr);

}
