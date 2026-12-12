#include "models/krea/text.h"

#include "models/common/tokenizer.h"
#include "models/qwen3vl/qwen3vl_tokens.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>

namespace tela::models::krea {
namespace {

constexpr std::string_view k_prefix =
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
constexpr std::string_view k_suffix = "<|im_end|>\n<|im_start|>assistant\n";

}

SceneTokens tokenize(const text_encoder::Tokenizer& tokenizer, std::string_view prompt) {
  SceneTokens out{tokenizer.encode(std::string(k_prefix).append(prompt).append(k_suffix))};
  const auto im_start = tokenizer.special_id("<|im_start|>");
  const auto system = std::find(out.ids.begin(), out.ids.end(), im_start);
  if (system == out.ids.end()) throw std::runtime_error("Krea: missing system turn");
  const auto user = std::find(std::next(system), out.ids.end(), im_start);
  if (user == out.ids.end()) throw std::runtime_error("Krea: missing user turn");
  const auto user_header = tokenizer.encode("user\n");
  out.conditioning_begin = std::size_t(user - out.ids.begin());
  if (std::size_t(out.ids.end() - user) > 1 + user_header.size() &&
      std::equal(user_header.begin(), user_header.end(), std::next(user))) {
    out.conditioning_begin += 1 + user_header.size();
  }
  return out;
}

namespace {

std::vector<__nv_bfloat16> encode_taps(text_encoder::Encoder& encoder, text_encoder::TokenBatch batch,
                                     std::size_t conditioning_begin, cudaStream_t stream) {
  const auto& cfg = text_encoder::config(encoder);
  if (cfg.hidden != Config::text_width) throw std::runtime_error("Krea: incompatible text encoder width");
  batch.apply_final_norm = false;
  batch.taps = k_text_taps;
  auto states = text_encoder::encode(encoder, batch, stream);
  const std::size_t layer_elems = batch.ids.size() * cfg.hidden;
  const std::size_t prefix_elems = conditioning_begin * cfg.hidden;
  const std::size_t kept_elems = layer_elems - prefix_elems;
  for (std::size_t i = 0; i < k_text_taps.size(); ++i) {
    auto* first = states.data() + i * layer_elems + prefix_elems;
    std::copy_n(first, kept_elems, states.data() + i * kept_elems);
  }
  states.resize(k_text_taps.size() * kept_elems);
  return states;
}

}

std::vector<__nv_bfloat16> encode(text_encoder::Encoder& encoder, std::string_view prompt, cudaStream_t stream) {
  const auto input = tokenize(text_encoder::tokenizer(encoder), prompt);
  return encode_taps(encoder, {.ids = input.ids}, input.conditioning_begin, stream);
}

GroundedTokens tokenize(const text_encoder::Tokenizer& tokenizer, std::string_view caption,
                        std::span<const text_encoder::Grid> grids, int merge) {
  if (grids.empty() || merge <= 0) throw std::runtime_error("Krea: grounded encoding requires vision grids");
  text_encoder::Tokens tokens;
  tokens.ids = tokenizer.encode(k_prefix);
  GroundedTokens layout;
  layout.conditioning_begin = tokens.ids.size();
  tokens.grids.assign(grids.begin(), grids.end());
  const auto start_id = tokenizer.special_id("<|vision_start|>");
  const auto pad_id = tokenizer.special_id("<|image_pad|>");
  const auto end_id = tokenizer.special_id("<|vision_end|>");
  std::vector<std::pair<int, int>> spans;
  for (const auto [h, w] : grids) {
    if (h <= 0 || w <= 0 || h % merge || w % merge) throw std::runtime_error("Krea: invalid vision grid");
    tokens.ids.push_back(start_id);
    const int begin = int(tokens.ids.size());
    const int count = (h / merge) * (w / merge);
    spans.emplace_back(begin, count);
    layout.vision_spans.emplace_back(begin, begin + count);
    tokens.ids.insert(tokens.ids.end(), count, pad_id);
    tokens.ids.push_back(end_id);
  }
  layout.caption_begin = tokens.ids.size() - layout.conditioning_begin;
  text_encoder::append_text(tokens, tokenizer, std::string(caption).append(k_suffix));
  text_encoder::fill_positions(tokens, spans, 0, 0.f, merge);
  layout.ids = std::move(tokens.ids);
  layout.positions = std::move(tokens.positions);
  return layout;
}

GroundedEncoding encode(text_encoder::Encoder& encoder, std::string_view caption, std::span<const media::RgbView> images,
                        int grounding_px, cudaStream_t stream, text_encoder::VisionFeatures* capture) {
  const auto& cfg = text_encoder::config(encoder);
  if (!cfg.has_vision() || images.empty()) throw std::runtime_error("Krea: grounded encoding requires vision and images");
  std::vector<std::vector<float>> pixels;
  std::vector<text_encoder::Picture> pictures;
  std::vector<text_encoder::Grid> grids;
  for (auto image : images) {
    const auto capped = media::cap_long_side(image.size, grounding_px);
    const auto [h, w] = text_encoder::smart_resize(capped.h, capped.w, cfg.patch_size, cfg.spatial_merge);
    std::vector<float> downscaled;
    if (capped != image.size) {
      downscaled = media::resize_area(image, capped);
      image = {downscaled, capped};
    }
    pixels.push_back(media::resize_bilinear(image, {h, w}));
    pictures.push_back({.h = h, .w = w, .vision_keep = {}, .rgb_f32 = pixels.back().data()});
    grids.push_back({h / cfg.patch_size, w / cfg.patch_size});
  }
  auto layout = tokenize(text_encoder::tokenizer(encoder), caption, grids, cfg.spatial_merge);
  auto taps = encode_taps(encoder, {.ids = layout.ids, .positions = layout.positions, .pictures = pictures,
                                   .grids = grids, .vision_spans = layout.vision_spans, .capture_vision = capture,
                                   .vision_precision = {text_encoder::PositionPrecision::bf16, flash::Dtype::fp16}},
                          layout.conditioning_begin, stream);
  return {std::move(taps), std::move(layout)};
}

}
