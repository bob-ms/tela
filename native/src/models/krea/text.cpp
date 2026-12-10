#include "models/krea/text.h"

#include "models/common/tokenizer.h"
#include "models/qwen3vl/qwen3vl.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>

namespace h3::models::krea {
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

std::vector<__nv_bfloat16> encode(text_encoder::Encoder& encoder, std::string_view prompt, cudaStream_t stream) {
  const auto& cfg = text_encoder::config(encoder);
  if (cfg.hidden != Config::text_width) throw std::runtime_error("Krea: incompatible text encoder width");
  const auto input = tokenize(text_encoder::tokenizer(encoder), prompt);
  auto states = text_encoder::encode(encoder, {.ids = input.ids, .apply_final_norm = false, .taps = k_text_taps}, stream);
  const std::size_t layer_elems = input.ids.size() * cfg.hidden;
  const std::size_t prefix_elems = input.conditioning_begin * cfg.hidden;
  const std::size_t kept_elems = layer_elems - prefix_elems;
  for (std::size_t i = 0; i < k_text_taps.size(); ++i) {
    auto* first = states.data() + i * layer_elems + prefix_elems;
    std::copy_n(first, kept_elems, states.data() + i * kept_elems);
  }
  states.resize(k_text_taps.size() * kept_elems);
  return states;
}

}
