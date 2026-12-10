#include "models/krea/adapters.h"

#include "core/bump.h"
#include "core/check.h"
#include "models/krea/config.h"

#include <algorithm>
#include <charconv>
#include <format>

namespace h3::models::krea::adapters {
namespace {

constexpr auto k_apply = lora::Apply::branch;
constexpr std::size_t k_fold_workspace_bytes = std::size_t(64) << 20;

using Names = std::pair<std::string_view, std::string_view>;
constexpr Names k_leaves[] = {
    {"attn.to_q", "attn.wq"}, {"attn.to_k", "attn.wk"}, {"attn.to_v", "attn.wv"},
    {"attn.to_gate", "attn.gate"}, {"attn.to_out.0", "attn.wo"}, {"attn.to_out", "attn.wo"},
    {"ff.gate", "mlp.gate"}, {"ff.up", "mlp.up"}, {"ff.down", "mlp.down"},
};
constexpr Names k_stems[] = {
    {"transformer_blocks", "blocks"},
    {"text_fusion.layerwise_blocks", "txtfusion.layerwise_blocks"},
    {"text_fusion.refiner_blocks", "txtfusion.refiner_blocks"},
};
constexpr Names k_top[] = {
    {"img_in", "first"}, {"time_embed.linear_1", "tmlp.0"}, {"time_embed.linear_2", "tmlp.2"},
    {"time_mod_proj", "tproj.1"}, {"txt_in.linear_1", "txtmlp.1"}, {"txt_in.linear_2", "txtmlp.3"},
    {"text_fusion.projector", "txtfusion.projector"}, {"final_layer.linear", "last.linear"},
};

std::string signature(std::string_view name) {
  std::string key;
  key.reserve(name.size());
  for (char c : name)
    if (c != '.' && c != '_') key.push_back(c >= 'A' && c <= 'Z' ? char(c - 'A' + 'a') : c);
  return key;
}

std::string_view strip_wrappers(std::string_view raw) {
  constexpr std::string_view wrappers[]{"lora_unet_", "lora_transformer_", "lycoris_", "diffusion_model_", "transformer__"};
  for (;;) {
    raw = lora::strip_prefixes(raw);
    const auto found = std::ranges::find_if(wrappers, [&](std::string_view p) { return raw.starts_with(p); });
    if (found == std::end(wrappers)) break;
    raw.remove_prefix(found->size());
  }
  if (raw.starts_with("transformer_transformer_blocks_")) raw.remove_prefix(std::string_view("transformer_").size());
  return raw;
}

std::optional<lora::Alias> alias(const void*, std::string_view name) {
  const auto key = signature(strip_wrappers(name));
  for (const auto& [diffusers, native] : k_top)
    if (key == signature(diffusers) || key == signature(native)) return lora::Alias{std::string(native), 0, false, true};
  for (const auto& [diffusers, native] : k_stems) {
    const auto alternative = signature(diffusers), canonical = signature(native);
    const auto prefix = key.starts_with(alternative) ? std::string_view(alternative) : std::string_view(canonical);
    if (!key.starts_with(prefix)) continue;
    const auto rest = std::string_view(key).substr(prefix.size());
    int block = 0;
    const auto [end, error] = std::from_chars(rest.data(), rest.data() + rest.size(), block);
    if (error != std::errc{} || block < 0) return std::nullopt;
    const auto leaf = rest.substr(std::size_t(end - rest.data()));
    for (const auto& [diff_leaf, native_leaf] : k_leaves)
      if (leaf == signature(diff_leaf) || leaf == signature(native_leaf))
        return lora::Alias{std::format("{}.{}.{}", native, block, native_leaf), 0, false, true};
  }
  return std::nullopt;
}

void append(std::vector<lora::Stack>& stacks, std::span<const Lora> files, std::span<const lora::Linear> linears) {
  for (const auto& file : files) {
    if (file.strength == 0.f) continue;
    stacks.push_back(lora::open(std::array{lora::File{file.path, file.strength, k_apply}}, linears, policy()));
  }
}

void plan_shadows(Plan& result, std::span<const lora::Linear> linears) {
  Bump layout = Bump::measure();
  for (std::size_t slot = 0; slot < linears.size(); ++slot) {
    const auto& linear = linears[slot];
    auto& layer = result.weights.layers[slot];
    if (linear.branch != lora::BranchKind::shadow_fold || layer.factors.empty()) continue;
    const auto elems = std::size_t(linear.rows) * linear.cols;
    for (LoraPass p : {LoraPass::rest, LoraPass::first}) {
      if (layer.for_pass(p).empty()) continue;
      auto& shadow = layer.shadow[static_cast<std::size_t>(p)];
      if (p == LoraPass::first && layer.shared == layer.factors.size()) shadow = layer.shadow[0];
      else {
        layout.alloc<__nv_bfloat16>(elems);
        shadow = layout.offset - elems * sizeof(__nv_bfloat16);
      }
    }
    result.fold_bytes = std::max(result.fold_bytes, round_up(elems * sizeof(float), std::size_t(256)) + k_fold_workspace_bytes);
  }
  result.shadow_bytes = layout.bytes();
}

}

lora::KeyPolicy policy() noexcept { return {.alias = &alias, .use_metadata_alpha = false}; }

Plan plan(std::span<const lora::Linear> linears, const LoraSets& sets, PinnedUploader& uploader) {
  Plan result;
  if (sets.shared.empty() && sets.first_only.empty()) return result;
  std::vector<lora::Stack> stacks;
  append(stacks, sets.shared, linears);
  const auto shared_count = stacks.size();
  append(stacks, sets.first_only, linears);
  result.weights.layers.resize(linears.size());
  std::size_t bytes = 0;
  for (const auto& stack : stacks)
    for (const auto& linear : linears) bytes += lora::factor_bytes(stack, k_apply, linear.key);
  result.host.resize(bytes);
  std::size_t offset = 0;
  for (std::size_t i = 0; i < stacks.size(); ++i) {
    for (std::size_t slot = 0; slot < linears.size(); ++slot) {
      const auto& linear = linears[slot];
      const auto& stack = stacks[i];
      H3_CHECK(!lora::has_bias_entries(stack, k_apply, linear.key), "Krea LoRA: full bias deltas are not supported");
      const auto size = lora::factor_bytes(stack, k_apply, linear.key);
      if (size == 0) continue;
      auto* dst = result.host.data() + offset;
      const auto factors = lora::read_factors_host(stack, k_apply, linear.key, dst,
                                                  reinterpret_cast<std::uintptr_t>(dst), &uploader);
      offset += size;
      auto& layer = result.weights.layers[slot];
      layer.factors.insert(layer.factors.end(), factors.begin(), factors.end());
      if (i < shared_count) layer.shared = layer.factors.size();
    }
  }
  plan_shadows(result, linears);
  return result;
}

void Plan::upload(PinnedUploader& uploader, cudaStream_t stream) {
  weights.shadows.resize(shadow_bytes);
  if (host.empty()) return;
  weights.factors.resize(host.size());
  uploader.upload(weights.factors.at(0), host.data(), host.size(), stream);
  uploader.drain();
  const auto from = reinterpret_cast<std::uintptr_t>(host.data());
  const auto to = reinterpret_cast<std::uintptr_t>(weights.factors.at(0));
  for (auto& layer : weights.layers)
    for (auto& factor : layer.factors) factor = lora::rebase(factor, from, to);
  std::vector<std::byte>().swap(host);
}

const void* View::codes(std::size_t slot, const void* base) const {
  if (weights.layers.empty()) return base;
  const auto shadow = weights.layers[slot].shadow[static_cast<std::size_t>(pass)];
  return shadow && weights.shadows.capacity() > 0 ? weights.shadows.at(*shadow) : base;
}

std::span<const lora::Factors> View::branch(std::size_t slot) const {
  return weights.layers.empty() ? std::span<const lora::Factors>{} : weights.layers[slot].for_pass(pass);
}

void fold(const Weights& weights, std::size_t slot, const linear::Weight& base, std::byte* scratch,
          std::size_t scratch_bytes, cudaStream_t stream) {
  if (weights.layers.empty()) return;
  const auto& layer = weights.layers[slot];
  if (!layer.shadow[0] && !layer.shadow[1]) return;
  const auto float_bytes = round_up(std::size_t(base.rows) * base.cols * sizeof(float), std::size_t(256));
  auto* values = reinterpret_cast<float*>(scratch);
  for (LoraPass pass : {LoraPass::rest, LoraPass::first}) {
    const auto offset = layer.shadow[static_cast<std::size_t>(pass)];
    if (!offset || (pass == LoraPass::first && offset == layer.shadow[0])) continue;
    linear::dequantize_weight(linear::Format::bf16, base, values, stream);
    lora::fold(values, base.rows, base.cols, layer.for_pass(pass), stream, scratch + float_bytes, scratch_bytes - float_bytes);
    auto shadow = base;
    shadow.codes = weights.shadows.at(*offset);
    linear::quantize_weight(linear::Format::bf16, values, std::nullopt, shadow, stream);
  }
}

}
