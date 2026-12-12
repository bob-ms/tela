#include "check.h"
#include "lora_oracle.h"
#include "models/krea/adapters.h"
#include "models/krea/config.h"

#include <array>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace tela;
using check::require;

struct Target {
  std::string key;
  int rows, cols;
};

lora::Stack open(const fs::path& file, float strength) {
  namespace adapters = models::krea::adapters;
  return lora::open(std::array{lora::File{file, strength, lora::Apply::branch}}, adapters::linears(), adapters::policy());
}

void factor(lora_oracle::StBuilder& fixture, const std::string& key, int rows, int cols, Dtype dtype) {
  const std::vector<float> zeros(std::size_t(rows) * cols);
  if (dtype == Dtype::f32) fixture.add_f32(key, {rows, cols}, zeros);
  else if (dtype == Dtype::f16) fixture.add_f16(key, {rows, cols}, zeros);
  else fixture.add_bf16(key, {rows, cols}, zeros);
}

void low_rank(const fs::path& file, const std::string& stem, std::string_view down, std::string_view up,
              const Target& target, int rank, Dtype dtype, float alpha, float expected_scale) {
  lora_oracle::StBuilder fixture;
  factor(fixture, stem + std::string(down), rank, target.cols, dtype);
  factor(fixture, stem + std::string(up), target.rows, rank, dtype);
  if (alpha > 0.f) fixture.add_scalar(stem + ".alpha", Dtype::f32, alpha);
  fixture.write(file);
  const auto stack = open(file, 0.5f);
  const auto host = lora::read_host(stack, lora::Apply::branch, target.key);
  require(stack.stats.front().matched_adapters == 1 && stack.stats.front().skipped_tensors == 0, stem);
  require(host.items.size() == 1 && host.items.front().lora.rank == rank, "wrong LoRA target or rank: " + stem);
  require(host.items.front().scale == expected_scale, "wrong LoRA scale: " + stem);
}

void direct_kron(const fs::path& file) {
  const std::string stem = "diffusion_model.blocks.0.attn.wk";
  lora_oracle::StBuilder fixture;
  factor(fixture, stem + ".lokr_w1", 4, 4, Dtype::bf16);
  factor(fixture, stem + ".lokr_w2", 384, 1536, Dtype::bf16);
  fixture.add_scalar(stem + ".alpha", Dtype::bf16, __float2bfloat16_rn(9999220736.f));
  fixture.write(file);
  const auto stack = open(file, 0.8f);
  const auto host = lora::read_host(stack, lora::Apply::branch, "blocks.0.attn.wk");
  require(stack.stats.front().skipped_tensors == 0 && host.items.size() == 1, "b3rt0/realism LoKr must match");
  require(host.items.front().kind == lora::AdapterKind::kron && host.items.front().scale == 0.8f,
          "direct LoKr has no rank divisor, even with alpha");
}

void decomposed_kron(const fs::path& file) {
  const std::string stem = "transformer.text_fusion.refiner_blocks.1.ff.up";
  lora_oracle::StBuilder fixture;
  factor(fixture, stem + ".lokr_w1", 72, 40, Dtype::bf16);
  factor(fixture, stem + ".lokr_w2_a", 96, 8, Dtype::bf16);
  factor(fixture, stem + ".lokr_w2_b", 8, 64, Dtype::bf16);
  fixture.add_scalar(stem + ".alpha", Dtype::bf16, __float2bfloat16_rn(4.f));
  fixture.write(file);
  const auto stack = open(file, 1.4f);
  const auto host = lora::read_host(stack, lora::Apply::branch, "txtfusion.refiner_blocks.1.mlp.up");
  require(stack.stats.front().skipped_tensors == 0 && host.items.size() == 1, "diffusers LoKr must match txtfusion");
  require(host.items.front().kind == lora::AdapterKind::kron && host.items.front().scale == 0.7f,
          "decomposed LoKr alpha is divided by the inner rank");
}

void rejects_unmapped(const fs::path& file, const std::string& stem) {
  lora_oracle::StBuilder fixture;
  factor(fixture, stem + ".lora_A.weight", 1, 4, Dtype::bf16);
  factor(fixture, stem + ".lora_B.weight", 4, 1, Dtype::bf16);
  fixture.write(file);
  const auto error = check::error_of([&] { open(file, 1.f); });
  require(error.find("0 adapter tensors matched") != std::string::npos, "unsupported target must not bind: " + stem + " (" + error + ")");
}

void rejects_partial_match(const fs::path& file) {
  lora_oracle::StBuilder fixture;
  factor(fixture, "lora_unet_transformer_blocks_0_attn_to_q.lora_down.weight", 1, 6144, Dtype::bf16);
  factor(fixture, "lora_unet_transformer_blocks_0_attn_to_q.lora_up.weight", 6144, 1, Dtype::bf16);
  factor(fixture, "transformer.text_fusion.layerwise_blocks.0.attn.to_k.lora_A.weight", 1, 2560, Dtype::bf16);
  factor(fixture, "transformer.text_fusion.layerwise_blocks.0.attn.to_k.lora_B.weight", 2560, 1, Dtype::bf16);
  constexpr std::string_view unbound = "transformer_blocks.28.attn.to_q";
  factor(fixture, std::string(unbound) + ".lora_A.weight", 1, 6144, Dtype::bf16);
  factor(fixture, std::string(unbound) + ".lora_B.weight", 6144, 1, Dtype::bf16);
  fixture.write(file);
  const auto error = check::error_of([&] { open(file, 1.f); });
  require(error.find("2 unmatched tensor(s)") != std::string::npos && error.find(unbound) != std::string::npos,
          "partially bound Krea LoRA must identify its rejected keys: " + error);
}

void chunked_masks() {
  using models::krea::LoraPass;
  using namespace models::krea::adapters;
  constexpr int chunk = models::krea::Config::forward_chunk_rows;
  std::array<float, 2 * chunk + 1> first{}, second{};
  Weights weights;
  auto& layer = weights.layers.emplace_back();
  const auto factor = lora::Factors::make_lora(nullptr, nullptr, 8, 16, 1.f, 1.f, 1.f);
  layer.factors.assign(3, factor);
  layer.factors[0].row_scale = first.data();
  layer.factors[1].row_scale = second.data();
  layer.shared = 2;
  layer.slice_rows(int(first.size()));
  const View rest{weights, LoraPass::rest}, initial{weights, LoraPass::first};
  for (int start : {0, chunk, 2 * chunk}) {
    const auto a = rest.branch(0, start), b = initial.branch(0, start);
    require(a.size() == 2 && b.size() == 3 && a.data() == b.data(), "chunked pass window");
    require(a[0].row_scale == first.data() + start && a[1].row_scale == second.data() + start &&
                !b[2].row_scale, "chunk-local masks and unmasked factor");
  }
}

void pass_window() {
  using models::krea::LoraPass;
  using models::krea::adapters::Layer;
  Layer layer;
  layer.factors.push_back(lora::Factors::make_lora(nullptr, nullptr, 8, 16, 0.8f, 1.f, 0.8f));
  layer.shared = layer.factors.size();
  layer.factors.push_back(lora::Factors::make_lora(nullptr, nullptr, 8, 16, 1.f, 1.f, 1.f));
  require(layer.for_pass(LoraPass::first).size() == 2, "the first pass includes the ReDiverse window");
  const auto rest = layer.for_pass(LoraPass::rest);
  require(rest.size() == 1 && rest.front().scale == 0.8f && rest.data() == layer.for_pass(LoraPass::first).data(),
          "after the seam only the shared factor remains, without a second copy");
}

}

int main() {
  return check::run("krea_lora", [] {
    const check::ScratchDir temp("krea_lora");
    const auto file = temp.dir / "fixture.safetensors";
    low_rank(file, "diffusion_model.blocks.0.attn.wq", ".lora_A.weight", ".lora_B.weight",
             {"blocks.0.attn.wq", 6144, 6144}, 32, Dtype::f32, 0.f, 0.5f);
    low_rank(file, "diffusion_model.txtfusion.layerwise_blocks.0.attn.gate", ".lora_A.weight", ".lora_B.weight",
             {"txtfusion.layerwise_blocks.0.attn.gate", 2560, 2560}, 32, Dtype::bf16, 0.f, 0.5f);
    low_rank(file, "diffusion_model.blocks.0.attn.wk", ".lora_A.weight", ".lora_B.weight",
             {"blocks.0.attn.wk", 1536, 6144}, 256, Dtype::f16, 0.f, 0.5f);
    low_rank(file, "lora_unet_blocks_27_mlp_down", ".lora_down.weight", ".lora_up.weight",
             {"blocks.27.mlp.down", 6144, 16384}, 64, Dtype::bf16, 64.f, 0.5f);
    direct_kron(file);
    rejects_unmapped(file, "transformer_blocks.28.attn.to_q");
    rejects_unmapped(file, "text_fusion.refiner_blocks.2.ff.up");
    rejects_unmapped(file, "blocks.0.attn.qknorm.qnorm");
    rejects_partial_match(file);
    low_rank(file, "lora_unet_transformer_blocks_0_attn_to_q", ".lora_down.weight", ".lora_up.weight",
             {"blocks.0.attn.wq", 6144, 6144}, 8, Dtype::bf16, 4.f, 0.25f);
    decomposed_kron(file);
    pass_window();
    chunked_masks();
  });
}
