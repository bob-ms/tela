#include "check.h"
#include "models/krea/quantization.h"
#include "synth_safetensors.h"

#include <array>
#include <nlohmann/json.hpp>
#include <string_view>

using namespace tela;

namespace {

using Json = nlohmann::json;
constexpr std::string_view k_layer = "model.diffusion_model.blocks.0.attn.wq";
const std::string k_weight = std::string(k_layer) + ".weight";
const std::string k_scale = std::string(k_layer) + ".weight_scale";

Json metadata() {
  return {{"format_version", "1.0"},
          {"layers", {{k_layer, {{"format", "int8_tensorwise"}, {"convrot", true}, {"convrot_groupsize", 256}}}}}};
}

test_synth::StBuilder checkpoint() {
  test_synth::StBuilder st;
  st.add_zeros(k_weight, Dtype::i8, {2, 256});
  return st;
}

void validate(const test_synth::StBuilder& st, const Json& meta) {
  check::ScratchDir root("krea_quantization");
  const auto path = root.dir / "weights.safetensors";
  const std::array<std::pair<std::string, std::string>, 1> entries{{{"_quantization_metadata", meta.dump()}}};
  st.write(path, entries);
  models::krea::quantization::validate(Safetensors(path));
}

void reject(const test_synth::StBuilder& st, const Json& meta, std::string_view reason) {
  const auto error = check::error_of([&] { validate(st, meta); });
  check::require(error.find(reason) != std::string::npos, "expected " + std::string(reason) + ", got: " + error);
}

}

int main() {
  auto st = checkpoint();
  st.add_f32(k_scale, {2, 1}, std::array{0.1f, 0.2f});
  const auto valid = metadata();
  int result = check::run("Krea accepts prefixed int8 convrot metadata", [&] { validate(st, valid); });
  result |= check::run("Krea rejects a different metadata version", [&] {
    auto meta = valid;
    meta["format_version"] = "2.0";
    reject(st, meta, "format_version");
  });
  result |= check::run("Krea requires an entry for every int8 weight", [&] {
    auto extra = checkpoint();
    extra.add_f32(k_scale, {2, 1}, std::array{0.1f, 0.2f});
    const std::string name = "model.diffusion_model.blocks.1.attn.wq";
    extra.add_zeros(name + ".weight", Dtype::i8, {2, 256});
    extra.add_f32(name + ".weight_scale", {2, 1}, std::array{0.1f, 0.2f});
    reject(extra, valid, name);
  });
  result |= check::run("Krea rejects an unknown quantization layout", [&] {
    auto meta = valid;
    meta["layers"][k_layer]["format"] = "int8_groupwise";
    reject(st, meta, k_layer);
  });
  result |= check::run("Krea requires rotated weights", [&] {
    auto meta = valid;
    meta["layers"][k_layer]["convrot"] = false;
    reject(st, meta, k_layer);
  });
  result |= check::run("Krea requires ConvRot group size 256", [&] {
    auto meta = valid;
    meta["layers"][k_layer]["convrot_groupsize"] = 128;
    reject(st, meta, k_layer);
  });
  result |= check::run("Krea requires a scale tensor", [&] { reject(checkpoint(), valid, k_scale); });
  result |= check::run("Krea requires a float32 scale", [&] {
    auto invalid = checkpoint();
    invalid.add_zeros(k_scale, Dtype::bf16, {2, 1});
    reject(invalid, valid, k_scale);
  });
  result |= check::run("Krea requires one scale per output row", [&] {
    auto invalid = checkpoint();
    invalid.add_f32(k_scale, {2}, std::array{0.1f, 0.2f});
    reject(invalid, valid, k_scale);
  });
  result |= check::run("Krea refuses per-layer comfy_quant", [&] {
    auto invalid = checkpoint();
    invalid.add_u8(std::string(k_layer) + ".comfy_quant", "{}");
    reject(invalid, valid, ".comfy_quant");
  });
  return result;
}
