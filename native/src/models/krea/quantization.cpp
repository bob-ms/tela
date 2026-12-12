#include "models/krea/quantization.h"

#include <nlohmann/json.hpp>

#include <stdexcept>

namespace tela::models::krea::quantization {
namespace {

using Json = nlohmann::json;
constexpr int k_convrot_group_size = 256;
constexpr std::string_view k_weight_suffix = ".weight";

Json read_layers(const Safetensors& file) {
  const auto it = file.metadata().find("_quantization_metadata");
  if (it == file.metadata().end()) throw std::runtime_error("missing Krea _quantization_metadata");
  auto meta = Json::parse(it->second, nullptr, false);
  if (!meta.is_object() || !meta.contains("format_version") || meta["format_version"] != "1.0")
    throw std::runtime_error("Krea _quantization_metadata requires format_version 1.0");
  if (!meta.contains("layers") || !meta["layers"].is_object() || meta["layers"].empty())
    throw std::runtime_error("Krea _quantization_metadata requires a nonempty layers object");
  return std::move(meta["layers"]);
}

}

void validate(const Safetensors& file) {
  for (const auto& name : file.names()) {
    if (name.ends_with(".comfy_quant"))
      throw std::runtime_error(name + ": Krea does not support per-layer .comfy_quant");
  }
  const auto layers = read_layers(file);
  const Json convrot = {{"format", "int8_tensorwise"}, {"convrot", true},
                        {"convrot_groupsize", k_convrot_group_size}};
  std::size_t count = 0;
  for (const auto& name : file.names()) {
    const auto& weight = file.at(name);
    if (weight.dtype != Dtype::i8) continue;
    if (!name.ends_with(k_weight_suffix) || weight.shape.size() != 2 || weight.shape[0] <= 0 ||
        weight.shape[1] <= 0 || weight.shape[1] % k_convrot_group_size != 0)
      throw std::runtime_error(name + ": expected an int8 matrix with columns divisible by 256");
    const auto layer = name.substr(0, name.size() - k_weight_suffix.size());
    const auto it = layers.find(layer);
    if (it == layers.end() || *it != convrot || !(*it)["convrot_groupsize"].is_number_integer())
      throw std::runtime_error(layer + ": expected int8_tensorwise ConvRot metadata with group size 256");
    expect_tensor(file, layer + ".weight_scale", Dtype::f32, {weight.shape[0], 1});
    ++count;
  }
  if (count != layers.size()) throw std::runtime_error("Krea quantization metadata contains entries without int8 weights");
}

}
