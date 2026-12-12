#pragma once

#include "engine/pipeline.h"
#include "models/krea/sampler.h"

#include <string_view>

namespace tela::models::krea {

inline constexpr std::string_view k_scene_encoder = "Huihui-Qwen3-VL-4B-Instruct-abliterated_bf16.safetensors";
enum class SceneEncoder : std::uint8_t { huihui, stock };

struct SceneOptions {
  std::filesystem::path noise;
  std::optional<sampler::Scheduler> scheduler;
  std::optional<bool> rediverse;
  std::optional<SceneEncoder> encoder;
};

std::span<const engine::OptionDef> option_defs() noexcept;
SceneOptions parse_scene(const engine::Options& opts);
void validate(const engine::Options& opts);
void validate_image(const engine::Options& opts, const engine::Edits& edits);
void validate_edit(const SceneOptions& opts, int steps, bool has_loras, const engine::Edits& edits);
std::filesystem::path find_default_ckpt(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4);

}
