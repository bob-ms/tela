#include "models/krea/options.h"

#include "engine/image_edit.h"
#include "engine/options.h"
#include "models/krea/config.h"

#include <algorithm>

namespace tela::models::krea {
namespace {

[[noreturn]] void invalid(const std::string& field, std::string_view reason) {
  throw engine::ValidationError(field + " " + std::string(reason), field);
}

}

std::span<const engine::OptionDef> option_defs() noexcept {
  using enum engine::OptionKind;
  static constexpr engine::OptionDef k_options[] = {
      {"noise", host_path},
      {"scheduler", text, engine::HttpPolicy::allow},
      {"rediverse", flag, engine::HttpPolicy::allow},
      {"scene-text-encoder", text, engine::HttpPolicy::allow},
  };
  return k_options;
}

SceneOptions parse_scene(const engine::Options& opts) {
  SceneOptions scene;
  for (const auto& raw : opts.extra) {
    const auto [key, value, _] = parse::split_pair(raw, true);
    if (key == "noise" && scene.noise.empty()) {
      parse::set_path(scene.noise, key, value);
    } else if (key == "scheduler" && !scene.scheduler) {
      static constexpr std::pair<std::string_view, sampler::Scheduler> k_schedulers[] = {
          {"simple", sampler::Scheduler::simple}, {"beta", sampler::Scheduler::beta}};
      scene.scheduler = parse::named(key, value, k_schedulers);
    } else if (key == "rediverse" && !scene.rediverse) {
      scene.rediverse = parse::toggle(key, value);
    } else if (key == "scene-text-encoder" && !scene.encoder) {
      static constexpr std::pair<std::string_view, SceneEncoder> k_encoders[] = {
          {"Huihui-Qwen3-VL-4B-Instruct-abliterated", SceneEncoder::huihui}, {"qwen3vl_4b", SceneEncoder::stock}};
      scene.encoder = parse::named(key, value, k_encoders);
    } else if (std::ranges::find(option_defs(), key, &engine::OptionDef::key) != option_defs().end())
      invalid(key, "may only be set once");
    else invalid(key, "is not a Krea option");
  }
  if (scene.encoder && !opts.text_encoder.empty()) invalid("scene-text-encoder", "cannot be combined with text-encoder");
  return scene;
}

void validate(const engine::Options& opts) {
  const auto scene = parse_scene(opts);
  if (opts.steps < 0 || opts.steps > Config::steps_max) invalid("steps", "must be in 1..100 when supplied");
  if (opts.steps == 1 && scene.rediverse.value_or(true)) invalid("steps", "must be at least 2 with ReDiverse");
  if (opts.has_explicit_sampler && opts.sampler_name != "euler") invalid("sampler", "must be euler for Krea");
  if (opts.has_explicit_megapixels) invalid("megapixels", "is unsupported by Krea; supply width and height");
  if (opts.cfg_scale > 1.f || !opts.prompt_neg.empty()) invalid("cfg", "does not support negative guidance for Krea");
}

void validate_edit(const SceneOptions& opts, int steps, bool has_loras, const engine::Edits& edits) {
  if (opts.scheduler) invalid("scheduler", "is only supported on Krea generations");
  if (opts.rediverse) invalid("rediverse", "is only supported on Krea generations");
  if (opts.encoder) invalid("scene-text-encoder", "is only supported on Krea generations");
  if (steps != 0 && steps != Config::regional_steps) invalid("steps", "must be 12 for Krea edits; set face steps per character");
  if (edits.characters.empty()) return;
  if (!opts.noise.empty()) invalid("noise", "is not supported on Krea face passes");
  if (has_loras) invalid("lora", "must be set per character on Krea face passes");
  for (std::size_t i = 0; i < edits.characters.size(); ++i) {
    const auto& ch = edits.characters[i];
    const int count = ch.steps.value_or(Config::regional_steps);
    if (count < 1 || count > Config::steps_max) invalid("characters[" + std::to_string(i) + "].steps", "must be in 1..100");
    if (ch.denoise > 0.) {
      try { (void)sampler::schedule(sampler::Scheduler::simple, count, ch.denoise); }
      catch (const std::runtime_error& e) { invalid("characters[" + std::to_string(i) + "].denoise", e.what()); }
    }
  }
}

void validate_image(const engine::Options& opts, const engine::Edits& edits) {
  if (!edits.empty()) validate_edit(parse_scene(opts), opts.steps, !opts.loras.empty(), edits);
}

std::filesystem::path find_default_ckpt(std::span<const parse::ModelRoot> roots, bool) {
  static constexpr std::string_view k_names[] = {
      "Krea 2/realistic/SICK_OLLIE_Krea2-int8_convrot.safetensors",
      "SICK_OLLIE_Krea2-int8_convrot.safetensors",
  };
  return parse::find_first_file(roots, "diffusion_models", k_names);
}

}
