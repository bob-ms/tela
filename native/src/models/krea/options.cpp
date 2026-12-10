#include "models/krea/options.h"

#include "engine/options.h"
#include "models/krea/config.h"

namespace h3::models::krea {
namespace {

[[noreturn]] void invalid(const std::string& field, std::string_view reason) {
  throw engine::ValidationError(field + " " + std::string(reason), field);
}

}

std::span<const engine::OptionDef> option_defs() noexcept {
  static constexpr engine::OptionDef k_options[] = {{"noise", engine::OptionKind::host_path}};
  return k_options;
}

std::filesystem::path scene_noise(const engine::Options& opts) {
  std::filesystem::path noise;
  for (const auto& raw : opts.extra) {
    const auto [key, value, _] = parse::split_pair(raw, true);
    if (key != "noise") invalid(key, "is not a Krea option");
    if (noise.empty()) parse::set_path(noise, key, value);
    else invalid(key, "may only be set once");
  }
  return noise;
}

void validate(const engine::Options& opts) {
  (void)scene_noise(opts);
  if (opts.steps != 0 && opts.steps != Config::scene_steps && opts.steps != Config::regional_steps)
    invalid("steps", "must be 9 for Krea scenes or 12 for regional edits");
  if (opts.has_explicit_sampler && opts.sampler_name != "euler") invalid("sampler", "must be euler for Krea scenes");
  if (opts.cfg_scale > 1.f || !opts.prompt_neg.empty()) invalid("cfg", "does not support negative guidance for Krea scenes");
}

std::filesystem::path find_default_ckpt(std::span<const parse::ModelRoot> roots, bool) {
  static constexpr std::string_view k_names[] = {
      "Krea 2/realistic/SICK_OLLIE_Krea2-int8_convrot.safetensors",
      "SICK_OLLIE_Krea2-int8_convrot.safetensors",
  };
  return parse::find_first_file(roots, "diffusion_models", k_names);
}

}
