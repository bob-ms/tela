#include "models/krea/options.h"

#include "engine/options.h"
#include "models/krea/config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>

namespace h3::models::krea {
namespace {

using nlohmann::json;

[[noreturn]] void invalid(const std::string& field, std::string_view reason) {
  throw engine::ValidationError(field + " " + std::string(reason), field);
}

struct Fields {
  const json& value;
  std::string path;

  std::string name(std::string_view key) const {
    return path.empty() ? std::string(key) : path + "." + std::string(key);
  }

  Fields at(std::string_view key) const {
    if (const auto it = value.find(key); it != value.end()) return {*it, name(key)};
    invalid(name(key), "is required");
  }

  Fields at(std::size_t index) const { return {value[index], path + "[" + std::to_string(index) + "]"}; }

  void object(std::initializer_list<std::string_view> keys) const {
    if (!value.is_object()) invalid(path, "must be an object");
    for (const auto& [key, _] : value.items())
      if (std::ranges::find(keys, key) == keys.end()) invalid(name(key), "is unknown");
  }

  std::size_t slots() const {
    if (!value.is_array() || value.empty() || value.size() > 2) invalid(path, "must be an array of 1 or 2 objects");
    return value.size();
  }

  std::string text() const {
    if (!value.is_string() || value.get_ref<const std::string&>().empty()) invalid(path, "must be a non-empty string");
    return value.get<std::string>();
  }

  double number(double max, bool positive = false) const {
    if (!value.is_number()) invalid(path, "must be a number");
    const double x = value.get<double>();
    if (!std::isfinite(x) || x < 0 || x > max || (positive && x == 0))
      invalid(path, (positive ? "must be in (0, " : "must be in [0, ") + std::to_string(int(max)) + "]");
    return x;
  }

  int integer(int min) const {
    if (!value.is_number_integer() || value < min || value > std::numeric_limits<int>::max())
      invalid(path, "must be a representable integer >= " + std::to_string(min));
    return value.get<int>();
  }
};

CharacterLook look(const Fields& slot) {
  return {slot.at("lora").text(), slot.at("strength").number(2), slot.at("prompt").text()};
}

Region region(const Fields& slot) {
  slot.object({"lora", "strength", "prompt", "box"});
  const auto box = slot.at("box");
  box.object({"x", "y", "w", "h", "desc"});
  RegionBox b{box.at("x").number(1), box.at("y").number(1), box.at("w").number(1, true),
              box.at("h").number(1, true), box.at("desc").text()};
  if (b.x + b.w > 1 + 1e-9) invalid(box.name("w"), "extends beyond the frame");
  if (b.y + b.h > 1 + 1e-9) invalid(box.name("h"), "extends beyond the frame");
  return {look(slot), std::move(b)};
}

Character character(const Fields& slot, std::size_t images, std::set<std::size_t>& used) {
  slot.object({"lora", "strength", "prompt", "denoise", "ref", "mask", "box"});
  const auto image_index = [&](const Fields& field) {
    const auto index = std::size_t(field.integer(1));
    if (index >= images) invalid(field.path, "does not name an input image");
    if (!used.insert(index).second) invalid(field.path, "reuses an input index");
    return index;
  };
  Character ch{look(slot), slot.at("denoise").number(1), image_index(slot.at("ref")), {}};
  const bool has_mask = slot.value.contains("mask"), has_box = slot.value.contains("box");
  if (has_mask != has_box) invalid(slot.name(has_mask ? "box" : "mask"), "is required with the other mask field");
  if (has_mask) {
    const auto box = slot.at("box");
    box.object({"x", "y", "w", "h"});
    ch.mask = CharacterMask{image_index(slot.at("mask")),
                            {box.at("x").integer(0), box.at("y").integer(0), box.at("w").integer(1), box.at("h").integer(1)}};
  }
  return ch;
}

}

Edits parse_edits(const nlohmann::json& fields, int width, std::size_t images) {
  const Fields request{fields, {}};
  Edits result;
  if (fields.contains("regions")) {
    const auto regions = request.at("regions");
    for (std::size_t i = 0, n = regions.slots(); i < n; ++i) result.regions.push_back(region(regions.at(i)));
    if (!images) invalid("image[0]", "is required with regions");
    result.description = request.at("description").text();
  } else if (fields.contains("description")) result.description = request.at("description").text();
  if (fields.contains("crop")) {
    result.crop = request.at("crop").integer(0);
    if (result.crop > 0 && width == 0) invalid("crop", "requires an explicit width");
    if (width > 0 && 2 * std::int64_t(result.crop) >= width) invalid("crop", "must satisfy 2*crop < width");
  }
  if (fields.contains("characters")) {
    const auto characters = request.at("characters");
    if (!images) invalid("image[0]", "is required with characters");
    std::set<std::size_t> used;
    for (std::size_t i = 0, n = characters.slots(); i < n; ++i)
      result.characters.push_back(character(characters.at(i), images, used));
  }
  return result;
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
  if (opts.steps != 0 && opts.steps != Config::scene_steps) invalid("steps", "must be 9 for Krea scenes");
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
