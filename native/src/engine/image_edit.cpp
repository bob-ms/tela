#include "engine/image_edit_parse.h"

#include "engine/options.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <span>

namespace tela::engine {
namespace {

using nlohmann::json;

[[noreturn]] void invalid(const std::string& field, std::string_view reason) {
  throw ValidationError(field + " " + std::string(reason), field);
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

  bool boolean() const {
    if (!value.is_boolean()) invalid(path, "must be a boolean");
    return value.get<bool>();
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
  slot.object({"lora", "strength", "prompt", "denoise", "ref", "mask", "box",
               "steps", "identity_strength", "ref_boost", "color_match", "face_reference"});
  const auto image_index = [&](const Fields& field) {
    const auto index = std::size_t(field.integer(1));
    if (index >= images) invalid(field.path, "does not name an input image");
    if (!used.insert(index).second) invalid(field.path, "reuses an input index");
    return index;
  };
  Character ch{look(slot), slot.at("denoise").number(1), {}, {}};
  const bool face_reference = !slot.value.contains("face_reference") || slot.at("face_reference").boolean();
  if (face_reference) ch.ref = image_index(slot.at("ref"));
  else if (slot.value.contains("ref")) invalid(slot.name("ref"), "requires face_reference");
  if (slot.value.contains("steps")) ch.steps = slot.at("steps").integer(1);
  if (slot.value.contains("identity_strength")) ch.identity_strength = float(slot.at("identity_strength").number(2));
  if (slot.value.contains("ref_boost")) {
    if (!face_reference) invalid(slot.name("ref_boost"), "requires face_reference");
    ch.ref_boost = float(slot.at("ref_boost").number(1000));
  }
  if (slot.value.contains("color_match")) ch.color_match = slot.at("color_match").boolean();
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

FaceMaskOptions face_masks(const Fields& fields, std::span<const Character> characters) {
  fields.object({"mask", "target", "maxMp", "allowFewer", "regions", "forced"});
  if (characters.empty() || std::ranges::any_of(characters, [](const Character& ch) { return ch.mask.has_value(); }))
    invalid(fields.path, "requires a face pass without supplied masks");
  FaceMaskOptions options;
  if (fields.value.contains("mask")) {
    const auto mask = fields.at("mask");
    const auto name = mask.text();
    if (name == "ellipse") options.mode = FaceMaskMode::ellipse;
    else if (name != "parse") invalid(mask.path, "must be parse or ellipse");
  }
  if (fields.value.contains("target")) {
    const auto target = fields.at("target");
    options.target = target.integer(16);
    if (options.target > 16384 || options.target % 16 != 0)
      invalid(target.path, "must be a multiple of 16 in [16, 16384]");
  }
  if (fields.value.contains("maxMp")) {
    const auto max_mp = fields.at("maxMp");
    options.max_mp = max_mp.number(16);
    if (options.max_mp < .1) invalid(max_mp.path, "must be in [0.1, 16]");
  }
  if (fields.value.contains("allowFewer")) options.allow_fewer = fields.at("allowFewer").boolean();
  if (fields.value.contains("regions")) {
    const auto regions = fields.at("regions");
    if (!regions.value.is_array() || regions.value.size() != characters.size())
      invalid(regions.path, "must have one normalized [x0, y0, x1, y1] per character");
    for (std::size_t i = 0; i < characters.size(); ++i) {
      const auto box = regions.at(i);
      if (!box.value.is_array() || box.value.size() != 4) invalid(box.path, "must be [x0, y0, x1, y1]");
      const FaceRegion b{box.at(0).number(1), box.at(1).number(1), box.at(2).number(1), box.at(3).number(1)};
      if (b.x0 > b.x1 || b.y0 > b.y1) invalid(box.path, "must have ordered corners");
      options.regions.push_back(b);
    }
  }
  if (fields.value.contains("forced")) {
    const auto forced = fields.at("forced");
    if (options.regions.empty()) invalid(forced.path, "requires regions");
    if (!forced.value.is_array() || forced.value.size() != characters.size())
      invalid(forced.path, "must have one normalized [x0, y0, x1, y1] or null per character");
    for (std::size_t i = 0; i < characters.size(); ++i) {
      const auto box = forced.at(i);
      if (box.value.is_null()) {
        options.forced.emplace_back();
        continue;
      }
      if (!box.value.is_array() || box.value.size() != 4) invalid(box.path, "must be [x0, y0, x1, y1] or null");
      const FaceRegion b{box.at(0).number(1), box.at(1).number(1), box.at(2).number(1), box.at(3).number(1)};
      if (b.x0 >= b.x1 || b.y0 >= b.y1) invalid(box.path, "must have ordered corners");
      options.forced.push_back(b);
    }
  }
  return options;
}

}

Edits parse_edits(const nlohmann::json& fields, int width, std::size_t images) {
  const Fields request{fields, {}};
  request.object({"regions", "description", "crop", "characters", "routing", "face_masks"});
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
  if (fields.contains("routing")) {
    const auto routing = request.at("routing");
    result.routing = routing.boolean();
    if (result.regions.empty()) invalid(routing.path, "requires regions");
  }
  if (fields.contains("face_masks")) {
    if (!result.regions.empty() || result.crop || result.routing)
      invalid("face_masks", "cannot be used with regional edits or crop");
    result.face_masks = face_masks(request.at("face_masks"), result.characters);
  }
  return result;
}


}
