#include "serve/image_inputs.h"

#include "engine/image_edit_parse.h"

#include <algorithm>
#include <array>

namespace tela::cli::serve_detail {
namespace {

constexpr std::array k_edit_fields{"regions", "characters", "description", "crop", "routing", "face_masks"};

bool is_edit_field(std::string_view key) { return std::ranges::find(k_edit_fields, key) != k_edit_fields.end(); }

std::string image_field(std::size_t index) { return "image[" + std::to_string(index) + "]"; }

std::size_t image_index(const std::string& key) {
  std::size_t index = 0;
  const std::string_view digits = std::string_view(key).substr(6, key.size() - 7);
  if (!key.ends_with(']') || !read_integer(digits, index) || key != image_field(index))
    throw BadRequest("expected image[<non-negative index>]", key);
  return index;
}

template <class Slots>
void bind_loras(Slots& slots, const MediaResolver& resolver, std::string_view name) {
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const std::string field = std::string(name) + "[" + std::to_string(i) + "].lora";
    slots[i].look.lora = resolver.resolve_asset_id(field, slots[i].look.lora, "loras");
  }
}

}

bool is_indexed_image(std::string_view key) { return key.starts_with("image[") && key != "image[]"; }

bool ImageInputs::take_field(const std::string& key, const nlohmann::json& value) {
  if (!is_edit_field(key)) return false;
  if (fields_.contains(key)) throw BadRequest("duplicate '" + key + "'", key);
  fields_[key] = value;
  return true;
}

bool ImageInputs::take_multipart(const std::string& key, std::string_view value, const MediaResolver& resolver) {
  if (is_indexed_image(key)) {
    take_image(key, resolver.resolve_media(key, value));
    return true;
  }
  if (!is_edit_field(key)) return false;
  if (key == "description") return take_field(key, std::string(value));
  const auto json = nlohmann::json::parse(value, nullptr, false);
  if (json.is_discarded()) throw BadRequest("invalid JSON in '" + key + "'", key);
  return take_field(key, json);
}

void ImageInputs::take_image(const std::string& key, std::string path) {
  const auto index = image_index(key);
  if (classify_media_ext(path_from_utf8(path).extension().string()) != RefKind::image)
    throw BadRequest("'" + key + "' must be an image", key);
  if (!images_.try_emplace(index, std::move(path)).second) throw BadRequest("duplicate '" + key + "'", key);
}

void ImageInputs::take_json(nlohmann::json& j, const MediaResolver& resolver) {
  for (auto it = j.begin(); it != j.end();) {
    const auto& key = it.key();
    if (is_indexed_image(key)) {
      if (!it->is_string()) throw BadRequest("'" + key + "' must be a string", key);
      take_image(key, resolver.resolve_media(key, it->get_ref<const std::string&>()));
    } else if (!take_field(key, *it)) {
      ++it;
      continue;
    }
    it = j.erase(it);
  }
}

void ImageInputs::bind(RenderSpec& spec, const MediaResolver& resolver, bool accepts_krea_fields, bool has_openai_mask) {
  if (!accepts_krea_fields) {
    for (const char* field : k_edit_fields)
      if (fields_.contains(field)) throw BadRequest("'" + std::string(field) + "' requires a Krea image edit", field);
  }
  if (!images_.empty() && !spec.refs.empty()) throw BadRequest("indexed images cannot be mixed with unindexed images", "image");
  if (!fields_.empty() && has_openai_mask) throw BadRequest("use an indexed character mask with Krea edit fields", "mask");
  std::size_t index = 0;
  for (auto& [i, path] : images_) {
    if (i != index) throw BadRequest("missing '" + image_field(index) + "'", image_field(index));
    spec.refs.push_back(std::move(path));
    ++index;
  }
  spec.edits = engine::parse_edits(fields_, spec.width, images_.size());
  bind_loras(spec.edits.regions, resolver, "regions");
  bind_loras(spec.edits.characters, resolver, "characters");
}

}
