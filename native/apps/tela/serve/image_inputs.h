#pragma once

#include "render_spec.h"

#include <map>

namespace tela::cli::serve_detail {

bool is_indexed_image(std::string_view key);

struct ImageInputs {
  bool take_multipart(const std::string& key, std::string_view value, const MediaResolver& resolver);
  void take_image(const std::string& key, std::string path);
  void take_json(nlohmann::json& fields, const MediaResolver& resolver);
  void bind(RenderSpec& spec, const MediaResolver& resolver, bool accepts_krea_fields, bool has_openai_mask);

 private:
  bool take_field(const std::string& key, const nlohmann::json& value);
  std::map<std::size_t, std::string> images_;
  nlohmann::json fields_ = nlohmann::json::object();
};

}
