#pragma once

#include "engine/pipeline.h"
#include "models/krea/request.h"

#include <nlohmann/json.hpp>

namespace h3::models::krea {

std::span<const engine::OptionDef> option_defs() noexcept;
void validate(const engine::Options& opts);
Edits parse_edits(const nlohmann::json& fields, int width, std::size_t images);
std::filesystem::path find_default_ckpt(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4);

}
