#pragma once

#include "engine/image_edit.h"

#include <nlohmann/json.hpp>

namespace h3::engine {

Edits parse_edits(const nlohmann::json& fields, int width, std::size_t images);

}
