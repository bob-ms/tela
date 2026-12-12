#pragma once

#include "engine/image_edit.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace tela::text_encoder { class Tokenizer; }

namespace tela::models::krea::regional {

struct Span { int begin, end; };

struct Clause {
  std::size_t slot;
  Span tokens;
};

struct Caption {
  std::string builder;
  std::string text;
  std::vector<Clause> clauses;
};

struct Canvas { int width, height; };
struct Grid { int rows, cols; };
struct Sequence { int text_rows, scene_rows, caption_start; };

struct RegionMask {
  std::size_t slot;
  float strength;
  std::vector<float> target;

  std::vector<float> scales(int rows) const;
};

struct Routing {
  std::vector<Span> spans;
  std::vector<std::uint8_t> owner;
  std::vector<std::uint8_t> membership;
};

Caption compile(const text_encoder::Tokenizer& tokenizer, const engine::Edits& edits);
std::vector<RegionMask> masks(const engine::Edits& edits, const Caption& caption, Canvas canvas, Grid grid);
Routing route(const engine::Edits& edits, const Caption& caption, Canvas canvas, Grid grid, Sequence sequence);

std::vector<float> cover(std::span<const float> rgb, Canvas source, Canvas canvas);
std::vector<std::uint8_t> crop(std::span<const std::uint8_t> rgb, Canvas canvas, int side_px);
std::vector<std::uint8_t> crop(std::span<const std::uint8_t> rgb, Canvas canvas, engine::PixelBox rect);
std::vector<float> crop(std::span<const float> rgb, Canvas canvas, engine::PixelBox rect);

}
