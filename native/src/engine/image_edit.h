#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace h3::engine {

struct RegionBox {
  double x, y, w, h;
  std::string desc;
};

struct PixelBox { int x, y, w, h; };

struct CharacterLook {
  std::string lora;
  double strength;
  std::string prompt;
};

struct Region {
  CharacterLook look;
  RegionBox box;
};

struct CharacterMask {
  std::size_t image;
  PixelBox box;
};

struct Character {
  CharacterLook look;
  double denoise;
  std::optional<std::size_t> ref;
  std::optional<CharacterMask> mask;
  std::optional<int> steps{};
  std::optional<float> identity_strength{}, ref_boost{};
  bool color_match = true;
};

struct Edits {
  std::vector<Region> regions;
  std::string description;
  int crop = 0;
  std::vector<Character> characters;
  bool routing = false;

  bool empty() const noexcept { return regions.empty() && description.empty() && crop == 0 && characters.empty() && !routing; }
};

}
