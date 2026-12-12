#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace tela::engine {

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

struct FaceRegion {
  double x0, y0, x1, y1;
  bool operator==(const FaceRegion&) const = default;
};

enum class FaceMaskMode { parse, ellipse };

struct FaceMaskOptions {
  FaceMaskMode mode = FaceMaskMode::parse;
  int target = 4096;
  double max_mp = 2.0;
  bool allow_fewer = false;
  std::vector<FaceRegion> regions;
  std::vector<std::optional<FaceRegion>> forced;
};

struct FaceMaskReport {
  std::vector<std::size_t> face_slots;
  int extra_faces = 0;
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
  std::optional<FaceMaskOptions> face_masks;

  bool empty() const noexcept {
    return regions.empty() && description.empty() && crop == 0 && characters.empty() && !routing && !face_masks;
  }
};

}
