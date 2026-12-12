#pragma once

#include "models/facemask/mask.h"

#include <array>

namespace tela::models::facemask {

struct Letterbox {
  media::ImageSize frame, content, canvas;
  int left, top;
  bool operator==(const Letterbox&) const = default;
};

struct Person {
  Box box;
  std::span<const float> coefficients;
};

Letterbox letterbox(media::ImageSize frame);
std::vector<float> letterbox(media::Rgb8View frame, Letterbox plan);
Box restore(Box canvas, Letterbox plan);
Plane retina(Person person, std::span<const float> prototypes, media::ImageSize proto, media::ImageSize frame);
std::vector<float> normalize(media::Rgb8View frame, engine::PixelBox crop, media::ImageSize size, double scale,
                             const std::array<float, 3>& mean, const std::array<float, 3>& deviation);

}
