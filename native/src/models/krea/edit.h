#pragma once

#include "engine/image_edit.h"
#include "models/common/image_resize.h"

#include <vector>

namespace tela::models::krea::edit {

struct Fitted {
  engine::PixelBox crop;
  media::ImageSize size;
  std::vector<float> pixels;
};

struct Rows { int begin, end; };

struct Layout {
  Rows text, source, reference, target;
  std::vector<float> positions;
};

Fitted fit(media::RgbView input, media::ImageSize target);
Layout layout(media::ImageSize target, media::ImageSize source, media::ImageSize reference,
              int text_rows, bool reference_beside);

}
