#include "models/krea/face.h"

namespace h3::models::krea::face {

std::vector<Mask> masks(media::Rgb8View frame, int count, facemask::Mode mode, const facemask::Assets& assets,
                        facemask::Execution run) {
  const auto boxes = facemask::select(facemask::detect(frame, assets.face, run), count);
  std::vector<Mask> result;
  std::vector<engine::PixelBox> crops;
  for (const auto box : boxes) {
    const auto g = geometry({box.x0, box.y0, box.x1, box.y1}, frame.size);
    result.push_back({box, g, {}});
    crops.push_back(g.crop);
  }
  if (mode == facemask::Mode::ellipse) {
    for (std::size_t i = 0; i < result.size(); ++i)
      result[i].alpha = facemask::ellipse(boxes, i, frame.size, crops[i]);
    return result;
  }
  const auto people = facemask::segment(frame, assets.person, run);
  const auto labels = facemask::labels(frame, crops, assets.parser, run);
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i].alpha = facemask::parse(boxes, i, frame.size, crops[i], labels[i], people);
  return result;
}

}
