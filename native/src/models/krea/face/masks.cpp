#include "models/krea/face.h"

#include "models/facemask/mask.h"

#include <algorithm>

namespace tela::models::krea::face {

Masks masks(media::Rgb8View frame, int count, const engine::FaceMaskOptions& options,
            const facemask::Assets& assets, facemask::Execution run) {
  const bool every_face_forced = !options.forced.empty() && std::ranges::all_of(options.forced, [](const auto& box) { return box.has_value(); });
  const auto detected = every_face_forced ? std::vector<facemask::Box>{} : facemask::detect(frame, assets.face, run);
  const auto found = facemask::select(detected, count, frame.size, options);
  Masks result{std::vector<std::optional<Mask>>(found.slots.size()), {{}, found.extra_faces}};
  std::vector<facemask::Box> boxes;
  std::vector<engine::PixelBox> crops;
  for (std::size_t slot = 0; slot < found.slots.size(); ++slot) {
    if (!found.slots[slot]) continue;
    const auto box = *found.slots[slot];
    const auto g = geometry({box.x0, box.y0, box.x1, box.y1}, frame.size, options.target, options.max_mp);
    result.slots[slot] = Mask{box, g, {}};
    result.report.face_slots.push_back(slot);
    boxes.push_back(box);
    crops.push_back(g.crop);
  }
  if (boxes.empty()) return result;
  std::vector<facemask::Plane> people, labels;
  if (options.mode == engine::FaceMaskMode::parse) {
    people = facemask::segment(frame, assets.person, run);
    labels = facemask::labels(frame, crops, assets.parser, run);
  }
  auto alpha = facemask::rasterize(boxes, frame.size, crops, options.mode, labels, people);
  for (std::size_t i = 0; i < alpha.size(); ++i) result.slots[result.report.face_slots[i]]->alpha = std::move(alpha[i]);
  return result;
}

}
