#include "check.h"
#include "models/common/image_resize.h"
#include "models/krea/text.h"
#include "models/qwen3vl/qwen3vl_tokens.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace {
using namespace tela;

void resize() {
  constexpr std::array gray{0, 5, 40, 120, 255, 10, 25, 60, 160, 200, 20, 80, 100, 170, 210};
  std::vector<float> rgb;
  for (int v : gray) rgb.insert(rgb.end(), {v / 255.f, v / 255.f, v / 255.f});
  const media::RgbView input{rgb, {3, 5}};
  const auto capped = media::cap_long_side(input.size, 3);
  check::require(capped == media::ImageSize{2, 3}, "area cap dimensions");
  const auto area = media::resize_area(input, capped);
  constexpr std::array expected_area{.039215688f, .267973870f, .720588207f, .132352948f, .388888866f, .725490212f};
  const auto bilinear = media::resize_bilinear({area, capped}, {3, 5});
  constexpr std::array expected_bilinear{
      .039215688f, .130718976f, .267973870f, .539542556f, .720588207f,
      .085784316f, .182843149f, .328431368f, .565196157f, .723039210f,
      .132352948f, .234967321f, .388888866f, .590849698f, .725490212f};
  for (std::size_t i = 0; i < expected_area.size(); ++i)
    check::require(std::abs(area[3 * i] - expected_area[i]) <= 2e-7f, "Comfy area sample");
  for (std::size_t i = 0; i < expected_bilinear.size(); ++i)
    check::require(std::abs(bilinear[3 * i] - expected_bilinear[i]) <= 2e-7f, "Torch bilinear sample");
  using text_encoder::smart_resize;
  check::require(smart_resize(432, 768, 16, 2) == std::pair{448, 768}, "resize ties to even up");
  check::require(smart_resize(96, 80, 16, 2) == std::pair{96, 64}, "resize ties to even down");
  check::require(smart_resize(16, 32, 16, 2) == std::pair{64, 96}, "resize minimum area");
  check::require(smart_resize(10000, 4000, 16, 2) == std::pair{5664, 2240}, "resize maximum area");
}

void layout() {
  const text_encoder::Tokenizer tokenizer(check::repo("native/assets/qwen2-tokenizer"));
  constexpr std::array grids{text_encoder::Grid{4, 6}, text_encoder::Grid{6, 4}};
  const auto out = models::krea::tokenize(tokenizer, "Scene background: fog. Mercy and b3rt0.", grids, 2);
  constexpr std::array ids{
      151644, 8948, 198, 74785, 279, 2168, 553, 44193, 279, 1894, 11, 6083, 11, 1379, 11, 10434, 11, 12194,
      11, 1467, 11, 27979, 11871, 315, 279, 6171, 323, 4004, 25, 151645, 198, 151644, 872, 198, 151652,
      151655, 151655, 151655, 151655, 151655, 151655, 151653, 151652, 151655, 151655, 151655, 151655, 151655,
      151655, 151653, 10019, 4004, 25, 30249, 13, 63694, 323, 293, 18, 3342, 15, 13, 151645, 198, 151644, 77091, 198};
  check::require(std::ranges::equal(out.ids, ids), "Comfy grounded token IDs");
  check::require(out.conditioning_begin == 34 && out.caption_begin == 16, "conditioning-relative caption origin");
  constexpr std::array spans{std::pair{35, 41}, std::pair{43, 49}};
  check::require(std::ranges::equal(out.vision_spans, spans), "expanded image spans");
  constexpr std::array<float, 16> rows{34, 35, 35, 35, 36, 36, 36, 38, 39, 40, 40, 41, 41, 42, 42, 43};
  constexpr std::array<float, 16> cols{34, 35, 36, 37, 35, 36, 37, 38, 39, 40, 41, 40, 41, 40, 41, 43};
  check::require(std::ranges::equal(std::span(out.positions).subspan(ids.size() + 34, 16), rows), "Comfy row mRoPE");
  check::require(std::ranges::equal(std::span(out.positions).subspan(2 * ids.size() + 34, 16), cols), "Comfy col mRoPE");
}
}

int main() {
  return check::run("krea_grounding", [] { resize(); layout(); });
}
