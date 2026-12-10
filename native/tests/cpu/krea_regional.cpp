#include "check.h"
#include "models/common/tokenizer.h"
#include "models/krea/regional.h"

#include <algorithm>
#include <bit>
#include <limits>

namespace {

namespace regional = h3::models::krea::regional;
using h3::models::krea::Edits;
using h3::models::krea::Region;
using h3::text_encoder::Tokenizer;

template <class T>
struct Run { int count; T value; };

struct MaskFixture {
  std::size_t slot;
  std::span<const Run<std::uint32_t>> target;
  std::uint32_t mean;
};

struct Case {
  int width, height, text_rows, caption_start;
  std::string description;
  std::vector<Region> regions;
  std::string_view builder, caption;
  std::vector<regional::Span> local, shifted;
  std::span<const Run<std::uint8_t>> owners, membership;
  std::vector<MaskFixture> masks;
};

#include "krea_regional.inc"

template <class T>
std::vector<T> expand(std::span<const Run<T>> runs) {
  std::vector<T> result;
  for (const auto& [count, value] : runs) result.insert(result.end(), count, value);
  return result;
}

std::vector<float> floats(std::span<const Run<std::uint32_t>> runs) {
  std::vector<float> values;
  for (auto bits : expand(runs)) values.push_back(std::bit_cast<float>(bits));
  return values;
}

float max_diff(std::span<const float> got, std::span<const float> want) {
  check::require(got.size() == want.size(), "FP32 result length differs");
  float worst = 0.f;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const float delta = std::abs(got[i] - want[i]);
    worst = std::isfinite(delta) ? std::max(worst, delta) : std::numeric_limits<float>::infinity();
  }
  return worst;
}

void spans_match(std::span<const regional::Span> got, std::span<const regional::Span> want) {
  check::require(got.size() == want.size(), "V12 span count differs");
  for (std::size_t i = 0; i < want.size(); ++i) {
    check::require(got[i].begin == want[i].begin && got[i].end == want[i].end, "V12 token span differs");
  }
}

void check_masks(const Case& fixture, std::span<const regional::RegionMask> masks, int target_rows) {
  check::require(masks.size() == fixture.masks.size(), "V12 target mask count differs");
  float worst = 0.f;
  for (std::size_t i = 0; i < masks.size(); ++i) {
    const auto& want = fixture.masks[i];
    const auto& got = masks[i];
    check::require(got.slot == want.slot && got.strength == float(fixture.regions[want.slot].look.strength * 1.1),
                   "V12 active slot or effective LoRA strength differs");
    const auto target = floats(want.target);
    worst = std::max(worst, max_diff(got.target, target));
    std::vector<float> full(std::size_t(fixture.text_rows) + 2 * target_rows);
    std::ranges::transform(target, full.end() - target_rows, [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); });
    check::require(got.scales(int(full.size())) == full, "V12 main sequence row scales differ");
    check::require(got.scales(12) == std::vector<float>(12, std::bit_cast<float>(want.mean)),
                   "V12 short sequence bf16 mean differs");
    check::require(got.scales(target_rows) == std::vector<float>(full.end() - target_rows, full.end()),
                   "V12 target-only row scales differ at seq == grid size");
  }
  std::printf("LoRA masks max abs diff (FP32): %.9g\n", worst);
  check::require(worst == 0.f, "V12 FP32 masks differ");
}

void check_case(const Case& fixture, const Tokenizer& tokenizer) {
  const Edits edits{.regions = fixture.regions, .description = fixture.description};
  const regional::Canvas canvas{fixture.width, fixture.height};
  const regional::Grid grid{fixture.height / 16, fixture.width / 16};
  const int target_rows = grid.rows * grid.cols;
  const auto caption = regional::compile(tokenizer, edits);
  check::require(caption.builder == fixture.builder, "Ideogram builder JSON differs");
  check::require(caption.text == fixture.caption, "unified V12 caption differs");
  std::vector<regional::Span> local;
  for (const auto& clause : caption.clauses) local.push_back(clause.tokens);
  spans_match(local, fixture.local);
  const auto route = regional::route(edits, caption, canvas, grid, {fixture.text_rows, target_rows, fixture.caption_start});
  spans_match(route.spans, fixture.shifted);
  check::require(route.owner == expand(fixture.owners), "V12 blocking owner differs");
  check::require(route.membership == expand(fixture.membership), "V12 attraction membership differs");
  check_masks(fixture, regional::masks(edits, caption, canvas, grid), target_rows);
}

void check_filtered(const Tokenizer& tokenizer) {
  Edits edits{.regions = {k_overlap.regions.front(), k_single.regions.front()}, .description = k_single.description};
  edits.regions[0].look.strength = 0;
  const regional::Canvas canvas{k_single.width, k_single.height};
  const regional::Grid grid{canvas.height / 16, canvas.width / 16};
  const auto caption = regional::compile(tokenizer, edits);
  check::require(caption.text == k_single.caption, "zero-strength slot affected the caption");
  check::require(caption.clauses.size() == 1 && caption.clauses.front().slot == 1, "active clause lost its original slot");
  const auto masks = regional::masks(edits, caption, canvas, grid);
  check::require(masks.size() == 1 && masks.front().slot == 1 && masks.front().target == floats(k_single.masks.front().target),
                 "active LoRA mask did not keep its original slot and box");
  const auto route = regional::route(edits, caption, canvas, grid, {k_single.text_rows, grid.rows * grid.cols, k_single.caption_start});
  check::require(route.owner == expand(k_single.owners) && route.membership == expand(k_single.membership),
                 "active routing did not keep its original box in the first active region");
}

void check_cover() {
  const auto cover = regional::cover(floats(k_image_source), {4, 3}, {4, 5});
  const float error = max_diff(cover, floats(k_image_cover));
  std::printf("cover max abs diff (FP32): %.9g\n", error);
  check::require(error <= std::numeric_limits<float>::epsilon(), "torch cover differs");
}

void check_crop() {
  const auto rgb8 = [](auto runs) {
    std::vector<std::uint8_t> bytes;
    for (float pixel : floats(runs)) bytes.push_back(std::uint8_t(pixel * 255.f));
    return bytes;
  };
  check::require(regional::crop(rgb8(std::span(k_image_cover)), {4, 5}, 1) == rgb8(std::span(k_image_crop)),
                 "ImageCrop pixels differ");
}

}

int main() {
  const Tokenizer tokenizer(check::repo("native/assets/qwen2-tokenizer"));
  int status = check::run("krea_regional_lf1", [&] { check_case(k_lf1, tokenizer); });
  status |= check::run("krea_regional_lf2b", [&] { check_case(k_lf2b, tokenizer); });
  status |= check::run("krea_regional_single", [&] { check_case(k_single, tokenizer); });
  status |= check::run("krea_regional_overlap", [&] { check_case(k_overlap, tokenizer); });
  status |= check::run("krea_regional_adjacent", [&] { check_case(k_adjacent, tokenizer); });
  status |= check::run("krea_regional_ties", [&] { check_case(k_ties, tokenizer); });
  status |= check::run("krea_regional_filtered", [&] { check_filtered(tokenizer); });
  status |= check::run("krea_regional_cover", check_cover);
  status |= check::run("krea_regional_crop", check_crop);
  return status;
}
