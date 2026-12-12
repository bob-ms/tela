#include "check.h"
#include "core/sha256.h"
#include "models/facemask/boxes.h"
#include "models/facemask/mask.h"

#include <algorithm>

namespace {

using namespace tela::models::facemask;
constexpr Box k_background{283, 450, 312, 487};
constexpr Box k_left{567, 319, 729, 536};
constexpr Box k_right{1231, 264, 1407, 513};

void drops_bystander() {
  constexpr Box boxes[]{k_background, k_left, k_right};
  check::require(select(boxes, 2).slots == std::vector<std::optional<Box>>{k_left, k_right}, "a small background face must not take a slot");
}

void orders_kept_faces() {
  constexpr Box boxes[]{k_right, k_background, k_left};
  check::require(select(boxes, 2).slots == std::vector<std::optional<Box>>{k_left, k_right}, "characters must be assigned left to right");
}

void rejects_extra_face() {
  constexpr Box boxes[]{k_left, k_right, {100, 300, 260, 510}};
  const auto error = check::error_of([&] { select(boxes, 2); });
  check::require(error == "BobmsFaceMasks expected 2 faces, found 3: boxes [[567, 319, 729, 536], "
                          "[1231, 264, 1407, 513], [100, 300, 260, 510]]", "extra face error differs: " + error);
}

void rejects_missing_face() {
  constexpr Box boxes[]{k_left};
  const auto error = check::error_of([&] { select(boxes, 2); });
  check::require(error == "BobmsFaceMasks expected 2 faces, found 1: boxes [[567, 319, 729, 536]]",
                 "missing face error differs: " + error);
}

void accepts_an_exact_quarter() {
  constexpr Box small{4, 5, 24, 25}, large{12, 0, 52, 40};
  constexpr Box boxes[]{small, large};
  check::require(select(boxes, 1).slots == std::vector<std::optional<Box>>{large}, "quarter-area extra face is a bystander");
}

constexpr Box k_left_region_face{44, 104, 84, 152};
constexpr Box k_right_region_face{172, 104, 212, 152};
constexpr tela::engine::FaceRegion k_left_region{0, 0, .5, 1}, k_right_region{.5, 0, 1, 1};
constexpr tela::media::ImageSize k_square{256, 256};

void allows_missing_legacy_slots() {
  constexpr Box boxes[]{k_left_region_face};
  const tela::engine::FaceMaskOptions options{.allow_fewer = true};
  const auto one = select(boxes, 2, k_square, options);
  check::require(one.slots == std::vector<std::optional<Box>>{k_left_region_face, std::nullopt} && one.extra_faces == 0,
                 "keep a detected face in the first slot");
  const auto none = select({}, 2, k_square, options);
  check::require(none.slots == std::vector<std::optional<Box>>(2) && none.extra_faces == 0, "keep two absent slots");
}

void assigns_regions_without_counting_bystanders() {
  constexpr Box boxes[]{k_left_region_face, k_right_region_face, {112, 104, 152, 152}, {10, 10, 20, 20}};
  const auto result = select(boxes, 2, k_square, {.regions = {k_right_region, k_left_region}});
  check::require(result.slots == std::vector<std::optional<Box>>{k_right_region_face, k_left_region_face} &&
                     result.extra_faces == 1, "keep character order and count only the extra foreground face");
}

void retains_an_empty_region_in_character_order() {
  constexpr Box boxes[]{k_left_region_face, {76, 104, 116, 152}};
  const auto result = select(boxes, 2, k_square, {.allow_fewer = true, .regions = {k_right_region, k_left_region}});
  check::require(result.slots == std::vector<std::optional<Box>>{std::nullopt, k_left_region_face} &&
                     result.extra_faces == 1, "leave the first slot empty rather than shifting the second");
}

void refuses_to_reuse_a_region_face() {
  constexpr Box boxes[]{k_left_region_face, k_right_region_face};
  const auto error = check::error_of([&] {
    select(boxes, 2, k_square, {.allow_fewer = true, .regions = {k_left_region, k_left_region}});
  });
  check::require(error == "BobmsFaceMasks expected 2 faces, found 2: boxes [[44, 104, 84, 152], [172, 104, 212, 152]]",
                 "overlapping regions cannot claim the same face: " + error);
}

void minimizes_joint_region_distance() {
  constexpr Box boxes[]{k_left_region_face, {76, 104, 116, 152}};
  const auto result = select(boxes, 2, k_square, {.regions = {{0, 0, .55, 1}, {0, 0, .3, 1}}});
  check::require(result.slots == std::vector<std::optional<Box>>{boxes[1], boxes[0]}, "assign both faces jointly");
}

void refuses_nearly_tied_regions() {
  constexpr Box boxes[]{k_left_region_face, k_right_region_face};
  const auto error = check::error_of([&] { select(boxes, 2, k_square, {.regions = {{0, 0, 1, 1}, {.01, 0, 1, 1}}}); });
  check::require(error == "BobmsFaceMasks expected 2 faces, found 2: boxes [[44, 104, 84, 152], [172, 104, 212, 152]]",
                 "near-tied region assignment must fail: " + error);
}

void measures_region_distance_in_normalized_coordinates() {
  constexpr Box boxes[]{{143, 54, 163, 74}, {118, 69, 138, 89}};
  const auto result = select(boxes, 1, {128, 256}, {.regions = {{0, 0, 1, 1}}});
  check::require(result.slots == std::vector<std::optional<Box>>{boxes[0]} && result.extra_faces == 1,
                 "do not measure distance in pixels on a non-square frame");
}

constexpr tela::engine::FaceRegion k_drawn_left{.125, .25, .375, .75};
constexpr Box k_drawn_left_box{32, 64, 96, 192};

void crops_a_forced_box_as_drawn_where_nothing_is_detected() {
  const auto result = select({}, 2, k_square, {.allow_fewer = true, .regions = {k_left_region, k_right_region},
                                               .forced = {k_drawn_left, std::nullopt}});
  check::require(result.slots == std::vector<std::optional<Box>>{k_drawn_left_box, std::nullopt} && result.extra_faces == 0,
                 "a forced box is its character's face and the unforced character may stay empty");
}

void takes_the_detected_face_under_a_forced_box_out_of_the_matching() {
  constexpr Box boxes[]{{40, 100, 80, 150}, k_right_region_face};
  const auto result = select(boxes, 2, k_square, {.regions = {{0, 0, 1, 1}, {0, 0, 1, 1}}, .forced = {k_drawn_left, std::nullopt}});
  check::require(result.slots == std::vector<std::optional<Box>>{k_drawn_left_box, k_right_region_face} && result.extra_faces == 0,
                 "the face under the forced box is neither an extra nor the other character's");
}

void matches_the_unforced_character_by_its_region_and_counts_extras() {
  constexpr Box boxes[]{k_left_region_face, k_right_region_face};
  const auto result = select(boxes, 2, k_square, {.regions = {k_left_region, k_right_region},
                                                  .forced = {std::nullopt, tela::engine::FaceRegion{.5, .75, .75, 1}}});
  check::require(result.slots == std::vector<std::optional<Box>>{k_left_region_face, Box{128, 192, 192, 256}} &&
                     result.extra_faces == 1,
                 "the unforced character keeps its own region's face, and a face under no forced box is an extra");
}

void refuses_a_missing_unforced_face_without_allow_fewer() {
  const auto error = check::error_of([&] {
    select({}, 2, k_square, {.regions = {k_left_region, k_right_region}, .forced = {k_drawn_left, std::nullopt}});
  });
  check::require(error == "BobmsFaceMasks expected 1 faces, found 0: boxes []", "the other character still needs a face: " + error);
}

void refuses_a_tiny_forced_box() {
  const auto error = check::error_of([&] {
    select({}, 1, k_square, {.regions = {k_left_region}, .forced = {tela::engine::FaceRegion{.1, .1, .15, .5}}});
  });
  check::require(error == "Forced face boxes must be at least 16 px on each side", "tiny forced box: " + error);
}

void makes_masks_exclusive_at_the_seam() {
  constexpr tela::media::ImageSize frame{170, 190};
  constexpr tela::engine::PixelBox full{0, 0, frame.w, frame.h};
  const auto i = [&](int x, int y) { return std::size_t(y) * frame.w + x; };
  std::vector<float> left(i(0, frame.h)), right(left.size());
  for (int y = 52; y < 117; ++y) {
    std::fill_n(left.begin() + i(50, y), 74, 1.f);
    std::fill_n(right.begin() + i(82, y), 73, 1.f);
  }
  left[i(52, 80)] = .25f;
  right[i(151, 80)] = .35f;
  std::fill_n(right.begin() + i(108, 80), 8, 0.f);
  separate({{60, 60, 100, 110}, full, {}, left}, {{106, 60, 146, 110}, full, {}, right}, frame);
  for (std::size_t px = 0; px < left.size(); ++px)
    check::require(left[px] == 0.f || right[px] == 0.f, "a pixel belongs to at most one mask");
  check::require(left[i(103, 80)] > 0.f && left[i(103, 80)] < 1.f && right[i(104, 80)] > 0.f &&
                     right[i(104, 80)] < 1.f, "feather both sides of the seam");
  check::require(left[i(109, 80)] > 0.f && left[i(109, 80)] < 1.f && left[i(110, 80)] == 0.f,
                 "remove claims inside the other core even where its alpha is zero");
  check::require(left[i(52, 80)] == .25f && right[i(151, 80)] == .35f, "leave outside feather unchanged");
}

void protects_tilted_parser_features() {
  constexpr tela::media::ImageSize frame{170, 190};
  constexpr tela::engine::PixelBox full{0, 0, frame.w, frame.h};
  const auto i = [&](int x, int y) { return std::size_t(y) * frame.w + x; };
  std::vector<float> left(i(0, frame.h)), right(left.size());
  for (int y = 52; y < 117; ++y) {
    std::fill_n(left.begin() + i(50, y), 74, 1.f);
    std::fill_n(right.begin() + i(82, y), 73, 1.f);
  }
  Plane head(left.size());
  head[i(89, 79)] = 4;
  head[i(104, 85)] = 5;
  head[i(107, 101)] = 10;
  separate({{60, 60, 108, 110}, full, head, left}, {{96, 60, 144, 110}, full, {}, right}, frame);
  check::require(left[i(108, 99)] == 1.f && right[i(108, 99)] == 0.f, "padded hull protects features past the box core");
  check::require(left[i(116, 90)] == 0.f && right[i(116, 90)] == 1.f, "keep the neighbor's fallback core");
}

void resizes_parser_rgb() {
  using tela::media::ImageSize;
  struct Resize { ImageSize src, dst; std::string_view sha; };
  constexpr Resize cases[]{
      {{5, 3}, {3, 4}, "6bb040e8c62ba1d59e1a8ecc6d808c08a12a436b7bff09ff1a0224559c0a3269"},
      {{576, 496}, {512, 512}, "7dfb29329a02f5b1e0c990d5deb6759159c3bb3d6ee0391adc44b1dd9a44273a"},
      {{31, 43}, {13, 19}, "501d4d489c22fa871d7cb0228a6190cbb6c0761fdf6d213edece3b80b61d2b10"},
  };
  for (const auto& [src, dst, sha] : cases) {
    std::vector<std::uint8_t> rgb(tela::media::rgb_elements(src));
    for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = (std::uint64_t(i) * (i + 47) + 29) % 251;
    const auto actual = tela::media::resize_bilinear_aa({rgb, src}, dst);
    check::require(tela::Sha256::hex_of(actual.data(), actual.size()) == sha, "uint8 antialias differs from Torchvision");
  }
}

float at(const std::vector<float>& mask, int x, int y) { return mask[std::size_t(y) * 64 + x]; }

void excludes_neighbor_from_ellipse() {
  constexpr Box boxes[]{{13, 12, 43, 48}, {42, 22, 57, 40}};
  const auto alone = ellipse({boxes, 1}, 0, {64, 64}, {0, 0, 64, 64});
  const auto masked = ellipse(boxes, 0, {64, 64}, {0, 0, 64, 64});
  check::require(masked.size() == 4096 && at(masked, 28, 28) > .99f, "ellipse must include the face and fit the crop");
  check::require(at(alone, 44, 29) > .9f && at(masked, 44, 29) < .05f, "ellipse must exclude the other face");
  check::require(at(masked, 28, 7) > 0.f && at(masked, 28, 7) < 1.f, "ellipse must feather the edge");
}

void drops_unattached_labels() {
  constexpr Box boxes[]{{16, 16, 39, 40}};
  Plane labels(4096);
  for (int y = 12; y < 45; ++y) std::fill_n(labels.begin() + y * 64 + 12, 32, std::uint8_t{13});
  for (int y = 50; y < 58; ++y) std::fill_n(labels.begin() + y * 64 + 50, 8, std::uint8_t{15});
  for (int y = 6; y < 12; ++y) std::fill_n(labels.begin() + y * 64 + 12, 32, std::uint8_t{14});
  const auto mask = parse(boxes, 0, {64, 64}, {0, 0, 64, 64}, labels, {});
  check::require(at(mask, 27, 27) > .99f, "parse must keep the head component");
  check::require(at(mask, 53, 53) == 0.f && at(mask, 25, 6) == 0.f,
                 "parse must discard detached head fragments and non-head labels");
}

void assigns_overlap_to_nearer_face() {
  constexpr Box boxes[]{{11, 12, 29, 42}, {37, 12, 55, 42}};
  const Plane labels(4096, 1);
  Plane left(4096), right(4096);
  for (int y = 9; y < 46; ++y) {
    std::fill_n(left.begin() + y * 64 + 4, 43, std::uint8_t{1});
    std::fill_n(right.begin() + y * 64 + 20, 40, std::uint8_t{1});
  }
  const Plane people[]{left, right};
  const auto mask = parse(boxes, 0, {64, 64}, {0, 0, 64, 64}, labels, people);
  check::require(at(mask, 26, 27) > .99f && at(mask, 43, 27) == 0.f,
                 "the overlap belongs to the nearer face, not the first person instance");
}

}

int main() {
  int status = check::run("face masks / drops bystander", drops_bystander);
  status |= check::run("face masks / orders kept faces", orders_kept_faces);
  status |= check::run("face masks / rejects extra face", rejects_extra_face);
  status |= check::run("face masks / rejects missing face", rejects_missing_face);
  status |= check::run("face masks / keeps one face", accepts_an_exact_quarter);
  status |= check::run("face masks / allows missing slots", allows_missing_legacy_slots);
  status |= check::run("face masks / regions select foreground", assigns_regions_without_counting_bystanders);
  status |= check::run("face masks / regions retain empty slots", retains_an_empty_region_in_character_order);
  status |= check::run("face masks / regions never reuse a face", refuses_to_reuse_a_region_face);
  status |= check::run("face masks / regions minimize joint distance", minimizes_joint_region_distance);
  status |= check::run("face masks / regions reject ambiguity", refuses_nearly_tied_regions);
  status |= check::run("face masks / regions normalize distance", measures_region_distance_in_normalized_coordinates);
  status |= check::run("face masks / forced box crops as drawn", crops_a_forced_box_as_drawn_where_nothing_is_detected);
  status |= check::run("face masks / forced box takes its face out of the matching", takes_the_detected_face_under_a_forced_box_out_of_the_matching);
  status |= check::run("face masks / forced box leaves the other to its region", matches_the_unforced_character_by_its_region_and_counts_extras);
  status |= check::run("face masks / forced box still needs the other face", refuses_a_missing_unforced_face_without_allow_fewer);
  status |= check::run("face masks / forced box refuses a tiny box", refuses_a_tiny_forced_box);
  status |= check::run("face masks / separate overlap with seam feather", makes_masks_exclusive_at_the_seam);
  status |= check::run("face masks / protect parser feature hull", protects_tilted_parser_features);
  status |= check::run("face masks / parser RGB8 antialias", resizes_parser_rgb);
  status |= check::run("face masks / ellipse excludes neighbor", excludes_neighbor_from_ellipse);
  status |= check::run("face masks / parse keeps attached head", drops_unattached_labels);
  status |= check::run("face masks / parse assigns overlap", assigns_overlap_to_nearer_face);
  return status;
}
