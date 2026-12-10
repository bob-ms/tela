#include "check.h"
#include "core/sha256.h"
#include "models/facemask/boxes.h"
#include "models/facemask/mask.h"

#include <algorithm>

namespace {

using namespace h3::models::facemask;
constexpr Box k_background{283, 450, 312, 487};
constexpr Box k_left{567, 319, 729, 536};
constexpr Box k_right{1231, 264, 1407, 513};

void drops_bystander() {
  constexpr Box boxes[]{k_background, k_left, k_right};
  check::require(select(boxes, 2) == std::vector{k_left, k_right}, "a small background face must not take a slot");
}

void orders_kept_faces() {
  constexpr Box boxes[]{k_right, k_background, k_left};
  check::require(select(boxes, 2) == std::vector{k_left, k_right}, "characters must be assigned left to right");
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
  check::require(select(boxes, 1) == std::vector{large}, "quarter-area extra face is a bystander");
}

void resizes_parser_rgb() {
  using h3::media::ImageSize;
  struct Resize { ImageSize src, dst; std::string_view sha; };
  constexpr Resize cases[]{
      {{5, 3}, {3, 4}, "6bb040e8c62ba1d59e1a8ecc6d808c08a12a436b7bff09ff1a0224559c0a3269"},
      {{576, 496}, {512, 512}, "7dfb29329a02f5b1e0c990d5deb6759159c3bb3d6ee0391adc44b1dd9a44273a"},
      {{31, 43}, {13, 19}, "501d4d489c22fa871d7cb0228a6190cbb6c0761fdf6d213edece3b80b61d2b10"},
  };
  for (const auto& [src, dst, sha] : cases) {
    std::vector<std::uint8_t> rgb(h3::media::rgb_elements(src));
    for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = (std::uint64_t(i) * (i + 47) + 29) % 251;
    const auto actual = h3::media::resize_bilinear_aa({rgb, src}, dst);
    check::require(h3::Sha256::hex_of(actual.data(), actual.size()) == sha, "uint8 antialias differs from Torchvision");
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
  status |= check::run("face masks / parser RGB8 antialias", resizes_parser_rgb);
  status |= check::run("face masks / ellipse excludes neighbor", excludes_neighbor_from_ellipse);
  status |= check::run("face masks / parse keeps attached head", drops_unattached_labels);
  status |= check::run("face masks / parse assigns overlap", assigns_overlap_to_nearer_face);
  return status;
}
