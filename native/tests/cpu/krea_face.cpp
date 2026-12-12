#include "check.h"
#include "engine/media.h"
#include "engine/options.h"
#include "models/krea/edit.h"
#include "models/krea/face.h"
#include "models/krea/pipeline.h"
#include "models/krea/regional.h"

#include <algorithm>
#include <limits>

namespace {

namespace media = tela::media;
namespace krea = tela::models::krea;
using tela::engine::Character;
using tela::engine::PixelBox;
using tela::Safetensors;
using Byte = std::uint8_t;

media::ImageSize image_size(const Safetensors& f, const std::string& name) {
  const auto& shape = f.at(name).shape;
  return {int(shape.at(0)), int(shape.at(1))};
}

std::vector<float> unit_rgb(std::span<const Byte> input) {
  std::vector<float> result(input.size());
  std::ranges::transform(input, result.begin(), [](Byte value) { return float(value) / 255.f; });
  return result;
}

std::vector<Byte> rgb8(std::span<const float> input) {
  std::vector<Byte> result(input.size());
  std::ranges::transform(input, result.begin(), [](float value) { return Byte(std::clamp(value, 0.f, 1.f) * 255.f); });
  return result;
}

struct CropCase {
  const Safetensors& f;
  std::string key;
  media::ImageSize frame;

  template <class T> std::vector<T> read(const char* name) const { return check::read<T>(f, key + name); }

  media::ImageSize size(const char* name) const { return image_size(f, key + name); }

  PixelBox rect() const {
    const auto g = read<int>("geom");
    return {g[0], g[1], g[2], g[3]};
  }

  std::vector<Byte> crop(std::span<const Byte> source) const {
    return krea::regional::crop(source, {frame.w, frame.h}, rect());
  }
};

void check_geometry(const CropCase& c, int target, double max_mp) {
  const auto b = c.read<double>("box");
  const auto g = krea::face::geometry({b[0], b[1], b[2], b[3]}, c.frame, target, max_mp);
  const std::vector got{g.crop.x, g.crop.y, g.crop.w, g.crop.h, g.upscale.w, g.upscale.h};
  check::require(got == c.read<int>("geom"), c.key + "face box or upscale differs");
}

void check_lanczos(const CropCase& c) {
  const auto r = c.rect();
  const auto crop = c.read<Byte>("crop");
  const media::ImageSize crop_size{r.h, r.w};
  const auto up = media::resize_lanczos({crop, crop_size}, c.size("up"));
  check::require(up == c.read<Byte>("up"), c.key + "Pillow upscale differs");
  const auto render = c.read<Byte>("render");
  const auto down = media::resize_lanczos({render, c.size("render")}, crop_size);
  check::require(down == c.read<Byte>("down"), c.key + "Pillow downscale differs");
  check::require(media::resize_lanczos({crop, crop_size}, crop_size) == crop, "Pillow identity differs");
}

void check_fit(const CropCase& c) {
  const auto subject = unit_rgb(c.read<Byte>("subject"));
  const auto fit = krea::edit::fit({subject, c.size("subject")}, c.size("up"));
  const std::vector rect{fit.crop.x, fit.crop.y, fit.crop.w, fit.crop.h};
  check::require(rect == c.read<int>("fit_rect") && fit.size == c.size("fit"), c.key + "fit geometry differs");
  check::require(fit.pixels == c.read<float>("fit"), c.key + "torch AA bicubic pixels differ");
}

void check_layout(const CropCase& c) {
  const auto up = c.size("up");
  const auto size = c.size("fit");
  const int first = 3, second = first + (up.h / 16) * (up.w / 16);
  const int third = second + (size.h / 16) * (size.w / 16);
  const auto aligned = krea::edit::layout(up, up, size, first, false);
  const auto beside = krea::edit::layout(up, up, size, first, true);
  check::require(aligned.positions == c.read<float>("aligned"), c.key + "aligned position ids differ");
  check::require(beside.positions == c.read<float>("beside"), c.key + "beside position ids differ");
  const std::vector got{beside.text.begin, beside.text.end, beside.source.begin, beside.source.end,
                        beside.reference.begin, beside.reference.end, beside.target.begin, beside.target.end};
  check::require(got == std::vector{0, first, first, second, second, third, third, third + second - first},
                 "DiT sequence must be [text | source | reference | target]");
}

void check_reinhard(const CropCase& c) {
  const auto r = c.rect();
  const media::ImageSize size{r.h, r.w};
  const auto palette = unit_rgb(c.read<Byte>("crop"));
  const auto render = unit_rgb(c.read<Byte>("down"));
  const auto got = krea::face::reinhard({palette, size}, {render, size});
  const auto want = c.read<float>("match");
  check::require(got.size() == want.size(), "Reinhard output length differs");
  float worst = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const float diff = std::abs(got[i] - want[i]);
    worst = std::isfinite(diff) ? std::max(worst, diff) : std::numeric_limits<float>::infinity();
  }
  std::printf("%s Reinhard max abs: %.9g\n", c.key.c_str(), worst);
  check::require(worst <= 0x1p-19f, c.key + "Reinhard exceeds FP32 roundoff budget");
}

void check_paste(const CropCase& c, std::span<float> onto) {
  const auto match = c.read<float>("match");
  const auto mask = c.read<float>("mask");
  krea::face::paste(onto, c.frame, {match, c.size("match")}, c.rect(), mask);
  check::require(rgb8(onto) == c.read<Byte>("paste"), c.key + "RGB8 composite differs");
}

void check_plan() {
  using krea::face::Pass;
  Character left{.denoise = .75, .ref = 9};
  Character right{.denoise = .25, .ref = 3};
  const Character disabled{.denoise = 0, .ref = 0};
  const Character both[]{left, right};
  const Character second[]{disabled, right};
  const Character first[]{left, disabled};
  const Character none[]{disabled, disabled};
  check::require(krea::face::plan(both) == std::vector<Pass>{{0, 9, 7, .75}, {1, 3, 8, .25}}, "slot order differs");
  check::require(krea::face::plan(second) == std::vector<Pass>{{1, 3, 8, .25}}, "skipping left renumbered right");
  check::require(krea::face::plan(first) == std::vector<Pass>{{0, 9, 7, .75}}, "skipping right changed left");
  check::require(krea::face::plan(none).empty(), "zero denoises still plan a render");
}

void check_zero_render(const tela::engine::Picture& source) {
  const tela_picture keyframe{source.rgb.data(), source.width, source.height, 0, 0};
  tela_inputs inputs{};
  inputs.sheets = &keyframe;
  inputs.sheet_count = 1;
  tela::engine::Edits edits;
  edits.characters = {{.denoise = 0., .ref = 1}, {.denoise = 0., .ref = 2}};
  auto pipe = krea::family().create();
  tela::engine::Options options;
  options.device = -1;
  pipe->configure(options, {}, nullptr, nullptr, nullptr);
  const auto result = pipe->render_edit(inputs, edits, nullptr, nullptr, nullptr);
  check::require(result.frames == source.rgb && result.width == source.width && result.height == source.height &&
                     result.frame_count == 1 && result.step_ms.empty() && result.latent.empty() && result.peak_bytes == 0,
                 "zero denoise must return the original frame without model assets, references or masks");
}

void cases(const Safetensors& f, auto&& test) {
  for (int i = 0; f.has(std::to_string(i) + ".frame"); ++i) {
    const std::string key = std::to_string(i) + '.';
    const auto frame = check::read<Byte>(f, key + "frame");
    const auto size = image_size(f, key + "frame");
    auto onto = unit_rgb(frame);
    for (int slot = 0; f.has(key + std::to_string(slot) + ".geom"); ++slot) {
      test(CropCase{f, key + std::to_string(slot) + '.', size}, key, frame, onto);
    }
  }
}

int check_fixture(const Safetensors& f) {
  int status = 0;
  status |= check::run("face geometry", [&] { cases(f, [&](const auto& c, const auto& key, auto&, auto&) {
    check_geometry(c, check::read<int>(f, key + "target")[0], check::read<double>(f, key + "max_mp")[0]);
  }); });
  status |= check::run("face crop", [&] { cases(f, [](const auto& c, auto&, auto& frame, auto&) {
    check::require(c.crop(frame) == c.template read<Byte>("crop"), c.key + "face crop pixels differ");
  }); });
  status |= check::run("face Lanczos", [&] { cases(f, [](const auto& c, auto&, auto&, auto&) { check_lanczos(c); }); });
  status |= check::run("edit fit", [&] { cases(f, [](const auto& c, auto&, auto&, auto&) { check_fit(c); }); });
  status |= check::run("edit layout", [&] { cases(f, [](const auto& c, auto&, auto&, auto&) { check_layout(c); }); });
  status |= check::run("face Reinhard", [&] { cases(f, [](const auto& c, auto&, auto&, auto&) { check_reinhard(c); }); });
  status |= check::run("face paste", [&] { cases(f, [](const auto& c, auto&, auto&, auto& onto) { check_paste(c, onto); }); });
  return status;
}

}

int main(int argc, char** argv) {
  if (argc == 3 && std::string_view(argv[1]) == "--zero-frame")
    return check::run("zero face render", [&] { check_zero_render(tela::engine::read_picture(argv[2])); });
  int status = check::run("face plan", check_plan);
  status |= check::run("zero face render", [] { check_zero_render({{0, 63, 255, 70, 3, 92}, 2, 1}); });
  if (argc == 1) return status | check_fixture(Safetensors(check::repo("native/tests/cpu/krea_face.safetensors")));
  for (int i = 1; i < argc; ++i) {
    std::printf("%s\n", argv[i]);
    status |= check_fixture(Safetensors(argv[i]));
  }
  return status;
}
