#include "core/cuda_raii.h"
#include "core/sha256.h"
#include "krea_frame.h"
#include "models/krea/config.h"
#include "models/krea/edit.h"
#include "models/wan_vae/image.h"
#include "models/krea/face.h"
#include "models/krea/scene.h"
#include "models/krea/text.h"
#include "test_gpu_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <format>
#include <fstream>
#include <iterator>
#include <string_view>
#include <utility>

namespace {

namespace fs = std::filesystem;
namespace krea = tela::models::krea;
using tela::Safetensors;
using tela::read_as;
using Json = nlohmann::json;

struct ImageBars {
  Json gate, diagnostic;
};

Json read_image_gate(const fs::path& path) {
  constexpr std::string_view sha = "c35a5c9c14b99566a125f43e9dc4b136067e4e73be8603f7e52bf99068984133";
  std::ifstream input(path, std::ios::binary);
  check::require(input.is_open(), "cannot open frozen Stage 3 image bar");
  const std::string bytes{std::istreambuf_iterator<char>(input), {}};
  check::require(tela::Sha256::hex_of(bytes.data(), bytes.size()) == sha, "Stage 3 image bar SHA-256 mismatch");
  return Json::parse(bytes);
}
Json read(const fs::path& path) { return Json::parse(std::ifstream(path)); }

tela::media::Rgb8View rgb8(const tela::engine::Picture& image) {
  return {image.rgb, {image.height, image.width}};
}

struct Crop {
  tela::engine::PixelBox box;
  tela::media::ImageSize upscale;
  std::vector<float> mask;
};

Crop load_crop(const Safetensors& masks, std::size_t slot) {
  const auto suffix = std::to_string(slot);
  const auto dims = check::read<std::int32_t>(masks, "box_" + suffix);
  check::require(dims.size() == 6, "oracle crop needs x, y, w, h, up_w, up_h");
  Crop crop{{dims[0], dims[1], dims[2], dims[3]}, {dims[5], dims[4]}, read_as<float>(masks, "mask_" + suffix)};
  check::require(crop.upscale == krea::face::upscale(crop.box) &&
                     crop.mask.size() == std::size_t(crop.box.w) * crop.box.h &&
                     std::ranges::all_of(crop.mask, [](float a) { return a >= 0.f && a <= 1.f; }),
                 "oracle crop, mask and upscale disagree");
  return crop;
}

struct Error {
  double squared = 0.;
  std::size_t count = 0;
  void add(int d) { squared += double(d * d); ++count; }
  double psnr() const {
    check::require(count > 0, "empty face comparison area");
    return 10. * std::log10(255. * 255. * double(count) / squared);
  }
};

void compare(const tela::engine::RenderResult& result, tela::media::Rgb8View base, tela::media::Rgb8View oracle,
             const Crop& crop, const ImageBars& bars) {
  check::require(result.width == base.size.w && result.height == base.size.h && result.frame_count == 1 &&
                     oracle.size == base.size && result.frames.size() == oracle.pixels.size(), "whole-frame geometry drift");
  const auto [x, y, w, h] = crop.box;
  Error frame, face, boundary;
  for (int row = 0; row < base.size.h; ++row) {
    for (int col = 0; col < base.size.w; ++col) {
      const bool inside = row >= y && row < y + h && col >= x && col < x + w;
      const float alpha = inside ? crop.mask[std::size_t(row - y) * w + col - x] : 0.f;
      for (int channel = 0; channel < 3; ++channel) {
        const auto i = (std::size_t(row) * base.size.w + col) * 3 + channel;
        const int diff = int(result.frames[i]) - oracle.pixels[i];
        if (alpha == 0.f && result.frames[i] != base.pixels[i]) throw std::runtime_error("an unmasked pixel was changed");
        frame.add(diff);
        if (inside) face.add(diff);
        if (alpha > 0.f && alpha < 1.f) boundary.add(diff);
      }
    }
  }
  const auto all = frame.psnr(), local = face.psnr(), edge = boundary.psnr();
  std::printf("PSNR frame=%.5f crop=%.5f boundary=%.5f dB\n", all, local, edge);
  if (bars.gate.is_null()) return;
  const std::array values{std::pair{"frame_db", all}, std::pair{"crop_db", local}, std::pair{"boundary_db", edge}};
  bool pass = true;
  for (const auto& [metric, value] : values) {
    const auto gate = bars.gate.at(metric).get<double>();
    const auto diagnostic = bars.diagnostic.at(metric).get<double>();
    const auto& source = bars.gate.at("set_by").at(metric).get_ref<const std::string&>();
    std::printf("image %s v2_floor=%.9g set_by=%s v1_floor=%.9g v1=%s\n", metric, gate, source.c_str(),
                diagnostic, value >= diagnostic ? "pass" : "miss");
    pass = value >= gate && pass;
  }
  check::require(pass, "face composite exceeded the frozen v2 image bars");
}

void check_independent_source(krea::Scene& scene, const krea::FacePatch& patch, krea::SceneReplay replay,
                              std::span<const float> initial, cudaStream_t stream) {
  struct FirstVelocity {};
  const auto velocity = [&](std::span<const float> latent) {
    std::vector<__nv_bfloat16> first;
    replay.initial = latent;
    replay.observe = [&](int step, float, auto, auto result) {
      check::require(step == 0, "expected the first face velocity");
      first.assign(result.begin(), result.end());
      throw FirstVelocity{};
    };
    try {
      scene.render(patch, stream, {}, replay);
    } catch (const FirstVelocity&) {
      return first;
    }
    throw std::runtime_error("face render never produced a velocity");
  };
  const std::vector<float> zeros(initial.size(), 0.f);
  const auto expected = velocity(initial);
  check::require(velocity(zeros) == expected, "sampler initial latent leaked into the aligned reference encode");
}

struct ForwardBars {
  Json envelope, spread;
};

bool within_forward_bar(const Json& bar, const auto& observed, int step, const char* label) {
  const auto max_l2 = bar.at("relative_l2").get<double>();
  const auto min_cosine = bar.at("cosine").get<double>();
  const bool within = observed.rel_l2 <= max_l2 && observed.cosine >= min_cosine;
  if (!within) std::printf("face DiT %d outside %s: max rel_l2=%.9g min cosine=%.9g\n", step, label, max_l2, min_cosine);
  return within;
}

void replay(krea::Scene& scene, const fs::path& dump, const krea::FaceCrop& patch, const ForwardBars& bars,
            cudaStream_t stream) {
  using Bf16 = __nv_bfloat16;
  constexpr int steps = krea::Config::regional_steps;
  constexpr int stride = tela::wan_vae::ImageVae::spatial_ratio;
  const auto up = read_as<float>(Safetensors(dump / "up.safetensors"), "image");
  const auto initial = read_as<float>(Safetensors(dump / "latent.safetensors"), "raw");
  const auto fitted = krea::edit::fit(patch.cond.reference.value(), patch.upscale);
  const Safetensors fit_dump(dump / "edit-forward.safetensors");
  const auto a = read_as<Bf16>(fit_dump, "normalised.0"), b = read_as<Bf16>(fit_dump, "normalised.1");
  const std::array refs{krea::Reference{patch.upscale.h / stride, patch.upscale.w / stride, a},
                        krea::Reference{fitted.size.h / stride, fitted.size.w / stride, b}};
  std::array<std::vector<Bf16>, steps> inputs, outputs;
  std::array<krea::SceneStep, steps> trajectory;
  std::vector<Bf16> context;
  for (int step = 0; step < steps; ++step) {
    const Safetensors file(dump / "rest" / std::format("dit-{:03}.safetensors", step));
    inputs[step] = read_as<Bf16>(file, "x");
    outputs[step] = read_as<Bf16>(file, "output");
    const auto sigma = read_as<float>(file, "sigma").at(0);
    check::require(sigma == read_as<float>(file, "timestep").at(0), "oracle sigma and timestep disagree");
    trajectory[step] = {sigma, inputs[step]};
    const auto text = read_as<Bf16>(file, "context");
    if (step == 0) context = text;
    else check::require(text == context, "face conditioning changes across steps");
  }
  const auto rows = int(context.size() / (krea::Config::text_width * krea::Config::text_layers));
  const auto layout = krea::edit::layout(patch.upscale, patch.upscale, fitted.size, rows, true);
  const auto positions = std::span(layout.positions);
  check::require(std::ranges::equal(positions.subspan(layout.source.begin * 3, (layout.source.end - layout.source.begin) * 3),
                                   read_as<float>(fit_dump, "positions.0")) &&
                     std::ranges::equal(positions.subspan(layout.reference.begin * 3, (layout.reference.end - layout.reference.begin) * 3),
                                        read_as<float>(fit_dump, "positions.1")), "native position IDs differ from the oracle");
  const auto mode = dump.parent_path().parent_path();
  const auto bar_key = mode.parent_path().filename().string() + "/" + mode.filename().string() + "/face0/";
  bool pass = true;
  int evaluated = 0;
  const auto observe = [&](int step, float sigma, std::span<const Bf16> x, std::span<const Bf16> velocity) {
    const auto& oracle = outputs.at(step);
    check::require(step == evaluated++ && sigma == trajectory[step].timestep && std::ranges::equal(x, inputs[step]) &&
                       velocity.size() == oracle.size(), "teacher-forced face sampler input mismatch");
    const auto p = test_gpu::compare_parity(velocity.data(), oracle.data(), oracle.size(), true);
    std::printf("face DiT %d sigma=%.9g rel_l2=%.9g cosine=%.9g max_abs=%.9g\n", step, double(sigma), p.rel_l2, p.cosine, p.max_abs);
    if (!bars.envelope.is_null()) {
      const auto key = bar_key + std::to_string(step);
      within_forward_bar(bars.spread.at(key), p, step, "diagnostic spread");
      pass = within_forward_bar(bars.envelope.at(key), p, step, "acceptance envelope") && pass;
    }
  };
  const krea::FacePatch request{{up, patch.upscale}, patch.cond};
  if (bar_key == "k2-lf1-s7/parse/face0/")
    check_independent_source(scene, request, {.conditioning = context, .inputs = trajectory}, initial, stream);
  scene.render(request, stream, {},
               {.observe = observe, .conditioning = context, .inputs = trajectory, .positioned_references = refs, .initial = initial});
  check::require(evaluated == steps && pass, "teacher-forced face DiT exceeded the measured forward envelope");
}

void render_case(krea::Scene& scene, const fs::path& path, std::string_view mode, const ImageBars& bars,
                 const ForwardBars& forward_bars, bool forward_only, bool native_masks, cudaStream_t stream) {
  const auto manifest = read(path / "manifest.json");
  const auto keyframe = tela::engine::read_picture(path / "keyframe.png");
  const auto base = rgb8(keyframe);
  const auto recipe = manifest.at("recipe");
  const auto active = recipe.at("faces").size();
  check::require(active == 1 && manifest.at("characters").size() == 2, "expected K4 active and disabled slots");
  const auto face = recipe.at("faces").at(0);
  check::require(face.at("slot") == 0 && manifest.at("characters").at(1).at("denoise") == 0, "wrong K4 slot order");
  const auto dir = path / mode;
  const auto crop = load_crop(Safetensors(dir / "masks/masks.safetensors"), 0);
  const auto reference = tela::engine::read_picture(path / face.at("ref").get<std::string>());
  const auto ref8 = rgb8(reference);
  std::vector<float> ref(ref8.pixels.size());
  std::ranges::transform(ref8.pixels, ref.begin(), [](std::uint8_t x) { return float(x) / 255.f; });
  const auto settings = recipe.at("settings");
  check::require(settings.at("seed") == krea::face::k_seed && settings.at("loraScale") == krea::face::k_lora_scale &&
                     settings.at("refBoost").get<float>() == krea::face::k_subject_weight &&
                     settings.at("groundingPx") == krea::face::k_grounding_px &&
                     settings.at("editLoraStrength").get<float>() == krea::Config::identity_strength,
                 "oracle face settings differ from native face defaults");
  const std::array loras{krea::Lora{check::model("loras" / fs::path(settings.at("editLora").get<std::string>())),
                                    krea::Config::identity_strength},
                         krea::Lora{check::model("loras" / fs::path(face.at("lora").get<std::string>())),
                                    float(face.at("strength").get<double>() * krea::face::k_lora_scale)}};
  const auto prompt = face.at("prompt").get<std::string>();
  const krea::FaceCrop patch{crop.box, crop.upscale, crop.mask, {tela::media::RgbView{ref, ref8.size}, prompt,
                             krea::face::k_seed, face.at("denoise").get<double>(), loras}};
  std::printf("%s %.*s\n", path.filename().string().c_str(), int(mode.size()), mode.data());
  if (forward_only || !forward_bars.envelope.is_null()) replay(scene, dir / "dump/face0", patch, forward_bars, stream);
  if (forward_only) return;
  const auto oracle = tela::engine::read_picture(dir / "exact/render.png");
  std::vector<tela_progress_event> events;
  const auto observe = [](void* ctx, const tela_progress_event* event) {
    static_cast<std::vector<tela_progress_event>*>(ctx)->push_back(*event);
  };
  const auto start = std::chrono::steady_clock::now();
  const krea::SceneProgress progress{nullptr, observe, &events};
  const std::array inputs{tela_picture{base.pixels.data(), base.size.w, base.size.h, 0, 0},
                          tela_picture{ref8.pixels.data(), ref8.size.w, ref8.size.h, 0, 0}};
  const std::array characters{
      tela::engine::Character{.look = {loras[1].path.string(), face.at("strength"), prompt}, .denoise = patch.cond.denoise,
                            .ref = 1, .mask = {}},
      tela::engine::Character{.look = {}, .denoise = 0., .ref = 0, .mask = {}},
  };
  const auto result = native_masks ? scene.render(inputs, characters, loras[0], stream, progress)
                                   : scene.render(base, std::span(&patch, 1), stream, progress);
  const auto wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::printf("face pass wall=%.3f s encode=%.3f s sample=%.3f s decode=%.3f s planned_peak=%.1f MiB\n",
              wall_s, result.encode_ms / 1000., result.sample_ms / 1000., result.decode_ms / 1000.,
              double(result.peak_bytes) / (1 << 20));
  const int steps = int(result.step_ms.size());
  check::require(steps == krea::Config::regional_steps && !events.empty() && events.back().stage == TELA_STAGE_DONE,
                 "expected one active face pass and final progress notification");
  int seen = 0;
  for (const auto& event : events)
    if (event.stage == TELA_STAGE_STEP_X0)
      check::require(event.step == seen++ && event.steps == steps, "face sampler progress must cover each step in order");
  check::require(seen == steps, "face sampler did not report all steps");
  compare(result, base, rgb8(oracle), crop, bars);
}

}

int main() {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  return test_gpu::run("krea_face_render", [] {
    const auto root = check::data("goldens/krea/stage3");
    const auto mode = tela::os::env_var("KREA_FACE_MODE");
    const auto filter = tela::os::env_var("KREA_FACE_CASE");
    const auto mask_filter = tela::os::env_var("KREA_FACE_MASK");
    const bool forward_only = mode == "replay" || mode == "replay-measure";
    const bool native_masks = mode == "native";
    const auto image = (forward_only || mode == "measure") ? ImageBars{} : ImageBars{
        read_image_gate(root / "bars/face-image-v2.json"), read(root / "bars/face-image.json")};
    const auto forward = (mode.ends_with("measure") || native_masks) ? ForwardBars{} : ForwardBars{
        read(root / "bars/face-forward-envelope.json").at("per_step"),
        read(root / "bars/face-forward-spread.json").at("per_step")};
    const auto checkpoint = check::model("diffusion_models/Krea 2/realistic/SICK_OLLIE_Krea2-int8_convrot.safetensors");
    tela::models::facemask::Assets masks;
    if (native_masks) {
      const auto dir = check::models_dir() / "facemask";
      using namespace tela::models::facemask;
      masks = {dir / k_face_file, dir / k_person_file, dir / k_parser_file};
    }
    auto stream = tela::gpu::Stream::create(true, true);
    krea::Scene scene({checkpoint, {}, check::repo("native/assets/qwen2-tokenizer"),
                       check::model("vae/qwen_image_vae.safetensors"), 0, 0,
                       check::data(fs::path("krea") / krea::k_grounded_encoder), masks});
    int evaluated = 0;
    for (const auto* name : {"k2-lf1-s7", "k3-lf2b-s7", "k2-lf1-s23", "k3-lf2b-s23"}) {
      if (!filter.empty() && filter != name) continue;
      for (const auto* mask : {"parse", "ellipse"}) {
        if ((!mask_filter.empty() && mask_filter != mask) || (native_masks && std::string_view(mask) != "parse")) continue;
        const auto bars = image.gate.is_null() ? ImageBars{} : ImageBars{
            image.gate.at(name).at(mask), image.diagnostic.at(name).at(mask)};
        render_case(scene, root / name, mask, bars, forward, forward_only, native_masks, stream);
        ++evaluated;
      }
    }
    check::require(evaluated > 0, "no Stage 3 cases selected");
  });
}
