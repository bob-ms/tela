#include "models/krea/scene.h"

#include "core/arena.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/perf.h"
#include "models/common/torch_randn.h"
#include "models/krea/config.h"
#include "models/krea/edit.h"
#include "models/krea/face.h"
#include "models/krea/regional.h"
#include "models/krea/sampler.h"
#include "models/krea/text.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/wan_vae/image.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <numeric>

namespace tela::models::krea {
namespace {

using Bf16 = __nv_bfloat16;
using Clock = std::chrono::steady_clock;
using wan_vae::ImageVae;

constexpr int k_rgb_channels = 3;
constexpr int k_tap_width = Config::text_layers * Config::text_width;

struct Canvas {
  int height, width, steps;
  int lat_h() const { return height / ImageVae::spatial_ratio; }
  int lat_w() const { return width / ImageVae::spatial_ratio; }
  int pixels() const { return height * width; }
  int channel_elems() const { return lat_h() * lat_w(); }
  int latent_elems() const { return Config::latent_channels * channel_elems(); }
};

Canvas canvas(int width, int height, int steps) {
  constexpr int multiple = ImageVae::spatial_ratio * Config::patch;
  TELA_CHECK(width > 0 && height > 0 && width % multiple == 0 && height % multiple == 0 &&
               std::int64_t(width) * height <= std::numeric_limits<int>::max() / k_rgb_channels,
           "Krea width and height must be positive multiples of 16");
  return {height, width, steps};
}

using engine::elapsed_ms;

std::vector<float> noise(const std::filesystem::path& path, std::uint64_t seed, Canvas size) {
  if (!path.empty()) {
    const Safetensors file(path);
    expect_tensor(file, "noise", Dtype::f32, {1, Config::latent_channels, 1, size.lat_h(), size.lat_w()});
    return read_as<float>(file, "noise");
  }
  std::vector<float> result(size.latent_elems());
  torch_randn::fill(result, seed);
  return result;
}

void cancelled(SceneProgress progress) {
  if (progress.cancel && progress.cancel->load(std::memory_order_acquire)) throw std::runtime_error("render cancelled");
}

void report(SceneProgress progress, Canvas size, tela_stage stage, int step = 0, double ms = 0.,
            std::span<const float> x0 = {}) {
  if (!progress.notify) return;
  tela_progress_event event{};
  event.stage = stage;
  event.step = step;
  event.steps = size.steps;
  event.width = size.width;
  event.height = size.height;
  event.frames = event.video_t = 1;
  event.video_h = size.lat_h();
  event.video_w = size.lat_w();
  event.stage_ms = ms;
  event.quant = "W8A8";
  event.latent_channels = Config::latent_channels;
  event.denoised = x0.empty() ? nullptr : x0.data();
  progress.notify(progress.ctx, &event);
}

struct EncoderScratch {
  text_encoder::Encoder& encoder;
  ~EncoderScratch() { text_encoder::release_scratch(encoder); }
};

std::vector<Bf16> pack_taps(std::span<const Bf16> taps) {
  const auto rows = taps.size() / k_tap_width;
  std::vector<Bf16> result(taps.size());
  for (std::size_t row = 0; row < rows; ++row)
    for (int tap = 0; tap < Config::text_layers; ++tap)
      std::copy_n(taps.data() + (tap * rows + row) * Config::text_width, Config::text_width,
                  result.data() + row * k_tap_width + tap * Config::text_width);
  return result;
}

struct Sampling {
  std::uint64_t seed;
  const std::filesystem::path& noise;
  sampler::Scheduler scheduler;
  LoraSets loras;
  std::span<const Bf16> text;
  std::span<const Reference> references{};
  std::span<const flash::TokenRoute> routing{};
  std::span<const float> positions{}, initial{};
  double denoise = 1.;
  float last_ref_weight = 1.f;
  bool rediverse = false;
};

Residency sample(Dit& dit, const Sampling& req, Canvas size, std::vector<float>& latent,
                 const SceneReplay& replay, SceneProgress progress, std::size_t budget, cudaStream_t stream,
                 std::vector<double>& step_ms) {
  const bool rest_only = !replay.first_exit.empty();
  const auto sigmas = sampler::schedule(req.scheduler, size.steps, req.denoise);
  TELA_CHECK(sigmas.size() == std::size_t(size.steps) + 1, "Krea scene: invalid active denoise schedule");
  const auto path_noise = noise(req.noise, req.seed, size);
  auto plan = nn::Ctx::measure();
  const auto context = req.text;
  TELA_CHECK(!context.empty() && context.size() % k_tap_width == 0, "Krea: invalid DiT conditioning shape");
  const int rows = int(context.size() / k_tap_width), elems = size.latent_elems();
  const int start_step = rest_only ? 1 : 0;
  TELA_CHECK(replay.inputs.empty() || replay.inputs.size() == sigmas.size() - 1 - start_step,
           "Krea scene: diagnostic inputs must cover all evaluated steps");
  (void)plan.alloc<Bf16>(1, elems);
  (void)plan.alloc<Bf16>(1, elems);

  Arena io;
  io.resize(plan.total_bytes());  // perf-lint-ok: once per render, before the denoise loop
  gpu::StreamSyncGuard drain(stream);
  auto c = nn::Ctx::over(io.at(0), io.capacity(), stream);
  const auto x = c.alloc<Bf16>(1, elems), v = c.alloc<Bf16>(1, elems);
  const auto residency = [&] {
    Arena taps;
    taps.resize(context.size_bytes());  // perf-lint-ok: once per render, before the denoise loop
    gpu::StreamSyncGuard drain_taps(stream);
    auto* device_text = reinterpret_cast<Bf16*>(taps.at(0));
    CUDA_CHECK(cudaMemcpyAsync(device_text, context.data(), context.size_bytes(), cudaMemcpyHostToDevice, stream));  // perf-lint-ok: once per render
    return dit.prepare({size.lat_h(), size.lat_w(), rows},
                       {device_text, std::span(sigmas).first(size.steps), req.references, req.routing,
                        req.positions, req.last_ref_weight},
                       budget, stream, req.loras);
  }();
  std::vector<Bf16> input(elems), output(elems);
  int step = start_step;
  const sampler::Evaluate evaluate = [&](float sigma, std::span<const float> host_x, std::span<float> host_v) {
    cancelled(progress);
    const auto start = Clock::now();
    std::span<const Bf16> step_input = input;
    if (replay.inputs.empty()) {
      std::ranges::transform(host_x, input.begin(), [](float f) { return __float2bfloat16_rn(f); });
    } else {
      const auto& saved = replay.inputs[step - start_step];
      TELA_CHECK(saved.timestep == sigma && saved.latent.size() == input.size(), "Krea: invalid diagnostic step");
      step_input = saved.latent;
    }
    CUDA_CHECK(cudaMemcpyAsync(x.data, step_input.data(), x.bytes(), cudaMemcpyHostToDevice, stream));
    dit.evaluate(x.data, v.data, step, step == 0 ? LoraPass::first : LoraPass::rest);
    CUDA_CHECK(cudaMemcpyAsync(output.data(), v.data, v.bytes(), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    std::ranges::transform(output, host_v.begin(), [](Bf16 bf) { return __bfloat162float(bf); });
    if (replay.observe) replay.observe(step, sigma, step_input, output);
    step_ms.push_back(elapsed_ms(start));
    ++step;
  };
  const sampler::ObserveX0 observe = progress.notify ? sampler::ObserveX0([&](std::span<const float> x0) {
    report(progress, size, TELA_STAGE_STEP_X0, step - 1, step_ms.back(), x0);
  }) : sampler::ObserveX0{};
  if (rest_only) {
    TELA_CHECK(replay.first_exit.size() == latent.size(), "Krea rest pass: saved exit latent shape mismatch");
    std::ranges::copy(replay.first_exit, latent.begin());
    sampler::to_vae(latent, size.channel_elems());
    sampler::sample(latent, size.channel_elems(), {}, std::span(sigmas).subspan(1), evaluate, observe);
  } else if (req.rediverse) {
    sampler::sample_rediverse(latent, size.channel_elems(), path_noise, sigmas, evaluate, evaluate, observe);
  } else {
    sampler::sample(latent, size.channel_elems(), path_noise, sigmas, evaluate, observe);
  }
  drain.dismiss();
  return residency;
}

struct Decode {
  const ImageVae& vae;
  Canvas size;
  static constexpr int tile_px = ImageVae::default_tile_px;
  std::size_t scratch_bytes;
  Arena buffer;

  Decode(const ImageVae& image_vae, Canvas shape)
      : vae(image_vae), size(shape), scratch_bytes(vae.decode_scratch_bytes(size.lat_h(), size.lat_w(), tile_px)) {
    auto plan = nn::Ctx::measure();
    (void)plan.alloc<float>(1, size.latent_elems());
    (void)plan.alloc<float>(k_rgb_channels, size.pixels());
    (void)plan.alloc_ws(scratch_bytes);
    buffer.resize(plan.total_bytes());
  }

  std::vector<std::uint8_t> run(std::vector<float> normalized, cudaStream_t stream) const {
    sampler::to_vae(normalized, size.channel_elems());
    perf::Range range("vae_decode");
    auto c = nn::Ctx::over(buffer.at(0), buffer.capacity(), stream);
    const auto latent = c.alloc<float>(1, size.latent_elems());
    const auto rgb = c.alloc<float>(k_rgb_channels, size.pixels());
    const auto scratch = c.alloc_ws(scratch_bytes);
    auto decoder = nn::Ctx::over(scratch.data, scratch.bytes, stream);
    std::vector<float> chw(rgb.numel());
    gpu::StreamSyncGuard drain(stream);
    CUDA_CHECK(cudaMemcpyAsync(latent.data, normalized.data(), latent.bytes(), cudaMemcpyHostToDevice, stream));
    vae.decode(decoder, latent.data, size.lat_h(), size.lat_w(), rgb.data, tile_px);
    CUDA_CHECK(cudaMemcpyAsync(chw.data(), rgb.data, rgb.bytes(), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    drain.dismiss();
    std::vector<std::uint8_t> pixels(rgb.numel());
    for (int i = 0; i < size.pixels(); ++i)
      for (int channel = 0; channel < k_rgb_channels; ++channel) {
        const float f = chw[std::size_t(channel) * size.pixels() + i];
        pixels[std::size_t(i) * k_rgb_channels + channel] = std::uint8_t(std::clamp(f, 0.f, 1.f) * 255.f);
      }
    return pixels;
  }
};

std::vector<float> unit_rgb(std::span<const std::uint8_t> pixels) {
  std::vector<float> result(pixels.size());
  std::ranges::transform(pixels, result.begin(), [](std::uint8_t x) { return float(x) / 255.f; });
  return result;
}

media::Rgb8View picture(const tela_picture& source) {
  const media::ImageSize size{source.height, source.width};
  TELA_CHECK(source.rgb && size.h > 0 && size.w > 0, "Krea: invalid input image");
  return {{source.rgb, media::rgb_elements(size)}, size};
}

std::vector<float> cover(const tela_picture& source, Canvas size) {
  const auto rgb = unit_rgb(picture(source).pixels);
  return regional::cover(rgb, {source.width, source.height}, {size.width, size.height});
}

std::vector<float> encode_image(const ImageVae& vae, Canvas size, std::span<const float> rgb, cudaStream_t stream) {
  TELA_CHECK(rgb.size() == std::size_t(size.pixels()) * k_rgb_channels, "Krea: invalid VAE image shape");
  perf::Range range("vae_encode");
  const auto scratch_bytes = vae.encode_scratch_bytes(size.height, size.width);
  auto measure = nn::Ctx::measure();
  (void)measure.alloc<float>(k_rgb_channels, size.pixels());
  (void)measure.alloc<float>(1, size.latent_elems());
  (void)measure.alloc_ws(scratch_bytes);
  Arena buffer;
  buffer.resize(measure.total_bytes());  // perf-lint-ok: once per reference image, before sampling
  auto c = nn::Ctx::over(buffer.at(0), buffer.capacity(), stream);
  const auto image = c.alloc<float>(k_rgb_channels, size.pixels());
  const auto latent = c.alloc<float>(1, size.latent_elems());
  const auto scratch = c.alloc_ws(scratch_bytes);
  auto encoder = nn::Ctx::over(scratch.data, scratch.bytes, stream);
  std::vector<float> chw(image.numel()), raw(latent.numel());
  for (int channel = 0; channel < k_rgb_channels; ++channel)
    for (int i = 0; i < size.pixels(); ++i)
      chw[std::size_t(channel) * size.pixels() + i] = rgb[std::size_t(i) * k_rgb_channels + channel];
  gpu::StreamSyncGuard drain(stream);
  CUDA_CHECK(cudaMemcpyAsync(image.data, chw.data(), image.bytes(), cudaMemcpyHostToDevice, stream));  // perf-lint-ok: once per reference image
  vae.encode(encoder, image.data, size.height, size.width, latent.data);
  CUDA_CHECK(cudaMemcpyAsync(raw.data(), latent.data, latent.bytes(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  drain.dismiss();
  return raw;
}

std::vector<Bf16> reference_latent(std::vector<float> raw, Canvas size) {
  sampler::to_model(raw, size.channel_elems());
  std::vector<Bf16> result(raw.size());
  std::ranges::transform(raw, result.begin(), [](float f) { return __float2bfloat16_rn(f); });
  return result;
}

struct RegionalBindings {
  struct Rows { std::vector<float> joint, layerwise, refiner; };
  std::vector<Rows> scales;
  std::vector<RegionLora> loras;
  std::vector<flash::TokenRoute> routes;

  RegionalBindings(const engine::Edits& edits, const regional::Caption& caption, Canvas size, int rows, int caption_start) {
    const regional::Grid grid{size.lat_h() / Config::patch, size.lat_w() / Config::patch};
    const regional::Canvas dims{size.width, size.height};
    const int scene_rows = grid.rows * grid.cols;
    const auto masks = regional::masks(edits, caption, dims, grid);
    for (const auto& mask : masks) {
      auto layerwise = mask.scales(Config::text_layers);
      auto& dst = scales.emplace_back(mask.scales(rows + 2 * scene_rows),
                                      std::vector<float>(std::size_t(rows) * Config::text_layers), mask.scales(rows));
      for (int row = 0; row < rows; ++row)
        std::ranges::copy(layerwise, dst.layerwise.begin() + row * Config::text_layers);
      loras.push_back({{edits.regions[mask.slot].look.lora, mask.strength}, dst.joint, dst.layerwise, dst.refiner});
    }
    if (!edits.routing) return;
    const auto routing = regional::route(edits, caption, dims, grid, {rows, scene_rows, caption_start});
    routes.reserve(routing.owner.size());
    using flash::TokenKind;
    for (int i = 0; i < rows + 2 * scene_rows; ++i) {
      const auto kind = i < rows ? TokenKind::text : i < rows + scene_rows ? TokenKind::ref : TokenKind::target;
      routes.push_back({routing.membership[i], routing.owner[i], kind});
    }
  }
};
}

struct Scene::State {
  SceneAssets assets;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> encoder{};
  std::unique_ptr<Dit> dit{};
  std::unique_ptr<ImageVae> vae{};
  bool grounded = false;

  text_encoder::Encoder& open_encoder(bool vision) {
    if (!encoder || vision != grounded) {
      encoder.reset();
      const auto& path = vision ? assets.grounded_encoder : assets.text_encoder;
      TELA_CHECK(!path.empty(), vision ? "Krea regional requires a grounded text encoder" : "Krea scene requires a text encoder");
      encoder = text_encoder::open(path, assets.tokenizer,
          {.load_vision = vision, .vram_budget_bytes = assets.vram_budget_bytes});
      grounded = vision;
    }
    return *encoder;
  }

  const ImageVae& image_vae(cudaStream_t stream) {
    if (!vae) vae = ImageVae::load(assets.vae, stream);
    else vae->restore(stream);
    return *vae;
  }

  engine::RenderResult finish(Canvas size, const Sampling& req, const SceneReplay& replay, SceneProgress progress,
                              cudaStream_t stream, Clock::time_point start);

  explicit State(SceneAssets paths) : assets(std::move(paths)) {}
};

Scene::Scene(SceneAssets assets) : state_(std::make_unique<State>(std::move(assets))) {}
Scene::~Scene() {
  gpu::NothrowDeviceGuard guard(state_->assets.device);
  state_.reset();
}

engine::RenderResult Scene::State::finish(Canvas size, const Sampling& req, const SceneReplay& replay,
                                         SceneProgress progress, cudaStream_t stream, Clock::time_point start) {
  engine::RenderResult result;
  result.width = size.width;
  result.height = size.height;
  result.frame_count = result.latent_t = 1;
  result.latent_c = Config::latent_channels;
  result.latent_h = size.lat_h();
  result.latent_w = size.lat_w();
  TELA_CHECK(req.initial.empty() || req.initial.size() == std::size_t(size.latent_elems()),
           "Krea: invalid initial VAE latent shape");
  result.latent.assign(req.initial.begin(), req.initial.end());
  result.latent.resize(size.latent_elems());
  result.step_ms.reserve(size.steps);
  result.encode_ms = elapsed_ms(start);
  report(progress, size, TELA_STAGE_ENCODE_DONE, 0, result.encode_ms);
  cancelled(progress);

  const auto sampling = Clock::now();
  if (!dit) dit = Dit::load(assets.checkpoint, assets.device);
  Decode decode(image_vae(stream), size);
  report(progress, size, TELA_STAGE_SAMPLE_START);
  const auto placement = sample(*dit, req, size, result.latent, replay, progress, assets.vram_budget_bytes,
                                stream, result.step_ms);
  result.sample_ms = elapsed_ms(sampling);
  result.peak_bytes = placement.peak_bytes + decode.buffer.capacity();
  cancelled(progress);

  report(progress, size, TELA_STAGE_DECODE_START);
  const auto decoding = Clock::now();
  result.frames = decode.run(result.latent, stream);
  result.decode_ms = elapsed_ms(decoding);
  report(progress, size, TELA_STAGE_DECODE_DONE, 0, result.decode_ms);
  cancelled(progress);
  report(progress, size, TELA_STAGE_DONE, 0, elapsed_ms(start));
  perf::state().emit({
      .streamed_blocks = Config::blocks - placement.resident_blocks,
      .total_blocks = Config::blocks,
      .enc_ms = result.encode_ms,
      .dit_ms = result.sample_ms,
      .vae_ms = result.decode_ms,
      .total_ms = elapsed_ms(start),
  });
  return result;
}

engine::RenderResult Scene::render(const SceneRequest& req, cudaStream_t stream, SceneProgress progress, const SceneReplay& replay) {
  const auto size = canvas(req.width, req.height, req.steps);
  TELA_CHECK(!req.prompt.empty(), "Krea scene requires a prompt");
  auto& state = *state_;
  gpu::DeviceGuard guard(state.assets.device);
  const auto start = Clock::now();
  report(progress, size, TELA_STAGE_ENCODE_START);
  std::vector<Bf16> native_text;
  auto text = replay.conditioning;
  if (text.empty()) {
    auto& encoder = state.open_encoder(false);
    EncoderScratch scratch{encoder};
    gpu::StreamSyncGuard drain(stream);
    perf::Range range("encode");
    native_text = pack_taps(encode(encoder, req.prompt, stream));
    text = native_text;
    drain.dismiss();
  }
  const auto first = req.rediverse && replay.first_exit.empty() && !req.first_step_lora.path.empty()
      ? std::span(&req.first_step_lora, 1) : std::span<const Lora>{};
  return state.finish(size, {.seed = req.seed, .noise = req.noise, .scheduler = req.scheduler,
                             .loras = {req.loras, first}, .text = text, .rediverse = req.rediverse},
                      replay, progress, stream, start);
}

engine::RenderResult Scene::render(const RegionalRequest& req, cudaStream_t stream, SceneProgress progress,
                                   const SceneReplay& replay) {
  const auto size = canvas(req.width, req.height, Config::regional_steps);
  TELA_CHECK(req.edits.crop >= 0 && 2 * std::int64_t(req.edits.crop) < size.width, "Krea regional: crop must satisfy 2*crop < width");
  TELA_CHECK(!req.identity.path.empty(), "Krea regional: an identity-edit LoRA is required");
  auto& state = *state_;
  gpu::DeviceGuard guard(state.assets.device);
  const auto start = Clock::now();
  report(progress, size, TELA_STAGE_ENCODE_START);
  if (state.dit) state.dit->release_request();
  const auto rgb = cover(req.scene, size);
  auto& encoder = state.open_encoder(true);
  const auto caption = regional::compile(text_encoder::tokenizer(encoder), req.edits);
  std::vector<Bf16> native_text;
  auto text = replay.conditioning;
  int caption_start = replay.caption_start;
  if (text.empty()) {
    EncoderScratch scratch{encoder};
    gpu::StreamSyncGuard drain(stream);
    perf::Range range("encode");
    const media::RgbView source{rgb, {size.height, size.width}};
    const auto grounded = encode(encoder, caption.text, std::span(&source, 1), Config::grounding_px, stream);
    native_text = pack_taps(grounded.taps);
    text = native_text;
    caption_start = int(grounded.layout.caption_begin);
    drain.dismiss();
  }
  cancelled(progress);
  const auto& vae = state.image_vae(stream);
  std::vector<Bf16> ref;
  if (replay.reference.empty()) {
    ref = reference_latent(encode_image(vae, size, rgb, stream), size);
  } else {
    ref.resize(replay.reference.size());
    std::ranges::transform(replay.reference, ref.begin(), [](float f) { return __float2bfloat16_rn(f); });
  }
  const RegionalBindings bindings(req.edits, caption, size, int(text.size() / k_tap_width), caption_start);
  std::vector<Lora> loras{req.identity};
  loras.insert(loras.end(), req.loras.begin(), req.loras.end());
  const Reference reference{size.lat_h(), size.lat_w(), ref};
  auto result = state.finish(size, {req.seed, req.noise, sampler::Scheduler::simple,
      {loras, {}, bindings.loras}, text, std::span(&reference, 1), bindings.routes}, replay, progress, stream, start);
  if (req.edits.crop != 0) {
    result.frames = regional::crop(result.frames, {size.width, size.height}, req.edits.crop);
    result.width -= 2 * req.edits.crop;
  }
  return result;
}

engine::RenderResult Scene::render(const FacePatch& req, cudaStream_t stream, SceneProgress progress,
                                   const SceneReplay& replay) {
  const auto& cond = req.cond;
  TELA_CHECK(cond.denoise > 0. && cond.denoise <= 1., "Krea face patch requires active denoise");
  TELA_CHECK(!cond.prompt.empty(), "Krea face patch requires a prompt");
  const auto size = canvas(req.source.size.w, req.source.size.h, cond.steps);
  auto& state = *state_;
  gpu::DeviceGuard guard(state.assets.device);
  const auto start = Clock::now();
  report(progress, size, TELA_STAGE_ENCODE_START);
  if (state.dit) state.dit->release_request();
  std::vector<Bf16> native_text;
  auto text = replay.conditioning;
  const std::size_t ref_count = cond.reference ? 2 : 1;
  if (text.empty()) {
    auto& encoder = state.open_encoder(true);
    EncoderScratch scratch{encoder};
    gpu::StreamSyncGuard drain(stream);
    perf::Range range("encode");
    const std::array images{req.source, cond.reference.value_or(media::RgbView{})};
    native_text = pack_taps(encode(encoder, cond.prompt, std::span(images).first(ref_count), face::k_grounding_px, stream).taps);
    text = native_text;
    drain.dismiss();
  }
  cancelled(progress);
  const auto& vae = state.image_vae(stream);
  std::vector<float> native_initial;
  auto initial = replay.initial;
  if (initial.empty()) {
    native_initial = encode_image(vae, size, req.source.pixels, stream);
    initial = native_initial;
  }
  const auto fitted = cond.reference ? edit::fit(*cond.reference, req.source.size) : edit::Fitted{};
  const auto ref_size = cond.reference ? canvas(fitted.size.w, fitted.size.h, size.steps) : Canvas{};
  std::vector<Bf16> source, reference;
  std::array<Reference, 2> native_refs{};
  auto refs = replay.positioned_references;
  if (refs.empty()) {
    const auto fitted_source = edit::fit(req.source, req.source.size);
    source = reference_latent(encode_image(vae, size, fitted_source.pixels, stream), size);
    native_refs[0] = {size.lat_h(), size.lat_w(), source};
    if (cond.reference) {
      reference = reference_latent(encode_image(vae, ref_size, fitted.pixels, stream), ref_size);
      native_refs[1] = {ref_size.lat_h(), ref_size.lat_w(), reference};
    }
    refs = std::span(native_refs).first(ref_count);
  }
  TELA_CHECK(refs.size() == ref_count && refs[0].height == size.lat_h() && refs[0].width == size.lat_w() &&
               (!cond.reference || (refs[1].height == ref_size.lat_h() && refs[1].width == ref_size.lat_w())),
           "Krea face: invalid reference grids");
  const auto layout = edit::layout(req.source.size, req.source.size, fitted.size, int(text.size() / k_tap_width), true);
  const std::filesystem::path seed_noise;
  const float weight = cond.reference ? std::max(cond.ref_boost, 1.e-4f) : 1.f;
  return state.finish(size, {cond.seed, seed_noise, sampler::Scheduler::simple, {cond.loras, {}}, text, refs, {},
                              layout.positions, initial, cond.denoise, weight}, replay, progress, stream, start);
}

namespace {

struct FaceProgress {
  SceneProgress sink;
  int offset, total;
};

void relay_face_progress(void* ctx, const tela_progress_event* event) {
  const auto& [sink, offset, total] = *static_cast<const FaceProgress*>(ctx);
  switch (event->stage) {
    case TELA_STAGE_ENCODE_START:
    case TELA_STAGE_ENCODE_DONE:
    case TELA_STAGE_SAMPLE_START:
      if (offset != 0) return;
      break;
    case TELA_STAGE_DECODE_START:
    case TELA_STAGE_DECODE_DONE:
      if (offset + event->steps != total) return;
      break;
    case TELA_STAGE_DONE: return;
    default: break;
  }
  auto adjusted = *event;
  adjusted.step += offset;
  adjusted.steps = total;
  sink.notify(sink.ctx, &adjusted);
}

}

engine::RenderResult Scene::render(media::Rgb8View frame, std::span<const FaceCrop> crops, cudaStream_t stream,
                                   SceneProgress progress) {
  const auto [height, width] = frame.size;
  TELA_CHECK(frame.pixels.size() == media::rgb_elements(frame.size), "Krea face: invalid keyframe shape");
  engine::RenderResult result{.frame_count = 1, .width = width, .height = height};
  if (crops.empty()) {
    result.frames.assign(frame.pixels.begin(), frame.pixels.end());
    return result;
  }
  const int total = std::accumulate(crops.begin(), crops.end(), 0,
                                    [](int steps, const FaceCrop& crop) { return steps + crop.cond.steps; });
  result.step_ms.reserve(total);
  auto composite = unit_rgb(frame.pixels);
  for (const auto& pass : crops) {
    cancelled(progress);
    const auto crop = regional::crop(frame.pixels, {width, height}, pass.box);
    const media::ImageSize size{pass.box.h, pass.box.w};
    TELA_CHECK(pass.mask.size() == std::size_t(size.h) * size.w, "Krea face: invalid crop mask shape");
    const auto pixels = unit_rgb(media::resize_lanczos({crop, size}, pass.upscale));
    FaceProgress relay{progress, int(result.step_ms.size()), total};
    const SceneProgress patch_progress{progress.cancel, progress.notify ? relay_face_progress : nullptr, &relay};
    auto patch = render(FacePatch{{pixels, pass.upscale}, pass.cond}, stream, patch_progress);
    auto down = unit_rgb(media::resize_lanczos({patch.frames, pass.upscale}, size));
    if (pass.color_match) down = face::reinhard({unit_rgb(crop), size}, {down, size});
    face::paste(composite, frame.size, {down, size}, pass.box, pass.mask);
    result.encode_ms += patch.encode_ms;
    result.sample_ms += patch.sample_ms;
    result.decode_ms += patch.decode_ms;
    result.step_ms.insert(result.step_ms.end(), patch.step_ms.begin(), patch.step_ms.end());
    result.peak_bytes = std::max(result.peak_bytes, patch.peak_bytes);
  }
  result.frames.resize(composite.size());
  std::ranges::transform(composite, result.frames.begin(), [](float f) { return std::uint8_t(std::clamp(f, 0.f, 1.f) * 255.f); });
  report(progress, {height, width, total}, TELA_STAGE_DONE);
  return result;
}

engine::RenderResult Scene::render(std::span<const tela_picture> images, std::span<const engine::Character> characters,
                                   const Lora& identity, cudaStream_t stream, SceneProgress progress,
                                   const std::optional<engine::FaceMaskOptions>& mask_options) {
  TELA_CHECK(!images.empty(), "Krea face pass requires a keyframe");
  const auto frame = picture(images.front());
  const auto passes = face::plan(characters);
  for (const auto& pass : passes) {
    const auto& slot = characters[pass.slot];
    TELA_CHECK(!pass.ref || (*pass.ref > 0 && *pass.ref < images.size()), "Krea face pass requires a reference image");
    TELA_CHECK(slot.identity_strength.value_or(identity.strength) == 0.f || !identity.path.empty(),
             "Krea face pass requires an identity-edit LoRA");
    TELA_CHECK(!slot.mask || (slot.mask->image > 0 && slot.mask->image < images.size()),
             "Krea face pass requires a valid crop mask image index");
  }
  const auto needs_mask = [&](const face::Pass& pass) { return !characters[pass.slot].mask; };
  std::optional<face::Masks> generated;
  if (mask_options || std::ranges::any_of(passes, needs_mask)) {
    cancelled(progress);
    const auto& a = state_->assets;
    generated = face::masks(frame, int(characters.size()), mask_options.value_or(engine::FaceMaskOptions{}),
                             a.masks, {a.device, a.vram_budget_bytes, stream});
  }
  const auto supplied = [&](const engine::CharacterMask& binding) {
    const auto mask = picture(images[binding.image]);
    const auto box = binding.box;
    TELA_CHECK((mask.size == media::ImageSize{box.h, box.w}), "Krea face: mask size must match its crop box");
    TELA_CHECK(box.x >= 0 && box.y >= 0 && box.x <= frame.size.w - mask.size.w && box.y <= frame.size.h - mask.size.h,
             "Krea face: crop box extends beyond the keyframe");
    std::vector<float> alpha(mask.pixels.size() / k_rgb_channels);
    for (std::size_t i = 0; i < alpha.size(); ++i) alpha[i] = float(mask.pixels[i * k_rgb_channels]) / 255.f;
    return face::Mask{{}, {box, face::upscale(box)}, std::move(alpha)};
  };
  struct Storage {
    std::vector<float> reference;
    face::Mask mask;
    std::vector<Lora> loras;
  };
  std::vector<Storage> storage(passes.size());
  std::vector<FaceCrop> crops;
  crops.reserve(passes.size());
  for (const auto& pass : passes) {
    const auto& ch = characters[pass.slot];
    if (!ch.mask && !generated->slots[pass.slot]) continue;
    auto& data = storage[crops.size()];
    data.mask = ch.mask ? supplied(*ch.mask) : std::move(*generated->slots[pass.slot]);
    std::optional<media::RgbView> reference;
    if (pass.ref) {
      const auto ref = picture(images[*pass.ref]);
      data.reference = unit_rgb(ref.pixels);
      reference = media::RgbView{data.reference, ref.size};
    }
    if (const float strength = ch.identity_strength.value_or(identity.strength); strength != 0.f)
      data.loras.push_back({identity.path, strength});
    if (ch.look.strength != 0. && ch.look.lora != "None")
      data.loras.push_back({ch.look.lora, float(ch.look.strength * face::k_lora_scale)});
    const auto& [box, up] = data.mask.geometry;
    crops.push_back({box, up, data.mask.alpha,
                     {reference, ch.look.prompt, pass.seed, pass.denoise, data.loras,
                      ch.steps.value_or(Config::regional_steps), ch.ref_boost.value_or(face::k_subject_weight)},
                     ch.color_match});
  }
  auto result = render(frame, crops, stream, progress);
  if (generated) result.face_masks = std::move(generated->report);
  return result;
}

engine::HostWeights Scene::free_vram(cudaStream_t stream) {
  auto& state = *state_;
  gpu::DeviceGuard guard(state.assets.device);
  gpu::sync_setup(stream);
  if (!state.dit || !state.vae) {
    drop_weights();
    return engine::HostWeights::dropped;
  }
  const auto dit_bytes = state.dit->parking_bytes();
  const auto bytes = dit_bytes.value_or(0) + state.vae->parking_bytes() +
      (state.encoder ? text_encoder::parking_bytes(*state.encoder) : 0);
  if (!dit_bytes || (bytes > 0 && bytes + os::host_pin_headroom_bytes() > os::host_mem_info().effective_available_bytes())) {
    log("[tela:perf]", "event=krea_park_drop reason=host_ram_budget impact=cold_reload");
    drop_weights();
    return engine::HostWeights::dropped;
  }
  state.dit->park(stream);
  state.vae->park(stream);
  if (state.encoder) text_encoder::park(*state.encoder);
  return engine::HostWeights::parked;
}

void Scene::drop_weights() noexcept {
  gpu::NothrowDeviceGuard guard(state_->assets.device);
  state_->dit.reset();
  state_->vae.reset();
  state_->encoder.reset();
}

}
