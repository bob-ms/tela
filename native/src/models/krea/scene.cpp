#include "models/krea/scene.h"

#include "core/arena.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "models/common/torch_randn.h"
#include "models/krea/config.h"
#include "models/krea/regional.h"
#include "models/krea/sampler.h"
#include "models/krea/text.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/wan_vae/image.h"

#include <algorithm>
#include <chrono>
#include <limits>

namespace h3::models::krea {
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
  H3_CHECK(width > 0 && height > 0 && width % multiple == 0 && height % multiple == 0 &&
               std::int64_t(width) * height <= std::numeric_limits<int>::max() / k_rgb_channels,
           "Krea width and height must be positive multiples of 16");
  return {height, width, steps};
}

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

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

void report(SceneProgress progress, Canvas size, h3_stage stage, int step = 0, double ms = 0.) {
  if (!progress.notify) return;
  h3_progress_event event{};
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
  std::span<const Bf16> text, reference{};
  std::span<const flash::TokenRoute> routing{};
};

Residency sample(Dit& dit, const Sampling& req, Canvas size, std::vector<float>& latent,
                 const SceneReplay& replay, SceneProgress progress, std::size_t budget, cudaStream_t stream,
                 std::vector<double>& step_ms) {
  const bool rest_only = !replay.first_exit.empty();
  const auto sigmas = sampler::schedule(req.scheduler, size.steps);
  const auto path_noise = noise(req.noise, req.seed, size);
  auto plan = nn::Ctx::measure();
  const auto context = req.text;
  H3_CHECK(!context.empty() && context.size() % k_tap_width == 0, "Krea: invalid DiT conditioning shape");
  const int rows = int(context.size() / k_tap_width), elems = size.latent_elems();
  const int start_step = rest_only ? 1 : 0;
  H3_CHECK(replay.inputs.empty() || replay.inputs.size() == sigmas.size() - 1 - start_step,
           "Krea scene: diagnostic inputs must cover all evaluated steps");
  (void)plan.alloc<Bf16>(1, elems);
  (void)plan.alloc<Bf16>(1, elems);

  Arena io;
  io.resize(plan.total_bytes());
  gpu::StreamSyncGuard drain(stream);
  auto c = nn::Ctx::over(io.at(0), io.capacity(), stream);
  const auto x = c.alloc<Bf16>(1, elems), v = c.alloc<Bf16>(1, elems);
  const auto residency = [&] {
    Arena taps;
    taps.resize(context.size_bytes());
    gpu::StreamSyncGuard drain_taps(stream);
    auto* device_text = reinterpret_cast<Bf16*>(taps.at(0));
    CUDA_CHECK(cudaMemcpyAsync(device_text, context.data(), context.size_bytes(), cudaMemcpyHostToDevice, stream));
    return dit.prepare({size.lat_h(), size.lat_w(), rows},
                       {device_text, std::span(sigmas).first(size.steps), req.reference, req.routing},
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
      H3_CHECK(saved.timestep == sigma && saved.latent.size() == input.size(), "Krea: invalid diagnostic step");
      step_input = saved.latent;
    }
    CUDA_CHECK(cudaMemcpyAsync(x.data, step_input.data(), x.bytes(), cudaMemcpyHostToDevice, stream));
    dit.evaluate(x.data, v.data, step, step == 0 ? LoraPass::first : LoraPass::rest);
    CUDA_CHECK(cudaMemcpyAsync(output.data(), v.data, v.bytes(), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    std::ranges::transform(output, host_v.begin(), [](Bf16 bf) { return __bfloat162float(bf); });
    if (replay.observe) replay.observe(step, sigma, step_input, output);
    step_ms.push_back(elapsed_ms(start));
    report(progress, size, H3_STAGE_STEP_X0, step++, step_ms.back());
  };
  if (rest_only) {
    H3_CHECK(replay.first_exit.size() == latent.size(), "Krea rest pass: saved exit latent shape mismatch");
    std::ranges::copy(replay.first_exit, latent.begin());
    sampler::to_vae(latent, size.channel_elems());
    sampler::sample(latent, size.channel_elems(), {}, std::span(sigmas).subspan(1), evaluate);
  } else if (req.scheduler == sampler::Scheduler::beta) {
    sampler::sample_rediverse(latent, size.channel_elems(), path_noise, sigmas, evaluate, evaluate);
  } else {
    sampler::sample(latent, size.channel_elems(), path_noise, sigmas, evaluate);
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

std::vector<float> cover(const h3_picture& source, Canvas size) {
  H3_CHECK(source.rgb && source.width > 0 && source.height > 0, "Krea regional: invalid reference image");
  std::vector<float> rgb(std::size_t(source.width) * source.height * k_rgb_channels);
  std::transform(source.rgb, source.rgb + rgb.size(), rgb.begin(), [](std::uint8_t x) { return float(x) / 255.f; });
  return regional::cover(rgb, {source.width, source.height}, {size.width, size.height});
}

std::vector<Bf16> encode_reference(const ImageVae& vae, Canvas size, std::span<const float> rgb, cudaStream_t stream) {
  perf::Range range("vae_encode");
  const auto scratch_bytes = vae.encode_scratch_bytes(size.height, size.width);
  auto measure = nn::Ctx::measure();
  (void)measure.alloc<float>(k_rgb_channels, size.pixels());
  (void)measure.alloc<float>(1, size.latent_elems());
  (void)measure.alloc_ws(scratch_bytes);
  Arena buffer;
  buffer.resize(measure.total_bytes());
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
  CUDA_CHECK(cudaMemcpyAsync(image.data, chw.data(), image.bytes(), cudaMemcpyHostToDevice, stream));
  vae.encode(encoder, image.data, size.height, size.width, latent.data);
  CUDA_CHECK(cudaMemcpyAsync(raw.data(), latent.data, latent.bytes(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  drain.dismiss();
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
      H3_CHECK(!path.empty(), vision ? "Krea regional requires a grounded text encoder" : "Krea scene requires a text encoder");
      encoder = text_encoder::open(path, assets.tokenizer,
          {.load_vision = vision, .vram_budget_bytes = assets.vram_budget_bytes});
      grounded = vision;
    }
    return *encoder;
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
  result.latent.resize(size.latent_elems());
  result.step_ms.reserve(size.steps);
  result.encode_ms = elapsed_ms(start);
  report(progress, size, H3_STAGE_ENCODE_DONE, 0, result.encode_ms);
  cancelled(progress);

  const auto sampling = Clock::now();
  if (!dit) dit = Dit::load(assets.checkpoint, assets.device);
  if (!vae) vae = ImageVae::load(assets.vae, stream);
  Decode decode(*vae, size);
  report(progress, size, H3_STAGE_SAMPLE_START);
  const auto placement = sample(*dit, req, size, result.latent, replay, progress, assets.vram_budget_bytes,
                                stream, result.step_ms);
  result.sample_ms = elapsed_ms(sampling);
  result.peak_bytes = placement.peak_bytes + decode.buffer.capacity();
  cancelled(progress);

  report(progress, size, H3_STAGE_DECODE_START);
  const auto decoding = Clock::now();
  result.frames = decode.run(result.latent, stream);
  result.decode_ms = elapsed_ms(decoding);
  report(progress, size, H3_STAGE_DECODE_DONE, 0, result.decode_ms);
  cancelled(progress);
  report(progress, size, H3_STAGE_DONE, 0, elapsed_ms(start));
  perf::state().emit(Config::blocks - placement.resident_blocks, Config::blocks, result.encode_ms, result.sample_ms,
                     result.decode_ms, elapsed_ms(start));
  return result;
}

engine::RenderResult Scene::render(const SceneRequest& req, cudaStream_t stream, SceneProgress progress, const SceneReplay& replay) {
  const auto size = canvas(req.width, req.height, Config::scene_steps);
  H3_CHECK(!req.prompt.empty(), "Krea scene requires a prompt");
  auto& state = *state_;
  gpu::DeviceGuard guard(state.assets.device);
  const auto start = Clock::now();
  report(progress, size, H3_STAGE_ENCODE_START);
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
  const auto first = replay.first_exit.empty() && !req.first_step_lora.path.empty() ? std::span(&req.first_step_lora, 1) :
                     std::span<const Lora>{};
  return state.finish(size, {req.seed, req.noise, sampler::Scheduler::beta, {req.loras, first}, text},
                      replay, progress, stream, start);
}

engine::RenderResult Scene::render(const RegionalRequest& req, cudaStream_t stream, SceneProgress progress,
                                   const SceneReplay& replay) {
  const auto size = canvas(req.width, req.height, Config::regional_steps);
  H3_CHECK(req.edits.crop >= 0 && 2 * std::int64_t(req.edits.crop) < size.width, "Krea regional: crop must satisfy 2*crop < width");
  H3_CHECK(!req.identity.path.empty(), "Krea regional: an identity-edit LoRA is required");
  auto& state = *state_;
  gpu::DeviceGuard guard(state.assets.device);
  const auto start = Clock::now();
  report(progress, size, H3_STAGE_ENCODE_START);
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
  if (!state.vae) state.vae = ImageVae::load(state.assets.vae, stream);
  std::vector<Bf16> ref;
  if (replay.reference.empty()) {
    ref = encode_reference(*state.vae, size, rgb, stream);
  } else {
    ref.resize(replay.reference.size());
    std::ranges::transform(replay.reference, ref.begin(), [](float f) { return __float2bfloat16_rn(f); });
  }
  const RegionalBindings bindings(req.edits, caption, size, int(text.size() / k_tap_width), caption_start);
  std::vector<Lora> loras{req.identity};
  loras.insert(loras.end(), req.loras.begin(), req.loras.end());
  auto result = state.finish(size, {req.seed, req.noise, sampler::Scheduler::simple,
      {loras, {}, bindings.loras}, text, ref, bindings.routes}, replay, progress, stream, start);
  if (req.edits.crop != 0) {
    result.frames = regional::crop(result.frames, {size.width, size.height}, req.edits.crop);
    result.width -= 2 * req.edits.crop;
  }
  return result;
}
void Scene::free_vram(cudaStream_t stream) {
  gpu::DeviceGuard guard(state_->assets.device);
  gpu::sync_setup(stream);
  state_->dit.reset();
  state_->vae.reset();
}

}
