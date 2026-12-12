#pragma once

#include "engine/image_edit.h"
#include "engine/pipeline.h"
#include "models/common/image_resize.h"
#include "models/facemask/infer.h"
#include "models/krea/config.h"
#include "models/krea/dit.h"
#include "models/krea/face.h"
#include "models/krea/sampler.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <functional>
#include <string_view>

namespace tela::models::krea {

struct SceneAssets {
  std::filesystem::path checkpoint, text_encoder, tokenizer, vae;
  int device = 0;
  std::size_t vram_budget_bytes = 0;
  std::filesystem::path grounded_encoder{};
  facemask::Assets masks{};
  bool operator==(const SceneAssets&) const = default;
};

struct SceneRequest {
  int width, height;
  std::uint64_t seed;
  std::string_view prompt;
  std::filesystem::path noise;
  std::span<const Lora> loras;
  Lora first_step_lora;
  int steps = Config::scene_steps;
  sampler::Scheduler scheduler = sampler::Scheduler::beta;
  bool rediverse = true;
};

struct RegionalRequest {
  int width, height;
  std::uint64_t seed;
  const tela_picture& scene;
  const engine::Edits& edits;
  std::filesystem::path noise;
  std::span<const Lora> loras;
  Lora identity;
};

struct FaceConditioning {
  std::optional<media::RgbView> reference;
  std::string_view prompt;
  std::uint64_t seed;
  double denoise;
  std::span<const Lora> loras;
  int steps = Config::regional_steps;
  float ref_boost = face::k_subject_weight;
};

struct FacePatch {
  media::RgbView source;
  FaceConditioning cond;
};

struct FaceCrop {
  engine::PixelBox box;
  media::ImageSize upscale;
  std::span<const float> mask;
  FaceConditioning cond;
  bool color_match = true;
};

struct SceneStep {
  float timestep;
  std::span<const __nv_bfloat16> latent;
};

struct SceneReplay {
  std::span<const float> first_exit;
  std::function<void(int, float, std::span<const __nv_bfloat16>, std::span<const __nv_bfloat16>)> observe;
  std::span<const __nv_bfloat16> conditioning{};
  std::span<const SceneStep> inputs{};
  std::span<const float> reference{};
  int caption_start = 0;
  std::span<const Reference> positioned_references{};
  std::span<const float> initial{};
};

struct SceneProgress {
  const std::atomic<bool>* cancel = nullptr;
  tela_progress_fn notify = nullptr;
  void* ctx = nullptr;
};

class Scene {
 public:
  explicit Scene(SceneAssets assets);
  ~Scene();
  Scene(const Scene&) = delete;
  Scene& operator=(const Scene&) = delete;

  engine::RenderResult render(const SceneRequest& req, cudaStream_t stream,
                              SceneProgress progress = {}, const SceneReplay& replay = {});
  engine::RenderResult render(const RegionalRequest& req, cudaStream_t stream,
                              SceneProgress progress = {}, const SceneReplay& replay = {});
  engine::RenderResult render(const FacePatch& req, cudaStream_t stream,
                              SceneProgress progress = {}, const SceneReplay& replay = {});
  engine::RenderResult render(media::Rgb8View frame, std::span<const FaceCrop> crops, cudaStream_t stream,
                              SceneProgress progress = {});
  engine::RenderResult render(std::span<const tela_picture> images, std::span<const engine::Character> characters,
                              const Lora& identity, cudaStream_t stream, SceneProgress progress = {},
                              const std::optional<engine::FaceMaskOptions>& mask_options = std::nullopt);
  engine::HostWeights free_vram(cudaStream_t stream);
  void drop_weights() noexcept;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}
