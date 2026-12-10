#pragma once

#include "engine/pipeline.h"
#include "models/krea/dit.h"
#include "engine/image_edit.h"

#include <cuda_bf16.h>

#include <functional>

namespace h3::models::krea {

struct SceneAssets {
  std::filesystem::path checkpoint, text_encoder, tokenizer, vae;
  int device = 0;
  std::size_t vram_budget_bytes = 0;
  std::filesystem::path grounded_encoder{};
  bool operator==(const SceneAssets&) const = default;
};

struct SceneRequest {
  int width, height;
  std::uint64_t seed;
  std::string_view prompt;
  std::filesystem::path noise;
  std::span<const Lora> loras;
  Lora first_step_lora;
};

struct RegionalRequest {
  int width, height;
  std::uint64_t seed;
  const h3_picture& scene;
  const engine::Edits& edits;
  std::filesystem::path noise;
  std::span<const Lora> loras;
  Lora identity;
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
};

struct SceneProgress {
  const std::atomic<bool>* cancel = nullptr;
  h3_progress_fn notify = nullptr;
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
  void free_vram(cudaStream_t stream);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}
