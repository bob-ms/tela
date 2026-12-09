#include "models/krea/pipeline.h"

#include "engine/options.h"
#include "models/krea/config.h"
#include "models/krea/options.h"

#include <format>

namespace h3::models::krea {
namespace {

constexpr engine::ModelSpec k_spec{"krea", Config::blocks, Config::patch * 8, Config::latent_channels};

bool matches(const Safetensors& st, std::string_view prefix) {
  const auto shape = [&](std::string_view key, int rows, int cols) {
    const std::string name = std::string(prefix) + std::string(key);
    if (!st.has(name)) return false;
    const auto& dims = st.at(name).shape;
    return dims.size() == 2 && dims[0] == rows && dims[1] == cols;
  };
  return shape("txtfusion.projector.weight", 1, Config::text_layers) &&
         shape("blocks.0.attn.wq.weight", Config::width, Config::width) &&
         shape("blocks.0.attn.wk.weight", Config::kv_heads * Config::head_dim, Config::width) &&
         shape("blocks.0.mlp.down.weight", Config::width, Config::swiglu_width) &&
         shape(std::format("blocks.{}.attn.wq.weight", Config::blocks - 1), Config::width, Config::width);
}

std::optional<engine::ModelSpec> probe(const Safetensors& st) {
  if (matches(st, "") || matches(st, "model.diffusion_model.")) return k_spec;
  return std::nullopt;
}

class KreaPipeline final : public engine::Pipeline {
 public:
  engine::ModelSpec spec() const override { return k_spec; }
  engine::RenderMeta meta() const override { return {"krea", model_}; }
  void configure(const engine::Options& opts, const gpu::Profile&, cudaStream_t, h3_progress_fn, void*) override {
    validate(opts);
    model_ = opts.checkpoint.stem().string();
  }
  engine::RenderResult render(const h3_inputs&, cudaStream_t, h3_progress_fn, void*) override {
    throw std::runtime_error("krea rendering is not implemented yet");
  }
  void free_vram(cudaStream_t) override {}

 private:
  std::string model_;
};

}

const engine::Family& family() {
  static const engine::Family k_family{
      .name = "krea",
      .probe = &probe,
      .options = &option_defs,
      .validate = &validate,
      .find_default_ckpt = &find_default_ckpt,
      .create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<KreaPipeline>(); },
  };
  return k_family;
}

}
