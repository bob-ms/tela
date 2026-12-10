#include "models/krea/pipeline.h"

#include "core/check.h"
#include "engine/options.h"
#include "models/krea/config.h"
#include "models/krea/options.h"
#include "models/krea/scene.h"
#include "models/krea/text.h"
#include "models/wan_vae/image.h"

#include <format>

namespace h3::models::krea {
namespace {

namespace fs = std::filesystem;
constexpr engine::ModelSpec k_spec{"krea", Config::blocks, Config::patch * wan_vae::ImageVae::spatial_ratio,
                                   Config::latent_channels};
constexpr std::string_view k_rediverse = "Krea 2/rediverse/krea-2-rediverse-comfy.safetensors";
constexpr std::string_view k_identity = "Krea 2/krea2_identity_edit_v1_2.safetensors";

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

fs::path tokenizer_path(const fs::path& explicit_dir, std::span<const parse::ModelRoot> roots) {
  if (!explicit_dir.empty()) return explicit_dir;
  constexpr std::string_view k_vocab = "qwen2-tokenizer/vocab.json";
  const auto exe = os::executable_dir();
  if (!exe.empty()) {
    for (const auto* dir : {"assets", "../assets"})
      if (fs::is_regular_file(exe / dir / k_vocab)) return (exe / dir / k_vocab).parent_path();
  }
  const auto model_vocab = parse::find_first_file(roots, "text_encoders", std::span(&k_vocab, 1));
  return model_vocab.empty() ? fs::path(H3_ASSETS_DIR) / "qwen2-tokenizer" : model_vocab.parent_path();
}

fs::path find_encoder(std::string_view name, std::span<const parse::ModelRoot> roots) {
  auto path = parse::find_first_file(roots, "krea", std::span(&name, 1));
  return path.empty() ? parse::find_first_file(roots, "text_encoders", std::span(&name, 1)) : path;
}

SceneAssets assets(const engine::Options& opts, std::span<const parse::ModelRoot> roots) {
  const auto text = opts.text_encoder.empty() ? fs::path{} :
      parse::resolve_model(opts.text_encoder, "text_encoders", roots, "text encoder", false);
  return {opts.checkpoint, text.empty() ? find_encoder(k_scene_encoder, roots) : text, tokenizer_path(opts.tokenizer, roots),
          parse::resolve_model("qwen_image_vae.safetensors", "vae", roots, "image VAE", false),
          opts.device, opts.vram_budget_bytes, text.empty() ? find_encoder(k_grounded_encoder, roots) : text};
}

fs::path resolve_lora(fs::path path, std::span<const parse::ModelRoot> roots) {
  if (path.is_relative() && !fs::is_regular_file(path)) {
    const std::string id = path.string();
    const std::string_view name(id);
    const auto resolved = parse::find_first_file(roots, "loras", std::span(&name, 1));
    if (!resolved.empty()) return resolved;
  }
  return path;
}

struct KeyframeOptions {
  SceneAssets assets;
  std::filesystem::path noise;
  std::vector<Lora> loras;
  Lora first_step_lora, identity;
  std::vector<parse::ModelRoot> roots;
  int steps;
};

KeyframeOptions keyframe_options(const engine::Options& opts) {
  validate(opts);
  const auto roots = parse::model_search_roots(opts.has_explicit_models ? opts.models : fs::path{});
  std::vector<Lora> loras;
  loras.reserve(opts.loras.size());
  for (const auto& file : opts.loras) loras.push_back({resolve_lora(file.path, roots), file.strength});
  return {assets(opts, roots), scene_noise(opts), std::move(loras),
          {parse::find_first_file(roots, "loras", std::span(&k_rediverse, 1)), 1.f},
          {parse::find_first_file(roots, "loras", std::span(&k_identity, 1)), Config::identity_strength}, roots, opts.steps};
}

class KreaPipeline final : public engine::Pipeline {
 public:
  engine::ModelSpec spec() const override { return k_spec; }
  engine::RenderMeta meta() const override { return {"krea", options_.assets.checkpoint.stem().string()}; }
  void configure(const engine::Options& opts, const gpu::Profile&, cudaStream_t, h3_progress_fn, void*) override {
    auto next = keyframe_options(opts);
    if (!scene_ || options_.assets != next.assets) scene_ = std::make_unique<Scene>(next.assets);
    options_ = std::move(next);
  }
  engine::RenderResult render(const h3_inputs& in, cudaStream_t stream, h3_progress_fn fn, void* ctx) override {
    H3_CHECK(!in.guide && !in.sheet && !in.audio && !in.sheet_count && !in.guide_count && !in.audio_ref_count,
             "Krea scene edits and references are not supported yet");
    check_inputs(in, Config::scene_steps);
    H3_CHECK(!options_.first_step_lora.path.empty(), "Krea scenes require " + std::string(k_rediverse) + " under loras/");
    const bool default_size = in.width == 0 && in.height == 0;
    const SceneRequest request{default_size ? Config::scene_width : in.width, default_size ? Config::scene_height : in.height,
                               in.seed, in.prompt ? in.prompt : "", options_.noise, options_.loras, options_.first_step_lora};
    return scene_->render(request, stream, {cancel_, fn, ctx});
  }
  engine::RenderResult render_edit(const h3_inputs& in, const engine::Edits& edits, cudaStream_t stream,
                                   h3_progress_fn fn, void* ctx) override {
    check_inputs(in, Config::regional_steps);
    if (!edits.characters.empty()) return render_faces(in, edits, stream, {cancel_, fn, ctx});
    H3_CHECK(!edits.regions.empty(), "Krea regional edits require regions");
    H3_CHECK(in.sheet_count == 1 && in.sheets && in.sheets[0].rgb,
             "Krea regional edits require exactly one scene image");
    auto resolved = edits;
    for (auto& region : resolved.regions)
      if (region.look.strength != 0. && region.look.lora != "None")
        region.look.lora = resolve_lora(fs::path(region.look.lora), options_.roots).string();
    const bool default_size = in.width == 0 && in.height == 0;
    const RegionalRequest request{default_size ? Config::regional_width : in.width,
        default_size ? Config::regional_height : in.height, in.seed, in.sheets[0], resolved, options_.noise,
        options_.loras, options_.identity};
    return scene_->render(request, stream, {cancel_, fn, ctx});
  }
  engine::HostWeights free_vram(cudaStream_t stream) override {
    return scene_ ? scene_->free_vram(stream) : engine::HostWeights::dropped;
  }
  void release_vram(cudaStream_t) noexcept override { if (scene_) scene_->drop_weights(); }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_ = flag; }

 private:
  engine::RenderResult render_faces(const h3_inputs& in, const engine::Edits& edits, cudaStream_t stream,
                                    SceneProgress progress) {
    H3_CHECK(edits.regions.empty() && edits.crop == 0 && !edits.routing,
             "Krea face pass takes a completed keyframe without regional edits");
    H3_CHECK(in.sheet_count > 0 && in.sheets, "Krea face pass requires a keyframe at image[0]");
    const auto& frame = in.sheets[0];
    H3_CHECK((in.width == 0 && in.height == 0) || (in.width == frame.width && in.height == frame.height),
             "Krea face pass preserves keyframe dimensions");
    auto characters = edits.characters;
    for (auto& ch : characters)
      if (ch.denoise > 0. && ch.look.strength != 0. && ch.look.lora != "None")
        ch.look.lora = resolve_lora(fs::path(ch.look.lora), options_.roots).string();
    return scene_->render({in.sheets, std::size_t(in.sheet_count)}, characters, options_.identity, stream, progress);
  }

  void check_inputs(const h3_inputs& in, int steps) const {
    H3_CHECK(scene_, "Krea pipeline is not configured");
    H3_CHECK(!in.request && !in.guide && !in.audio && !in.guide_count && !in.audio_ref_count &&
                 in.frames >= 0 && in.frames <= 1, "Krea renders one still frame");
    H3_CHECK(in.cfg_scale <= 1.f && (!in.prompt_neg || !*in.prompt_neg), "Krea does not support negative guidance");
    H3_CHECK(options_.steps == 0 || options_.steps == steps, std::format("Krea render requires {} steps", steps));
  }

  KeyframeOptions options_{};
  std::unique_ptr<Scene> scene_;
  const std::atomic<bool>* cancel_ = nullptr;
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
