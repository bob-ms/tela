#include "core/cuda_raii.h"
#include "krea_k1.h"
#include "models/krea/options.h"
#include "models/krea/scene.h"
#include "test_gpu_utils.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace krea = tela::models::krea;
using Clock = std::chrono::steady_clock;
constexpr std::size_t k_mib = std::size_t(1) << 20;

struct Checkpoints {
  fs::path dir = fs::temp_directory_path() / ("tela_krea_park_" + std::to_string(tela::os::process_id()));
  std::vector<fs::path> sources;

  ~Checkpoints() noexcept {
    std::error_code ignored;
    fs::remove_all(dir, ignored);
  }

  fs::path link(const fs::path& source, const char* name) {
    const auto path = dir / name;
    fs::create_directories(dir);
    fs::create_symlink(sources.emplace_back(fs::canonical(source)), path);
    return path;
  }

  void forbid_reload() const {
    fs::remove_all(dir);
    std::ifstream maps("/proc/self/maps");
    for (std::string line; std::getline(maps, line);)
      for (const auto& source : sources)
        check::require(line.find(source.string()) == std::string::npos, "parked checkpoint is still mapped: " + source.string());

    std::error_code error;
    for (const auto& fd : fs::directory_iterator("/proc/self/fd", error)) {
      const auto target = fs::read_symlink(fd.path(), error);
      check::require(std::ranges::find(sources, target) == sources.end(), "parked checkpoint is still open: " + target.string());
    }
  }
};

std::size_t free_bytes() {
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return free;
}

std::optional<std::size_t> proc_value(const char* path, std::string_view key) {
  std::ifstream file(path);
  for (std::string line; std::getline(file, line);)
    if (line.starts_with(key)) return std::stoull(line.substr(key.size()));
  return std::nullopt;
}

tela::engine::RenderResult render(krea::Scene& scene, const krea::SceneRequest& req, cudaStream_t stream, const char* label) {
  const auto start = Clock::now();
  auto result = scene.render(req, stream);
  std::printf("%s render %.3f s\n", label, std::chrono::duration<double>(Clock::now() - start).count());
  check::require(!result.frames.empty(), "render returned no pixels");
  return result;
}

void park_scene(const krea::SceneAssets& assets, const krea::SceneRequest& req, const Checkpoints& checkpoints) {
  auto stream = tela::gpu::Stream::create(true, true);
  const auto baseline = free_bytes();
  const auto pins = tela::Pinned::total_pinned_bytes();
  std::size_t parked_free = 0;
  {
    krea::Scene scene(assets);
    const auto cold = render(scene, req, stream, "cold");
    const auto loaded_free = free_bytes();
    const auto start = Clock::now();
    check::require(scene.free_vram(stream) == tela::engine::HostWeights::parked, "weights did not fit in host RAM");
    std::printf("park %.3f s\n", std::chrono::duration<double>(Clock::now() - start).count());
    parked_free = free_bytes();
    std::printf("VRAM free before render / after render / parked: %zu / %zu / %zu MiB\n",
                baseline / k_mib, loaded_free / k_mib, parked_free / k_mib);
    check::require(parked_free > loaded_free + k_mib, "parking did not release model VRAM");
    check::require(tela::Pinned::total_pinned_bytes() == pins, "parking retained pinned host weights");
    if (const auto rss = proc_value("/proc/self/status", "VmRSS:"))
      std::printf("parked RSS: %zu KiB\n", *rss);
    checkpoints.forbid_reload();
    const auto reads = proc_value("/proc/self/io", "read_bytes:");
    const auto warm = render(scene, req, stream, "warm after /free");
    check::require(proc_value("/proc/self/io", "read_bytes:") == reads, "warm render read from disk");
    check::require(warm.frames == cold.frames && warm.latent.size() == cold.latent.size() &&
                   std::memcmp(warm.latent.data(), cold.latent.data(), cold.latent.size() * sizeof(float)) == 0,
                   "park/restore changed the render");
    tela::os::set_host_ram_budget_bytes(k_mib);
    const auto eviction = scene.free_vram(stream);
    tela::os::clear_host_ram_budget_bytes();
    check::require(eviction == tela::engine::HostWeights::dropped, "low host RAM must drop weights, not report parked");
  }
  check::require(parked_free + 4 * k_mib >= free_bytes(), "parked scene retained VRAM compared with destruction");
}

}

int main() {
  return test_gpu::run("krea_scene_parking", [] {
    const auto dit = tela::os::env_var("KREA_DIT_WEIGHTS");
    const auto loras = tela::os::env_var("KREA_LORA_ROOT");
    if (dit.empty() || loras.empty()) throw check::Skip{"set KREA_DIT_WEIGHTS and KREA_LORA_ROOT"};
    Checkpoints checkpoints;
    const auto te = check::data(fs::path("krea") / krea::k_scene_encoder);
    const auto vae = check::model("vae/qwen_image_vae.safetensors");
    const auto rediverse = fs::path(loras) / "Krea 2/rediverse/krea-2-rediverse-comfy.safetensors";
    const krea::SceneAssets assets{checkpoints.link(dit, "dit.safetensors"), checkpoints.link(te, "text.safetensors"),
                                   check::repo("native/assets/qwen2-tokenizer"), checkpoints.link(vae, "vae.safetensors")};
    const krea::SceneRequest req{2816, 1584, 7, krea_k1::prompt, {}, {}, {checkpoints.link(rediverse, "first.safetensors")}};
    park_scene(assets, req, checkpoints);
  });
}
