// 256x256 still, 256x256 five-frame clip, and 2048x1152 still exercise single-frame,
// temporal, and default spatial tiling paths. Decode uses independent normalized latents.
// Regeneration and checkpoint details: docs/testing/wan22-bit-exact.md.
#include "test_gpu_utils.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace tela;
using namespace tela::wan_vae;
namespace fs = std::filesystem;

namespace {

constexpr char k_wan_weights[] = "Wan2.2_VAE.safetensors";
constexpr char k_light_weights[] = "lightvae-lite-wan22-decoder.safetensors";
constexpr char k_regenerate[] = "see docs/testing/wan22-bit-exact.md (tools/capture_wan22_goldens.py)";

struct Sample {
  std::string name;
  std::vector<std::int64_t> shape;
  std::vector<float> values;

  TensorView view() const {
    const auto bytes = std::as_bytes(std::span(values));
    return {Dtype::f32, shape, bytes.data(), bytes.size()};
  }
};

std::vector<float> input(std::size_t elems, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<float> values(elems);
  for (float& value : values) value = float(int(rng() & 1023u) - 512) / 512.0f;
  return values;
}

std::vector<float> encode(const Encoder& encoder, const std::vector<float>& rgb, int t, int h, int w,
                          std::size_t latent_elems, cudaStream_t stream) {
  Arena scratch;
  scratch.resize(t == 1 ? encoder.frame_scratch_bytes(h, w) : encoder.scratch_bytes(t, h, w));
  auto ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
  test_gpu::DeviceBuf<float> pixels(rgb.size()), latent(latent_elems);
  pixels.upload(rgb, stream);
  if (t == 1) encoder.encode_frame(ctx, pixels.ptr, h, w, latent.ptr, stream);
  else encoder.encode(ctx, pixels.ptr, t, h, w, latent.ptr, nullptr, stream);
  return latent.download(stream);
}

std::vector<float> decode(const Decoder& decoder, const test_gpu::DeviceBuf<float>& latent, int lt, int lh, int lw,
                          std::size_t rgb_elems, cudaStream_t stream) {
  Arena scratch;
  scratch.resize(decoder.scratch_bytes(lt, lh, lw));
  auto ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
  test_gpu::DeviceBuf<float> pixels(rgb_elems);
  decoder.decode(ctx, latent.ptr, lt, lh, lw, pixels.ptr, nullptr, stream);
  return pixels.download(stream);
}

void append(std::vector<Sample>& samples, const Encoder& encoder, const Decoder& decoder, const Decoder* light,
            const std::string& name, int t, int h, int w, cudaStream_t stream) {
  const int lt = 1 + (t - 1) / k_temporal_ratio, lh = h / k_spatial_ratio, lw = w / k_spatial_ratio;
  const std::size_t rgb_elems = std::size_t(t) * 3 * h * w;
  const std::size_t latent_elems = std::size_t(k_default_z_dim) * lt * lh * lw;
  const std::vector<std::int64_t> rgb_shape{1, t, 3, h, w}, latent_shape{1, k_default_z_dim, lt, lh, lw};
  auto rgb = input(rgb_elems, 0x57414e22u);
  auto latent = input(latent_elems, 0x4c415422u);
  auto encoded = encode(encoder, rgb, t, h, w, latent_elems, stream);
  test_gpu::DeviceBuf<float> device_latent(latent.size());
  device_latent.upload(latent, stream);
  samples.push_back({name + ".rgb_input", rgb_shape, std::move(rgb)});
  samples.push_back({name + ".normalized_latent_input", latent_shape, std::move(latent)});
  samples.push_back({name + ".normalized_latent_encoded", latent_shape, std::move(encoded)});
  samples.push_back({name + ".rgb_decoded", rgb_shape, decode(decoder, device_latent, lt, lh, lw, rgb_elems, stream)});
  if (light) {
    samples.push_back({name + ".light_rgb_decoded", rgb_shape, decode(*light, device_latent, lt, lh, lw, rgb_elems, stream)});
  }
}

fs::path weights(const fs::path& root, const char* env, const char* filename) {
  const std::string path = os::env_var(env);
  return path.empty() ? root / filename : fs::path(path);
}

cudaDeviceProp current_device_properties() {
  int device = 0;
  cudaDeviceProp properties{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  return properties;
}

Safetensors load_golden(const fs::path& root, const cudaDeviceProp& gpu) {
  const std::string arch = "sm_" + std::to_string(gpu.major) + std::to_string(gpu.minor);
  const auto directory = fs::path("goldens/wan22");
  const auto relative = (arch == "sm_89" ? directory : directory / arch) / "wan22.safetensors";
  const auto path = root / relative;
  check::require(!root.empty() && fs::exists(path),
                 "missing Wan 2.2 golden for " + arch + " at $H3_DATA/" + relative.generic_string() + "; " + k_regenerate);
  return Safetensors(path);
}

void verify(const Safetensors& golden, const std::vector<Sample>& samples) {
  check::require(golden.names().size() == samples.size(), "unexpected number of tensors in Wan 2.2 golden");
  for (const auto& sample : samples) {
    const auto actual = sample.view();
    const auto& expected = expect_tensor(golden, sample.name, actual.dtype, actual.shape);
    check::require(expected.bytes == actual.bytes, sample.name + ": byte count mismatch");
    if (const auto [want, got] = std::mismatch(expected.data, expected.data + expected.bytes, actual.data);
        want != expected.data + expected.bytes) {
      throw std::runtime_error(sample.name + ": bit mismatch at float index " +
                               std::to_string((got - actual.data) / sizeof(float)));
    }
  }
}

void capture(const fs::path& path, const cudaDeviceProp& gpu, const std::vector<Sample>& samples) {
  int runtime = 0, driver = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaDriverGetVersion(&driver));
  const std::vector<std::pair<std::string, std::string>> metadata{
      {"gpu", gpu.name}, {"compute_capability", std::to_string(gpu.major) + "." + std::to_string(gpu.minor)},
      {"cuda_runtime", std::to_string(runtime)}, {"cuda_driver_api", std::to_string(driver)}};
  std::vector<std::pair<std::string, TensorView>> tensors;
  for (const auto& sample : samples) {
    for (float value : sample.values) {
      if (!std::isfinite(value)) throw std::runtime_error(sample.name + ": non-finite golden value");
    }
    tensors.emplace_back(sample.name, sample.view());
  }
  write_safetensors(path, tensors, metadata);
}

}

int main(int argc, char** argv) {
  return check::run("wan22_bit_exact", [&] {
    const bool capturing = argc == 3 && std::string_view(argv[1]) == "--capture";
    check::require(capturing || argc == 1, "usage: test_wan22_bit_exact [--capture output.safetensors]");
    const auto root = check::data_root();
    const auto wan = weights(root, "WAN_VAE_PATH", k_wan_weights);
    const auto light = weights(root, "LIGHTVAE_PATH", k_light_weights);
    const auto gpu = current_device_properties();
    std::optional<Safetensors> golden;
    if (!capturing) golden.emplace(load_golden(root, gpu));
    const bool with_light = capturing ? !os::env_var("LIGHTVAE_PATH").empty() : golden->has("still.light_rgb_decoded");
    if (!capturing && !fs::exists(wan)) throw check::Skip{"missing " + wan.string() + "; " + k_regenerate};
    if (!capturing && with_light && !fs::exists(light)) {
      throw check::Skip{"missing " + light.string() + "; " + k_regenerate};
    }

    auto stream = gpu::Stream::create(true, true);
    auto encoder = Encoder::load(wan, stream);
    auto decoder = Decoder::load(wan, stream);
    auto light_decoder = with_light ? Decoder::load(light, stream) : nullptr;
    check::require(encoder->config().z_dim == k_default_z_dim && decoder->config().z_dim == k_default_z_dim &&
                       (!light_decoder || light_decoder->config().z_dim == k_default_z_dim),
                   "expected 48-channel Wan 2.2 latents");

    std::vector<Sample> samples;
    append(samples, *encoder, *decoder, light_decoder.get(), "still", 1, 256, 256, stream);
    append(samples, *encoder, *decoder, light_decoder.get(), "clip", 5, 256, 256, stream);
    append(samples, *encoder, *decoder, light_decoder.get(), "tiled", 1, 1152, 2048, stream);
    if (capturing) capture(argv[2], gpu, samples);
    else verify(*golden, samples);
  });
}
