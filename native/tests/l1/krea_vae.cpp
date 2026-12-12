#include "test_gpu_utils.h"
#include "core/arena.h"
#include "core/cuda_raii.h"
#include "models/wan_vae/image.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

using namespace tela;
using namespace tela::wan_vae;

namespace {

double compare(const char* label, const std::vector<float>& got, const std::vector<float>& want, bool pixels) {
  check::require(got.size() == want.size(), "tensor size mismatch");
  double error_sq = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || (pixels && !(got[i] >= 0.0f && got[i] <= 1.0f))) {
      throw std::runtime_error("invalid VAE output");
    }
    const double error = double(got[i]) - want[i];
    error_sq += error * error;
  }
  const double relative = check::rel_l2(got, want);
  std::printf("%s: rel_l2=%.6f", label, relative);
  if (pixels) std::printf(" PSNR=%.4f dB", 10.0 * std::log10(double(got.size()) / error_sq));
  std::puts("");
  return relative;
}

std::vector<float> decode(const Safetensors& fixture, const ImageVae& vae, cudaStream_t stream, int tile_px) {
  const auto& latent = fixture.at("raw_decode_input");
  const int h = int(latent.shape.at(2)), w = int(latent.shape.at(3));
  const int ratio = ImageVae::spatial_ratio;
  expect_tensor(fixture, "raw_decode_input", Dtype::f32, {1, vae.config().z_dim, h, w});
  expect_tensor(fixture, "rgb_decoded", Dtype::f32, {1, 3, h * ratio, w * ratio});
  auto input = check::read<float>(fixture, "raw_decode_input");
  auto expected = check::read<float>(fixture, "rgb_decoded");
  test_gpu::DeviceBuf<float> lat(input.size()), rgb(expected.size());
  lat.upload(input, stream);
  Arena scratch;
  scratch.resize(vae.decode_scratch_bytes(h, w, tile_px));
  auto ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
  gpu::sync_setup(stream);
  const auto start = std::chrono::steady_clock::now();
  vae.decode(ctx, lat.ptr, h, w, rgb.ptr, tile_px);
  gpu::sync_download(stream);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  std::printf("decode %dx%d tile_px=%d scratch=%.2f MiB time=%.2f ms\n",
              w * ImageVae::spatial_ratio, h * ImageVae::spatial_ratio, tile_px,
              double(scratch.capacity()) / (1 << 20), ms);
  auto result = rgb.download(stream);
  (void)compare("decode vs Comfy", result, expected, true);
  return result;
}

std::vector<float> encode(const Safetensors& fixture, const ImageVae& vae, cudaStream_t stream, int tile_px) {
  const auto& rgb = fixture.at("rgb_encode_input");
  const int h = int(rgb.shape.at(2)), w = int(rgb.shape.at(3));
  const int ratio = ImageVae::spatial_ratio;
  expect_tensor(fixture, "rgb_encode_input", Dtype::f32, {1, 3, h, w});
  expect_tensor(fixture, "raw_posterior_mean", Dtype::f32, {1, vae.config().z_dim, h / ratio, w / ratio});
  auto input = check::read<float>(fixture, "rgb_encode_input");
  auto expected = check::read<float>(fixture, "raw_posterior_mean");
  test_gpu::DeviceBuf<float> pixels(input.size()), latent(expected.size());
  pixels.upload(input, stream);
  Arena scratch;
  scratch.resize(vae.encode_scratch_bytes(h, w, tile_px));
  auto ctx = nn::Ctx::over(scratch.at(0), scratch.capacity(), stream);
  vae.encode(ctx, pixels.ptr, h, w, latent.ptr, tile_px);
  auto result = latent.download(stream);
  (void)compare("encode vs Comfy", result, expected, false);
  return result;
}

void verify_tile_io(cudaStream_t stream) {
  constexpr int h = 10, w = 24, tile_w = 16, channels = 3;
  const std::size_t elems = std::size_t(channels) * h * w;
  std::vector<float> input(elems);
  for (std::size_t i = 0; i < elems; ++i) input[i] = float(i % 17) / 16.0f;
  test_gpu::DeviceBuf<float> rgb(elems), accum(elems), weights(std::size_t(h) * w);
  test_gpu::DeviceBuf<__nv_bfloat16> tile(std::size_t(channels) * h * tile_w);
  rgb.upload(input, stream);
  CUDA_CHECK(cudaMemsetAsync(accum.ptr, 0, elems * sizeof(float), stream));
  CUDA_CHECK(cudaMemsetAsync(weights.ptr, 0, std::size_t(h) * w * sizeof(float), stream));
  const ops::ChwTile left{h, w, h, tile_w, channels, {.ov_right = 8}};
  const ops::ChwTile right{h, w, h, tile_w, channels, {.x0 = 8, .ov_left = 8}};
  ops::gather_chw(rgb.ptr, tile.ptr, left, true, stream);
  ops::scatter_chw(tile.ptr, tile_w, channels, accum.ptr, weights.ptr, left, stream);
  ops::gather_chw(rgb.ptr, tile.ptr, right, true, stream);
  ops::scatter_chw(tile.ptr, tile_w, channels, accum.ptr, weights.ptr, right, stream);
  ops::normalize_feathered(accum.ptr, weights.ptr, 1, channels, h, w, stream);
  ops::finish_rgb(accum.ptr, elems, stream);
  check::require(accum.download(stream) == input, "overlapped CHW tile I/O changed representable pixels");
}

void verify_precision(const Safetensors& bf16, const Safetensors& fp32, const std::string& tensor,
                      const std::vector<float>& full, const std::vector<float>& tiled, bool pixels) {
  const auto reference = check::read<float>(fp32, tensor);
  const double bar = compare("Comfy BF16 vs Comfy FP32", check::read<float>(bf16, tensor), reference, pixels);
  const double full_error = compare("Tela untiled vs Comfy FP32", full, reference, pixels);
  const double tiled_error = compare("Tela tiled vs Comfy FP32", tiled, reference, pixels);
  check::require(full_error <= bar && tiled_error <= bar, tensor + ": outside Comfy's measured BF16 error");
}

}

int main(int argc, char** argv) {
  return check::run("krea_vae", [&] {
    const bool benchmark = argc == 2 && std::string_view(argv[1]) == "--benchmark";
    const bool tile_io = argc == 2 && std::string_view(argv[1]) == "--tile-io";
    check::require(argc == 1 || benchmark || tile_io, "usage: test_krea_vae [--benchmark | --tile-io]");
    if (tile_io) {
      const auto stream = gpu::Stream::create(true, true);
      verify_tile_io(stream);
      return;
    }
    const auto directory = check::data("goldens/krea/stage0/vae");
    const auto fp32_directory = directory / "fp32";
    const auto weights = check::model("vae/qwen_image_vae.safetensors");
    const auto stream = gpu::Stream::create(true, true);
    auto vae = ImageVae::load(weights, stream);
    check::require(vae->config().layout == Layout::wan21 && vae->config().z_dim == 16, "expected Wan 2.1 VAE");
    constexpr int tile = ImageVae::default_tile_px;
    if (benchmark) {
      const Safetensors fixture(directory / "2816x1584-base.safetensors");
      (void)decode(fixture, *vae, stream, tile);
      (void)decode(fixture, *vae, stream, tile);
      return;
    }
    for (const char* name : {"1632x1264-base", "1632x1264-realism", "2816x1584-base", "2816x1584-realism"}) {
      std::puts(name);
      const Safetensors fixture(directory / (std::string(name) + ".safetensors"));
      const auto full = decode(fixture, *vae, stream, 0);
      const auto tiled = decode(fixture, *vae, stream, tile);
      (void)compare("tiled vs full decode", tiled, full, true);
      check::require(tiled == full, "spatial tile overlap changed decoded pixels");
      const Safetensors fp32(fp32_directory / (std::string(name) + ".safetensors"));
      verify_precision(fixture, fp32, "rgb_decoded", full, tiled, true);
    }
    const Safetensors fixture(directory / "1632x1264-base.safetensors");
    const auto full = encode(fixture, *vae, stream, 0);
    const auto tiled = encode(fixture, *vae, stream, tile);
    (void)compare("tiled vs full encode", tiled, full, false);
    const Safetensors fp32(fp32_directory / "1632x1264-base.safetensors");
    verify_precision(fixture, fp32, "raw_posterior_mean", full, tiled, false);
  });
}
