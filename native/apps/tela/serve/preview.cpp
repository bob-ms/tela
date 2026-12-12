#include "serve/preview.h"

#include "core/check.h"
#include "models/common/image_resize.h"
#include "preview_color.h"

#define STBI_WRITE_NO_STDIO
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb/stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>

namespace tela::cli::serve_detail {
namespace {

constexpr int k_preview_edge = 256;
constexpr int k_jpeg_quality = 80;

void append_jpeg(void* ctx, void* data, int bytes) {
  static_cast<std::string*>(ctx)->append(static_cast<const char*>(data), std::size_t(bytes));
}

}

std::shared_ptr<const JobPreview> PreviewEncoder::encode(const tela_progress_event& ev) {
  constexpr int h3_channels = std::size(k_latent_to_rgb[0]);
  constexpr int krea_channels = std::size(k_krea_latent_to_rgb[0]);
  const int channels = ev.latent_channels == 0 ? h3_channels : ev.latent_channels;
  if (ev.stage != TELA_STAGE_STEP_X0 || !ev.denoised || ev.video_w <= 0 || ev.video_h <= 0 || ev.video_t <= 0 ||
      ev.step < 0 || ev.step >= ev.steps || (channels != h3_channels && channels != krea_channels)) return {};

  const std::size_t cells = std::size_t(ev.video_w) * ev.video_h;
  const float* frame = ev.denoised + cells * (ev.video_t / 2);
  std::size_t stride = cells * ev.video_t;
  if (ev.is_device) {
    const auto stream = static_cast<cudaStream_t>(ev.cuda_stream);
    const std::size_t plane_bytes = cells * sizeof(float);
    frame_.resize(cells * channels);
    CUDA_CHECK(cudaMemcpy2DAsync(frame_.data(), plane_bytes, frame, stride * sizeof(float), plane_bytes,
                                 channels, cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    frame = frame_.data();
    stride = cells;
  }

  rgb_.resize(cells * 3);
  if (channels == krea_channels)
    project_latent_rgb(frame, cells, stride, rgb_.data(), k_krea_latent_to_rgb, k_krea_latent_to_rgb_bias);
  else
    project_latent_rgb(frame, cells, stride, rgb_.data(), k_latent_to_rgb, k_latent_to_rgb_bias);

  const double scale = double(k_preview_edge) / std::max(ev.video_w, ev.video_h);
  const media::ImageSize size{std::max(1, int(std::lround(ev.video_h * scale))),
                              std::max(1, int(std::lround(ev.video_w * scale)))};
  const auto pixels = media::resize_bilinear_aa({rgb_, {ev.video_h, ev.video_w}}, size);
  auto preview = std::make_shared<JobPreview>(JobPreview{ev.step + 1, ev.steps, {}});
  if (!stbi_write_jpg_to_func(append_jpeg, &preview->jpeg, size.w, size.h, 3, pixels.data(), k_jpeg_quality))
    throw std::runtime_error("JPEG preview encoding failed");
  return preview;
}

}
