#pragma once

#include "models/wan_vae/wan_vae.h"

namespace tela { class Heap; }

namespace tela::wan_vae {

class ImageVae {
 public:
  static constexpr int spatial_ratio = 8;
  static constexpr int default_tile_px = 1280;

  static std::unique_ptr<ImageVae> load(const std::filesystem::path& path, cudaStream_t stream);
  ~ImageVae() noexcept;
  ImageVae(const ImageVae&) = delete;
  ImageVae& operator=(const ImageVae&) = delete;

  const Config& config() const noexcept;
  std::size_t parking_bytes() const noexcept;
  void park(cudaStream_t stream);
  void restore(cudaStream_t stream);

  std::size_t encode_scratch_bytes(int height, int width, int tile_px = default_tile_px) const;
  std::size_t decode_scratch_bytes(int lat_h, int lat_w, int tile_px = default_tile_px) const;

  void encode(nn::Ctx& c, const float* rgb_chw, int height, int width, float* raw_latent_chw,
              int tile_px = default_tile_px) const;
  void decode(nn::Ctx& c, const float* raw_latent_chw, int lat_h, int lat_w, float* rgb_chw,
              int tile_px = default_tile_px) const;

 private:
  struct Impl;
  explicit ImageVae(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

namespace detail {

void load_image_weights(const Safetensors& st, const Config& cfg, Heap& heap, EncoderWeights& enc,
                        DecoderWeights& dec, cudaStream_t stream);

}

}
