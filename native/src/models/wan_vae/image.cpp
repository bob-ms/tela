#include "models/wan_vae/image.h"

#include "core/heap.h"

#include "core/check.h"
#include "core/cuda_raii.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace tela::wan_vae {
namespace {

using namespace detail;
constexpr int k_ratio = ImageVae::spatial_ratio;
constexpr int k_encode_overlap_px = 192;
constexpr int k_decode_halo_px = 112;

enum class Direction { down, up };

struct Extent {
  int h;
  int w;

  int rows() const { return h * w; }
  Extent resampled(Direction direction) const {
    return direction == Direction::up ? Extent{h * 2, w * 2} : Extent{h / 2, w / 2};
  }
};

std::size_t feature_elems(const std::array<StageWeights, 4>& stages, Extent size, Direction direction) {
  std::size_t peak = 0;
  for (const auto& stage : stages) {
    for (const auto& block : stage.blocks) {
      peak = std::max(peak, std::size_t(size.rows()) * block.norm2.c);
    }
    if (stage.has_resample) {
      size = size.resampled(direction);
      peak = std::max(peak, std::size_t(size.rows()) * stage.resample.spatial.c_out);
    }
  }
  return peak;
}

struct Frame {
  nn::Ctx& ctx;
  Extent size;
  __nv_bfloat16* cur;
  __nv_bfloat16* next;

  Frame(nn::Ctx& c, Extent extent, std::size_t elems)
      : ctx(c), size(extent), cur(static_cast<__nv_bfloat16*>(c.alloc_ws(elems * sizeof(__nv_bfloat16)).data)),
        next(static_cast<__nv_bfloat16*>(c.alloc_ws(elems * sizeof(__nv_bfloat16)).data)) {}

  void causal(const ConvWeights& w) {
    run_causal_conv3d(ctx, w, cur, 1, size.h, size.w, next, nullptr, false, false, ctx.stream);
    std::swap(cur, next);
  }

  void residual(const ResBlockWeights& block) {
    int slot = 0;
    run_res_block(ctx, block, cur, 1, size.h, size.w, next, nullptr, slot, false, ctx.stream);
    std::swap(cur, next);
  }

  void middle(const ResBlockWeights& a, const AttnWeights& attention, const ResBlockWeights& b) {
    residual(a);
    run_attn_block(ctx, attention, cur, 1, size.h, size.w, next, ctx.stream);
    std::swap(cur, next);
    residual(b);
  }

  void stages(const std::array<StageWeights, 4>& stages, Direction direction) {
    const bool up = direction == Direction::up;
    for (const auto& stage : stages) {
      for (const auto& block : stage.blocks) residual(block);
      if (stage.has_resample) {
        run_conv2d(ctx, stage.resample.spatial, cur, 1, size.h, size.w, up ? 1 : 2, up ? 1 : 0, up ? 1 : 0,
                   next, ctx.stream, up);
        std::swap(cur, next);
        size = size.resampled(direction);
      }
    }
  }

  void head(const NormWeights& norm, const ConvWeights& out) {
    if (!ctx.is_measuring()) ops::rms_norm_3d(cur, norm.gamma, next, size.rows(), norm.c, true, ctx.stream);
    std::swap(cur, next);
    causal(out);
  }
};

struct Transfer {
  const float* input;
  float* output;
  float* weights;
  ops::ChwTile src;
  ops::ChwTile dst;
};

void encode_tile(nn::Ctx& c, const EncoderWeights& w, const Transfer& io) {
  const Extent size{io.src.tile_h, io.src.tile_w};
  Frame frame(c, size, feature_elems(w.stages, size, Direction::down));
  if (!c.is_measuring()) ops::gather_chw(io.input, frame.cur, io.src, true, c.stream);
  frame.causal(w.conv_in);
  frame.stages(w.stages, Direction::down);
  frame.middle(w.mid0, w.mid_attn, w.mid2);
  frame.head(w.head_norm, w.conv_head);
  run_conv1x1(c, w.conv1, frame.cur, frame.size.rows(), frame.next, nullptr, c.stream);
  if (!c.is_measuring()) {
    ops::scatter_chw(frame.next, frame.size.w, w.conv1.c_out, io.output, io.weights, io.dst, c.stream);
  }
}

void decode_middle(nn::Ctx& c, const DecoderWeights& w, const float* input, Extent size, __nv_bfloat16* features) {
  auto scope = c.scope();
  Frame frame(c, size, std::size_t(size.rows()) * w.conv_in.c_out);
  const ops::ChwTile tile{size.h, size.w, size.h, size.w, w.conv2.c_in, {}};
  if (!c.is_measuring()) ops::gather_chw(input, frame.cur, tile, false, c.stream);
  run_conv1x1(c, w.conv2, frame.cur, size.rows(), frame.next, nullptr, c.stream);
  std::swap(frame.cur, frame.next);
  frame.causal(w.conv_in);
  frame.middle(w.mid0, w.mid_attn, w.mid2);
  if (!c.is_measuring()) {
    CUDA_CHECK(cudaMemcpyAsync(features, frame.cur, std::size_t(size.rows()) * w.conv_in.c_out * sizeof(*features),
                               cudaMemcpyDeviceToDevice, c.stream));
  }
}

void decode_tile(nn::Ctx& c, const DecoderWeights& w, const __nv_bfloat16* features, float* rgb,
                 const ops::ChwTile& src, ops::ChwTile dst) {
  const Extent size{src.tile_h, src.tile_w};
  Frame frame(c, size, feature_elems(w.stages, size, Direction::up));
  if (!c.is_measuring()) {
    const auto offset = (std::size_t(src.feather.y0) * src.full_w + src.feather.x0) * src.channels;
    const auto tile_pitch = std::size_t(size.w) * src.channels * sizeof(*features);
    const auto full_pitch = std::size_t(src.full_w) * src.channels * sizeof(*features);
    CUDA_CHECK(cudaMemcpy2DAsync(frame.cur, tile_pitch, features + offset, full_pitch, tile_pitch, size.h,
                                 cudaMemcpyDeviceToDevice, c.stream));
  }
  frame.stages(w.stages, Direction::up);
  frame.head(w.head_norm, w.conv_head);
  if (c.is_measuring()) return;

  const int top = dst.feather.ov_top / 2, left = dst.feather.ov_left / 2;
  dst.tile_h -= top + dst.feather.ov_bottom / 2;
  dst.tile_w -= left + dst.feather.ov_right / 2;
  dst.feather.y0 += top;
  dst.feather.x0 += left;
  const auto offset = (std::size_t(top) * frame.size.w + left) * dst.channels;
  ops::scatter_chw(frame.cur + offset, frame.size.w, dst.channels, rgb, nullptr, dst, c.stream);
}

ops::ChwTile chw_tile(const TileGrid& grid, Extent full, int iy, int ix, int channels, int divisor) {
  return {full.h / divisor, full.w / divisor, grid.tile_h / divisor, grid.tile_w / divisor, channels,
          feather_for_tile(grid, iy, ix, divisor)};
}

TileGrid tile_grid(const nn::Ctx& c, const float* input, float* output, Extent full, int tile_px, int overlap_px) {
  TELA_CHECK(full.h > 0 && full.w > 0 && full.h % k_ratio == 0 && full.w % k_ratio == 0 &&
               full.h <= std::numeric_limits<int>::max() / full.w,
           "ImageVae: expected positive size aligned to spatial ratio");
  TELA_CHECK(tile_px >= 0 && tile_px % k_ratio == 0, "ImageVae: invalid tile size");
  TELA_CHECK(c.is_measuring() || (input != nullptr && output != nullptr && input != output), "ImageVae: invalid I/O");
  return build_tile_grid(full.h, full.w, tile_px > 0 ? tile_px : std::max(full.h, full.w), overlap_px, k_ratio);
}

void encode_tiles(nn::Ctx& c, const EncoderWeights& w, const float* input, float* output, Extent full, int tile_px) {
  const auto grid = tile_grid(c, input, output, full, tile_px, k_encode_overlap_px);
  const int z_dim = w.conv1.c_out / 2;
  const Extent dst{full.h / k_ratio, full.w / k_ratio};
  const auto dst_elems = std::size_t(dst.rows()) * z_dim;
  auto outer = c.scope();
  auto weights = grid.tiled ? c.alloc<float>(dst.h, dst.w) : nn::Tensor<float>{};
  if (grid.tiled && !c.is_measuring()) {
    CUDA_CHECK(cudaMemsetAsync(output, 0, dst_elems * sizeof(float), c.stream));
    CUDA_CHECK(cudaMemsetAsync(weights.data, 0, weights.bytes(), c.stream));
  }
  for (int iy = 0; iy < grid.ny; ++iy) {
    for (int ix = 0; ix < grid.nx; ++ix) {
      const auto rgb = chw_tile(grid, full, iy, ix, w.conv_in.c_in, 1);
      const auto latent = chw_tile(grid, full, iy, ix, z_dim, k_ratio);
      auto tile_scope = c.scope();
      encode_tile(c, w, {input, output, weights.data, rgb, latent});
      if (c.is_measuring()) return;
    }
  }
  if (grid.tiled) ops::normalize_feathered(output, weights.data, 1, z_dim, dst.h, dst.w, c.stream);
}

void decode_tiles(nn::Ctx& c, const DecoderWeights& w, const float* input, float* output, Extent full, int tile_px) {
  TELA_CHECK(tile_px == 0 || tile_px > 2 * k_decode_halo_px, "ImageVae: decode tile must exceed convolution overlap");
  const auto grid = tile_grid(c, input, output, full, tile_px, 2 * k_decode_halo_px);
  const Extent latent{full.h / k_ratio, full.w / k_ratio};
  auto scope = c.scope();
  auto features = c.alloc<__nv_bfloat16>(latent.rows(), w.conv_in.c_out);
  decode_middle(c, w, input, latent, features.data);
  for (int iy = 0; iy < grid.ny; ++iy) {
    for (int ix = 0; ix < grid.nx; ++ix) {
      auto tile_scope = c.scope();
      decode_tile(c, w, features.data, output, chw_tile(grid, full, iy, ix, w.conv_in.c_out, k_ratio),
                  chw_tile(grid, full, iy, ix, w.conv_head.c_out, 1));
      if (c.is_measuring()) return;
    }
  }
  ops::finish_rgb(output, std::size_t(full.rows()) * w.conv_head.c_out, c.stream);
}

Extent pixel_extent(int lat_h, int lat_w) {
  constexpr int limit = std::numeric_limits<int>::max() / k_ratio;
  TELA_CHECK(lat_h > 0 && lat_h <= limit && lat_w > 0 && lat_w <= limit, "ImageVae: invalid latent size");
  return {lat_h * k_ratio, lat_w * k_ratio};
}

}

struct ImageVae::Impl {
  Config cfg;
  int device = -1;
  Heap heap;
  EncoderWeights encoder;
  DecoderWeights decoder;
};

ImageVae::ImageVae(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
ImageVae::~ImageVae() noexcept = default;

std::unique_ptr<ImageVae> ImageVae::load(const std::filesystem::path& path, cudaStream_t stream) {
  const Safetensors st(path);
  const Config cfg = Config::load(st);
  auto impl = std::make_unique<Impl>();
  CUDA_CHECK(cudaGetDevice(&impl->device));
  impl->cfg = cfg;
  load_image_weights(st, cfg, impl->heap, impl->encoder, impl->decoder, stream);
  return std::unique_ptr<ImageVae>(new ImageVae(std::move(impl)));
}

const Config& ImageVae::config() const noexcept { return impl_->cfg; }

std::size_t ImageVae::parking_bytes() const noexcept { return impl_->heap.mapped(); }

void ImageVae::park(cudaStream_t stream) {
  gpu::DeviceGuard guard(impl_->device);
  impl_->heap.park(stream, HostPin::unpinned, HostBacking::ram);
}

void ImageVae::restore(cudaStream_t stream) {
  gpu::DeviceGuard guard(impl_->device);
  impl_->heap.restore(stream);
}

std::size_t ImageVae::encode_scratch_bytes(int height, int width, int tile_px) const {
  auto c = nn::Ctx::measure();
  encode(c, nullptr, height, width, nullptr, tile_px);
  return c.total_bytes();
}

std::size_t ImageVae::decode_scratch_bytes(int lat_h, int lat_w, int tile_px) const {
  auto c = nn::Ctx::measure();
  decode(c, nullptr, lat_h, lat_w, nullptr, tile_px);
  return c.total_bytes();
}

void ImageVae::encode(nn::Ctx& c, const float* rgb_chw, int height, int width, float* raw_latent_chw, int tile_px) const {
  gpu::DeviceGuard guard(impl_->device);
  encode_tiles(c, impl_->encoder, rgb_chw, raw_latent_chw, {height, width}, tile_px);
}

void ImageVae::decode(nn::Ctx& c, const float* raw_latent_chw, int lat_h, int lat_w, float* rgb_chw, int tile_px) const {
  gpu::DeviceGuard guard(impl_->device);
  decode_tiles(c, impl_->decoder, raw_latent_chw, rgb_chw, pixel_extent(lat_h, lat_w), tile_px);
}

}
