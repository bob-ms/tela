#include "models/facemask/network.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"

#include <algorithm>
#include <numeric>
#include <string>

namespace tela::models::facemask {
namespace {

constexpr int k_max_channels = 4096;
constexpr int k_tile_rows = 16384;
constexpr auto k_max_weights_bytes = std::size_t{512} << 20;
constexpr std::size_t k_cublas_align = 256;

struct Affine {
  const TensorView& weight;
  const TensorView* bias;
  int inputs, outputs;
};

Affine affine(const Weights& weights, std::string_view name, int rank, int inputs) {
  const auto& weight = weights.at(std::string(name) + ".weight");
  TELA_CHECK(weight.dtype == Dtype::f32 && int(weight.shape.size()) == rank && weight.shape[1] == inputs &&
               weight.shape[0] > 0 && weight.shape[0] <= k_max_channels,
           "Invalid face mask layer " + std::string(name));
  const int outputs = int(weight.shape[0]);
  const auto bias_name = std::string(name) + ".bias";
  const auto* b = weights.has(bias_name) ? &weights.at(bias_name) : nullptr;
  TELA_CHECK(!b || (b->dtype == Dtype::f32 && b->shape.size() == 1 && b->shape[0] == outputs),
           "Invalid face mask bias " + bias_name);
  return {weight, b, inputs, outputs};
}

void project(const Network& network, const Affine& layer, Map columns, Map out, int offset) {
  const auto* w = network.weights.device(layer.weight);
  auto* y = out.data + std::size_t(offset) * out.channels;
  linear::sgemm_rm(false, true, columns.rows(), out.channels, columns.channels, 1.f,
                   columns.data, columns.channels, w, columns.channels, 0.f, y, out.channels,
                   false, network.blas.data, network.blas.bytes, network.ctx.stream);
}

}

Weights::Weights(const std::filesystem::path& path) : file_(path) {
  TELA_CHECK(file_.shard_count() == 1 && file_.mapped().size() <= k_max_weights_bytes,
           "Face mask weights must be one safetensors file of at most 512 MiB");
  offsets_.reserve(file_.names().size());
  for (const auto& name : file_.names()) {
    const auto& tensor = file_.at(name);
    TELA_CHECK(tensor.dtype == Dtype::f32 && tensor.bytes > 0, "Face mask weights must contain nonempty F32 tensors");
    const auto offset = round_up(bytes_, k_cublas_align);
    TELA_CHECK(offset <= k_max_weights_bytes && tensor.bytes <= k_max_weights_bytes - offset,
             "Aligned face mask weights exceed 512 MiB");
    offsets_.emplace(&tensor, offset);
    bytes_ = offset + tensor.bytes;
  }
}

void Weights::upload(cudaStream_t stream) {
  device_.resize(bytes_);
  for (const auto& [tensor, offset] : offsets_)
    CUDA_CHECK(cudaMemcpyAsync(device_.at(offset), tensor->data, tensor->bytes, cudaMemcpyHostToDevice, stream));
}

const float* Weights::device(const TensorView& tensor) const {
  const auto offset = offsets_.at(&tensor);
  return static_cast<const float*>(static_cast<const void*>(device_.at(offset)));
}

Map Network::make(media::ImageSize size, int channels) const {
  TELA_CHECK(size.h > 0 && size.w > 0 && size.h <= 1024 && size.w <= 1024 && channels > 0,
           "Invalid face mask feature shape");
  return {ctx.alloc<float>(size.h * size.w, channels).data, size, channels};
}

Map Network::linear(Map input, std::string_view name) const {
  const auto layer = affine(weights, name, 2, input.channels);
  const auto out = make(input.size, layer.outputs);
  if (!ctx.is_measuring()) {
    project(*this, layer, input, out, 0);
    if (layer.bias) bias(out, weights.device(*layer.bias), ctx.stream);
  }
  return out;
}

Map Network::conv(Map input, std::string_view name, int stride, int pad) const {
  const auto layer = affine(weights, name, 4, input.channels);
  const auto& shape = layer.weight.shape;
  TELA_CHECK(shape[2] == shape[3] && shape[2] > 0 && shape[2] <= 8, "Invalid face mask convolution kernel");
  const int k = int(shape[2]);
  const auto out = make({(input.size.h + 2 * pad - k) / stride + 1, (input.size.w + 2 * pad - k) / stride + 1},
                        layer.outputs);
  auto scope = ctx.scope();
  if (k == 1 && stride == 1 && pad == 0) {
    if (!ctx.is_measuring()) project(*this, layer, input, out, 0);
  } else {
    const int rows_tile = std::min(k_tile_rows, out.rows());
    const int columns = k * k * input.channels;
    const auto scratch = ctx.alloc<float>(rows_tile, columns);
    if (!ctx.is_measuring()) {
      for (int start = 0; start < out.rows(); start += rows_tile) {
        const Map tile{scratch.data, {1, std::min(rows_tile, out.rows() - start)}, columns};
        gather(input, tile, k, stride, pad, start, ctx.stream);
        project(*this, layer, tile, out, start);
      }
    }
  }
  if (!ctx.is_measuring() && layer.bias) bias(out, weights.device(*layer.bias), ctx.stream);
  return out;
}

Map Network::depthwise(Map input, std::string_view name) const {
  const auto layer = affine(weights, name, 4, 1);
  TELA_CHECK(layer.outputs == input.channels && layer.weight.shape[2] == 3 && layer.weight.shape[3] == 3 && layer.bias,
           "Invalid face mask depthwise convolution");
  const auto out = make(input.size, input.channels);
  if (!ctx.is_measuring())
    facemask::depthwise(input, out, weights.device(layer.weight), weights.device(*layer.bias), ctx.stream);
  return out;
}

Map Network::norm(Map input, std::string_view name, float epsilon) const {
  auto vector = [&](const char* suffix) -> const TensorView& {
    const auto& tensor = weights.at(std::string(name) + suffix);
    TELA_CHECK(tensor.shape.size() == 1 && tensor.shape[0] == input.channels && tensor.dtype == Dtype::f32,
             "Invalid face mask layer norm " + std::string(name));
    return tensor;
  };
  const auto& scale = vector(".weight");
  const auto& shift = vector(".bias");
  const auto out = make(input.size, input.channels);
  if (!ctx.is_measuring())
    norm::layer_norm(input.data, weights.device(scale), weights.device(shift), input.rows(), input.channels, epsilon,
                     out.data, ctx.stream);
  return out;
}

Map Network::concat(std::span<const Map> maps) const {
  TELA_CHECK(!maps.empty(), "Face mask feature concatenation has no inputs");
  const auto shape = maps.front().size;
  const int channels = std::accumulate(maps.begin(), maps.end(), 0,
      [&](int sum, Map part) {
        TELA_CHECK(part.size == shape, "Mismatched face mask feature image shapes");
        return sum + part.channels;
      });
  const auto out = make(shape, channels);
  if (!ctx.is_measuring()) {
    int start = 0;
    for (const auto part : maps) {
      copy_channels(out, part, start, 0, part.channels, ctx.stream);
      start += part.channels;
    }
  }
  return out;
}

}
