#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "models/common/image_resize.h"
#include "nn/ctx.h"

#include <filesystem>
#include <span>
#include <string_view>
#include <unordered_map>

namespace tela::models::facemask {

struct Map {
  float* data;
  media::ImageSize size;
  int channels;

  int rows() const { return size.h * size.w; }
  std::size_t elements() const { return std::size_t(rows()) * channels; }
};

class Weights {
 public:
  explicit Weights(const std::filesystem::path& path);
  void upload(cudaStream_t stream);
  const float* device(const TensorView& tensor) const;
  const TensorView& at(std::string_view name) const { return file_.at(name); }
  bool has(std::string_view name) const { return file_.has(name); }
  const auto& metadata() const { return file_.metadata(); }
  std::size_t bytes() const { return bytes_; }

 private:
  Safetensors file_;
  Arena device_;
  std::unordered_map<const TensorView*, std::size_t> offsets_;
  std::size_t bytes_ = 0;
};

struct Network {
  nn::Ctx& ctx;
  const Weights& weights;
  nn::Workspace blas;

  Map make(media::ImageSize size, int channels) const;
  Map linear(Map input, std::string_view name) const;
  Map conv(Map input, std::string_view name, int stride = 1, int pad = 0) const;
  Map depthwise(Map input, std::string_view name) const;
  Map norm(Map input, std::string_view name, float epsilon) const;
  Map concat(std::span<const Map> maps) const;
};

void gather(Map src, Map columns, int kernel, int stride, int pad, int offset, cudaStream_t stream);
void depthwise(Map src, Map dst, const float* weight, const float* bias, cudaStream_t stream);
void bias(Map src, const float* weights, cudaStream_t stream);
void add(Map dst, Map src, cudaStream_t stream);
void relu(Map map, cudaStream_t stream);
void copy_channels(Map dst, Map src, int dst_channel, int src_channel, int channels, cudaStream_t stream);
void bilinear(Map src, Map dst, cudaStream_t stream);
void nearest(Map src, Map dst, cudaStream_t stream);
void pool(Map src, Map dst, cudaStream_t stream);
void shuffle2(Map src, Map dst, const float* bias, cudaStream_t stream);
void softmax(float* scores, int rows, int key_rows, cudaStream_t stream);
void argmax(Map src, media::ImageSize dst, std::uint8_t* labels, cudaStream_t stream);

}
