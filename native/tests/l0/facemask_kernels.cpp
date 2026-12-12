#include "models/facemask/network.h"
#include "test_gpu_utils.h"

#include <array>
#include <cstdint>

namespace {

namespace fm = tela::models::facemask;

void softmax_agrees(int keys) {
  constexpr int rows = 3;
  std::vector<float> logits(rows * keys);
  for (int i = 0; i < rows * keys; ++i) logits[i] = float(i / keys - 1) * 1200.f + float((i * 23) % 97 - 48) * .25f;
  test_gpu::DeviceBuf<float> scores(logits);
  fm::softmax(scores.ptr, rows, keys, nullptr);
  const auto got = scores.download();
  for (int r = 0; r < rows; ++r) {
    const auto begin = logits.begin() + r * keys;
    const double peak = *std::max_element(begin, begin + keys);
    double sum = 0.;
    for (int i = 0; i < keys; ++i) sum += std::exp(double(begin[i]) - peak);
    for (int i = 0; i < keys; ++i) {
      const double expected = std::exp(double(begin[i]) - peak) / sum;
      check::require(std::abs(got[r * keys + i] - expected) < 2e-7, "face attention softmax vs FP64 oracle");
    }
  }
}

void spatial() {
  const test_gpu::DeviceBuf<float> input(std::vector<float>{1, 2, 3, 4}), bias(std::vector<float>{10});
  test_gpu::DeviceBuf<float> shuffled(4), gathered(9);
  fm::shuffle2({input.ptr, {1, 1}, 4}, {shuffled.ptr, {2, 2}, 1}, bias.ptr, nullptr);
  fm::gather({shuffled.ptr, {2, 2}, 1}, {gathered.ptr, {1, 1}, 9}, 3, 1, 1, 3, nullptr);
  check::require(gathered.download() == std::vector<float>{11, 12, 0, 13, 14, 0, 0, 0, 0},
                 "face convolution gathers the bottom-right patch after pixel shuffle");
  const test_gpu::DeviceBuf<float> logits(std::vector<float>{3, 0, 0, 3});
  test_gpu::DeviceBuf<std::uint8_t> labels(3);
  fm::argmax({logits.ptr, {1, 2}, 2}, {1, 3}, labels.ptr, nullptr);
  check::require(labels.download() == std::vector<std::uint8_t>{0, 0, 1}, "face labels interpolate before argmax");
}

void weight_alignment() {
  const check::ScratchDir scratch("facemask-weights");
  const auto path = scratch.dir / "packed.safetensors";
  const float first = 123.f;
  const std::array second{4.f, 5.f};
  const std::pair<std::string, tela::TensorView> tensors[]{
      {"first", {tela::Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&first), sizeof(first)}},
      {"second", {tela::Dtype::f32, {2}, reinterpret_cast<const std::byte*>(second.data()), sizeof(second)}},
  };
  tela::write_safetensors(path, tensors);
  fm::Weights weights(path);
  weights.upload(nullptr);
  for (const auto& [name, tensor] : tensors) {
    const auto* device = weights.device(weights.at(name));
    const auto size = tensor.bytes / sizeof(float);
    const auto* data = reinterpret_cast<const float*>(tensor.data);
    check::require(reinterpret_cast<std::uintptr_t>(device) % 256 == 0, "packed F32 weight is GPU-aligned");
    check::require(test_gpu::download_vec<float>(device, size) == std::vector<float>(data, data + size),
                   "alignment preserves the tensor payload");
  }
}

}

int main() {
  return test_gpu::run("Face mask CUDA primitives", [] {
    for (int keys : {1, 31, 33, 127, 129, 257}) softmax_agrees(keys);
    spatial();
    weight_alignment();
  });
}
