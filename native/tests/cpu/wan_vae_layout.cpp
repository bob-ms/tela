#include "check.h"
#include "core/safetensors.h"
#include "models/wan_vae/wan_vae.h"

#include <array>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace tela;
using namespace tela::wan_vae;
namespace fs = std::filesystem;

namespace {

struct DecoderHeader {
  std::array<float, 64> zeros{};
  std::vector<std::pair<std::string, TensorView>> tensors;

  void add(std::string key, std::vector<std::int64_t> shape) {
    std::size_t count = 1;
    for (auto dim : shape) count *= std::size_t(dim);
    check::require(count <= zeros.size(), "fixture tensor too large");
    tensors.emplace_back(std::move(key), TensorView{Dtype::f32, std::move(shape),
        std::as_bytes(std::span(zeros)).data(), count * sizeof(float)});
  }

  void decoder(int z) {
    add("conv2.weight", {z, 1, 1, 1, 1});
    add("decoder.conv1.weight", {4, z, 1, 1, 1});
    add("decoder.head.0.gamma", {1, 1, 1, 1});
  }
};

void flat_decoder() {
  const auto path = check::scratch("wan_vae_layout_flat.safetensors");
  DecoderHeader header;
  header.decoder(16);
  header.add("decoder.upsamples.0.residual.0.gamma", {4, 1, 1, 1});
  write_safetensors(path, header.tensors);
  const auto cfg = Config::load(Safetensors(path));
  fs::remove(path);
  check::require(cfg.has_decoder && cfg.z_dim == 16, "expected the flat 16-channel layout");
}

void unsupported_decoder() {
  const auto path = check::scratch("wan_vae_layout_unknown.safetensors");
  DecoderHeader header;
  header.decoder(8);
  header.add("decoder.upsamples.0.upsamples.0.residual.0.gamma", {4, 1, 1, 1});
  header.add("decoder.upsamples.0.upsamples.0.residual.2.weight", {4, 4, 1, 1, 1});
  header.add("decoder.upsamples.1.upsamples.0.residual.2.weight", {4, 4, 1, 1, 1});
  header.add("decoder.upsamples.2.upsamples.0.residual.2.weight", {2, 4, 1, 1, 1});
  header.add("decoder.upsamples.3.upsamples.0.residual.2.weight", {1, 2, 1, 1, 1});
  write_safetensors(path, header.tensors);
  try {
    (void)Config::load(Safetensors(path));
  } catch (const std::runtime_error& err) {
    fs::remove(path);
    check::require(std::string_view(err.what()).find("z_dim") != std::string_view::npos,
                   "expected an explicit unsupported z_dim error");
    return;
  }
  fs::remove(path);
  throw std::runtime_error("unsupported z_dim was accepted");
}

}

int main() {
  const int flat = check::run("flat Wan decoder", flat_decoder);
  const int unsupported = check::run("unsupported Wan z_dim", unsupported_decoder);
  return flat != 0 || unsupported != 0;
}
