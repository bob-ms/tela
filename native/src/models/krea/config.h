#pragma once

namespace h3::models::krea {

struct Config {
  static constexpr int width = 6144;
  static constexpr int q_heads = 48;
  static constexpr int kv_heads = 12;
  static constexpr int head_dim = 128;
  static constexpr int blocks = 28;
  static constexpr int patch = 2;
  static constexpr int latent_channels = 16;
  static constexpr int text_layers = 12;
  static constexpr int text_width = 2560;
  static constexpr int swiglu_width = 16384;
  static_assert(width == q_heads * head_dim);
};

}
