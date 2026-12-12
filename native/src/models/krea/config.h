#pragma once

namespace tela::models::krea {

struct Config {
  static constexpr int width = 6144;
  static constexpr int q_heads = 48;
  static constexpr int kv_heads = 12;
  static constexpr int head_dim = 128;
  static constexpr int blocks = 28;
  static constexpr int patch = 2;
  static constexpr int latent_channels = 16;
  static constexpr int text_layers = 12;
  static constexpr int scene_steps = 9;
  static constexpr int steps_max = 100;
  static constexpr int regional_steps = 12;
  static constexpr int regional_width = 2048;
  static constexpr int regional_height = 1152;
  static constexpr int grounding_px = 1024;
  static constexpr int forward_chunk_rows = 1024;
  static constexpr float identity_strength = .68f;
  static constexpr int scene_width = 1632;
  static constexpr int scene_height = 1264;
  static constexpr int text_width = 2560;
  static constexpr int swiglu_width = 16384;
  static constexpr int text_swiglu_width = 6912;
  static constexpr int text_heads = text_width / head_dim;
  static constexpr int text_blocks = 2;
  static constexpr int timestep_dim = 256;
  static constexpr int patch_dim = latent_channels * patch * patch;
  static constexpr int rope_axis_time = 32;
  static constexpr int rope_axis_row = 48;
  static constexpr int rope_axis_col = 48;
  static constexpr double rope_theta = 1000.;
  static constexpr float norm_eps = 1e-5f;
  static_assert(rope_axis_time + rope_axis_row + rope_axis_col == head_dim);
  static_assert(width == q_heads * head_dim);
};

}
