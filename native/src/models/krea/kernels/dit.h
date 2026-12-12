#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <vector_types.h>

#include <span>
#include <vector>

namespace tela::models::krea::kernels {

std::vector<float2> rope_axes(int patch_rows, int patch_cols, bool reference = false);
std::vector<float2> positioned_rope(std::span<const float> positions);
void rope(float2* table, const float2* axes, int text_rows, int patch_rows, int patch_cols, cudaStream_t stream,
          bool reference = false);
void timestep(const float* time, __nv_bfloat16* out, int count, cudaStream_t stream);
void patchify(const __nv_bfloat16* image, __nv_bfloat16* tokens, int height, int width, cudaStream_t stream);
void unpatchify(const __nv_bfloat16* tokens, __nv_bfloat16* image, int height, int width, cudaStream_t stream);
void project_text(const __nv_bfloat16* taps, const __nv_bfloat16* weight, __nv_bfloat16* out,
                  int rows, cudaStream_t stream);
void affine(__nv_bfloat16* normalized, const __nv_bfloat16* scale, const __nv_bfloat16* shift,
            int rows, int cols, cudaStream_t stream);
void gated_residual(__nv_bfloat16* residual, const __nv_bfloat16* update, const __nv_bfloat16* gate,
               int rows, int cols, cudaStream_t stream);
void swiglu(__nv_bfloat16* gate, const __nv_bfloat16* up, int rows, int cols, cudaStream_t stream);

}
