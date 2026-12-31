#pragma once
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace edge_ai::preprocess {
struct AffineMatrix {
  float v[6]; // [inv_scale_x, 0, inv_trans_x, 0, inv_scale_y, inv_trans_y]

  __host__ __device__ void compute_letterbox(int src_w, int src_h, int dst_w,
                                             int dst_h) {
    float scale = fminf(static_cast<float>(dst_w) / src_w,
                        static_cast<float>(dst_h) / src_h);
    float ox = (dst_w - scale * src_w) * 0.5f;
    float oy = (dst_h - scale * src_h) * 0.5f;

    v[0] = 1.0f / scale;
    v[1] = 0.0f;
    v[2] = -ox / scale;
    v[3] = 0.0f;
    v[4] = 1.0f / scale;
    v[5] = -oy / scale;
  }
};

struct NormParams {
  float scale{1.0f / 255.0f};
  float mean[3]{0.0f, 0.0f, 0.0f};
  float std[3]{1.0f, 1.0f, 1.0f};
  float pad_value{114.0f / 255.0f};
};

void launch_fused_preprocess_kernel(const uint8_t *src_bgr, int src_w,
                                    int src_h, float *dst_chw, int dst_w,
                                    int dst_h, const AffineMatrix &matrix,
                                    const NormParams &norm,
                                    cudaStream_t stream);

void launch_fused_preprocess_nv12_kernel(
    const uint8_t *src_y, const uint8_t *src_uv, int src_w, int src_h,
    int y_pitch, int uv_pich, float *dst_chw, int dst_w, int dst_h,
    const AffineMatrix &matrix, const NormParams &norm, cudaStream_t stream);

} // namespace edge_ai::preprocess