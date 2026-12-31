#include "preprocess/cuda_preprocess.cuh"

namespace edge_ai::preprocess {
    __global__ void fused_preprocess_kernel(
        const uint8_t* __restrict__ src_bgr, int src_w, int src_h,
        float* __restrict__ dst_chw, int dst_w, int dst_h,
        AffineMatrix matrix, NormParams norm
    ) {
        int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
        int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

        if (dst_x >= dst_w || dst_y >= dst_h) return;
        
        // Inverse Map & Default Gray Padding
        // OpenCV cv2.resize samples pixel centers (+0.5 in destination space, -0.5 in source space)
        float src_x = matrix.v[0] * (dst_x + 0.5f) + matrix.v[1] * (dst_y + 0.5f) + matrix.v[2] - 0.5f;
        float src_y = matrix.v[3] * (dst_x + 0.5f) + matrix.v[4] * (dst_y + 0.5f) + matrix.v[5] - 0.5f;

        float r_val = norm.pad_value;
        float g_val = norm.pad_value;
        float b_val = norm.pad_value;

        // bilinear interpolation + normalize 
        if (src_x >= -0.5f && src_x < src_w - 0.5f && src_y >= -0.5f && src_y < src_h -0.5f) {
            float cx = fminf(fmaxf(src_x, 0.0f), static_cast<float>(src_w - 1));
            float cy = fminf(fmaxf(src_y, 0.0f), static_cast<float>(src_h - 1));
            int x_low = __float2int_rd(cx);
            int y_low = __float2int_rd(cy);
            int x_high = min(x_low + 1, src_w -1);
            int y_high = min(y_low + 1, src_h -1);

            float wx_high = cx - x_low, wx_low = 1.0f - wx_high;
            float wy_high = cy - y_low, wy_low = 1.0f - wy_high;

            const uint8_t* p00 = src_bgr + (y_low  * src_w + x_low)  * 3;
            const uint8_t* p01 = src_bgr + (y_low  * src_w + x_high) * 3;
            const uint8_t* p10 = src_bgr + (y_high * src_w + x_low)  * 3;
            const uint8_t* p11 = src_bgr + (y_high * src_w + x_high) * 3;

            float b_raw = wy_low * (wx_low * p00[0] + wx_high * p01[0]) + wy_high * (wx_low * p10[0] + wx_high * p11[0]);
            float g_raw = wy_low * (wx_low * p00[1] + wx_high * p01[1]) + wy_high * (wx_low * p10[1] + wx_high * p11[1]);
            float r_raw = wy_low * (wx_low * p00[2] + wx_high * p01[2]) + wy_high * (wx_low * p10[2] + wx_high * p11[2]);

            b_val = (b_raw * norm.scale - norm.mean[0]) / norm.std[0];
            g_val = (g_raw * norm.scale - norm.mean[1]) / norm.std[1];
            r_val = (r_raw * norm.scale - norm.mean[2]) / norm.std[2];

        }

            int spatial = dst_w * dst_h;
            int offset  = dst_y * dst_w + dst_x;
            
            dst_chw[0 * spatial + offset] = r_val; // R plane
            dst_chw[1 * spatial + offset] = g_val; // G plane
            dst_chw[2 * spatial + offset] = b_val; // B plane
    }

void launch_fused_preprocess_kernel(
    const uint8_t* src_bgr, int src_w, int src_h,
    float* dst_chw, int dst_w, int dst_h,
    const AffineMatrix& matrix, const NormParams& norm,
    cudaStream_t stream) {
        dim3 block_dim(32,32);
        dim3 grid_dim((dst_w + 31) / 32, (dst_h + 31) / 32);
        fused_preprocess_kernel<<<grid_dim,block_dim,0,stream>>>(
            src_bgr,src_w,src_h,dst_chw,dst_w,dst_h,matrix,norm
        );
    }
    
}