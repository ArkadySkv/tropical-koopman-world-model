#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__device__ __forceinline__ float warp_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__global__ void tropical_rank_r_rollout_fp16_kernel(
    const at::Half* __restrict__ z_init,
    const at::Half* __restrict__ U_trop,
    const at::Half* __restrict__ V_trop,
    const at::Half* __restrict__ bias,
    at::Half* __restrict__ z_traj_out,
    int B, int D, int R, int H,
    float freeze_thresh
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B || d >= D) return;

    int warp_id = d >> 5;
    int lane_id = d & 31;
    int num_warps = D >> 5;

    extern __shared__ float smem[];
    float* s_U = smem;
    float* s_V = smem + D * R;
    float* s_warp = smem + 2 * D * R;
    float* s_mid = s_warp + num_warps * R;
    __shared__ int s_frozen;

    for (int r = 0; r < R; ++r) {
        s_U[d * R + r] = __half2float(*reinterpret_cast<const __half*>(&U_trop[d * R + r]));
        s_V[r * D + d] = __half2float(*reinterpret_cast<const __half*>(&V_trop[r * D + d]));
    }
    if (d == 0) s_frozen = 0;
    __syncthreads();

    float z = __half2float(*reinterpret_cast<const __half*>(&z_init[b * D + d]));
    float z_anchor = z;
    float b_val = __half2float(*reinterpret_cast<const __half*>(&bias[d]));

    for (int step = 0; step < H; ++step) {
        if (!s_frozen) {
            for (int r = 0; r < R; ++r) {
                float w_max = warp_max(z + s_U[d * R + r]);
                if (lane_id == 0) s_warp[warp_id * R + r] = w_max;
            }
            __syncthreads();

            if (d < R) {
                float m_val = -1e20f;
                for (int w = 0; w < num_warps; ++w) {
                    m_val = fmaxf(m_val, s_warp[w * R + d]);
                }
                s_mid[d] = m_val;
            }
            __syncthreads();

            float z_trop = -1e20f;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                z_trop = fmaxf(z_trop, s_mid[r] + s_V[r * D + d]);
            }
            z = z + 0.25f * tanhf(z_trop + b_val - z);
        }

        __half z_h = __float2half(z);
        z_traj_out[(b * H + step) * D + d] = *reinterpret_cast<at::Half*>(&z_h);

        if (step == 4) {
            float drift = warp_max(fabsf(z - z_anchor));
            if (lane_id == 0) s_warp[warp_id] = drift;
            __syncthreads();
            if (d == 0) {
                float max_drift = 0.0f;
                for (int w = 0; w < num_warps; ++w) max_drift = fmaxf(max_drift, s_warp[w]);
                if (max_drift < freeze_thresh) s_frozen = 1;
            }
        }
        __syncthreads();
    }
}

torch::Tensor tropical_rollout_fp16_cuda(
    torch::Tensor z_init,
    torch::Tensor U_trop,
    torch::Tensor V_trop,
    torch::Tensor bias,
    int horizon,
    float freeze_thresh
) {
    int B = z_init.size(0);
    int D = z_init.size(1);
    int R = U_trop.size(1);
    int num_warps = D >> 5;
    auto z_out = torch::empty({B, horizon, D}, z_init.options());
    size_t smem_bytes = (2 * D * R + num_warps * R + R) * sizeof(float);

    tropical_rank_r_rollout_fp16_kernel<<<B, D, smem_bytes>>>(
        z_init.data_ptr<at::Half>(),
        U_trop.data_ptr<at::Half>(),
        V_trop.data_ptr<at::Half>(),
        bias.data_ptr<at::Half>(),
        z_out.data_ptr<at::Half>(),
        B, D, R, horizon, freeze_thresh
    );
    return z_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tropical_rollout_fp16_cuda", &tropical_rollout_fp16_cuda, "Warp-Reduced FP16 Tropical Rollout with Early-Exit");
}
