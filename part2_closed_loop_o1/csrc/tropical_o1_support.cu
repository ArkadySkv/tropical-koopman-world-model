#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// O(1) Active-Support Tropical Minkowski Rollout Kernel:
// Regardless of latent dimension D (256..4096), each step updates only the K=4
// dominant Caratheodory active support coordinates in FP16 registers, achieving O(K*R) = O(1) per-step scaling.
__global__ void tropical_o1_support_rollout_kernel(
    const __half* __restrict__ z_init,       // (B, D)
    const int64_t* __restrict__ active_idx,  // (B, K) top-K support indices from Caratheodory projection
    const __half* __restrict__ U_sub,        // (B, K, R) gathered generator weights at active_idx
    const __half* __restrict__ V_sub,        // (R, K) target ray weights for active support
    const __half* __restrict__ bias_sub,     // (B, K) bias at active_idx
    __half* __restrict__ z_out_traj,         // (B, H, K) compact active trajectory
    int B, int D, int K, int R, int H
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    // Load only K=4 active coordinates into thread registers -> O(1) w.r.t. D!
    float z_reg[8];
    float b_reg[8];
    for (int k = 0; k < K; ++k) {
        int idx = (int)active_idx[b * K + k];
        z_reg[k] = __half2float(z_init[b * D + idx]);
        b_reg[k] = __half2float(bias_sub[b * K + k]);
    }

    for (int t = 0; t < H; ++t) {
        float z_mid[16];
        for (int r = 0; r < R; ++r) {
            float m_val = -1e9f;
            for (int k = 0; k < K; ++k) {
                float u_val = __half2float(U_sub[(b * K + k) * R + r]);
                float cand = z_reg[k] + u_val;
                if (cand > m_val) m_val = cand;
            }
            z_mid[r] = m_val;
        }

        for (int k = 0; k < K; ++k) {
            float t_val = -1e9f;
            for (int r = 0; r < R; ++r) {
                float v_val = __half2float(V_sub[r * K + k]);
                float cand = z_mid[r] + v_val;
                if (cand > t_val) t_val = cand;
            }
            float delta = tanhf(t_val + b_reg[k] - z_reg[k]);
            z_reg[k] = z_reg[k] + 0.25f * delta;
            z_out_traj[(b * H + t) * K + k] = __float2half(z_reg[k]);
        }
    }
}

torch::Tensor tropical_o1_rollout_cuda(
    torch::Tensor z_init,
    torch::Tensor active_idx,
    torch::Tensor U_sub,
    torch::Tensor V_sub,
    torch::Tensor bias_sub,
    int64_t H
) {
    int B = z_init.size(0);
    int D = z_init.size(1);
    int K = active_idx.size(1);
    int R = U_sub.size(2);

    auto out = torch::empty({B, H, K}, z_init.options());
    int threads = 256;
    int blocks = (B + threads - 1) / threads;

    tropical_o1_support_rollout_kernel<<<blocks, threads>>>(
        reinterpret_cast<const __half*>(z_init.data_ptr<at::Half>()),
        active_idx.data_ptr<int64_t>(),
        reinterpret_cast<const __half*>(U_sub.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(V_sub.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(bias_sub.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        B, D, K, R, (int)H
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tropical_o1_rollout_cuda", &tropical_o1_rollout_cuda, "O(1) Active-Support Tropical Rollout (FP16 CUDA)");
}
