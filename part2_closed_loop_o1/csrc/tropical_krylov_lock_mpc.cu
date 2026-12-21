#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

// Closed-Loop O(1) Tropical MPC + Full Ackermann Bicycle Model (Kong et al., IV 2015, Eq. 1a-1e)
// + Krylov Convoy Inertial Lock & Warm-Start State Continuation
static constexpr int MAX_K = 8;
static constexpr int MAX_R = 16;

__device__ __forceinline__ float point_to_lanes_dist(float px, float py, const float* __restrict__ lanes, int b) {
    float best_dist2 = 1e8f;
    for (int l = 0; l < 16; ++l) {
        for (int s = 0; s < 7; ++s) {
            int p0_idx = ((b * 16 + l) * 8 + s) * 2;
            int p1_idx = ((b * 16 + l) * 8 + (s + 1)) * 2;
            float ax = lanes[p0_idx + 0], ay = lanes[p0_idx + 1];
            float bx = lanes[p1_idx + 0], by = lanes[p1_idx + 1];
            float sx = bx - ax, sy = by - ay;
            float len2 = sx * sx + sy * sy;
            if (len2 < 0.04f) continue;
            float proj = ((px - ax) * sx + (py - ay) * sy) / len2;
            proj = fmaxf(0.0f, fminf(1.0f, proj));
            float cx = ax + proj * sx;
            float cy = ay + proj * sy;
            float d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
            if (d2 < best_dist2) best_dist2 = d2;
        }
    }
    return sqrtf(best_dist2);
}

__global__ void krylov_closed_loop_mpc_kernel(
    const __half* __restrict__ z_init,       // (B, D)
    const int64_t* __restrict__ active_idx,  // (B, K)
    const __half* __restrict__ U_sub,        // (B, K, R)
    const __half* __restrict__ V_sub,        // (R, K)
    const __half* __restrict__ bias_sub,     // (B, K)
    const float* __restrict__ ctrl_w1,       // (32, K)
    const float* __restrict__ ctrl_b1,       // (32)
    const float* __restrict__ ctrl_w2,       // (2, 32)
    const float* __restrict__ ctrl_b2,       // (2)
    const float* __restrict__ ego_state,     // (B, 4): x, y, vx, vy
    const float* __restrict__ nbr_fut,       // (B, H, 7, 4)
    const float* __restrict__ lanes,         // (B, 16, 8, 2)
    const float* __restrict__ ref_path,      // (B, H, 2)
    const float* __restrict__ branch_lat,    // (M)
    const float* __restrict__ branch_vel,    // (M)
    const uint8_t* __restrict__ lock_mask,   // (B): 1 if Krylov Convoy Inertial Lock active
    bool use_map_barrier,
    float* __restrict__ out_scores,          // (B, M)
    float* __restrict__ out_obs_margin,      // (B, M)
    float* __restrict__ out_lane_margin,     // (B, M)
    float* __restrict__ out_comfort,         // (B, M)
    float* __restrict__ out_next_state,      // (B, M, 4)
    int B, int M, int D, int K, int R, int H
) {
    int idx_bm = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx_bm >= B * M) return;

    int b = idx_bm / M;
    int m = idx_bm % M;

    // Krylov Inertial Lock: when active, only branch m=0 (inertial convoy continuation) executes;
    // branches m > 0 immediately exit in O(1) without search!
    bool is_locked = (lock_mask[b] != 0);
    if (is_locked && m > 0) {
        out_scores[idx_bm] = -1e9f;
        out_obs_margin[idx_bm] = -1e9f;
        out_lane_margin[idx_bm] = -1e9f;
        out_comfort[idx_bm] = 0.0f;
        int ns_idx_skip = (b * M + m) * 4;
        out_next_state[ns_idx_skip + 0] = ego_state[b * 4 + 0];
        out_next_state[ns_idx_skip + 1] = ego_state[b * 4 + 1];
        out_next_state[ns_idx_skip + 2] = ego_state[b * 4 + 2];
        out_next_state[ns_idx_skip + 3] = ego_state[b * 4 + 3];
        return;
    }

    float z_reg[MAX_K];
    float b_reg[MAX_K];
    for (int k = 0; k < K; ++k) {
        int a_idx = (int)active_idx[b * K + k];
        z_reg[k] = __half2float(z_init[b * D + a_idx]);
        b_reg[k] = __half2float(bias_sub[b * K + k]);
    }

    float px = ego_state[b * 4 + 0];
    float py = ego_state[b * 4 + 1];
    float vx = ego_state[b * 4 + 2];
    float vy = ego_state[b * 4 + 3];
    float speed = sqrtf(vx * vx + vy * vy);
    float psi = (speed > 0.25f) ? atan2f(vy, vx) : 0.0f;
    float psi0 = psi;

    float lat_off = is_locked ? 0.0f : branch_lat[m];
    float vel_mult = is_locked ? 1.0f : branch_vel[m];

    float min_obs_m = 1e6f;
    float min_lane_m = 1e6f;
    float jerk_acc = 0.0f;
    float prev_a_lon = 0.0f;
    float prev_beta = 0.0f;
    const float dt = 0.1f;

    // Ackermann Bicycle Parameters (Kong et al., IV 2015, Eq. 1a-1e)
    const float lf = 1.42f;
    const float lr = 1.43f;

    float next_px = px, next_py = py, next_vx = vx, next_vy = vy;

    for (int t = 0; t < H; ++t) {
        // 1. O(1) Active-Support Max-Plus Minkowski transition
        float z_mid[MAX_R];
        for (int r = 0; r < R; ++r) {
            float mv = -1e9f;
            for (int k = 0; k < K; ++k) {
                float u_val = __half2float(U_sub[(b * K + k) * R + r]);
                float c = z_reg[k] + u_val;
                if (c > mv) mv = c;
            }
            z_mid[r] = mv;
        }
        for (int k = 0; k < K; ++k) {
            float tv = -1e9f;
            for (int r = 0; r < R; ++r) {
                float v_val = __half2float(V_sub[r * K + k]);
                float c = z_mid[r] + v_val;
                if (c > tv) tv = c;
            }
            z_reg[k] = z_reg[k] + 0.25f * tanhf(tv + b_reg[k] - z_reg[k]);
        }

        // Learned residual policy
        float a_res = 0.0f, d_res = 0.0f;
        for (int h = 0; h < 32; ++h) {
            float sum = ctrl_b1[h];
            for (int k = 0; k < K; ++k) sum += ctrl_w1[h * K + k] * z_reg[k];
            float act = (sum > 0.0f) ? sum : 0.0f;
            a_res += ctrl_w2[0 * 32 + h] * act;
            d_res += ctrl_w2[1 * 32 + h] * act;
        }
        a_res = (a_res + ctrl_b2[0]) * 0.20f;
        d_res = (d_res + ctrl_b2[1]) * 0.15f;

        // 2. Reference tracking point with smooth lateral homotopy offset
        int rp_idx = (b * H + t) * 2;
        int rp_next = (b * H + min(t + 1, H - 1)) * 2;
        float rx = ref_path[rp_idx + 0];
        float ry = ref_path[rp_idx + 1];
        float rdx = ref_path[rp_next + 0] - rx;
        float rdy = ref_path[rp_next + 1] - ry;
        float rlen = sqrtf(rdx * rdx + rdy * rdy);
        float r_nx = (rlen > 1e-3f) ? (-rdy / rlen) : -sinf(psi0);
        float r_ny = (rlen > 1e-3f) ? (rdx / rlen) : cosf(psi0);

        float blend = fminf((t + 1) * dt / 1.2f, 1.0f);
        float tx = rx + blend * lat_off * r_nx;
        float ty = ry + blend * lat_off * r_ny;

        // 3. Closed-Loop Stanley/LQR Controller -> Ackermann Bicycle (Kong et al. Eq. 1a-1e)
        float dx_t = tx - px;
        float dy_t = ty - py;
        float target_psi = atan2f(dy_t, dx_t);
        float heading_err = atan2f(sinf(target_psi - psi), cosf(target_psi - psi));
        float dist_err = sqrtf(dx_t * dx_t + dy_t * dy_t);

        float desired_speed = fminf(16.0f, fmaxf(0.0f, (dist_err / dt) * vel_mult));
        float a_lon = fmaxf(-4.5f, fminf(2.8f, 1.6f * (desired_speed - speed) + a_res));
        float delta_f = fmaxf(-0.42f, fminf(0.42f, 1.5f * heading_err + d_res));

        // Exact Kong et al. (2015) Equations (1a)-(1e):
        float beta = atanf((lr / (lf + lr)) * tanf(delta_f));  // (1e)
        px += speed * cosf(psi + beta) * dt;                   // (1a)
        py += speed * sinf(psi + beta) * dt;                   // (1b)
        psi += (speed / lr) * sinf(beta) * dt;                 // (1c)
        speed = fmaxf(0.0f, speed + a_lon * dt);               // (1d)

        if (t == 0) {
            next_px = px;
            next_py = py;
            next_vx = speed * cosf(psi + beta);
            next_vy = speed * sinf(psi + beta);
        }

        jerk_acc += fabsf(a_lon - prev_a_lon) / dt + fabsf(beta - prev_beta) / dt;
        prev_a_lon = a_lon;
        prev_beta = beta;

        // 4. Dynamic obstacle clearance barrier (7 surrounding vehicles)
        for (int n = 0; n < 7; ++n) {
            int n_idx = ((b * H + t) * 7 + n) * 4;
            float nx_p = nbr_fut[n_idx + 0];
            float ny_p = nbr_fut[n_idx + 1];
            if (fabsf(nx_p) < 1e-3f && fabsf(ny_p) < 1e-3f) continue;
            float d = sqrtf((px - nx_p) * (px - nx_p) + (py - ny_p) * (py - ny_p)) - 2.00f;
            if (d < min_obs_m) min_obs_m = d;
        }

        // 5. Exact Barycentric Simplicial Lane Corridor margin (point-to-segment distance)
        float seg_dist = point_to_lanes_dist(px, py, lanes, b);
        float lane_m = 2.75f - seg_dist;
        if (lane_m < min_lane_m) min_lane_m = lane_m;
    }

    float progress = (px - ego_state[b * 4 + 0]) * cosf(psi0) + (py - ego_state[b * 4 + 1]) * sinf(psi0);
    float comfort_score = fmaxf(0.0f, 1.0f - (jerk_acc / H) / 14.0f);
    float center_prior = -0.20f * fabsf(lat_off) - 0.25f * fabsf(vel_mult - 1.0f);

    float score;
    if (use_map_barrier) {
        if (min_obs_m >= 0.0f && min_lane_m >= 0.0f) {
            score = progress + center_prior + 2.0f * comfort_score + 3.0f * fminf(min_obs_m, 2.5f) + 2.0f * fminf(min_lane_m, 1.5f);
        } else {
            float worst = fminf(min_obs_m, min_lane_m);
            score = -1000.0f + 80.0f * worst + 0.05f * progress;
        }
    } else {
        if (min_obs_m >= 0.0f) {
            score = progress + 1.5f * center_prior + 2.0f * comfort_score + 3.5f * fminf(min_obs_m, 2.5f);
        } else {
            score = -1000.0f + 80.0f * min_obs_m + 0.05f * progress;
        }
    }

    out_scores[idx_bm] = score;
    out_obs_margin[idx_bm] = min_obs_m;
    out_lane_margin[idx_bm] = min_lane_m;
    out_comfort[idx_bm] = comfort_score;

    int ns_idx = (b * M + m) * 4;
    out_next_state[ns_idx + 0] = next_px;
    out_next_state[ns_idx + 1] = next_py;
    out_next_state[ns_idx + 2] = next_vx;
    out_next_state[ns_idx + 3] = next_vy;
}

__global__ void eval_segment_offroad_kernel(
    const float* __restrict__ ego_pos, // (B, 2)
    const float* __restrict__ lanes,   // (B, 16, 8, 2)
    float* __restrict__ out_dist,      // (B)
    int B
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    out_dist[b] = point_to_lanes_dist(ego_pos[b * 2 + 0], ego_pos[b * 2 + 1], lanes, b);
}

std::vector<torch::Tensor> krylov_closed_loop_mpc_cuda(
    torch::Tensor z_init, torch::Tensor active_idx, torch::Tensor U_sub, torch::Tensor V_sub, torch::Tensor bias_sub,
    torch::Tensor ctrl_w1, torch::Tensor ctrl_b1, torch::Tensor ctrl_w2, torch::Tensor ctrl_b2,
    torch::Tensor ego_state, torch::Tensor nbr_fut, torch::Tensor lanes, torch::Tensor ref_path,
    torch::Tensor branch_lat, torch::Tensor branch_vel, torch::Tensor lock_mask, bool use_map_barrier, int64_t H
) {
    TORCH_CHECK(z_init.is_cuda(), "z_init must be a CUDA tensor");
    TORCH_CHECK(nbr_fut.is_contiguous(), "nbr_fut must be contiguous");
    TORCH_CHECK(ref_path.is_contiguous(), "ref_path must be contiguous");
    TORCH_CHECK(lanes.is_contiguous(), "lanes must be contiguous");

    int B = z_init.size(0);
    int D = z_init.size(1);
    int K = active_idx.size(1);
    int R = U_sub.size(2);
    int M = branch_lat.size(0);

    TORCH_CHECK(K <= MAX_K, "K must be <= ", MAX_K, ", got ", K);
    TORCH_CHECK(R <= MAX_R, "R must be <= ", MAX_R, ", got ", R);
    TORCH_CHECK(nbr_fut.size(1) >= H, "nbr_fut horizon shorter than H");
    TORCH_CHECK(ref_path.size(1) >= H, "ref_path horizon shorter than H");

    auto opts_f = ego_state.options();
    auto scores = torch::empty({B, M}, opts_f);
    auto obs_m = torch::empty({B, M}, opts_f);
    auto lane_m = torch::empty({B, M}, opts_f);
    auto comf = torch::empty({B, M}, opts_f);
    auto next_st = torch::empty({B, M, 4}, opts_f);

    int total = B * M;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    krylov_closed_loop_mpc_kernel<<<blocks, threads>>>(
        reinterpret_cast<const __half*>(z_init.data_ptr<at::Half>()),
        active_idx.data_ptr<int64_t>(),
        reinterpret_cast<const __half*>(U_sub.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(V_sub.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(bias_sub.data_ptr<at::Half>()),
        ctrl_w1.data_ptr<float>(), ctrl_b1.data_ptr<float>(),
        ctrl_w2.data_ptr<float>(), ctrl_b2.data_ptr<float>(),
        ego_state.data_ptr<float>(), nbr_fut.data_ptr<float>(),
        lanes.data_ptr<float>(), ref_path.data_ptr<float>(),
        branch_lat.data_ptr<float>(), branch_vel.data_ptr<float>(),
        lock_mask.data_ptr<uint8_t>(), use_map_barrier,
        scores.data_ptr<float>(), obs_m.data_ptr<float>(), lane_m.data_ptr<float>(),
        comf.data_ptr<float>(), next_st.data_ptr<float>(),
        B, M, D, K, R, (int)H
    );
    return {scores, obs_m, lane_m, comf, next_st};
}

torch::Tensor eval_segment_offroad_cuda(torch::Tensor ego_pos, torch::Tensor lanes) {
    int B = ego_pos.size(0);
    auto out = torch::empty({B}, ego_pos.options());
    eval_segment_offroad_kernel<<<(B + 255) / 256, 256>>>(
        ego_pos.data_ptr<float>(), lanes.data_ptr<float>(), out.data_ptr<float>(), B
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("krylov_closed_loop_mpc_cuda", &krylov_closed_loop_mpc_cuda, "Closed-Loop Krylov-Lock Tropical MPC");
    m.def("eval_segment_offroad_cuda", &eval_segment_offroad_cuda, "Exact Point-to-Segment Lane Distance");
}
