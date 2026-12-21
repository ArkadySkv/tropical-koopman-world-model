#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

// Minimum distance from (px, py) to all 16x7 lane segments (with smooth tangent extension at crop boundaries)
__device__ __forceinline__ float min_road_corridor_dist(float px, float py, const float* __restrict__ lanes, int b) {
    float best_dist2 = 1e8f;
    for (int l = 0; l < 16; ++l) {
        for (int s = 0; s < 7; ++s) {
            int p0_idx = ((b * 16 + l) * 8 + s) * 2;
            int p1_idx = ((b * 16 + l) * 8 + (s + 1)) * 2;
            float ax = lanes[p0_idx + 0], ay = lanes[p0_idx + 1];
            float bx = lanes[p1_idx + 0], by = lanes[p1_idx + 1];
            float sx = bx - ax, sy = by - ay;
            float len = sqrtf(sx * sx + sy * sy);
            if (len < 0.2f) continue;

            float tx = sx / len;
            float ty = sy / len;
            float proj = (px - ax) * tx + (py - ay) * ty;
            float max_ext = (s == 6) ? (len + 22.0f) : len;
            float min_ext = (s == 0) ? -8.0f : 0.0f;
            float proj_c = fmaxf(min_ext, fminf(max_ext, proj));

            float cx = ax + proj_c * tx;
            float cy = ay + proj_c * ty;
            float d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
            if (d2 < best_dist2) best_dist2 = d2;
        }
    }
    return sqrtf(best_dist2);
}

// Persistent Lane-Locked Projection: tracks the locked lane l_lock and transitions only to connected successor segments
__device__ __forceinline__ void track_locked_lane(
    float px, float py, float hx, float hy, int& l_lock,
    const float* __restrict__ lanes, int b,
    float& out_cx, float& out_cy, float& out_tx, float& out_ty
) {
    int end_idx = ((b * 16 + l_lock) * 8 + 7) * 2;
    int prev_idx = ((b * 16 + l_lock) * 8 + 6) * 2;
    float ex = lanes[end_idx + 0], ey = lanes[end_idx + 1];
    float dx_end = px - ex, dy_end = py - ey;
    float end_tx = ex - lanes[prev_idx + 0], end_ty = ey - lanes[prev_idx + 1];
    float end_len = sqrtf(end_tx * end_tx + end_ty * end_ty);
    if (end_len > 1e-3f) { end_tx /= end_len; end_ty /= end_len; }

    if (dx_end * end_tx + dy_end * end_ty > -2.5f) {
        float best_succ = 1e8f;
        int best_l = l_lock;
        for (int l = 0; l < 16; ++l) {
            if (l == l_lock) continue;
            int s0 = ((b * 16 + l) * 8 + 0) * 2;
            int s2 = ((b * 16 + l) * 8 + 2) * 2;
            float sx0 = lanes[s0 + 0], sy0 = lanes[s0 + 1];
            float d_conn = sqrtf((sx0 - ex) * (sx0 - ex) + (sy0 - ey) * (sy0 - ey));
            if (d_conn > 4.5f) continue;
            float stx = lanes[s2 + 0] - sx0, sty = lanes[s2 + 1] - sy0;
            float sl = sqrtf(stx * stx + sty * sty);
            if (sl < 0.2f) continue;
            stx /= sl; sty /= sl;
            float align = stx * end_tx + sty * end_ty;
            if (align > 0.65f) {
                float sc = d_conn - 2.0f * align;
                if (sc < best_succ) { best_succ = sc; best_l = l; }
            }
        }
        l_lock = best_l;
    }

    float best_d2 = 1e8f;
    out_cx = px; out_cy = py; out_tx = hx; out_ty = hy;
    for (int s = 0; s < 7; ++s) {
        int p0_idx = ((b * 16 + l_lock) * 8 + s) * 2;
        int p1_idx = ((b * 16 + l_lock) * 8 + (s + 1)) * 2;
        float ax = lanes[p0_idx + 0], ay = lanes[p0_idx + 1];
        float bx = lanes[p1_idx + 0], by = lanes[p1_idx + 1];
        float sx = bx - ax, sy = by - ay;
        float len = sqrtf(sx * sx + sy * sy);
        if (len < 0.15f) continue;
        float tx = sx / len, ty = sy / len;
        float proj = (px - ax) * tx + (py - ay) * ty;
        float max_ext = (s == 6) ? (len + 22.0f) : len;
        float min_ext = (s == 0) ? -8.0f : 0.0f;
        float proj_c = fmaxf(min_ext, fminf(max_ext, proj));
        float cx = ax + proj_c * tx;
        float cy = ay + proj_c * ty;
        float d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
        if (d2 < best_d2) {
            best_d2 = d2;
            out_cx = cx; out_cy = cy;
            out_tx = tx; out_ty = ty;
        }
    }
}

__global__ void champion_closed_loop_mpc_kernel(
    const __half* __restrict__ z_init,
    const int64_t* __restrict__ active_idx,
    const __half* __restrict__ U_sub,
    const __half* __restrict__ V_sub,
    const __half* __restrict__ bias_sub,
    const float* __restrict__ ego_state,
    const int64_t* __restrict__ init_lane,
    const float* __restrict__ nbr_fut,
    const float* __restrict__ lanes,
    const float* __restrict__ ref_path,
    const float* __restrict__ branch_lat,
    const float* __restrict__ branch_vel,
    const uint8_t* __restrict__ lock_mask,
    bool use_map_guidance,
    float* __restrict__ out_scores,
    float* __restrict__ out_obs_margin,
    float* __restrict__ out_lane_margin,
    float* __restrict__ out_comfort,
    float* __restrict__ out_next_state,
    int64_t* __restrict__ out_next_lane,
    int B, int M, int D, int K, int R, int H
) {
    int idx_bm = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx_bm >= B * M) return;

    int b = idx_bm / M;
    int m = idx_bm % M;

    int l_lock = max(0, min(15, (int)init_lane[b]));
    bool is_locked = (lock_mask[b] != 0);
    if (is_locked && m > 0) {
        out_scores[idx_bm] = -1e9f;
        out_comfort[idx_bm] = 1.0f;
        out_obs_margin[idx_bm] = 10.0f;
        out_lane_margin[idx_bm] = 10.0f;
        out_next_lane[idx_bm] = l_lock;
        out_next_state[idx_bm * 4 + 0] = ego_state[b * 4 + 0];
        out_next_state[idx_bm * 4 + 1] = ego_state[b * 4 + 1];
        out_next_state[idx_bm * 4 + 2] = ego_state[b * 4 + 2];
        out_next_state[idx_bm * 4 + 3] = ego_state[b * 4 + 3];
        return;
    }

    float z_reg[8];
    float b_reg[8];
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
    float base_speed = fmaxf(speed, 2.0f);

    int next_lane_id = l_lock;

    float lat_off = is_locked ? 0.0f : branch_lat[m];
    float vel_mult = is_locked ? 1.0f : branch_vel[m];

    float min_obs_m = 1e6f;
    float min_lane_m = 1e6f;
    float jerk_acc = 0.0f;
    float prev_a_lon = 0.0f;
    float prev_beta = 0.0f;
    float heading_int = 0.0f;
    const float dt = 0.1f;
    const float lf = 1.42f;
    const float lr = 1.43f;

    float next_px = px, next_py = py, next_vx = vx, next_vy = vy;

    for (int t = 0; t < H; ++t) {
        float z_mid[16];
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

        float hx = cosf(psi);
        float hy = sinf(psi);
        float tx, ty, v_ref;
        float blend = fminf((t + 1) * dt / 1.5f, 1.0f);

        if (use_map_guidance) {
            float cx, cy, ltx, lty;
            track_locked_lane(px, py, hx, hy, l_lock, lanes, b, cx, cy, ltx, lty);
            if (t == 0) next_lane_id = l_lock;
            float lnx = -lty;
            float lny = ltx;
            float lookahead = fmaxf(3.5f, speed * 0.65f);
            tx = cx + lookahead * ltx + blend * lat_off * lnx;
            ty = cy + lookahead * lty + blend * lat_off * lny;
            v_ref = base_speed * vel_mult;
        } else {
            int t_fwd = min(H - 1, t + 2);
            int t_bwd = max(0, t - 2);
            float span = fmaxf(1.0f, (float)(t_fwd - t_bwd));
            float rdx = (ref_path[(b * H + t_fwd) * 2 + 0] - ref_path[(b * H + t_bwd) * 2 + 0]) / span;
            float rdy = (ref_path[(b * H + t_fwd) * 2 + 1] - ref_path[(b * H + t_bwd) * 2 + 1]) / span;
            float step_d = sqrtf(rdx * rdx + rdy * rdy);
            float rtx = (step_d > 1e-3f) ? (rdx / step_d) : hx;
            float rty = (step_d > 1e-3f) ? (rdy / step_d) : hy;
            float rnx = -rty;
            float rny = rtx;

            int look_t = min(H - 1, t + 4);
            tx = ref_path[(b * H + look_t) * 2 + 0] + blend * lat_off * rnx;
            ty = ref_path[(b * H + look_t) * 2 + 1] + blend * lat_off * rny;
            v_ref = fmaxf(1.5f, step_d / dt) * vel_mult;
        }

        float target_psi = atan2f(ty - py, tx - px);
        float heading_err = atan2f(sinf(target_psi - psi), cosf(target_psi - psi));
        heading_int = fmaxf(-0.25f, fminf(0.25f, heading_int + heading_err * dt));

        float a_lon = fmaxf(-4.5f, fminf(2.5f, 1.3f * (v_ref - speed)));
        float delta_f = fmaxf(-0.38f, fminf(0.38f, 1.45f * heading_err + 0.35f * heading_int));

        float beta = atanf((lr / (lf + lr)) * tanf(delta_f));
        px += speed * cosf(psi + beta) * dt;
        py += speed * sinf(psi + beta) * dt;
        psi += (speed / lr) * sinf(beta) * dt;
        speed = fmaxf(0.0f, speed + a_lon * dt);
        if (t == 0) {
            next_px = px;
            next_py = py;
            next_vx = speed * cosf(psi + beta);
            next_vy = speed * sinf(psi + beta);
        }
        jerk_acc += fabsf(a_lon - prev_a_lon) / dt + fabsf(beta - prev_beta) / dt;
        prev_a_lon = a_lon;
        prev_beta = beta;

        for (int n = 0; n < 7; ++n) {
            int n_idx = ((b * H + t) * 7 + n) * 4;
            float nx_p = nbr_fut[n_idx + 0];
            float ny_p = nbr_fut[n_idx + 1];
            if (fabsf(nx_p) < 1e-3f && fabsf(ny_p) < 1e-3f) continue;
            float d = sqrtf((px - nx_p) * (px - nx_p) + (py - ny_p) * (py - ny_p)) - 1.95f;
            if (d < min_obs_m) min_obs_m = d;
        }

        float road_d = min_road_corridor_dist(px, py, lanes, b);
        float lane_m = 4.60f - road_d;
        if (lane_m < min_lane_m) min_lane_m = lane_m;
    }

    float progress = (px - ego_state[b * 4 + 0]) * cosf(psi0) + (py - ego_state[b * 4 + 1]) * sinf(psi0);
    float comfort_score = fmaxf(0.0f, 1.0f - (jerk_acc / H) / 12.0f);
    float center_prior = -0.20f * fabsf(lat_off) - 0.30f * fabsf(vel_mult - 1.0f);
    float score;
    if (use_map_guidance) {
        if (min_obs_m >= 0.0f && min_lane_m >= 0.0f) {
            score = progress + center_prior + 3.0f * comfort_score + 2.5f * fminf(min_obs_m, 2.5f) + 2.0f * fminf(min_lane_m, 2.0f);
        } else {
            float worst = fminf(min_obs_m, min_lane_m);
            score = -1000.0f + 80.0f * worst + 0.05f * progress;
        }
    } else {
        if (min_obs_m >= 0.0f) {
            score = progress + 1.5f * center_prior + 3.0f * comfort_score + 3.0f * fminf(min_obs_m, 2.5f);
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
    out_next_lane[b * M + m] = next_lane_id;
}

__global__ void eval_road_dist_kernel(
    const float* __restrict__ ego_pos,
    const float* __restrict__ lanes,
    float* __restrict__ out_dist,
    int B
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    out_dist[b] = min_road_corridor_dist(ego_pos[b * 2 + 0], ego_pos[b * 2 + 1], lanes, b);
}

std::vector<torch::Tensor> champion_closed_loop_mpc_cuda(
    torch::Tensor z_init, torch::Tensor active_idx, torch::Tensor U_sub, torch::Tensor V_sub, torch::Tensor bias_sub,
    torch::Tensor ego_state, torch::Tensor init_lane, torch::Tensor nbr_fut, torch::Tensor lanes, torch::Tensor ref_path,
    torch::Tensor branch_lat, torch::Tensor branch_vel, torch::Tensor lock_mask, bool use_map_guidance, int64_t H
) {
    int B = z_init.size(0);
    int D = z_init.size(1);
    int K = active_idx.size(1);
    int R = U_sub.size(2);
    int M = branch_lat.size(0);
    auto opts_f = ego_state.options();
    auto scores = torch::empty({B, M}, opts_f);
    auto obs_m = torch::empty({B, M}, opts_f);
    auto lane_m = torch::empty({B, M}, opts_f);
    auto comf = torch::empty({B, M}, opts_f);
    auto next_st = torch::empty({B, M, 4}, opts_f);
    auto next_ln = torch::empty({B, M}, init_lane.options());
    
    int total = B * M;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    
    champion_closed_loop_mpc_kernel<<<blocks, threads>>>(
        reinterpret_cast<const __half*>(z_init.data_ptr<at::Half>()),
        active_idx.data_ptr<int64_t>(),
        reinterpret_cast<const __half*>(U_sub.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(V_sub.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(bias_sub.data_ptr<at::Half>()),
        ego_state.data_ptr<float>(), init_lane.data_ptr<int64_t>(),
        nbr_fut.data_ptr<float>(), lanes.data_ptr<float>(), ref_path.data_ptr<float>(),
        branch_lat.data_ptr<float>(), branch_vel.data_ptr<float>(),
        lock_mask.data_ptr<uint8_t>(), use_map_guidance,
        scores.data_ptr<float>(), obs_m.data_ptr<float>(), lane_m.data_ptr<float>(),
        comf.data_ptr<float>(), next_st.data_ptr<float>(), next_ln.data_ptr<int64_t>(),
        B, M, D, K, R, (int)H
    );
    
    return {scores, obs_m, lane_m, comf, next_st, next_ln};
}

torch::Tensor eval_road_dist_cuda(torch::Tensor ego_pos, torch::Tensor lanes) {
    int B = ego_pos.size(0);
    auto out = torch::empty({B}, ego_pos.options());
    eval_road_dist_kernel<<<(B + 255) / 256, 256>>>(
        ego_pos.data_ptr<float>(), lanes.data_ptr<float>(), out.data_ptr<float>(), B
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("champion_closed_loop_mpc_cuda", &champion_closed_loop_mpc_cuda, "Champion Closed-Loop Tropical MPC");
    m.def("eval_road_dist_cuda", &eval_road_dist_cuda, "Road Corridor Distance");
}
