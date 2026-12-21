"""
Part II — Stage 2: O(1) Active-Support Tropical Homotopy Fan + Barycentric Lane Simplices
+ Max-Plus Residuated Safety Barrier (BCOQ Sec. 4.4; De Schutter & van den Boom 2001).
"""
import time
import torch
import torch.nn as nn

DT = 0.1

def compute_barycentric_lane_margin(pos: torch.Tensor, lanes: torch.Tensor, half_width: float = 1.85) -> torch.Tensor:
    """
    Projects candidate trajectory points pos: (B, M, H, 2) onto local lane segments
    lanes: (B, 16, 8, 2) using Freudenthal simplicial barycentric coordinates (l1, l2, l3).
    Returns signed tropical drivable-area margin (>= 0 inside lane corridor, < 0 outside).
    """
    B, M, H, _ = pos.shape
    seg_a = lanes[:, :, :-1, :]  # (B, 16, 7, 2)
    seg_b = lanes[:, :, 1:, :]
    seg_vec = seg_b - seg_a
    seg_len = torch.linalg.norm(seg_vec, dim=-1, keepdim=True).clamp(min=1e-3)
    tang = seg_vec / seg_len
    norm = torch.stack([-tang[..., 1], tang[..., 0]], dim=-1)

    # Flatten 16 * 7 = 112 lane simplices
    seg_a_f = seg_a.reshape(B, 1, 1, 112, 2)
    tang_f = tang.reshape(B, 1, 1, 112, 2)
    norm_f = norm.reshape(B, 1, 1, 112, 2)
    len_f = seg_len.reshape(B, 1, 1, 112)
    valid_f = (len_f > 0.2)

    rel = pos.unsqueeze(3) - seg_a_f  # (B, M, H, 112, 2)
    s = (rel * tang_f).sum(dim=-1)
    d = (rel * norm_f).sum(dim=-1)

    # Barycentric coordinates inside simplex [seg_a, seg_b, seg_mid + half_width*norm]
    lam_1 = (s / len_f).clamp(0.0, 1.0)
    lam_2 = 1.0 - lam_1
    along_dist = torch.where(s < 0.0, -s, torch.where(s > len_f, s - len_f, torch.zeros_like(s)))
    lat_dist = torch.abs(d) + along_dist
    lat_dist = torch.where(valid_f, lat_dist, torch.full_like(lat_dist, 1e4))

    min_lat = lat_dist.amin(dim=-1)  # (B, M, H)
    # Tropical barycentric margin: >= 0 means strictly inside drivable lane corridor
    return half_width - min_lat


class TropicalResiduatedMPC(nn.Module):
    def __init__(self, o1_cuda_ext, latent_dim: int = 2048, num_candidates: int = 64, top_k: int = 4, num_rays: int = 8):
        super().__init__()
        self.o1_ext = o1_cuda_ext
        self.D = latent_dim
        self.M = num_candidates
        self.K = top_k
        self.R = num_rays

        # Scene-to-D-dimensional latent encoder (scales to D=2048/4096 while rollout stays O(1))
        self.scene_enc = nn.Sequential(
            nn.Linear(32 + 16 * 16, 512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        # Homotopy fan offsets in active K-support space: M=64 topological branches
        self.register_buffer("homotopy_lat", torch.linspace(-1.4, 1.4, 8))
        self.register_buffer("homotopy_lon", torch.linspace(-2.5, 1.5, 8))

        self.U_ray = nn.Parameter(torch.randn(latent_dim, num_rays) * 0.04)
        self.V_ray = nn.Parameter(torch.randn(num_rays, top_k) * 0.04)
        self.bias = nn.Parameter(torch.zeros(latent_dim))

        # Decode K=4 active support trajectory into residual accelerations
        self.ctrl_head = nn.Sequential(
            nn.Linear(top_k, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

    @torch.no_grad()
    def plan_closed_loop_step(
        self,
        ego_state: torch.Tensor,      # (B, 4): [x, y, vx, vy]
        nbr_future: torch.Tensor,     # (B, H, 7, 4): predicted/observed neighbor trajectories
        lanes: torch.Tensor,          # (B, 16, 8, 2): local road lane polylines
        horizon: int = 30,
    ):
        B = ego_state.shape[0]
        device = ego_state.device

        # 1. Encode high-D scene state & extract Top-K Caratheodory active support
        scene_in = torch.cat([
            ego_state,
            nbr_future[:, 0].reshape(B, 28),
            (lanes / 25.0).reshape(B, 256),
        ], dim=-1)
        z_init = self.scene_enc(scene_in).half()
        active_idx = torch.topk(z_init.abs(), k=self.K, dim=-1).indices.contiguous()  # (B, K)

        # 2. Spawn M=64 homotopy branches (lateral lane-shift x longitudinal speed profile)
        lat_grid, lon_grid = torch.meshgrid(self.homotopy_lat, self.homotopy_lon, indexing="ij")
        lat_shifts = lat_grid.reshape(1, self.M, 1)  # (1, M, 1)
        lon_accels = lon_grid.reshape(1, self.M, 1)  # (1, M, 1)

        # Expand to (B*M, D) and run O(1) Active-Support CUDA kernel
        BM = B * self.M
        z_bm = z_init.unsqueeze(1).expand(B, self.M, self.D).reshape(BM, self.D).contiguous()
        idx_bm = active_idx.unsqueeze(1).expand(B, self.M, self.K).reshape(BM, self.K).contiguous()
        U_sub = self.U_ray.half()[idx_bm].contiguous()
        V_sub = self.V_ray.half().contiguous()
        bias_sub = self.bias.half().unsqueeze(0).expand(BM, self.D).gather(1, idx_bm).contiguous()

        z_act_traj = self.o1_ext.tropical_o1_rollout_cuda(
            z_bm, idx_bm, U_sub, V_sub, bias_sub, horizon
        ).float().view(B, self.M, horizon, self.K)

        # 3. Symplectic integration of M homotopy candidate trajectories
        base_acc = self.ctrl_head(z_act_traj) * 0.25  # (B, M, H, 2)
        t_steps = torch.arange(1, horizon + 1, device=device, dtype=torch.float32).view(1, 1, horizon) * DT
        # Smooth lateral lane-change curvature + longitudinal acceleration
        lat_acc = lat_shifts * torch.cos(3.14159 * t_steps / (horizon * DT)) * 1.2
        cand_acc = torch.stack([
            base_acc[..., 0] + lon_accels.expand(B, self.M, horizon),
            base_acc[..., 1] + lat_acc.expand(B, self.M, horizon),
        ], dim=-1)

        v0 = ego_state[:, 2:4].view(B, 1, 1, 2)
        p0 = ego_state[:, :2].view(B, 1, 1, 2)
        vel_seq = v0 + torch.cumsum(cand_acc * DT, dim=2)
        vel_prev = torch.cat([v0.expand(B, self.M, 1, 2), vel_seq[:, :, :-1]], dim=2)
        pos_seq = p0 + torch.cumsum(vel_prev * DT + 0.5 * (DT ** 2) * cand_acc, dim=2)  # (B, M, H, 2)

        # 4. Max-Plus Residuated Safety Barrier (BCOQ Sec. 4.4):
        #    (a) Obstacle collision clearance: min_{t, nbr} ||p_cand(t) - p_nbr(t)|| - R_safe >= 0
        diff_nbr = pos_seq.unsqueeze(3) - nbr_future[:, :, :, :2].unsqueeze(1)  # (B, M, H, 7, 2)
        dist_nbr = torch.linalg.norm(diff_nbr, dim=-1)  # (B, M, H, 7)
        obs_margin = (dist_nbr - 2.6).amin(dim=(2, 3))  # (B, M): tropical infimum over horizon & agents

        #    (b) Barycentric lane drivable-area margin: >= 0 inside lane corridor
        lane_margin = compute_barycentric_lane_margin(pos_seq, lanes, half_width=2.1).amin(dim=-1)  # (B, M)

        #    (c) Tropical Residuation Selection: maximize route progress subject to non-negative safety barrier
        progress = pos_seq[:, :, -1, 0]  # forward longitudinal progress (m)
        comfort_pen = 0.15 * torch.linalg.norm(cand_acc, dim=-1).mean(dim=-1)
        safe_mask = (obs_margin >= 0.0) & (lane_margin >= 0.0)

        # Residuated tropical utility: hard barrier for unsafe branches, fallback to max safety margin if all blocked
        score_safe = progress - comfort_pen + 10.0 * torch.clamp(obs_margin, max=2.0)
        score_fallback = 50.0 * torch.minimum(obs_margin, lane_margin) + 0.1 * progress
        total_score = torch.where(safe_mask, score_safe, score_fallback - 1e4)

        best_m = total_score.argmax(dim=-1)  # (B,)
        b_idx = torch.arange(B, device=device)
        best_traj = pos_seq[b_idx, best_m]   # (B, H, 2)
        best_acc = cand_acc[b_idx, best_m]   # (B, H, 2)

        return {
            "best_traj": best_traj,
            "best_acc": best_acc,
            "collision_free": (obs_margin[b_idx, best_m] >= 0.0).float().mean().item() * 100.0,
            "drivable_ok": (lane_margin[b_idx, best_m] >= 0.0).float().mean().item() * 100.0,
            "avg_progress_m": progress[b_idx, best_m].mean().item(),
        }
