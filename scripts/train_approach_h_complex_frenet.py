"""
Approach H: Complex Frenet-Fan Lane Projection (z = s + i*d) + Event-Triggered Swarm
Approach Gate + Minkowski 8-Generator Fused FP16 CUDA Kernel on nuPlan-mini.
"""
import os
import sys
import time
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.run_all_approaches_isolated import trop_fp16
from models.tropical_minkowski_world_model import integrate_kinematics, DT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ComplexFrenetFanTropicalWorldModel(nn.Module):
    def __init__(self, cuda_ext, latent_dim: int = 256, num_generators: int = 8, grid_scale: float = 0.2):
        super().__init__()
        self.cuda_ext = cuda_ext
        self.latent_dim = latent_dim
        self.grid_scale = grid_scale

        # Ego 16D encoder: 12D Cartesian kinematics + 4D Complex Frenet state [Re(w), Im(w), Re(dw/dt), Im(dw/dt)]
        self.ego_enc = nn.Sequential(
            nn.Linear(16, 112),
            nn.GELU(),
            nn.Linear(112, 112),
        )
        # Neighbor 12D encoder: 8D Cartesian + 4D Complex Frenet closing state (only active on approach!)
        self.nbr_enc = nn.Sequential(
            nn.Linear(12, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        self.edge_proj = nn.Linear(64, 112)
        self.scene_proj = nn.Sequential(
            nn.Linear(112 + 7 * 64, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        # Tropical Lane Tangent & Chamber Encoder (31D)
        self.lane_hyperplane = nn.Sequential(
            nn.Linear(31, 96),
            nn.GELU(),
            nn.Linear(96, 96),
        )
        self.lane_attn = nn.Linear(96, 1)
        self.lane_gate = nn.Sequential(
            nn.Linear(96, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        self.U_trop = nn.Parameter(torch.randn(latent_dim, num_generators) * 0.04)
        self.V_trop = nn.Parameter(torch.randn(num_generators, latent_dim) * 0.04)
        self.trop_bias = nn.Parameter(torch.zeros(latent_dim))

        self.ego_accel = nn.Sequential(
            nn.Linear(latent_dim, 96),
            nn.GELU(),
            nn.Linear(96, 2),
        )
        self.nbr_accel = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 14),
        )

    def project_complex_frenet_fan(self, pos: torch.Tensor, vel: torch.Tensor, lanes: torch.Tensor) -> torch.Tensor:
        """
        Projects 8 vehicles onto the 16-lane vector fan to extract Complex Frenet coordinates
        z_a = s_a + i * d_a (along-lane progress + lateral offset) and complex velocity dz_a/dt.
        pos: (B, 8, 2), vel: (B, 8, 2), lanes: (B, 16, 8, 2)
        Returns: (B, 8, 4) -> [s_a, d_a, vs_a, vd_a]
        """
        B = pos.shape[0]
        # Lane midpoints & unit tangent vectors: (B, 16, 2)
        lane_start = lanes[:, :, 0, :]
        lane_end = lanes[:, :, -1, :]
        lane_vec = lane_end - lane_start
        lane_len = torch.linalg.norm(lane_vec, dim=-1, keepdim=True).clamp(min=1e-3)
        tangent = lane_vec / lane_len  # (B, 16, 2) -> [tx, ty]
        normal = torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)  # (B, 16, 2) -> [-ty, tx]

        # Vector from each lane start to each agent: (B, 8, 16, 2)
        rel = pos.unsqueeze(2) - lane_start.unsqueeze(1)
        s_all = (rel * tangent.unsqueeze(1)).sum(dim=-1)  # Longitudinal progress along lane
        d_all = (rel * normal.unsqueeze(1)).sum(dim=-1)   # Lateral offset from lane centerline

        # Select closest valid lane in fan for each agent
        valid_lane = (lane_len.squeeze(-1) > 0.5).unsqueeze(1)  # (B, 1, 16)
        dist_2d = torch.hypot(s_all - 0.5 * lane_len.squeeze(-1).unsqueeze(1), d_all)
        dist_2d = torch.where(valid_lane, dist_2d, torch.full_like(dist_2d, 1e4))
        best_lane = torch.argmin(dist_2d, dim=-1)  # (B, 8)

        idx_b = torch.arange(B, device=pos.device).unsqueeze(1).expand(B, 8)
        idx_a = torch.arange(8, device=pos.device).unsqueeze(0)
        s_best = s_all[idx_b, idx_a, best_lane]
        d_best = d_all[idx_b, idx_a, best_lane]

        t_best = tangent[idx_b, best_lane]  # (B, 8, 2)
        n_best = normal[idx_b, best_lane]   # (B, 8, 2)
        vs_best = (vel * t_best).sum(dim=-1)
        vd_best = (vel * n_best).sum(dim=-1)

        return torch.stack([s_best / 25.0, d_best / 5.0, vs_best / 15.0, vd_best / 5.0], dim=-1)

    def encode_complex_bundle(self, x_hist: torch.Tensor, lanes: torch.Tensor) -> torch.Tensor:
        B = int(x_hist.shape[0])
        p2 = x_hist[:, -3].view(B, 8, 4)
        p1 = x_hist[:, -2].view(B, 8, 4)
        cur = x_hist[:, -1].view(B, 8, 4)

        # Complex Frenet coordinates z_a = s_a + i*d_a on the 16-lane fan
        frenet_cur = self.project_complex_frenet_fan(cur[..., :2], cur[..., 2:4], lanes)  # (B, 8, 4)

        ego_cur, ego_p1, ego_p2 = cur[:, 0], p1[:, 0], p2[:, 0]
        vel_diff1 = ego_cur - ego_p1
        vel_diff2 = ego_p1 - ego_p2
        speed = torch.linalg.norm(ego_cur[:, 2:4], dim=-1, keepdim=True)
        accel_mag = torch.linalg.norm(vel_diff1[:, 2:4], dim=-1, keepdim=True)

        h_ego = self.ego_enc(torch.cat([
            ego_cur, vel_diff1, vel_diff1[:, 2:4] - vel_diff2[:, 2:4], speed, accel_mag, frenet_cur[:, 0]
        ], dim=-1))

        # Event-Triggered Approach Gate: trigger full complex phase coupling ONLY when neighbor is
        # laterally aligned (|Im(w_nbr - w_ego)| < 3.5m) and closing longitudinally (Re(dw/dt) < 0)
        rel_frenet = frenet_cur[:, 1:] - frenet_cur[:, :1]  # (B, 7, 4): [ds, dd, dvs, dvd]
        lat_aligned = (torch.abs(rel_frenet[..., 1]) < 0.7).float()  # |dd| < 3.5m (scaled by 5.0)
        closing_in = torch.sigmoid(-rel_frenet[..., 2] * 3.0) * lat_aligned
        event_gate = (0.15 + 0.85 * closing_in).unsqueeze(-1)  # Lightweight pass when non-interacting

        nbr_pos = cur[:, 1:, :2]
        pair_dist = torch.linalg.norm(nbr_pos.unsqueeze(2) - nbr_pos.unsqueeze(1), dim=-1)
        cluster_weights = 1.0 / (pair_dist < 4.5).float().sum(dim=-1, keepdim=True)

        h_nbr = self.nbr_enc(torch.cat([cur[:, 1:], cur[:, 1:] - p1[:, 1:], rel_frenet], dim=-1)) * event_gate * cluster_weights
        swarm_msg = self.edge_proj(h_nbr).sum(dim=1) / (cluster_weights.sum(dim=1) + 1e-6)
        z_base = self.scene_proj(torch.cat([h_ego + swarm_msg, h_nbr.reshape(B, -1)], dim=-1))

        lanes_norm = lanes / 25.0
        tangents = (lanes[:, :, 1:, :] - lanes[:, :, :-1, :]).reshape(B, 16, 14) / 5.0
        min_dist = torch.linalg.norm(lanes_norm, dim=-1).amin(dim=-1, keepdim=True)
        lane_feat = torch.cat([lanes_norm.reshape(B, 16, 16), tangents, min_dist], dim=-1)

        h_lanes = self.lane_hyperplane(lane_feat)
        lane_w = torch.softmax(self.lane_attn(h_lanes), dim=1)
        lane_ctx = (h_lanes * lane_w).sum(dim=1)
        return z_base + 0.5 * self.lane_gate(lane_ctx)

    def rollout(self, x_hist: torch.Tensor, lanes: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = int(x_hist.shape[0])
        cur = x_hist[:, -1].view(B, 8, 4)
        z = self.encode_complex_bundle(x_hist, lanes)
        preds = []
        for _ in range(horizon):
            z_mid = torch.amax(z.unsqueeze(-1) + self.U_trop.unsqueeze(0), dim=1)
            z_trop = torch.amax(z_mid.unsqueeze(-1) + self.V_trop.unsqueeze(0), dim=1)
            z = z + 0.25 * torch.tanh(z_trop + self.trop_bias - z)
            acc = torch.cat([self.ego_accel(z).unsqueeze(1), self.nbr_accel(z).view(B, 7, 2)], dim=1)
            cur = integrate_kinematics(cur, acc)
            preds.append(cur.reshape(B, 32))
        return torch.stack(preds, dim=1)

    @torch.no_grad()
    def rollout_cuda_fp16(self, x_hist: torch.Tensor, lanes: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = int(x_hist.shape[0])
        cur = x_hist[:, -1].view(B, 8, 4)
        z = self.encode_complex_bundle(x_hist, lanes)

        z_traj = self.cuda_ext.tropical_rollout_fp16_cuda(
            z.half().contiguous(),
            self.U_trop.half().contiguous(),
            self.V_trop.half().contiguous(),
            self.trop_bias.half().contiguous(),
            int(horizon),
            0.0,
        ).float()

        z_flat = z_traj.reshape(B * horizon, self.latent_dim)
        acc_all = torch.cat([
            self.ego_accel(z_flat).unsqueeze(1),
            self.nbr_accel(z_flat).view(B * horizon, 7, 2)
        ], dim=1).view(B, horizon, 8, 2)

        vel_seq = cur[:, :, 2:4].unsqueeze(1) + torch.cumsum(acc_all * DT, dim=1)
        vel_prev = torch.cat([cur[:, :, 2:4].unsqueeze(1), vel_seq[:, :-1]], dim=1)
        pos_seq = cur[:, :, :2].unsqueeze(1) + torch.cumsum(vel_prev * DT + 0.5 * (DT ** 2) * acc_all, dim=1)
        return torch.cat([pos_seq, vel_seq], dim=-1).reshape(B, horizon, 32)


def main():
    bundle = torch.load("dataset/nuplan_mini_with_lanes.pt")
    trajs, lanes = bundle["trajectories"], bundle["lanes"]
    flat = trajs.reshape(trajs.shape[0], 40, 32)
    X, Y = flat[:, :10], flat[:, 10:]

    train_loader = DataLoader(TensorDataset(X[:4096], lanes[:4096], Y[:4096]), batch_size=128, shuffle=True)
    val_x, val_lanes, val_y = X[4096:].to(device), lanes[4096:].to(device), Y[4096:].to(device)

    torch.manual_seed(42)
    model = ComplexFrenetFanTropicalWorldModel(trop_fp16, 256, 8, 0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=1e-4)
    epochs = 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    print(f"Training Approach H (Complex Frenet-Fan z=s+id + Event-Triggered Swarm CUDA) "
          f"on {torch.cuda.get_device_name(0)}...")
    for _ in range(epochs):
        model.train()
        for bx, bl, by in train_loader:
            bx, bl, by = bx.to(device), bl.to(device), by.to(device)
            pred = model.rollout(bx, bl, horizon=30)
            p4, y4 = pred.view(-1, 30, 8, 4), by.view(-1, 30, 8, 4)
            loss = (2.0 * torch.nn.functional.smooth_l1_loss(p4[:, :, 0], y4[:, :, 0])
                    + torch.nn.functional.smooth_l1_loss(p4[:, :, 1:], y4[:, :, 1:]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        for _ in range(15):
            _ = model.rollout_cuda_fp16(val_x[:256], val_lanes[:256], 30)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(100):
            pred = model.rollout_cuda_fp16(val_x, val_lanes, 30)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 100.0 * 1000.0

        p4, y4 = pred.view(-1, 30, 8, 4), val_y.view(-1, 30, 8, 4)
        err = torch.linalg.norm(p4[..., :2] - y4[..., :2], dim=-1)

    print("\n=== APPROACH H: COMPLEX FRENET-FAN + EVENT-TRIGGERED SWARM CUDA (nuPlan-mini) ===")
    print(f"Ours (Approach H): Complex z=s+id + Minkowski 8-Gen | "
          f"Ego ADE: {err[:, :, 0].mean().item():5.3f} m | "
          f"Ego FDE: {err[:, -1, 0].mean().item():5.3f} m | "
          f"All ADE: {err.mean().item():5.3f} m | Latency: {ms:6.3f} ms")


if __name__ == "__main__":
    main()
