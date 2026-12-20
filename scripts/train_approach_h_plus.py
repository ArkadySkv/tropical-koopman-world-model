"""
Approach H+: Multi-Segment Complex Frenet Fan (z = s + i*d) + Collision-Cone Phase Gate
+ Minkowski 8-Generator Fused FP16 CUDA Kernel on nuPlan-mini.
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


class MultiSegmentComplexFrenetWorldModel(nn.Module):
    def __init__(self, cuda_ext, latent_dim: int = 256, num_generators: int = 8, grid_scale: float = 0.2):
        super().__init__()
        self.cuda_ext = cuda_ext
        self.latent_dim = latent_dim
        self.grid_scale = grid_scale

        # Ego 16D encoder: 12D Cartesian kinematics + 4D Soft-Fan Complex Frenet [s, d, vs, vd]
        self.ego_enc = nn.Sequential(
            nn.Linear(16, 112),
            nn.GELU(),
            nn.Linear(112, 112),
        )
        # Neighbor 12D encoder: 8D Cartesian + 4D Complex Closing Phase [ds, dd, dvs, dvd]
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

    def project_multi_segment_frenet(self, pos: torch.Tensor, vel: torch.Tensor, lanes: torch.Tensor) -> torch.Tensor:
        """
        Projects 8 vehicles onto all 7 piecewise segments of all 16 lanes (112 micro-chambers)
        and computes a soft-min tropical Frenet expectation z_a = s_a + i*d_a, preserving
        multi-branch intersection ambiguity without hard argmin snapping.
        """
        B = pos.shape[0]
        # Segment starts, ends, and unit tangents: (B, 16, 7, 2)
        seg_a = lanes[:, :, :-1, :]
        seg_b = lanes[:, :, 1:, :]
        seg_vec = seg_b - seg_a
        seg_len = torch.linalg.norm(seg_vec, dim=-1, keepdim=True).clamp(min=1e-3)
        tang = seg_vec / seg_len
        norm = torch.stack([-tang[..., 1], tang[..., 0]], dim=-1)

        # Flatten 16*7 = 112 micro-segments: (B, 112, 2)
        seg_a_f = seg_a.reshape(B, 112, 2)
        tang_f = tang.reshape(B, 112, 2)
        norm_f = norm.reshape(B, 112, 2)
        valid_f = (seg_len.reshape(B, 112) > 0.2).unsqueeze(1)  # (B, 1, 112)

        # Project each of 8 agents onto 112 segments: (B, 8, 112)
        rel = pos.unsqueeze(2) - seg_a_f.unsqueeze(1)
        s_seg = (rel * tang_f.unsqueeze(1)).sum(dim=-1)
        d_seg = (rel * norm_f.unsqueeze(1)).sum(dim=-1)
        dist_sq = s_seg ** 2 + d_seg ** 2
        dist_sq = torch.where(valid_f, dist_sq, torch.full_like(dist_sq, 1e6))

        # Soft-min tropical attention over nearest micro-segments (differentiable across forks)
        w_seg = torch.softmax(-dist_sq / 16.0, dim=-1)  # (B, 8, 112)

        s_soft = (w_seg * s_seg).sum(dim=-1)
        d_soft = (w_seg * d_seg).sum(dim=-1)

        # Velocity projected onto weighted local tangent/normal
        t_agent = torch.einsum("bak,bkd->bad", w_seg, tang_f)
        n_agent = torch.einsum("bak,bkd->bad", w_seg, norm_f)
        vs_soft = (vel * t_agent).sum(dim=-1)
        vd_soft = (vel * n_agent).sum(dim=-1)

        return torch.stack([s_soft / 20.0, d_soft / 5.0, vs_soft / 15.0, vd_soft / 5.0], dim=-1)

    def encode_complex_bundle(self, x_hist: torch.Tensor, lanes: torch.Tensor) -> torch.Tensor:
        B = int(x_hist.shape[0])
        p2 = x_hist[:, -3].view(B, 8, 4)
        p1 = x_hist[:, -2].view(B, 8, 4)
        cur = x_hist[:, -1].view(B, 8, 4)

        frenet_cur = self.project_multi_segment_frenet(cur[..., :2], cur[..., 2:4], lanes)

        ego_cur, ego_p1, ego_p2 = cur[:, 0], p1[:, 0], p2[:, 0]
        vel_diff1 = ego_cur - ego_p1
        vel_diff2 = ego_p1 - ego_p2
        speed = torch.linalg.norm(ego_cur[:, 2:4], dim=-1, keepdim=True)
        accel_mag = torch.linalg.norm(vel_diff1[:, 2:4], dim=-1, keepdim=True)

        h_ego = self.ego_enc(torch.cat([
            ego_cur, vel_diff1, vel_diff1[:, 2:4] - vel_diff2[:, 2:4], speed, accel_mag, frenet_cur[:, 0]
        ], dim=-1))

        # Continuous Complex Collision-Cone Gate: captures lateral cut-ins & longitudinal closing
        rel_frenet = frenet_cur[:, 1:] - frenet_cur[:, :1]  # (B, 7, 4): [ds, dd, dvs, dvd]
        # Predicted lateral offset in 1.5s: dd + 1.5 * dvd
        future_lat = torch.abs(rel_frenet[..., 1] + 1.5 * rel_frenet[..., 3])
        cone_align = torch.exp(-0.5 * (future_lat / 0.8) ** 2)
        closing_rate = torch.sigmoid(-rel_frenet[..., 2] * 2.5)
        cone_gate = (0.35 + 0.65 * cone_align * closing_rate).unsqueeze(-1)

        nbr_pos = cur[:, 1:, :2]
        pair_dist = torch.linalg.norm(nbr_pos.unsqueeze(2) - nbr_pos.unsqueeze(1), dim=-1)
        cluster_weights = 1.0 / (pair_dist < 4.5).float().sum(dim=-1, keepdim=True)

        h_nbr = self.nbr_enc(torch.cat([cur[:, 1:], cur[:, 1:] - p1[:, 1:], rel_frenet], dim=-1)) * cone_gate * cluster_weights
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
    model = MultiSegmentComplexFrenetWorldModel(trop_fp16, 256, 8, 0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=1e-4)
    epochs = 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    print(f"Training Approach H+ (Multi-Segment Complex Frenet Fan + Collision-Cone CUDA) on {torch.cuda.get_device_name(0)}...")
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

    print("\n=== APPROACH H+: MULTI-SEGMENT COMPLEX FRENET + COLLISION CONE CUDA ===")
    print(f"Ours (Approach H+): Soft-Fan z=s+id + Minkowski 8-Gen | "
          f"Ego ADE: {err[:, :, 0].mean().item():5.3f} m | "
          f"Ego FDE: {err[:, -1, 0].mean().item():5.3f} m | "
          f"All ADE: {err.mean().item():5.3f} m | Latency: {ms:6.3f} ms")


if __name__ == "__main__":
    main()
