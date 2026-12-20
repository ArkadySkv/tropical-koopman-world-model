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

class MinkowskiTropicalBundleDPlus(nn.Module):
    def __init__(self, cuda_ext, latent_dim: int = 256, num_generators: int = 8, grid_scale: float = 0.2):
        super().__init__()
        self.cuda_ext = cuda_ext
        self.latent_dim = latent_dim
        self.num_generators = num_generators
        self.grid_scale = grid_scale

        self.ego_enc = nn.Sequential(
            nn.Linear(12, 96),
            nn.GELU(),
            nn.Linear(96, 96),
        )
        self.nbr_enc = nn.Sequential(
            nn.Linear(8, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        self.edge_proj = nn.Linear(64, 96)
        self.scene_proj = nn.Sequential(
            nn.Linear(96 + 7 * 64, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        # Tropical Lane Tangent & Chamber Encoder: uses waypoints (16) + tangent vectors (14) + min distance (1) = 31D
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

    def encode_minkowski_bundle(self, x_hist: torch.Tensor, lanes: torch.Tensor) -> torch.Tensor:
        B = int(x_hist.shape[0])
        p2 = x_hist[:, -3].view(B, 8, 4)
        p1 = x_hist[:, -2].view(B, 8, 4)
        cur = x_hist[:, -1].view(B, 8, 4)

        ego_cur, ego_p1, ego_p2 = cur[:, 0], p1[:, 0], p2[:, 0]
        vel_diff1 = ego_cur - ego_p1
        vel_diff2 = ego_p1 - ego_p2
        speed = torch.linalg.norm(ego_cur[:, 2:4], dim=-1, keepdim=True)
        accel_mag = torch.linalg.norm(vel_diff1[:, 2:4], dim=-1, keepdim=True)
        h_ego = self.ego_enc(torch.cat([
            ego_cur, vel_diff1, vel_diff1[:, 2:4] - vel_diff2[:, 2:4], speed, accel_mag
        ], dim=-1))

        nbr_pos = cur[:, 1:, :2]
        pair_dist = torch.linalg.norm(nbr_pos.unsqueeze(2) - nbr_pos.unsqueeze(1), dim=-1)
        cluster_weights = 1.0 / (pair_dist < 4.5).float().sum(dim=-1, keepdim=True)

        pos = cur[..., :2]
        u = torch.floor(pos[..., 0] * self.grid_scale)
        v = torch.floor(pos[..., 1] * self.grid_scale)
        w = torch.floor((pos[..., 0] - pos[..., 1]) * self.grid_scale)
        l_dist = (torch.abs(u[:, 1:] - u[:, :1])
                  + torch.abs(v[:, 1:] - v[:, :1])
                  + torch.abs(w[:, 1:] - w[:, :1]))
        active_edge = (l_dist <= 2.0).float().unsqueeze(-1)

        h_nbr = self.nbr_enc(torch.cat([cur[:, 1:], cur[:, 1:] - p1[:, 1:]], dim=-1)) * active_edge * cluster_weights
        swarm_msg = self.edge_proj(h_nbr).sum(dim=1) / (cluster_weights.sum(dim=1) + 1e-6)
        z_base = self.scene_proj(torch.cat([h_ego + swarm_msg, h_nbr.reshape(B, -1)], dim=-1))

        # Extract lane tangents (direction vectors along road curvature) + tropical min distance to ego
        lanes_norm = lanes / 25.0  # (B, 16, 8, 2)
        tangents = (lanes[:, :, 1:, :] - lanes[:, :, :-1, :]).reshape(B, 16, 14) / 5.0
        min_dist = torch.linalg.norm(lanes_norm, dim=-1).amin(dim=-1, keepdim=True)  # (B, 16, 1)
        lane_feat = torch.cat([lanes_norm.reshape(B, 16, 16), tangents, min_dist], dim=-1)  # (B, 16, 31)

        h_lanes = self.lane_hyperplane(lane_feat)
        lane_w = torch.softmax(self.lane_attn(h_lanes), dim=1)
        lane_ctx = (h_lanes * lane_w).sum(dim=1)
        return z_base + 0.5 * self.lane_gate(lane_ctx)

    def rollout(self, x_hist: torch.Tensor, lanes: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = int(x_hist.shape[0])
        cur = x_hist[:, -1].view(B, 8, 4)
        z = self.encode_minkowski_bundle(x_hist, lanes)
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
        z = self.encode_minkowski_bundle(x_hist, lanes)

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
    model = MinkowskiTropicalBundleDPlus(trop_fp16, 256, 8, 0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=1e-4)
    epochs = 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    print(f"Training Approach D+ (Tropical Lane Tangents + Minkowski 8-Gen CUDA) on {torch.cuda.get_device_name(0)}...")
    for _ in range(epochs):
        model.train()
        for bx, bl, by in train_loader:
            bx, bl, by = bx.to(device), bl.to(device), by.to(device)
            pred = model.rollout(bx, bl, horizon=30)
            p4, y4 = pred.view(-1, 30, 8, 4), by.view(-1, 30, 8, 4)
            loss = 2.0 * torch.nn.functional.smooth_l1_loss(p4[:, :, 0], y4[:, :, 0]) + torch.nn.functional.smooth_l1_loss(p4[:, :, 1:], y4[:, :, 1:])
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
        print(f"\n=== APPROACH D+ FINAL RESULT (nuPlan-mini, 1,024 Val Scenarios) ===")
        print(f"Ours (Approach D+): Minkowski 8-Gen + Lane Tangents | Ego ADE: {err[:, :, 0].mean().item():5.3f} m | Ego FDE: {err[:, -1, 0].mean().item():5.3f} m | All ADE: {err.mean().item():5.3f} m | Latency: {ms:6.3f} ms")

if __name__ == "__main__":
    main()
