"""
Approach F: Translation-Equivariant Tropical Hypersurface Slicing across All Agents.
Slices shared 4D road lane hypersurfaces and translates them into each vehicle's local
coordinate origin (pure Max-Plus shift L - p_i without noisy heading rotation), then evolves
all 8 agents via a shared Minkowski 8-Generator Bundle.
"""
import os
import sys
import time
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.tropical_minkowski_world_model import integrate_kinematics
from scripts.run_all_approaches_isolated import trop_fp16

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TropicalHypersurfaceAtlasModel(nn.Module):
    def __init__(self, cuda_ext, agent_dim: int = 128, num_generators: int = 8):
        super().__init__()
        self.cuda_ext = cuda_ext
        self.agent_dim = agent_dim

        # Per-agent kinematic encoder (translation-invariant velocities & accelerations)
        self.agent_kin_enc = nn.Sequential(
            nn.Linear(8, 64),
            nn.GELU(),
            nn.Linear(64, agent_dim),
        )

        # Tropical Lane Hypersurface Slicer (operates on shifted lane coordinates L - p_i)
        self.hypersurface_mlp = nn.Sequential(
            nn.Linear(16, 64),
            nn.ReLU(),
            nn.Linear(64, agent_dim),
        )
        self.slice_gate = nn.Linear(agent_dim, 1)

        # Cucker-Smale Swarm Interaction on relative positions/velocities
        self.swarm_mlp = nn.Sequential(
            nn.Linear(5, 64),
            nn.GELU(),
            nn.Linear(64, agent_dim),
        )

        self.norm = nn.LayerNorm(agent_dim)

        # Shared Minkowski Generators U (D, R) & V (R, D)
        self.U_trop = nn.Parameter(torch.randn(agent_dim, num_generators) * 0.04)
        self.V_trop = nn.Parameter(torch.randn(num_generators, agent_dim) * 0.04)
        self.trop_bias = nn.Parameter(torch.zeros(agent_dim))

        # Dedicated Ego & Neighbor Acceleration Heads
        self.ego_head = nn.Sequential(nn.Linear(agent_dim, 64), nn.GELU(), nn.Linear(64, 2))
        self.nbr_head = nn.Sequential(nn.Linear(agent_dim, 64), nn.GELU(), nn.Linear(64, 2))

    def encode_all_charts(self, x_hist: torch.Tensor, lanes: torch.Tensor) -> torch.Tensor:
        B = x_hist.shape[0]
        hist = x_hist.view(B, 10, 8, 4)
        cur, p1, p2 = hist[:, -1], hist[:, -2], hist[:, -3]

        pos = cur[..., :2]   # (B, 8, 2)
        vel = cur[..., 2:4]  # (B, 8, 2)
        acc1 = (vel - p1[..., 2:4]) / 0.1
        acc2 = (p1[..., 2:4] - p2[..., 2:4]) / 0.1
        jerk = (acc1 - acc2) / 0.1

        kin_feat = torch.cat([vel, acc1, jerk, acc1 - acc2], dim=-1)  # (B, 8, 8)
        h_kin = self.agent_kin_enc(kin_feat)  # (B, 8, D)

        # Pure Tropical Translation of shared road lane hypersurfaces to each agent's origin: L - p_i
        # lanes: (B, 16, 8, 2) -> shifted_lanes: (B, 8, 16, 8, 2)
        shifted_lanes = (lanes.unsqueeze(1) - pos[:, :, None, None, :]) / 25.0
        # Prune distant hypersurface slices (> 40m from agent i)
        lane_dist = torch.linalg.norm(shifted_lanes.mean(dim=3), dim=-1, keepdim=True)  # (B, 8, 16, 1)
        active_slice = (lane_dist < 1.6).float()

        h_surf = self.hypersurface_mlp(shifted_lanes.reshape(B, 8, 16, 16)) * active_slice
        w_surf = torch.softmax(self.slice_gate(h_surf), dim=2)
        h_map = (h_surf * w_surf).sum(dim=2)  # (B, 8, D)

        # Cucker-Smale Swarm Flocking across relative positions & velocities
        rel_pos = pos.unsqueeze(1) - pos.unsqueeze(2)  # (B, 8, 8, 2)
        rel_vel = vel.unsqueeze(1) - vel.unsqueeze(2)  # (B, 8, 8, 2)
        dist = torch.linalg.norm(rel_pos, dim=-1, keepdim=True)
        eye = 1.0 - torch.eye(8, device=x_hist.device).view(1, 8, 8, 1)
        cs_w = eye / (1.0 + (dist / 10.0) ** 2)

        h_swarm = (self.swarm_mlp(torch.cat([rel_pos / 20.0, rel_vel / 10.0, dist / 20.0], dim=-1)) * cs_w).sum(dim=2) / (cs_w.sum(dim=2) + 1e-6)
        return self.norm(h_kin + h_map + h_swarm)  # (B, 8, D)

    def rollout(self, x_hist: torch.Tensor, lanes: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = x_hist.shape[0]
        cur = x_hist[:, -1].view(B, 8, 4)
        z = self.encode_all_charts(x_hist, lanes).reshape(B * 8, self.agent_dim)

        preds = []
        for _ in range(horizon):
            z_mid = torch.amax(z.unsqueeze(-1) + self.U_trop.unsqueeze(0), dim=1)
            z_trop = torch.amax(z_mid.unsqueeze(-1) + self.V_trop.unsqueeze(0), dim=1)
            z = z + 0.25 * torch.tanh(z_trop + self.trop_bias - z)

            z_agents = z.view(B, 8, self.agent_dim)
            acc = torch.cat([self.ego_head(z_agents[:, :1]), self.nbr_head(z_agents[:, 1:])], dim=1)
            cur = integrate_kinematics(cur, acc)
            preds.append(cur.reshape(B, 32))
        return torch.stack(preds, dim=1)

    @torch.no_grad()
    def rollout_cuda_fp16(self, x_hist: torch.Tensor, lanes: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = int(x_hist.shape[0])
        cur = x_hist[:, -1].view(B, 8, 4)
        z = self.encode_all_charts(x_hist, lanes).reshape(B * 8, self.agent_dim)

        z_traj = self.cuda_ext.tropical_rollout_fp16_cuda(
            z.half().contiguous(),
            self.U_trop.half().contiguous(),
            self.V_trop.half().contiguous(),
            self.trop_bias.half().contiguous(),
            int(horizon),
            0.0,
        ).float().view(B, horizon, 8, self.agent_dim)

        acc_all = torch.cat([
            self.ego_head(z_traj[:, :, :1]),
            self.nbr_head(z_traj[:, :, 1:])
        ], dim=2)  # (B, H, 8, 2)

        dt = 0.1
        vel_seq = cur[:, :, 2:4].unsqueeze(1) + torch.cumsum(acc_all * dt, dim=1)
        vel_prev = torch.cat([cur[:, :, 2:4].unsqueeze(1), vel_seq[:, :-1]], dim=1)
        pos_seq = cur[:, :, :2].unsqueeze(1) + torch.cumsum(vel_prev * dt + 0.5 * (dt ** 2) * acc_all, dim=1)
        return torch.cat([pos_seq, vel_seq], dim=-1).reshape(B, horizon, 32)

def main():
    bundle = torch.load("dataset/nuplan_mini_with_lanes.pt")
    trajs, lanes = bundle["trajectories"], bundle["lanes"]
    flat = trajs.reshape(trajs.shape[0], 40, 32)
    X, Y = flat[:, :10], flat[:, 10:]

    train_loader = DataLoader(TensorDataset(X[:4096], lanes[:4096], Y[:4096]), batch_size=128, shuffle=True)
    val_x, val_lanes, val_y = X[4096:].to(device), lanes[4096:].to(device), Y[4096:].to(device)

    torch.manual_seed(42)
    model = TropicalHypersurfaceAtlasModel(trop_fp16, agent_dim=128, num_generators=8).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    print(f"Training Approach F (Translation-Equivariant Tropical Hypersurface Atlas) on {torch.cuda.get_device_name(0)}...")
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
        print(f"\n=== APPROACH F: TRANSLATION-EQUIVARIANT HYPERSURFACE ATLAS (nuPlan-mini) ===")
        print(f"Ego ADE  : {err[:, :, 0].mean().item():5.3f} m  (vs. 2.239 m VectorNet Transformer)")
        print(f"Ego FDE  : {err[:, -1, 0].mean().item():5.3f} m  (vs. 6.441 m VectorNet Transformer)")
        print(f"All ADE  : {err.mean().item():5.3f} m  (vs. 0.567 m VectorNet Transformer)")
        print(f"Latency  : {ms:6.3f} ms  (Fused FP16 CUDA Kernel across all 8 agents)")

if __name__ == "__main__":
    main()
