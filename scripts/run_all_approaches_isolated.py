import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""
Isolated Evaluation of All Approaches on nuPlan-mini (5,120 scenarios, 3.0s @ 10Hz):
  1. Constant Velocity (Pure Physics Baseline)
  2. Autoregressive Residual MLP World Model
  3. Kinematic Matrix Deep Koopman (O(d^2) cuBLAS)
  4. Approach A: Swarm-Sliced Tropical Koopman V2 (4D cache allocation)
  5. Approach B: Tropical Rank-8 Edge-Lattice V3 (PyTorch Eager)
  6. Approach C: Tropical Rank-8 Edge-Lattice V3 + ZigZag Cluster Contraction + Fused FP16 CUDA Kernel
"""
import time
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.cpp_extension import load

from scripts.train_nuplan_swarm_tropical import ConstantVelocityBaseline, ResidualMLPWorldModel, integrate_kinematics
from scripts.train_nuplan_swarm_v2 import TropicalSimplicialSwarmKoopmanV2
from scripts.train_nuplan_swarm_v3 import KinematicMatrixKoopman, TropicalEdgeLatticeKoopmanV3

trop_fp16 = load(
    name="tropical_v3_fused_cuda",
    sources=["csrc/tropical_v3_fused.cu"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

device = torch.device("cuda")


# Approach C: ZigZag Persistent Swarm Cluster Contraction + Fused FP16 CUDA Kernel
class ZigZagTropicalCUDAWorldModel(TropicalEdgeLatticeKoopmanV3):
    def __init__(self, latent_dim: int = 256, rank: int = 8, grid_scale: float = 0.2, cluster_thresh: float = 4.5):
        super().__init__(latent_dim, rank, grid_scale)
        self.cluster_thresh = cluster_thresh

    def encode_zigzag_swarm(self, x_hist: torch.Tensor) -> torch.Tensor:
        B = x_hist.shape[0]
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

        # ZigZag Persistence Cluster Contraction: merge dense neighbor convoys (< cluster_thresh) into 1 super-edge
        nbr_pos = cur[:, 1:, :2]  # (B, 7, 2)
        pair_dist = torch.linalg.norm(nbr_pos.unsqueeze(2) - nbr_pos.unsqueeze(1), dim=-1)  # (B, 7, 7)
        cluster_adj = (pair_dist < self.cluster_thresh).float()
        cluster_weights = 1.0 / cluster_adj.sum(dim=-1, keepdim=True)  # Inverse cluster multiplicity

        pos = cur[..., :2]
        u = torch.floor(pos[..., 0] * self.grid_scale)
        v = torch.floor(pos[..., 1] * self.grid_scale)
        w = torch.floor((pos[..., 0] - pos[..., 1]) * self.grid_scale)
        l_dist = (torch.abs(u[:, 1:] - u[:, :1])
                  + torch.abs(v[:, 1:] - v[:, :1])
                  + torch.abs(w[:, 1:] - w[:, :1]))
        active_edge = (l_dist <= 2.0).float().unsqueeze(-1)

        h_nbr = self.neighbor_enc(torch.cat([cur[:, 1:], cur[:, 1:] - p1[:, 1:]], dim=-1)) * active_edge * cluster_weights
        swarm_msg = self.edge_proj(h_nbr).sum(dim=1) / (cluster_weights.sum(dim=1) + 1e-6)
        return self.scene_proj(torch.cat([h_ego + swarm_msg, h_nbr.reshape(B, -1)], dim=-1))

    def rollout(self, x_hist: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = x_hist.shape[0]
        cur = x_hist[:, -1].view(B, 8, 4)
        z = self.encode_zigzag_swarm(x_hist)

        preds = []
        for _ in range(horizon):
            z = self.tropical_step(z)
            acc = torch.cat([self.ego_accel(z).unsqueeze(1), self.nbr_accel(z).view(B, 7, 2)], dim=1)
            cur = integrate_kinematics(cur, acc)
            preds.append(cur.reshape(B, 32))
        return torch.stack(preds, dim=1)

    @torch.no_grad()
    def rollout_fast_cuda(self, x_hist: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = x_hist.shape[0]
        cur = x_hist[:, -1].view(B, 8, 4)
        z = self.encode_zigzag_swarm(x_hist)

        z_traj = trop_fp16.tropical_rollout_fp16_cuda(
            z.half().contiguous(),
            self.U_trop.half().contiguous(),
            self.V_trop.half().contiguous(),
            self.trop_bias.half().contiguous(),
            horizon,
            0.12,
        ).float()

        z_flat = z_traj.reshape(B * horizon, self.latent_dim)
        acc_all = torch.cat([
            self.ego_accel(z_flat).unsqueeze(1),
            self.nbr_accel(z_flat).view(B * horizon, 7, 2)
        ], dim=1).view(B, horizon, 8, 2)

        dt = 0.1
        vel_seq = cur[:, :, 2:4].unsqueeze(1) + torch.cumsum(acc_all * dt, dim=1)
        vel_prev = torch.cat([cur[:, :, 2:4].unsqueeze(1), vel_seq[:, :-1]], dim=1)
        pos_seq = cur[:, :, :2].unsqueeze(1) + torch.cumsum(vel_prev * dt + 0.5 * (dt ** 2) * acc_all, dim=1)
        return torch.cat([pos_seq, vel_seq], dim=-1).reshape(B, horizon, 32)


def run_benchmark(model: nn.Module, name: str, train_loader, val_x, val_y,
                  train_epochs: int = 20, use_cuda_fast: bool = False):
    model = model.to(device)
    if train_epochs > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_epochs)
        for _ in range(train_epochs):
            model.train()
            for bx, by in train_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model.rollout(bx, horizon=30)
                p4, y4 = pred.view(-1, 30, 8, 4), by.view(-1, 30, 8, 4)
                loss = (2.0 * torch.nn.functional.smooth_l1_loss(p4[:, :, 0], y4[:, :, 0])
                        + torch.nn.functional.smooth_l1_loss(p4[:, :, 1:], y4[:, :, 1:]))
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()

    model.eval()
    fn = model.rollout_fast_cuda if use_cuda_fast else model.rollout
    with torch.no_grad():
        vx, vy = val_x.to(device), val_y.to(device)
        for _ in range(15):
            _ = fn(vx[:256], 30)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(100):
            pred = fn(vx, 30)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 100.0 * 1000.0

        p4, y4 = pred.view(-1, 30, 8, 4), vy.view(-1, 30, 8, 4)
        err = torch.linalg.norm(p4[..., :2] - y4[..., :2], dim=-1)
        print(f"{name:<52} | Ego ADE: {err[:, :, 0].mean().item():5.3f} m | "
              f"Ego FDE: {err[:, -1, 0].mean().item():5.3f} m | "
              f"All ADE: {err.mean().item():5.3f} m | Latency: {ms:6.3f} ms")


def main():
    data = torch.load("dataset/nuplan_mini_trajectories.pt")
    flat = data.reshape(data.shape[0], 40, 32)
    X, Y = flat[:, :10], flat[:, 10:]
    train_loader = DataLoader(TensorDataset(X[:4096], Y[:4096]), batch_size=128, shuffle=True)
    val_x, val_y = X[4096:], Y[4096:]

    print(f"\n=== ISOLATED BENCHMARK OF ALL APPROACHES ON nuPlan-mini ({torch.cuda.get_device_name(0)}) ===")
    run_benchmark(ConstantVelocityBaseline(), "1. Physics Baseline: Constant Velocity", train_loader, val_x, val_y, train_epochs=0)

    configs = [
        (lambda: ResidualMLPWorldModel(32, 256), "2. Baseline: Autoregressive Residual MLP", False),
        (lambda: KinematicMatrixKoopman(32, 256), "3. Baseline: Kinematic Matrix Koopman O(d^2)", False),
        (lambda: TropicalSimplicialSwarmKoopmanV2(256, 16, 0.2), "4. Approach A: Swarm-Sliced Tropical V2 (4D)", False),
        (lambda: TropicalEdgeLatticeKoopmanV3(256, 8, 0.2), "5. Approach B: Tropical Edge-Lattice V3 (PyTorch)", False),
        (lambda: ZigZagTropicalCUDAWorldModel(256, 8, 0.2, 4.5), "6. Approach C: ZigZag Swarm + Warp-FP16 EarlyExit", True),
    ]
    for fn_cls, label, fast_cuda in configs:
        torch.manual_seed(42)
        run_benchmark(fn_cls(), label, train_loader, val_x, val_y, train_epochs=20, use_cuda_fast=fast_cuda)

if __name__ == "__main__":
    main()
