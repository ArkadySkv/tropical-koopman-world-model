"""
Fast & High-Accuracy Benchmark on nuPlan-mini (5,120 scenarios, 3.0s @ 10Hz):
Eliminates 4D VRAM cache allocation via Tropical Rank-4 Edge-Lattice Factorization
+ Dedicated Ego-Anchor Residual Fiber.
"""
import time
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = 0.1

def integrate_kinematics(state_4d: torch.Tensor, accel_2d: torch.Tensor) -> torch.Tensor:
    pos = state_4d[..., :2]
    vel = state_4d[..., 2:4]
    vel_next = vel + DT * accel_2d
    pos_next = pos + DT * vel + 0.5 * (DT ** 2) * accel_2d
    return torch.cat([pos_next, vel_next], dim=-1)

class KinematicMatrixKoopman(nn.Module):
    def __init__(self, state_dim: int = 32, latent_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim * 2, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.K = nn.Linear(latent_dim, latent_dim, bias=False)
        self.accel_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.GELU(),
            nn.Linear(latent_dim // 2, 16),
        )

    def rollout(self, x_hist: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        cur = x_hist[:, -1].view(-1, 8, 4)
        inp = torch.cat([x_hist[:, -1], x_hist[:, -1] - x_hist[:, -2]], dim=-1)
        z = self.encoder(inp)
        preds = []
        for _ in range(horizon):
            z = self.K(z)
            acc = self.accel_head(z).view(-1, 8, 2)
            cur = integrate_kinematics(cur, acc)
            preds.append(cur.reshape(-1, 32))
        return torch.stack(preds, dim=1)

# V3: Zero-4D-Cache Tropical Rank-4 Edge-Lattice Koopman + Ego Anchor Fiber
class TropicalEdgeLatticeKoopmanV3(nn.Module):
    def __init__(self, latent_dim: int = 256, rank: int = 8, grid_scale: float = 0.2):
        super().__init__()
        self.latent_dim = latent_dim
        self.rank = rank
        self.grid_scale = grid_scale

        # Edge-based swarm encoder: uses 1D/2D simplex edge closing rates instead of full 4D boxes
        self.ego_enc = nn.Sequential(
            nn.Linear(12, 96),  # [x, y, vx, vy, dx, dy, dvx, dvy, d2x, d2y, speed, yaw_rate]
            nn.GELU(),
            nn.Linear(96, 96),
        )
        self.neighbor_enc = nn.Sequential(
            nn.Linear(8, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        self.edge_proj = nn.Linear(64, 96)
        self.scene_proj = nn.Sequential(
            nn.Linear(96 + 7 * 64, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        # Low-rank Tropical Max-Plus Operator: U (D, R) and V (R, D) -> O(D * R) with zero 4D allocations!
        self.U_trop = nn.Parameter(torch.randn(latent_dim, rank) * 0.04)
        self.V_trop = nn.Parameter(torch.randn(rank, latent_dim) * 0.04)
        self.trop_bias = nn.Parameter(torch.zeros(latent_dim))

        # Dedicated Ego Acceleration Head + Neighbor Acceleration Head
        self.ego_accel = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        self.nbr_accel = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 14),
        )

    def encode_scene(self, x_hist: torch.Tensor) -> torch.Tensor:
        B = x_hist.shape[0]
        p2 = x_hist[:, -3].view(B, 8, 4)
        p1 = x_hist[:, -2].view(B, 8, 4)
        cur = x_hist[:, -1].view(B, 8, 4)

        # Ego 12D kinematic features (including 2nd-order acceleration)
        ego_cur, ego_p1, ego_p2 = cur[:, 0], p1[:, 0], p2[:, 0]
        vel_diff1 = ego_cur - ego_p1
        vel_diff2 = ego_p1 - ego_p2
        speed = torch.linalg.norm(ego_cur[:, 2:4], dim=-1, keepdim=True)
        accel_mag = torch.linalg.norm(vel_diff1[:, 2:4], dim=-1, keepdim=True)
        h_ego = self.ego_enc(torch.cat([ego_cur, vel_diff1, vel_diff1[:, 2:4] - vel_diff2[:, 2:4], speed, accel_mag], dim=-1))

        # Simplicial lattice edge filtering for 7 neighbors
        pos = cur[..., :2]
        u = torch.floor(pos[..., 0] * self.grid_scale)
        v = torch.floor(pos[..., 1] * self.grid_scale)
        w = torch.floor((pos[..., 0] - pos[..., 1]) * self.grid_scale)
        l_dist = (
            torch.abs(u[:, 1:] - u[:, :1])
            + torch.abs(v[:, 1:] - v[:, :1])
            + torch.abs(w[:, 1:] - w[:, :1])
        )
        active_edge = (l_dist <= 2.0).float().unsqueeze(-1)  # (B, 7, 1)

        h_nbr = self.neighbor_enc(torch.cat([cur[:, 1:], cur[:, 1:] - p1[:, 1:]], dim=-1)) * active_edge
        swarm_msg = self.edge_proj(h_nbr).mean(dim=1)
        return self.scene_proj(torch.cat([h_ego + swarm_msg, h_nbr.reshape(B, -1)], dim=-1))

    def tropical_step(self, z: torch.Tensor) -> torch.Tensor:
        # Rank-R Tropical Max-Plus composition: z_mid_r = max_d(z_d + U_dr), z_next_d = max_r(z_mid_r + V_rd)
        # Strictly O(B * D * R) = O(256 * 8) with zero 4D tensor allocation!
        z_mid = torch.amax(z.unsqueeze(-1) + self.U_trop.unsqueeze(0), dim=1)       # (B, R)
        z_trop = torch.amax(z_mid.unsqueeze(-1) + self.V_trop.unsqueeze(0), dim=1)  # (B, D)
        return z + 0.25 * torch.tanh(z_trop + self.trop_bias - z)

    def rollout(self, x_hist: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = x_hist.shape[0]
        cur = x_hist[:, -1].view(B, 8, 4)
        z = self.encode_scene(x_hist)

        preds = []
        for _ in range(horizon):
            z = self.tropical_step(z)
            acc = torch.cat([self.ego_accel(z).unsqueeze(1), self.nbr_accel(z).view(B, 7, 2)], dim=1)
            cur = integrate_kinematics(cur, acc)
            preds.append(cur.reshape(B, 32))
        return torch.stack(preds, dim=1)

def train_and_eval(model: nn.Module, name: str, train_loader, val_x, val_y, epochs: int = 20):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            pred = model.rollout(bx, horizon=30)
            pred_4d = pred.view(-1, 30, 8, 4)
            by_4d = by.view(-1, 30, 8, 4)
            loss = 2.0 * torch.nn.functional.smooth_l1_loss(pred_4d[:, :, 0], by_4d[:, :, 0]) + torch.nn.functional.smooth_l1_loss(pred_4d[:, :, 1:], by_4d[:, :, 1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        vx, vy = val_x.to(device), val_y.to(device)
        for _ in range(15):
            _ = model.rollout(vx[:256], horizon=30)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(50):
            pred = model.rollout(vx, horizon=30)
        torch.cuda.synchronize()
        ms_infer = (time.perf_counter() - t0) / 50.0 * 1000.0

        pred_4d = pred.view(-1, 30, 8, 4)
        gt_4d = vy.view(-1, 30, 8, 4)
        dist_err = torch.linalg.norm(pred_4d[..., :2] - gt_4d[..., :2], dim=-1)
        print(f"{name:<46} | Ego ADE: {dist_err[:, :, 0].mean().item():5.3f} m | Ego FDE: {dist_err[:, -1, 0].mean().item():5.3f} m | All ADE: {dist_err.mean().item():5.3f} m | Latency: {ms_infer:6.3f} ms")

def main():
    data = torch.load("dataset/nuplan_mini_trajectories.pt")
    flat = data.reshape(data.shape[0], 40, 32)
    X, Y = flat[:, :10], flat[:, 10:]
    train_loader = DataLoader(TensorDataset(X[:4096], Y[:4096]), batch_size=128, shuffle=True)
    val_x, val_y = X[4096:], Y[4096:]

    print(f"=== nuPlan-mini V3 Benchmark: Tropical Rank-8 Edge-Lattice ({torch.cuda.get_device_name(0)}) ===")
    for cls, label in [
        (lambda: KinematicMatrixKoopman(32, 256), "1. Baseline: Kinematic Matrix Koopman O(d^2)"),
        (lambda: TropicalEdgeLatticeKoopmanV3(256, 8, 0.2), "2. Ours: Tropical Edge-Lattice Koopman V3"),
    ]:
        torch.manual_seed(42)
        train_and_eval(cls(), label, train_loader, val_x, val_y)

if __name__ == "__main__":
    main()
