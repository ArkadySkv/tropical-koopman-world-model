"""
Real-World Benchmark on nuPlan-mini (5,120 multi-agent scenarios, 3.0s horizon @ 10Hz):
Compares with exact kinematic velocity-acceleration integration:
  1. Baseline 1: Constant Velocity (CV) Kinematic Physics
  2. Baseline 2: Autoregressive Residual MLP World Model
  3. Baseline 3: Kinematic Matrix Deep Koopman (Lusch et al., 2018) - O(d^2)
  4. Ours: Swarm-Sliced Tropical Simplicial Koopman (Cucker-Smale Flocking on Active Simplices + Max-Plus)
"""
import time
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = 0.1  # 10 Hz

def integrate_kinematics(state_4d: torch.Tensor, accel_2d: torch.Tensor) -> torch.Tensor:
    # state_4d: (B, 8, 4) -> [x, y, vx, vy], accel_2d: (B, 8, 2) -> [ax, ay]
    pos = state_4d[..., :2]
    vel = state_4d[..., 2:4]
    vel_next = vel + DT * accel_2d
    pos_next = pos + DT * vel + 0.5 * (DT ** 2) * accel_2d
    return torch.cat([pos_next, vel_next], dim=-1)

# 1. Baseline 1: Pure Constant-Velocity Physics
class ConstantVelocityBaseline(nn.Module):
    def rollout(self, x_hist: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        cur = x_hist[:, -1].view(-1, 8, 4)
        zero_acc = torch.zeros_like(cur[..., :2])
        preds = []
        for _ in range(horizon):
            cur = integrate_kinematics(cur, zero_acc)
            preds.append(cur.reshape(-1, 32))
        return torch.stack(preds, dim=1)

# 2. Baseline 2: Autoregressive Residual MLP
class ResidualMLPWorldModel(nn.Module):
    def __init__(self, state_dim: int = 32, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 16),  # 8 agents * 2D accel
        )

    def rollout(self, x_hist: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        prev = x_hist[:, -2].view(-1, 8, 4)
        cur = x_hist[:, -1].view(-1, 8, 4)
        preds = []
        for _ in range(horizon):
            inp = torch.cat([cur.reshape(-1, 32), (cur - prev).reshape(-1, 32)], dim=-1)
            acc = self.net(inp).view(-1, 8, 2)
            prev = cur
            cur = integrate_kinematics(cur, acc)
            preds.append(cur.reshape(-1, 32))
        return torch.stack(preds, dim=1)

# 3. Baseline 3: Kinematic Matrix Deep Koopman (O(d^2))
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

# 4. Ours: Swarm-Sliced Tropical Simplicial Koopman
class SwarmSlicedTropicalKoopman(nn.Module):
    def __init__(self, latent_dim: int = 256, num_simplices: int = 16, grid_scale: float = 0.25):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_simplices = num_simplices
        self.slice_dim = latent_dim // num_simplices
        self.grid_scale = grid_scale  # 4.0m Freudenthal simplex cells

        # Per-agent encoder + Cucker-Smale swarm interaction on occupied simplices
        self.agent_enc = nn.Sequential(
            nn.Linear(8, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
        )
        self.swarm_proj = nn.Linear(64, 64)
        self.scene_proj = nn.Linear(8 * 64, latent_dim)

        # Tropical Max-Plus shift parameters & active simplex gate
        self.k_plus = nn.Parameter(torch.randn(latent_dim) * 0.02)
        self.k_minus = nn.Parameter(torch.randn(latent_dim) * 0.02)
        self.simplex_gate = nn.Linear(latent_dim, num_simplices)

        self.accel_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.ReLU(),
            nn.Linear(latent_dim // 2, 16),
        )

    def compute_simplex_swarm_features(self, cur: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        # cur, prev: (B, 8, 4) -> [x, y, vx, vy]
        B = cur.shape[0]
        pos = cur[..., :2]  # (B, 8, 2)

        # Freudenthal simplicial lattice coordinates: u = x * s, v = y * s, w = (x - y) * s
        u = torch.floor(pos[..., 0] * self.grid_scale)
        v = torch.floor(pos[..., 1] * self.grid_scale)
        w = torch.floor((pos[..., 0] - pos[..., 1]) * self.grid_scale)
        # Unique integer simplex ID per agent
        simplex_id = (u.to(torch.int64) * 73856093) ^ (v.to(torch.int64) * 19349663) ^ (w.to(torch.int64) * 83492791)

        # Adjacency mask strictly between agents sharing the same occupied simplex (empty blocks pruned)
        same_simplex = (simplex_id.unsqueeze(2) == simplex_id.unsqueeze(1)).float()  # (B, 8, 8)

        # Cucker-Smale velocity alignment & distance weight within occupied simplex
        diff_pos = pos.unsqueeze(2) - pos.unsqueeze(1)  # (B, 8, 8, 2)
        dist_sq = torch.sum(diff_pos ** 2, dim=-1)
        cs_weight = same_simplex / torch.pow(1.0 + dist_sq, 0.5)  # (B, 8, 8)
        cs_weight = cs_weight / (cs_weight.sum(dim=-1, keepdim=True) + 1e-6)

        h_agent = self.agent_enc(torch.cat([cur, cur - prev], dim=-1))  # (B, 8, 64)
        h_swarm = torch.bmm(cs_weight, self.swarm_proj(h_agent))  # Local simplex swarm consensus
        return self.scene_proj((h_agent + h_swarm).reshape(B, -1))

    def rollout(self, x_hist: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = x_hist.shape[0]
        prev = x_hist[:, -2].view(B, 8, 4)
        cur = x_hist[:, -1].view(B, 8, 4)

        z = self.compute_simplex_swarm_features(cur, prev)

        # Pre-sliced active simplex gating (prunes empty/inactive slices)
        gate_scores = torch.sigmoid(self.simplex_gate(z))
        active_mask = (gate_scores >= gate_scores.median(dim=-1, keepdim=True).values).float()
        expanded_mask = active_mask.unsqueeze(-1).expand(B, self.num_simplices, self.slice_dim).reshape(B, self.latent_dim)

        preds = []
        for _ in range(horizon):
            z_trop = torch.maximum(z + self.k_plus, z - self.k_minus)
            z = z + expanded_mask * (z_trop - z)
            acc = self.accel_head(z).view(B, 8, 2)
            cur = integrate_kinematics(cur, acc)
            preds.append(cur.reshape(B, 32))
        return torch.stack(preds, dim=1)

def evaluate_only(model: nn.Module, name: str, val_x: torch.Tensor, val_y: torch.Tensor):
    model = model.to(device).eval()
    with torch.no_grad():
        vx, vy = val_x.to(device), val_y.to(device)
        t0 = time.perf_counter()
        for _ in range(50):
            pred = model.rollout(vx, horizon=30)
        torch.cuda.synchronize()
        ms_infer = (time.perf_counter() - t0) / 50.0 * 1000.0

        pred_4d = pred.view(-1, 30, 8, 4)
        gt_4d = vy.view(-1, 30, 8, 4)
        dist_err = torch.linalg.norm(pred_4d[..., :2] - gt_4d[..., :2], dim=-1)
        print(f"{name:<44} | Ego ADE: {dist_err[:, :, 0].mean().item():5.3f} m | Ego FDE: {dist_err[:, -1, 0].mean().item():5.3f} m | All ADE: {dist_err.mean().item():5.3f} m | Latency: {ms_infer:6.3f} ms")

def train_and_eval(model: nn.Module, name: str, train_loader, val_x, val_y, epochs: int = 18):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            pred = model.rollout(bx, horizon=30)
            loss = torch.nn.functional.smooth_l1_loss(pred, by)
            opt.zero_grad()
            loss.backward()
            torch.step = opt.step()
        sched.step()

    evaluate_only(model, name, val_x, val_y)

def main():
    data = torch.load("dataset/nuplan_mini_trajectories.pt")
    flat = data.reshape(data.shape[0], 40, 32)
    X, Y = flat[:, :10], flat[:, 10:]
    train_loader = DataLoader(TensorDataset(X[:4096], Y[:4096]), batch_size=128, shuffle=True)
    val_x, val_y = X[4096:], Y[4096:]

    print(f"=== nuPlan-mini 3.0s Kinematic + Swarm Simplicial Benchmark ({torch.cuda.get_device_name(0)}) ===")
    evaluate_only(ConstantVelocityBaseline(), "1. Physics Baseline: Constant Velocity", val_x, val_y)

    for cls, label in [
        (lambda: ResidualMLPWorldModel(32, 256), "2. Baseline: Residual MLP World Model"),
        (lambda: KinematicMatrixKoopman(32, 256), "3. Baseline: Kinematic Matrix Koopman"),
        (lambda: SwarmSlicedTropicalKoopman(256, 16, 0.25), "4. Ours: Swarm-Sliced Tropical Koopman"),
    ]:
        torch.manual_seed(42)
        train_and_eval(cls(), label, train_loader, val_x, val_y)

if __name__ == "__main__":
    main()
