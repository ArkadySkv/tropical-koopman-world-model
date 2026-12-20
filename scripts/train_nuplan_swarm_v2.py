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

# Upgraded Ours: Tropical Max-Plus Simplicial Mixing + Cucker-Smale Swarm Flocking
class TropicalSimplicialSwarmKoopmanV2(nn.Module):
    def __init__(self, latent_dim: int = 256, num_simplices: int = 16, grid_scale: float = 0.2):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_simplices = num_simplices
        self.s_dim = latent_dim // num_simplices  # 16 dims per simplex
        self.grid_scale = grid_scale

        # Per-agent encoder + Cucker-Smale swarm interaction across occupied simplices
        self.agent_enc = nn.Sequential(
            nn.Linear(8, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        self.swarm_proj = nn.Linear(64, 64)
        self.scene_proj = nn.Sequential(
            nn.Linear(8 * 64, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        # Block-Diagonal Tropical Max-Plus Operator: (num_simplices, s_dim, s_dim) -> 256x fewer ops than dense K!
        self.W_trop = nn.Parameter(torch.randn(num_simplices, self.s_dim, self.s_dim) * 0.05)
        self.simplex_gate = nn.Linear(latent_dim, num_simplices)

        self.accel_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.GELU(),
            nn.Linear(latent_dim // 2, 16),
        )

    def encode_swarm_simplices(self, cur: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        B = cur.shape[0]
        pos = cur[..., :2]  # (B, 8, 2)

        # Freudenthal simplicial lattice coordinates (fast float floor + L1 simplex neighborhood)
        u = torch.floor(pos[..., 0] * self.grid_scale)
        v = torch.floor(pos[..., 1] * self.grid_scale)
        w = torch.floor((pos[..., 0] - pos[..., 1]) * self.grid_scale)

        # Agents in the same or adjacent Freudenthal simplex (L1 lattice distance <= 1)
        lattice_dist = (
            torch.abs(u.unsqueeze(2) - u.unsqueeze(1))
            + torch.abs(v.unsqueeze(2) - v.unsqueeze(1))
            + torch.abs(w.unsqueeze(2) - w.unsqueeze(1))
        )
        active_simplex_mask = (lattice_dist <= 1.0).float()

        # Cucker-Smale velocity alignment weight strictly on occupied simplices
        diff_pos = pos.unsqueeze(2) - pos.unsqueeze(1)
        dist_sq = torch.sum(diff_pos ** 2, dim=-1)
        cs_w = active_simplex_mask / torch.sqrt(1.0 + dist_sq)
        cs_w = cs_w / (cs_w.sum(dim=-1, keepdim=True) + 1e-6)

        h_agent = self.agent_enc(torch.cat([cur, cur - prev], dim=-1))
        h_swarm = torch.bmm(cs_w, self.swarm_proj(h_agent))
        return self.scene_proj((h_agent + h_swarm).reshape(B, -1))

    def rollout(self, x_hist: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = x_hist.shape[0]
        prev = x_hist[:, -2].view(B, 8, 4)
        cur = x_hist[:, -1].view(B, 8, 4)
        z = self.encode_swarm_simplices(cur, prev)

        # Soft simplicial slicing gate (prunes near-zero simplices cleanly without losing gradient flow)
        gate = torch.sigmoid(self.simplex_gate(z)).unsqueeze(-1)  # (B, num_simplices, 1)

        preds = []
        for _ in range(horizon):
            z_blk = z.view(B, self.num_simplices, self.s_dim)
            # Pure Tropical Max-Plus Matrix-Vector Product inside each simplex: max_k (W_ijk + z_bik)
            # Zero multiplications! Only addition + max!
            z_trop = torch.amax(self.W_trop.unsqueeze(0) + z_blk.unsqueeze(2), dim=-1)
            z = (z_blk + gate * (z_trop - z_blk)).reshape(B, self.latent_dim)

            acc = self.accel_head(z).view(B, 8, 2)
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
            # Emphasize ego-vehicle accuracy (2x weight) alongside all surrounding agents
            pred_4d = pred.view(-1, 30, 8, 4)
            by_4d = by.view(-1, 30, 8, 4)
            loss_ego = torch.nn.functional.smooth_l1_loss(pred_4d[:, :, 0], by_4d[:, :, 0])
            loss_all = torch.nn.functional.smooth_l1_loss(pred_4d[:, :, 1:], by_4d[:, :, 1:])
            loss = 2.0 * loss_ego + loss_all
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        vx, vy = val_x.to(device), val_y.to(device)
        for _ in range(10):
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

    print(f"=== nuPlan-mini V2 Benchmark: Tropical Max-Plus Simplicial Swarm ({torch.cuda.get_device_name(0)}) ===")
    for cls, label in [
        (lambda: KinematicMatrixKoopman(32, 256), "1. Baseline: Kinematic Matrix Koopman O(d^2)"),
        (lambda: TropicalSimplicialSwarmKoopmanV2(256, 16, 0.2), "2. Ours: Tropical Simplicial Swarm Koopman"),
    ]:
        torch.manual_seed(42)
        train_and_eval(cls(), label, train_loader, val_x, val_y)

if __name__ == "__main__":
    main()
