"""
Real-World Benchmark on nuPlan-mini (5,120 scenarios, 3.0s horizon @ 10Hz):
Compares:
  1. Baseline: Autoregressive MLP World Model (FP32)
  2. Baseline: Classical Matrix Deep Koopman (Lusch et al., 2018) - O(d^2)
  3. Approach 1 (Original O(1)): Bitwise Tropical Lattice Overlay (STE Quantized + XOR/Shift)
  4. Approach 2: Sliced Tropical Simplicial Koopman (Dynamic Simplex Pruning + Max-Plus)
"""
import time
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MLPWorldModel(nn.Module):
    def __init__(self, state_dim: int = 32, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, state_dim),
        )

    def rollout(self, x_hist: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        cur = x_hist[:, -1]
        preds = []
        for _ in range(horizon):
            cur = cur + self.net(cur)
            preds.append(cur)
        return torch.stack(preds, dim=1)

class MatrixDeepKoopman(nn.Module):
    def __init__(self, state_dim: int = 32, latent_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim * 2, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.K = nn.Linear(latent_dim, latent_dim, bias=False)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, state_dim),
        )

    def rollout(self, x_hist: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        inp = torch.cat([x_hist[:, -1], x_hist[:, -1] - x_hist[:, -2]], dim=-1)
        z = self.encoder(inp)
        preds = []
        for _ in range(horizon):
            z = self.K(z)
            preds.append(self.decoder(z))
        return torch.stack(preds, dim=1)

# Approach 1 (Original O(1) Bitwise Lattice Overlay with Straight-Through Estimator)
class BitwiseO1TropicalLatticeModel(nn.Module):
    def __init__(self, state_dim: int = 32, latent_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim * 2, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.register_buffer("lattice_mask", torch.randint(1, 31, (latent_dim,), dtype=torch.int32))
        self.lattice_bias = nn.Parameter(torch.randn(latent_dim) * 0.02)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, state_dim),
        )

    def bitwise_lattice_step(self, z: torch.Tensor) -> torch.Tensor:
        # Quantize to integer lattice cells & perform O(1) bitwise XOR/shift overlay
        z_scaled = torch.clamp(z * 16.0, -127.0, 127.0)
        z_int = z_scaled.round().to(torch.int32)
        z_overlay = ((z_int ^ self.lattice_mask) >> 1).to(torch.float32) / 16.0
        # Straight-Through Estimator (STE) preserves gradients while executing O(1) bitwise overlay
        z_ste = z + (z_overlay - z).detach()
        return torch.maximum(z_ste + self.lattice_bias, z_ste)

    def rollout(self, x_hist: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        inp = torch.cat([x_hist[:, -1], x_hist[:, -1] - x_hist[:, -2]], dim=-1)
        z = self.encoder(inp)
        preds = []
        for _ in range(horizon):
            z = self.bitwise_lattice_step(z)
            preds.append(self.decoder(z))
        return torch.stack(preds, dim=1)

# Approach 2 (Sliced Tropical Simplicial Koopman)
class SlicedTropicalSimplicialKoopman(nn.Module):
    def __init__(self, state_dim: int = 32, latent_dim: int = 256, num_simplices: int = 16):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_simplices = num_simplices
        self.slice_dim = latent_dim // num_simplices
        self.encoder = nn.Sequential(
            nn.Linear(state_dim * 2, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.k_plus = nn.Parameter(torch.randn(latent_dim) * 0.02)
        self.k_minus = nn.Parameter(torch.randn(latent_dim) * 0.02)
        self.simplex_gate = nn.Linear(latent_dim, num_simplices)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, state_dim),
        )

    def rollout(self, x_hist: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = x_hist.shape[0]
        inp = torch.cat([x_hist[:, -1], x_hist[:, -1] - x_hist[:, -2]], dim=-1)
        z = self.encoder(inp)
        gate_scores = torch.sigmoid(self.simplex_gate(z))
        active_mask = (gate_scores >= gate_scores.median(dim=-1, keepdim=True).values).float()
        expanded_mask = active_mask.unsqueeze(-1).expand(B, self.num_simplices, self.slice_dim).reshape(B, self.latent_dim)

        preds = []
        for _ in range(horizon):
            z_trop = torch.maximum(z + self.k_plus, z - self.k_minus)
            z = z + expanded_mask * (z_trop - z)
            preds.append(self.decoder(z))
        return torch.stack(preds, dim=1)

def train_and_eval(model: nn.Module, name: str, train_loader, val_x, val_y, epochs: int = 15):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            loss = torch.nn.functional.smooth_l1_loss(model.rollout(bx, horizon=30), by)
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

        ego_ade = dist_err[:, :, 0].mean().item()
        ego_fde = dist_err[:, -1, 0].mean().item()
        all_ade = dist_err.mean().item()

    print(f"{name:<40} | Ego ADE: {ego_ade:5.3f} m | Ego FDE: {ego_fde:5.3f} m | All ADE: {all_ade:5.3f} m | Latency: {ms_infer:6.3f} ms")

def main():
    data = torch.load("dataset/nuplan_mini_trajectories.pt")
    flat = data.reshape(data.shape[0], 40, 32)
    X, Y = flat[:, :10], flat[:, 10:]
    train_loader = DataLoader(TensorDataset(X[:4096], Y[:4096]), batch_size=128, shuffle=True)
    val_x, val_y = X[4096:], Y[4096:]

    print(f"=== nuPlan-mini 3.0s Benchmark on {torch.cuda.get_device_name(0)} ===")
    for seed, cls, label in [
        (42, lambda: MLPWorldModel(32, 256), "1. Baseline: Autoregressive MLP"),
        (42, lambda: MatrixDeepKoopman(32, 256), "2. Baseline: Matrix Deep Koopman"),
        (42, lambda: BitwiseO1TropicalLatticeModel(32, 256), "3. Approach 1: Bitwise O(1) Lattice"),
        (42, lambda: SlicedTropicalSimplicialKoopman(32, 256, 16), "4. Approach 2: Sliced Tropical Koopman"),
    ]:
        torch.manual_seed(seed)
        train_and_eval(cls(), label, train_loader, val_x, val_y)

if __name__ == "__main__":
    main()
