import os
import sys
import time
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.tropical_atlas_world_model import TropicalAtlasWorldModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    bundle = torch.load("dataset/nuplan_mini_with_lanes.pt")
    trajs = bundle["trajectories"]
    lanes = bundle["lanes"]
    flat = trajs.reshape(trajs.shape[0], 40, 32)
    X, Y = flat[:, :10], flat[:, 10:]

    train_loader = DataLoader(TensorDataset(X[:4096], lanes[:4096], Y[:4096]), batch_size=128, shuffle=True)
    val_x, val_lanes, val_y = X[4096:].to(device), lanes[4096:].to(device), Y[4096:].to(device)

    torch.manual_seed(42)
    model = TropicalAtlasWorldModel(agent_dim=64, rank=8).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 25
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    print(f"Training Approach E (Agent-Centric Tropical Atlas Gluing) for {epochs} epochs on {torch.cuda.get_device_name(0)}...")
    for ep in range(epochs):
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
            _ = model.rollout(val_x[:256], val_lanes[:256], 30)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(100):
            pred = model.rollout(val_x, val_lanes, 30)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 100.0 * 1000.0

        p4, y4 = pred.view(-1, 30, 8, 4), val_y.view(-1, 30, 8, 4)
        err = torch.linalg.norm(p4[..., :2] - y4[..., :2], dim=-1)
        print(f"\n=== APPROACH E: AGENT-CENTRIC TROPICAL ATLAS GLUING (nuPlan-mini) ===")
        print(f"Ego ADE  : {err[:, :, 0].mean().item():5.3f} m  (vs. 2.239 m VectorNet Transformer)")
        print(f"Ego FDE  : {err[:, -1, 0].mean().item():5.3f} m  (vs. 6.441 m VectorNet Transformer)")
        print(f"All ADE  : {err.mean().item():5.3f} m  (vs. 0.567 m VectorNet Transformer)")
        print(f"Latency  : {ms:6.3f} ms  (PyTorch Eager before FP16 CUDA fusion)")

if __name__ == "__main__":
    main()
