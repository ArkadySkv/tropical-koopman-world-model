import os
import sys
import time
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.run_all_approaches_isolated import trop_fp16
from models.tropical_minkowski_world_model import (
    VectorNetTransformerPlanner,
    RectifiedFlowPlanner,
    MapMatrixDeepKoopman,
    MinkowskiTropicalBundleWorldModel,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_and_eval(model: nn.Module, name: str, train_loader, val_x, val_lanes, val_y,
                   epochs: int = 25, is_flow: bool = False, use_cuda: bool = False):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        model.train()
        for bx, bl, by in train_loader:
            bx, bl, by = bx.to(device), bl.to(device), by.to(device)
            if is_flow:
                loss = model.flow_loss(bx, bl, by)
            else:
                pred = model.rollout(bx, bl, horizon=30)
                p4, y4 = pred.view(-1, 30, 8, 4), by.view(-1, 30, 8, 4)
                loss = (2.5 * torch.nn.functional.smooth_l1_loss(p4[:, :, 0], y4[:, :, 0])
                        + torch.nn.functional.smooth_l1_loss(p4[:, :, 1:], y4[:, :, 1:]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    fn = model.rollout_cuda_fp16 if use_cuda else model.rollout
    with torch.no_grad():
        vx, vl, vy = val_x.to(device), val_lanes.to(device), val_y.to(device)
        for _ in range(15):
            _ = fn(vx[:256], vl[:256], 30)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(100):
            pred = fn(vx, vl, 30)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 100.0 * 1000.0

        p4, y4 = pred.view(-1, 30, 8, 4), vy.view(-1, 30, 8, 4)
        err = torch.linalg.norm(p4[..., :2] - y4[..., :2], dim=-1)
        print(f"{name:<54} | Ego ADE: {err[:, :, 0].mean().item():5.3f} m | "
              f"Ego FDE: {err[:, -1, 0].mean().item():5.3f} m | "
              f"All ADE: {err.mean().item():5.3f} m | Latency: {ms:6.3f} ms")


def main():
    bundle = torch.load("dataset/nuplan_mini_with_lanes.pt")
    trajs = bundle["trajectories"]
    lanes = bundle["lanes"]
    flat = trajs.reshape(trajs.shape[0], 40, 32)
    X, Y = flat[:, :10], flat[:, 10:]
    train_loader = DataLoader(TensorDataset(X[:4096], lanes[:4096], Y[:4096]), batch_size=128, shuffle=True)
    val_x, val_lanes, val_y = X[4096:], lanes[4096:], Y[4096:]

    print(f"\n=== SOTA MAP-GUIDED BENCHMARK ON nuPlan-mini ({torch.cuda.get_device_name(0)}) ===")

    benchmarks = [
        (lambda: VectorNetTransformerPlanner(128), "1. SOTA: Multi-Agent + Lane Transformer O(N^2)", False, False),
        (lambda: RectifiedFlowPlanner(256, 4), "2. SOTA: Rectified Flow Matching Planner", True, False),
        (lambda: MapMatrixDeepKoopman(256), "3. SOTA: Kinematic Matrix Koopman + Map O(d^2)", False, False),
        (lambda: MinkowskiTropicalBundleWorldModel(trop_fp16, 256, 4, 0.2), "4. Ours (Approach D): Minkowski 4-Gen + Map CUDA", False, True),
    ]
    for fn_cls, label, is_flow, use_cuda in benchmarks:
        torch.manual_seed(42)
        train_and_eval(fn_cls(), label, train_loader, val_x, val_lanes, val_y,
                       epochs=25, is_flow=is_flow, use_cuda=use_cuda)


if __name__ == "__main__":
    main()
