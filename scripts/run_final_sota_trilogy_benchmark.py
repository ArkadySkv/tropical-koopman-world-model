"""
Final Unified SOTA Benchmark on nuPlan-mini with Real UTM Road Maps (5,120 scenarios, 3.0s @ 10Hz):
Evaluates:
  1. SOTA Baseline 1: VectorNet Multi-Agent + Lane Transformer (O(N^2))
  2. SOTA Baseline 2: Rectified Flow Matching Planner (Liu et al., ICLR 2023)
  3. SOTA Baseline 3: Kinematic Matrix Deep Koopman + Map (O(d^2) cuBLAS)
  4. Negative Control (Approach E): Heading-Rotating Agent Charts
  5. Ours (Approach D): Minkowski 4-Generator Bundle + Map CUDA
  6. Ours (Approach F): Translation-Equivariant Tropical Hypersurface Atlas + Fused FP16 CUDA
"""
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
from models.tropical_atlas_world_model import TropicalAtlasWorldModel
from scripts.train_nuplan_approach_f import TropicalHypersurfaceAtlasModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate_model(model: nn.Module, name: str, train_loader, val_x, val_lanes, val_y, epochs: int = 25, is_flow: bool = False, cuda_fn_name: str | None = None):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=1e-4)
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
                loss = 2.0 * torch.nn.functional.smooth_l1_loss(p4[:, :, 0], y4[:, :, 0]) + torch.nn.functional.smooth_l1_loss(p4[:, :, 1:], y4[:, :, 1:])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    infer_fn = getattr(model, cuda_fn_name) if cuda_fn_name else model.rollout
    with torch.no_grad():
        vx, vl, vy = val_x.to(device), val_lanes.to(device), val_y.to(device)
        for _ in range(15):
            _ = infer_fn(vx[:256], vl[:256], 30)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(100):
            pred = infer_fn(vx, vl, 30)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 100.0 * 1000.0

        p4, y4 = pred.view(-1, 30, 8, 4), vy.view(-1, 30, 8, 4)
        err = torch.linalg.norm(p4[..., :2] - y4[..., :2], dim=-1)
        print(f"{name:<56} | Ego ADE: {err[:, :, 0].mean().item():5.3f} m | Ego FDE: {err[:, -1, 0].mean().item():5.3f} m | All ADE: {err.mean().item():5.3f} m | Latency: {ms:6.3f} ms")

def main():
    bundle = torch.load("dataset/nuplan_mini_with_lanes.pt")
    trajs, lanes = bundle["trajectories"], bundle["lanes"]
    assert lanes.abs().max().item() > 1.0, "Run scripts/extract_nuplan_lanes.py first to populate real UTM lanes!"

    flat = trajs.reshape(trajs.shape[0], 40, 32)
    X, Y = flat[:, :10], flat[:, 10:]
    train_loader = DataLoader(TensorDataset(X[:4096], lanes[:4096], Y[:4096]), batch_size=128, shuffle=True)
    val_x, val_lanes, val_y = X[4096:], lanes[4096:], Y[4096:]

    print(f"\n=== FINAL UNIFIED SOTA BENCHMARK ON nuPlan-mini ({torch.cuda.get_device_name(0)}) ===")
    suite = [
        (lambda: VectorNetTransformerPlanner(128), "1. SOTA: VectorNet Multi-Agent + Lane Transformer", False, None),
        (lambda: RectifiedFlowPlanner(256, 4), "2. SOTA: Rectified Flow Matching Planner", True, None),
        (lambda: MapMatrixDeepKoopman(256), "3. SOTA: Kinematic Matrix Deep Koopman + Map", False, None),
        (lambda: TropicalAtlasWorldModel(64, 8), "4. Neg-Control (Approach E): Heading-Rotated Charts", False, None),
        (lambda: MinkowskiTropicalBundleWorldModel(trop_fp16, 256, 8, 0.2), "5. Ours (Approach D): Minkowski 4-Gen + Map CUDA", False, "rollout_cuda_fp16"),
        (lambda: TropicalHypersurfaceAtlasModel(trop_fp16, 128, 8), "6. Ours (Approach F): Hypersurface Atlas + FP16 CUDA", False, "rollout_cuda_fp16"),
    ]
    for cls_fn, title, is_flow, cuda_method in suite:
        torch.manual_seed(42)
        evaluate_model(cls_fn(), title, train_loader, val_x, val_lanes, val_y, epochs=25, is_flow=is_flow, cuda_fn_name=cuda_method)

if __name__ == "__main__":
    main()
