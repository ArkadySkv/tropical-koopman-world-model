import os
import sys
import time
import torch
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.run_all_approaches_isolated import trop_fp16
from models.tropical_minkowski_world_model import VectorNetTransformerPlanner, MapMatrixDeepKoopman
from scripts.train_approach_d_plus import MinkowskiTropicalBundleDPlus

device = torch.device("cuda")

def bench_latency(fn, vx, vl, use_fp16=False, iters=100):
    with torch.no_grad():
        for _ in range(15):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                _ = fn(vx[:256], vl[:256], 30)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                pred = fn(vx, vl, 30)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / iters * 1000.0
    return ms, pred.float()

def eval_metrics(pred, vy):
    p4, y4 = pred.view(-1, 30, 8, 4), vy.view(-1, 30, 8, 4)
    err = torch.linalg.norm(p4[..., :2] - y4[..., :2], dim=-1)
    return err[:, :, 0].mean().item(), err[:, -1, 0].mean().item(), err.mean().item()

def train_model(model, train_loader, epochs=25):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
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
    return model

def main():
    bundle = torch.load("dataset/nuplan_mini_with_lanes.pt")
    trajs, lanes = bundle["trajectories"], bundle["lanes"]
    flat = trajs.reshape(trajs.shape[0], 40, 32)
    X, Y = flat[:, :10], flat[:, 10:]
    train_loader = DataLoader(TensorDataset(X[:4096], lanes[:4096], Y[:4096]), batch_size=128, shuffle=True)
    vx, vl, vy = X[4096:].to(device), lanes[4096:].to(device), Y[4096:].to(device)

    print("=== 1. SOTA BASELINES: FP32 vs FP16 (AMP) LATENCY & ACCURACY ===")
    for name, cls_fn in [
        ("Kinematic Matrix Koopman + Map", lambda: MapMatrixDeepKoopman(256)),
        ("VectorNet Multi-Agent Transformer", lambda: VectorNetTransformerPlanner(128)),
    ]:
        torch.manual_seed(42)
        m = train_model(cls_fn(), train_loader, epochs=25)
        ms32, pred32 = bench_latency(m.rollout, vx, vl, use_fp16=False)
        ade32, fde32, all32 = eval_metrics(pred32, vy)
        ms16, pred16 = bench_latency(m.rollout, vx, vl, use_fp16=True)
        ade16, fde16, all16 = eval_metrics(pred16, vy)
        print(f"{name:<35} | FP32: {ms32:5.3f} ms (ADE {ade32:.3f}, FDE {fde32:.3f}) | FP16: {ms16:5.3f} ms (ADE {ade16:.3f}, FDE {fde16:.3f})")

    print("\n=== 2. EXTREME-RAY ABLATION R in {4, 8, 16} (APPROACH D+, FP16 CUDA) ===")
    for R in (4, 8, 16):
        torch.manual_seed(42)
        m = train_model(MinkowskiTropicalBundleDPlus(trop_fp16, 256, R, 0.2), train_loader, epochs=28)
        ms_cuda, pred_cuda = bench_latency(m.rollout_cuda_fp16, vx, vl, use_fp16=False)
        ade, fde, all_ade = eval_metrics(pred_cuda, vy)
        print(f"Approach D+ (R = {R:<2} Extreme Rays)   | Ego ADE: {ade:.3f} m | Ego FDE: {fde:.3f} m | All ADE: {all_ade:.3f} m | Latency: {ms_cuda:5.3f} ms")

if __name__ == "__main__":
    main()
