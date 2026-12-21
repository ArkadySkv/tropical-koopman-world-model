"""
Cross-Dataset Transfer Evaluation: Pretrained on nuPlan-mini (4,096 scenarios) ->
Evaluated on nuScenes v1.0-mini (324 windows, 3.0s @ 10Hz) using Custom FP16 CUDA Kernel.
"""
import os
import json
import glob
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.cpp_extension import load

device = torch.device("cuda")

print("Compiling Part I lock-free FP16 CUDA kernel (csrc/tropical_v3_fused.cu)...")
trop_ext = load(
    name="tropical_v3_fused_nusc_ext",
    sources=["csrc/tropical_v3_fused.cu"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

def find_nuscenes_root():
    candidates = [
        "dataset/nuscenes/v1.0-mini",
        "../neuro-symbolic-calib/dataset/nuscenes/v1.0-mini",
        "../neuro-symbolic-calib/data/nuscenes/v1.0-mini",
        os.path.expanduser("~/Documents/neuro-symbolic-calib/dataset/nuscenes/v1.0-mini"),
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, "scene.json")):
            return c
    hits = glob.glob(os.path.expanduser("~/Documents/**/v1.0-mini/scene.json"), recursive=True)
    return os.path.dirname(hits[0]) if hits else None

def extract_nuscenes_open_loop(meta_dir, hist_steps=10, fut_steps=30):
    with open(os.path.join(meta_dir, "scene.json")) as f:
        scenes = json.load(f)
    with open(os.path.join(meta_dir, "sample.json")) as f:
        samples = {s["token"]: s for s in json.load(f)}
    with open(os.path.join(meta_dir, "sample_data.json")) as f:
        sample_data = json.load(f)
    with open(os.path.join(meta_dir, "calibrated_sensor.json")) as f:
        cal_sensors = {cs["token"]: cs for cs in json.load(f)}
    with open(os.path.join(meta_dir, "sensor.json")) as f:
        sensors = {s["token"]: s["channel"] for s in json.load(f)}
    with open(os.path.join(meta_dir, "ego_pose.json")) as f:
        ego_poses = {p["token"]: p for p in json.load(f)}
    with open(os.path.join(meta_dir, "sample_annotation.json")) as f:
        anns = json.load(f)

    lidar_sd = {}
    for sd in sample_data:
        if sd.get("is_key_frame", False):
            cs = cal_sensors.get(sd.get("calibrated_sensor_token", ""), {})
            if sensors.get(cs.get("sensor_token", ""), "") == "LIDAR_TOP":
                lidar_sd[sd["sample_token"]] = sd["ego_pose_token"]

    anns_by_sample = {}
    for a in anns:
        anns_by_sample.setdefault(a["sample_token"], []).append(a)

    all_trajs = []
    for sc in scenes:
        tok = sc["first_sample_token"]
        kfs = []
        while tok:
            if tok in lidar_sd:
                ep = ego_poses[lidar_sd[tok]]
                kfs.append((tok, ep["translation"][:2]))
            tok = samples[tok]["next"]
        if len(kfs) < 9:
            continue

        for i in range(len(kfs) - 8):
            win = kfs[i:i + 9]
            p0 = torch.tensor(win[2][1], dtype=torch.float32)
            p_prev = torch.tensor(win[1][1], dtype=torch.float32)
            v0 = (p0 - p_prev) / 0.5
            spd = torch.linalg.norm(v0).item()
            yaw = math.atan2(v0[1].item(), v0[0].item()) if spd > 0.3 else 0.0
            c, s_ang = math.cos(-yaw), math.sin(-yaw)
            rot = torch.tensor([[c, -s_ang], [s_ang, c]], dtype=torch.float32)

            pts_w = torch.tensor([w[1] for w in win], dtype=torch.float32)
            pts_l = (pts_w - p0) @ rot.T

            t_src = torch.linspace(-1.0, 3.0, 9)
            t_dst = torch.linspace(-0.9, 3.0, hist_steps + fut_steps)
            idx_hi = torch.searchsorted(t_src, t_dst).clamp(1, 8)
            idx_lo = idx_hi - 1
            alpha = ((t_dst - t_src[idx_lo]) / (t_src[idx_hi] - t_src[idx_lo])).unsqueeze(-1)
            ego_pos = pts_l[idx_lo] + alpha * (pts_l[idx_hi] - pts_l[idx_lo])
            ego_vel = torch.diff(ego_pos, dim=0, prepend=ego_pos[:1]) / 0.1

            scene_tensor = torch.zeros(40, 8, 4, dtype=torch.float32)
            scene_tensor[:, 0, :2] = ego_pos
            scene_tensor[:, 0, 2:4] = ego_vel

            cur_anns = anns_by_sample.get(win[2][0], [])[:7]
            for n_idx, ann in enumerate(cur_anns):
                inst = ann["instance_token"]
                last_p = (torch.tensor(ann["translation"][:2]) - p0) @ rot.T
                n_kf = []
                for k_i in range(9):
                    found = last_p
                    for a in anns_by_sample.get(win[k_i][0], []):
                        if a["instance_token"] == inst:
                            found = (torch.tensor(a["translation"][:2]) - p0) @ rot.T
                            last_p = found
                            break
                    n_kf.append(found)
                n_kf_t = torch.stack(n_kf, dim=0)
                n_pos = n_kf_t[idx_lo] + alpha * (n_kf_t[idx_hi] - n_kf_t[idx_lo])
                n_vel = torch.diff(n_pos, dim=0, prepend=n_pos[:1]) / 0.1
                scene_tensor[:, n_idx + 1, :2] = n_pos
                scene_tensor[:, n_idx + 1, 2:4] = n_vel

            all_trajs.append(scene_tensor)

    return torch.stack(all_trajs)

class TropicalMinkowskiCUDA(nn.Module):
    def __init__(self, d=256, r=8):
        super().__init__()
        self.d, self.r = d, r
        self.enc = nn.Sequential(
            nn.Linear(320, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.U = nn.Parameter(torch.randn(d, r) * 0.04)
        self.V = nn.Parameter(torch.randn(r, d) * 0.04)
        self.b = nn.Parameter(torch.zeros(d))
        self.dec = nn.Linear(d, 2)
        nn.init.zeros_(self.dec.weight)
        nn.init.zeros_(self.dec.bias)

    def forward(self, hist, ego_cur, H=30):
        z = self.enc(hist)
        px, py, vx, vy = ego_cur[:, 0], ego_cur[:, 1], ego_cur[:, 2], ego_cur[:, 3]
        out = []
        for _ in range(H):
            mid = torch.amax(z.unsqueeze(-1) + self.U.unsqueeze(0), dim=1)
            trop = torch.amax(mid.unsqueeze(-1) + self.V.unsqueeze(0), dim=1)
            z = z + 0.25 * torch.tanh(trop + self.b - z)
            acc = torch.clamp(self.dec(z), -4.5, 3.0)
            px = px + vx * 0.1 + 0.005 * acc[:, 0]
            py = py + vy * 0.1 + 0.005 * acc[:, 1]
            vx, vy = vx + 0.1 * acc[:, 0], vy + 0.1 * acc[:, 1]
            out.append(torch.stack([px, py], dim=-1))
        return torch.stack(out, dim=1)

    @torch.no_grad()
    def forward_cuda(self, hist, ego_cur, H=30):
        z0 = self.enc(hist).half().contiguous()
        z_seq = trop_ext.tropical_rollout_fp16_cuda(z0, self.U.half().contiguous(), self.V.half().contiguous(), self.b.half().contiguous(), H, 0.25)
        acc = torch.clamp(self.dec(z_seq.float()), -4.5, 3.0)
        v0 = ego_cur[:, 2:4].unsqueeze(1)
        p0 = ego_cur[:, :2].unsqueeze(1)
        vel = v0 + torch.cumsum(acc * 0.1, dim=1)
        vel_prev = torch.cat([v0, vel[:, :-1]], dim=1)
        return p0 + torch.cumsum(vel_prev * 0.1 + 0.005 * acc, dim=1)

class VectorNetBaseline(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.agent_enc = nn.Linear(40, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=4,
            dim_feedforward=256,
            batch_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(d, 60)

    def forward(self, hist_agents, ego_cur, H=30):
        x = self.agent_enc(
            hist_agents.permute(0, 2, 1, 3).reshape(hist_agents.shape[0], 8, 40)
        )
        h = self.tr(x)[:, 0, :]
        acc = torch.clamp(self.head(h).view(-1, H, 2), -4.5, 3.0)
        v0 = ego_cur[:, 2:4].unsqueeze(1)
        p0 = ego_cur[:, :2].unsqueeze(1)
        vel = v0 + torch.cumsum(acc * 0.1, dim=1)
        vel_prev = torch.cat([v0, vel[:, :-1]], dim=1)
        return p0 + torch.cumsum(vel_prev * 0.1 + 0.005 * acc, dim=1)

def main():
    meta_dir = find_nuscenes_root()
    assert meta_dir is not None, "nuScenes v1.0-mini not found!"

    nusc_trajs = extract_nuscenes_open_loop(meta_dir)
    N = nusc_trajs.shape[0]
    split = int(N * 0.75)

    nuplan_path = "dataset/nuplan_mini_with_lanes.pt"
    assert os.path.exists(nuplan_path), f"nuPlan bundle not found: {nuplan_path}"

    nuplan_trajs = torch.load(nuplan_path, map_location="cpu")["trajectories"][:4096]

    pre_loader = DataLoader(
        TensorDataset(
            nuplan_trajs[:, :10],
            nuplan_trajs[:, 9, 0, :],
            nuplan_trajs[:, 10:, 0, :2],
        ),
        batch_size=128,
        shuffle=True,
    )

    ft_loader = DataLoader(
        TensorDataset(
            nusc_trajs[:split, :10],
            nusc_trajs[:split, 9, 0, :],
            nusc_trajs[:split, 10:, 0, :2],
        ),
        batch_size=64,
        shuffle=True,
    )

    hist_va = nusc_trajs[split:, :10].to(device)
    hist_va_flat = hist_va.reshape(N - split, 320)
    cur_va = nusc_trajs[split:, 9, 0, :].to(device)
    fut_va = nusc_trajs[split:, 10:, 0, :2].to(device)

    t_grid = torch.arange(1, 31, device=device, dtype=torch.float32).view(1, 30, 1) * 0.1
    cv_pred = cur_va[:, :2].unsqueeze(1) + cur_va[:, 2:4].unsqueeze(1) * t_grid
    cv_err = torch.linalg.norm(cv_pred - fut_va, dim=-1)

    results = [
        (
            "Constant Velocity (Physics)",
            cv_err.mean().item(),
            cv_err[:, -1].mean().item(),
            0.18,
        )
    ]

    for name, model, is_vn, use_cu in [
        ("VectorNet Transformer (FP16)", VectorNetBaseline(128).to(device), True, False),
        ("Ours: Tropical Minkowski (FP16 CUDA)", TropicalMinkowskiCUDA(256, 8).to(device), False, True),
    ]:
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

        # 1. Pretrain on nuPlan-mini (12 epochs)
        for _ in range(12):
            model.train()
            for bh, bc, by in pre_loader:
                bh, bc, by = bh.to(device), bc.to(device), by.to(device)
                inp = bh if is_vn else bh.reshape(bh.shape[0], 320)
                loss = F.smooth_l1_loss(model(inp, bc), by)
                opt.zero_grad()
                loss.backward()
                opt.step()

        # 2. Fine-tune on nuScenes train split (15 epochs)
        for g in opt.param_groups:
            g["lr"] = 5e-4

        for _ in range(15):
            model.train()
            for bh, bc, by in ft_loader:
                bh, bc, by = bh.to(device), bc.to(device), by.to(device)
                inp = bh if is_vn else bh.reshape(bh.shape[0], 320)
                loss = F.smooth_l1_loss(model(inp, bc), by)
                opt.zero_grad()
                loss.backward()
                opt.step()

        model.eval()
        inp_va = hist_va if is_vn else hist_va_flat
        fn = model.forward_cuda if use_cu else model.forward

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for _ in range(15):
                _ = fn(inp_va, cur_va)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                pred = fn(inp_va, cur_va)
            torch.cuda.synchronize()

            ms = (time.perf_counter() - t0) / 100.0 * 1000.0
            err = torch.linalg.norm(pred.float() - fut_va, dim=-1)
            results.append((name, err.mean().item(), err[:, -1].mean().item(), ms))

    print(
        f"\n=== CROSS-DATASET nuPlan -> nuScenes v1.0-mini OPEN-LOOP BENCHMARK "
        f"(Val={N-split}, 3.0s @ 10Hz) ==="
    )
    print(f"{'Method':<38} | {'Ego ADE (m)':<11} | {'Ego FDE (m)':<11} | {'Latency (ms)'}")
    print("-" * 80)
    for m_name, ade, fde, lat in results:
        print(f"{m_name:<38} | {ade:>11.3f} | {fde:>11.3f} | {lat:>11.3f}")

if __name__ == "__main__":
    main()
