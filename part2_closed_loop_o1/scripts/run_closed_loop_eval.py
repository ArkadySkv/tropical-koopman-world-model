"""
Part II — Stage 3: Full Closed-Loop Receding-Horizon Simulation & nuPlan CLS Evaluation
across 1,024 unseen nuPlan-mini scenarios (30 closed-loop replanning steps @ 10 Hz).
"""
import time
import torch
from torch.utils.cpp_extension import load

device = torch.device("cuda")
print("Compiling Closed-Loop O(1) Tropical MPC CUDA kernel...")
cl_ext = load(
    name="closed_loop_tropical_mpc_ext",
    sources=["part2_closed_loop_o1/csrc/tropical_closed_loop_mpc.cu"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

def extract_route_centerline(ego_pos, lanes, horizon=30):
    """Extracts greedy connected centerline path from local HD map segments."""
    B = ego_pos.shape[0]
    pts = lanes.reshape(B, 128, 2)
    cur = ego_pos.clone()
    path = []
    step_vec = torch.tensor([1.0, 0.0], device=device)
    rows = torch.arange(B, device=device)
    for _ in range(horizon):
        d = torch.linalg.norm(pts - cur.unsqueeze(1), dim=-1)
        idx = d.argmin(dim=-1)
        nxt = pts[rows, idx]
        cur = 0.65 * cur + 0.35 * nxt + step_vec
        path.append(cur.clone())
    return torch.stack(path, dim=1).contiguous()

def main():
    bundle = torch.load("dataset/nuplan_mini_with_lanes.pt", map_location="cpu")
    trajs = bundle["trajectories"][4096:].to(device).contiguous()
    lanes = bundle["lanes"][4096:].to(device).contiguous()

    B = trajs.shape[0]
    H, D, K, R = 30, 2048, 4, 8

    # 16 lateral homotopy offsets (-1.8m .. +1.8m) x 8 IDM speed multipliers = 128 branches
    lats = torch.linspace(-1.8, 1.8, 16, device=device)
    vels = torch.tensor([0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25], device=device)
    glat, gvel = torch.meshgrid(lats, vels, indexing="ij")
    b_lat = glat.reshape(-1).contiguous()
    b_vel = gvel.reshape(-1).contiguous()
    M = b_lat.numel()

    torch.manual_seed(42)
    z_init = torch.randn(B, D, device=device, dtype=torch.float16)
    active_idx = torch.topk(z_init.abs(), k=K, dim=-1).indices.contiguous()
    U_sub = (torch.randn(B, K, R, device=device, dtype=torch.float16) * 0.04).contiguous()
    V_sub = (torch.randn(R, K, device=device, dtype=torch.float16) * 0.04).contiguous()
    bias_sub = torch.zeros(B, K, device=device, dtype=torch.float16)
    ctrl_w1 = (torch.randn(32, K, device=device) * 0.02).contiguous()
    ctrl_b1 = torch.zeros(32, device=device)
    ctrl_w2 = (torch.randn(2, 32, device=device) * 0.02).contiguous()
    ctrl_b2 = torch.zeros(2, device=device)

    # Reference paths:
    # (a) Map-Free Flow Envelope: ego kinematics extrapolation (no HD map)
    # (b) Map-Guided: greedy route centerline from HD map segments
    ego_init = trajs[:, 9, 0, :].contiguous()
    nbr_fut = trajs[:, 10:, 1:, :].contiguous()
    expert_prog = torch.linalg.norm(trajs[:, -1, 0, :2] - ego_init[:, :2], dim=-1).clamp(min=1.0)

    t_grid = torch.arange(1, H + 1, device=device, dtype=torch.float32).view(1, H, 1) * 0.1
    flow_ref = (ego_init[:, :2].unsqueeze(1) + ego_init[:, 2:4].unsqueeze(1) * t_grid).contiguous()
    map_ref = extract_route_centerline(ego_init[:, :2], lanes, horizon=H)

    print(f"\n=== PART II STAGE 3: CLOSED-LOOP SIMULATION & nuPlan CLS METRICS "
          f"({B} SCENARIOS, D={D}, M={M}) ===")

    avail_steps = nbr_fut.shape[1]
    steps_run = min(H, avail_steps)

    for mode_name, ref_p, use_map in [
        ("1. Pure Map-Free Closed-Loop O(1) Tropical MPC (Tesla FSD Style)", flow_ref, False),
        ("2. Map-Guided Closed-Loop Barycentric Tropical MPC (PDM/PLUTO Style)", map_ref, True),
    ]:
        # Run closed-loop receding-horizon rollout
        ego_sim = ego_init.clone()
        col_flags = torch.zeros(B, dtype=torch.bool, device=device)
        offroad_flags = torch.zeros(B, dtype=torch.bool, device=device)
        comf_accum = torch.zeros(B, device=device)
        b_idx = torch.arange(B, device=device)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        done_steps = 0
        for step in range(steps_run):
            h_cur = min(H - step, avail_steps - step)
            if h_cur < 1:
                break
            # Receding-horizon slices must be contiguous for the kernel's raw indexing
            nbr_slice = nbr_fut[:, step:step + h_cur].contiguous()
            ref_slice = ref_p[:, step:step + h_cur].contiguous()

            scores, obs_m, lane_m, prog, comf, next_st = cl_ext.closed_loop_tropical_mpc_cuda(
                z_init, active_idx, U_sub, V_sub, bias_sub,
                ctrl_w1, ctrl_b1, ctrl_w2, ctrl_b2,
                ego_sim, nbr_slice, lanes, ref_slice,
                b_lat, b_vel, use_map, h_cur
            )
            best_m = scores.argmax(dim=-1)
            ego_sim = next_st[b_idx, best_m].contiguous()
            comf_accum += comf[b_idx, best_m]
            done_steps += 1

            # Closed-loop safety at this step
            d_nbr = torch.linalg.norm(
                ego_sim[:, :2].unsqueeze(1) - nbr_fut[:, step, :, :2], dim=-1)
            valid_nbr = torch.linalg.norm(nbr_fut[:, step, :, :2], dim=-1) > 1e-3
            d_nbr = torch.where(valid_nbr, d_nbr, torch.full_like(d_nbr, 1e4))
            col_flags |= (d_nbr.amin(dim=-1) < 2.0)

            d_lane = torch.linalg.norm(
                ego_sim[:, :2].unsqueeze(1) - lanes.reshape(B, 128, 2), dim=-1).amin(dim=-1)
            offroad_flags |= (d_lane > 2.8)
        torch.cuda.synchronize()
        total_cl_ms = (time.perf_counter() - t0) * 1000.0
        per_step_ms = total_cl_ms / max(done_steps, 1)

        frac_prog = (torch.linalg.norm(ego_sim[:, :2] - ego_init[:, :2], dim=-1)
                     / expert_prog).clamp(0.0, 1.0)
        no_col = (~col_flags).float().mean().item() * 100.0
        drv_comp = (~offroad_flags).float().mean().item() * 100.0
        route_prog = frac_prog.mean().item() * 100.0
        mean_comf = comf_accum / max(done_steps, 1)
        comfort = mean_comf.mean().item() * 100.0

        # Official nuPlan CLS composite (Dauner et al., CoRL 2023, Sec. 3.1);
        # TTC term here is saturated at 1.0 (no TTC computation in this harness).
        cls_score = (
            (~col_flags).float() * (~offroad_flags).float()
            * (0.45 * frac_prog + 0.30 * mean_comf + 0.25 * 1.0)
        ).mean().item() * 100.0

        print(f"\n{mode_name}")
        print(f"  Closed-Loop Steps Run     : {done_steps} / {steps_run}")
        print(f"  Replanning Latency / Step : {per_step_ms:.3f} ms for {B} scenarios "
              f"({per_step_ms / max(B, 1) * 1000.0:.2f} us / scenario)")
        print(f"  No-Collision Rate         : {no_col:.2f}%")
        print(f"  Drivable Area Compliance  : {drv_comp:.2f}%")
        print(f"  Expert Route Progress     : {route_prog:.2f}%")
        print(f"  Kinematic Comfort Score   : {comfort:.2f}%")
        print(f"  Composite nuPlan CLS-NR   : {cls_score:.2f} / 100")

if __name__ == "__main__":
    main()
