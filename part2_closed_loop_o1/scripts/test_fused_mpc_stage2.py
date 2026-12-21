import time
import torch
from torch.utils.cpp_extension import load

device = torch.device("cuda")
print("Compiling Fused O(1) Tropical Residuated MPC CUDA kernel...")
mpc_ext = load(
    name="tropical_mpc_fused_ext",
    sources=["part2_closed_loop_o1/csrc/tropical_mpc_fused.cu"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


def main():
    bundle = torch.load("dataset/nuplan_mini_with_lanes.pt")
    trajs = bundle["trajectories"][4096:].to(device).contiguous()
    lanes = bundle["lanes"][4096:].to(device).contiguous()
    B, H, D, K, R = 1024, 30, 2048, 4, 8

    ego_cur = trajs[:, 9, 0, :].contiguous()
    nbr_fut = trajs[:, 10:, 1:, :].contiguous()

    # 8 lateral homotopy offsets x 8 longitudinal acceleration profiles = 64 candidates
    lat_vals = torch.tensor([-1.8, -1.2, -0.6, -0.2, 0.2, 0.6, 1.2, 1.8], device=device)
    lon_vals = torch.tensor([-4.0, -2.5, -1.2, -0.3, 0.3, 1.0, 1.8, 2.5], device=device)
    glat, glon = torch.meshgrid(lat_vals, lon_vals, indexing="ij")
    branch_lat = glat.reshape(-1).contiguous()
    branch_lon = glon.reshape(-1).contiguous()
    M = branch_lat.numel()

    torch.manual_seed(42)
    z_init = torch.randn(B, D, device=device, dtype=torch.float16)
    active_idx = torch.topk(z_init.abs(), k=K, dim=-1).indices.contiguous()
    U_sub = (torch.randn(B, K, R, device=device, dtype=torch.float16) * 0.04).contiguous()
    V_sub = (torch.randn(R, K, device=device, dtype=torch.float16) * 0.04).contiguous()
    bias_sub = torch.zeros(B, K, device=device, dtype=torch.float16)
    ctrl_w1 = (torch.randn(32, K, device=device) * 0.05).contiguous()
    ctrl_b1 = torch.zeros(32, device=device)
    ctrl_w2 = (torch.randn(2, 32, device=device) * 0.05).contiguous()
    ctrl_b2 = torch.zeros(2, device=device)

    # Warmup
    for _ in range(15):
        _ = mpc_ext.fused_tropical_mpc_cuda(
            z_init, active_idx, U_sub, V_sub, bias_sub,
            ctrl_w1, ctrl_b1, ctrl_w2, ctrl_b2,
            ego_cur, nbr_fut, lanes, branch_lat, branch_lon, H
        )
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(100):
        scores, obs_m, lane_m, prog, cand_trajs = mpc_ext.fused_tropical_mpc_cuda(
            z_init, active_idx, U_sub, V_sub, bias_sub,
            ctrl_w1, ctrl_b1, ctrl_w2, ctrl_b2,
            ego_cur, nbr_fut, lanes, branch_lat, branch_lon, H
        )
        best_m = scores.argmax(dim=-1)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 100.0 * 1000.0

    b_idx = torch.arange(B, device=device)
    col_free = (obs_m[b_idx, best_m] >= 0.0).float().mean().item() * 100.0
    drv_ok = (lane_m[b_idx, best_m] >= 0.0).float().mean().item() * 100.0
    avg_prog = prog[b_idx, best_m].mean().item()

    print("\n=== PART II STAGE 2 (FUSED CUDA): 65,536 ROLLOUTS + BARYCENTRIC LANE & COLLISION RESIDUATION ===")
    print(f"Batch Scenarios x Branches : {B} x {M} = {B * M:,} trajectories (30 steps at D={D})")
    print(f"Full Fused Planning Latency: {ms:.3f} ms ({ms / B * 1000.0:.2f} us per scenario — vs 91 ms PDM-Closed!)")
    print(f"Collision-Free Rate        : {col_free:.2f}%")
    print(f"Drivable Area Compliance   : {drv_ok:.2f}%")
    print(f"Mean 3.0s Route Progress   : {avg_prog:.2f} m")


if __name__ == "__main__":
    main()
