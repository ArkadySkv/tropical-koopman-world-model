import os
import sys
import time
import torch
from torch.utils.cpp_extension import load

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from part2_closed_loop_o1.models.tropical_mpc_planner import TropicalResiduatedMPC

device = torch.device("cuda")
o1_ext = load(
    name="tropical_o1_support_ext",
    sources=["part2_closed_loop_o1/csrc/tropical_o1_support.cu"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)

def main():
    bundle = torch.load("dataset/nuplan_mini_with_lanes.pt")
    trajs, lanes = bundle["trajectories"][4096:].to(device), bundle["lanes"][4096:].to(device)
    # t=9 is current step (1.0s history), t=10..39 is 3.0s future
    ego_cur = trajs[:, 9, 0, :]       # (1024, 4)
    nbr_fut = trajs[:, 10:, 1:, :]    # (1024, 30, 7, 4)

    planner = TropicalResiduatedMPC(o1_ext, latent_dim=2048, num_candidates=64, top_k=4, num_rays=8).to(device).eval()

    # Warmup
    for _ in range(10):
        _ = planner.plan_closed_loop_step(ego_cur[:128], nbr_fut[:128], lanes[:128], horizon=30)
    torch.cuda.synchronize()

    # Benchmark full batch (1,024 scenarios x 64 homotopy branches = 65,536 rollouts!)
    t0 = time.perf_counter()
    for _ in range(50):
        res = planner.plan_closed_loop_step(ego_cur, nbr_fut, lanes, horizon=30)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 50.0 * 1000.0

    print("\n=== PART II STAGE 2: O(1) TROPICAL RESIDUATED MPC (65,536 ROLLOUTS AT D=2048) ===")
    print(f"Batch Scenarios x Branches : 1,024 x 64 = 65,536 trajectories (30 steps each)")
    print(f"Full Planning Cycle Latency: {ms:.3f} ms ({ms / 1024.0 * 1000.0:.2f} us per scenario)")
    print(f"Collision-Free Rate        : {res['collision_free']:.2f}%")
    print(f"Drivable Area Compliance   : {res['drivable_ok']:.2f}%")
    print(f"Mean 3.0s Route Progress   : {res['avg_progress_m']:.2f} m")

if __name__ == "__main__":
    main()
