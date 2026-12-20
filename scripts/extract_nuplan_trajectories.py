"""
Fast zero-dependency SQLite extractor for nuPlan-mini (.db files).
Extracts ego-centric 30-step (3.0s @ 10Hz) multi-agent trajectories (ego + top-8 nearest vehicles)
directly from dataset/nuplan/splits/mini/data/cache/mini/*.db into a fast PyTorch tensor cache.
"""
import glob
import os
import sqlite3
import numpy as np
import torch

DB_DIR = "dataset/nuplan/splits/mini/data/cache/mini"
OUT_PATH = "dataset/nuplan_mini_trajectories.pt"
MAX_AGENTS = 8      # ego (idx 0) + 7 nearest vehicles
HIST_STEPS = 10     # 1.0s @ 10Hz
FUT_STEPS = 30      # 3.0s @ 10Hz
STRIDE = 2          # 20Hz raw -> 10Hz

def extract_from_db(db_path: str, max_windows: int = 80) -> list[np.ndarray]:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Load ordered lidar_pc timestamps and ego poses
    cur.execute("""
        SELECT lp.token, ep.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz, ep.vx, ep.vy
        FROM lidar_pc lp
        JOIN ego_pose ep ON lp.ego_pose_token = ep.token
        ORDER BY ep.timestamp ASC
    """)
    rows = cur.fetchall()
    if len(rows) < (HIST_STEPS + FUT_STEPS) * STRIDE + 10:
        conn.close()
        return []

    rows = rows[::STRIDE]  # downsample 20Hz -> 10Hz
    tokens = [r[0] for r in rows]
    ego_xy = np.array([[r[2], r[3]] for r in rows], dtype=np.float64)
    ego_v = np.array([[r[8], r[9]] for r in rows], dtype=np.float64)
    # Yaw from quaternion (qw, qx, qy, qz)
    qw, qx, qy, qz = [np.array([r[i] for r in rows], dtype=np.float64) for i in (4, 5, 6, 7)]
    ego_yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

    # Load vehicle boxes per lidar_pc token
    cur.execute("""
        SELECT lb.lidar_pc_token, lb.track_token, lb.x, lb.y, lb.vx, lb.vy
        FROM lidar_box lb
        JOIN track t ON lb.track_token = t.token
        JOIN category c ON t.category_token = c.token
        WHERE c.name = 'vehicle'
    """)
    box_map: dict[str, list[tuple]] = {}
    for pc_tok, trk_tok, bx, by, bvx, bvy in cur.fetchall():
        box_map.setdefault(pc_tok, []).append((trk_tok, bx, by, bvx, bvy))
    conn.close()

    windows = []
    total_len = HIST_STEPS + FUT_STEPS
    step_stride = max(1, (len(rows) - total_len) // max_windows)

    for start in range(0, len(rows) - total_len, step_stride):
        if len(windows) >= max_windows:
            break
        anchor_idx = start + HIST_STEPS - 1
        x0, y0 = ego_xy[anchor_idx]
        yaw0 = ego_yaw[anchor_idx]
        c0, s0 = np.cos(-yaw0), np.sin(-yaw0)

        # Find nearest vehicles at anchor frame
        cand_boxes = box_map.get(tokens[anchor_idx], [])
        scored = []
        for trk_tok, bx, by, bvx, bvy in cand_boxes:
            dist = np.hypot(bx - x0, by - y0)
            if 1.0 < dist < 50.0:
                scored.append((dist, trk_tok))
        scored.sort(key=lambda z: z[0])
        selected_tracks = [trk for _, trk in scored[: MAX_AGENTS - 1]]

        # Build (total_len, MAX_AGENTS, 4) tensor: [rel_x, rel_y, rel_vx, rel_vy]
        seq = np.zeros((total_len, MAX_AGENTS, 4), dtype=np.float32)
        for t_off in range(total_len):
            idx = start + t_off
            # Ego relative to anchor frame
            dx, dy = ego_xy[idx, 0] - x0, ego_xy[idx, 1] - y0
            vx, vy = ego_v[idx, 0], ego_v[idx, 1]
            seq[t_off, 0, 0] = c0 * dx - s0 * dy
            seq[t_off, 0, 1] = s0 * dx + c0 * dy
            seq[t_off, 0, 2] = c0 * vx - s0 * vy
            seq[t_off, 0, 3] = s0 * vx + c0 * vy

            frame_lookup = {b[0]: b[1:] for b in box_map.get(tokens[idx], [])}
            for a_i, trk in enumerate(selected_tracks, start=1):
                if trk in frame_lookup:
                    bx, by, bvx, bvy = frame_lookup[trk]
                    adx, ady = bx - x0, by - y0
                    seq[t_off, a_i, 0] = c0 * adx - s0 * ady
                    seq[t_off, a_i, 1] = s0 * adx + c0 * ady
                    seq[t_off, a_i, 2] = c0 * bvx - s0 * bvy
                    seq[t_off, a_i, 3] = s0 * bvx + c0 * bvy
                elif t_off > 0:
                    # Constant-velocity extrapolation if temporarily occluded
                    seq[t_off, a_i, 0] = seq[t_off - 1, a_i, 0] + 0.1 * seq[t_off - 1, a_i, 2]
                    seq[t_off, a_i, 1] = seq[t_off - 1, a_i, 1] + 0.1 * seq[t_off - 1, a_i, 3]
                    seq[t_off, a_i, 2:] = seq[t_off - 1, a_i, 2:]

        windows.append(seq)

    return windows

def main():
    db_files = sorted(glob.glob(os.path.join(DB_DIR, "*.db")))
    print(f"Found {len(db_files)} SQLite scenario databases in {DB_DIR}")
    all_windows = []
    for i, db_p in enumerate(db_files):
        w = extract_from_db(db_p, max_windows=80)
        all_windows.extend(w)
        if (i + 1) % 16 == 0:
            print(f"  Processed {i + 1}/{len(db_files)} logs -> {len(all_windows)} trajectories")

    tensor_data = torch.from_numpy(np.stack(all_windows, axis=0))  # (N, 40, 8, 4)
    torch.save(tensor_data, OUT_PATH)
    print(f"\nSaved {tensor_data.shape} real multi-agent trajectories to {OUT_PATH}!")

if __name__ == "__main__":
    main()
