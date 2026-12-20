import glob
import os
import sqlite3
import struct
import numpy as np
import torch

DB_DIR = "dataset/nuplan/splits/mini/data/cache/mini"
MAP_ROOT = "dataset/nuplan/maps/nuplan-maps-v1.0"
TRAJ_PATH = "dataset/nuplan_mini_trajectories.pt"
OUT_MAP_PATH = "dataset/nuplan_mini_with_lanes.pt"

NUM_LANES = 16
LANE_PTS = 8

# Exact WGS84 (lon, lat) -> UTM (easting, northing in meters) per nuPlan city zone
CITY_UTM_ZONES = {
    "sg-one-north": (48, True),
    "us-ma-boston": (19, True),
    "us-nv-las-vegas-strip": (11, True),
    "us-pa-pittsburgh-hazelwood": (17, True),
}

def wgs84_to_utm(lon_deg: np.ndarray, lat_deg: np.ndarray, zone: int, northern: bool = True) -> np.ndarray:
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = 2 * f - f * f
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996

    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    lon0 = np.radians((zone - 1) * 6 - 180 + 3)

    N = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    T = np.tan(lat) ** 2
    C = ep2 * np.cos(lat) ** 2
    A = np.cos(lat) * (lon - lon0)

    M = a * (
        (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * lat
        - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * lat)
        + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * lat)
        - (35 * e2**3 / 3072) * np.sin(6 * lat)
    )

    easting = 500000.0 + k0 * N * (
        A + (1 - T + C) * A**3 / 6.0 + (5 - 18 * T + T**2 + 72 * C - 58 * ep2) * A**5 / 120.0
    )
    northing = (0.0 if northern else 10000000.0) + k0 * (
        M + N * np.tan(lat) * (
            A**2 / 2.0 + (5 - T + 9 * C + 4 * C**2) * A**4 / 24.0
            + (61 - 58 * T + T**2 + 600 * C - 330 * ep2) * A**6 / 720.0
        )
    )
    return np.stack([easting, northing], axis=-1)

def parse_wkb_linestring(blob: bytes) -> np.ndarray | None:
    if blob is None or len(blob) < 25:
        return None
    offset = 0
    if blob[:2] == b"GP":
        flags = blob[3]
        env_ind = (flags >> 1) & 0x07
        env_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
        offset = 8 + env_sizes.get(env_ind, 0)
    if offset + 9 > len(blob):
        return None
    endian = "<" if blob[offset] == 1 else ">"
    geom_type = struct.unpack(endian + "I", blob[offset + 1 : offset + 5])[0] & 0xFF
    if geom_type != 2:
        return None
    n_pts = struct.unpack(endian + "I", blob[offset + 5 : offset + 9])[0]
    if n_pts < 2 or offset + 9 + n_pts * 16 > len(blob):
        return None
    return np.frombuffer(blob, dtype=endian + "f8", count=n_pts * 2, offset=offset + 9).reshape(n_pts, 2)

def load_city_lanes(gpkg_path: str, city_key: str) -> tuple[np.ndarray, np.ndarray]:
    conn = sqlite3.connect(gpkg_path)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = {r[0] for r in cur.fetchall()}
    target_table = "baseline_paths" if "baseline_paths" in tables else ("lanes_polygons" if "lanes_polygons" in tables else None)
    if target_table is None:
        conn.close()
        return np.zeros((0, LANE_PTS, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

    zone, north = CITY_UTM_ZONES[city_key]
    cur.execute(f"SELECT geom FROM {target_table}")
    polylines, centroids = [], []
    for (blob,) in cur.fetchall():
        pts = parse_wkb_linestring(blob)
        if pts is None or len(pts) < 2:
            continue
        idx = np.linspace(0, len(pts) - 1, LANE_PTS).round().astype(int)
        sampled_deg = pts[idx]
        # Convert WGS84 (lon, lat) -> UTM meters if coordinates are in degrees
        if np.abs(sampled_deg).max() <= 180.0:
            sampled_m = wgs84_to_utm(sampled_deg[:, 0], sampled_deg[:, 1], zone, north).astype(np.float32)
        else:
            sampled_m = sampled_deg.astype(np.float32)
        polylines.append(sampled_m)
        centroids.append(sampled_m.mean(axis=0))
    conn.close()
    return np.stack(polylines, axis=0), np.stack(centroids, axis=0)

def main():
    city_maps = {}
    for city_dir in sorted(os.listdir(MAP_ROOT)):
        if city_dir not in CITY_UTM_ZONES:
            continue
        gpkg_files = glob.glob(os.path.join(MAP_ROOT, city_dir, "**", "*.gpkg"), recursive=True)
        if gpkg_files:
            polys, cents = load_city_lanes(gpkg_files[0], city_dir)
            city_maps[city_dir] = (polys, cents)
            print(f"Loaded UTM map '{city_dir}': {len(polys)} lanes (UTM center={cents.mean(axis=0).round(0)})")

    db_files = sorted(glob.glob(os.path.join(DB_DIR, "*.db")))
    all_lanes = []
    matched_count = 0

    for db_p in db_files:
        conn = sqlite3.connect(db_p)
        cur = conn.cursor()
        cur.execute("""
            SELECT ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz
            FROM lidar_pc lp
            JOIN ego_pose ep ON lp.ego_pose_token = ep.token
            ORDER BY ep.timestamp ASC
        """)
        rows = cur.fetchall()[::2]
        conn.close()

        sample_x, sample_y = rows[0][0], rows[0][1]
        best_key = min(
            city_maps.keys(),
            key=lambda k: float(np.min(np.hypot(city_maps[k][1][:, 0] - sample_x, city_maps[k][1][:, 1] - sample_y)))
        )
        polys, cents = city_maps[best_key]

        total_len = 40
        max_windows = 80
        step_stride = max(1, (len(rows) - total_len) // max_windows)
        win_count = 0
        for start in range(0, len(rows) - total_len, step_stride):
            if win_count >= max_windows:
                break
            win_count += 1
            x0, y0, qw, qx, qy, qz = rows[start + 9]
            yaw0 = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            c0, s0 = np.cos(-yaw0), np.sin(-yaw0)

            dists = np.hypot(cents[:, 0] - x0, cents[:, 1] - y0)
            top_idx = np.argpartition(dists, NUM_LANES)[:NUM_LANES]
            top_idx = top_idx[np.argsort(dists[top_idx])]

            local_lanes = np.zeros((NUM_LANES, LANE_PTS, 2), dtype=np.float32)
            for k, li in enumerate(top_idx):
                if dists[li] < 80.0:
                    dx = polys[li, :, 0] - x0
                    dy = polys[li, :, 1] - y0
                    local_lanes[k, :, 0] = c0 * dx - s0 * dy
                    local_lanes[k, :, 1] = s0 * dx + c0 * dy
                    matched_count += 1
            all_lanes.append(local_lanes)

    trajs = torch.load(TRAJ_PATH)
    lanes_tensor = torch.from_numpy(np.stack(all_lanes, axis=0))
    torch.save({"trajectories": trajs, "lanes": lanes_tensor}, OUT_MAP_PATH)
    print(f"\nMatched {matched_count} / {lanes_tensor.shape[0] * NUM_LANES} local lane polylines! Max coord: {lanes_tensor.abs().max().item():.2f} m")

if __name__ == "__main__":
    main()
