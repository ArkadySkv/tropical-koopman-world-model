"""
Approach E: Agent-Centric Tropical Atlas Gluing + Local Lane Chambers + Cucker-Smale Swarm.
Transforms every vehicle and road lane polyline into each agent's local ego-motion chart,
evolves each local chart via a shared Tropical Rank-8 Minkowski Operator, and glues trajectories
back into the global frame with swarm collision-avoidance potential.
"""
import torch
import torch.nn as nn

DT = 0.1

class TropicalAtlasWorldModel(nn.Module):
    def __init__(self, agent_dim: int = 64, rank: int = 8):
        super().__init__()
        self.agent_dim = agent_dim
        self.rank = rank

        # 1. Local Agent Kinematic Chart Encoder (invariant to global position & heading)
        self.local_agent_enc = nn.Sequential(
            nn.Linear(8, 64),
            nn.GELU(),
            nn.Linear(64, agent_dim),
        )

        # 2. Local Tropical Lane Chamber Encoder (16 lanes transformed into each agent's local frame)
        self.local_lane_enc = nn.Sequential(
            nn.Linear(16, 48),
            nn.ReLU(),
            nn.Linear(48, agent_dim),
        )
        self.lane_attn = nn.Linear(agent_dim, 1)

        # 3. Cucker-Smale Local Swarm Interaction (relative state in agent's local chart)
        self.rel_agent_enc = nn.Sequential(
            nn.Linear(6, 48),
            nn.GELU(),
            nn.Linear(48, agent_dim),
        )

        self.chart_norm = nn.LayerNorm(agent_dim)

        # 4. Shared Tropical Max-Plus Minkowski Operator (U: D x R, V: R x D)
        self.U_trop = nn.Parameter(torch.randn(agent_dim, rank) * 0.04)
        self.V_trop = nn.Parameter(torch.randn(rank, agent_dim) * 0.04)
        self.trop_bias = nn.Parameter(torch.zeros(agent_dim))

        # 5. Local Longitudinal/Lateral Acceleration Decoder (PLUTO-style decomposition)
        self.local_accel_head = nn.Sequential(
            nn.Linear(agent_dim, 48),
            nn.GELU(),
            nn.Linear(48, 2),
        )

    def to_local_charts(self, x_hist: torch.Tensor, lanes: torch.Tensor):
        """
        Projects all 8 agents' history and 16 road lanes into each agent's local reference frame.
        x_hist: (B, 10, 32) -> (B, 10, 8, 4), lanes: (B, 16, 8, 2)
        """
        B = x_hist.shape[0]
        hist_4d = x_hist.view(B, 10, 8, 4)
        cur = hist_4d[:, -1]   # (B, 8, 4): [x, y, vx, vy]
        p1 = hist_4d[:, -2]    # (B, 8, 4)
        p2 = hist_4d[:, -3]    # (B, 8, 4)

        origin = cur[:, :, :2]  # (B, 8, 2)
        vel = cur[:, :, 2:4]    # (B, 8, 2)
        speed = torch.linalg.norm(vel, dim=-1, keepdim=True)  # (B, 8, 1)

        # Heading unit vector per agent (fallback to +x when stationary)
        moving = (speed > 0.5).float()
        cos_h = torch.where(speed > 0.5, vel[..., :1] / (speed + 1e-6), torch.ones_like(speed))
        sin_h = torch.where(speed > 0.5, vel[..., 1:2] / (speed + 1e-6), torch.zeros_like(speed))

        def rot_to_local(dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
            lx = cos_h * dx + sin_h * dy
            ly = -sin_h * dx + cos_h * dy
            return torch.cat([lx, ly], dim=-1)

        # Local velocity & acceleration history per agent
        v_cur_loc = rot_to_local(vel[..., :1], vel[..., 1:2])
        v_p1_loc = rot_to_local(p1[..., 2:3], p1[..., 3:4])
        v_p2_loc = rot_to_local(p2[..., 2:3], p2[..., 3:4])
        acc1_loc = (v_cur_loc - v_p1_loc) / DT
        acc2_loc = (v_p1_loc - v_p2_loc) / DT
        jerk_loc = (acc1_loc - acc2_loc) / DT

        agent_feat = torch.cat([v_cur_loc, acc1_loc, jerk_loc, speed, moving], dim=-1)  # (B, 8, 8)
        h_self = self.local_agent_enc(agent_feat)  # (B, 8, D)

        # Project 16 road lanes into each of the 8 agents' local charts -> (B, 8, 16, 8, 2)
        dx_l = lanes.unsqueeze(1)[..., 0] - origin[:, :, None, None, 0]
        dy_l = lanes.unsqueeze(1)[..., 1] - origin[:, :, None, None, 1]
        lx_l = cos_h[:, :, None, None, 0] * dx_l + sin_h[:, :, None, None, 0] * dy_l
        ly_l = -sin_h[:, :, None, None, 0] * dx_l + cos_h[:, :, None, None, 0] * dy_l
        local_lanes = torch.stack([lx_l, ly_l], dim=-1).reshape(B, 8, 16, 16) / 25.0

        h_lanes = self.local_lane_enc(local_lanes)  # (B, 8, 16, D)
        w_lanes = torch.softmax(self.lane_attn(h_lanes), dim=2)
        h_map = (h_lanes * w_lanes).sum(dim=2)  # (B, 8, D)

        # Cucker-Smale local swarm neighbors in each agent's chart -> (B, 8, 8, 6)
        dx_n = origin.unsqueeze(1)[..., 0] - origin.unsqueeze(2)[..., 0]
        dy_n = origin.unsqueeze(1)[..., 1] - origin.unsqueeze(2)[..., 1]
        dvx_n = vel.unsqueeze(1)[..., 0] - vel.unsqueeze(2)[..., 0]
        dvy_n = vel.unsqueeze(1)[..., 1] - vel.unsqueeze(2)[..., 1]

        rel_pos = torch.stack([
            cos_h[:, :, None, 0] * dx_n + sin_h[:, :, None, 0] * dy_n,
            -sin_h[:, :, None, 0] * dx_n + cos_h[:, :, None, 0] * dy_n,
        ], dim=-1)
        rel_vel = torch.stack([
            cos_h[:, :, None, 0] * dvx_n + sin_h[:, :, None, 0] * dvy_n,
            -sin_h[:, :, None, 0] * dvx_n + cos_h[:, :, None, 0] * dvy_n,
        ], dim=-1)

        dist = torch.linalg.norm(rel_pos, dim=-1, keepdim=True)
        eye_mask = 1.0 - torch.eye(8, device=x_hist.device).view(1, 8, 8, 1)
        cs_weight = eye_mask / (1.0 + (dist / 10.0) ** 2)

        rel_feat = torch.cat([rel_pos / 20.0, rel_vel / 10.0, dist / 20.0, cs_weight], dim=-1)
        h_swarm = (self.rel_agent_enc(rel_feat) * cs_weight).sum(dim=2) / (cs_weight.sum(dim=2) + 1e-6)

        z_charts = self.chart_norm(h_self + h_map + h_swarm)  # (B, 8, D)
        return z_charts, cur, cos_h, sin_h

    def rollout(self, x_hist: torch.Tensor, lanes: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = x_hist.shape[0]
        z_charts, cur, cos_h, sin_h = self.to_local_charts(x_hist, lanes)
        z = z_charts.reshape(B * 8, self.agent_dim)

        z_list = []
        for _ in range(horizon):
            z_mid = torch.amax(z.unsqueeze(-1) + self.U_trop.unsqueeze(0), dim=1)
            z_trop = torch.amax(z_mid.unsqueeze(-1) + self.V_trop.unsqueeze(0), dim=1)
            z = z + 0.25 * torch.tanh(z_trop + self.trop_bias - z)
            z_list.append(z)

        z_all = torch.stack(z_list, dim=1).view(B, horizon, 8, self.agent_dim)
        acc_local = self.local_accel_head(z_all)  # (B, H, 8, 2): [a_long, a_lat]

        # Rotate local accelerations back to global scene frame (Atlas Gluing)
        ax_glob = cos_h[:, None, :, 0] * acc_local[..., 0] - sin_h[:, None, :, 0] * acc_local[..., 1]
        ay_glob = sin_h[:, None, :, 0] * acc_local[..., 0] + cos_h[:, None, :, 0] * acc_local[..., 1]
        acc_glob = torch.stack([ax_glob, ay_glob], dim=-1)  # (B, H, 8, 2)

        vel_seq = cur[:, :, 2:4].unsqueeze(1) + torch.cumsum(acc_glob * DT, dim=1)
        vel_prev = torch.cat([cur[:, :, 2:4].unsqueeze(1), vel_seq[:, :-1]], dim=1)
        pos_seq = cur[:, :, :2].unsqueeze(1) + torch.cumsum(vel_prev * DT + 0.5 * (DT ** 2) * acc_glob, dim=1)
        return torch.cat([pos_seq, vel_seq], dim=-1).reshape(B, horizon, 32)
