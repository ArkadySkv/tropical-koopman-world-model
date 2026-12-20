import torch
import torch.nn as nn

DT = 0.1


def integrate_kinematics(state_4d: torch.Tensor, accel_2d: torch.Tensor) -> torch.Tensor:
    pos = state_4d[..., :2]
    vel = state_4d[..., 2:4]
    vel_next = vel + DT * accel_2d
    pos_next = pos + DT * vel + 0.5 * (DT ** 2) * accel_2d
    return torch.cat([pos_next, vel_next], dim=-1)


class VectorLaneEncoder(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.poly_mlp = nn.Sequential(
            nn.Linear(16, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        self.attn_pool = nn.Linear(64, 1)
        self.proj = nn.Linear(64, out_dim)

    def forward(self, lanes: torch.Tensor) -> torch.Tensor:
        B = lanes.shape[0]
        h = self.poly_mlp((lanes / 25.0).reshape(B, 16, 16))
        w = torch.softmax(self.attn_pool(h), dim=1)
        return self.proj((h * w).sum(dim=1))


class VectorNetTransformerPlanner(nn.Module):
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.agent_emb = nn.Sequential(nn.Linear(8, d_model), nn.LayerNorm(d_model))
        self.lane_emb = nn.Sequential(nn.Linear(16, d_model), nn.LayerNorm(d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=256, batch_first=True, activation="gelu", dropout=0.0
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.Linear(d_model * 8, 256),
            nn.GELU(),
            nn.Linear(256, 30 * 16),
        )

    def rollout(self, x_hist: torch.Tensor, lanes: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = x_hist.shape[0]
        cur = x_hist[:, -1].view(B, 8, 4)
        prev = x_hist[:, -2].view(B, 8, 4)
        a_tok = self.agent_emb(torch.cat([cur / 20.0, cur - prev], dim=-1))
        l_tok = self.lane_emb((lanes / 25.0).reshape(B, 16, 16))
        ctx = self.transformer(torch.cat([a_tok, l_tok], dim=1))[:, :8]
        acc_seq = self.head(ctx.reshape(B, -1)).view(B, horizon, 8, 2)

        vel_seq = cur[:, :, 2:4].unsqueeze(1) + torch.cumsum(acc_seq * DT, dim=1)
        vel_prev = torch.cat([cur[:, :, 2:4].unsqueeze(1), vel_seq[:, :-1]], dim=1)
        pos_seq = cur[:, :, :2].unsqueeze(1) + torch.cumsum(vel_prev * DT + 0.5 * (DT ** 2) * acc_seq, dim=1)
        return torch.cat([pos_seq, vel_seq], dim=-1).reshape(B, horizon, 32)


class RectifiedFlowPlanner(nn.Module):
    def __init__(self, d_model: int = 256, flow_steps: int = 4):
        super().__init__()
        self.flow_steps = flow_steps
        self.lane_enc = VectorLaneEncoder(64)
        self.cond_enc = nn.Sequential(
            nn.Linear(64 + 64, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.vel_net = nn.Sequential(
            nn.Linear(30 * 16 + d_model + 1, 384),
            nn.GELU(),
            nn.Linear(384, 384),
            nn.GELU(),
            nn.Linear(384, 30 * 16),
        )

    def get_cond(self, x_hist: torch.Tensor, lanes: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x_hist[:, -1], x_hist[:, -1] - x_hist[:, -2]], dim=-1)
        return self.cond_enc(torch.cat([inp, self.lane_enc(lanes)], dim=-1))

    def flow_loss(self, x_hist: torch.Tensor, lanes: torch.Tensor, y_fut: torch.Tensor) -> torch.Tensor:
        B = x_hist.shape[0]
        cur = x_hist[:, -1].view(B, 8, 4)
        gt_vel = y_fut.view(B, 30, 8, 4)[..., 2:4]
        prev_vel = torch.cat([cur[:, :, 2:4].unsqueeze(1), gt_vel[:, :-1]], dim=1)
        x1 = ((gt_vel - prev_vel) / DT).reshape(B, -1)
        x0 = torch.randn_like(x1) * 0.1
        tau = torch.rand(B, 1, device=x_hist.device)
        x_tau = (1.0 - tau) * x0 + tau * x1
        cond = self.get_cond(x_hist, lanes)
        v_pred = self.vel_net(torch.cat([x_tau, cond, tau], dim=-1))
        return torch.nn.functional.smooth_l1_loss(v_pred, x1 - x0)

    def rollout(self, x_hist: torch.Tensor, lanes: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = x_hist.shape[0]
        cur = x_hist[:, -1].view(B, 8, 4)
        cond = self.get_cond(x_hist, lanes)
        x_t = torch.zeros(B, horizon * 16, device=x_hist.device)
        dt_flow = 1.0 / self.flow_steps
        for s in range(self.flow_steps):
            tau = torch.full((B, 1), s * dt_flow, device=x_hist.device)
            x_t = x_t + dt_flow * self.vel_net(torch.cat([x_t, cond, tau], dim=-1))
        acc_seq = x_t.view(B, horizon, 8, 2)

        vel_seq = cur[:, :, 2:4].unsqueeze(1) + torch.cumsum(acc_seq * DT, dim=1)
        vel_prev = torch.cat([cur[:, :, 2:4].unsqueeze(1), vel_seq[:, :-1]], dim=1)
        pos_seq = cur[:, :, :2].unsqueeze(1) + torch.cumsum(vel_prev * DT + 0.5 * (DT ** 2) * acc_seq, dim=1)
        return torch.cat([pos_seq, vel_seq], dim=-1).reshape(B, horizon, 32)


class MapMatrixDeepKoopman(nn.Module):
    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.lane_enc = VectorLaneEncoder(64)
        self.encoder = nn.Sequential(
            nn.Linear(64, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.lane_res = nn.Linear(64, latent_dim)
        nn.init.zeros_(self.lane_res.weight)
        nn.init.zeros_(self.lane_res.bias)

        self.K = nn.Linear(latent_dim, latent_dim, bias=False)
        self.accel_head = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.GELU(),
            nn.Linear(128, 16),
        )

    def rollout(self, x_hist: torch.Tensor, lanes: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        cur = x_hist[:, -1].view(-1, 8, 4)
        inp = torch.cat([x_hist[:, -1], x_hist[:, -1] - x_hist[:, -2]], dim=-1)
        z = self.encoder(inp) + self.lane_res(self.lane_enc(lanes))
        preds = []
        for _ in range(horizon):
            z = self.K(z)
            acc = self.accel_head(z).view(-1, 8, 2)
            cur = integrate_kinematics(cur, acc)
            preds.append(cur.reshape(-1, 32))
        return torch.stack(preds, dim=1)


class MinkowskiTropicalBundleWorldModel(nn.Module):
    def __init__(self, cuda_ext, latent_dim: int = 256, num_generators: int = 8, grid_scale: float = 0.2):
        super().__init__()
        self.cuda_ext = cuda_ext
        self.latent_dim = latent_dim
        self.num_generators = num_generators
        self.grid_scale = grid_scale

        # Exact Approach C Kinematics + ZigZag Swarm Encoder (proven 1.54m baseline)
        self.ego_enc = nn.Sequential(
            nn.Linear(12, 96),
            nn.GELU(),
            nn.Linear(96, 96),
        )
        self.nbr_enc = nn.Sequential(
            nn.Linear(8, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        self.edge_proj = nn.Linear(64, 96)
        self.scene_proj = nn.Sequential(
            nn.Linear(96 + 7 * 64, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        # Zero-init Residual Tropical Lane Hyperplane Gate (preserves 1.54m kinematics, refines curves)
        self.lane_hyperplane = nn.Sequential(
            nn.Linear(16, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
        )
        self.lane_pool = nn.Linear(64, 1)
        self.lane_gate = nn.Linear(64, latent_dim)
        nn.init.zeros_(self.lane_gate.weight)
        nn.init.zeros_(self.lane_gate.bias)

        # Minkowski Extreme-Ray Generators U (D, R) & V (R, D)
        self.U_trop = nn.Parameter(torch.randn(latent_dim, num_generators) * 0.04)
        self.V_trop = nn.Parameter(torch.randn(num_generators, latent_dim) * 0.04)
        self.trop_bias = nn.Parameter(torch.zeros(latent_dim))

        self.ego_accel = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        self.nbr_accel = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 14),
        )

    def encode_minkowski_bundle(self, x_hist: torch.Tensor, lanes: torch.Tensor) -> torch.Tensor:
        B = x_hist.shape[0]
        p2 = x_hist[:, -3].view(B, 8, 4)
        p1 = x_hist[:, -2].view(B, 8, 4)
        cur = x_hist[:, -1].view(B, 8, 4)

        ego_cur, ego_p1, ego_p2 = cur[:, 0], p1[:, 0], p2[:, 0]
        vel_diff1 = ego_cur - ego_p1
        vel_diff2 = ego_p1 - ego_p2
        speed = torch.linalg.norm(ego_cur[:, 2:4], dim=-1, keepdim=True)
        accel_mag = torch.linalg.norm(vel_diff1[:, 2:4], dim=-1, keepdim=True)
        h_ego = self.ego_enc(torch.cat([
            ego_cur, vel_diff1, vel_diff1[:, 2:4] - vel_diff2[:, 2:4], speed, accel_mag
        ], dim=-1))

        nbr_pos = cur[:, 1:, :2]
        pair_dist = torch.linalg.norm(nbr_pos.unsqueeze(2) - nbr_pos.unsqueeze(1), dim=-1)
        cluster_weights = 1.0 / (pair_dist < 4.5).float().sum(dim=-1, keepdim=True)

        pos = cur[..., :2]
        u = torch.floor(pos[..., 0] * self.grid_scale)
        v = torch.floor(pos[..., 1] * self.grid_scale)
        w = torch.floor((pos[..., 0] - pos[..., 1]) * self.grid_scale)
        l_dist = (torch.abs(u[:, 1:] - u[:, :1])
                  + torch.abs(v[:, 1:] - v[:, :1])
                  + torch.abs(w[:, 1:] - w[:, :1]))
        active_edge = (l_dist <= 2.0).float().unsqueeze(-1)

        h_nbr = self.nbr_enc(torch.cat([cur[:, 1:], cur[:, 1:] - p1[:, 1:]], dim=-1)) * active_edge * cluster_weights
        swarm_msg = self.edge_proj(h_nbr).sum(dim=1) / (cluster_weights.sum(dim=1) + 1e-6)
        z_base = self.scene_proj(torch.cat([h_ego + swarm_msg, h_nbr.reshape(B, -1)], dim=-1))

        h_lanes = self.lane_hyperplane((lanes / 25.0).reshape(B, 16, 16))
        lane_w = torch.softmax(self.lane_pool(h_lanes), dim=1)
        lane_ctx = (h_lanes * lane_w).sum(dim=1)
        return z_base + self.lane_gate(lane_ctx)

    def rollout(self, x_hist: torch.Tensor, lanes: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = x_hist.shape[0]
        cur = x_hist[:, -1].view(B, 8, 4)
        z = self.encode_minkowski_bundle(x_hist, lanes)
        preds = []
        for _ in range(horizon):
            z_mid = torch.amax(z.unsqueeze(-1) + self.U_trop.unsqueeze(0), dim=1)
            z_trop = torch.amax(z_mid.unsqueeze(-1) + self.V_trop.unsqueeze(0), dim=1)
            z = z + 0.25 * torch.tanh(z_trop + self.trop_bias - z)
            acc = torch.cat([self.ego_accel(z).unsqueeze(1), self.nbr_accel(z).view(B, 7, 2)], dim=1)
            cur = integrate_kinematics(cur, acc)
            preds.append(cur.reshape(B, 32))
        return torch.stack(preds, dim=1)

    @torch.no_grad()
    def rollout_cuda_fp16(self, x_hist: torch.Tensor, lanes: torch.Tensor, horizon: int = 30) -> torch.Tensor:
        B = int(x_hist.shape[0])
        cur = x_hist[:, -1].view(B, 8, 4)
        z = self.encode_minkowski_bundle(x_hist, lanes)

        z_traj = self.cuda_ext.tropical_rollout_fp16_cuda(
            z.half().contiguous(),
            self.U_trop.half().contiguous(),
            self.V_trop.half().contiguous(),
            self.trop_bias.half().contiguous(),
            int(horizon),
            0.05,
        ).float()

        z_flat = z_traj.reshape(B * horizon, self.latent_dim)
        acc_all = torch.cat([
            self.ego_accel(z_flat).unsqueeze(1),
            self.nbr_accel(z_flat).view(B * horizon, 7, 2)
        ], dim=1).view(B, horizon, 8, 2)

        vel_seq = cur[:, :, 2:4].unsqueeze(1) + torch.cumsum(acc_all * DT, dim=1)
        vel_prev = torch.cat([cur[:, :, 2:4].unsqueeze(1), vel_seq[:, :-1]], dim=1)
        pos_seq = cur[:, :, :2].unsqueeze(1) + torch.cumsum(vel_prev * DT + 0.5 * (DT ** 2) * acc_all, dim=1)
        return torch.cat([pos_seq, vel_seq], dim=-1).reshape(B, horizon, 32)
