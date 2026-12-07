"""PointZero: visual and partial-track conditioning followed by trajectory denoising.

State dictionary names are fixed by the released weights.
Coordinates are absolute positions, not displacements. The network works in a
normalized frame; returned trajectories use the input coordinate frame.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .blocks import Attention, CrossAttention, DecoderBlock, Mlp


@dataclass
class ModelConfig:
    objective: str = "jit"
    width: int = 768
    depth: int = 12
    heads: int = 12
    dino_depth: int = 4
    dino_heads: int = 12
    scene_tokens: int = 4
    dino_dim: int = 3072
    timesteps: int = 10
    max_tracks: int = 5
    time_mean: float = -3.0
    time_std: float = 1.0
    zero_time_probability: float = 0.2
    noise_std: float = 0.2
    denominator_min: float = 0.05
    head_activation: str = "none"
    inference_steps: int = 4

    def __post_init__(self):
        if self.objective not in {"jit", "fm", "regression"}:
            raise ValueError("objective must be jit, fm, or regression")
        if self.head_activation not in {"none", "inv_log", "expm1"}:
            raise ValueError("head_activation must be none, inv_log, or expm1")
        if self.depth < 1 or self.dino_depth < 1 or self.scene_tokens < 1:
            raise ValueError("depth, dino_depth, and scene_tokens must be positive")
        if self.width % self.heads or self.width % self.dino_heads:
            raise ValueError("width must be divisible by both attention head counts")
        if self.timesteps < 2 or self.inference_steps < 1:
            raise ValueError("timesteps must be >= 2 and inference_steps must be positive")
        if self.objective == "regression":
            self.inference_steps = 1


def initialize(module):
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class PositionEmbedding(nn.Module):
    """Parameters present in the released weights but unused in forward.

    Kept so the state dictionary loads strictly. They receive no gradient.
    """

    def __init__(self, dim):
        super().__init__()
        # The released weights share these two layers between both repetitions.
        shared = [nn.Linear(dim, dim), nn.GELU()]
        self.mlp = nn.ModuleList([nn.Linear(3, dim), nn.GELU()] + shared * 2)


class VisualEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.scene_tokens = nn.Parameter(torch.randn(1, config.scene_tokens, config.width))
        self.blocks = nn.ModuleList(
            [DecoderBlock(config.width, config.dino_heads) for _ in range(config.dino_depth)]
        )
        self.apply(initialize)

    def forward(self, features):
        tokens = self.scene_tokens.expand(features.shape[0], -1, -1)
        for block in self.blocks:
            tokens = block(tokens, features)
        return tokens


class TrajectoryDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        dim = config.width
        coordinates = 3 * (config.timesteps - 1)
        self.embed_points = nn.ModuleList([PositionEmbedding(dim)])
        self.blocks = nn.ModuleList([DecoderBlock(dim, config.heads) for _ in range(config.depth)])
        self.head = nn.Linear(dim, coordinates)
        self.dino_proj = nn.Linear(config.dino_dim, dim)
        self.dino_encoder = VisualEncoder(config)
        self.time_emb = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.point_embed_query = nn.Sequential(
            nn.Linear(2 * coordinates, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.point_embed_key = nn.Sequential(
            nn.Linear(coordinates, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.grasp_embed = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.grasp_timestep_embed = nn.Sequential(
            nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.grasper_idx_embed_tokens = nn.Parameter(torch.randn(1, config.max_tracks, dim))
        self.apply(initialize)
        for module in self.modules():
            if isinstance(module, (Attention, CrossAttention)):
                nn.init.trunc_normal_(module.proj.weight, std=0.002)
            elif isinstance(module, Mlp):
                nn.init.trunc_normal_(module.fc2.weight, std=0.002)
        nn.init.normal_(self.grasper_idx_embed_tokens, std=0.02)
        nn.init.normal_(self.head.weight, std=0.001)

    def conditioning(self, start, tracks, track_mask, features):
        batch, count, timesteps, _ = tracks.shape
        time = torch.linspace(0, 1, timesteps, device=tracks.device)
        time = time.view(1, 1, timesteps, 1).repeat(batch, count, 1, 1)
        track_tokens = self.grasp_embed(tracks) + self.grasp_timestep_embed(time)
        identities = self.grasper_idx_embed_tokens[:, :count].unsqueeze(2)
        track_tokens = track_tokens + identities.repeat(batch, 1, timesteps, 1)
        track_tokens = track_tokens.reshape(batch, -1, self.config.width)
        track_bias = track_mask.unsqueeze(-1).repeat(1, 1, timesteps).reshape(batch, -1)
        point_tokens = self.point_embed_key(start)
        tokens = [point_tokens, track_tokens]
        masks = [torch.ones(batch, start.shape[1], device=start.device), track_bias]
        if features is not None:
            visual_tokens = self.dino_encoder(self.dino_proj(features))
            tokens.append(visual_tokens)
            masks.append(torch.ones(batch, visual_tokens.shape[1], device=start.device))
        return torch.cat(tokens, dim=1), torch.cat(masks, dim=1)

    def denoise(self, current, start, time, memory, mask):
        tokens = self.point_embed_query(torch.cat([current, start], dim=-1)).float()
        tokens = tokens + self.time_emb(time[:, None, None])
        for block in self.blocks:
            tokens = block(tokens, memory, mask)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            prediction = self.head(tokens.float())
        if self.config.head_activation == "inv_log":
            prediction = prediction.sign() * prediction.abs().expm1()
        elif self.config.head_activation == "expm1":
            prediction = prediction.expm1()
        return prediction


class PointZero(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        self.flow_decoder = TrajectoryDecoder(self.config)

    @staticmethod
    def normalization(points):
        center = points.mean(dim=1)
        radius = torch.stack(
            [
                torch.quantile(torch.norm(item - mean, dim=-1), 0.99)
                for item, mean in zip(points, center)
            ]
        )
        if not torch.isfinite(radius).all() or (radius <= 0).any():
            raise ValueError("Each initial point cloud must have a finite, nonzero radius")
        return center, radius.reciprocal()

    def normalized_inputs(self, points, tracks, rotation):
        with torch.autocast(device_type=points.device.type, enabled=False):
            center, scale = self.normalization(points[:, 0])
            normalized = (points - center[:, None, None]) * scale[:, None, None, None]
            normalized_tracks = (tracks - center[:, None, None]) * scale[:, None, None, None]
            if rotation is not None:
                batch, steps, count, _ = normalized.shape
                normalized = torch.bmm(normalized.reshape(batch, -1, 3), rotation.transpose(1, 2))
                normalized = normalized.reshape(batch, steps, count, 3)
                normalized_tracks = torch.bmm(
                    normalized_tracks.reshape(batch, -1, 3), rotation.transpose(1, 2)
                ).reshape_as(tracks)
        return normalized, normalized_tracks, center, scale

    def forward(self, batch, mode="train", noise=None, time=None, rotation=None):
        scene = batch["current_scene"]
        points, tracks = scene["points"], scene["graspers"]
        config = self.config
        batch_size, timesteps, count, _ = points.shape
        if timesteps != config.timesteps or tracks.shape[2] != timesteps:
            raise ValueError(
                f"Expected {config.timesteps} frames in points and conditioning tracks"
            )
        if not 1 <= tracks.shape[1] <= config.max_tracks:
            raise ValueError(f"Expected 1..{config.max_tracks} conditioning tracks")
        normalized, normalized_tracks, center, scale = self.normalized_inputs(
            points, tracks, rotation
        )
        start = normalized[:, 0].repeat(1, 1, timesteps - 1)
        decoder = self.flow_decoder
        memory, mask = decoder.conditioning(
            start, normalized_tracks, scene["graspers_mask"], scene.get("dino_feat")
        )
        if config.objective == "regression":
            current = start
        else:
            if noise is None:
                noise = torch.randn_like(start)
            current = noise * config.noise_std
        if mode == "train":
            if time is None:
                if config.objective == "regression":
                    time = torch.zeros(batch_size, device=points.device)
                else:
                    time = torch.sigmoid(
                        torch.randn(batch_size, device=points.device) * config.time_std
                        + config.time_mean
                    )
                    zero_time = torch.rand(batch_size) < config.zero_time_probability
                    time[zero_time.to(points.device)] = 0
            target = normalized[:, 1:].permute(0, 2, 1, 3).reshape(batch_size, count, -1)
            mixing_time = time[:, None, None]
            current = current * (1 - mixing_time) + target * mixing_time
            prediction = decoder.denoise(current, start, time, memory, mask)
            denominator = (1 - mixing_time).clamp_min(config.denominator_min)
            target_velocity = (target - current) / denominator
            if config.objective == "jit":
                prediction = (prediction - current) / denominator
            error = (prediction - target_velocity).reshape(batch_size, count, timesteps - 1, 3)
            frame_loss = error.square().mean(dim=(0, 1, 3))
            weights = (
                0.1 + 0.9 * (torch.arange(1, timesteps, device=points.device) / timesteps) ** 2
            )
            return {"loss": (frame_loss * weights).mean()}
        if mode != "eval":
            raise ValueError("mode must be train or eval")
        probabilities = torch.linspace(0, 1, config.inference_steps + 1, device=points.device)
        grid = torch.sigmoid(
            config.time_mean
            + config.time_std * torch.distributions.Normal(0.0, 1.0).icdf(probabilities)
        )
        grid[0], grid[-1] = 0, 1
        for index in range(config.inference_steps):
            time = torch.ones(batch_size, device=points.device) * grid[index]
            prediction = decoder.denoise(current, start, time, memory, mask)
            if config.objective == "jit":
                prediction = (prediction - current) / (1 - grid[index])
            current = current + prediction * (grid[index + 1] - grid[index])
        future = current.reshape(batch_size, count, timesteps - 1, 3).permute(0, 2, 1, 3)
        if rotation is not None:
            future = torch.einsum("btnd,bdc->btnc", future, rotation)
        # Keep the original divide-then-translate transport for numerical parity.
        future = future / scale[:, None, None, None] + center[:, None, None]
        flow = future - points[:, :1]
        return {"flow": flow, "points_pred": points[:, 0]}

    @torch.no_grad()
    def predict(self, points, tracks, features, noise=None, track_mask=None):
        """Complete tracks from an initial cloud; no future scene points are needed.

        points: [B,N,3], tracks: [B,G,T,3], features: [B,P,3072].
        Returns absolute positions [B,T,N,3], including the initial observation.
        """
        if self.training:
            raise ValueError("Call model.eval() before prediction")
        if features is None:
            raise ValueError("Prediction requires DINO features from the initial RGB image")
        if track_mask is None:
            track_mask = torch.ones(tracks.shape[:2], dtype=torch.bool, device=tracks.device)
        scene = {
            "points": points[:, None].expand(-1, self.config.timesteps, -1, -1),
            "graspers": tracks,
            "graspers_mask": track_mask,
            "dino_feat": features,
        }
        result = self({"current_scene": scene}, mode="eval", noise=noise)
        return torch.cat([points[:, None], points[:, None] + result["flow"]], dim=1)
