"""The public example format and paired evaluation noise."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_example(directory):
    directory = Path(directory)
    points = torch.from_numpy(np.load(directory / "points.npy", allow_pickle=False)).float()
    tracks = torch.from_numpy(np.load(directory / "tracks.npy", allow_pickle=False)).float()
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError("points.npy must have shape [N,3]")
    if tracks.ndim != 3 or tracks.shape[-1] != 3:
        raise ValueError("tracks.npy must have shape [G,T,3]")
    if not torch.isfinite(points).all() or not torch.isfinite(tracks).all():
        raise ValueError("Points and conditioning tracks must be finite")
    rgb = torch.from_numpy(np.array(Image.open(directory / "rgb.png").convert("RGB")))
    mask = torch.from_numpy(np.array(Image.open(directory / "mask.png").convert("L")) > 0)
    if rgb.shape[:2] != mask.shape:
        raise ValueError("RGB and mask dimensions must match")
    validity_path = directory / "track_mask.npy"
    validity = torch.ones(len(tracks), dtype=torch.bool)
    if validity_path.exists():
        validity = torch.from_numpy(np.load(validity_path, allow_pickle=False)).bool()
        if validity.shape != (len(tracks),):
            raise ValueError("track_mask.npy must have shape [G]")
    return points[None], tracks[None], rgb.permute(2, 0, 1)[None], mask[None, None], validity[None]


def sample_noise(keys, seed, points, timesteps=10):
    """CPU noise keyed by trajectory ID and seed, independent of hardware and batching."""
    values = []
    for key in keys:
        digest = hashlib.sha256(f"{key}:{seed}".encode()).digest()
        private_seed = int.from_bytes(digest[:8], "little") % (2**63 - 1)
        generator = torch.Generator(device="cpu").manual_seed(private_seed)
        values.append(torch.randn(points.shape[1], 3 * (timesteps - 1), generator=generator))
    return torch.stack(values).to(points)
