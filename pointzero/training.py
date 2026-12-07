"""Training schedule, source augmentations, and resumable optimization state."""

import hashlib
import math
import random

import numpy as np
import torch

from .data import prepare_tracks


def learning_rate(completed_steps, total_steps, warmup=2000, peak=1e-4):
    """Linear warmup to `peak`, then cosine decay to zero at `total_steps`."""
    if completed_steps < warmup:
        return peak * (completed_steps + 1) / warmup
    progress = min(1.0, (completed_steps - warmup) / max(1, total_steps - warmup - 1))
    return peak * (1 + math.cos(math.pi * progress)) / 2


def drop_dino(completed_steps, start=None, probability=0.2):
    """Whole-update visual dropout, so the model also predicts without RGB."""
    if start is None or completed_steps < start:
        return False
    digest = hashlib.sha256(
        f"pointzero-dino-dropout-v1:13092026:{completed_steps}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") < int(probability * (1 << 64))


def seed_preparation(draw):
    try:
        import imgaug as ia
        import imgaug.random as ia_random
    except (ImportError, AttributeError) as error:
        raise RuntimeError(
            "Training RGB augmentation requires pip install -e '.[train]'"
        ) from error
    ia_random.get_global_rng()
    seed = 9102026 + draw
    random.seed(seed)
    np.random.seed(seed % (2**32))
    ia.seed(seed % (2**31))
    torch.manual_seed(seed)


def augment_rgb(rgb):
    """Image augmentation, matching the operators and draw order used in training."""
    import imgaug.augmenters as iaa

    images = rgb.permute(0, 2, 3, 1).numpy().copy()
    count = len(images)
    selected = np.random.uniform(size=count) < 0.5
    brightness = iaa.MultiplyBrightness(np.random.uniform(0.5, 2.0))
    images[selected] = brightness(images=images[selected])
    selected = np.random.uniform(size=count) < 0.3
    salt = iaa.SaltAndPepper(0.1, per_channel=True).to_deterministic()
    images[selected] = salt(images=images[selected])
    selected = np.random.uniform(size=count) < 0.5
    contrast = iaa.GammaContrast(np.random.uniform(0.5, 2.0))
    images[selected] = contrast(images=images[selected])
    selected = np.random.uniform(size=count) < 0.5
    noise = np.random.normal(0, 10, size=images.shape).clip(-10, 10)
    images[selected] = (
        (images[selected].astype(float) + noise[selected]).clip(0, 255).astype(np.uint8)
    )
    return torch.from_numpy(images).permute(0, 3, 1, 2)


def prepare_training_batch(batch, draw, omit_dino=False):
    seed_preparation(draw)
    scene = prepare_tracks(batch["current_scene"])
    points, tracks = scene["points"], scene["graspers"]
    points = points + torch.randn_like(points) * 0.005
    selected = torch.rand(points.shape[2]) < 0.025
    points[:, :, selected] += torch.randn_like(points[:, :, selected]) * 0.03
    selected = torch.rand(tracks.shape[0], tracks.shape[1]) < 0.5
    noisy_tracks = tracks[selected]
    noisy_tracks = noisy_tracks + torch.randn(noisy_tracks.shape[0], 3)[:, None] * 0.025
    tracks[selected] = noisy_tracks
    scene["points"] = points
    scene["graspers"] = tracks + torch.randn_like(tracks) * 0.005
    if not omit_dino:
        scene["rgb"] = augment_rgb(scene["rgb"])
    return batch


def random_rotations(batch_size, device):
    """Independent Euler angles. Not Haar-uniform, but what the released weights saw."""
    matrices = []
    for _ in range(batch_size):
        rx, ry, rz = torch.rand(3) * 2 * math.pi
        rotation_x = torch.tensor([[1, 0, 0], [0, rx.cos(), -rx.sin()], [0, rx.sin(), rx.cos()]])
        rotation_y = torch.tensor([[ry.cos(), 0, ry.sin()], [0, 1, 0], [-ry.sin(), 0, ry.cos()]])
        rotation_z = torch.tensor([[rz.cos(), -rz.sin(), 0], [rz.sin(), rz.cos(), 0], [0, 0, 1]])
        matrices.append(rotation_z @ rotation_y @ rotation_x)
    return torch.stack(matrices).to(device)


def optimizer_groups(model, weight_decay=0.02):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.ndim == 1 or name.endswith(".bias"):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return [
        {"params": no_decay, "weight_decay": 0.0},
        {"params": decay, "weight_decay": weight_decay},
    ]


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
