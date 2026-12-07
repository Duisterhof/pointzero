"""Compare a CPU and GPU prediction, and run one BF16 backward pass."""

import argparse
import json
from pathlib import Path

import torch
import numpy as np

from pointzero.checkpoints import RELEASED_WEIGHTS, load_model
from pointzero.inputs import load_example, sample_noise
from pointzero.vision import dino_features, load_dino


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=RELEASED_WEIGHTS,
        help="Local checkpoint directory, or a Hugging Face repository to download.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU through CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    points, tracks, rgb, mask, track_mask = load_example("example_scene")
    backbone = load_dino("cpu")
    cpu_features = dino_features(rgb, mask, backbone)
    gpu_features = dino_features(rgb, mask, backbone.to("cuda"))
    noise = sample_noise(["gpu-verification"], 0, points)
    model = load_model(args.checkpoint)
    expected = model.predict(points, tracks, cpu_features, noise=noise, track_mask=track_mask)
    model.cuda()
    actual = model.predict(
        points.cuda(),
        tracks.cuda(),
        gpu_features,
        noise=noise.cuda(),
        track_mask=track_mask.cuda(),
    ).cpu()
    rms = (actual - expected).square().mean().sqrt().item()
    if rms >= 2e-5:
        raise ValueError(f"GPU coordinate RMS differs from CPU: {rms} m")

    target = torch.from_numpy(np.load("example_scene/target.npy", allow_pickle=False))
    batch = {
        "current_scene": {
            "points": target[None].cuda(),
            "graspers": tracks.cuda(),
            "graspers_mask": track_mask.cuda(),
            "dino_feat": gpu_features,
        }
    }
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(batch)["loss"]
    loss.backward()
    if loss.dtype != torch.float32 or not torch.isfinite(loss):
        raise ValueError("BF16 training produced an invalid loss")
    if not all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    ):
        raise ValueError("BF16 training produced non-finite gradients")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "passed": True,
                "gpu": torch.cuda.get_device_name(),
                "fp32_rms_m": rms,
                "bf16_loss": loss.item(),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
