"""Run the real training CLI and compare uninterrupted and resumed optimization."""

import os
import subprocess
import sys
from pathlib import Path

import torch
import pytest


@pytest.mark.parametrize("world_size", [1, 2])
def test_training_resume_is_exact(tmp_path, world_size):
    generator = torch.Generator().manual_seed(8)
    points = torch.randn(1, 10, 20, 3, generator=generator)
    sample = {
        "points": points,
        "graspers": points[:, :, :2].transpose(1, 2),
        "graspers_mask": torch.ones(1, 2, dtype=torch.bool),
        "dino_feat": torch.randn(1, 6, 16, generator=generator),
    }
    prepared = tmp_path / "prepared.pt"
    torch.save(sample, prepared)
    root = Path(__file__).resolve().parents[1]
    launch = [sys.executable]
    if world_size > 1:
        launch += [
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            str(world_size),
        ]
    config = "check-ddp.yaml" if world_size > 1 else "check.yaml"
    base = launch + [
        str(root / "scripts/train.py"),
        "--config",
        str(root / "configs" / config),
        "--prepared",
        str(prepared),
        "--device",
        "cpu",
    ]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    uninterrupted, resumed = tmp_path / "full", tmp_path / "resumed"
    subprocess.run(
        base + ["--output", str(uninterrupted)], check=True, env=environment, capture_output=True
    )
    subprocess.run(
        base + ["--output", str(resumed), "--steps", "1"],
        check=True,
        env=environment,
        capture_output=True,
    )
    checkpoint = resumed / "checkpoint-latest.pt"
    subprocess.run(
        base + ["--output", str(resumed), "--resume", str(checkpoint)],
        check=True,
        env=environment,
        capture_output=True,
    )
    first = torch.load(uninterrupted / "checkpoint-latest.pt", weights_only=False)
    second = torch.load(checkpoint, weights_only=False)
    assert first["step"] == second["step"] == 3
    assert first["sampler_next_global_draw"] == second["sampler_next_global_draw"] == 3 * world_size
    for field in ["model", "model_ema"]:
        for key in first[field]:
            torch.testing.assert_close(first[field][key], second[field][key], rtol=0, atol=0)
    for index, state in first["optimizer"]["state"].items():
        for key, value in state.items():
            torch.testing.assert_close(
                value, second["optimizer"]["state"][index][key], rtol=0, atol=0
            )
