"""Convert a training checkpoint into the portable format the other scripts load."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file

from pointzero.checkpoints import sha256
from pointzero.model import ModelConfig, PointZero


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="A checkpoint-latest.pt from scripts/train.py"
    )
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--weights",
        default="ema",
        choices=("ema", "raw"),
        help="Export the exponential moving average, or the optimizer's own weights.",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ModelConfig(**saved["model_config"])
    state = saved["model_ema" if args.weights == "ema" else "model"]
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Checkpoint contains non-finite tensors")
    PointZero(config).load_state_dict(state, strict=True)

    args.destination.mkdir(parents=True, exist_ok=True)
    weights = args.destination / "model.safetensors"
    # Some state tensors share storage; cloning keeps every key independent.
    save_file({name: value.clone().contiguous() for name, value in state.items()}, str(weights))
    metadata = {"format_version": 1, "model": asdict(config), "sha256": sha256(weights)}
    (args.destination / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"destination": str(args.destination), "weights": args.weights}))


if __name__ == "__main__":
    main()
