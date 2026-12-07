"""Predict point trajectories from an initial point cloud, RGB, and partial tracks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pointzero.checkpoints import RELEASED_WEIGHTS, load_model
from pointzero.inputs import load_example, sample_noise
from pointzero.vision import dino_features, load_dino


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "--checkpoint",
        default=RELEASED_WEIGHTS,
        help="Local checkpoint directory, or a Hugging Face repository to download.",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/prediction.npy"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--key", help="Stable scene identity for paired evaluation noise")
    parser.add_argument("--dino-repository", type=Path)
    parser.add_argument("--features", type=Path, help="Optional cached DINO features [1,P,3072]")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_model(args.checkpoint, args.device)
    points, tracks, rgb, mask, track_mask = load_example(args.input)
    metadata_path = args.input / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    key = args.key or metadata.get("key", "example")
    if args.features is None:
        features = dino_features(rgb, mask, load_dino(args.device, args.dino_repository))
    else:
        features = torch.from_numpy(np.load(args.features, allow_pickle=False))
    points, tracks, features = [item.to(args.device) for item in (points, tracks, features)]
    noise = sample_noise([key], args.seed, points, model.config.timesteps)
    prediction = model.predict(
        points, tracks, features, noise=noise, track_mask=track_mask.to(args.device)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, prediction[0].cpu().numpy(), allow_pickle=False)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "shape": list(prediction[0].shape),
                "objective": model.config.objective,
                "seed": args.seed,
            }
        )
    )


if __name__ == "__main__":
    main()
