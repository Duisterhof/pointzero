"""Evaluate synthetic trajectories with the selected paper membership and seeds."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import DataLoader, Subset

from pointzero.checkpoints import RELEASED_WEIGHTS, checkpoint_directory, load_model, sha256
from pointzero.data import TrajectoryDataset, collate_samples, manifest
from pointzero.inputs import sample_noise
from pointzero.metrics import endpoint_metrics, summarize_seeds
from pointzero.vision import dino_features, load_dino


def aggregate(records):
    groups = defaultdict(list)
    for record in records:
        parts = record["key"].split("/")
        component = parts[1]
        # The paper averages PartNet's two split means, then each category's dataset means.
        group = component + "/" + parts[2] if component == "genesis_partnet_50k" else component
        groups[group].append(record)
    output = {}
    for group, rows in groups.items():
        output[group] = {
            estimator: {
                metric: sum(row["summary"][estimator][metric] for row in rows) / len(rows)
                for metric in rows[0]["summary"][estimator]
            }
            for estimator in ("mean", "oracle")
        }
    categories = {
        "deformable": ["shorts_v7", "tshirt_v7", "towel_v7"],
        "articulated": ["genesis_partnet_50k/test_similar", "genesis_partnet_50k/test_unseen"],
        "rigid": ["kubric_50k_v2"],
    }
    for category, members in categories.items():
        if all(member in output for member in members):
            output[category] = {
                estimator: {
                    metric: sum(output[member][estimator][metric] for member in members)
                    / len(members)
                    for metric in output[members[0]][estimator]
                }
                for estimator in ("mean", "oracle")
            }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        default=RELEASED_WEIGHTS,
        help="Local checkpoint directory, or a Hugging Face repository to download.",
    )
    parser.add_argument("--membership", default="synthetic-test.json.gz")
    parser.add_argument("--conditioning", default="synthetic-conditioning.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dino-repository", type=Path)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--components",
        nargs="+",
        help="Evaluate only these components. Default: every component, as the paper reports.",
    )
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if args.seeds < 1 or (args.limit is not None and args.limit < 1):
        parser.error("seeds and limit must be positive")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint = checkpoint_directory(args.checkpoint)
    model = load_model(checkpoint, args.device)
    dino = load_dino(args.device, args.dino_repository)
    membership, conditioning_file = manifest(args.membership), manifest(args.conditioning)
    dataset = TrajectoryDataset(args.data, membership=membership, components=args.components)
    conditioning = np.load(conditioning_file, allow_pickle=False)
    condition_index = {str(key): index for index, key in enumerate(conditioning["keys"])}
    # NpzFile decompresses a whole member on each access, so read them once.
    condition_counts = conditioning["counts"]
    condition_tracks, condition_masks = conditioning["tracks"], conditioning["masks"]
    if any(row["key"] not in condition_index for row in dataset.rows):
        raise ValueError("Conditioning manifest does not cover the evaluation membership")
    dataset = Subset(dataset, range(min(len(dataset), args.limit))) if args.limit else dataset
    loader = DataLoader(dataset, batch_size=1, num_workers=args.workers, collate_fn=collate_samples)
    records = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".jsonl").open("w") as stream:
        for batch in loader:
            scene = batch["current_scene"]
            key = scene["pred_dir"][0]
            component, *parts = key.removeprefix("synthetic/").split("/")
            archive_key = component + "__" + "_".join(parts[:-1]) + "__" + parts[-1]
            index = condition_index[archive_key]
            count = int(condition_counts[index])
            tracks = torch.from_numpy(condition_tracks[index, :count].copy())[None]
            track_mask = torch.from_numpy(condition_masks[index, :count].copy())[None]
            features = dino_features(scene["rgb"], scene["segmentation"], dino)
            points, tracks = scene["points"].to(args.device), tracks.to(args.device)
            seeds = range(1 if model.config.objective == "regression" else args.seeds)
            metrics = []
            for seed in seeds:
                prediction = model.predict(
                    points[:, 0],
                    tracks,
                    features,
                    noise=sample_noise([key], seed, points[:, 0], model.config.timesteps),
                    track_mask=track_mask.to(args.device),
                )
                metrics.append(endpoint_metrics(prediction[0, -1], points[0, -1]))
            record = {"key": key, "per_seed": metrics, "summary": summarize_seeds(metrics)}
            records.append(record)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(f"{len(records)}/{len(dataset)} {key}", flush=True)
    result = {
        "trajectories": len(records),
        "partial": bool(args.limit or args.components) or args.seeds != 10,
        "seeds": args.seeds,
        "limit": args.limit,
        "components": args.components,
        "inference_steps": model.config.inference_steps,
        "checkpoint": sha256(checkpoint / "model.safetensors"),
        "membership": sha256(membership),
        "units": "meters; mse in square meters",
        "conditioning": sha256(conditioning_file),
        "results": aggregate(records),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
