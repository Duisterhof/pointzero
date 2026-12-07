"""Train PointZero from indexed synthetic shards, on one device or with torchrun."""

import argparse
import contextlib
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from pointzero.checkpoints import load_model
from pointzero.data import TrainingDataset, collate_samples, manifest
from pointzero.model import ModelConfig, PointZero
from pointzero.training import (
    drop_dino,
    learning_rate,
    optimizer_groups,
    prepare_training_batch,
    random_rotations,
    restore_rng,
    rng_state,
)
from pointzero.vision import dino_features, load_dino


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--initialize-from", type=Path, help="Released weights to start a bounded check from"
    )
    parser.add_argument(
        "--steps", type=int, help="Stop at this absolute update without changing the schedule"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dino-repository", type=Path)
    parser.add_argument(
        "--prepared", type=Path, help="Fixed tensor-only batch for a bounded optimization check"
    )
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        if args.device == "cpu":
            torch.distributed.init_process_group("gloo")
        else:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            args.device = f"cuda:{os.environ['LOCAL_RANK']}"
            torch.distributed.init_process_group("nccl")
    torch.set_num_threads(settings.get("threads", 4))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(91027)
    config = ModelConfig(**settings["model"])
    model = PointZero(config)
    if args.initialize_from:
        if not settings.get("verification") or args.resume:
            parser.error("--initialize-from requires a verification config and no --resume")
        initialized = load_model(args.initialize_from)
        if asdict(initialized.config) != asdict(config):
            raise ValueError("Initialization model differs from the verification configuration")
        model.load_state_dict(initialized.state_dict(), strict=True)
        del initialized
    model.to(args.device)
    optimizer = torch.optim.AdamW(optimizer_groups(model), lr=1e-4, betas=(0.9, 0.999), eps=1e-8)
    ema = {name: value.detach().clone() for name, value in model.state_dict().items()}
    completed = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved["settings"] != settings or saved["world_size"] != world:
            raise ValueError("Resume requires identical configuration and world size")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        ema = {name: value.to(args.device) for name, value in saved["model_ema"].items()}
        completed = saved["step"]
        restore_rng(saved["rng_states"][rank])
    batch_size, accumulation = settings["batch_size"], settings["accumulation"]
    global_batch = batch_size * accumulation * world
    stop = args.steps if args.steps is not None else settings["steps"]
    if not completed < stop <= settings["steps"]:
        parser.error("Stop step must be after the resumed step and within the configured budget")
    if global_batch != settings["global_batch"]:
        raise ValueError(
            "Configured global batch differs from batch_size * accumulation * world_size"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    # PositionEmbedding is retained for checkpoint compatibility but never used in
    # forward, so DDP must tolerate parameters that receive no gradient.
    trained = DistributedDataParallel(model, find_unused_parameters=True) if world > 1 else model
    mixed = settings.get("bf16", False)
    if args.prepared:
        if not settings.get("verification", False):
            parser.error("--prepared is only valid with a verification configuration")
        prepared = torch.load(args.prepared, map_location="cpu", weights_only=True)
        iterator = None
        dino = None
    else:
        if args.data is None:
            parser.error("--data is required unless using a prepared verification batch")
        dataset = TrainingDataset(
            args.data,
            manifest(settings["membership"]),
            global_batch=global_batch,
            rigid_switch=settings.get("rigid_switch"),
        )

        def draw_indices():
            for step in range(completed, stop):
                for micro in range(accumulation):
                    start = step * global_batch + (micro * world + rank) * batch_size
                    yield from range(start, start + batch_size)

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=draw_indices(),
            num_workers=settings.get("workers", 0),
            collate_fn=collate_samples,
        )
        iterator = iter(loader)
        dino = load_dino(args.device, args.dino_repository)
    warmup, peak_lr = settings.get("warmup", 2000), settings.get("peak_lr", 1e-4)
    dino_dropout_start = settings.get("dino_dropout_start")
    ema_decay = 2 ** (-1 / 136.2)  # a 136.2-update half-life
    model.train()
    with (args.output / f"train-rank{rank}.jsonl").open("a") as log:
        while completed < stop:
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(completed, settings["steps"], warmup, peak_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            losses = []
            omit_dino = config.objective != "regression" and drop_dino(
                completed, dino_dropout_start
            )
            for micro in range(accumulation):
                draw = completed * global_batch + (micro * world + rank) * batch_size
                if args.prepared:
                    batch = {
                        "current_scene": {key: value.clone() for key, value in prepared.items()}
                    }
                else:
                    batch = prepare_training_batch(next(iterator), draw, omit_dino)
                    scene = batch["current_scene"]
                    with torch.autocast(
                        device_type=torch.device(args.device).type,
                        dtype=torch.bfloat16,
                        enabled=mixed,
                    ):
                        scene["dino_feat"] = (
                            None
                            if omit_dino
                            else dino_features(scene["rgb"], scene["segmentation"], dino).float()
                        )
                scene = batch["current_scene"]
                scene = {
                    key: value.to(args.device) if torch.is_tensor(value) else value
                    for key, value in scene.items()
                }
                batch = {"current_scene": scene}
                # The model stream is independent of RGB augmentation and loader workers.
                seed = 19102026 + draw
                random.seed(seed)
                np.random.seed(seed % (2**32))
                torch.manual_seed(seed)
                rotation = (
                    random_rotations(batch_size, args.device)
                    if settings.get("rotation", True)
                    else None
                )
                sync = (
                    trained.no_sync()
                    if world > 1 and micro + 1 < accumulation
                    else contextlib.nullcontext()
                )
                with (
                    sync,
                    torch.autocast(
                        device_type=torch.device(args.device).type,
                        dtype=torch.bfloat16,
                        enabled=mixed,
                    ),
                ):
                    loss = trained(batch, rotation=rotation)["loss"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite training loss")
                    (loss / accumulation).backward()
                losses.append(loss.item())
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for name, value in model.state_dict().items():
                    # Independent clones: some state tensors share storage in the model.
                    ema[name].lerp_(value, 1 - ema_decay)
            completed += 1
            row = {
                "step": completed,
                "loss": sum(losses) / accumulation,
                "lr": lr,
                "grad_norm": float(norm),
                "next_global_draw": completed * global_batch,
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            if rank == 0:
                print(json.dumps(row), flush=True)
            if completed % settings.get("save_every", 454) == 0 or completed == stop:
                states = [rng_state()]
                if world > 1:
                    states = [None] * world
                    torch.distributed.all_gather_object(states, rng_state())
                if rank == 0:
                    atomic_save(
                        {
                            "model": model.state_dict(),
                            "model_ema": ema,
                            "optimizer": optimizer.state_dict(),
                            "step": completed,
                            "settings": settings,
                            "model_config": asdict(config),
                            "world_size": world,
                            "rng_states": states,
                            "sampler_next_global_draw": completed * global_batch,
                        },
                        args.output / "checkpoint-latest.pt",
                    )
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
