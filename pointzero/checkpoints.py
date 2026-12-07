"""Portable weights, explicit configuration, and strict model loading."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from .model import ModelConfig, PointZero

RELEASED_WEIGHTS = "bartduis/pointzero-jit"
# The weights commit this release was verified against.
RELEASED_WEIGHTS_REVISION = "3101979c3700ba8c7bdd398f650f1f1ac659c4f9"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_directory(source=RELEASED_WEIGHTS, revision=None):
    """A Hugging Face repository to fetch, or a local directory to use instead."""
    path = Path(source)
    if path.is_dir():
        return path
    # A repository id is two bare names; anything else was meant to be a local path.
    if len(path.parts) != 2 or path.suffix or str(source).startswith("."):
        raise NotADirectoryError(f"No such checkpoint directory: {source}")
    if revision is None and str(source) == RELEASED_WEIGHTS:
        revision = RELEASED_WEIGHTS_REVISION
    return Path(
        snapshot_download(
            str(source), revision=revision, allow_patterns=["model.safetensors", "config.json"]
        )
    )


def load_model(source=RELEASED_WEIGHTS, device="cpu", revision=None):
    directory = checkpoint_directory(source, revision)
    metadata = json.loads((directory / "config.json").read_text())
    if metadata.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    weights = directory / "model.safetensors"
    if sha256(weights) != metadata["sha256"]:
        raise ValueError("Checkpoint checksum does not match config.json")
    model = PointZero(ModelConfig(**metadata["model"]))
    model.load_state_dict(load_file(str(weights)), strict=True)
    return model.to(device).eval()
