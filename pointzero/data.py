"""Indexed access to local Hugging Face TAR shards, without extraction."""

import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
import torch
from PIL import Image
from torch.utils.data import Dataset


COMPONENTS = ["shorts_v7", "tshirt_v7", "towel_v7", "genesis_partnet_50k", "kubric_50k_v2"]

RELEASED_DATASET = "bartduis/pointzero-synthetic"
# The dataset commit this release was built and verified against.
PINNED_REVISION = "ae6a2f66c5c60a17773dfcc2a9bb73d882320c73"


def manifest(name):
    """A bare file name from the released dataset, or a local path to use instead."""
    path = Path(name)
    if path.parent != Path("."):
        if not path.is_file():
            raise FileNotFoundError(f"No such manifest: {path}")
        return path
    if path.is_file():
        return path
    return Path(
        hf_hub_download(
            RELEASED_DATASET,
            f"manifests/{Path(name).name}",
            repo_type="dataset",
            revision=PINNED_REVISION,
        )
    )


def canonical_key(metadata):
    component, scene = metadata["component"], metadata["scene_id"]
    # PartNet stores its split in the source scene path. Other components do not.
    return f"synthetic/{component}/{scene}/{metadata['context_id']}"


def read_sample(root, row, verify=False):
    path = Path(root) / row["shard"]
    with path.open("rb") as stream:
        stream.seek(row["offset"])
        payload = stream.read(row["length"])
    if len(payload) != row["length"]:
        raise ValueError(f"Truncated shard sample: {row['key']}")
    with tarfile.open(fileobj=io.BytesIO(payload + b"\0" * 1024), mode="r:") as archive:
        members = {}
        for member in archive:
            key, suffix = member.name.split(".", 1)
            if not member.isfile() or key != row["key"] or suffix in members:
                raise ValueError(f"Unexpected archive member: {member.name}")
            members[suffix] = archive.extractfile(member).read()
    metadata = json.loads(members["json"])
    if metadata["key"] != row["key"]:
        raise ValueError("Index and sample identity disagree")
    if verify:
        for name, digest in metadata["member_sha256"].items():
            if hashlib.sha256(members[name]).hexdigest() != digest:
                raise ValueError(f"Member checksum mismatch: {row['key']}.{name}")
    points = torch.from_numpy(np.load(io.BytesIO(members["points.npy"]), allow_pickle=False))
    tracks = None
    if "graspers.npy" in members:
        tracks = torch.from_numpy(np.load(io.BytesIO(members["graspers.npy"]), allow_pickle=False))
    with Image.open(io.BytesIO(members["rgb_000.png"])) as image:
        rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
    with Image.open(io.BytesIO(members["segmentation_000.png"])) as image:
        mask = torch.from_numpy(np.array(image.convert("L")) > 0)[None]
    return {
        "points": points,
        "graspers": tracks,
        "rgb": rgb,
        "segmentation": mask,
        "key": canonical_key(metadata),
        "archive_key": row["key"],
        "component": metadata["component"],
    }


class TrajectoryDataset(Dataset):
    def __init__(self, root, split="test", components=None, membership=None, verify=False):
        self.root, self.verify = Path(root), verify
        self.components = COMPONENTS if components is None else list(dict.fromkeys(components))
        unknown = [name for name in self.components if name not in COMPONENTS]
        if unknown:
            raise ValueError(f"Unknown components {unknown}; expected some of {COMPONENTS}")
        self.rows = []
        expected = None
        if membership is not None:
            membership = Path(membership)
            opener = gzip.open if membership.suffix == ".gz" else open
            with opener(membership, "rt") as stream:
                expected = set(json.load(stream))
        for component in self.components:
            splits = [split]
            if split == "test" and component == "genesis_partnet_50k":
                splits = ["test_similar", "test_unseen"]
            for selected_split in splits:
                indexes = sorted(
                    (self.root / "index" / component / selected_split).glob("*.parquet")
                )
                if not indexes:
                    raise FileNotFoundError(f"No indexes for {component}/{selected_split}")
                for index in indexes:
                    for row in pq.read_table(index).to_pylist():
                        if expected is None or row["key"] in expected:
                            self.rows.append(row)
        if expected is not None:
            # Only require the membership rows belonging to the loaded components,
            # so a single component can be evaluated without downloading the rest.
            selected = {key for key in expected if key.split("__")[0] in self.components}
            if not selected:
                raise ValueError(
                    f"No membership entry names any of {self.components}. "
                    "Membership keys are archive keys, like 'shorts_v7__001531__0000'."
                )
            missing = selected - {row["key"] for row in self.rows}
            if missing:
                raise ValueError(
                    f"Missing {len(missing)} indexed members from the requested membership"
                )
        missing_shards = sorted(
            {row["shard"] for row in self.rows if not (self.root / row["shard"]).is_file()}
        )
        if missing_shards:
            raise FileNotFoundError(
                f"Missing {len(missing_shards)} shards, starting with {missing_shards[0]}"
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return read_sample(self.root, self.rows[index], self.verify)


class TrainingDataset(Dataset):
    """Choose a trajectory from its global draw ID, independent of worker state."""

    def __init__(self, root, membership, global_batch=640, verify=False, rigid_switch=None):
        with gzip.open(membership, "rt") as stream:
            order = json.load(stream)
        self.dataset = TrajectoryDataset(root, split="train", verify=verify)
        rows = {row["key"]: row for row in self.dataset.rows}
        self.ordered_rows = {
            component: [rows[key] for key in order[component]] for component in COMPONENTS
        }
        if any(row["frames"] != 10 for selected in self.ordered_rows.values() for row in selected):
            raise ValueError("Training membership contains a short trajectory")
        self.global_batch = global_batch
        # The original runs downweighted rigid data partway through. `None` keeps
        # one fixed mixture for the whole run.
        self.rigid_switch = rigid_switch

    def __len__(self):
        return sum(map(len, self.ordered_rows.values()))

    def __getitem__(self, draw):
        rng = np.random.default_rng(np.random.SeedSequence([9102026, int(draw)]))
        rng.integers(0, 2**31)  # Reproduces the draw order the released weights were trained with.
        switched = self.rigid_switch is not None and draw // self.global_batch >= self.rigid_switch
        rigid_weight = 0.33 if switched else 1.0
        cloth_weight = 1 / 3 if switched else 0.33
        weights = np.array([cloth_weight] * 3 + [1.0, rigid_weight])
        component = rng.choice(COMPONENTS, p=weights / weights.sum())
        selected = self.ordered_rows[component]
        row = selected[rng.integers(len(selected))]
        sample = read_sample(self.dataset.root, row, self.dataset.verify)
        sample["draw_id"] = int(draw)
        return sample


def collate_samples(samples):
    """Stack samples, zero-padding points and tracks to the batch maximum.

    Padded points carry no mask: they enter normalization, attention and the
    loss as ordinary points. Only whole conditioning tracks are marked, and
    that marking is a soft attention bias rather than exclusion.
    """
    timesteps = {sample["points"].shape[0] for sample in samples}
    if len(timesteps) != 1:
        raise ValueError("Batch contains different trajectory lengths")
    batch, steps = len(samples), timesteps.pop()
    max_points = max(len(sample["points"][0]) for sample in samples)
    max_tracks = max(
        (len(sample["graspers"]) if sample["graspers"] is not None else 0) for sample in samples
    )
    points = torch.zeros(batch, steps, max_points, 3)
    tracks = torch.zeros(batch, max_tracks, steps, 3)
    track_mask = torch.zeros(batch, max_tracks, dtype=torch.bool)
    for index, sample in enumerate(samples):
        points[index, :, : sample["points"].shape[1]] = sample["points"]
        if sample["graspers"] is not None:
            count = len(sample["graspers"])
            tracks[index, :count] = sample["graspers"]
            track_mask[index, :count] = True
    return {
        "current_scene": {
            "points": points,
            "graspers": tracks,
            "graspers_mask": track_mask,
            "rgb": torch.stack([s["rgb"] for s in samples]),
            "segmentation": torch.stack([s["segmentation"] for s in samples]),
            "pred_dir": [s["key"] for s in samples],
        },
        "draw_ids": [s.get("draw_id") for s in samples],
    }


def prepare_tracks(scene, minimum=1, maximum=3):
    """Use recorded interactions, or select complete tracks from moving points."""
    points, tracks, mask = scene["points"], scene["graspers"], scene["graspers_mask"]
    batch, steps, count, _ = points.shape
    available = tracks.shape[1]
    upper = min(maximum, available) if available else maximum
    number = int(torch.randint(minimum, upper + 1, (1,)).item())
    missing = ~mask.any(dim=1)
    if missing.any():
        top_count = min(50, count)
        moving = torch.linalg.vector_norm(points[missing, -1] - points[missing, 0], dim=-1)
        candidates = moving.topk(top_count, dim=-1).indices
        chosen = candidates[:, torch.randperm(top_count)[:number]]
        generated = points[missing].gather(2, chosen[:, None, :, None].expand(-1, steps, -1, 3))
        if available == 0:
            # Preserve this layout: randn_like consumes the random stream in
            # assigning subsequent conditioning jitter from the random stream.
            tracks = generated.permute(0, 2, 1, 3)
            mask = torch.ones(batch, number, dtype=torch.bool)
        else:
            tracks[missing, :number] = generated.permute(0, 2, 1, 3)
            mask[missing, :number] = True
    scene["graspers"], scene["graspers_mask"] = tracks, mask
    return scene
