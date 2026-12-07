# PointZero

**3D Point Track Completion for Learning Transferable 3D Dynamics**

[Website](https://pointzero-wm.github.io/) · [Paper](https://arxiv.org/abs/2609.19142)

![PointZero predicts deformable, articulated, and rigid object dynamics.](https://huggingface.co/bartduis/pointzero-jit/resolve/main/teaser.gif)

PointZero completes 3D point trajectories from an initial point cloud, one RGB
image, and a few complete conditioning tracks. This repository contains the
model, synthetic data readers, evaluation, and training code. The released
weights are the JiT model used for the paper's main results: JiT predicts the
clean future coordinates directly and is trained with a velocity-space loss.
The trainer also implements the flow-matching and regression objectives the
paper compares against.

The code is Apache-2.0. The weights are CC BY-NC 4.0, because they were trained
on data that includes PartNet-Mobility-derived content under noncommercial
terms. See [MODEL_LICENSE.md](MODEL_LICENSE.md).

## Installation

Use Python 3.11. Install the stable PyTorch wheels for your machine, then install
PointZero. CPU inference uses no custom CUDA extensions.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[train,dev]'
```

For GPU use, replace the PyTorch installation command with the matching CUDA
wheels. The model uses PyTorch scaled dot product attention, so `flash-attn` is
not required. The `train` extra pins NumPy below 2, which `imgaug` requires.

Run the tests to confirm the install:

```bash
pytest -q
```

## Inference

```bash
python scripts/predict.py example_scene
```

The first run downloads the
[released weights](https://huggingface.co/bartduis/pointzero-jit), cached by
Hugging Face, and the DINOv2 backbone, fetched with `torch.hub` from GitHub at a
pinned commit and cached under `~/.cache/torch/hub`. Pass `--dino-repository` a
local DINOv2 clone to avoid that fetch, and `--checkpoint` a local directory or
another repository to use different weights. The result is
`outputs/prediction.npy`, a float32 array of shape `[10, N, 3]` in the input
coordinate frame, printed as a one-line JSON summary. Frame zero equals the observed cloud. Add `--device cuda`
for GPU inference or `--seed 1` for another stochastic prediction.

The input directory contains:

| File | Contents |
|---|---|
| `points.npy` | Initial float32 point cloud `[N,3]` |
| `tracks.npy` | Complete conditioning tracks `[G,10,3]` |
| `rgb.png` | Initial RGB image |
| `mask.png` | Foreground mask aligned with RGB; nonzero pixels are foreground |
| `track_mask.npy` | Optional Boolean `[G]` marking which track slots are real |
| `metadata.json` | Optional stable scene key for paired sampling |

Training and the paper protocol use one to three conditioning tracks. The
architecture accepts up to five, but four and five are out of distribution and
those embedding rows are near their initialization in the released weights.

Pad unused slots and mark them `False` in `track_mask.npy`. Be aware that the
released weights were trained with a soft mask: a slot marked `False` is
down-weighted in attention rather than excluded, so its coordinates still
affect the prediction. Fill padded slots with zeros, as the paper evaluation
does, rather than with arbitrary values.

All coordinates must share one frame and unit. Depth unprojection happens before
this interface. The example's `target.npy` is only for evaluation and is not read
by inference. [Example details](example_scene/README.md).

## Data and evaluation

The [synthetic dataset](https://huggingface.co/datasets/bartduis/pointzero-synthetic)
uses uncompressed TAR shards with Parquet random-access indexes. The loaders
need both the indexes and the TAR files and fail if either is missing. Download
one component and split at a time; the full dataset is 1.31 TB.

```bash
python scripts/download_data.py --component shorts_v7 --split test \
  --output /path/to/pointzero-synthetic
```

The components are `shorts_v7`, `tshirt_v7`, `towel_v7` (deformable),
`genesis_partnet_50k` (articulated) and `kubric_50k_v2` (rigid). Splits are
`train` and `test`, except the articulated component, which uses `test_similar`
and `test_unseen`. The default revision is the dataset commit this release was
verified against.

```bash
python scripts/evaluate.py --data /path/to/pointzero-synthetic \
  --output outputs/jit-eval.json --device cuda
```

The evaluator uses the exact 32,114-trajectory paper membership, its saved
conditioning tracks, four Euler updates, and ten seeds keyed by scene, so the
noise a trajectory receives does not depend on batch composition or worker
count. It disables rotation, RGB augmentation and point jitter, and runs in
FP32 with TF32 off. The full run is 32,114 trajectories times ten seeds at
batch size one; use `--device cuda`.

It writes per-trajectory JSONL and an aggregate JSON. All metrics compare the
**final predicted frame** against the ground-truth final frame:

| Key | Metric | Unit |
|---|---|---|
| `mde` | Mean displacement error, per-point Euclidean distance | m |
| `mse` | Mean squared error | m² |
| `cd` | Chamfer distance, symmetric nearest-neighbour mean | m |
| `emd` | Earth mover's distance, a rectangular assignment rather than mass-conserving optimal transport | m |

Each is reported under two estimators: `mean` averages the ten seeds, and
`oracle` takes the lowest error per metric across seeds. `oracle` selects using
ground truth, so it is a best-case bound and not achievable at inference time.
Each category averages its datasets with equal weight. Add `--components` or
`--limit` for a partial check, which is not the paper result; `--limit` takes
the first N trajectories in component order rather than a stratified sample.

## Training

```bash
torchrun --standalone --nproc_per_node=8 scripts/train.py \
  --config configs/jit.yaml --data /path/to/pointzero-synthetic \
  --output outputs/jit --device cuda
```

`configs/jit.yaml` trains from random initialization and needs no parent
checkpoint. It has not been run to completion at full scale, so its final
quality is uncharacterized.

The released weights did not start from scratch: they continued from a
regression model trained earlier, to reuse compute rather than because the
objective requires it. That initialization is not part of this release, so the
original run cannot be reproduced exactly from this repository.

Global batch 640 over eight devices, AdamW with weight decay 0.02 and gradient
clipping at 1, EMA every step, BF16 autocast with FP32 coordinates and loss.
`configs/jit.yaml` documents the schedule, data mixture and visual dropout.

The checkpoint stores model weights,
Adam state, EMA, random number generator states, and the next global draw ID.
Continue an interrupted run with `--resume outputs/jit/checkpoint-latest.pt`.

To run inference or evaluation on your own run, convert its checkpoint to the
portable format the other scripts load:

```bash
python scripts/export_checkpoint.py outputs/jit/checkpoint-latest.pt checkpoints/mine
python scripts/predict.py example_scene --checkpoint checkpoints/mine
```

## Repository layout

| Path | Role |
|---|---|
| `pointzero/model.py` | Conditioning, denoising, loss, and coordinate normalization |
| `pointzero/blocks.py` | Self-attention and cross-attention blocks |
| `pointzero/data.py` | Indexed shard access and deterministic training draws |
| `pointzero/vision.py` | Frozen DINOv2 image features |
| `pointzero/checkpoints.py` | Weight download, checksum, and strict loading |
| `pointzero/training.py` | Schedule, augmentation, and random state |
| `pointzero/inputs.py` | Input format and paired evaluation noise |
| `pointzero/metrics.py` | Endpoint metrics and seed aggregation |
| `scripts/` | Prediction, evaluation, training, export, download, and a GPU check |
| `configs/` | Training recipes, and small configurations used by the tests |
| `example_scene/` | One trajectory, enough to run inference from a clone |
| `tests/` | Objective, units, input preservation, and exact save/resume |

The frozen visual backbone is [DINOv2](https://github.com/facebookresearch/dinov2)
(Apache-2.0), fetched at a pinned commit and not stored here. The released
weights and the evaluation membership and conditioning are fetched from the
Hugging Face repositories above and cached locally.

`scripts/check_gpu.py` compares a CPU and GPU prediction and runs one BF16
backward pass. Run it from the repository root with a single GPU visible.

## License

| Artifact | Terms |
|---|---|
| Code in this repository | [Apache-2.0](LICENSE) |
| Released model weights | [CC BY-NC 4.0](MODEL_LICENSE.md) |
| Synthetic dataset | [CC BY-NC 4.0](https://huggingface.co/datasets/bartduis/pointzero-synthetic/blob/main/LICENSE.md) |
| `example_scene/`, which is dataset content | [CC BY-NC 4.0](https://huggingface.co/datasets/bartduis/pointzero-synthetic/blob/main/LICENSE.md) |

## Citation

```bibtex
@inproceedings{duisterhof2026pointzero,
  title={PointZero: 3D Point Track Completion for Learning Transferable 3D Dynamics},
  author={Duisterhof, Bardienus P. and Zhang, Kaifeng and Hung, Adam and Wen, Bowen and
          Birchfield, Stan and Li, Yunzhu and Ramanan, Deva and Ichnowski, Jeffrey},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```
