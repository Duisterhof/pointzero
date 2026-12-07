# Shorts example

This is synthetic trajectory `shorts_v7/001531/0000`, from the dataset's
`shorts_v7` test split. Its initial cloud, RGB, mask, and conditioning tracks are in this folder.
`target.npy` contains all ten reference clouds for evaluation only.

Run from the repository root:

```bash
python scripts/predict.py example_scene
```

The input is 1,000 points and one conditioning track, held in two slots:
`track_mask.npy` is `[True, False]` and the second slot is zero padding, as in
the paper evaluation. The optional metadata fixes the trajectory identity used
for the evaluation noise. All coordinates retain the source units and reference frame.
The model normalizes and reverses that transform internally.

This example is dataset content and follows the synthetic dataset's
[CC BY-NC 4.0 terms](https://huggingface.co/datasets/bartduis/pointzero-synthetic/blob/main/LICENSE.md),
not the repository's Apache-2.0 license.
