import copy

import pytest
import torch

from pointzero.model import ModelConfig, PointZero


def small_model(objective="jit"):
    torch.manual_seed(19)
    return PointZero(
        ModelConfig(
            objective=objective, width=32, depth=1, heads=4, dino_depth=1, dino_heads=4, dino_dim=16
        )
    )


def scene():
    generator = torch.Generator().manual_seed(11)
    points = torch.randn(1, 10, 20, 3, generator=generator)
    return {
        "current_scene": {
            "points": points,
            "graspers": points[:, :, :2].transpose(1, 2).clone(),
            "graspers_mask": torch.ones(1, 2, dtype=torch.bool),
            "dino_feat": torch.randn(1, 6, 16, generator=generator),
        }
    }


@pytest.mark.parametrize("objective", ["jit", "fm", "regression"])
def test_prediction_needs_no_future_targets(objective):
    model = small_model(objective).eval()
    batch = scene()
    noise = torch.randn(1, 20, 27)
    first = model(copy.deepcopy(batch), mode="eval", noise=noise)
    batch["current_scene"]["points"][:, 1:] = 10000
    second = model(batch, mode="eval", noise=noise)
    torch.testing.assert_close(first["flow"], second["flow"], rtol=0, atol=0)


@pytest.mark.parametrize("objective", ["jit", "fm", "regression"])
def test_training_reaches_visual_and_point_streams(objective):
    model = small_model(objective)
    loss = model(scene())["loss"]
    loss.backward()
    assert torch.isfinite(loss)
    for parameter in [
        model.flow_decoder.head.weight,
        model.flow_decoder.grasp_embed[0].weight,
        model.flow_decoder.dino_proj.weight,
    ]:
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0


def test_predict_is_in_original_frame_and_preserves_inputs():
    model = small_model().eval()
    batch = scene()["current_scene"]
    points = batch["points"][:, 0].clone()
    tracks = batch["graspers"].clone()
    result = model.predict(points, tracks, batch["dino_feat"])
    assert result.shape == (1, 10, 20, 3)
    torch.testing.assert_close(result[:, 0], points)
    torch.testing.assert_close(tracks, batch["graspers"])


def test_degenerate_cloud_is_rejected():
    model = small_model().eval()
    batch = scene()["current_scene"]
    with pytest.raises(ValueError, match="radius"):
        model.predict(torch.zeros(1, 20, 3), batch["graspers"], batch["dino_feat"])


@pytest.mark.parametrize("objective", ["jit", "fm", "regression"])
def test_mixed_precision_keeps_loss_in_float32(objective):
    model = small_model(objective)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(scene())["loss"]
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(model.flow_decoder.head.weight.grad).all()
