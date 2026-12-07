import pytest
import torch

from pointzero.inputs import sample_noise
from pointzero.metrics import endpoint_metrics, summarize_seeds
from pointzero.training import drop_dino, learning_rate


def test_metric_units_and_chamfer_convention():
    target = torch.zeros(3, 3)
    prediction = target + torch.tensor([2.0, 0, 0])
    assert endpoint_metrics(prediction, target) == {"cd": 2, "emd": 2, "mde": 2, "mse": 4}


def test_oracle_selects_each_metric_and_mean_averages_errors():
    result = summarize_seeds([{"mde": 1, "cd": 4}, {"mde": 3, "cd": 2}])
    assert result == {"mean": {"mde": 2, "cd": 3}, "oracle": {"mde": 1, "cd": 2}}


def test_evaluation_noise_is_batch_independent():
    points = torch.zeros(2, 20, 3)
    together = sample_noise(["a", "b"], 3, points)
    separate = sample_noise(["b"], 3, points[:1])
    torch.testing.assert_close(together[1:], separate, rtol=0, atol=0)
    assert not torch.equal(together[:1], separate)


def test_schedule_warms_up_then_decays_to_zero():
    steps, warmup, peak = 1000, 100, 1e-4
    rates = [learning_rate(step, steps, warmup, peak) for step in range(steps)]
    assert rates[0] == pytest.approx(peak / warmup)
    assert rates[warmup - 1] == pytest.approx(peak)
    assert rates[-1] == 0
    rising, falling = rates[:warmup], rates[warmup - 1 :]
    assert rising == sorted(rising) and falling == sorted(falling, reverse=True)
    assert all(0 <= rate <= peak for rate in rates)


def test_visual_dropout_is_off_until_its_start_and_off_by_default():
    assert not any(drop_dino(step) for step in range(0, 200000, 997))
    assert not any(drop_dino(step, start=500) for step in range(500))
    assert any(drop_dino(step, start=500) for step in range(500, 4000))
    fraction = sum(drop_dino(step, start=0, probability=0.5) for step in range(4000)) / 4000
    assert 0.45 < fraction < 0.55


def test_nonfinite_metrics_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        endpoint_metrics(torch.full((3, 3), float("nan")), torch.zeros(3, 3))
