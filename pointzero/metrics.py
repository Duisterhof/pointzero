"""Endpoint metrics in the input units, with one convention for every batch size."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def endpoint_metrics(prediction, target):
    """MDE, half-averaged unsquared Chamfer, and Hungarian matched distance.

    EMD uses rectangular minimum-cost matching when point counts differ. It is
    not a mass-conserving optimal transport distance for unequal cloud sizes.
    MSE is mean squared Euclidean distance, rather than per-coordinate MSE.
    """
    if prediction.ndim != 2 or target.ndim != 2:
        raise ValueError("Expected point clouds [N,3] and [M,3]")
    if prediction.shape[1] != 3 or target.shape[1] != 3:
        raise ValueError("Point clouds must have three coordinates")
    if len(prediction) == 0 or len(target) == 0:
        raise ValueError("Metrics require nonempty point clouds")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("Metrics require finite coordinates")
    distances = cdist(prediction.detach().double().cpu(), target.detach().double().cpu())
    rows, columns = linear_sum_assignment(distances)
    result = {
        "cd": float((distances.min(0).mean() + distances.min(1).mean()) / 2),
        "emd": float(distances[rows, columns].mean()),
    }
    if prediction.shape == target.shape:
        squared = (prediction.double() - target.double()).square().sum(-1)
        result.update(mde=squared.sqrt().mean().item(), mse=squared.mean().item())
    return result


def summarize_seeds(records):
    """Separate per-metric oracle minima from the mean of scalar sample errors."""
    if not records or any(set(row) != set(records[0]) for row in records):
        raise ValueError("Every seed must contain the same metrics")
    return {
        "mean": {key: float(np.mean([row[key] for row in records])) for key in records[0]},
        "oracle": {key: min(row[key] for row in records) for key in records[0]},
    }
