"""Aggregation algorithms operating on model updates."""
import math
import torch
from defenses.validation import validate_updates
from defenses.fuzzy_reliability import fuzzy_scores


def aggregate(updates, method="fedavg", sample_counts=None, trim_ratio=0.2):
    validate_updates(updates)
    if method not in {"fedavg", "median", "trimmed_mean", "fuzzy"}:
        raise ValueError(f"Unknown aggregation method: {method}")
    if not math.isfinite(trim_ratio) or not 0 <= trim_ratio < .5:
        raise ValueError("trim_ratio must be finite and in [0, 0.5)")
    diagnostics = None
    if method == "fuzzy":
        weights, diagnostics = fuzzy_scores(updates)
    elif method == "fedavg":
        weights = torch.as_tensor([1] * len(updates) if sample_counts is None else sample_counts, dtype=torch.float64).clone()
        if weights.shape != (len(updates),) or not torch.isfinite(weights).all() or (weights <= 0).any() or not torch.equal(weights, weights.floor()):
            raise ValueError("One finite positive integer sample count per client required")
        weights /= weights.max()  # Normalize safely before summing large counts.
        weights /= weights.sum()
    result = {}
    for key in updates[0]:
        stack = torch.stack([update[key].float() for update in updates])
        if method in {"fedavg", "fuzzy"}:
            shape = [len(updates)] + [1] * (stack.ndim - 1)
            result[key] = (stack * weights.to(stack).view(shape)).sum(0)
        elif method == "median":
            result[key] = stack.median(dim=0).values
        elif method == "trimmed_mean":
            trim = int(len(updates) * trim_ratio)
            if 2 * trim >= len(updates):
                raise ValueError("trim_ratio removes all client updates.")
            sorted_values = stack.sort(dim=0).values
            result[key] = sorted_values[trim:len(updates)-trim].mean(0)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
    if any(not torch.isfinite(value).all() for value in result.values()):
        raise ValueError("Aggregation produced nonfinite parameters")
    return result, diagnostics

