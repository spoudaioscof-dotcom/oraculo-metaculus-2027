"""Calibration, tail-clamping, and ensemble aggregation.

Directly implements evidence-backed findings from Metaculus Summer 2026:
- Plain mean beats median/judge/extremizer across diverse ensemble runs
- Gentle logit shrinkage + probability clamping [2.5%, 97.5%] protects log-score left tail
- Multiple-choice floor prevents catastrophic zero-probability penalties
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from bot.forecasting.cdf import standardize_cdf, validate_metaculus_cdf
from bot.models import QuestionScaling


def clamp_and_shrink_binary(
    prob: float,
    min_prob: float = 0.025,
    max_prob: float = 0.975,
    logit_shrink: float = 0.92,
) -> float:
    """Apply gentle shrinkage toward 50% in logit space, then clamp extremes."""
    p = max(1e-4, min(1.0 - 1e-4, float(prob)))
    if 0.0 < logit_shrink < 1.0:
        logit = math.log(p / (1.0 - p))
        shrunk_logit = logit * logit_shrink
        p = 1.0 / (1.0 + math.exp(-shrunk_logit))
    return round(max(min_prob, min(max_prob, p)), 6)


def aggregate_binary_forecasts(
    probs: Sequence[float],
    min_prob: float = 0.025,
    max_prob: float = 0.975,
    logit_shrink: float = 0.92,
) -> float:
    """Aggregate ensemble binary probabilities using plain mean + tail protection."""
    valid = [float(p) for p in probs if 0.0 <= float(p) <= 1.0 and not math.isnan(float(p))]
    if not valid:
        raise ValueError("No valid binary probabilities to aggregate.")
    mean_prob = float(np.mean(valid))
    return clamp_and_shrink_binary(
        mean_prob,
        min_prob=min_prob,
        max_prob=max_prob,
        logit_shrink=logit_shrink,
    )


def normalize_multiple_choice(
    probs: dict[str, float],
    options: list[str],
    min_prob: float = 0.015,
) -> dict[str, float]:
    """Normalize multiple-choice probabilities with a safety floor and exact sum == 1.0."""
    n = len(options)
    if n == 0:
        raise ValueError("Multiple-choice question has no options.")

    effective_floor = min(min_prob, 0.5 / n)
    raw = np.array([max(0.0, float(probs.get(opt, 0.0))) for opt in options], dtype=np.float64)
    total = float(raw.sum())
    if total <= 0.0:
        raw = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        raw = raw / total

    # Blend with floor while preserving relative ordering
    dist = effective_floor + (1.0 - n * effective_floor) * raw
    dist = dist / dist.sum()

    rounded = [round(float(x), 6) for x in dist]
    # Adjust largest option so sum is strictly 1.000000
    diff = round(1.0 - sum(rounded), 6)
    max_idx = int(np.argmax(rounded))
    rounded[max_idx] = round(rounded[max_idx] + diff, 6)

    return {opt: val for opt, val in zip(options, rounded)}


def aggregate_multiple_choice(
    estimates: Sequence[dict[str, float]],
    options: list[str],
    min_prob: float = 0.015,
) -> dict[str, float]:
    """Plain mean aggregation across ensemble multiple-choice distributions."""
    if not estimates:
        raise ValueError("No multiple-choice estimates to aggregate.")
    averaged: dict[str, float] = {}
    for opt in options:
        vals = [float(est.get(opt, 0.0)) for est in estimates]
        averaged[opt] = float(np.mean(vals))
    return normalize_multiple_choice(averaged, options, min_prob=min_prob)


def aggregate_cdfs(
    cdfs: Sequence[list[float]],
    scaling: QuestionScaling,
    uniform_floor: float = 0.03,
) -> list[float]:
    """Average ensemble CDFs pointwise (linear opinion pool) and re-standardize."""
    if not cdfs:
        raise ValueError("No CDFs to aggregate.")
    arr = np.array(cdfs, dtype=np.float64)
    mean_cdf = np.mean(arr, axis=0)
    final_cdf = standardize_cdf(
        mean_cdf,
        open_lower_bound=scaling.open_lower_bound,
        open_upper_bound=scaling.open_upper_bound,
        uniform_floor=uniform_floor,
    )
    validate_metaculus_cdf(final_cdf, scaling)
    return final_cdf
