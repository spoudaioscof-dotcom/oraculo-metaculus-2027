"""Official-spec Metaculus CDF generator, fat-tail protector, and strict validator.

Implements the exact Metaculus API v2 CDF requirements:
- Supports linear and log-scaled (`zero_point != None`) continuous ranges
- Supports both `numeric` (201 points) and `discrete` (`inbound_outcome_count + 1` points)
- Applies conservative tail widening + uniform safety mixture to avoid overconfident tail wipeouts
- Enforces open/closed bound constraints, minimum step >= 5e-5, and max PMF bin cap
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from bot.models import QuestionScaling


def get_max_pmf_value(cdf_size: int, include_wiggle_room: bool = True) -> float:
    """Official Metaculus max single-bin PMF jump constraint."""
    inbound_count = max(1, cdf_size - 1)
    # Standard formula: 0.2 for 200 bins, scaled inversely for discrete questions, capped at 0.59
    raw_cap = min(0.59, 0.2 * (200.0 / inbound_count))
    return raw_cap * (0.95 if include_wiggle_room else 1.0)


def nominal_to_cdf_location(
    value: float,
    range_min: float,
    range_max: float,
    zero_point: float | None = None,
) -> float:
    """Map a nominal x-value to normalized CDF grid location in (-inf, +inf), with [0, 1] inside bounds."""
    if range_max <= range_min:
        raise ValueError(f"Invalid scaling bounds: min={range_min}, max={range_max}")
    if zero_point is None:
        return (value - range_min) / (range_max - range_min)

    if range_min <= zero_point:
        raise ValueError(f"Log-scaled range_min ({range_min}) must be > zero_point ({zero_point})")
    deriv_ratio = (range_max - zero_point) / (range_min - zero_point)
    # For values <= zero_point, clamp just below lower bound in CDF space
    if value <= zero_point:
        return -1.0
    numerator = math.log((value - zero_point) / (range_min - zero_point))
    denominator = math.log(deriv_ratio)
    return numerator / denominator


def cdf_location_to_nominal(
    location: float,
    range_min: float,
    range_max: float,
    zero_point: float | None = None,
) -> float:
    """Inverse mapping from normalized CDF grid location [0, 1] to nominal value."""
    if zero_point is None:
        return range_min + (range_max - range_min) * location
    deriv_ratio = (range_max - zero_point) / (range_min - zero_point)
    return range_min + (range_max - range_min) * ((deriv_ratio**location) - 1.0) / (deriv_ratio - 1.0)


def widen_percentiles(
    percentiles: dict[int, float],
    widening_factor: float = 0.15,
    zero_point: float | None = None,
) -> dict[int, float]:
    """Expand percentile spread around the median to protect against LLM overconfidence."""
    if widening_factor <= 0 or len(percentiles) < 3:
        return dict(percentiles)

    sorted_keys = sorted(percentiles.keys())
    # Estimate median (P50) via linear interpolation if 50 not explicitly present
    if 50 in percentiles:
        median = float(percentiles[50])
    else:
        median = float(np.interp(50.0, sorted_keys, [percentiles[k] for k in sorted_keys]))

    widened: dict[int, float] = {}
    scale = 1.0 + widening_factor

    for p in sorted_keys:
        v = float(percentiles[p])
        if zero_point is not None and v > zero_point and median > zero_point:
            # Widen multiplicatively in log space above zero_point
            log_m = math.log(median - zero_point)
            log_v = math.log(v - zero_point)
            new_v = zero_point + math.exp(log_m + scale * (log_v - log_m))
        else:
            new_v = median + scale * (v - median)
        widened[p] = new_v

    return widened


def _enforce_strictly_increasing_pairs(
    percentiles: dict[int, float],
    range_min: float,
    range_max: float,
) -> list[tuple[float, float]]:
    """Return sorted list of (value, prob_0_to_1) with strictly increasing values and probs."""
    span = max(1e-9, abs(range_max - range_min))
    eps = span * 1e-7

    items = sorted((int(k), float(v)) for k, v in percentiles.items() if 0 < int(k) < 100)
    if len(items) < 2:
        raise ValueError("Need at least 2 interior percentiles (between 1 and 99) to build a CDF.")

    # Force monotonic values (if LLM produced inverted or tied percentiles)
    probs = [p / 100.0 for p, _ in items]
    vals = [v for _, v in items]

    # Sort values if slightly out of order while keeping percentile order
    vals_sorted = sorted(vals)
    cleaned: list[tuple[float, float]] = []
    prev_val: float | None = None
    for val, prob in zip(vals_sorted, probs):
        if prev_val is not None and val <= prev_val:
            val = prev_val + eps
        cleaned.append((val, prob))
        prev_val = val

    return cleaned


def standardize_cdf(
    raw_cdf: Iterable[float],
    open_lower_bound: bool,
    open_upper_bound: bool,
    uniform_floor: float = 0.05,
) -> list[float]:
    """Apply Metaculus official CDF constraints + gentle uniform tail safety mixture."""
    cdf = np.array(list(raw_cdf), dtype=np.float64)
    n = len(cdf)
    if n < 2:
        raise ValueError("CDF must have at least 2 points.")

    # Ensure monotonic non-decreasing input clipped to [0, 1]
    cdf = np.clip(cdf, 0.0, 1.0)
    cdf = np.maximum.accumulate(cdf)

    # Rescale if bounds are closed so no mass leaks outside closed bounds
    scale_lower = 0.0 if open_lower_bound else float(cdf[0])
    scale_upper = 1.0 if open_upper_bound else float(cdf[-1])
    inbound_mass = scale_upper - scale_lower

    if inbound_mass <= 1e-9:
        # Degenerate prediction completely outside bounds: fall back to safe uniform CDF
        locations = np.linspace(0.0, 1.0, n)
        if open_lower_bound and open_upper_bound:
            cdf = 0.05 + 0.90 * locations
        elif open_lower_bound:
            cdf = 0.05 + 0.95 * locations
        elif open_upper_bound:
            cdf = 0.95 * locations
        else:
            cdf = locations
    else:
        rescaled = (cdf - scale_lower) / inbound_mass
        locations = np.linspace(0.0, 1.0, n)

        # Blend with gentle uniform floor to protect against zero-density pockets
        w_unif = max(0.01, min(0.25, uniform_floor))
        if open_lower_bound and open_upper_bound:
            # Reserve at least 0.002 on each tail (strictly within [0.001, 0.999])
            margin = 0.002
            w_main = 1.0 - 2.0 * margin - w_unif
            cdf = margin + w_main * rescaled + w_unif * locations
        elif open_lower_bound:
            margin = 0.002
            w_main = 1.0 - margin - w_unif
            cdf = margin + w_main * rescaled + w_unif * locations
            cdf[-1] = 1.0
        elif open_upper_bound:
            margin = 0.002
            w_main = 1.0 - margin - w_unif
            cdf = w_main * rescaled + w_unif * locations
            cdf[0] = 0.0
        else:
            w_main = 1.0 - w_unif
            cdf = w_main * rescaled + w_unif * locations
            cdf[0] = 0.0
            cdf[-1] = 1.0

    # Cap max PMF bin step using Metaculus official algorithm
    pmf = np.diff(cdf, prepend=0.0, append=1.0)
    cap = get_max_pmf_value(n, include_wiggle_room=True)

    if np.any(pmf[1:-1] > cap):
        def cap_pmf(scale: float) -> np.ndarray:
            return np.concatenate([pmf[:1], np.minimum(cap, scale * pmf[1:-1]), pmf[-1:]])

        lo, hi = 1.0, 1.0
        while float(cap_pmf(hi).sum()) < 1.0 and hi < 1e6:
            hi *= 1.25
        scale = 1.0
        for _ in range(100):
            scale = 0.5 * (lo + hi)
            s = float(cap_pmf(scale).sum())
            if s < 1.0:
                lo = scale
            else:
                hi = scale
            if abs(s - 1.0) < 1e-12 or (hi - lo) < 1e-6:
                break
        pmf = cap_pmf(scale)
        interior_target = float(cdf[-1] - cdf[0])
        interior_sum = float(pmf[1:-1].sum())
        if interior_sum > 0:
            pmf[1:-1] *= interior_target / interior_sum
        cdf = np.cumsum(pmf)[:-1]

    # Enforce strict minimum step >= 5.5e-5 everywhere and exact boundary values
    min_step = 5.5e-5
    if not open_lower_bound:
        cdf[0] = 0.0
    else:
        cdf[0] = max(0.0011, min(0.95, float(cdf[0])))

    if not open_upper_bound:
        cdf[-1] = 1.0
    else:
        cdf[-1] = min(0.9989, max(cdf[0] + min_step * (n - 1), float(cdf[-1])))

    # Forward pass for minimum increment
    for i in range(1, n):
        if cdf[i] < cdf[i - 1] + min_step:
            cdf[i] = cdf[i - 1] + min_step

    # If forward pass pushed past upper target, linearly rescale interior back cleanly
    upper_target = 1.0 if not open_upper_bound else min(0.9989, float(cdf[-1]))
    if cdf[-1] > upper_target + 1e-12:
        low_target = float(cdf[0])
        cdf = low_target + (cdf - cdf[0]) * ((upper_target - low_target) / (cdf[-1] - cdf[0]))

    if not open_lower_bound:
        cdf[0] = 0.0
    if not open_upper_bound:
        cdf[-1] = 1.0

    cdf = np.round(cdf, 10)
    return cdf.tolist()


def build_cdf_from_percentiles(
    percentiles: dict[int, float],
    scaling: QuestionScaling,
    widening_factor: float = 0.15,
    uniform_floor: float = 0.05,
) -> list[float]:
    """Convert extracted LLM percentiles into a validated Metaculus CDF."""
    range_min = scaling.effective_min
    range_max = scaling.effective_max
    zero_point = scaling.zero_point
    cdf_size = scaling.cdf_size

    widened = widen_percentiles(percentiles, widening_factor=widening_factor, zero_point=zero_point)
    pairs = _enforce_strictly_increasing_pairs(widened, range_min, range_max)

    # Convert values to normalized CDF x-locations
    locs: list[float] = []
    heights: list[float] = []
    for val, prob in pairs:
        loc = nominal_to_cdf_location(val, range_min, range_max, zero_point=zero_point)
        locs.append(loc)
        heights.append(prob)

    # Anchor tails cleanly outside [0, 1] so linear interpolation works over the full [0, 1] grid
    left_span = max(0.25, locs[1] - locs[0]) if len(locs) > 1 else 0.25
    right_span = max(0.25, locs[-1] - locs[-2]) if len(locs) > 1 else 0.25

    ext_locs = [min(locs[0] - left_span * 1.5, -0.5)] + locs + [max(locs[-1] + right_span * 1.5, 1.5)]
    ext_heights = [0.0] + heights + [1.0]

    # Ensure strictly increasing x-locations for np.interp
    for i in range(1, len(ext_locs)):
        if ext_locs[i] <= ext_locs[i - 1]:
            ext_locs[i] = ext_locs[i - 1] + 1e-6

    grid = np.linspace(0.0, 1.0, cdf_size)
    raw_cdf = np.interp(grid, ext_locs, ext_heights)

    final_cdf = standardize_cdf(
        raw_cdf,
        open_lower_bound=scaling.open_lower_bound,
        open_upper_bound=scaling.open_upper_bound,
        uniform_floor=uniform_floor,
    )
    validate_metaculus_cdf(final_cdf, scaling)
    return final_cdf


def summarize_cdf_percentiles(cdf: list[float], scaling: QuestionScaling) -> dict[int, float]:
    """Invert a standardized CDF back into human-readable summary percentiles (P10, P25, P50, P75, P90)."""
    grid = np.linspace(0.0, 1.0, len(cdf))
    out: dict[int, float] = {}
    for p in (10, 25, 50, 75, 90):
        target = p / 100.0
        loc = float(np.interp(target, cdf, grid))
        val = cdf_location_to_nominal(
            loc, scaling.effective_min, scaling.effective_max, scaling.zero_point
        )
        out[p] = round(val, 4)
    return out


def validate_metaculus_cdf(cdf: list[float], scaling: QuestionScaling) -> None:
    """Assert every Metaculus API v2 CDF invariant before submission."""
    expected_len = scaling.cdf_size
    if len(cdf) != expected_len:
        raise ValueError(f"CDF length {len(cdf)} != expected {expected_len}")

    if any(math.isnan(x) or math.isinf(x) for x in cdf):
        raise ValueError("CDF contains NaN or Inf")

    if not scaling.open_lower_bound and abs(cdf[0] - 0.0) > 1e-6:
        raise ValueError(f"Closed lower bound requires cdf[0] == 0.0, got {cdf[0]}")
    if scaling.open_lower_bound and cdf[0] < 0.001:
        raise ValueError(f"Open lower bound requires cdf[0] >= 0.001, got {cdf[0]}")

    if not scaling.open_upper_bound and abs(cdf[-1] - 1.0) > 1e-6:
        raise ValueError(f"Closed upper bound requires cdf[-1] == 1.0, got {cdf[-1]}")
    if scaling.open_upper_bound and cdf[-1] > 0.999:
        raise ValueError(f"Open upper bound requires cdf[-1] <= 0.999, got {cdf[-1]}")

    max_step = get_max_pmf_value(len(cdf), include_wiggle_room=False) + 1e-6
    for i in range(len(cdf) - 1):
        diff = cdf[i + 1] - cdf[i]
        if diff < 4.99e-5:
            raise ValueError(f"CDF step too small at index {i}: {diff:.8f} < 5e-5")
        if diff > max_step:
            raise ValueError(f"CDF step too large at index {i}: {diff:.6f} > {max_step:.6f}")
