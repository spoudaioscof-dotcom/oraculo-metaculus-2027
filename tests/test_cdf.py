"""Unit tests for Metaculus CDF generation, tail protection, and API invariant validation."""
from __future__ import annotations

import pytest

from bot.forecasting.calibration import aggregate_cdfs
from bot.forecasting.cdf import (
    build_cdf_from_percentiles,
    summarize_cdf_percentiles,
    validate_metaculus_cdf,
)
from bot.models import QuestionScaling


def test_linear_open_numeric_cdf_valid() -> None:
    scaling = QuestionScaling(
        range_min=-135.0,
        range_max=135.0,
        open_lower_bound=True,
        open_upper_bound=True,
        inbound_outcome_count=200,
    )
    pcts = {1: -90, 5: -60, 10: -40, 20: -20, 40: -5, 50: 5, 60: 15, 80: 35, 90: 55, 95: 75, 99: 110}
    cdf = build_cdf_from_percentiles(pcts, scaling)
    assert len(cdf) == 201
    assert cdf[0] >= 0.001
    assert cdf[-1] <= 0.999
    validate_metaculus_cdf(cdf, scaling)

    summary = summarize_cdf_percentiles(cdf, scaling)
    assert summary[10] < summary[50] < summary[90]


def test_discrete_closed_bounds_cdf_valid() -> None:
    # Real example from Metaculus bot-testing-area post 47238 (15 cabinet members -> 16 outcomes -> 17 CDF points)
    scaling = QuestionScaling(
        range_min=-0.5,
        range_max=15.5,
        nominal_min=0,
        nominal_max=15,
        open_lower_bound=False,
        open_upper_bound=False,
        inbound_outcome_count=16,
    )
    pcts = {1: 1, 5: 2, 10: 3, 20: 4, 40: 6, 50: 7, 60: 8, 80: 10, 90: 11, 95: 12, 99: 14}
    cdf = build_cdf_from_percentiles(pcts, scaling)
    assert len(cdf) == 17
    assert cdf[0] == 0.0
    assert cdf[-1] == 1.0
    validate_metaculus_cdf(cdf, scaling)


def test_log_scaled_numeric_cdf_valid() -> None:
    scaling = QuestionScaling(
        range_min=10.0,
        range_max=10000.0,
        zero_point=0.0,
        open_lower_bound=True,
        open_upper_bound=True,
        inbound_outcome_count=200,
    )
    pcts = {1: 15, 10: 50, 25: 120, 50: 350, 75: 900, 90: 2200, 99: 7500}
    cdf = build_cdf_from_percentiles(pcts, scaling)
    assert len(cdf) == 201
    validate_metaculus_cdf(cdf, scaling)


def test_overconfident_narrow_spike_is_capped_and_valid() -> None:
    """Even if an LLM gives a dangerously narrow distribution, standardization must keep it API-legal."""
    scaling = QuestionScaling(
        range_min=0.0,
        range_max=1000.0,
        open_lower_bound=False,
        open_upper_bound=True,
        inbound_outcome_count=200,
    )
    pcts = {1: 499.0, 10: 499.5, 50: 500.0, 90: 500.5, 99: 501.0}
    cdf = build_cdf_from_percentiles(pcts, scaling)
    assert len(cdf) == 201
    assert cdf[0] == 0.0
    assert cdf[-1] <= 0.999
    validate_metaculus_cdf(cdf, scaling)


def test_out_of_bounds_percentiles_graceful_fallback() -> None:
    scaling = QuestionScaling(
        range_min=0.0,
        range_max=100.0,
        open_lower_bound=False,
        open_upper_bound=False,
        inbound_outcome_count=200,
    )
    pcts = {10: 500.0, 25: 600.0, 50: 700.0, 75: 800.0, 90: 900.0}
    cdf = build_cdf_from_percentiles(pcts, scaling)
    validate_metaculus_cdf(cdf, scaling)


def test_aggregate_cdfs_produces_valid_cdf() -> None:
    scaling = QuestionScaling(
        range_min=0.0,
        range_max=100.0,
        open_lower_bound=True,
        open_upper_bound=True,
        inbound_outcome_count=200,
    )
    c1 = build_cdf_from_percentiles({10: 20, 25: 30, 50: 40, 75: 55, 90: 70}, scaling)
    c2 = build_cdf_from_percentiles({10: 30, 25: 45, 50: 60, 75: 75, 90: 85}, scaling)
    agg = aggregate_cdfs([c1, c2], scaling)
    validate_metaculus_cdf(agg, scaling)
    s = summarize_cdf_percentiles(agg, scaling)
    assert 40.0 <= s[50] <= 60.0
