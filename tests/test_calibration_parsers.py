"""Unit tests for LLM output parsers and calibration guardrails."""
from __future__ import annotations

import pytest

from bot.forecasting.calibration import (
    aggregate_binary_forecasts,
    aggregate_multiple_choice,
    clamp_and_shrink_binary,
)
from bot.forecasting.parsers import (
    parse_binary_probability,
    parse_multiple_choice_probabilities,
    parse_numeric_percentiles,
)


def test_binary_parser_json_and_regex() -> None:
    t1 = 'Reasoning...\n```json\n{"probability_yes": 0.67}\n```\nFINAL_PROBABILITY: 67.0%'
    assert abs(parse_binary_probability(t1) - 0.67) < 1e-6

    t2 = "After checking evidence.\nFINAL_PROBABILITY: 18.5%"
    assert abs(parse_binary_probability(t2) - 0.185) < 1e-6

    t3 = "My final estimate is 82% chance"
    assert abs(parse_binary_probability(t3) - 0.82) < 1e-6


def test_binary_clamping_and_shrinkage() -> None:
    # Extreme 99.9% must be clamped to <= 97.5%
    assert clamp_and_shrink_binary(0.999) <= 0.975
    assert clamp_and_shrink_binary(0.001) >= 0.025
    # 50% stays 50%
    assert abs(clamp_and_shrink_binary(0.50) - 0.50) < 1e-6
    # Plain mean aggregation
    agg = aggregate_binary_forecasts([0.20, 0.40, 0.60])
    assert 0.38 <= agg <= 0.43


def test_multiple_choice_parser_and_normalization() -> None:
    opts = ["Candidate A", "Candidate B", "Other"]
    txt = '```json\n{"probabilities": {"Candidate A": 55, "Candidate B": 45, "Other": 0}}\n```'
    parsed = parse_multiple_choice_probabilities(txt, opts)
    assert abs(sum(parsed.values()) - 1.0) < 1e-6

    agg = aggregate_multiple_choice([parsed, {"Candidate A": 0.5, "Candidate B": 0.5, "Other": 0.0}], opts, min_prob=0.015)
    assert abs(sum(agg.values()) - 1.0) < 1e-6
    assert agg["Other"] >= 0.015  # Safety floor protects against 0% wipeout!


def test_numeric_percentile_parser_formats() -> None:
    txt = """
    Analysis done.
    Percentile 1: -50.5
    Percentile 5: -20
    Percentile 10: 0
    Percentile 20: 15.2
    Percentile 50: 45
    Percentile 80: 90
    Percentile 90: 120
    Percentile 99: 200
    """
    pcts = parse_numeric_percentiles(txt)
    assert pcts[1] == -50.5
    assert pcts[50] == 45.0
    assert pcts[99] == 200.0

    txt_json = '```json\n{"percentiles": {"1": "1.2k", "10": "$2,500", "25": 4000, "50": 6000, "75": 8500, "90": 12000, "99": 25000}}\n```'
    pcts2 = parse_numeric_percentiles(txt_json)
    assert pcts2[1] == 1200.0
    assert pcts2[10] == 2500.0
    assert pcts2[99] == 25000.0
