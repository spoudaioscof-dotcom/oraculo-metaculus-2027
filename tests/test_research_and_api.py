"""Tests for Metaculus API question parsing (single & group) and financial trigger detection."""
from __future__ import annotations

from bot.metaculus_client import _parse_question_from_post
from bot.research.financial_data import detect_fred_series, detect_tickers


def test_parse_single_discrete_question() -> None:
    post = {"id": 47238, "title": "Cabinet test", "status": "open", "description": "desc"}
    q_data = {
        "id": 47484,
        "type": "discrete",
        "status": "open",
        "unit": "members",
        "scaling": {
            "range_min": -0.5,
            "range_max": 15.5,
            "nominal_min": 0,
            "nominal_max": 15,
            "open_lower_bound": False,
            "open_upper_bound": False,
            "inbound_outcome_count": 16,
        },
        "my_forecasts": {"latest": {"forecast_values": None}},
    }
    q = _parse_question_from_post(post, q_data)
    assert q is not None
    assert q.question_type == "discrete"
    assert q.scaling.cdf_size == 17
    assert q.already_forecasted is False


def test_parse_group_subquestion_and_already_forecasted() -> None:
    post = {
        "id": 46015,
        "title": "Maximum intraday value of the VIX",
        "status": "open",
        "group_of_questions": {"description": "VIX group desc", "resolution_criteria": "CBOE close"},
    }
    sub_q = {
        "id": 99001,
        "label": "Jan 1 - Jan 15, 2027",
        "type": "numeric",
        "status": "open",
        "scaling": {"range_min": 10, "range_max": 60, "inbound_outcome_count": 200, "open_upper_bound": True},
        "my_forecasts": {"latest": {"forecast_values": [0.0, 0.5, 1.0], "start_time": 1767000000}},
    }
    q = _parse_question_from_post(post, sub_q, group_label="Jan 1 - Jan 15, 2027")
    assert q is not None
    assert "[Jan 1 - Jan 15, 2027]" in q.title
    assert q.already_forecasted is True
    assert q.last_forecast_time is not None


def test_financial_and_macro_trigger_detection() -> None:
    text = "How much will Nvidia (NVDA) outperform Microsoft while the UST 10Y Treasury Yield and VIX move after the FOMC rate decision?"
    tickers = [t for t, _ in detect_tickers(text)]
    fred = [s for s, _ in detect_fred_series(text)]
    assert "NVDA" in tickers
    assert "MSFT" in tickers
    assert "^VIX" in tickers
    assert "DFF" in fred
    assert "DGS10" in fred
