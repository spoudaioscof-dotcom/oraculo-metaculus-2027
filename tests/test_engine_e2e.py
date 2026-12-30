"""End-to-end integration tests of ForecastingEngine across all 4 Metaculus question types."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from bot.config import BotConfig
from bot.forecasting.cdf import validate_metaculus_cdf
from bot.forecasting.engine import ForecastingEngine, should_skip_question
from bot.llm.provider import BudgetExceededError, LLMClient, LLMResponse
from bot.models import MetaculusQuestion, QuestionScaling, ResearchBundle


class FakeLLMClient(LLMClient):
    """Deterministic stub LLM client for CI and offline end-to-end testing."""

    def __init__(self, config: BotConfig, responses: list[str], cost_per_call: float = 0.01) -> None:
        super().__init__(config)
        self._responses = responses
        self._idx = 0
        self._cost = cost_per_call

    def complete(self, prompt: str, model_spec: str, system_prompt: str = "", temperature: float = 0.3, max_tokens: int | None = None, max_retries: int = 3) -> LLMResponse:
        if self.total_cost_usd >= self.config.max_cost_per_run_usd:
            raise BudgetExceededError("Budget hit in fake LLM")
        txt = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        self.total_cost_usd += self._cost
        self.total_calls += 1
        return LLMResponse(text=txt, model=model_spec, input_tokens=500, output_tokens=300, cost_usd=self._cost)


def _make_config() -> BotConfig:
    return BotConfig(
        gemini_api_key="test-key",
        groq_api_key="test-key",
        forecast_models=["gemini/gemini-2.5-flash", "groq/llama-3.3-70b-versatile"],
        ensemble_runs_per_model=1,
        max_cost_per_run_usd=1.0,
    )


def _dummy_research(qid: int) -> ResearchBundle:
    return ResearchBundle(
        question_id=qid,
        market_signals=["[Polymarket | Vol $100,000] Sample market -> Yes: 62.0%, No: 38.0%"],
        financial_context=["[Yahoo Finance | NVDA] Spot=140 | AnnVol=45%"],
        formatted_brief="Verified evidence summary for test.",
    )


def test_e2e_binary_forecast() -> None:
    cfg = _make_config()
    q = MetaculusQuestion(post_id=101, question_id=201, title="Will X happen?", question_type="binary")
    llm = FakeLLMClient(
        cfg,
        [
            'Analysis A\n```json\n{"probability_yes": 0.70}\n```\nFINAL_PROBABILITY: 70%',
            'Analysis B\n```json\n{"probability_yes": 0.50}\n```\nFINAL_PROBABILITY: 50%',
        ],
    )
    engine = ForecastingEngine(cfg, llm_client=llm)
    decision = engine.forecast_question(q, research=_dummy_research(q.question_id))
    payload = decision.to_metaculus_payload()

    assert payload["continuous_cdf"] is None
    assert payload["probability_yes_per_category"] is None
    assert 0.55 <= payload["probability_yes"] <= 0.62
    assert "Oráculo AB Autonomous Forecast" in decision.comment_markdown
    assert len(decision.estimates) == 2


def test_e2e_multiple_choice_forecast() -> None:
    cfg = _make_config()
    opts = ["Alpha", "Beta", "Gamma"]
    q = MetaculusQuestion(post_id=102, question_id=202, title="Who wins?", question_type="multiple_choice", options=opts)
    llm = FakeLLMClient(
        cfg,
        [
            '```json\n{"probabilities": {"Alpha": 60, "Beta": 30, "Gamma": 10}}\n```',
            '```json\n{"probabilities": {"Alpha": 50, "Beta": 40, "Gamma": 10}}\n```',
        ],
    )
    engine = ForecastingEngine(cfg, llm_client=llm)
    decision = engine.forecast_question(q, research=_dummy_research(q.question_id))
    payload = decision.to_metaculus_payload()
    probs = payload["probability_yes_per_category"]

    assert set(probs.keys()) == set(opts)
    assert abs(sum(probs.values()) - 1.0) < 1e-6
    assert probs["Alpha"] > probs["Beta"] > probs["Gamma"] >= 0.015


def test_e2e_numeric_and_discrete_forecast() -> None:
    cfg = _make_config()
    scaling = QuestionScaling(
        range_min=-0.5,
        range_max=15.5,
        nominal_min=0,
        nominal_max=15,
        open_lower_bound=False,
        open_upper_bound=False,
        inbound_outcome_count=16,
    )
    q = MetaculusQuestion(
        post_id=103,
        question_id=203,
        title="How many cabinet members remain?",
        question_type="discrete",
        unit="members",
        scaling=scaling,
    )
    llm = FakeLLMClient(
        cfg,
        [
            '```json\n{"percentiles": {"1": 1, "5": 2, "10": 3, "20": 5, "40": 7, "50": 8, "60": 9, "80": 11, "90": 12, "95": 13, "99": 14}}\n```',
            '```json\n{"percentiles": {"1": 0, "5": 1, "10": 2, "20": 4, "40": 6, "50": 7, "60": 8, "80": 10, "90": 11, "95": 12, "99": 14}}\n```',
        ],
    )
    engine = ForecastingEngine(cfg, llm_client=llm)
    decision = engine.forecast_question(q, research=_dummy_research(q.question_id))
    payload = decision.to_metaculus_payload()
    cdf = payload["continuous_cdf"]

    assert len(cdf) == 17
    validate_metaculus_cdf(cdf, scaling)
    assert decision.summary_percentiles is not None
    assert 5.0 <= decision.summary_percentiles[50] <= 10.0


def test_should_skip_question_reforecast_logic() -> None:
    cfg_no_ref = BotConfig(reforecast_after_hours=0)
    q_done = MetaculusQuestion(
        post_id=1,
        question_id=1,
        title="T",
        question_type="binary",
        already_forecasted=True,
        last_forecast_time=datetime.now(timezone.utc) - timedelta(hours=48),
    )
    skip, _ = should_skip_question(q_done, cfg_no_ref)
    assert skip is True

    cfg_24h = BotConfig(reforecast_after_hours=24)
    skip_old, _ = should_skip_question(q_done, cfg_24h)
    assert skip_old is False

    q_fresh = q_done.model_copy(update={"last_forecast_time": datetime.now(timezone.utc) - timedelta(hours=4)})
    skip_fresh, _ = should_skip_question(q_fresh, cfg_24h)
    assert skip_fresh is True
