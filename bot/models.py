"""Typed domain models for questions, research bundles, and forecasts."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field

QuestionType = Literal["binary", "multiple_choice", "numeric", "discrete"]


class QuestionScaling(BaseModel):
    range_min: float | None = None
    range_max: float | None = None
    nominal_min: float | None = None
    nominal_max: float | None = None
    zero_point: float | None = None
    open_lower_bound: bool = False
    open_upper_bound: bool = False
    inbound_outcome_count: int | None = None
    continuous_range: list[float] | None = None

    @property
    def cdf_size(self) -> int:
        if self.continuous_range:
            return len(self.continuous_range)
        if self.inbound_outcome_count:
            return int(self.inbound_outcome_count) + 1
        return 201

    @property
    def effective_min(self) -> float:
        if self.range_min is not None:
            return float(self.range_min)
        if self.nominal_min is not None:
            return float(self.nominal_min)
        return 0.0

    @property
    def effective_max(self) -> float:
        if self.range_max is not None:
            return float(self.range_max)
        if self.nominal_max is not None:
            return float(self.nominal_max)
        return 100.0


class MetaculusQuestion(BaseModel):
    post_id: int
    question_id: int
    title: str
    question_type: QuestionType
    status: str = "open"
    url: str = ""
    description: str = ""
    resolution_criteria: str = ""
    fine_print: str = ""
    unit: str = ""
    options: list[str] = Field(default_factory=list)
    scaling: QuestionScaling = Field(default_factory=QuestionScaling)
    open_lower_bound: bool = False
    open_upper_bound: bool = False
    scheduled_close_time: datetime | None = None
    scheduled_resolve_time: datetime | None = None
    published_at: datetime | None = None
    group_label: str = ""
    already_forecasted: bool = False
    last_forecast_time: datetime | None = None
    resolved: bool = False
    resolution: Any = None
    community_prediction: Any = None


class ResearchSource(BaseModel):
    source_type: str  # "web", "news", "scraped_page", "polymarket", "manifold", "metaculus", "finance", "asknews", "wikipedia"
    title: str
    url: str = ""
    published_date: str = ""
    snippet: str = ""


class ResearchBundle(BaseModel):
    question_id: int
    queries_used: list[str] = Field(default_factory=list)
    sources: list[ResearchSource] = Field(default_factory=list)
    market_signals: list[str] = Field(default_factory=list)
    financial_context: list[str] = Field(default_factory=list)
    formatted_brief: str = ""


class SingleModelEstimate(BaseModel):
    model_name: str
    run_index: int
    raw_text: str
    binary_prob: float | None = None
    mc_probs: dict[str, float] | None = None
    percentiles: dict[int, float] | None = None
    cdf: list[float] | None = None
    cost_usd: float = 0.0
    error: str | None = None


class ForecastDecision(BaseModel):
    post_id: int
    question_id: int
    question_type: QuestionType
    title: str
    binary_prob: float | None = None
    mc_probs: dict[str, float] | None = None
    continuous_cdf: list[float] | None = None
    summary_percentiles: dict[int, float] | None = None
    estimates: list[SingleModelEstimate] = Field(default_factory=list)
    comment_markdown: str = ""
    total_cost_usd: float = 0.0
    submitted: bool = False
    created_at_utc: str = ""

    def to_metaculus_payload(self) -> dict[str, Any]:
        if self.question_type == "binary":
            assert self.binary_prob is not None
            return {
                "probability_yes": round(float(self.binary_prob), 6),
                "probability_yes_per_category": None,
                "continuous_cdf": None,
            }
        if self.question_type == "multiple_choice":
            assert self.mc_probs is not None
            return {
                "probability_yes": None,
                "probability_yes_per_category": self.mc_probs,
                "continuous_cdf": None,
            }
        assert self.continuous_cdf is not None
        return {
            "probability_yes": None,
            "probability_yes_per_category": None,
            "continuous_cdf": self.continuous_cdf,
        }
