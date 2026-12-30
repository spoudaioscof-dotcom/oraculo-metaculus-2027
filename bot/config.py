"""Central configuration and tournament registry for Oráculo AB."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

# Official Metaculus Tournament Registry (Verified Dec 30, 2026 for Spring 2027)
TOURNAMENTS: dict[str, int | str] = {
    "bot-testing-area": 32977,
    "minibench": "minibench",
    "spring-futureeval-2027": 33232,
    "spring-2027": 33232,
    "market-pulse-26q4": "market-pulse-26q4",
    "market-pulse-27q1": "market-pulse-27q1",
}


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_list(key: str, default: list[str]) -> list[str]:
    val = os.getenv(key)
    if not val or not val.strip():
        return default
    return [item.strip() for item in val.split(",") if item.strip()]


@dataclass
class BotConfig:
    """Runtime configuration loaded from environment variables."""

    # Metaculus API
    metaculus_token: str = field(default_factory=lambda: os.getenv("METACULUS_TOKEN", "").strip())
    metaculus_api_base: str = "https://www.metaculus.com/api"
    use_metaculus_proxy: bool = field(default_factory=lambda: _env_bool("USE_METACULUS_PROXY", False))

    # LLM Provider Keys
    openrouter_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "").strip())
    gemini_api_key: str = field(
        default_factory=lambda: (
            os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
        )
    )
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "").strip())

    # Research Provider Keys (all optional — free sources work out of the box)
    asknews_api_key: str = field(default_factory=lambda: os.getenv("ASKNEWS_API_KEY", "").strip())
    asknews_client_id: str = field(default_factory=lambda: os.getenv("ASKNEWS_CLIENT_ID", "").strip())
    asknews_secret: str = field(default_factory=lambda: os.getenv("ASKNEWS_SECRET", "").strip())
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", "").strip())

    # Model Ensemble & Research
    forecast_models: list[str] = field(
        default_factory=lambda: _env_list(
            "FORECAST_MODELS",
            ["gemini/gemini-3.5-flash", "gemini/gemini-3.5-flash-lite", "groq/llama-3.3-70b-versatile"],
        )
    )
    research_model: str = field(
        default_factory=lambda: os.getenv("RESEARCH_MODEL", "gemini/gemini-3.5-flash-lite").strip()
    )
    ensemble_runs_per_model: int = field(
        default_factory=lambda: max(1, int(os.getenv("ENSEMBLE_RUNS_PER_MODEL", "2")))
    )

    # Calibration Guardrails (Evidence-based from Metaculus Summer 2026 Survey)
    binary_min_prob: float = 0.025
    binary_max_prob: float = 0.975
    binary_logit_shrink: float = 0.92  # Gentle shrinkage toward 50% in logit space to prevent log-loss blowups
    mc_min_prob: float = 0.015         # Floor per multiple-choice option
    numeric_tail_widening: float = 0.15  # 15% widening of numeric/discrete dispersion to protect tails
    numeric_uniform_floor: float = 0.05  # 5% uniform safety mixture inside CDF bounds

    # Execution Controls
    default_tournament: str = field(
        default_factory=lambda: os.getenv("DEFAULT_TOURNAMENT", "bot-testing-area").strip()
    )
    submit_predictions: bool = field(default_factory=lambda: _env_bool("SUBMIT_PREDICTIONS", False))
    max_cost_per_run_usd: float = field(
        default_factory=lambda: float(os.getenv("MAX_COST_PER_RUN_USD", "2.00"))
    )
    max_questions_per_run: int = field(
        default_factory=lambda: int(os.getenv("MAX_QUESTIONS_PER_RUN", "15"))
    )
    reforecast_after_hours: float = field(
        default_factory=lambda: float(os.getenv("REFORECAST_AFTER_HOURS", "0"))
    )
    max_scrape_pages: int = field(
        default_factory=lambda: int(os.getenv("MAX_SCRAPE_PAGES", "4"))
    )
    llm_timeout_seconds: float = 120.0
    http_timeout_seconds: float = 20.0
    max_tokens_forecast: int = 3500  # High enough so reasoning models never truncate final answer!

    def resolve_tournament(self, tournament: str | int) -> int | str:
        if isinstance(tournament, int):
            return tournament
        key = str(tournament).strip().lower()
        return TOURNAMENTS.get(key, tournament)

    def available_providers(self) -> list[str]:
        providers: list[str] = []
        if self.use_metaculus_proxy and self.metaculus_token:
            providers.append("metaculus")
        if self.openrouter_api_key:
            providers.append("openrouter")
        if self.gemini_api_key:
            providers.append("gemini")
        if self.groq_api_key:
            providers.append("groq")
        if self.openai_api_key:
            providers.append("openai")
        if self.anthropic_api_key:
            providers.append("anthropic")
        return providers
