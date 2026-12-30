"""Backtest harness for resolved Metaculus binary questions (Brier Score & Log Score).

Warning: Live web search on already-resolved historical questions causes data leakage.
Therefore, backtesting runs with `allow_live_markets=False` and pure base-rate / description
context (or pre-cutoff frozen snapshots), measuring calibration & prompt quality cleanly.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from bot.config import BotConfig
from bot.forecasting.engine import ForecastingEngine
from bot.metaculus_client import MetaculusClient
from bot.models import ResearchBundle

logger = logging.getLogger(__name__)


@dataclass
class BacktestItem:
    post_id: int
    question_id: int
    title: str
    resolution: str
    outcome: float
    predicted_prob: float
    brier_score: float
    log_score: float
    cost_usd: float


def compute_brier(prob: float, outcome: float) -> float:
    return (prob - outcome) ** 2


def compute_log_score(prob: float, outcome: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, prob))
    return math.log(p) if outcome >= 0.5 else math.log(1.0 - p)


def run_binary_backtest(
    tournament: str | int,
    config: BotConfig,
    limit: int = 10,
    output_path: str | None = None,
) -> dict[str, object]:
    """Evaluate calibration on resolved binary questions WITHOUT live search leakage."""
    items: list[BacktestItem] = []

    with MetaculusClient(config) as mc:
        questions = mc.list_tournament_questions(tournament, statuses="resolved", include_groups=False, limit=limit * 3)
        binary_resolved = [
            q for q in questions
            if q.question_type == "binary" and str(q.resolution).lower() in {"yes", "no"}
        ][:limit]

        engine = ForecastingEngine(config, metaculus_client=mc)
        try:
            for q in binary_resolved:
                outcome = 1.0 if str(q.resolution).lower() == "yes" else 0.0
                # Leak-free empty live research bundle (evaluates base-rate + calibration strictly from question text)
                frozen_research = ResearchBundle(
                    question_id=q.question_id,
                    formatted_brief="Backtest leak-free mode: external live search disabled to prevent future leakage.",
                )
                decision = engine.forecast_question(q, research=frozen_research, allow_live_markets=False)
                assert decision.binary_prob is not None
                brier = compute_brier(decision.binary_prob, outcome)
                lscore = compute_log_score(decision.binary_prob, outcome)
                items.append(
                    BacktestItem(
                        post_id=q.post_id,
                        question_id=q.question_id,
                        title=q.title,
                        resolution=str(q.resolution),
                        outcome=outcome,
                        predicted_prob=decision.binary_prob,
                        brier_score=round(brier, 5),
                        log_score=round(lscore, 5),
                        cost_usd=decision.total_cost_usd,
                    )
                )
                logger.info(
                    "Backtest Q%d (%s): pred=%.3f | res=%s | Brier=%.4f | Log=%.4f",
                    q.question_id, q.title[:50], decision.binary_prob, q.resolution, brier, lscore
                )
        finally:
            engine.llm.close()

    n = len(items)
    summary = {
        "tournament": str(tournament),
        "n_evaluated": n,
        "mean_brier": round(sum(i.brier_score for i in items) / n, 5) if n else None,
        "mean_log_score": round(sum(i.log_score for i in items) / n, 5) if n else None,
        "total_cost_usd": round(sum(i.cost_usd for i in items), 5),
        "items": [asdict(i) for i in items],
    }

    if output_path:
        Path(output_path).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary
