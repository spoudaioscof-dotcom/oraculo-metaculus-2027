"""Oráculo AB — CLI Entrypoint for Autonomous Metaculus Tournament Forecasting."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from bot.config import BotConfig
from bot.evaluation.backtest import run_binary_backtest
from bot.forecasting.engine import ForecastingEngine, should_skip_question
from bot.llm.provider import BudgetExceededError, LLMClient
from bot.metaculus_client import MetaculusClient
from bot.research.orchestrator import run_research_pipeline


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("primp").setLevel(logging.WARNING)
    logging.getLogger("ddgs").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("yfinance").setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Oráculo AB — Autonomous Probabilistic Forecasting Bot for Metaculus FutureEval 2027"
    )
    parser.add_argument(
        "--tournament",
        type=str,
        default=None,
        help="Tournament slug or ID (e.g. bot-testing-area, minibench, spring-futureeval-2027, market-pulse-27q1)",
    )
    parser.add_argument(
        "--post-id",
        type=int,
        default=None,
        help="Forecast a single specific Metaculus post ID",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max questions to process in this run",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Actually submit forecasts and mandatory comments to Metaculus (overrides SUBMIT_PREDICTIONS=false)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Force dry-run mode (never submit to Metaculus)",
    )
    parser.add_argument(
        "--reforecast-hours",
        type=float,
        default=None,
        help="Re-forecast previously answered questions older than N hours (e.g. 24 for Market Pulse)",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="Hard USD spending cap for this run",
    )
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="Fetch open questions and test free research pipeline WITHOUT calling any paid LLM or submitting",
    )
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Run leak-free binary calibration backtest on resolved questions in --tournament",
    )
    parser.add_argument(
        "--save-run",
        type=str,
        default=None,
        help="Save full JSON trace of decisions to file path",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging(verbose=args.verbose)
    logger = logging.getLogger("oraculo.main")

    config = BotConfig()
    if args.limit is not None:
        config.max_questions_per_run = args.limit
    if args.reforecast_hours is not None:
        config.reforecast_after_hours = args.reforecast_hours
    if args.max_cost is not None:
        config.max_cost_per_run_usd = args.max_cost

    submit = config.submit_predictions
    if args.submit:
        submit = True
    if args.dry_run:
        submit = False

    tournament = args.tournament or config.default_tournament

    if args.backtest:
        out_file = args.save_run or f"runs/backtest_{tournament}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.json"
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        summary = run_binary_backtest(tournament=tournament, config=config, limit=args.limit or 10, output_path=out_file)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    logger.info(
        "Starting Oráculo AB | tournament=%s | submit=%s | models=%s | providers=%s | max_cost=$%.2f",
        tournament,
        submit,
        config.forecast_models,
        config.available_providers(),
        config.max_cost_per_run_usd,
    )

    with MetaculusClient(config) as mc:
        if args.post_id:
            questions = [mc.get_question(args.post_id)]
        else:
            questions = mc.list_tournament_questions(tournament, statuses="open", include_groups=True, limit=100)

        logger.info("Found %d open supported questions in '%s'.", len(questions), tournament)

        if args.probe_only:
            sample = questions[: max(1, min(3, args.limit or 3))]
            probe_out = []
            for q in sample:
                bundle = run_research_pipeline(q, config, metaculus_client=mc, llm_client=None)
                logger.info(
                    "PROBE Q%d [%s] '%s' -> sources=%d, markets=%d, finance=%d",
                    q.question_id,
                    q.question_type,
                    q.title[:70],
                    len(bundle.sources),
                    len(bundle.market_signals),
                    len(bundle.financial_context),
                )
                probe_out.append(
                    {
                        "post_id": q.post_id,
                        "question_id": q.question_id,
                        "type": q.question_type,
                        "title": q.title,
                        "cdf_size": q.scaling.cdf_size if q.question_type in {"numeric", "discrete"} else None,
                        "sources_count": len(bundle.sources),
                        "scraped_count": sum(1 for s in bundle.sources if "scraped" in s.source_type),
                        "market_signals": bundle.market_signals,
                        "financial_context": bundle.financial_context,
                    }
                )
            print(json.dumps(probe_out, indent=2, ensure_ascii=False))
            return 0

        to_process = []
        skipped = 0
        for q in questions:
            skip, reason = should_skip_question(q, config)
            if skip:
                skipped += 1
                logger.debug("Skip Q%d (%s): %s", q.question_id, q.title[:45], reason)
            else:
                to_process.append(q)

        logger.info("Questions queued: %d | skipped: %d | cap per run: %d", len(to_process), skipped, config.max_questions_per_run)
        to_process = to_process[: config.max_questions_per_run]

        decisions_dump = []
        succeeded = 0
        failed = 0

        with LLMClient(config) as llm:
            engine = ForecastingEngine(config, metaculus_client=mc, llm_client=llm)
            for q in to_process:
                try:
                    logger.info("Forecasting Q%d [%s]: %s", q.question_id, q.question_type, q.title)
                    decision = engine.forecast_question(q)
                    payload = decision.to_metaculus_payload()

                    if submit:
                        mc.submit_forecast(q.question_id, payload)
                        mc.submit_comment(q.post_id, decision.comment_markdown, is_private=True)
                        decision.submitted = True
                        logger.info("SUBMITTED Q%d + mandatory comment.", q.question_id)
                    else:
                        logger.info(
                            "DRY-RUN Q%d -> binary=%s | mc=%s | pcts=%s | cost=$%.4f",
                            q.question_id,
                            decision.binary_prob,
                            decision.mc_probs,
                            decision.summary_percentiles,
                            decision.total_cost_usd,
                        )

                    decisions_dump.append(decision.model_dump())
                    succeeded += 1

                except BudgetExceededError as exc:
                    logger.warning("Stopping run early due to budget cap: %s", exc)
                    break
                except Exception as exc:
                    failed += 1
                    logger.exception("Failed forecasting Q%d (%s): %s", q.question_id, q.title[:50], exc)

            total_spend = llm.total_cost_usd

    summary_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tournament": str(tournament),
        "submit": submit,
        "succeeded": succeeded,
        "failed": failed,
        "skipped": skipped,
        "total_cost_usd": round(total_spend, 6),
        "decisions": decisions_dump,
    }

    if args.save_run:
        out_path = Path(args.save_run)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Saved full run log to %s", out_path)

    logger.info(
        "Run complete | succeeded=%d | failed=%d | skipped=%d | total_cost=$%.4f",
        succeeded,
        failed,
        skipped,
        total_spend,
    )
    return 0 if (failed == 0 or succeeded > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
