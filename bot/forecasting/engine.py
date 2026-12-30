"""Core ensemble forecasting engine for Oráculo AB."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from bot.config import BotConfig
from bot.forecasting.calibration import (
    aggregate_binary_forecasts,
    aggregate_cdfs,
    aggregate_multiple_choice,
)
from bot.forecasting.cdf import build_cdf_from_percentiles, summarize_cdf_percentiles
from bot.forecasting.parsers import (
    parse_binary_probability,
    parse_multiple_choice_probabilities,
    parse_numeric_percentiles,
)
from bot.forecasting.prompts import (
    SYSTEM_PROMPT,
    build_binary_prompt,
    build_multiple_choice_prompt,
    build_numeric_prompt,
)
from bot.llm.provider import BudgetExceededError, LLMClient
from bot.metaculus_client import MetaculusClient
from bot.models import (
    ForecastDecision,
    MetaculusQuestion,
    ResearchBundle,
    SingleModelEstimate,
)
from bot.research.orchestrator import run_research_pipeline

logger = logging.getLogger(__name__)


def should_skip_question(q: MetaculusQuestion, config: BotConfig) -> tuple[bool, str]:
    """Determine if a question should be skipped based on prior forecasts and reforecast window."""
    if not q.already_forecasted:
        return False, ""
    if config.reforecast_after_hours <= 0:
        return True, "already forecasted (reforecast disabled)"
    if q.last_forecast_time is None:
        return True, "already forecasted (timestamp unknown)"
    age_hours = (datetime.now(timezone.utc) - q.last_forecast_time).total_seconds() / 3600.0
    if age_hours < config.reforecast_after_hours:
        return True, f"forecasted {age_hours:.1f}h ago (< {config.reforecast_after_hours:.1f}h)"
    return False, f"refreshing forecast ({age_hours:.1f}h old)"


class ForecastingEngine:
    """Orchestrates research, multi-model ensemble inference, calibration, and submission."""

    def __init__(
        self,
        config: BotConfig,
        metaculus_client: MetaculusClient | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.config = config
        self.metaculus = metaculus_client
        self.llm = llm_client or LLMClient(config)

    def _active_model_plan(self) -> list[tuple[str, int]]:
        """Build list of (model_spec, run_index) filtered to models whose provider key is present."""
        avail = set(self.config.available_providers())
        plan: list[tuple[str, int]] = []
        run_counter = 0

        for model_spec in self.config.forecast_models:
            provider, _ = self.llm._split_provider(model_spec)
            if provider not in avail:
                logger.warning("Skipping model '%s' because provider '%s' has no configured key.", model_spec, provider)
                continue
            for _ in range(self.config.ensemble_runs_per_model):
                plan.append((model_spec, run_counter))
                run_counter += 1

        if not plan:
            raise RuntimeError(
                f"No runnable LLM models found! Configured models={self.config.forecast_models}, "
                f"available providers={sorted(avail)}. Set OPENROUTER_API_KEY, GEMINI_API_KEY, GROQ_API_KEY, "
                "OPENAI_API_KEY, ANTHROPIC_API_KEY, or USE_METACULUS_PROXY=true."
            )
        return plan

    def forecast_question(
        self,
        question: MetaculusQuestion,
        research: ResearchBundle | None = None,
        allow_live_markets: bool = True,
    ) -> ForecastDecision:
        """Run full research + ensemble forecasting + calibration for a single question."""
        if research is None:
            research = run_research_pipeline(
                question=question,
                config=self.config,
                metaculus_client=self.metaculus,
                llm_client=self.llm,
                allow_live_markets=allow_live_markets,
            )

        plan = self._active_model_plan()
        estimates: list[SingleModelEstimate] = []
        question_cost = 0.0

        for model_spec, run_idx in plan:
            if question.question_type == "binary":
                prompt = build_binary_prompt(question, research, run_index=run_idx)
            elif question.question_type == "multiple_choice":
                prompt = build_multiple_choice_prompt(question, research, run_index=run_idx)
            else:
                prompt = build_numeric_prompt(question, research, run_index=run_idx)

            try:
                temp = 0.25 if (run_idx % 2 == 0) else 0.45
                llm_resp = self.llm.complete(
                    prompt=prompt,
                    model_spec=model_spec,
                    system_prompt=SYSTEM_PROMPT,
                    temperature=temp,
                )
                question_cost += llm_resp.cost_usd
                est = self._parse_single_estimate(question, model_spec, run_idx, llm_resp.text, llm_resp.cost_usd)
                estimates.append(est)
            except BudgetExceededError:
                logger.warning("Budget cap reached mid-ensemble on question %d; using collected estimates.", question.question_id)
                break
            except Exception as exc:
                logger.warning("Model %s run #%d failed on Q%d: %s", model_spec, run_idx, question.question_id, exc)
                estimates.append(
                    SingleModelEstimate(
                        model_name=model_spec,
                        run_index=run_idx,
                        raw_text="",
                        error=str(exc),
                    )
                )

        return self._aggregate_and_format(question, research, estimates, question_cost)

    def _parse_single_estimate(
        self,
        question: MetaculusQuestion,
        model_spec: str,
        run_idx: int,
        text: str,
        cost_usd: float,
    ) -> SingleModelEstimate:
        try:
            if question.question_type == "binary":
                prob = parse_binary_probability(text)
                return SingleModelEstimate(
                    model_name=model_spec,
                    run_index=run_idx,
                    raw_text=text,
                    binary_prob=prob,
                    cost_usd=cost_usd,
                )
            if question.question_type == "multiple_choice":
                mc = parse_multiple_choice_probabilities(text, question.options)
                return SingleModelEstimate(
                    model_name=model_spec,
                    run_index=run_idx,
                    raw_text=text,
                    mc_probs=mc,
                    cost_usd=cost_usd,
                )
            pcts = parse_numeric_percentiles(text)
            cdf = build_cdf_from_percentiles(
                percentiles=pcts,
                scaling=question.scaling,
                widening_factor=self.config.numeric_tail_widening,
                uniform_floor=self.config.numeric_uniform_floor,
            )
            return SingleModelEstimate(
                model_name=model_spec,
                run_index=run_idx,
                raw_text=text,
                percentiles=pcts,
                cdf=cdf,
                cost_usd=cost_usd,
            )
        except Exception as exc:
            logger.warning("Parse/CDF error from %s run #%d on Q%d: %s", model_spec, run_idx, question.question_id, exc)
            return SingleModelEstimate(
                model_name=model_spec,
                run_index=run_idx,
                raw_text=text,
                cost_usd=cost_usd,
                error=str(exc),
            )

    def _aggregate_and_format(
        self,
        question: MetaculusQuestion,
        research: ResearchBundle,
        estimates: list[SingleModelEstimate],
        total_cost: float,
    ) -> ForecastDecision:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        valid = [e for e in estimates if e.error is None]
        if not valid:
            errors = "; ".join(f"{e.model_name}: {e.error}" for e in estimates)
            raise RuntimeError(f"All ensemble runs failed for Q{question.question_id}: {errors}")

        binary_prob: float | None = None
        mc_probs: dict[str, float] | None = None
        continuous_cdf: list[float] | None = None
        summary_pcts: dict[int, float] | None = None

        if question.question_type == "binary":
            probs = [e.binary_prob for e in valid if e.binary_prob is not None]
            binary_prob = aggregate_binary_forecasts(
                probs,
                min_prob=self.config.binary_min_prob,
                max_prob=self.config.binary_max_prob,
                logit_shrink=self.config.binary_logit_shrink,
            )
            headline = f"**Final Calibrated Probability (YES):** `{binary_prob * 100:.2f}%` (raw mean: `{sum(probs)/len(probs)*100:.2f}%` across {len(probs)} runs)"
        elif question.question_type == "multiple_choice":
            dists = [e.mc_probs for e in valid if e.mc_probs is not None]
            mc_probs = aggregate_multiple_choice(dists, question.options, min_prob=self.config.mc_min_prob)
            lines = [f"- **{opt}:** `{p * 100:.2f}%`" for opt, p in mc_probs.items()]
            headline = "**Final Calibrated Probabilities:**\n" + "\n".join(lines)
        else:
            cdfs = [e.cdf for e in valid if e.cdf is not None]
            continuous_cdf = aggregate_cdfs(
                cdfs,
                scaling=question.scaling,
                uniform_floor=min(0.04, self.config.numeric_uniform_floor),
            )
            summary_pcts = summarize_cdf_percentiles(continuous_cdf, question.scaling)
            pct_str = " | ".join(f"P{k}={v}" for k, v in summary_pcts.items())
            headline = f"**Final Calibrated Distribution ({len(continuous_cdf)}-point CDF):** `{pct_str}` {question.unit}"

        # Build thorough mandatory comment representing actual reasoning & ensemble outputs
        comment_parts = [
            f"### Oráculo AB Autonomous Forecast ({now_utc})",
            headline,
            f"**Ensemble:** {len(valid)}/{len(estimates)} valid runs | **Research sources:** {len(research.sources)} web/news/scraped, {len(research.market_signals)} market signals, {len(research.financial_context)} financial indicators",
        ]
        if research.financial_context:
            comment_parts.append("#### Quantitative Financial Context\n" + "\n".join(f"- {x}" for x in research.financial_context))
        if research.market_signals:
            comment_parts.append("#### Cross-Reference Market Signals\n" + "\n".join(f"- {x}" for x in research.market_signals))

        for i, est in enumerate(valid[:4], start=1):
            excerpt = est.raw_text.strip()[:2600]
            comment_parts.append(f"#### Ensemble Run #{i} ({est.model_name})\n{excerpt}")

        comment_md = "\n\n".join(comment_parts)

        return ForecastDecision(
            post_id=question.post_id,
            question_id=question.question_id,
            question_type=question.question_type,
            title=question.title,
            binary_prob=binary_prob,
            mc_probs=mc_probs,
            continuous_cdf=continuous_cdf,
            summary_percentiles=summary_pcts,
            estimates=estimates,
            comment_markdown=comment_md,
            total_cost_usd=round(total_cost, 6),
            submitted=False,
            created_at_utc=now_utc,
        )
