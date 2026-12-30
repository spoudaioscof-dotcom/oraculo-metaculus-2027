"""Superforecaster prompts tailored for Binary, Multiple Choice, Numeric, and Discrete questions.

Includes perspective diversity across ensemble runs (Outside-View Anchor vs. Scenario Decomposition)
so averaging genuinely cancels model biases.
"""
from __future__ import annotations

from datetime import datetime, timezone

from bot.models import MetaculusQuestion, ResearchBundle

SYSTEM_PROMPT = (
    "You are an elite quantitative superforecaster competing in the Metaculus FutureEval AI Tournament. "
    "You are scored under a proper logarithmic scoring rule (Peer Score), where extreme overconfidence "
    "(e.g., 99% when wrong, or narrow numeric intervals) causes catastrophic point losses. "
    "Always separate base rates (outside view) from recent evidence (inside view), read resolution criteria "
    "word-for-word, check exact dates/deadlines, and quantify uncertainty honestly."
)

PERSPECTIVES = [
    (
        "Analytical Lens: OUTSIDE VIEW & BASE-RATE ANCHOR. Start with historical reference classes, "
        "status-quo persistence, and base rates before updating moderately on fresh news."
    ),
    (
        "Analytical Lens: MECHANISTIC & SCENARIO DECOMPOSITION. Break the event into necessary causal "
        "steps, key actors' incentives, market signals, and concrete failure modes that could cause surprises."
    ),
]


def _question_header(q: MetaculusQuestion) -> str:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    close_str = q.scheduled_close_time.strftime("%Y-%m-%d %H:%M UTC") if q.scheduled_close_time else "Unknown"
    resolve_str = q.scheduled_resolve_time.strftime("%Y-%m-%d %H:%M UTC") if q.scheduled_resolve_time else "Unknown"

    return (
        f"CURRENT DATE/TIME: {today}\n"
        f"QUESTION TITLE: {q.title}\n"
        f"QUESTION TYPE: {q.question_type}\n"
        f"SCHEDULED CLOSE: {close_str} | SCHEDULED RESOLUTION: {resolve_str}\n"
        f"UNIT: {q.unit or 'N/A'}\n\n"
        f"BACKGROUND:\n{q.description[:2500] or 'None provided.'}\n\n"
        f"RESOLUTION CRITERIA:\n{q.resolution_criteria[:2000] or 'None provided.'}\n\n"
        f"FINE PRINT:\n{q.fine_print[:1200] or 'None provided.'}"
    )


def build_binary_prompt(q: MetaculusQuestion, research: ResearchBundle, run_index: int = 0) -> str:
    lens = PERSPECTIVES[run_index % len(PERSPECTIVES)]
    return f"""{_question_header(q)}

RESEARCH DOSSIER:
{research.formatted_brief}

---
INSTRUCTIONS ({lens}):
Work through these steps concisely before committing to a number:
1. Exact resolution check: What exact condition and deadline triggers YES vs NO? Could it already be resolved or effectively locked in?
2. Blind Base Rate (Outside View): Ignoring headlines, what is the historical frequency of similar events in this timeframe?
3. Key Evidence & Market Signals (Inside View): How do primary sources, live data, or prediction markets shift the probability? Note any contradictions or stale dates.
4. Steelman BOTH sides:
   - Strongest case for YES
   - Strongest case for NO (including unexpected tail risks)
5. Calibration check: Remember proper log scoring penalizes overconfidence heavily. Keep probabilities well-calibrated.

End your response with BOTH a JSON block AND a final line in this exact format:
```json
{{"probability_yes": 0.42}}
```
FINAL_PROBABILITY: 42.0%
"""


def build_multiple_choice_prompt(q: MetaculusQuestion, research: ResearchBundle, run_index: int = 0) -> str:
    lens = PERSPECTIVES[run_index % len(PERSPECTIVES)]
    options_list = "\n".join(f"- {opt}" for opt in q.options)
    json_example = ", ".join(f'"{opt}": {round(100.0 / max(1, len(q.options)), 1)}' for opt in q.options)

    return f"""{_question_header(q)}

OPTIONS (mutually exclusive & exhaustive):
{options_list}

RESEARCH DOSSIER:
{research.formatted_brief}

---
INSTRUCTIONS ({lens}):
Work through these steps concisely:
1. Verify exact resolution rules and deadline for each option.
2. Identify the status-quo / default option and historical base rates.
3. Weigh primary evidence, live data, and market signals for EACH option.
4. Account for surprise / tail scenarios so no plausible option is assigned 0%.
5. Assign probabilities (in percentages summing to 100%) for EVERY exact option label below.

End your response with a JSON block using the EXACT option strings as keys:
```json
{{"probabilities": {{{json_example}}}}}
```
"""


def build_numeric_prompt(q: MetaculusQuestion, research: ResearchBundle, run_index: int = 0) -> str:
    lens = PERSPECTIVES[run_index % len(PERSPECTIVES)]
    sc = q.scaling
    n_min = sc.nominal_min if sc.nominal_min is not None else sc.effective_min
    n_max = sc.nominal_max if sc.nominal_max is not None else sc.effective_max

    lower_msg = (
        f"Lower bound {n_min} is OPEN (outcomes strictly below {n_min} are possible)."
        if sc.open_lower_bound
        else f"Lower bound {n_min} is CLOSED (outcomes cannot be below {n_min})."
    )
    upper_msg = (
        f"Upper bound {n_max} is OPEN (outcomes strictly above {n_max} are possible)."
        if sc.open_upper_bound
        else f"Upper bound {n_max} is CLOSED (outcomes cannot be above {n_max})."
    )
    discrete_note = (
        "This is a DISCRETE question (integer/step outcomes), though percentiles may still be expressed smoothly across the range."
        if q.question_type == "discrete"
        else "This is a CONTINUOUS NUMERIC question."
    )
    log_note = (
        f"Note: Scale is LOGARITHMIC with zero_point={sc.zero_point}. All percentile values must be strictly greater than {sc.zero_point}."
        if sc.zero_point is not None
        else "Note: Scale is LINEAR."
    )

    return f"""{_question_header(q)}

SCALE & BOUNDS:
- {discrete_note}
- {log_note}
- {lower_msg}
- {upper_msg}
- Unit of measure: {q.unit or 'standard units defined in resolution criteria'}

RESEARCH DOSSIER:
{research.formatted_brief}

---
INSTRUCTIONS ({lens}):
Work through these steps carefully:
1. Confirm exact units (e.g., %, USD, billions, basis points, count) so there is zero scale/order-of-magnitude error!
2. Establish the current baseline / spot value and historical range (and realized volatility if financial/macro).
3. Model realistic LOW tail (10th and 1st percentiles), CENTRAL estimate (50th percentile), and HIGH tail (90th and 99th percentiles).
4. CRITICAL CALIBRATION RULE: LLMs systematically make numeric intervals TOO NARROW, causing massive negative scores. Make your 10th-to-90th percentile interval genuinely wide enough to cover 80% of real-world surprises, and ensure P1 < P5 < P10 < P20 < P40 < P50 < P60 < P80 < P90 < P95 < P99 are strictly increasing raw numbers (NOT percentages of a probability, and NO unit symbols inside the JSON values).

End your response with a JSON block AND plain lines in this exact format:
```json
{{"percentiles": {{"1": 10.0, "5": 15.0, "10": 20.0, "20": 28.0, "40": 42.0, "50": 50.0, "60": 58.0, "80": 72.0, "90": 85.0, "95": 95.0, "99": 115.0}}}}
```
Percentile 1: <number>
Percentile 5: <number>
Percentile 10: <number>
Percentile 20: <number>
Percentile 40: <number>
Percentile 50: <number>
Percentile 60: <number>
Percentile 80: <number>
Percentile 90: <number>
Percentile 95: <number>
Percentile 99: <number>
"""
