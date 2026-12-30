"""Resilient parsers for LLM forecasting outputs (Binary, Multiple Choice, Numeric/Discrete)."""
from __future__ import annotations

import json
import re
from typing import Any


def _extract_json_block(text: str) -> dict[str, Any] | None:
    """Try extracting the last fenced or bare JSON object from LLM text."""
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    for candidate in reversed(fenced):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _parse_numeric_token(raw: str) -> float:
    """Parse formatted numbers including commas, currency signs, and k/M/B suffixes."""
    cleaned = raw.strip().replace(",", "").replace("_", "")
    cleaned = re.sub(r"^[\$€£R\$]+", "", cleaned).strip()
    multiplier = 1.0
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    elif re.search(r"[kK]$", cleaned) and not re.search(r"e[+-]?\d+$", cleaned, re.IGNORECASE):
        multiplier = 1e3
        cleaned = cleaned[:-1]
    elif re.search(r"[mM]$", cleaned):
        multiplier = 1e6
        cleaned = cleaned[:-1]
    elif re.search(r"[bB]$", cleaned):
        multiplier = 1e9
        cleaned = cleaned[:-1]
    return float(cleaned) * multiplier


def parse_binary_probability(text: str) -> float:
    """Extract binary probability in [0.0, 1.0] from structured LLM output."""
    obj = _extract_json_block(text)
    if obj:
        for key in ("probability_yes", "probability", "final_probability", "prob"):
            if key in obj and obj[key] is not None:
                val = float(obj[key])
                return val / 100.0 if val > 1.0 else val

    # Regex patterns ordered from most explicit to fallback
    patterns = [
        r"(?:FINAL[_\s]*PROBABILITY|PROBABILITY[_\s]*YES|Probability)\s*[:=]\s*\*?\*?(\d+(?:\.\d+)?)\s*%",
        r"(?:FINAL[_\s]*PROBABILITY|PROBABILITY[_\s]*YES|Probability)\s*[:=]\s*\*?\*?(0?\.\d+|1(?:\.0+)?)\b",
        r"(\d+(?:\.\d+)?)\s*%\s*(?:chance|probability|yes)?\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            raw_val = float(matches[-1])
            if "%" in pat or raw_val > 1.0:
                if 0.0 <= raw_val <= 100.0:
                    return raw_val / 100.0
            elif 0.0 <= raw_val <= 1.0:
                return raw_val

    # Last-resort: scan final 5 lines for a percentage
    tail = "\n".join(text.strip().splitlines()[-6:])
    pcts = re.findall(r"(\d{1,3}(?:\.\d+)?)\s*%", tail)
    if pcts:
        val = float(pcts[-1])
        if 0.0 <= val <= 100.0:
            return val / 100.0

    raise ValueError("Could not parse binary probability from LLM output.")


def parse_multiple_choice_probabilities(text: str, options: list[str]) -> dict[str, float]:
    """Extract probability mapping for each option label."""
    obj = _extract_json_block(text)
    if obj:
        source = obj.get("probabilities") if isinstance(obj.get("probabilities"), dict) else obj
        matched: dict[str, float] = {}
        lower_map = {str(k).strip().lower(): v for k, v in source.items()}
        for opt in options:
            if opt in source:
                matched[opt] = float(source[opt])
            elif opt.strip().lower() in lower_map:
                matched[opt] = float(lower_map[opt.strip().lower()])
        if len(matched) == len(options):
            return _scale_mc_dict(matched)

    # Line-by-line regex matching each option label
    found: dict[str, float] = {}
    lines = text.splitlines()
    for opt in options:
        escaped = re.escape(opt.strip())
        pat = rf"(?:^|\W){escaped}\s*[\"\']?\s*[:=\-–—]\s*\*?\*?(\d+(?:\.\d+)?)\s*%?"
        matches = re.findall(pat, text, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            found[opt] = float(matches[-1])

    if len(found) == len(options):
        return _scale_mc_dict(found)

    # Fallback: match Option_1 / Option A style or last N percentage lines
    tail_lines = [ln for ln in lines[-max(12, len(options) * 2) :] if ":" in ln]
    ordered_nums: list[float] = []
    for ln in tail_lines:
        m = re.search(r":\s*\*?\*?(\d+(?:\.\d+)?)\s*%?\s*$", ln.strip())
        if m:
            ordered_nums.append(float(m.group(1)))
    if len(ordered_nums) >= len(options):
        slice_nums = ordered_nums[-len(options) :]
        return _scale_mc_dict({opt: val for opt, val in zip(options, slice_nums)})

    raise ValueError(f"Could not parse all {len(options)} multiple-choice probabilities.")


def _scale_mc_dict(raw: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, v) for v in raw.values())
    if total <= 0:
        raise ValueError("Multiple-choice probabilities sum to 0.")
    # Works whether LLM returned 0..100 percentages or 0..1 fractions
    return {k: max(0.0, v) / total for k, v in raw.items()}


def parse_numeric_percentiles(text: str) -> dict[int, float]:
    """Extract percentile -> numeric value dictionary from LLM output."""
    obj = _extract_json_block(text)
    if obj:
        source = obj.get("percentiles") if isinstance(obj.get("percentiles"), dict) else obj
        parsed: dict[int, float] = {}
        for k, v in source.items():
            m = re.search(r"(\d{1,2})", str(k))
            if m and v is not None:
                p = int(m.group(1))
                if 1 <= p <= 99:
                    try:
                        parsed[p] = _parse_numeric_token(str(v))
                    except ValueError:
                        continue
        if len(parsed) >= 5:
            return parsed

    # Regex matching lines like "Percentile 10: 45.2" or "P10: $1,200" or "10th percentile: -3.5"
    pattern = re.compile(
        r"(?:Percentile\s*|P)(\d{1,2})(?:st|nd|rd|th)?\s*[:=\-–—]\s*"
        r"([+-]?[\$€£]?\s*\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?[kKmMbB%]?)",
        flags=re.IGNORECASE,
    )
    found: dict[int, float] = {}
    for match in pattern.finditer(text):
        p = int(match.group(1))
        if 1 <= p <= 99:
            try:
                found[p] = _parse_numeric_token(match.group(2))
            except ValueError:
                continue

    if len(found) < 5:
        raise ValueError(f"Expected at least 5 numeric percentiles, parsed only {len(found)}: {found}")
    return found
