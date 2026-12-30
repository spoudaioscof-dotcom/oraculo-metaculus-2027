"""Free cross-reference signals from Polymarket, Manifold Markets, and related Metaculus questions."""
from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

logger = logging.getLogger(__name__)


def _keywords(text: str, max_words: int = 6) -> str:
    stop = {
        "will", "what", "when", "where", "which", "would", "could", "should", "have",
        "before", "after", "between", "during", "more", "than", "less", "least", "most",
        "this", "that", "these", "those", "with", "from", "into", "about", "there",
        "their", "number", "total", "average", "value", "price", "percent", "percentage",
    }
    tokens = re.findall(r"[A-Za-z0-9\-]+", text)
    selected = [t for t in tokens if len(t) >= 3 and t.lower() not in stop]
    return " ".join(selected[:max_words])


def fetch_polymarket_signals(query: str, max_results: int = 4, timeout: float = 12.0) -> list[str]:
    """Query Polymarket public Gamma API (no API key required) for live market probabilities."""
    signals: list[str] = []
    kw = _keywords(query, max_words=5)
    if not kw:
        return signals
    try:
        with httpx.Client(timeout=timeout, headers={"User-Agent": "OraculoAB-Forecaster/1.0"}) as client:
            r = client.get(
                "https://gamma-api.polymarket.com/public-search",
                params={"q": kw, "limit_per_type": max_results},
            )
            if not r.is_success:
                return signals
            data = r.json()
            events = data.get("events") or []
            for ev in events[:max_results]:
                ev_title = str(ev.get("title") or "")
                for mkt in (ev.get("markets") or [])[:2]:
                    if mkt.get("closed"):
                        continue
                    q_text = str(mkt.get("question") or ev_title)
                    vol = float(mkt.get("volumeNum") or mkt.get("volume") or 0.0)
                    outcomes_raw = mkt.get("outcomes")
                    prices_raw = mkt.get("outcomePrices")
                    try:
                        outcomes = json.loads(outcomes_raw) if isinstance(outcomes_raw, str) else (outcomes_raw or [])
                        prices = json.loads(prices_raw) if isinstance(prices_raw, str) else (prices_raw or [])
                    except Exception:
                        continue
                    if outcomes and prices and len(outcomes) == len(prices):
                        pairs = ", ".join(
                            f"{o}: {float(p) * 100:.1f}%" for o, p in zip(outcomes[:4], prices[:4])
                        )
                        signals.append(f"[Polymarket | Vol ${vol:,.0f}] {q_text} -> {pairs}")
                    if len(signals) >= max_results:
                        return signals
    except Exception as exc:
        logger.debug("Polymarket lookup skipped: %s", exc)
    return signals


def fetch_manifold_signals(query: str, max_results: int = 4, timeout: float = 12.0) -> list[str]:
    """Query Manifold Markets public API (no API key required) for crowd probabilities."""
    signals: list[str] = []
    kw = _keywords(query, max_words=6)
    if not kw:
        return signals
    try:
        with httpx.Client(timeout=timeout, headers={"User-Agent": "OraculoAB-Forecaster/1.0"}) as client:
            r = client.get(
                "https://api.manifold.markets/v0/search-markets",
                params={"term": kw, "filter": "open", "sort": "liquidity", "limit": max_results},
            )
            if not r.is_success:
                return signals
            markets: list[dict[str, Any]] = r.json()
            for m in markets[:max_results]:
                q_text = str(m.get("question") or "")
                traders = int(m.get("uniqueBettorCount") or 0)
                if traders < 5:
                    continue
                prob = m.get("probability")
                if prob is not None:
                    signals.append(
                        f"[Manifold | {traders} traders] {q_text} -> Yes: {float(prob) * 100:.1f}%"
                    )
    except Exception as exc:
        logger.debug("Manifold lookup skipped: %s", exc)
    return signals
