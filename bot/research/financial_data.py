"""Quantitative financial & macro data fetcher (Yahoo Finance + public FRED CSVs).

Secret weapon for the $7,000 Market Pulse tournament and macroeconomic questions:
provides live spot levels, historical returns, annualized realized volatility, and
implied 1-sigma / 2-sigma diffusion bands over the exact horizon to resolution.
"""
from __future__ import annotations

import csv
import io
import logging
import math
import re
from datetime import datetime, timezone

import httpx
import numpy as np

logger = logging.getLogger(__name__)

# Mapping of common text triggers -> Yahoo Finance tickers
TICKER_TRIGGERS: list[tuple[str, str, str]] = [
    (r"\bnvidia\b|\bnvda\b", "NVDA", "NVIDIA (NVDA)"),
    (r"\bmicrosoft\b|\bmsft\b", "MSFT", "Microsoft (MSFT)"),
    (r"\bapple\b|\baapl\b", "AAPL", "Apple (AAPL)"),
    (r"\balphabet\b|\bgoogle\b|\bgoogl\b", "GOOGL", "Alphabet (GOOGL)"),
    (r"\bamazon\b|\bamzn\b", "AMZN", "Amazon (AMZN)"),
    (r"\bmeta\b|\bfacebook\b", "META", "Meta Platforms (META)"),
    (r"\btesla\b|\btsla\b", "TSLA", "Tesla (TSLA)"),
    (r"\bamd\b", "AMD", "AMD (AMD)"),
    (r"\bvix\b", "^VIX", "CBOE Volatility Index (VIX)"),
    (r"\bs&p\s*500\b|\bsp500\b|\bspy\b", "^GSPC", "S&P 500 (^GSPC)"),
    (r"\bnasdaq\b|\bqqq\b", "^IXIC", "Nasdaq Composite (^IXIC)"),
    (r"\b10[- ]?year\b|\bust\s*10y\b|\btreasury\s*yield\b", "^TNX", "US 10Y Treasury Yield (% — ^TNX)"),
    (r"\bbitcoin\b|\bbtc\b", "BTC-USD", "Bitcoin (BTC-USD)"),
    (r"\bethereum\b|\beth\b", "ETH-USD", "Ethereum (ETH-USD)"),
    (r"\bgold\b|\bxau\b", "GC=F", "Gold Futures (GC=F)"),
    (r"\bwti\b|\bcrude\s*oil\b", "CL=F", "WTI Crude Oil (CL=F)"),
    (r"\bbrent\b", "BZ=F", "Brent Crude Oil (BZ=F)"),
    (r"\bdxy\b|\bdollar\s*index\b", "DX-Y.NYB", "US Dollar Index (DXY)"),
    (r"\beur/usd\b|\beurusd\b", "EURUSD=X", "EUR/USD"),
    (r"\busd/brl\b|\bbrl\b|\bbrazilian\s*real\b", "USDBRL=X", "USD/BRL"),
]

# Mapping of macro keywords -> public FRED series IDs (no API key needed via CSV endpoint!)
FRED_TRIGGERS: list[tuple[str, str, str]] = [
    (r"\bfed\s*funds\b|\bfederal\s*reserve\b|\bfomc\b|\binterest\s*rate\b", "DFF", "Effective Federal Funds Rate (%)"),
    (r"\b10[- ]?year\b|\bust\s*10y\b|\btreasury\b", "DGS10", "10-Year US Treasury Constant Maturity Rate (%)"),
    (r"\binflation\b|\bcpi\b", "CPIAUCSL", "US CPI All Urban Consumers (Index)"),
    (r"\bunemployment\b|\bjobless\b", "UNRATE", "US Unemployment Rate (%)"),
    (r"\bgdp\b", "GDP", "US Nominal GDP (Billions USD)"),
]


def detect_tickers(text: str) -> list[tuple[str, str]]:
    low = text.lower()
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for pattern, ticker, label in TICKER_TRIGGERS:
        if re.search(pattern, low) and ticker not in seen:
            seen.add(ticker)
            found.append((ticker, label))
    return found[:4]


def detect_fred_series(text: str) -> list[tuple[str, str]]:
    low = text.lower()
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for pattern, series_id, label in FRED_TRIGGERS:
        if re.search(pattern, low) and series_id not in seen:
            seen.add(series_id)
            found.append((series_id, label))
    return found[:3]


def fetch_yahoo_stats(ticker: str, label: str, horizon_days: int = 14) -> str | None:
    """Compute live spot, recent return, realized vol, and diffusion bands from Yahoo Finance."""
    try:
        import yfinance as yf

        hist = yf.Ticker(ticker).history(period="6mo", interval="1d")
        if hist is None or hist.empty or len(hist) < 10:
            return None
        closes = hist["Close"].dropna().to_numpy(dtype=np.float64)
        highs = hist["High"].dropna().to_numpy(dtype=np.float64)
        lows = hist["Low"].dropna().to_numpy(dtype=np.float64)

        spot = float(closes[-1])
        last_date = str(hist.index[-1].date())
        ret_5d = ((closes[-1] / closes[-6]) - 1.0) * 100.0 if len(closes) >= 6 else 0.0
        ret_20d = ((closes[-1] / closes[-21]) - 1.0) * 100.0 if len(closes) >= 21 else 0.0
        hi_60 = float(np.max(highs[-60:]))
        lo_60 = float(np.min(lows[-60:]))

        log_rets = np.diff(np.log(np.maximum(closes, 1e-9)))
        vol_20d_ann = float(np.std(log_rets[-20:], ddof=1) * math.sqrt(252)) if len(log_rets) >= 20 else 0.25
        vol_60d_ann = float(np.std(log_rets[-60:], ddof=1) * math.sqrt(252)) if len(log_rets) >= 30 else vol_20d_ann
        vol_blend = 0.5 * (vol_20d_ann + vol_60d_ann)

        # Trading-day scaled 1-sigma and 2-sigma diffusion bounds for horizon_days
        t_years = max(1.0, float(horizon_days)) / 365.0
        sigma_h = vol_blend * math.sqrt(t_years)
        lo_1s, hi_1s = spot * math.exp(-sigma_h), spot * math.exp(sigma_h)
        lo_2s, hi_2s = spot * math.exp(-2 * sigma_h), spot * math.exp(2 * sigma_h)

        return (
            f"[Yahoo Finance | {label} as of {last_date}] "
            f"Spot={spot:.4g} | 5d={ret_5d:+.2f}%, 20d={ret_20d:+.2f}% | "
            f"60d Range=[{lo_60:.4g}, {hi_60:.4g}] | "
            f"Realized AnnVol(20d/60d)={vol_20d_ann*100:.1f}%/{vol_60d_ann*100:.1f}% | "
            f"Implied {horizon_days}d 1-sigma=[{lo_1s:.4g}, {hi_1s:.4g}], "
            f"2-sigma=[{lo_2s:.4g}, {hi_2s:.4g}]"
        )
    except Exception as exc:
        logger.debug("Yahoo Finance skipped for %s: %s", ticker, exc)
        return None


def fetch_fred_latest(series_id: str, label: str, timeout: float = 12.0) -> str | None:
    """Fetch recent observations from public FRED CSV endpoint (no API key required)."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        with httpx.Client(timeout=timeout, headers={"User-Agent": "OraculoAB-Forecaster/1.0"}) as client:
            r = client.get(url)
            if not r.is_success:
                return None
            rows = list(csv.reader(io.StringIO(r.text)))
            valid = [(d, v) for d, v in rows[1:] if v and v != "."]
            if not valid:
                return None
            recent = valid[-5:]
            tail_str = ", ".join(f"{d}: {v}" for d, v in recent)
            return f"[FRED | {series_id} — {label}] Recent observations: {tail_str}"
    except Exception as exc:
        logger.debug("FRED fetch skipped for %s: %s", series_id, exc)
        return None


def gather_financial_context(
    title: str,
    description: str = "",
    resolve_time: datetime | None = None,
) -> list[str]:
    """Automatically detect financial assets/macro series in a question and pull live quantitative stats."""
    combined = f"{title}\n{description[:800]}"
    horizon_days = 14
    if resolve_time is not None:
        now = datetime.now(timezone.utc)
        delta = (resolve_time - now).total_seconds() / 86400.0
        horizon_days = max(1, min(365, int(round(delta))))

    notes: list[str] = []
    for ticker, label in detect_tickers(combined):
        stat = fetch_yahoo_stats(ticker, label, horizon_days=horizon_days)
        if stat:
            notes.append(stat)
    for sid, label in detect_fred_series(combined):
        stat = fetch_fred_latest(sid, label)
        if stat:
            notes.append(stat)
    return notes
