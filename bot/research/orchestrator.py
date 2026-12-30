"""Research orchestrator: query planning, multi-source retrieval, primary-page scraping, and brief synthesis."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

from bot.config import BotConfig
from bot.llm.provider import LLMClient
from bot.metaculus_client import MetaculusClient
from bot.models import MetaculusQuestion, ResearchBundle, ResearchSource
from bot.research.financial_data import gather_financial_context
from bot.research.prediction_markets import fetch_manifold_signals, fetch_polymarket_signals
from bot.research.web_search import (
    scrape_primary_page,
    search_asknews,
    search_duckduckgo,
    search_google_news_rss,
    search_tavily,
    search_wikipedia,
)

logger = logging.getLogger(__name__)


def _heuristic_queries(question: MetaculusQuestion) -> list[str]:
    clean_title = re.sub(r"[\?\[\]\(\)\"']", " ", question.title)
    clean_title = re.sub(r"\s+", " ", clean_title).strip()
    stop = {"will", "what", "when", "where", "which", "would", "could", "should", "have", "than", "their", "continuously"}
    words = [w for w in clean_title.split() if len(w) > 2 and w.lower() not in stop]
    compact = " ".join(words[:8]) if words else clean_title[:80]
    now_year = datetime.now(timezone.utc).year
    return [compact, f"{compact} news {now_year}"]


def _llm_generate_queries(question: MetaculusQuestion, llm: LLMClient | None, config: BotConfig) -> list[str]:
    if llm is None or not config.available_providers():
        return _heuristic_queries(question)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    prompt = (
        f"Today is {today}. Generate 3 concise, high-signal English web/news search queries to gather "
        "factual current evidence and historical base rates for forecasting the following question.\n"
        "Return ONLY 3 lines, one search query per line, no numbering or quotes.\n\n"
        f"Question: {question.title}\n"
        f"Resolution criteria: {question.resolution_criteria[:500]}"
    )
    try:
        resp = llm.complete(
            prompt=prompt,
            model_spec=config.research_model,
            temperature=0.2,
            max_tokens=180,
            max_retries=2,
        )
        lines = [
            re.sub(r"^[\d\.\-\*\s]+", "", ln).strip().strip('"')
            for ln in resp.text.splitlines()
            if ln.strip()
        ]
        valid = [ln for ln in lines if 6 <= len(ln) <= 140][:3]
        if valid:
            return valid
    except Exception as exc:
        logger.debug("LLM query generation fallback to heuristics: %s", exc)
    return _heuristic_queries(question)


def run_research_pipeline(
    question: MetaculusQuestion,
    config: BotConfig,
    metaculus_client: MetaculusClient | None = None,
    llm_client: LLMClient | None = None,
    allow_live_markets: bool = True,
) -> ResearchBundle:
    """Execute end-to-end research: search + primary scraping + prediction markets + quant financial data."""
    queries = _llm_generate_queries(question, llm_client, config)
    sources: list[ResearchSource] = []
    seen_urls: set[str] = set()

    def _add_sources(items: list[ResearchSource]) -> None:
        for item in items:
            key = item.url.strip().lower() or item.title.strip().lower()
            if key and key in seen_urls:
                continue
            if key:
                seen_urls.add(key)
            sources.append(item)

    # 1. Premium News / Search (when keys are configured — AskNews Pro is free for Metaculus competitors!)
    _add_sources(search_asknews(queries[0], config, max_results=5))
    if config.tavily_api_key:
        _add_sources(search_tavily(queries[0], config.tavily_api_key, max_results=4))

    # 2. Free Multi-Source Web & News Search
    for idx, q in enumerate(queries[:3]):
        _add_sources(search_duckduckgo(q, max_results=4, news=(idx == 1)))
        if idx == 0:
            _add_sources(search_google_news_rss(q, max_results=4))

    # 3. Wikipedia context for institutional/historical base rates
    _add_sources(search_wikipedia(queries[0], max_results=2))

    # 4. Primary-Page Web Scraping (Summer 2026 statistically significant winning feature: r = 0.43!)
    scraped_count = 0
    for src in list(sources):
        if scraped_count >= config.max_scrape_pages:
            break
        if src.source_type in {"web", "news", "asknews"} and src.url.startswith("http"):
            body = scrape_primary_page(src.url, max_chars=2000)
            if len(body) >= 250:
                src.snippet = body
                src.source_type = f"{src.source_type}+scraped"
                scraped_count += 1

    # 5. Live Prediction Markets Cross-Reference (Polymarket + Manifold + Related Metaculus)
    market_signals: list[str] = []
    if allow_live_markets:
        market_signals.extend(fetch_polymarket_signals(question.title, max_results=3))
        market_signals.extend(fetch_manifold_signals(question.title, max_results=3))
        if metaculus_client is not None:
            related = metaculus_client.search_related_questions(
                question.title,
                exclude_post_id=question.post_id,
                exclude_title=question.title,
                limit=3,
            )
            for rel in related:
                center = rel.get("community_center")
                center_str = f" | Community={center:.3f}" if isinstance(center, (int, float)) else ""
                res_str = f" | Resolution={rel['resolution']}" if rel.get("resolution") is not None else ""
                market_signals.append(
                    f"[Related Metaculus #{rel['post_id']}] {rel['title']} ({rel['status']}{center_str}{res_str})"
                )

    # 6. Quantitative Financial / Macro Data (Yahoo Finance + FRED)
    financial_context = gather_financial_context(
        question.title,
        question.description + "\n" + question.resolution_criteria,
        resolve_time=question.scheduled_resolve_time or question.scheduled_close_time,
    )

    # 7. Format clean, token-efficient brief
    sections: list[str] = []
    if financial_context:
        sections.append("### LIVE QUANTITATIVE MARKET & MACRO DATA\n" + "\n".join(f"- {x}" for x in financial_context))
    if market_signals:
        sections.append(
            "### CROSS-REFERENCE PREDICTION MARKETS (treat as informative baseline, not gospel)\n"
            + "\n".join(f"- {x}" for x in market_signals)
        )

    source_lines: list[str] = []
    for i, src in enumerate(sources[:12], start=1):
        date_tag = f" [{src.published_date}]" if src.published_date else ""
        url_tag = f" ({src.url})" if src.url else ""
        snippet = src.snippet.replace("\n", " ").strip()[:1100]
        source_lines.append(f"[{i}] ({src.source_type}){date_tag} {src.title}{url_tag}\n{snippet}")
    if source_lines:
        sections.append("### VERIFIED WEB, NEWS & PRIMARY-SOURCE EXCERPTS\n" + "\n\n".join(source_lines))

    formatted_brief = "\n\n".join(sections) if sections else "No external sources retrieved; rely on careful base-rate reasoning."
    # Keep total context clean and bounded (~14,000 chars ~ 3,500 tokens)
    formatted_brief = formatted_brief[:14000]

    return ResearchBundle(
        question_id=question.question_id,
        queries_used=queries,
        sources=sources[:12],
        market_signals=market_signals,
        financial_context=financial_context,
        formatted_brief=formatted_brief,
    )
