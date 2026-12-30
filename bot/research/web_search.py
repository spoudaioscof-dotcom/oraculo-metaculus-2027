"""Multi-source web search, primary-page scraping, Google News RSS, Wikipedia, and optional AskNews/Tavily.

Implements the statistically significant Summer 2026 winning feature:
scraping actual primary web pages rather than relying only on thin search snippets (r = 0.43).
"""
from __future__ import annotations

import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any

import httpx
from bs4 import BeautifulSoup

from bot.config import BotConfig
from bot.models import ResearchSource

logger = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
BLOCKED_DOMAINS = (
    "metaculus.com",  # Avoid circular/leakage scraping of the target question page
    "youtube.com",
    "tiktok.com",
    "instagram.com",
    "facebook.com",
    "x.com",
    "twitter.com",
)


def search_duckduckgo(query: str, max_results: int = 5, news: bool = False) -> list[ResearchSource]:
    """Free web & news search via ddgs (no API key required)."""
    results: list[ResearchSource] = []
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            raw = list(ddgs.news(query, max_results=max_results) if news else ddgs.text(query, max_results=max_results))
        for item in raw:
            url = str(item.get("url") or item.get("href") or "")
            if any(dom in url.lower() for dom in BLOCKED_DOMAINS):
                continue
            results.append(
                ResearchSource(
                    source_type="news" if news else "web",
                    title=str(item.get("title") or "")[:200],
                    url=url,
                    published_date=str(item.get("date") or ""),
                    snippet=str(item.get("body") or item.get("snippet") or "")[:600],
                )
            )
    except Exception as exc:
        logger.debug("DDG search failed for '%s': %s", query, exc)
    return results


def search_google_news_rss(query: str, max_results: int = 5, timeout: float = 12.0) -> list[ResearchSource]:
    """Free real-time news feed via Google News RSS (no API key required)."""
    results: list[ResearchSource] = []
    encoded = urllib.parse.quote_plus(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
            resp = client.get(url)
            if not resp.is_success:
                return results
            root = ET.fromstring(resp.text)
            for item in root.findall(".//item")[:max_results]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                source_el = item.find("source")
                source_name = source_el.text.strip() if source_el is not None and source_el.text else ""
                results.append(
                    ResearchSource(
                        source_type="news",
                        title=f"{title} ({source_name})" if source_name else title,
                        url=link,
                        published_date=pub,
                        snippet=title,
                    )
                )
    except Exception as exc:
        logger.debug("Google News RSS failed for '%s': %s", query, exc)
    return results


def search_wikipedia(query: str, max_results: int = 2, timeout: float = 10.0) -> list[ResearchSource]:
    """Free factual background & base-rate lookup via Wikipedia API."""
    results: list[ResearchSource] = []
    try:
        with httpx.Client(timeout=timeout, headers={"User-Agent": "OraculoAB-Forecaster/1.0"}) as client:
            r = client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query[:120],
                    "srlimit": max_results,
                    "format": "json",
                },
            )
            if not r.is_success:
                return results
            hits = (r.json().get("query") or {}).get("search") or []
            for hit in hits:
                title = hit.get("title", "")
                if not title:
                    continue
                sum_r = client.get(
                    f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(title)}"
                )
                if sum_r.is_success:
                    sdata = sum_r.json()
                    extract = str(sdata.get("extract") or "")[:900]
                    page_url = ((sdata.get("content_urls") or {}).get("desktop") or {}).get("page", "")
                    if extract:
                        results.append(
                            ResearchSource(
                                source_type="wikipedia",
                                title=title,
                                url=page_url,
                                snippet=extract,
                            )
                        )
    except Exception as exc:
        logger.debug("Wikipedia search failed for '%s': %s", query, exc)
    return results


def search_tavily(query: str, api_key: str, max_results: int = 5, timeout: float = 15.0) -> list[ResearchSource]:
    """Optional Tavily agentic search (1,000 free calls/month)."""
    if not api_key:
        return []
    results: list[ResearchSource] = []
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": api_key,
                    "query": query,
                    "search_depth": "advanced",
                    "max_results": max_results,
                    "include_answer": True,
                },
            )
            if not r.is_success:
                return results
            data = r.json()
            if data.get("answer"):
                results.append(
                    ResearchSource(
                        source_type="web",
                        title="Tavily Direct Synthesis",
                        snippet=str(data["answer"])[:1200],
                    )
                )
            for item in data.get("results") or []:
                url = str(item.get("url") or "")
                if any(dom in url.lower() for dom in BLOCKED_DOMAINS):
                    continue
                results.append(
                    ResearchSource(
                        source_type="web",
                        title=str(item.get("title") or ""),
                        url=url,
                        published_date=str(item.get("published_date") or ""),
                        snippet=str(item.get("content") or "")[:900],
                    )
                )
    except Exception as exc:
        logger.debug("Tavily search failed: %s", exc)
    return results


def search_asknews(query: str, config: BotConfig, max_results: int = 6) -> list[ResearchSource]:
    """Optional AskNews Pro real-time & historical news (free 4-month Metaculus grant)."""
    if not (config.asknews_api_key or (config.asknews_client_id and config.asknews_secret)):
        return []
    results: list[ResearchSource] = []
    try:
        headers: dict[str, str] = {"Accept": "application/json"}
        if config.asknews_api_key:
            headers["Authorization"] = f"Bearer {config.asknews_api_key}"
        else:
            # Standard OAuth2 client-credentials flow for AskNews
            with httpx.Client(timeout=15.0) as client:
                tok_r = client.post(
                    "https://auth.asknews.app/oauth2/token",
                    data={"grant_type": "client_credentials", "scope": "news"},
                    auth=(config.asknews_client_id, config.asknews_secret),
                )
                if not tok_r.is_success:
                    return results
                headers["Authorization"] = f"Bearer {tok_r.json()['access_token']}"

        with httpx.Client(timeout=20.0, headers=headers) as client:
            r = client.get(
                "https://api.asknews.app/v1/news/search",
                params={
                    "query": query[:250],
                    "n_articles": max_results,
                    "return_type": "dicts",
                    "strategy": "latest news",
                },
            )
            if not r.is_success:
                return results
            data: dict[str, Any] = r.json()
            for art in data.get("as_dicts") or []:
                results.append(
                    ResearchSource(
                        source_type="asknews",
                        title=str(art.get("eng_title") or art.get("title") or ""),
                        url=str(art.get("article_url") or ""),
                        published_date=str(art.get("pub_date") or ""),
                        snippet=str(art.get("summary") or "")[:900],
                    )
                )
    except Exception as exc:
        logger.debug("AskNews search skipped: %s", exc)
    return results


def scrape_primary_page(url: str, max_chars: int = 2400, timeout: float = 12.0) -> str:
    """Fetch and extract clean readable text from a primary source URL."""
    if not url or not url.startswith(("http://", "https://")):
        return ""
    if any(dom in url.lower() for dom in BLOCKED_DOMAINS):
        return ""
    if "news.google.com/rss/articles/" in url:
        return ""  # Google News encrypted redirect wrappers rarely yield clean HTML without JS
    try:
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
        ) as client:
            resp = client.get(url)
            if not resp.is_success:
                return ""
            ctype = resp.headers.get("content-type", "").lower()
            if "text/html" not in ctype and "text/plain" not in ctype:
                return ""
            soup = BeautifulSoup(resp.text[:350_000], "lxml")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "form", "svg"]):
                tag.decompose()
            # Prefer <article> or <main> when available
            container = soup.find("article") or soup.find("main") or soup.body or soup
            paragraphs = [
                re.sub(r"\s+", " ", p.get_text(" ", strip=True))
                for p in container.find_all(["p", "li", "h1", "h2", "h3", "td"])
            ]
            clean_lines = [ln for ln in paragraphs if len(ln) >= 35]
            text = "\n".join(clean_lines)
            if len(text) < 120:
                text = re.sub(r"\s+", " ", container.get_text(" ", strip=True))
            return text[:max_chars]
    except Exception as exc:
        logger.debug("Scraping skipped for %s: %s", url, exc)
        return ""
