"""Unified multi-provider LLM client (OpenRouter, Gemini, Groq, OpenAI, Anthropic, Metaculus Proxy).

Features:
- Zero heavy SDK dependencies (uses httpx directly)
- Automatic provider routing via prefix (`openrouter/...`, `gemini/...`, `groq/...`, `openai/...`, `anthropic/...`, `metaculus/...`)
- Built-in cost estimation & hard budget cap (`max_cost_per_run_usd`)
- Exponential backoff retries on 429/5xx
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from bot.config import BotConfig

logger = logging.getLogger(__name__)

# Approximate USD cost per 1M tokens (input, output) for conservative budget tracking
APPROX_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3.8-flash": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "llama-3.3-70b-versatile": (0.0, 0.0),
    "deepseek-r1": (0.55, 2.19),
    "deepseek-chat": (0.27, 1.10),
    "claude-sonnet": (3.00, 15.00),
    "claude-opus": (15.00, 75.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "o3-mini": (1.10, 4.40),
    "o4-mini": (1.10, 4.40),
    ":free": (0.0, 0.0),
}


def estimate_cost_usd(model_spec: str, input_tokens: int, output_tokens: int) -> float:
    low = model_spec.lower()
    if ":free" in low or low.startswith("groq/") or low.startswith("metaculus/"):
        return 0.0
    for key, (in_rate, out_rate) in APPROX_PRICING_PER_1M.items():
        if key in low:
            return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
    # Conservative default if unknown paid model
    return (input_tokens * 1.50 + output_tokens * 6.00) / 1_000_000.0


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class BudgetExceededError(RuntimeError):
    """Raised when cumulative run spend reaches max_cost_per_run_usd."""


class LLMClient:
    """Multi-provider synchronous LLM client with hard cost tracking."""

    def __init__(self, config: BotConfig) -> None:
        self.config = config
        self.total_cost_usd: float = 0.0
        self.total_calls: int = 0
        self._http = httpx.Client(timeout=config.llm_timeout_seconds)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _split_provider(self, model_spec: str) -> tuple[str, str]:
        if "/" in model_spec:
            prefix, rest = model_spec.split("/", 1)
            p = prefix.strip().lower()
            if p in {"openrouter", "gemini", "groq", "openai", "anthropic", "metaculus"}:
                return p, rest.strip()
        # Infer provider from model name
        low = model_spec.lower()
        if low.startswith("gemini"):
            return "gemini", model_spec
        if low.startswith("claude"):
            return "anthropic", model_spec
        if low.startswith(("llama", "mixtral", "qwen")):
            return "groq", model_spec
        return "openai", model_spec

    def complete(
        self,
        prompt: str,
        model_spec: str,
        system_prompt: str = "",
        temperature: float = 0.3,
        max_tokens: int | None = None,
        max_retries: int = 3,
    ) -> LLMResponse:
        if self.total_cost_usd >= self.config.max_cost_per_run_usd:
            raise BudgetExceededError(
                f"Run budget cap reached (${self.total_cost_usd:.4f} >= ${self.config.max_cost_per_run_usd:.2f})"
            )

        provider, model_id = self._split_provider(model_spec)
        max_tok = max_tokens or self.config.max_tokens_forecast

        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                if provider == "gemini":
                    resp = self._call_gemini(model_id, prompt, system_prompt, temperature, max_tok)
                elif provider == "anthropic":
                    resp = self._call_anthropic(model_id, prompt, system_prompt, temperature, max_tok)
                elif provider == "openrouter":
                    resp = self._call_openai_compat(
                        url="https://openrouter.ai/api/v1/chat/completions",
                        api_key=self.config.openrouter_api_key,
                        model_id=model_id,
                        full_spec=model_spec,
                        prompt=prompt,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        max_tokens=max_tok,
                        extra_headers={
                            "HTTP-Referer": "https://www.metaculus.com/futureeval/",
                            "X-Title": "Oraculo AB Forecasting Bot",
                        },
                    )
                elif provider == "groq":
                    resp = self._call_openai_compat(
                        url="https://api.groq.com/openai/v1/chat/completions",
                        api_key=self.config.groq_api_key,
                        model_id=model_id,
                        full_spec=model_spec,
                        prompt=prompt,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        max_tokens=max_tok,
                    )
                elif provider == "metaculus":
                    resp = self._call_openai_compat(
                        url="https://llm-proxy.metaculus.com/proxy/openrouter/v1/chat/completions",
                        api_key=self.config.metaculus_token,
                        model_id=model_id,
                        full_spec=model_spec,
                        prompt=prompt,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        max_tokens=max_tok,
                        auth_scheme="Token",
                    )
                else:  # openai
                    resp = self._call_openai_compat(
                        url="https://api.openai.com/v1/chat/completions",
                        api_key=self.config.openai_api_key,
                        model_id=model_id,
                        full_spec=model_spec,
                        prompt=prompt,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        max_tokens=max_tok,
                    )

                self.total_cost_usd += resp.cost_usd
                self.total_calls += 1
                return resp

            except httpx.HTTPStatusError as exc:
                last_err = exc
                code = exc.response.status_code
                if code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    wait = min(35.0, 2.5 ** (attempt + 1))
                    logger.warning("LLM %s HTTP %d; retrying in %.1fs", model_spec, code, wait)
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"LLM {model_spec} HTTP {code}: {exc.response.text[:400]}") from exc
            except Exception as exc:
                last_err = exc
                if attempt < max_retries - 1:
                    wait = min(15.0, 2.0 ** (attempt + 1))
                    logger.warning("LLM %s error (%s); retrying in %.1fs", model_spec, exc, wait)
                    time.sleep(wait)
                    continue
                raise

        raise RuntimeError(f"LLM {model_spec} failed: {last_err}")

    def _call_openai_compat(
        self,
        url: str,
        api_key: str,
        model_id: str,
        full_spec: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
        extra_headers: dict[str, str] | None = None,
        auth_scheme: str = "Bearer",
    ) -> LLMResponse:
        if not api_key:
            raise RuntimeError(f"Missing API key for provider of model '{full_spec}'")

        headers = {
            "Authorization": f"{auth_scheme} {api_key}",
            "Content-Type": "application/json",
        }
        if extra_headers:
            headers.update(extra_headers)

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        # Reasoning models (o1/o3/o4/gpt-5/gpt-6) may reject temperature
        low_id = model_id.lower()
        if not any(tag in low_id for tag in ("o1-", "o3-", "o4-", "gpt-5", "gpt-6")):
            payload["temperature"] = temperature

        r = self._http.post(url, headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices returned by {full_spec}: {str(data)[:300]}")
        msg = choices[0].get("message") or {}
        text = msg.get("content") or ""
        if not text and msg.get("reasoning"):
            text = str(msg.get("reasoning"))

        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        cost = float(usage["cost"]) if "cost" in usage and usage["cost"] is not None else estimate_cost_usd(full_spec, in_tok, out_tok)

        return LLMResponse(
            text=text,
            model=full_spec,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
        )

    def _discover_gemini_fallback(self) -> list[str]:
        """Query Gemini API for active generateContent flash models if a configured ID is 404."""
        fallbacks = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3-flash-preview"]
        try:
            r = self._http.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                params={"key": self.config.gemini_api_key, "pageSize": 50},
            )
            if r.is_success:
                discovered: list[str] = []
                for m in r.json().get("models") or []:
                    methods = m.get("supportedGenerationMethods") or []
                    name = str(m.get("name") or "").replace("models/", "")
                    if "generateContent" in methods and "flash" in name.lower() and "tts" not in name.lower() and "image" not in name.lower():
                        discovered.append(name)
                if discovered:
                    # Prefer newest flash / flash-lite models first
                    discovered.sort(reverse=True)
                    return discovered[:4]
        except Exception as exc:
            logger.debug("Gemini model discovery skipped: %s", exc)
        return fallbacks

    def _call_gemini(
        self,
        model_id: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        if not self.config.gemini_api_key:
            raise RuntimeError("Missing GEMINI_API_KEY / GOOGLE_API_KEY")

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        candidate_ids = [model_id]
        tried: set[str] = set()
        last_404: httpx.HTTPStatusError | None = None

        while candidate_ids:
            curr_id = candidate_ids.pop(0)
            if curr_id in tried:
                continue
            tried.add(curr_id)
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{curr_id}:generateContent"
            r = self._http.post(url, params={"key": self.config.gemini_api_key}, json=payload)
            if r.status_code == 404:
                last_404 = httpx.HTTPStatusError("404", request=r.request, response=r)
                logger.warning("Gemini model '%s' returned 404; discovering active fallback model...", curr_id)
                if len(tried) == 1:
                    for fb in self._discover_gemini_fallback():
                        if fb not in tried:
                            candidate_ids.append(fb)
                continue
            r.raise_for_status()
            data = r.json()

            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError(f"Gemini returned no candidates: {str(data)[:300]}")
            parts = (candidates[0].get("content") or {}).get("parts") or []
            text = "\n".join(str(p.get("text", "")) for p in parts if p.get("text"))

            meta = data.get("usageMetadata") or {}
            in_tok = int(meta.get("promptTokenCount") or 0)
            out_tok = int(meta.get("candidatesTokenCount") or 0)
            cost = estimate_cost_usd(f"gemini/{curr_id}", in_tok, out_tok)

            return LLMResponse(
                text=text,
                model=f"gemini/{curr_id}",
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=cost,
            )

        if last_404 is not None:
            raise last_404
        raise RuntimeError(f"No working Gemini model found for '{model_id}'")

    def _call_anthropic(
        self,
        model_id: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        if not self.config.anthropic_api_key:
            raise RuntimeError("Missing ANTHROPIC_API_KEY")

        headers = {
            "x-api-key": self.config.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model_id,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            payload["system"] = system_prompt

        r = self._http.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()

        blocks = data.get("content") or []
        text = "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        cost = estimate_cost_usd(f"anthropic/{model_id}", in_tok, out_tok)

        return LLMResponse(
            text=text,
            model=f"anthropic/{model_id}",
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
        )
