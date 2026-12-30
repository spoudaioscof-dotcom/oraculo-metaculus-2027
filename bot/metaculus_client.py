"""Official Metaculus API v2 Client (supports single & group questions)."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any

import httpx

from bot.config import BotConfig
from bot.models import MetaculusQuestion, QuestionScaling, QuestionType

logger = logging.getLogger(__name__)

SUPPORTED_TYPES: set[str] = {"binary", "multiple_choice", "numeric", "discrete"}


def _parse_dt(val: str | None) -> datetime | None:
    if not val:
        return None
    try:
        return datetime.fromisoformat(val.replace("Z", "+00:00"))
    except ValueError:
        return None


def _extract_my_forecast_info(q_data: dict[str, Any]) -> tuple[bool, datetime | None]:
    try:
        my_fc = q_data.get("my_forecasts") or {}
        latest = my_fc.get("latest") or {}
        vals = latest.get("forecast_values")
        if vals is not None:
            start_ts = latest.get("start_time")
            dt = None
            if isinstance(start_ts, (int, float)):
                dt = datetime.fromtimestamp(start_ts, tz=timezone.utc)
            elif isinstance(start_ts, str):
                dt = _parse_dt(start_ts)
            return True, dt
    except Exception:
        pass
    return False, None


def _parse_question_from_post(
    post: dict[str, Any],
    q_data: dict[str, Any],
    group_label: str = "",
) -> MetaculusQuestion | None:
    q_type = q_data.get("type")
    if q_type not in SUPPORTED_TYPES:
        return None

    scaling_raw = q_data.get("scaling") or {}
    open_lower = bool(
        q_data.get("open_lower_bound")
        if q_data.get("open_lower_bound") is not None
        else scaling_raw.get("open_lower_bound", False)
    )
    open_upper = bool(
        q_data.get("open_upper_bound")
        if q_data.get("open_upper_bound") is not None
        else scaling_raw.get("open_upper_bound", False)
    )

    scaling = QuestionScaling(
        range_min=scaling_raw.get("range_min"),
        range_max=scaling_raw.get("range_max"),
        nominal_min=scaling_raw.get("nominal_min"),
        nominal_max=scaling_raw.get("nominal_max"),
        zero_point=scaling_raw.get("zero_point"),
        open_lower_bound=open_lower,
        open_upper_bound=open_upper,
        inbound_outcome_count=scaling_raw.get("inbound_outcome_count"),
        continuous_range=scaling_raw.get("continuous_range"),
    )

    already_fc, last_fc_dt = _extract_my_forecast_info(q_data)
    post_id = int(post["id"])
    q_id = int(q_data["id"])

    base_title = q_data.get("title") or post.get("title") or f"Question {q_id}"
    if group_label and group_label.lower() not in base_title.lower():
        full_title = f"{base_title} [{group_label}]"
    else:
        full_title = base_title

    description = q_data.get("description") or post.get("description") or ""
    if not description and post.get("group_of_questions"):
        description = post["group_of_questions"].get("description") or ""

    resolution_criteria = q_data.get("resolution_criteria") or ""
    if not resolution_criteria and post.get("group_of_questions"):
        resolution_criteria = post["group_of_questions"].get("resolution_criteria") or ""

    fine_print = q_data.get("fine_print") or ""
    if not fine_print and post.get("group_of_questions"):
        fine_print = post["group_of_questions"].get("fine_print") or ""

    options = q_data.get("options") or []
    if isinstance(options, list):
        options = [str(o) for o in options]
    else:
        options = []

    return MetaculusQuestion(
        post_id=post_id,
        question_id=q_id,
        title=full_title,
        question_type=q_type,  # type: ignore[arg-type]
        status=str(q_data.get("status") or post.get("status") or "open"),
        url=f"https://www.metaculus.com/questions/{post_id}/",
        description=description,
        resolution_criteria=resolution_criteria,
        fine_print=fine_print,
        unit=str(q_data.get("unit") or ""),
        options=options,
        scaling=scaling,
        open_lower_bound=open_lower,
        open_upper_bound=open_upper,
        scheduled_close_time=_parse_dt(
            q_data.get("scheduled_close_time") or post.get("scheduled_close_time")
        ),
        scheduled_resolve_time=_parse_dt(
            q_data.get("scheduled_resolve_time") or post.get("scheduled_resolve_time")
        ),
        published_at=_parse_dt(post.get("published_at")),
        group_label=group_label,
        already_forecasted=already_fc,
        last_forecast_time=last_fc_dt,
        resolved=bool(q_data.get("resolution") is not None),
        resolution=q_data.get("resolution"),
    )


class MetaculusClient:
    """Resilient client for Metaculus API v2 with retry and rate-limit handling."""

    def __init__(self, config: BotConfig) -> None:
        self.config = config
        self.base_url = config.metaculus_api_base.rstrip("/")
        headers = {"User-Agent": "OraculoAB-Forecaster/1.0 (Metaculus FutureEval Bot)"}
        if config.metaculus_token:
            headers["Authorization"] = f"Token {config.metaculus_token}"
        self._client = httpx.Client(
            headers=headers,
            timeout=config.http_timeout_seconds,
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "MetaculusClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        max_retries: int = 4,
    ) -> dict[str, Any] | list[Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = self._client.request(method, url, params=params, json=json_body)
                if resp.status_code == 429:
                    wait = min(30.0, 2.0 ** (attempt + 1))
                    logger.warning("Metaculus 429 rate-limit on %s; sleeping %.1fs", url, wait)
                    time.sleep(wait)
                    continue
                if resp.status_code >= 500:
                    wait = min(20.0, 1.5 ** (attempt + 1))
                    logger.warning("Metaculus %d on %s; retrying in %.1fs", resp.status_code, url, wait)
                    time.sleep(wait)
                    continue
                if not resp.is_success:
                    raise RuntimeError(f"Metaculus API {resp.status_code} at {url}: {resp.text[:500]}")
                if not resp.content:
                    return {}
                return resp.json()
            except httpx.HTTPError as exc:
                last_err = exc
                wait = min(15.0, 1.5 ** (attempt + 1))
                logger.warning("HTTP error on %s (%s); retry %d/%d", url, exc, attempt + 1, max_retries)
                time.sleep(wait)
        raise RuntimeError(f"Metaculus request failed after {max_retries} retries: {last_err}")

    def list_tournament_questions(
        self,
        tournament: int | str,
        statuses: str = "open",
        include_groups: bool = True,
        limit: int = 100,
    ) -> list[MetaculusQuestion]:
        """Fetch all open (or specified status) supported questions in a tournament."""
        resolved_t = self.config.resolve_tournament(tournament)
        forecast_types = ["binary", "multiple_choice", "numeric", "discrete"]
        if include_groups:
            forecast_types.append("group_of_questions")

        questions: list[MetaculusQuestion] = []
        offset = 0
        page_size = min(50, limit)

        while len(questions) < limit:
            params: dict[str, Any] = {
                "limit": page_size,
                "offset": offset,
                "tournaments": resolved_t,
                "statuses": statuses,
                "forecast_type": ",".join(forecast_types),
                "include_description": "true",
                "order_by": "-published_at",
            }
            data = self._request("GET", "/posts/", params=params)
            assert isinstance(data, dict)
            results = data.get("results") or []
            if not results:
                break

            for post in results:
                if post.get("question"):
                    q = _parse_question_from_post(post, post["question"])
                    if q and (statuses != "open" or q.status == "open"):
                        questions.append(q)
                elif include_groups and post.get("group_of_questions"):
                    group_qs = post["group_of_questions"].get("questions") or []
                    for sub_q in group_qs:
                        label = str(sub_q.get("label") or "")
                        q = _parse_question_from_post(post, sub_q, group_label=label)
                        if q and (statuses != "open" or q.status == "open"):
                            questions.append(q)

            if not data.get("next") or len(results) < page_size:
                break
            offset += page_size

        return questions[:limit]

    def get_post_details(self, post_id: int) -> dict[str, Any]:
        data = self._request("GET", f"/posts/{post_id}/")
        assert isinstance(data, dict)
        return data

    def get_question(self, post_id: int, question_id: int | None = None) -> MetaculusQuestion:
        post = self.get_post_details(post_id)
        if post.get("question"):
            q = _parse_question_from_post(post, post["question"])
            if q:
                return q
        if post.get("group_of_questions"):
            for sub_q in post["group_of_questions"].get("questions") or []:
                if question_id is None or int(sub_q["id"]) == question_id:
                    q = _parse_question_from_post(post, sub_q, group_label=str(sub_q.get("label") or ""))
                    if q:
                        return q
        raise ValueError(f"Unsupported or missing question in post {post_id}")

    def search_related_questions(
        self,
        query: str,
        exclude_post_id: int | None = None,
        exclude_title: str = "",
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Search public Metaculus questions for cross-reference context (strictly excluding clones of target)."""
        try:
            data = self._request(
                "GET",
                "/posts/",
                params={
                    "search": query[:140],
                    "limit": limit + 6,
                    "statuses": "open,resolved",
                    "order_by": "-activity",
                },
                max_retries=2,
            )
            assert isinstance(data, dict)
            out: list[dict[str, Any]] = []
            norm_target = exclude_title.strip().lower()
            for post in data.get("results") or []:
                pid = int(post.get("id", 0))
                if exclude_post_id and pid == exclude_post_id:
                    continue
                cand_title = str(post.get("title", "")).strip()
                if norm_target and SequenceMatcher(None, norm_target, cand_title.lower()).ratio() >= 0.78:
                    # Strictly exclude duplicate/mirror copies of the same question (FutureEval compliance!)
                    continue
                q = post.get("question") or {}
                agg = (q.get("aggregations") or {}).get("recency_weighted") or {}
                latest = agg.get("latest") or {}
                centers = latest.get("centers") or []
                out.append(
                    {
                        "post_id": pid,
                        "title": cand_title,
                        "status": post.get("status", ""),
                        "type": q.get("type", ""),
                        "resolution": q.get("resolution"),
                        "community_center": centers[0] if centers else None,
                        "url": f"https://www.metaculus.com/questions/{pid}/",
                    }
                )
                if len(out) >= limit:
                    break
            return out
        except Exception as exc:
            logger.debug("Related Metaculus search skipped: %s", exc)
            return []

    def submit_forecast(self, question_id: int, forecast_payload: dict[str, Any]) -> None:
        if not self.config.metaculus_token:
            raise RuntimeError("METACULUS_TOKEN is required to submit real forecasts.")
        body = [
            {
                "question": question_id,
                "source": "api",
                **forecast_payload,
            }
        ]
        self._request("POST", "/questions/forecast/", json_body=body)
        logger.info("Submitted forecast for question %d", question_id)

    def submit_comment(self, post_id: int, comment_text: str, is_private: bool = True) -> None:
        """Mandatory for FutureEval cash prize eligibility."""
        if not self.config.metaculus_token:
            raise RuntimeError("METACULUS_TOKEN is required to submit comments.")
        body = {
            "text": comment_text[:25000],
            "parent": None,
            "included_forecast": True,
            "is_private": is_private,
            "on_post": post_id,
        }
        self._request("POST", "/comments/create/", json_body=body)
        logger.info("Submitted reasoning comment on post %d", post_id)
