"""Abuse guards: IP hashing, hourly rate limit, daily token cap, usage tracking."""

import hashlib
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


def client_ip(headers: Mapping[str, str], fallback: str) -> str:
    forwarded = headers.get("x-forwarded-for")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    real = headers.get("x-real-ip")
    if real and real.strip():
        return real.strip()
    return fallback


def hash_ip(ip: str, salt: str) -> str:
    return hashlib.sha256((salt + ip).encode("utf-8")).hexdigest()


def check_rate_limit(store, ip_hash: str, limit: int, now: datetime) -> bool:
    window = now.replace(minute=0, second=0, microsecond=0)
    return store.incr_rate(ip_hash, window) <= limit


def check_daily_cap(store, cap: int, today: date) -> bool:
    return store.tokens_used(today) < cap


class UsageTracker(BaseCallbackHandler):
    """Sums total tokens across LLM calls into `.total`."""

    def __init__(self) -> None:
        self.total = 0

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        try:
            self.total += self._tokens(response)
        except Exception:
            pass

    @staticmethod
    def _tokens(response: LLMResult) -> int:
        from_messages = 0
        for generations in response.generations or []:
            for gen in generations:
                usage = getattr(getattr(gen, "message", None), "usage_metadata", None)
                if usage:
                    from_messages += int(usage.get("total_tokens") or 0)
        if from_messages:
            return from_messages
        usage = (response.llm_output or {}).get("token_usage") or {}
        return int(usage.get("total_tokens") or 0)
