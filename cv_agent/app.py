import asyncio
import hmac
import json
import logging
import uuid
from collections.abc import Callable
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from functools import lru_cache
from pydantic import BaseModel
from typing import Literal

from cv_agent.agent import run_agent, summarize
from cv_agent.config import DEFAULT_RESTING_MESSAGE, Settings
from cv_agent.cv import CvUnavailable
from cv_agent.deps import Deps, Services, build_deps, build_services
from cv_agent.guards import UsageTracker, check_daily_cap, check_rate_limit, client_ip, hash_ip

log = logging.getLogger(__name__)

RESTING = DEFAULT_RESTING_MESSAGE
AGENT_ERROR = "Something went wrong. Please try again."


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    session_id: str
    messages: list[Message]


@lru_cache
def get_settings() -> Settings:
    return Settings()


def get_services() -> Services:
    return build_services(get_settings())


def get_store():
    return get_services().store


def get_deps() -> Deps:
    return build_deps(get_settings())


def get_deps_loader(request: Request) -> Callable[[], Deps]:
    """Lazy so /chat can run rate-limit and cap checks before the CV is loaded.

    Honors app.dependency_overrides for get_deps.
    """
    return request.app.dependency_overrides.get(get_deps, get_deps)


def get_runner():
    return run_agent


def get_summarizer():
    return summarize


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"code": code, "message": message}, status_code=status)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI()
    if settings is None:
        settings = get_settings()
    else:
        app.dependency_overrides[get_settings] = lambda: settings
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.allowed_origins, allow_methods=["POST", "GET"], allow_headers=["content-type"]
    )

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError):
        return error(400, "invalid", "Invalid request.")

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/keepalive")
    def keepalive(request: Request, settings: Settings = Depends(get_settings), store=Depends(get_store)):
        """Daily Vercel cron: one cheap read so a free Supabase project isn't paused for inactivity."""
        if not settings.cron_secret:
            return error(404, "not_found", "Not found.")
        given = request.headers.get("authorization", "")
        if not hmac.compare_digest(given.encode(), f"Bearer {settings.cron_secret}".encode()):
            return error(401, "unauthorized", "Unauthorized.")
        store.tokens_used(datetime.now(timezone.utc).date())
        return {"ok": True}

    @app.post("/chat")
    async def chat(
        body: ChatRequest,
        request: Request,
        settings: Settings = Depends(get_settings),
        store=Depends(get_store),
        load_deps=Depends(get_deps_loader),
        runner=Depends(get_runner),
        summarizer=Depends(get_summarizer),
    ):
        # 1. validation
        try:
            uuid.UUID(body.session_id)
        except ValueError:
            return error(400, "invalid", "Invalid session_id.")
        msgs = body.messages
        if not 1 <= len(msgs) <= settings.max_history_messages:
            return error(400, "invalid", "Invalid number of messages.")
        if msgs[-1].role != "user":
            return error(400, "invalid", "The last message must be from the user.")
        # 2. length: per-message cap on visitor messages (assistant replies can be long), total cap on everything
        if any(m.role == "user" and len(m.content) > settings.max_message_chars for m in msgs):
            return error(413, "too_long", "Message is too long.")
        total_chars = sum(len(m.content) for m in msgs)
        if total_chars > settings.max_total_chars:
            return error(413, "too_long", "Conversation is too long.")
        # 3. rate limit
        now = datetime.now(timezone.utc)
        fallback = request.client.host if request.client else "unknown"
        ip_hash = hash_ip(client_ip(request.headers, fallback), settings.ip_hash_salt)
        if not check_rate_limit(store, ip_hash, settings.rate_limit_per_hour, now):
            return error(429, "rate_limited", "Too many messages. Please try again later.")
        # 4. daily cap
        today = now.date()
        if not check_daily_cap(store, settings.daily_token_cap, today):
            return error(503, "resting", settings.resting_message)
        # 5. CV
        try:
            deps = await asyncio.to_thread(load_deps)
        except CvUnavailable:
            log.exception("CV unavailable")
            return error(503, "unavailable", settings.resting_message)

        messages = [m.model_dump() for m in msgs]
        tracker = UsageTracker()
        callbacks = [tracker]
        # Pre-charge a rough input estimate so concurrent requests see it in the daily cap right away.
        estimate = total_chars // 4
        store.add_tokens(today, estimate)

        async def stream():
            recorded = False

            def record():
                nonlocal recorded
                if not recorded:
                    recorded = True
                    store.add_tokens(today, max(0, tracker.total - estimate))

            try:
                try:
                    reply = ""
                    async for ev in runner(deps, body.session_id, messages, callbacks):
                        if ev.kind == "token":
                            reply += ev.data
                            yield sse("token", {"text": ev.data})
                        else:
                            yield sse("tool", {"name": ev.data})
                except Exception:
                    log.exception("chat stream failed")
                    yield sse("error", {"code": "agent_error", "message": AGENT_ERROR})
                    return
                # The answer is complete: tell the client before the (optional) summary runs.
                yield sse("done", {})
                try:
                    if store.get_visitor(body.session_id) is not None:
                        full = messages + [{"role": "assistant", "content": reply}]
                        summary = await asyncio.to_thread(summarizer, deps.chat_model, full, callbacks)
                        visitor = store.get_visitor(body.session_id)
                        if visitor is not None:
                            store.upsert_visitor(visitor.model_copy(update={"summary": summary}))
                except Exception:
                    log.exception("summary failed")
            finally:
                try:
                    record()
                except Exception:
                    log.exception("failed to record tokens")

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
