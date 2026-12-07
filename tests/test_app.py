import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cv_agent.agent import AgentEvent
from cv_agent.app import RESTING, create_app, get_deps, get_runner, get_settings, get_store, get_summarizer
from cv_agent.config import Settings
from cv_agent.cv import CvUnavailable, load_cv
from cv_agent.deps import Deps
from cv_agent.models import Visitor
from cv_agent.notify import RecordingNotifier
from cv_agent.store.memory import InMemoryStore

SEED = Path(__file__).parent.parent / "seed" / "sample_cv.json"
SID = "7b0c1f6e-2d3a-4c5b-8e9f-0a1b2c3d4e5f"
ORIGIN = "https://site.example"


def make_settings(**kw) -> Settings:
    base = dict(
        openai_api_key="x", cv_source=str(SEED), owner_email="o@example.com", notify_from="n@example.com",
        booking_url="https://cal.example", allowed_origins=[ORIGIN], ip_hash_salt="salt",
    )
    base.update(kw)
    return Settings(_env_file=None, **base)


class Env:
    def __init__(self, settings=None, runner=None):
        self.settings = settings or make_settings()
        self.store = InMemoryStore()
        self.calls = 0
        self.summaries: list = []
        self.runner_impl = runner or self.default_runner
        self.deps = Deps(
            settings=self.settings, cv=load_cv(str(SEED)), store=self.store,
            notifier=RecordingNotifier(), fit=None, chat_model=object(),
        )
        self.app = create_app(self.settings)
        self.app.dependency_overrides[get_store] = lambda: self.store
        self.app.dependency_overrides[get_deps] = lambda: self.deps
        self.app.dependency_overrides[get_runner] = lambda: self.runner
        self.app.dependency_overrides[get_summarizer] = lambda: self.summarizer
        self.client = TestClient(self.app)

    async def default_runner(self, deps, session_id, messages, callbacks):
        yield AgentEvent("token", "Hi")
        yield AgentEvent("tool", "find_stories")
        yield AgentEvent("token", " there")

    def runner(self, *a, **k):
        self.calls += 1
        return self.runner_impl(*a, **k)

    def summarizer(self, model, messages, callbacks):
        self.summaries.append(messages)
        return "A summary."

    def post(self, content="Hello", messages=None, session_id=SID, **kw):
        body = {"session_id": session_id, "messages": [{"role": "user", "content": content}] if messages is None else messages}
        return self.client.post("/chat", json=body, **kw)


@pytest.fixture
def env():
    return Env()


def events(resp) -> list[tuple[str, dict]]:
    out = []
    for block in resp.text.strip().split("\n\n"):
        name, data = block.split("\n")
        out.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def test_health(env):
    assert env.client.get("/health").json() == {"ok": True}


def test_streams_sse_events_in_order(env):
    r = env.post()
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache"
    assert r.headers["x-accel-buffering"] == "no"
    assert events(r) == [
        ("token", {"text": "Hi"}), ("tool", {"name": "find_stories"}), ("token", {"text": " there"}), ("done", {}),
    ]


def test_accepts_10k_char_job_description(env):
    assert env.post("x" * 10_000).status_code == 200


def test_rejects_over_max_chars(env):
    r = env.post("x" * 12_001)
    assert r.status_code == 413
    assert r.json()["code"] == "too_long"


def test_last_message_must_be_user(env):
    r = env.post(messages=[{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    assert r.status_code == 400
    assert r.json()["code"] == "invalid"


def test_schema_and_uuid_errors_are_400_invalid(env):
    for r in (
        env.post(session_id="nope"),
        env.post(messages=[{"role": "system", "content": "a"}]),
        env.post(messages=[]),
        env.client.post("/chat", json={"messages": "x"}),
        env.client.post("/chat", content="not json", headers={"content-type": "application/json"}),
    ):
        assert r.status_code == 400
        assert r.json()["code"] == "invalid" and "message" in r.json()


def test_rate_limited_after_30(env):
    for _ in range(30):
        assert env.post().status_code == 200
    r = env.post()
    assert r.status_code == 429
    assert r.json()["code"] == "rate_limited"


def test_daily_cap_returns_resting_copy(env):
    env.store.add_tokens(datetime.now(timezone.utc).date(), env.settings.daily_token_cap)
    r = env.post()
    assert r.status_code == 503
    assert r.json() == {"code": "resting", "message": RESTING}
    assert RESTING == "The assistant is resting for today. You can reach Juan José at juanjosezap@gmail.com."
    assert env.calls == 0


def test_cv_unavailable_fails_closed(env):
    def boom():
        raise CvUnavailable("down")

    env.app.dependency_overrides[get_deps] = boom
    r = env.post()
    assert r.status_code == 503
    assert r.json() == {"code": "unavailable", "message": RESTING}
    assert env.calls == 0


def test_rate_limit_checked_before_cv(env):
    def boom():
        raise CvUnavailable("down")

    env.app.dependency_overrides[get_deps] = boom
    for _ in range(30):
        env.post()
    assert env.post().status_code == 429


def test_summary_written_only_when_visitor_exists(env):
    assert env.post().status_code == 200
    assert env.store.get_visitor(SID) is None
    assert env.summaries == []
    env.store.upsert_visitor(Visitor(session_id=SID, name="Ana"))
    assert env.post().status_code == 200
    v = env.store.get_visitor(SID)
    assert v.summary == "A summary." and v.name == "Ana"
    assert env.summaries[0][-1] == {"role": "assistant", "content": "Hi there"}


def test_tokens_recorded_even_on_runner_error():
    async def failing(deps, session_id, messages, callbacks):
        callbacks[0].total = 42
        yield AgentEvent("token", "Hi")
        raise RuntimeError("boom")

    env = Env(runner=failing)
    r = env.post()
    assert events(r)[-1] == (
        "error", {"code": "agent_error", "message": "Something went wrong. Please try again."}
    )
    assert env.store.tokens_used(datetime.now(timezone.utc).date()) == 42


def test_tokens_recorded_once_on_success():
    async def counting(deps, session_id, messages, callbacks):
        callbacks[0].total = 7
        yield AgentEvent("token", "Hi")

    env = Env(runner=counting)
    assert events(env.post())[-1] == ("done", {})
    assert env.store.tokens_used(datetime.now(timezone.utc).date()) == 7


def test_cors_allows_only_configured_origin(env):
    ok = env.client.options(
        "/chat", headers={"origin": ORIGIN, "access-control-request-method": "POST",
                          "access-control-request-headers": "content-type"})
    assert ok.headers["access-control-allow-origin"] == ORIGIN
    bad = env.client.options(
        "/chat", headers={"origin": "https://evil.example", "access-control-request-method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


def test_real_app_factory_boots(env):
    # Real create_app() wiring with in-memory store and fake runner via dependency_overrides.
    assert env.client.get("/health").json() == {"ok": True}
    assert env.post().status_code == 200


# --- cost guards (I1) ---

def today():
    return datetime.now(timezone.utc).date()


def test_assistant_messages_may_exceed_per_message_cap(env):
    msgs = [
        {"role": "user", "content": "Tell me everything"},
        {"role": "assistant", "content": "x" * 20_000},
        {"role": "user", "content": "Thanks"},
    ]
    assert env.post(messages=msgs).status_code == 200


def test_total_history_over_cap_is_too_long(env):
    msgs = []
    for _ in range(3):
        msgs += [{"role": "user", "content": "u" * 10_000}, {"role": "assistant", "content": "a" * 11_000}]
    msgs.append({"role": "user", "content": "and?"})
    assert sum(len(m["content"]) for m in msgs) > 60_000
    r = env.post(messages=msgs)
    assert r.status_code == 413
    assert r.json()["code"] == "too_long"
    assert env.calls == 0


def test_total_cap_is_configurable():
    env = Env(settings=make_settings(max_total_chars=100))
    msgs = [{"role": "assistant", "content": "a" * 60}, {"role": "user", "content": "u" * 50}]
    assert env.post(messages=msgs).status_code == 413


def test_precharge_recorded_when_runner_raises_before_llm_end():
    async def failing(deps, session_id, messages, callbacks):
        raise RuntimeError("boom")
        yield  # pragma: no cover

    env = Env(runner=failing)
    r = env.post("x" * 4_000)
    assert events(r)[-1][0] == "error"
    assert env.store.tokens_used(today()) == 1_000


def test_precharge_not_double_counted_on_success():
    async def counting(deps, session_id, messages, callbacks):
        callbacks[0].total = 1_500
        yield AgentEvent("token", "Hi")

    env = Env(runner=counting)
    assert events(env.post("x" * 4_000))[-1] == ("done", {})
    assert env.store.tokens_used(today()) == 1_500


def test_precharge_kept_when_actual_usage_is_lower():
    async def cheap(deps, session_id, messages, callbacks):
        callbacks[0].total = 10
        yield AgentEvent("token", "Hi")

    env = Env(runner=cheap)
    env.post("x" * 4_000)
    assert env.store.tokens_used(today()) == 1_000


# --- summary after done (I2) ---

def test_summarizer_failure_does_not_discard_answer():
    env = Env()
    env.store.upsert_visitor(Visitor(session_id=SID, name="Ana"))

    def broken(model, messages, callbacks):
        callbacks[0].total += 5
        raise RuntimeError("summary down")

    env.app.dependency_overrides[get_summarizer] = lambda: broken
    evs = events(env.post())
    assert evs[-1] == ("done", {})
    assert all(name != "error" for name, _ in evs)
    assert env.store.get_visitor(SID).summary is None
    assert env.store.tokens_used(today()) == 5


def test_done_is_emitted_before_summary_and_summary_written():
    env = Env()
    env.store.upsert_visitor(Visitor(session_id=SID, name="Ana"))
    evs = events(env.post())
    assert evs[-1] == ("done", {})
    assert env.store.get_visitor(SID).summary == "A summary."


# --- resting copy setting (M-resting) ---

def test_resting_message_default_and_override():
    assert make_settings().resting_message == (
        "The assistant is resting for today. You can reach Juan José at juanjosezap@gmail.com."
    )
    env = Env(settings=make_settings(resting_message="Back tomorrow."))
    env.store.add_tokens(today(), env.settings.daily_token_cap)
    assert env.post().json() == {"code": "resting", "message": "Back tomorrow."}


def test_resting_message_from_env(monkeypatch):
    monkeypatch.setenv("RESTING_MESSAGE", "Gone fishing.")
    assert make_settings().resting_message == "Gone fishing."


# --- Vercel entrypoint (I5) ---

def test_root_entrypoint_exposes_fastapi_instance(monkeypatch):
    import importlib
    import sys

    from fastapi import FastAPI

    for k, v in dict(
        OPENAI_API_KEY="x", CV_SOURCE=str(SEED), OWNER_EMAIL="o@example.com", NOTIFY_FROM="n@example.com",
        BOOKING_URL="https://cal.example", IP_HASH_SALT="salt", ALLOWED_ORIGINS=ORIGIN,
    ).items():
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    sys.modules.pop("app", None)
    try:
        mod = importlib.import_module("app")
        assert isinstance(mod.app, FastAPI)
    finally:
        sys.modules.pop("app", None)
        get_settings.cache_clear()


class CountingStore(InMemoryStore):
    def __init__(self):
        super().__init__()
        self.reads = 0

    def tokens_used(self, day):
        self.reads += 1
        return super().tokens_used(day)


def keepalive_env(**kw):
    e = Env(settings=make_settings(**kw))
    e.store = CountingStore()
    return e


def test_keepalive_disabled_without_cron_secret():
    e = keepalive_env()
    assert e.client.get("/keepalive", headers={"Authorization": "Bearer "}).status_code == 404
    assert e.store.reads == 0


def test_keepalive_rejects_wrong_or_missing_secret():
    e = keepalive_env(cron_secret="s3cret")
    assert e.client.get("/keepalive").status_code == 401
    assert e.client.get("/keepalive", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert e.store.reads == 0


def test_keepalive_touches_database_with_right_secret():
    e = keepalive_env(cron_secret="s3cret")
    r = e.client.get("/keepalive", headers={"Authorization": "Bearer s3cret"})
    assert r.status_code == 200
    assert r.json() == {"ok": True}
    assert e.store.reads == 1


def test_vercel_cron_targets_keepalive_daily():
    cfg = json.loads((Path(__file__).parent.parent / "vercel.json").read_text())
    assert cfg["crons"] == [{"path": "/keepalive", "schedule": "0 12 * * *"}]
