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
