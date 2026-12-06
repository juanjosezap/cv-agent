from datetime import date, datetime, timezone

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from cv_agent.guards import (
    UsageTracker,
    check_daily_cap,
    check_rate_limit,
    client_ip,
    hash_ip,
)
from cv_agent.store.memory import InMemoryStore


def make_store():
    return InMemoryStore([], [], [], [])


def test_hash_ip_is_salted_and_stable():
    a = hash_ip("1.2.3.4", "salt1")
    assert a == hash_ip("1.2.3.4", "salt1")
    assert a != hash_ip("1.2.3.4", "salt2")
    assert a != hash_ip("1.2.3.5", "salt1")
    assert len(a) == 64 and "1.2.3.4" not in a


def test_client_ip_prefers_forwarded_first_entry():
    assert client_ip({"x-forwarded-for": "1.1.1.1, 2.2.2.2"}, "9.9.9.9") == "1.1.1.1"
    assert client_ip({"x-real-ip": "3.3.3.3"}, "9.9.9.9") == "3.3.3.3"
    assert client_ip({}, "9.9.9.9") == "9.9.9.9"


def test_rate_limit_blocks_after_limit():
    s = make_store()
    now = datetime(2026, 1, 1, 10, 15, tzinfo=timezone.utc)
    assert check_rate_limit(s, "h", 2, now) is True
    assert check_rate_limit(s, "h", 2, now) is True
    assert check_rate_limit(s, "h", 2, now) is False


def test_new_hour_resets():
    s = make_store()
    t1 = datetime(2026, 1, 1, 10, 59, tzinfo=timezone.utc)
    t2 = datetime(2026, 1, 1, 11, 0, tzinfo=timezone.utc)
    assert check_rate_limit(s, "h", 1, t1) is True
    assert check_rate_limit(s, "h", 1, t1) is False
    assert check_rate_limit(s, "h", 1, t2) is True


def test_daily_cap():
    s = make_store()
    today = date(2026, 1, 1)
    assert check_daily_cap(s, 2_000_000, today) is True
    s.add_tokens(today, 2_000_000)
    assert check_daily_cap(s, 2_000_000, today) is False


def test_usage_tracker_reads_message_usage_metadata():
    msg = AIMessage(
        content="hi",
        usage_metadata={"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
    )
    res = LLMResult(generations=[[ChatGeneration(message=msg)]], llm_output=None)
    t = UsageTracker()
    t.on_llm_end(res)
    assert t.total == 7


def test_usage_tracker_falls_back_to_llm_output():
    res = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="hi"))]],
        llm_output={"token_usage": {"total_tokens": 11}},
    )
    t = UsageTracker()
    t.on_llm_end(res)
    assert t.total == 11


def test_usage_tracker_no_double_count_and_accumulates():
    msg = AIMessage(
        content="hi",
        usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    )
    res = LLMResult(
        generations=[[ChatGeneration(message=msg)]],
        llm_output={"token_usage": {"total_tokens": 2}},
    )
    t = UsageTracker()
    t.on_llm_end(res)
    assert t.total == 2
    t.on_llm_end(res)
    assert t.total == 4


def test_usage_tracker_missing_usage_is_zero():
    t = UsageTracker()
    t.on_llm_end(LLMResult(generations=[[]], llm_output=None))
    t.on_llm_end(LLMResult(generations=[[]], llm_output={}))
    assert t.total == 0
