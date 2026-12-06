import os
import uuid
from datetime import date, datetime, timedelta, timezone

import pytest

from cv_agent.models import Visitor
from cv_agent.store.supabase import SupabaseStore

pytestmark = pytest.mark.skipif(
    not os.getenv("SUPABASE_TEST_URL"), reason="SUPABASE_TEST_URL not set"
)


@pytest.fixture
def store():
    return SupabaseStore(os.environ["SUPABASE_TEST_URL"], os.environ["SUPABASE_TEST_SERVICE_KEY"])


def test_unshareable_fact_never_returned(store):
    assert all(f.shareable for f in store.get_shareable_facts("family"))
    assert all(f.shareable for f in store.get_shareable_facts(None))
    assert "Pip" not in [f.body for f in store.get_shareable_facts(None)]


def test_find_stories_ranks_by_overlap(store):
    res = store.find_stories(["Kubernetes", "DevOps"])
    assert res and res[0].id == "story-k8s-partial"
    assert store.find_stories(["zzz-nothing"]) == []


def test_incr_rate_counts_per_window(store):
    h = f"test-{uuid.uuid4().hex}"
    w1 = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    w2 = w1 + timedelta(hours=1)
    assert store.incr_rate(h, w1) == 1
    assert store.incr_rate(h, w1) == 2
    assert store.incr_rate(h, w2) == 1


def test_tokens_accumulate(store):
    day = date(2000, 1, 1) + timedelta(days=uuid.uuid4().int % 3000)
    base = store.tokens_used(day)
    store.add_tokens(day, 5)
    store.add_tokens(day, 7)
    assert store.tokens_used(day) == base + 12


def test_upsert_visitor_roundtrip(store):
    sid = f"test-{uuid.uuid4().hex}"
    assert store.get_visitor(sid) is None
    v = Visitor(session_id=sid, name="Sam", company="Initech")
    store.upsert_visitor(v)
    assert store.get_visitor(sid) == v
    store.upsert_visitor(v.model_copy(update={"summary": "hi"}))
    assert store.get_visitor(sid).summary == "hi"


def test_list_tags(store):
    assert "kubernetes" in store.list_story_tags()
    tags = store.list_fact_tags()
    assert "family" not in tags and tags == sorted(set(tags))
