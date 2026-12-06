from datetime import date, datetime, timezone

from cv_agent.models import Boundary, ProfileFact, Story, Visitor
from cv_agent.store.memory import InMemoryStore


def make_store(**kw):
    return InMemoryStore(
        role_details=kw.get("role_details", []),
        stories=kw.get("stories", []),
        facts=kw.get("facts", []),
        boundaries=kw.get("boundaries", []),
    )


def test_unshareable_fact_never_returned():
    store = make_store(
        facts=[
            ProfileFact(id="1", topic="kid", tags=["family"], body="Pip", shareable=False),
            ProfileFact(id="2", topic="hobby", tags=["Family", "music"], body="Guitar", shareable=True),
        ]
    )
    assert [f.id for f in store.get_shareable_facts("family")] == ["2"]
    assert [f.id for f in store.get_shareable_facts(None)] == ["2"]


def test_find_stories_ranks_by_overlap():
    a = Story(id="a", title="A", body="", tags=["kubernetes", "devops"])
    b = Story(id="b", title="B", body="", tags=["devops"])
    store = make_store(stories=[b, a])
    assert store.find_stories(["Kubernetes", "DevOps"])[0].id == "a"
    assert store.find_stories(["nothing"]) == []


def test_incr_rate_counts_per_window():
    store = make_store()
    w1 = datetime(2026, 1, 1, 10, tzinfo=timezone.utc)
    w2 = datetime(2026, 1, 1, 11, tzinfo=timezone.utc)
    assert store.incr_rate("h", w1) == 1
    assert store.incr_rate("h", w1) == 2
    assert store.incr_rate("h", w2) == 1


def test_tokens_accumulate():
    store = make_store()
    d = date(2026, 1, 1)
    assert store.tokens_used(d) == 0
    store.add_tokens(d, 5)
    store.add_tokens(d, 7)
    assert store.tokens_used(d) == 12


def test_upsert_visitor_roundtrip():
    store = make_store()
    assert store.get_visitor("s1") is None
    v = Visitor(session_id="s1", name="Sam", company="Initech")
    store.upsert_visitor(v)
    assert store.get_visitor("s1") == v
    store.upsert_visitor(v.model_copy(update={"summary": "hi"}))
    assert store.get_visitor("s1").summary == "hi"


def test_list_tags_are_distinct_and_fact_tags_shareable_only():
    store = make_store(
        stories=[
            Story(id="a", title="A", body="", tags=["kubernetes", "DevOps"]),
            Story(id="b", title="B", body="", tags=["devops", "incident"]),
        ],
        facts=[
            ProfileFact(id="1", topic="kid", tags=["family"], body="Pip", shareable=False),
            ProfileFact(id="2", topic="hobby", tags=["music", "Music", "travel"], body="Guitar", shareable=True),
        ],
    )
    assert store.list_story_tags() == ["devops", "incident", "kubernetes"]
    assert store.list_fact_tags() == ["music", "travel"]
