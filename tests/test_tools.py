from types import SimpleNamespace

import pytest

from cv_agent.cv import Cv
from cv_agent.models import Boundary, FitItem, FitReport, ProfileFact, RoleDetail, Story
from cv_agent.notify import RecordingNotifier
from cv_agent.store.memory import InMemoryStore
from cv_agent.tools import booking_link, build_tools

SESSION = "sess-1"
REDIRECT = "Happy to talk compensation directly on a call."


class StubFit:
    def assess(self, job_description: str) -> FitReport:
        return FitReport(items=[FitItem(requirement="Python", status="match", evidence="years of it")])


@pytest.fixture
def env():
    cv = Cv.model_validate(
        {
            "profile": {"name": "Alex Rivera", "title": "T", "location": "L", "email": "e", "linkedin": "l", "about": "a"},
            "experiences": [
                {"id": "acme-1", "company": "C", "role": "R", "dates": "d", "responsibilities": ["x"]},
                {"id": "beta-2", "company": "C2", "role": "R2", "dates": "d", "responsibilities": ["y"]},
            ],
        }
    )
    store = InMemoryStore(
        role_details=[RoleDetail(role_id="acme-1", title="Lead", body="Built things.")],
        stories=[Story(id="s1", title="The outage", body="Fixed it fast.", tags=["incident"])],
        facts=[
            ProfileFact(id="f1", topic="hobbies", tags=["hobbies"], body="Climbing.", shareable=True),
            ProfileFact(id="f2", topic="pets", tags=["hobbies"], body="Has a dog called Pip.", shareable=False),
        ],
        boundaries=[Boundary(topic="salary", keywords=["salary", "compensation", "pay"], redirect=REDIRECT)],
    )
    notifier = RecordingNotifier()
    settings = SimpleNamespace(booking_url="https://cal.example.com/alex")
    tools = build_tools(cv=cv, store=store, notifier=notifier, fit=StubFit(), settings=settings, session_id=SESSION)
    return SimpleNamespace(tools={t.name: t for t in tools}, store=store, notifier=notifier)


def test_boundary_topic_returns_redirect(env):
    t = env.tools["get_personal_info"]
    assert t.invoke({"topic": "salary expectations"}) == REDIRECT
    assert "Pip" not in t.invoke({"topic": "hobbies"})
    assert "Pip" not in t.invoke({})
    assert "Climbing" in t.invoke({"topic": "hobbies"})


def test_boundary_uses_word_boundaries(env):
    out = env.tools["get_personal_info"].invoke({"topic": "payroll systems"})
    assert out != REDIRECT


def test_unknown_topic_falls_back_to_all_shareable_facts(env):
    out = env.tools["get_personal_info"].invoke({"topic": "weekends"})
    assert "Climbing" in out
    assert "Pip" not in out


def test_boundary_checked_before_fallback(env):
    assert env.tools["get_personal_info"].invoke({"topic": "pay"}) == REDIRECT


def test_no_shared_facts_at_all():
    store = InMemoryStore(facts=[ProfileFact(id="x", topic="t", tags=["t"], body="Pip", shareable=False)])
    tools = {t.name: t for t in _tools(store)}
    assert tools["get_personal_info"].invoke({"topic": "anything"}) == "Nothing shared on that topic."


def _tools(store):
    cv = Cv.model_validate(
        {
            "profile": {"name": "A", "title": "T", "location": "L", "email": "e", "linkedin": "l", "about": "a"},
            "experiences": [{"id": "r1", "company": "C", "role": "R", "dates": "d", "responsibilities": ["x"]}],
        }
    )
    return build_tools(
        cv=cv, store=store, notifier=RecordingNotifier(), fit=StubFit(),
        settings=SimpleNamespace(booking_url="https://cal.example"), session_id=SESSION,
    )


def test_descriptions_list_tag_vocabulary():
    store = InMemoryStore(
        stories=[
            Story(id="a", title="A", body="", tags=["incident", "kubernetes"]),
            Story(id="b", title="B", body="", tags=["Incident", "mentoring"]),
        ],
        facts=[
            ProfileFact(id="f1", topic="h", tags=["hobbies", "music"], body="Guitar", shareable=True),
            ProfileFact(id="f2", topic="k", tags=["family", "secretkid"], body="Pip", shareable=False),
        ],
    )
    tools = {t.name: t for t in _tools(store)}
    stories_desc = tools["find_stories"].description
    for tag in ("incident", "kubernetes", "mentoring"):
        assert tag in stories_desc
    facts_desc = tools["get_personal_info"].description
    assert "hobbies" in facts_desc and "music" in facts_desc
    assert "family" not in facts_desc and "secretkid" not in facts_desc


def test_unknown_role_lists_valid_ids(env):
    out = env.tools["get_role_details"].invoke({"role_id": "nope"})
    assert out == "Unknown role id. Valid ids: acme-1, beta-2"
    assert "Built things." in env.tools["get_role_details"].invoke({"role_id": "acme-1"})


def test_find_stories(env):
    assert "The outage — Fixed it fast." in env.tools["find_stories"].invoke({"topics": ["incident"]})
    assert env.tools["find_stories"].invoke({"topics": ["zzz"]}) == "No stories found for those topics."


def test_assess_fit_json(env):
    assert '"requirement"' in env.tools["assess_fit"].invoke({"job_description": "jd"})


def test_save_visitor_merges_without_erasing(env):
    t = env.tools["save_visitor"]
    t.invoke({"name": "Ana", "company": "Acme"})
    t.invoke({"hiring_role": "CTO"})
    v = env.store.get_visitor(SESSION)
    assert (v.name, v.company, v.hiring_role) == ("Ana", "Acme", "CTO")


def test_contact_notifies_once(env):
    t = env.tools["save_visitor"]
    t.invoke({"name": "Ana", "company": "Acme", "contact": "a@b.c"})
    t.invoke({"contact": "a@b.c"})
    assert len(env.notifier.sent) == 1
    subject, body = env.notifier.sent[0]
    assert subject == "New contact from Ana (Acme)"
    assert "a@b.c" in body


def test_contact_subject_unknown(env):
    env.tools["save_visitor"].invoke({"contact": "a@b.c"})
    assert env.notifier.sent[0][0] == "New contact from unknown (unknown)"


def test_offer_booking_prefills_and_notifies_once(env):
    env.tools["save_visitor"].invoke({"name": "Ana", "company": "Acme"})
    t = env.tools["offer_booking"]
    url = t.invoke({})
    assert url.startswith("https://cal.example.com/alex?")
    assert "name=Ana" in url
    assert "Company%3A+Acme" in url or "Company%3A%20Acme" in url
    t.invoke({})
    assert len(env.notifier.sent) == 1
    assert env.notifier.sent[0][0] == "Booking link sent to Ana (Acme)"
    assert env.store.get_visitor(SESSION).booking_offered


def test_offer_booking_without_visitor_row(env):
    url = env.tools["offer_booking"].invoke({})
    assert url == "https://cal.example.com/alex"
    v = env.store.get_visitor(SESSION)
    assert v.booking_offered and v.name is None
    assert env.notifier.sent[0][0] == "Booking link sent to unknown (unknown)"


def test_booking_link_respects_existing_query():
    url = booking_link("https://cal.example.com/alex?x=1", "Ana", None)
    assert url == "https://cal.example.com/alex?x=1&name=Ana"


def test_no_visitor_row_when_name_declined(env):
    env.tools["get_role_details"].invoke({"role_id": "acme-1"})
    env.tools["find_stories"].invoke({"topics": ["incident"]})
    assert env.store.get_visitor(SESSION) is None
