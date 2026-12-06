import re
from urllib.parse import urlencode

from langchain_core.tools import BaseTool, tool

from cv_agent.cv import Cv
from cv_agent.fit import FitAssessor
from cv_agent.models import Visitor
from cv_agent.notify import Notifier
from cv_agent.store import Store


def booking_link(booking_url: str, name: str | None, company: str | None) -> str:
    params: dict[str, str] = {}
    if name:
        params["name"] = name
    if company:
        params["notes"] = f"Company: {company}"
    if not params:
        return booking_url
    sep = "&" if "?" in booking_url else "?"
    return booking_url + sep + urlencode(params)


def _matches_keyword(topic: str, keyword: str) -> bool:
    return re.search(rf"\b{re.escape(keyword)}\b", topic, re.IGNORECASE) is not None


def _visitor_email_body(v: Visitor) -> str:
    lines = [
        f"Name: {v.name or 'unknown'}",
        f"Company: {v.company or 'unknown'}",
        f"Hiring role: {v.hiring_role or 'unknown'}",
        f"Contact: {v.contact or 'unknown'}",
    ]
    if v.summary:
        lines += ["", f"Summary: {v.summary}"]
    return "\n".join(lines)


def build_tools(
    *,
    cv: Cv,
    store: Store,
    notifier: Notifier,
    fit: FitAssessor,
    settings,
    session_id: str,
) -> list[BaseTool]:
    @tool
    def get_role_details(role_id: str) -> str:
        """Get the detailed write-up of one past role. Call this when the visitor asks for depth on a specific
        job. role_id must be one of the ids shown in the CV."""
        details = store.get_role_details(role_id)
        if not details:
            return f"Unknown role id. Valid ids: {', '.join(cv.role_ids())}"
        return "\n\n".join(f"{d.title}\n{d.body}" for d in details)

    @tool
    def find_stories(topics: list[str]) -> str:
        """Find real stories (concrete examples of past work) matching topic keywords, such as 'incident',
        'leadership' or 'migration'. Use them to back up claims or to illustrate partial fits."""
        stories = store.find_stories(topics, limit=3)
        if not stories:
            return "No stories found for those topics."
        return "\n\n".join(f"{s.title} — {s.body}" for s in stories)

    @tool
    def get_personal_info(topic: str | None = None) -> str:
        """Get shareable personal info (hobbies, interests, working style, etc.) on a topic. Call this for
        non-professional questions. Sensitive topics such as salary return a redirect message, which you
        must relay instead of answering."""
        if topic:
            for b in store.list_boundaries():
                if any(_matches_keyword(topic, k) for k in b.keywords):
                    return b.redirect
        facts = store.get_shareable_facts(topic)
        if topic and not facts:
            facts = store.get_shareable_facts(None)
        if not facts:
            return "Nothing shared on that topic."
        return "\n\n".join(f"{f.topic}: {f.body}" for f in facts)

    @tool
    def assess_fit(job_description: str) -> str:
        """Assess how well the candidate fits a job description, requirement by requirement (match, partial,
        gap). Call this when the visitor pastes a job description or asks 'would he be a fit for...'."""
        return fit.assess(job_description).model_dump_json(indent=2)

    @tool
    def save_visitor(
        name: str | None = None,
        company: str | None = None,
        hiring_role: str | None = None,
        contact: str | None = None,
    ) -> str:
        """Save what the visitor shares about themselves. Call this whenever the visitor shares their name,
        company, the role they are hiring for, or contact details (email/phone). Pass only the fields
        just learned; earlier values are kept."""
        v = store.get_visitor(session_id) or Visitor(session_id=session_id)
        updates = {
            k: val
            for k, val in {"name": name, "company": company, "hiring_role": hiring_role, "contact": contact}.items()
            if val
        }
        v = v.model_copy(update=updates)
        if v.contact and not v.notified_contact:
            notifier.send(
                f"New contact from {v.name or 'unknown'} ({v.company or 'unknown'})",
                _visitor_email_body(v),
            )
            v = v.model_copy(update={"notified_contact": True})
        store.upsert_visitor(v)
        return "Saved."

    @tool
    def offer_booking() -> str:
        """Get the link for booking a call with the candidate, pre-filled with the visitor's details. Call
        this when the visitor wants to talk, interview, or schedule a meeting, and share the returned link."""
        v = store.get_visitor(session_id) or Visitor(session_id=session_id)
        v = v.model_copy(update={"booking_offered": True})
        if not v.notified_booking:
            notifier.send(
                f"Booking link sent to {v.name or 'unknown'} ({v.company or 'unknown'})",
                _visitor_email_body(v),
            )
            v = v.model_copy(update={"notified_booking": True})
        store.upsert_visitor(v)
        return booking_link(settings.booking_url, v.name, v.company)

    story_tags = store.list_story_tags()
    if story_tags:
        find_stories.description += f" Known topic tags: {', '.join(story_tags)}."
    fact_tags = store.list_fact_tags()
    if fact_tags:
        get_personal_info.description += (
            f" Known topics: {', '.join(fact_tags)}. An unmatched topic returns everything shareable."
        )

    return [get_role_details, find_stories, get_personal_info, assess_fit, save_visitor, offer_booking]
