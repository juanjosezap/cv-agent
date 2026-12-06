from datetime import date, datetime

from cv_agent.store import distinct_tags
from cv_agent.models import Boundary, ProfileFact, RoleDetail, Story, Visitor


class InMemoryStore:
    def __init__(
        self,
        role_details: list[RoleDetail] | None = None,
        stories: list[Story] | None = None,
        facts: list[ProfileFact] | None = None,
        boundaries: list[Boundary] | None = None,
    ):
        self._role_details = list(role_details or [])
        self._stories = list(stories or [])
        self._facts = list(facts or [])
        self._boundaries = list(boundaries or [])
        self._visitors: dict[str, Visitor] = {}
        self._rates: dict[tuple[str, datetime], int] = {}
        self._tokens: dict[date, int] = {}

    def get_role_details(self, role_id: str) -> list[RoleDetail]:
        return [r for r in self._role_details if r.role_id == role_id]

    def find_stories(self, topics: list[str], limit: int = 3) -> list[Story]:
        wanted = {t.lower() for t in topics}
        scored = []
        for s in self._stories:
            overlap = len(wanted & {t.lower() for t in s.tags})
            if overlap:
                scored.append((overlap, s))
        scored.sort(key=lambda p: -p[0])  # stable: ties keep insertion order
        return [s for _, s in scored[:limit]]

    def get_shareable_facts(self, topic: str | None) -> list[ProfileFact]:
        facts = [f for f in self._facts if f.shareable]
        if topic is None:
            return facts
        t = topic.lower()
        return [f for f in facts if t in {x.lower() for x in f.tags}]

    def list_boundaries(self) -> list[Boundary]:
        return list(self._boundaries)

    def list_story_tags(self) -> list[str]:
        return distinct_tags(s.tags for s in self._stories)

    def list_fact_tags(self) -> list[str]:
        return distinct_tags(f.tags for f in self._facts if f.shareable)

    def get_visitor(self, session_id: str) -> Visitor | None:
        return self._visitors.get(session_id)

    def upsert_visitor(self, v: Visitor) -> None:
        self._visitors[v.session_id] = v

    def incr_rate(self, ip_hash: str, window_start: datetime) -> int:
        key = (ip_hash, window_start)
        self._rates[key] = self._rates.get(key, 0) + 1
        return self._rates[key]

    def tokens_used(self, day: date) -> int:
        return self._tokens.get(day, 0)

    def add_tokens(self, day: date, n: int) -> None:
        self._tokens[day] = self._tokens.get(day, 0) + n
