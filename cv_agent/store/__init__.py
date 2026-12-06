from datetime import date, datetime
from typing import Protocol

from collections.abc import Iterable

from cv_agent.models import Boundary, ProfileFact, RoleDetail, Story, Visitor


class Store(Protocol):
    def get_role_details(self, role_id: str) -> list[RoleDetail]: ...

    def find_stories(self, topics: list[str], limit: int = 3) -> list[Story]: ...

    def get_shareable_facts(self, topic: str | None) -> list[ProfileFact]: ...

    def list_boundaries(self) -> list[Boundary]: ...

    def list_story_tags(self) -> list[str]:
        """Distinct story tags, lowercased and sorted."""
        ...

    def list_fact_tags(self) -> list[str]:
        """Distinct tags of shareable facts only, lowercased and sorted."""
        ...

    def get_visitor(self, session_id: str) -> Visitor | None: ...

    def upsert_visitor(self, v: Visitor) -> None: ...

    def incr_rate(self, ip_hash: str, window_start: datetime) -> int: ...

    def tokens_used(self, day: date) -> int: ...

    def add_tokens(self, day: date, n: int) -> None: ...


def distinct_tags(tag_lists: Iterable[Iterable[str]]) -> list[str]:
    return sorted({t.strip().lower() for tags in tag_lists for t in tags if t and t.strip()})
