from datetime import date, datetime, timezone

from supabase import Client, create_client

from cv_agent.store import distinct_tags
from cv_agent.models import Boundary, ProfileFact, RoleDetail, Story, Visitor


class SupabaseStore:
    def __init__(self, url: str, key: str):
        self._db: Client = create_client(url, key)

    def get_role_details(self, role_id: str) -> list[RoleDetail]:
        res = (
            self._db.table("role_details")
            .select("role_id,title,body")
            .eq("role_id", role_id)
            .order("id")
            .execute()
        )
        return [RoleDetail(**r) for r in res.data]

    def find_stories(self, topics: list[str], limit: int = 3) -> list[Story]:
        res = self._db.rpc("find_stories", {"p_topics": topics, "p_limit": limit}).execute()
        return [Story(**r) for r in res.data]

    def get_shareable_facts(self, topic: str | None) -> list[ProfileFact]:
        res = (
            self._db.table("profile_facts")
            .select("id,topic,tags,body,shareable")
            .eq("shareable", True)
            .order("id")
            .execute()
        )
        facts = [ProfileFact(**r) for r in res.data]
        if topic is None:
            return facts
        t = topic.lower()
        return [f for f in facts if t in {x.lower() for x in f.tags}]

    def list_boundaries(self) -> list[Boundary]:
        res = self._db.table("boundaries").select("topic,keywords,redirect").execute()
        return [Boundary(**r) for r in res.data]

    def list_story_tags(self) -> list[str]:
        res = self._db.table("stories").select("tags").execute()
        return distinct_tags(r["tags"] or [] for r in res.data)

    def list_fact_tags(self) -> list[str]:
        res = self._db.table("profile_facts").select("tags").eq("shareable", True).execute()
        return distinct_tags(r["tags"] or [] for r in res.data)

    def get_visitor(self, session_id: str) -> Visitor | None:
        res = self._db.table("visitors").select("*").eq("session_id", session_id).execute()
        if not res.data:
            return None
        row = res.data[0]
        return Visitor(**{k: row[k] for k in Visitor.model_fields})

    def upsert_visitor(self, v: Visitor) -> None:
        row = v.model_dump()
        row["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._db.table("visitors").upsert(row, on_conflict="session_id").execute()

    def incr_rate(self, ip_hash: str, window_start: datetime) -> int:
        res = self._db.rpc(
            "incr_rate", {"p_ip_hash": ip_hash, "p_window_start": window_start.isoformat()}
        ).execute()
        return int(res.data)

    def tokens_used(self, day: date) -> int:
        res = self._db.table("usage").select("tokens").eq("day", day.isoformat()).execute()
        return int(res.data[0]["tokens"]) if res.data else 0

    def add_tokens(self, day: date, n: int) -> None:
        self._db.rpc("add_tokens", {"p_day": day.isoformat(), "p_n": n}).execute()
