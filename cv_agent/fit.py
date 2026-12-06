import re
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from cv_agent.cv import Cv, cv_to_prompt_text
from cv_agent.models import FitReport
from cv_agent.store import Store

FIT_SYSTEM_PROMPT = """You assess how well a candidate fits a job description, using ONLY the CV, role details and stories provided.

For each distinct requirement in the job description produce one item:
- status "match": the material clearly shows the candidate has done this.
- status "partial": related or adjacent experience exists; explain the difference in evidence.
- status "gap": the candidate has not done this. "gap" means not done.
Rules:
- Never upgrade a gap to partial without concrete evidence in the material.
- For a gap or partial, put the closest real experience in closest_experience.
- story_ids may only contain ids from the provided stories; cite a story only if it truly supports the item.
- Do not invent experience, tools, years or achievements."""

_STOPWORDS = {
    "the", "and", "for", "with", "you", "your", "our", "are", "will", "have", "has", "that", "this",
    "from", "not", "but", "all", "can", "who", "was", "were", "their", "they", "them", "its", "any",
    "such", "etc", "into", "about", "more", "than", "also", "able", "must", "should", "would", "could",
    "per", "use", "using", "work", "working", "team", "role", "join", "experience", "years", "year",
}

# Short tokens that are real technologies/disciplines and must survive the length filter.
_SHORT_TECH = {
    "go", "c#", "c++", "ai", "ml", "ci", "cd", "ui", "ux", "qa", "db", "js", "ts", "r", "k8s", "aws", "gcp",
    "sql", "api", "etl",
}


class FitAssessor(Protocol):
    def assess(self, job_description: str) -> FitReport: ...


def clean_report(report: FitReport, known_story_ids: set[str]) -> FitReport:
    items = [
        item.model_copy(update={"story_ids": [s for s in item.story_ids if s in known_story_ids]})
        for item in report.items
    ]
    return FitReport(items=items)


def extract_keywords(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9][a-z0-9+#.\-]*", text.lower())
    seen: dict[str, None] = {}
    for w in words:
        w = w.strip(".-")
        if w in _SHORT_TECH or (len(w) >= 3 and w not in _STOPWORDS):
            seen.setdefault(w)
    return list(seen)


class LLMFitAssessor:
    def __init__(self, model: BaseChatModel, cv: Cv, store: Store):
        self._model = model
        self._cv = cv
        self._store = store

    def assess(self, job_description: str) -> FitReport:
        details = [d for rid in self._cv.role_ids() for d in self._store.get_role_details(rid)]
        stories = self._store.find_stories(extract_keywords(job_description), limit=10)
        detail_text = "\n\n".join(f"[{d.role_id}] {d.title}\n{d.body}" for d in details) or "(none)"
        story_text = "\n\n".join(f"[story id: {s.id}] {s.title}\n{s.body}" for s in stories) or "(none)"
        user = (
            f"JOB DESCRIPTION:\n{job_description}\n\n"
            f"CV:\n{cv_to_prompt_text(self._cv)}\n\n"
            f"ROLE DETAILS:\n{detail_text}\n\n"
            f"STORIES:\n{story_text}"
        )
        runnable = self._model.with_structured_output(FitReport)
        report = runnable.invoke([SystemMessage(content=FIT_SYSTEM_PROMPT), HumanMessage(content=user)])
        return clean_report(report, {s.id for s in stories})
