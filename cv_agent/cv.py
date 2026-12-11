import json
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field


class CvUnavailable(Exception):
    """The CV could not be loaded or parsed."""


class Profile(BaseModel):
    name: str
    title: str
    location: str
    email: str
    linkedin: str
    about: str


class Experience(BaseModel):
    id: str
    company: str
    role: str
    dates: str
    responsibilities: list[str]
    achievement: str | None = None


class Project(BaseModel):
    title: str
    description: str


class Education(BaseModel):
    title: str
    institution: str
    dates: str


class PersonalProject(BaseModel):
    title: str
    description: str
    link: str | None = None
    stack: list[str] = []


class Cv(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    profile: Profile
    experiences: list[Experience]
    projects: list[Project] = []
    skills: dict[str, list[str]] = {}
    education: list[Education] = []
    personal_projects: list[PersonalProject] = Field(default=[], alias="personalProjects")

    def role_ids(self) -> list[str]:
        return [e.id for e in self.experiences]


def load_cv(source: str) -> Cv:
    try:
        if source.startswith("http"):
            resp = httpx.get(source, timeout=10, follow_redirects=True)
            resp.raise_for_status()
            data = resp.json()
        else:
            data = json.loads(Path(source).read_text(encoding="utf-8"))
        return Cv.model_validate(data)
    except Exception as exc:
        raise CvUnavailable(f"Could not load CV from {source}: {exc}") from exc


def cv_to_prompt_text(cv: Cv) -> str:
    p = cv.profile
    lines = [f"# {p.name} - {p.title}", f"{p.location} | {p.email} | {p.linkedin}", "", p.about, "", "## Experience"]
    for e in cv.experiences:
        lines.append(f"### {e.role} at {e.company} ({e.dates}) [id: {e.id}]")
        lines += [f"- {r}" for r in e.responsibilities]
        if e.achievement:
            lines.append(f"Achievement: {e.achievement}")
    if cv.projects:
        lines += ["", "## Projects"]
        lines += [f"- {x.title}: {x.description}" for x in cv.projects]
    if cv.skills:
        lines += ["", "## Skills"]
        lines += [f"- {k}: {', '.join(v)}" for k, v in cv.skills.items()]
    if cv.education:
        lines += ["", "## Education"]
        lines += [f"- {x.title}, {x.institution} ({x.dates})" for x in cv.education]
    if cv.personal_projects:
        lines += ["", "## Personal projects"]
        for x in cv.personal_projects:
            link = f" <{x.link}>" if x.link else ""
            stack = f" [{', '.join(x.stack)}]" if x.stack else ""
            lines.append(f"- {x.title}: {x.description}{stack}{link}")
    return "\n".join(lines)
