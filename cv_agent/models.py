from typing import Literal

from pydantic import BaseModel


class RoleDetail(BaseModel):
    role_id: str
    title: str
    body: str


class Story(BaseModel):
    id: str
    title: str
    body: str
    tags: list[str]


class ProfileFact(BaseModel):
    id: str
    topic: str
    tags: list[str]
    body: str
    shareable: bool


class Boundary(BaseModel):
    topic: str
    keywords: list[str]
    redirect: str


class Visitor(BaseModel):
    session_id: str
    name: str | None = None
    company: str | None = None
    hiring_role: str | None = None
    contact: str | None = None
    summary: str | None = None
    booking_offered: bool = False
    notified_contact: bool = False
    notified_booking: bool = False


class FitItem(BaseModel):
    requirement: str
    status: Literal["match", "partial", "gap"]
    evidence: str
    closest_experience: str | None = None
    story_ids: list[str] = []


class FitReport(BaseModel):
    items: list[FitItem]
