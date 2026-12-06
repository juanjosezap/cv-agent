"""In-memory mirror of seed/seed.sql (fictional persona "Alex Rivera")."""

from cv_agent.models import Boundary, ProfileFact, RoleDetail, Story
from cv_agent.store.memory import InMemoryStore


def seeded_store() -> InMemoryStore:
    return InMemoryStore(
        role_details=[
            RoleDetail(
                role_id="acme-data",
                title="Streaming platform migration",
                body="Led the move from nightly batch jobs to a streaming pipeline on Kafka. Cut end-to-end data latency from 24 hours to under 5 minutes and owned the on-call rotation for the platform.",
            ),
            RoleDetail(
                role_id="acme-data",
                title="Data quality framework",
                body="Introduced schema contracts and automated data checks between producer and consumer teams, reducing downstream incidents by roughly half.",
            ),
            RoleDetail(
                role_id="globex-backend",
                title="Public billing API",
                body="Designed and shipped a versioned REST API for billing, with idempotent writes and a documented deprecation policy.",
            ),
            RoleDetail(
                role_id="initech-intern",
                title="Internal reporting tool",
                body="Built a small reporting dashboard used by the support team during a three-month internship.",
            ),
        ],
        stories=[
            Story(
                id="story-outage",
                title="Recovering from a pipeline outage",
                body="A schema change upstream silently broke ingestion for six hours. Alex wrote the incident timeline, backfilled the missing data and added a contract check that blocks incompatible changes.",
                tags=["incident", "data", "ownership"],
            ),
            Story(
                id="story-k8s-partial",
                title="Partial fit: Kubernetes",
                body="Alex has not run Kubernetes clusters in production. In a side project Alex deployed a small service to a managed cluster and wrote the manifests and Helm chart, and used Docker and ECS daily at work. Closest experience, not a full match.",
                tags=["kubernetes", "devops", "containers"],
            ),
            Story(
                id="story-mentoring",
                title="Mentoring a junior engineer",
                body="Paired weekly with a new hire for six months, moving them from small fixes to owning a service.",
                tags=["mentoring", "leadership"],
            ),
        ],
        facts=[
            ProfileFact(id="fact-location", topic="Location", tags=["location", "remote"], body="Based in Springfield and comfortable working remotely across time zones.", shareable=True),
            ProfileFact(id="fact-languages", topic="Languages", tags=["languages", "communication"], body="English (native) and Spanish (professional).", shareable=True),
            ProfileFact(id="fact-stack", topic="Preferred stack", tags=["stack", "python", "sql"], body="Python, SQL, Kafka and PostgreSQL are the daily tools.", shareable=True),
            ProfileFact(id="fact-kid", topic="Kid's name", tags=["family"], body="Pip", shareable=False),
        ],
        boundaries=[
            Boundary(
                topic="salary",
                keywords=["salary", "compensation", "pay"],
                redirect="Compensation is best discussed directly. Please book a call with Alex.",
            ),
        ],
    )
