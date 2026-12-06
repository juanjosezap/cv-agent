from cv_agent.cv import Cv
from cv_agent.fit import LLMFitAssessor, clean_report, extract_keywords
from cv_agent.models import FitItem, FitReport, RoleDetail, Story
from cv_agent.store.memory import InMemoryStore


def test_clean_report_drops_hallucinated_story_ids():
    report = FitReport(
        items=[FitItem(requirement="k8s", status="partial", evidence="e", story_ids=["real-1", "made-up"])]
    )
    out = clean_report(report, {"real-1"})
    assert out.items[0].story_ids == ["real-1"]


class FakeModel:
    def __init__(self):
        self.prompts = []

    def with_structured_output(self, schema):
        assert schema is FitReport

        outer = self

        class Runnable:
            def invoke(self, messages):
                outer.prompts.append(messages)
                return FitReport(
                    items=[FitItem(requirement="Kubernetes", status="gap", evidence="none", story_ids=["s1", "ghost"])]
                )

        return Runnable()


def test_llm_fit_assessor_applies_clean_report():
    cv = Cv.model_validate(
        {
            "profile": {"name": "A", "title": "T", "location": "L", "email": "e", "linkedin": "l", "about": "a"},
            "experiences": [
                {"id": "r1", "company": "C", "role": "R", "dates": "d", "responsibilities": ["x"]}
            ],
        }
    )
    store = InMemoryStore(
        role_details=[RoleDetail(role_id="r1", title="t", body="detail-body")],
        stories=[Story(id="s1", title="S", body="b", tags=["kubernetes"])],
    )
    model = FakeModel()
    report = LLMFitAssessor(model, cv, store).assess("We need Kubernetes experience")
    assert report.items[0].story_ids == ["s1"]
    assert len(model.prompts) == 1
    assert "detail-body" in str(model.prompts[0])


def test_extract_keywords_keeps_short_tech_tokens():
    kws = extract_keywords("Go, C#, C++, AI/ML, CI/CD, UI/UX, QA, DB, JS/TS, R, k8s, AWS, GCP, SQL, API, ETL.")
    for t in ("go", "c#", "c++", "ai", "ml", "ci", "cd", "ui", "ux", "qa", "db", "js", "ts", "r", "k8s",
              "aws", "gcp", "sql", "api", "etl"):
        assert t in kws, t


def test_extract_keywords_still_drops_short_noise():
    kws = extract_keywords("We are a team of builders in the US to do it")
    assert "we" not in kws and "of" not in kws and "to" not in kws and "builders" in kws
