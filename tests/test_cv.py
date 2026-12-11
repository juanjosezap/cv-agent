import json
from pathlib import Path

import httpx
import pytest
import respx

from cv_agent.cv import Cv, CvUnavailable, load_cv, cv_to_prompt_text

SAMPLE = "seed/sample_cv.json"
IDS = ["acme-data", "globex-backend", "initech-intern"]


def test_load_cv_from_file():
    assert load_cv(SAMPLE).role_ids() == IDS


@respx.mock
def test_load_cv_from_url():
    data = json.loads(Path(SAMPLE).read_text())
    respx.get("https://site.test/cv.json").mock(return_value=httpx.Response(200, json=data))
    assert load_cv("https://site.test/cv.json").role_ids() == IDS


@respx.mock
def test_load_cv_unreachable_raises():
    respx.get("https://site.test/cv.json").mock(return_value=httpx.Response(500))
    with pytest.raises(CvUnavailable):
        load_cv("https://site.test/cv.json")


def test_load_cv_missing_file_raises():
    with pytest.raises(CvUnavailable):
        load_cv("seed/nope.json")


def test_prompt_text_includes_role_ids():
    cv = load_cv(SAMPLE)
    assert "acme-data" in cv_to_prompt_text(cv)


def test_prompt_text_includes_achievement():
    data = json.loads(Path(SAMPLE).read_text())
    data["experiences"][0]["achievement"] = "Promoted to lead within a year"
    text = cv_to_prompt_text(Cv.model_validate(data))
    assert "Achievement: Promoted to lead within a year" in text


def test_achievement_is_optional():
    assert all(e.achievement is None for e in load_cv(SAMPLE).experiences)


def test_settings_parses_comma_separated_origins(monkeypatch):
    from cv_agent.config import Settings

    for k, v in dict(OPENAI_API_KEY="k", CV_SOURCE="s", OWNER_EMAIL="o@x.y", NOTIFY_FROM="n@x.y",
                     BOOKING_URL="https://b", IP_HASH_SALT="s",
                     ALLOWED_ORIGINS="https://a.test, http://localhost:3000").items():
        monkeypatch.setenv(k, v)
    s = Settings(_env_file=None)
    assert s.allowed_origins == ["https://a.test", "http://localhost:3000"]
    assert s.openai_model == "gpt-5-mini" and s.rate_limit_per_hour == 30
