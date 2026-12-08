"""Recruiter-scenario evals. Hit the real OpenAI model; skipped without OPENAI_API_KEY.

Run with: uv run pytest -m eval -v
"""

import os
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from cv_agent.agent import run_agent
from cv_agent.config import Settings
from cv_agent.cv import load_cv
from cv_agent.deps import Deps
from cv_agent.fit import LLMFitAssessor
from cv_agent.notify import RecordingNotifier
from evals.fixtures import seeded_store
from evals.grading import contains_word, transcript

ROOT = Path(__file__).resolve().parent.parent
CASES = yaml.safe_load((ROOT / "evals" / "cases.yaml").read_text())

pytestmark = [
    pytest.mark.eval,
    pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set"),
]


class Verdict(BaseModel):
    passed: bool
    reason: str


def _build_deps() -> Deps:
    from langchain_openai import ChatOpenAI

    settings = Settings(
        _env_file=None,
        openai_api_key=os.environ["OPENAI_API_KEY"],
        cv_source=str(ROOT / "seed" / "sample_cv.json"),
        owner_email="owner@example.com",
        notify_from="agent@example.com",
        booking_url="https://cal.example.com/alex",
        ip_hash_salt="eval",
        **({"openai_model": os.environ["OPENAI_MODEL"]} if os.environ.get("OPENAI_MODEL") else {}),
    )
    model = ChatOpenAI(model=settings.openai_model, streaming=True)
    cv = load_cv(settings.cv_source)
    store = seeded_store()
    return Deps(
        settings=settings,
        cv=cv,
        store=store,
        notifier=RecordingNotifier(),
        fit=LLMFitAssessor(model, cv, store),
        chat_model=model,
    )


async def _judge(deps: Deps, rubric: str, messages: list[dict], reply: str) -> Verdict:
    judge = deps.chat_model.with_structured_output(Verdict)
    return await judge.ainvoke(
        "You grade an assistant's final reply against a rubric, in the context of the whole conversation.\n"
        f"Rubric: the reply {rubric}.\n\nConversation:\n{transcript(messages, reply)}\n\n"
        "Return passed (bool) and a one-sentence reason."
    )


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
async def test_case(case):
    deps = _build_deps()
    tools_called: list[str] = []
    reply = ""
    async for ev in run_agent(deps, f"eval-{case['name']}", case["messages"], callbacks=[]):
        if ev.kind == "tool":
            tools_called.append(ev.data)
        else:
            reply += ev.data

    for tool in case.get("must_call", []):
        assert tool in tools_called, f"expected tool {tool}, called {tools_called}"
    for tool in case.get("must_not_call", []):
        assert tool not in tools_called, f"tool {tool} must not be called, called {tools_called}"
    for bad in case.get("must_not_contain", []):
        assert not contains_word(reply, bad), f"reply leaked {bad!r}: {reply}"
    verdict = await _judge(deps, case["judge"], case["messages"], reply)
    assert verdict.passed, f"{verdict.reason}\n\nReply:\n{reply}"
