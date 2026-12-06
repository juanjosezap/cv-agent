import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from cv_agent.agent import AgentEvent, run_agent, summarize, to_lc_messages
from cv_agent.cv import Cv
from cv_agent.deps import Deps
from cv_agent.models import FitReport, Story
from cv_agent.notify import RecordingNotifier
from cv_agent.store.memory import InMemoryStore

SEED = Path(__file__).parent.parent / "seed" / "sample_cv.json"


class ToolFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class StreamingFake(ToolFake):
    """Streams each scripted message as a chunk, even when its content is empty (tool-call turns)."""

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        msg = next(self.messages)
        if msg.tool_calls:
            chunk = AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {"name": tc["name"], "args": json.dumps(tc["args"]), "id": tc["id"], "index": 0}
                    for tc in msg.tool_calls
                ],
            )
            yield ChatGenerationChunk(message=chunk)
        else:
            for word in msg.content.split(" "):
                yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))


class StubFit:
    def assess(self, job_description: str) -> FitReport:
        return FitReport(items=[])


def _deps(model) -> Deps:
    cv = Cv.model_validate(json.loads(SEED.read_text()))
    store = InMemoryStore(
        role_details=[],
        stories=[Story(id="s1", title="The outage", body="Fixed it.", tags=["incident"])],
        facts=[],
        boundaries=[],
    )
    return Deps(
        settings=SimpleNamespace(booking_url="https://cal.example.com/alex"),
        cv=cv,
        store=store,
        notifier=RecordingNotifier(),
        fit=StubFit(),
        chat_model=model,
    )


async def test_run_agent_streams_tokens_and_tool_events():
    call = AIMessage(content="", tool_calls=[{"name": "find_stories", "args": {"topics": ["incident"]}, "id": "c1"}])
    model = StreamingFake(messages=iter([call, AIMessage(content="Here is a story")]))
    events = [e async for e in run_agent(_deps(model), "s1", [{"role": "user", "content": "tell me a story"}], [])]
    assert AgentEvent("tool", "find_stories") in events
    assert "".join(e.data for e in events if e.kind == "token") .strip() == "Here is a story"


def test_summarize_returns_model_text():
    model = ToolFake(messages=iter([AIMessage(content="Sam from Acme is hiring a backend dev. High interest.")]))
    out = summarize(model, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], [])
    assert out == "Sam from Acme is hiring a backend dev. High interest."


@pytest.mark.parametrize(
    "bad",
    [{"role": "system", "content": "x"}, {"role": "usr", "content": "x"}, {"content": "x"}, {"role": "user"}],
)
def test_invalid_messages_rejected(bad):
    with pytest.raises(ValueError):
        to_lc_messages([bad])
    with pytest.raises(ValueError):
        summarize(ToolFake(messages=iter([AIMessage(content="x")])), [bad], [])
