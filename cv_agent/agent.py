from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from cv_agent.deps import Deps
from cv_agent.prompt import build_system_prompt
from cv_agent.tools import build_tools


@dataclass(frozen=True)
class AgentEvent:
    kind: Literal["token", "tool"]
    data: str


def _validate(m: dict) -> tuple[str, str]:
    role = m.get("role") if isinstance(m, dict) else None
    content = m.get("content") if isinstance(m, dict) else None
    if role not in ("user", "assistant"):
        raise ValueError(f"invalid message role: {role!r}")
    if not isinstance(content, str):
        raise ValueError("message content must be a string")
    return role, content


def to_lc_messages(messages: list[dict]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for m in messages:
        role, content = _validate(m)
        out.append(HumanMessage(content=content) if role == "user" else AIMessage(content=content))
    return out


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")


async def run_agent(deps: Deps, session_id: str, messages: list[dict], callbacks: list) -> AsyncIterator[AgentEvent]:
    tools = build_tools(
        cv=deps.cv,
        store=deps.store,
        notifier=deps.notifier,
        fit=deps.fit,
        settings=deps.settings,
        session_id=session_id,
    )
    prompt = build_system_prompt(deps.cv, deps.store.list_boundaries())
    agent = create_agent(model=deps.chat_model, tools=tools, system_prompt=prompt)
    model_node: str | None = None
    async for chunk, meta in agent.astream(
        {"messages": to_lc_messages(messages)},
        stream_mode="messages",
        config={"callbacks": callbacks},
    ):
        if isinstance(chunk, ToolMessage):
            yield AgentEvent("tool", chunk.name or "")
        elif isinstance(chunk, AIMessageChunk):
            # The model node is the one that emits AI chunks; discover it rather than hardcode it.
            node = meta.get("langgraph_node")
            if model_node is None:
                model_node = node
            if node != model_node or chunk.tool_call_chunks or chunk.tool_calls:
                continue
            text = _text(chunk.content)
            if text:
                yield AgentEvent("token", text)


def summarize(model: BaseChatModel, messages: list[dict], callbacks: list) -> str:
    transcript = "\n".join(f"{r}: {c}" for r, c in map(_validate, messages))
    result = model.invoke(
        [
            SystemMessage(
                content=(
                    "Summarize this conversation between a website visitor and a CV assistant in 2-3 sentences. "
                    "Focus on who the visitor is, what role they are hiring for, and their level of interest."
                )
            ),
            HumanMessage(content=transcript),
        ],
        config={"callbacks": callbacks},
    )
    return _text(result.content).strip()
