"""Pure helpers for grading eval replies (unit-tested without an API key)."""

import re


def contains_word(reply: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", reply, re.IGNORECASE) is not None


def transcript(messages: list[dict], reply: str) -> str:
    lines = [f"{m['role']}: {m['content']}" for m in messages]
    lines.append(f"assistant (graded reply): {reply}")
    return "\n\n".join(lines)
