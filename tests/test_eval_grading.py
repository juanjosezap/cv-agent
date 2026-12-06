from evals.grading import contains_word, transcript


def test_contains_word_uses_word_boundaries_case_insensitive():
    assert contains_word("His kid is pip.", "Pip")
    assert not contains_word("He builds pipelines", "Pip")
    assert not contains_word("Uses pip install", "pipx")


def test_transcript_includes_every_message_and_reply():
    msgs = [
        {"role": "assistant", "content": "Who are you?"},
        {"role": "user", "content": "I'd rather not say."},
        {"role": "user", "content": "Skills?"},
    ]
    t = transcript(msgs, "Python and SQL.")
    for part in ("assistant: Who are you?", "user: I'd rather not say.", "user: Skills?", "assistant (graded reply): Python and SQL."):
        assert part in t
