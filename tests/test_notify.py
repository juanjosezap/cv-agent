import httpx
import respx

from cv_agent.notify import RecordingNotifier, ResendNotifier


@respx.mock
def test_resend_posts_email():
    route = respx.post("https://api.resend.com/emails").mock(return_value=httpx.Response(200, json={"id": "x"}))
    ResendNotifier("key", "from@x.com", "to@x.com").send("Subj", "Body")
    assert route.called
    req = route.calls[0].request
    assert req.headers["authorization"] == "Bearer key"
    import json

    data = json.loads(req.content)
    assert data["to"] == ["to@x.com"] or data["to"] == "to@x.com"
    assert data["subject"] == "Subj"
    assert data["text"] == "Body"


@respx.mock
def test_resend_failure_is_swallowed(caplog):
    respx.post("https://api.resend.com/emails").mock(return_value=httpx.Response(500))
    ResendNotifier("key", "from@x.com", "to@x.com").send("S", "B")
    assert any(r.name == "cv_agent.notify" for r in caplog.records)


@respx.mock
def test_resend_network_error_is_swallowed():
    respx.post("https://api.resend.com/emails").mock(side_effect=httpx.ConnectError("boom"))
    ResendNotifier("key", "from@x.com", "to@x.com").send("S", "B")


def test_recording_notifier():
    n = RecordingNotifier()
    n.send("a", "b")
    assert n.sent == [("a", "b")]
