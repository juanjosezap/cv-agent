import logging
from typing import Protocol

import httpx

logger = logging.getLogger("cv_agent.notify")


class Notifier(Protocol):
    def send(self, subject: str, body: str) -> None: ...


class ResendNotifier:
    def __init__(self, api_key: str, from_addr: str, to_addr: str):
        self._api_key = api_key
        self._from = from_addr
        self._to = to_addr

    def send(self, subject: str, body: str) -> None:
        try:
            resp = httpx.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"from": self._from, "to": [self._to], "subject": subject, "text": body},
                timeout=10.0,
            )
            resp.raise_for_status()
        except Exception as e:  # a failed email must never break the chat
            logger.warning("Failed to send notification email: %s", e)


class RecordingNotifier:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def send(self, subject: str, body: str) -> None:
        self.sent.append((subject, body))
