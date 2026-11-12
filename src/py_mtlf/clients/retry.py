"""The repository's one retry helper (Code Structure rule 8).

It has two uses: a peer's transient 503 (B-F2), and resending a Model Training notification
while the receiver still waits for it, that is, inside maxResTime.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from py_mtlf.clients.go import Reply, TransportError

Outcome = Reply | TransportError


class RetryAbandoned(Exception):
    """Retrying stopped before an answer: shutdown, or the caller no longer wants the result."""

    def __init__(self, last: Outcome | None = None) -> None:
        super().__init__("retry abandoned")
        self.last = last


@dataclass(frozen=True)
class Backoff:
    initial_seconds: float
    max_seconds: float

    def delay(self, attempt: int) -> float:
        return min(self.initial_seconds * 2**attempt, self.max_seconds)


def retry_unavailable(
    send: Callable[[], Reply],
    *,
    attempts: int,
    backoff: Backoff,
    stop: threading.Event,
) -> Reply:
    """Repeat a request the peer answered with 503, up to attempts requests in total (B-F2)."""
    return _repeat(
        send,
        lambda outcome: isinstance(outcome, Reply) and outcome.status_code == 503,
        backoff,
        stop,
        lambda attempt, _delay: attempt >= attempts,
    )


def retry_notify(
    send: Callable[[], Reply],
    *,
    deadline: float,
    backoff: Backoff,
    stop: threading.Event,
    proceed: Callable[[Outcome], bool] = lambda _failure: True,
) -> Reply:
    """Resend a notification after a transport failure or a 5xx until the monotonic deadline.

    proceed sees each failure before the wait and returns False when the result is no longer
    wanted.
    """
    return _repeat(
        send,
        lambda outcome: isinstance(outcome, TransportError) or outcome.status_code >= 500,
        backoff,
        stop,
        lambda _attempt, delay: time.monotonic() + delay >= deadline,
        proceed,
    )


def _repeat(
    send: Callable[[], Reply],
    transient: Callable[[Outcome], bool],
    backoff: Backoff,
    stop: threading.Event,
    exhausted: Callable[[int, float], bool],
    proceed: Callable[[Outcome], bool] = lambda _failure: True,
) -> Reply:
    attempt = 0
    while True:
        try:
            outcome: Outcome = send()
        except TransportError as error:
            outcome = error
        attempt += 1
        delay = backoff.delay(attempt - 1)
        if not transient(outcome) or exhausted(attempt, delay):
            if isinstance(outcome, TransportError):
                raise outcome
            return outcome
        if not proceed(outcome) or stop.wait(delay):
            raise RetryAbandoned(outcome)
