import threading
import time

import pytest

from py_mtlf.clients.go import Reply, TransportError
from py_mtlf.clients.retry import Backoff, RetryAbandoned, retry_notify, retry_unavailable

NO_WAIT = Backoff(0, 0)


def answers(*outcomes):
    """A send function that returns or raises the given outcomes in order."""
    remaining = list(outcomes)
    sent = []

    def send() -> Reply:
        outcome = remaining.pop(0)
        sent.append(outcome)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return send, sent


def test_unavailable_peer_is_retried_until_it_answers():
    send, sent = answers(Reply(503), Reply(503), Reply(201))

    reply = retry_unavailable(send, attempts=3, backoff=NO_WAIT, stop=threading.Event())

    assert reply.status_code == 201
    assert len(sent) == 3


def test_unavailable_retry_stops_after_the_configured_attempts():
    send, sent = answers(Reply(503), Reply(503), Reply(201))

    reply = retry_unavailable(send, attempts=2, backoff=NO_WAIT, stop=threading.Event())

    assert reply.status_code == 503
    assert len(sent) == 2


@pytest.mark.parametrize("outcome", [Reply(500), Reply(502, source="GO"), TransportError("down")])
def test_only_503_is_retried_as_unavailable(outcome):
    send, sent = answers(outcome, Reply(201))

    if isinstance(outcome, TransportError):
        with pytest.raises(TransportError):
            retry_unavailable(send, attempts=3, backoff=NO_WAIT, stop=threading.Event())
    else:
        reply = retry_unavailable(send, attempts=3, backoff=NO_WAIT, stop=threading.Event())
        assert reply is outcome
    assert len(sent) == 1


def test_notification_is_resent_after_transport_failure_and_5xx():
    send, sent = answers(TransportError("down"), Reply(502, source="GO"), Reply(204))

    reply = retry_notify(
        send, deadline=time.monotonic() + 5, backoff=NO_WAIT, stop=threading.Event()
    )

    assert reply.status_code == 204
    assert len(sent) == 3


def test_notification_rejection_is_not_resent():
    send, sent = answers(Reply(404), Reply(204))

    reply = retry_notify(
        send, deadline=time.monotonic() + 5, backoff=NO_WAIT, stop=threading.Event()
    )

    assert reply.status_code == 404
    assert len(sent) == 1


def test_notification_resending_ends_at_the_deadline():
    sent = []

    def send() -> Reply:
        sent.append(time.monotonic())
        raise TransportError("down")

    started = time.monotonic()
    with pytest.raises(TransportError):
        retry_notify(
            send,
            deadline=started + 0.2,
            backoff=Backoff(0.05, 0.05),
            stop=threading.Event(),
        )

    assert sent[-1] < started + 0.2
    assert len(sent) >= 2


def test_resending_is_abandoned_on_shutdown_or_when_no_longer_wanted():
    stop = threading.Event()
    stop.set()
    send, _ = answers(Reply(503))
    with pytest.raises(RetryAbandoned) as stopped:
        retry_notify(send, deadline=time.monotonic() + 5, backoff=NO_WAIT, stop=stop)
    assert stopped.value.last.status_code == 503

    send, sent = answers(Reply(503), Reply(204))
    with pytest.raises(RetryAbandoned):
        retry_notify(
            send,
            deadline=time.monotonic() + 5,
            backoff=NO_WAIT,
            stop=threading.Event(),
            proceed=lambda _failure: False,
        )
    assert len(sent) == 1
