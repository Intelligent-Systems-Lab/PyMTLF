"""Notifications from an FL Client resource to its parent, sent through the local Go."""

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from py_mtlf.clients.go import Reply, TransportError
from py_mtlf.clients.model_training import ModelTrainingClient
from py_mtlf.clients.retry import Backoff, RetryAbandoned, retry_notify
from py_mtlf.config import NotificationSettings
from py_mtlf.core.experiment_recording import ExperimentRecorder, TrainingOperation

logger = logging.getLogger(__name__)

Status = Literal["SUCCESS", "REJECTED", "FAILED", "ABANDONED"]


@dataclass(frozen=True)
class Delivery:
    notification_uri: str
    payload: dict
    ml_correlation_id: str
    subscription_id: str
    deadline: float  # time.monotonic() after which the parent no longer waits


@dataclass(frozen=True)
class Outcome:
    status: Status
    detail: str = ""
    status_code: int | None = None


class ParentNotifier:
    """Send Nnwdaf_MLModelTraining_Notify and record each attempt's outcome (A-X2).

    A notification is resent after a transport failure or a 5xx while the parent still waits,
    that is, until maxResTime (clients/retry.py).
    """

    def __init__(
        self,
        training: ModelTrainingClient,
        settings: NotificationSettings,
        recorder: ExperimentRecorder | None,
        workers: int,
    ) -> None:
        self._training = training
        self._backoff = Backoff(settings.initial_backoff_seconds, settings.max_backoff_seconds)
        self._recorder = recorder
        self._stop = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fl-notify")

    def close(self) -> None:
        self._stop.set()
        self._executor.shutdown(wait=True, cancel_futures=False)

    def deliver(
        self,
        delivery: Delivery,
        *,
        wanted: Callable[[], bool],
        finished: Callable[[Outcome], None],
        resend: bool = True,
    ) -> None:
        """Send in the background and report the outcome; nothing is sent after close."""

        def run() -> None:
            finished(self.notify(delivery, wanted=wanted, resend=resend))

        if self._stop.is_set():
            return
        try:
            self._executor.submit(run)
        except RuntimeError:
            logger.info(
                "FL Client notification dropped at shutdown subscription_id=%s",
                delivery.subscription_id,
            )

    def notify(
        self,
        delivery: Delivery,
        *,
        wanted: Callable[[], bool],
        resend: bool = True,
    ) -> Outcome:
        """Send now; resend while wanted() holds and the deadline allows."""
        started_at = datetime.now(UTC)

        def send() -> Reply:
            if self._stop.is_set() or not wanted():
                raise RetryAbandoned
            return self._training.notify(delivery.notification_uri, delivery.payload)

        try:
            if resend:
                reply = retry_notify(
                    send,
                    deadline=delivery.deadline,
                    backoff=self._backoff,
                    stop=self._stop,
                    proceed=lambda _failure: wanted(),
                )
            else:
                reply = send()
            outcome = _outcome(reply)
        except RetryAbandoned:
            outcome = Outcome("ABANDONED", "DELIVERY_INTERRUPTED")
        except TransportError as error:
            outcome = Outcome("FAILED", str(error))
        self._record(delivery, started_at, outcome)
        return outcome

    def _record(self, delivery: Delivery, started_at: datetime, outcome: Outcome) -> None:
        if self._recorder is None:
            return
        self._recorder.record_training_operation(
            ml_correlation_id=delivery.ml_correlation_id,
            operation=TrainingOperation(
                operation="NOTIFY",
                direction="SENT",
                started_at=started_at,
                outcome="FAILED" if outcome.status == "ABANDONED" else outcome.status,
                subscription_id=delivery.subscription_id,
                message=delivery.payload,
                cause=outcome.detail or None,
            ),
        )


def deadline_after(seconds: float) -> float:
    return time.monotonic() + seconds


def _outcome(reply: Reply) -> Outcome:
    if reply.status_code == 204:
        return Outcome("SUCCESS", status_code=204)
    detail = f"callback returned {reply.status_code}"
    status: Status = "REJECTED" if reply.status_code < 500 else "FAILED"
    return Outcome(status, detail, reply.status_code)
