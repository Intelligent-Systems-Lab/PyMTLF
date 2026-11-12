"""The training operations an FL Server sends to its participants, and their experiment records."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from urllib.parse import unquote, urlsplit

from py_mtlf.clients.go import Reply, TransportError
from py_mtlf.clients.model_training import ModelTrainingClient
from py_mtlf.core.experiment_recording import ExperimentRecorder, TrainingOperation
from py_mtlf.core.fl.participant import Participant
from py_mtlf.wire.ml_model_training import NwdafMLModelTrainSubscPatch

logger = logging.getLogger(__name__)


class TrainingOperations:
    def __init__(self, training: ModelTrainingClient, recorder: ExperimentRecorder | None) -> None:
        self._training = training
        self._recorder = recorder

    def create(self, ml_correlation_id: str, participant: Participant, wire: dict) -> Reply:
        return self._send(
            ml_correlation_id,
            participant,
            "CREATE",
            lambda: self._training.subscribe(participant.target.target.api_root, wire),
            wire,
        )

    def patch(
        self, ml_correlation_id: str, participant: Participant, patch: NwdafMLModelTrainSubscPatch
    ) -> Reply:
        return self._send(
            ml_correlation_id,
            participant,
            "PATCH",
            lambda: self._training.modify(participant.resource_location, patch),
            patch.model_dump(by_alias=True, exclude_none=True, mode="json"),
        )

    def delete(self, ml_correlation_id: str, participant: Participant) -> str:
        """DELETE once; a failure is logged, not retried (design section 3.5). Returns it."""
        try:
            response = self._send(
                ml_correlation_id,
                participant,
                "DELETE",
                lambda: self._training.unsubscribe(participant.resource_location),
            )
        except TransportError as error:
            reason = str(error)
        else:
            if response.status_code in {200, 204, 404}:
                logger.info(
                    "FL participant resource deleted process_id=%s nf=%s location=%s status=%s",
                    ml_correlation_id,
                    participant.nf_instance_id,
                    participant.resource_location,
                    response.status_code,
                )
                return ""
            reason = f"cleanup returned {response.status_code}"
        logger.warning(
            "FL participant cleanup failed process_id=%s nf=%s error=%s",
            ml_correlation_id,
            participant.nf_instance_id,
            reason,
        )
        return f"participant {participant.nf_instance_id} cleanup failed: {reason}"

    def _send(
        self,
        ml_correlation_id: str,
        participant: Participant,
        operation: str,
        perform: Callable[[], Reply],
        message: dict | None = None,
    ) -> Reply:
        recorder = self._recorder
        started_at = datetime.now(UTC)
        try:
            response = perform()
        except Exception as error:
            if recorder is not None:
                recorder.record_training_operation(
                    ml_correlation_id=ml_correlation_id,
                    operation=TrainingOperation(
                        operation=operation,
                        direction="SENT",
                        started_at=started_at,
                        outcome="FAILED",
                        target_nf_instance_id=participant.nf_instance_id,
                        subscription_id=participant.subscription_id or None,
                        message=message,
                        cause=str(error),
                    ),
                )
            raise
        if recorder is not None:
            location = response.location if operation == "CREATE" else participant.resource_location
            subscription_id = _subscription_id(location)
            ok = _succeeded(operation, response, subscription_id)
            recorder.record_training_operation(
                ml_correlation_id=ml_correlation_id,
                operation=TrainingOperation(
                    operation=operation,
                    direction="SENT",
                    started_at=started_at,
                    outcome=_outcome(ok, response.status_code),
                    target_nf_instance_id=participant.nf_instance_id,
                    subscription_id=subscription_id if ok or operation != "CREATE" else None,
                    message=message,
                    cause=None if ok else response.problem_cause,
                ),
            )
        return response


def _subscription_id(location: str) -> str | None:
    return unquote(urlsplit(location).path.rsplit("/", 1)[-1]) if location else None


def _succeeded(operation: str, response: Reply, subscription_id: str | None) -> bool:
    if operation == "CREATE":
        return response.status_code == 201 and bool(subscription_id)
    accepted = {200, 204, 404} if operation == "DELETE" else {200, 204}
    return response.status_code in accepted


def _outcome(ok: bool, status_code: int) -> str:
    if ok:
        return "SUCCESS"
    return "REJECTED" if 400 <= status_code < 500 else "FAILED"
