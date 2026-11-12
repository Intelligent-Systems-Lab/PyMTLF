from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from uuid import uuid4

from py_mtlf.config import OrchestrationSettings
from py_mtlf.core.accuracy_policy import AccuracyPolicy, RetrainIntent
from py_mtlf.core.fl_orchestration import (
    FlatExecutionRequest,
    FlatParticipantScope,
    MonitorParticipantSelection,
    TopLevelCoordinatorUnavailableError,
    TopLevelModelFamilyNotFoundError,
    TopLevelRequestConflictError,
)
from py_mtlf.core.fl_server import (
    FLProcess,
    FLServerAdmissionClosedError,
    FLServerEngine,
    FLServerProcessConflictError,
    FLServerState,
)
from py_mtlf.core.seed_catalog import ModelCatalog

logger = logging.getLogger(__name__)


_TERMINAL_STATES = {
    FLServerState.CANDIDATE_READY,
    FLServerState.VALIDATION_REJECTED,
    FLServerState.COMPLETE,
    FLServerState.FAILED,
}


@dataclass
class _FlatRequestRecord:
    request_id: str
    process: FLProcess
    generation: int
    terminal_at: float | None = None


class FlatFLCoordinator:
    def __init__(
        self,
        *,
        orchestration: OrchestrationSettings,
        server: FLServerEngine,
        policy: AccuracyPolicy,
        catalog: ModelCatalog,
        terminal_status_ttl_seconds: int,
        clock=time.monotonic,
    ) -> None:
        if orchestration.mode != "flat":
            raise ValueError("Flat coordinator requires flat orchestration")
        if terminal_status_ttl_seconds <= 0:
            raise ValueError("terminal_status_ttl_seconds must be positive")
        self._server = server
        self._policy = policy
        self._catalog = catalog
        self._terminal_status_ttl_seconds = terminal_status_ttl_seconds
        self._clock = clock
        self._lock = threading.RLock()
        self._records: dict[str, _FlatRequestRecord] = {}
        self._active_request_id: str | None = None
        self._generation = 0
        self._failure_latched = False
        self._closing = False

    def accept_policy_intents(self) -> None:
        with self._lock:
            self._refresh_locked()
            if self._closing:
                return
            if self._active_request_id is not None:
                self._policy.discard_intents()
                logger.info("Discarded degradation intent while flat training is active")
                return
            if self._failure_latched:
                self._policy.discard_intents()
                logger.warning("Ignored degradation intent due to flat failure latch")
                return
            intents = self._policy.take_intents()
            for index, intent in enumerate(intents):
                if index > 0:
                    self._policy.complete_retrain(intent.family_key)
                    continue
                try:
                    execution = self._execution_from_intent(intent)
                    self._start_locked(str(uuid4()), execution)
                except Exception:
                    self._policy.complete_retrain(intent.family_key)
                    self._failure_latched = True
                    logger.exception(
                        "Failed to accept flat degradation intent family=%s",
                        intent.family_key,
                    )

    def close(self) -> None:
        with self._lock:
            self._closing = True

    def abort_generation(self, reason: str) -> None:
        del reason
        with self._lock:
            self._generation += 1
            self._records.clear()
            self._active_request_id = None
            self._failure_latched = False

    def _start_locked(
        self,
        request_id: str,
        execution: FlatExecutionRequest,
    ) -> _FlatRequestRecord:
        try:
            process = self._server.start_flat(execution)
        except FLServerProcessConflictError as error:
            raise TopLevelRequestConflictError(str(error)) from error
        except FLServerAdmissionClosedError as error:
            raise TopLevelCoordinatorUnavailableError(str(error)) from error
        record = _FlatRequestRecord(
            request_id=request_id,
            process=process,
            generation=self._generation,
        )
        self._records[request_id] = record
        self._active_request_id = request_id
        return record

    def _execution_from_intent(self, intent: RetrainIntent) -> FlatExecutionRequest:
        if self._catalog.current(intent.family_key) is None:
            raise TopLevelModelFamilyNotFoundError(
                f"model family {intent.family_key} was not found"
            )
        selection = MonitorParticipantSelection(
            participants=tuple(
                FlatParticipantScope.from_monitor_scope(scope) for scope in intent.active_scopes
            )
        )
        return FlatExecutionRequest(
            model_family_id=intent.family_key,
            participant_selection=selection,
            required_cutover_scope_keys=intent.active_scope_keys,
            triggering_scope_key=intent.triggering_scope_key,
        )

    def _refresh_locked(self) -> None:
        now = self._clock()
        for record in self._records.values():
            if record.generation != self._generation:
                continue
            if record.process.state in _TERMINAL_STATES and record.terminal_at is None:
                record.terminal_at = now
                if self._active_request_id == record.request_id:
                    self._active_request_id = None
                if record.process.state is FLServerState.FAILED:
                    self._failure_latched = True
        expired = [
            request_id
            for request_id, record in self._records.items()
            if record.terminal_at is not None
            and now - record.terminal_at >= self._terminal_status_ttl_seconds
        ]
        for request_id in expired:
            self._records.pop(request_id, None)
