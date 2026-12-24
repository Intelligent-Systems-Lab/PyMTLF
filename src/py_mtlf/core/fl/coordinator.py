"""FLCoordinator: the one top-level main loop, for flat (B) and hierarchical (A) FL alike.

A trigger (a degradation intent or the private API) becomes a request. The coordinator runs one
request at a time: it asks the planner who takes part, starts an FLProcedure, and repeats
planner.wait_ready, select_round, procedure.run_round, planner.on_round_outcome until enough
rounds are accepted. The planner decides the participants (and their edge extension), so the
loop never knows whether a participant is a Client, a Branch or a Leaf of a Branch. It does
not import a planner: app.py injects one per request (unification design 2.5).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol
from uuid import uuid4

from py_mtlf.clients.go import TransportError
from py_mtlf.clients.nrf import DiscoveryError
from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.config import FLServerSettings, OrchestrationSettings
from py_mtlf.core.accuracy_policy import AccuracyPolicy, RetrainIntent, ScopeReference
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.experiment_recording import ExperimentRecorder
from py_mtlf.core.fl.discovery import FLDiscoveryError
from py_mtlf.core.fl.participant import (
    FLProcedureState,
    PreparationError,
    PreparationOutcome,
    RoundOutcome,
    RoundPolicy,
    StartPlan,
    artifact_metadata,
    select_round,
)
from py_mtlf.core.fl.procedure import FLProcedure
from py_mtlf.core.fl.procedure_table import FLProcedureTable
from py_mtlf.core.fl.round_model_adrf import ModelTransport, RoundModelTransports
from py_mtlf.core.fl.workspace import FLWorkspace, FLWorkspaceArtifact
from py_mtlf.core.seed_catalog import CatalogModel, FamilyKey, ModelCatalog
from py_mtlf.core.trainer import LoadedBundle, TrustedBundleLoader

logger = logging.getLogger(__name__)

DEGRADATION = "degradation"
PRIVATE_API = "private_api"

_TERMINAL = frozenset(
    {
        FLProcedureState.COMPLETE,
        FLProcedureState.FAILED,
        FLProcedureState.VALIDATION_REJECTED,
    }
)
_ROUND_STATES = frozenset(
    {
        FLProcedureState.ROUND_DISPATCH,
        FLProcedureState.ROUND_WAITING,
        FLProcedureState.AGGREGATING,
    }
)


class FLFailureCause(StrEnum):
    DISCOVERY_FAILED = "DISCOVERY_FAILED"
    PREPARATION_FAILED = "PREPARATION_FAILED"
    PREPARATION_TIMEOUT = "PREPARATION_TIMEOUT"
    ROUND_FAILED = "ROUND_FAILED"
    SHUTDOWN = "SHUTDOWN"


_FAILURE_DETAIL = {
    FLFailureCause.DISCOVERY_FAILED: "discovery of the participants or the model store failed",
    FLFailureCause.PREPARATION_FAILED: "one or more participants failed to prepare",
    FLFailureCause.PREPARATION_TIMEOUT: "one or more participants did not prepare in time",
    FLFailureCause.ROUND_FAILED: "a training round failed",
    FLFailureCause.SHUTDOWN: "the FL coordinator is shutting down",
}


class RequestConflictError(RuntimeError):
    pass


class ModelFamilyNotFoundError(RuntimeError):
    pass


class CoordinatorUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrainingRequest:
    """What a trigger asks for: a model family to train and, for B, the consumer scopes."""

    request_id: str
    model_family_id: FamilyKey
    trigger_source: str
    required_cutover_scope_keys: tuple[str, ...] = ()
    triggering_scope_key: str | None = None
    scopes: tuple[ScopeReference, ...] = ()


@dataclass(frozen=True)
class FLRequestSnapshot:
    """A-X1: the status the private API reports for a request."""

    request_id: str
    plan_id: str
    model_family_id: FamilyKey
    state: FLProcedureState
    topology: str
    trigger_source: str
    current_round: int | None
    completed_rounds: int
    candidate_digest: str
    failure_cause: str
    failure_detail: str


class ParticipantPlanner(Protocol):
    """Who takes part: the first participants, the ACTIVE ones each round, and their repair."""

    def start(self, ml_correlation_id: str, model: CatalogModel) -> StartPlan: ...

    def on_prepared(
        self, procedure: FLProcedure, outcomes: tuple[PreparationOutcome, ...]
    ) -> None: ...

    def policy(self) -> RoundPolicy: ...

    def wait_ready(self) -> None: ...

    def pool(self) -> dict[str, int]: ...

    def on_round_outcome(
        self,
        round_indicator: int,
        outcome: RoundOutcome,
        *,
        recorded_at: datetime,
        repair: bool,
    ) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class Conclusion:
    """How a request ended after its rounds, and the model it published (B)."""

    state: FLProcedureState
    published_model_id: int | None = None


@dataclass(frozen=True)
class ClosedLoopHooks:
    """B's closed loop around the rounds: the retrain policy and what follows the last round.

    conclude validates the candidate and publishes it, reporting its progress states and the
    id of the published model as soon as it exists (a consumer may adopt it from then on);
    mark_scope_adopted tells whether a consumer scope's adoption completed the cutover.
    """

    policy: AccuracyPolicy
    conclude: Callable[
        [
            TrainingRequest,
            FLProcedure,
            CatalogModel,
            ArtifactMetadata,
            Callable[[FLProcedureState, int | None], None],
        ],
        Conclusion,
    ]
    mark_scope_adopted: Callable[[FamilyKey, int, str], bool]


@dataclass(frozen=True)
class CoordinatorParts:
    nwdaf_context: NwdafContextClient
    catalog: ModelCatalog
    workspace: FLWorkspace
    procedures: FLProcedureTable
    transports: RoundModelTransports
    planners: Callable[[TrainingRequest], ParticipantPlanner]
    recorder: ExperimentRecorder | None = None


@dataclass
class _Record:
    request: TrainingRequest
    ml_correlation_id: str
    state: FLProcedureState = FLProcedureState.ACCEPTED
    current_round: int | None = None
    completed_rounds: int = 0
    candidate_digest: str = ""
    failure_cause: str = ""
    failure_detail: str = ""
    base_artifact_key: str = ""
    published_model_id: int | None = None
    workspace_plan: str | None = None
    workspace_retained: bool = False
    retrain_released: bool = False
    terminal_deadline: float | None = None
    procedure: FLProcedure | None = None
    planner: ParticipantPlanner | None = None
    future: Future | None = field(default=None, repr=False)


class FLCoordinator:
    def __init__(
        self,
        *,
        orchestration: OrchestrationSettings,
        server_settings: FLServerSettings,
        parts: CoordinatorParts,
        closed_loop: ClosedLoopHooks | None,
        terminal_status_ttl_seconds: int,
    ) -> None:
        if terminal_status_ttl_seconds <= 0:
            raise ValueError("terminal_status_ttl_seconds must be positive")
        self._orchestration = orchestration
        self._settings = server_settings
        self._parts = parts
        self._closed_loop = closed_loop
        self._terminal_status_ttl_seconds = terminal_status_ttl_seconds
        self._loader = TrustedBundleLoader()
        self._condition = threading.Condition(threading.RLock())
        self._records: dict[str, _Record] = {}
        self._active_request_id: str | None = None
        self._failure_latched = False
        self._closing = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fl-coordinator")

    # Triggers

    def submit_manual(self, *, request_id: str, model_family_id: FamilyKey) -> FLRequestSnapshot:
        """The private API trigger; a repeated requestId returns the request it named."""
        with self._condition:
            self._prune_locked()
            existing = self._records.get(request_id)
            if existing is not None:
                if existing.request.model_family_id != model_family_id:
                    raise RequestConflictError(
                        "request_id is already bound to a different model family"
                    )
                return self._snapshot(existing)
            if self._closing:
                raise CoordinatorUnavailableError("FL coordinator is closing")
            if self._active_request_id is not None:
                raise RequestConflictError("another top-level training request is active")
            if self._parts.catalog.current(model_family_id) is None:
                raise ModelFamilyNotFoundError(f"model family {model_family_id} was not found")
            return self._snapshot(
                self._start_locked(TrainingRequest(request_id, model_family_id, PRIVATE_API))
            )

    def accept_policy_intents(self) -> None:
        """The degradation trigger: the first intent starts a request, the rest are released."""
        loop = self._closed_loop
        if loop is None:
            return
        with self._condition:
            self._prune_locked()
            if self._closing:
                return
            if self._active_request_id is not None:
                loop.policy.discard_intents()
                logger.info("Discarded degradation intent while FL training is active")
                return
            if self._failure_latched:
                loop.policy.discard_intents()
                logger.warning("Ignored degradation intent due to FL failure latch")
                return
            for index, intent in enumerate(loop.policy.take_intents()):
                if index > 0:
                    loop.policy.complete_retrain(intent.family_key)
                    continue
                try:
                    self._start_locked(self._request_from_intent(intent))
                except Exception:
                    loop.policy.complete_retrain(intent.family_key)
                    self._failure_latched = True
                    logger.exception(
                        "Failed to accept degradation intent family=%s", intent.family_key
                    )

    def _request_from_intent(self, intent: RetrainIntent) -> TrainingRequest:
        if self._parts.catalog.current(intent.family_key) is None:
            raise ModelFamilyNotFoundError(f"model family {intent.family_key} was not found")
        return TrainingRequest(
            request_id=str(uuid4()),
            model_family_id=intent.family_key,
            trigger_source=DEGRADATION,
            required_cutover_scope_keys=intent.active_scope_keys,
            triggering_scope_key=intent.triggering_scope_key,
            scopes=intent.active_scopes,
        )

    def _start_locked(self, request: TrainingRequest) -> _Record:
        record = _Record(request=request, ml_correlation_id=str(uuid4()))
        try:
            record.future = self._executor.submit(self._run, record)
        except RuntimeError as error:
            raise CoordinatorUnavailableError("FL coordinator executor is unavailable") from error
        self._records[request.request_id] = record
        self._active_request_id = request.request_id
        logger.info(
            "Accepted FL request request_id=%s plan_id=%s family=%s trigger=%s",
            request.request_id,
            record.ml_correlation_id,
            request.model_family_id,
            request.trigger_source,
        )
        return record

    # Status

    def get(self, request_id: str) -> FLRequestSnapshot | None:
        with self._condition:
            self._prune_locked()
            record = self._records.get(request_id)
            return self._snapshot(record) if record is not None else None

    def _snapshot(self, record: _Record) -> FLRequestSnapshot:
        return FLRequestSnapshot(
            request_id=record.request.request_id,
            plan_id=record.ml_correlation_id,
            model_family_id=record.request.model_family_id,
            state=record.state,
            topology=self._orchestration.topology,
            trigger_source=record.request.trigger_source,
            current_round=record.current_round,
            completed_rounds=record.completed_rounds,
            candidate_digest=record.candidate_digest,
            failure_cause=record.failure_cause,
            failure_detail=record.failure_detail,
        )

    # The main loop

    def _run(self, record: _Record) -> None:
        request = record.request
        try:
            self._wait_trigger_delay(request)
            self._set_state(record, FLProcedureState.PREPARING)
            model = self._model_to_train(request)
            record.base_artifact_key = model.artifact.key
            logger.info(
                "Federated process started process_id=%s scopes=%s",
                record.ml_correlation_id,
                [scope.scope_key for scope in request.scopes],
            )
            recorder = self._parts.recorder
            if recorder is not None:
                recorder.start_procedure(record.ml_correlation_id)
            self._record_initial_model(record, model)
            procedure, planner = self._prepare(record, model)
            last, last_round = self._train(record, procedure, planner, model)
            conclusion = self._conclude(record, procedure, model, last, last_round)
            procedure.close()
            self._succeed(record, conclusion)
        except Exception as error:
            logger.exception("Federated process failed process_id=%s", record.ml_correlation_id)
            self._fail(record, error)
        finally:
            self._finish(record)

    def _wait_trigger_delay(self, request: TrainingRequest) -> None:
        """Hold an accepted degradation in ACCEPTED for the configured time, or until close."""
        delay = self._orchestration.trigger_delay_seconds
        if delay and request.trigger_source == DEGRADATION:
            with self._condition:
                self._condition.wait_for(lambda: self._closing, timeout=delay)

    def _model_to_train(self, request: TrainingRequest) -> CatalogModel:
        model = self._parts.catalog.current(request.model_family_id)
        if model is None:
            raise RuntimeError("FL base model is no longer current")
        if not model.descriptor.model_interoperability:
            raise RuntimeError("FL base model has no model interoperability identifier")
        return model

    def _prepare(
        self, record: _Record, model: CatalogModel
    ) -> tuple[FLProcedure, ParticipantPlanner]:
        planner = self._parts.planners(record.request)
        with self._condition:
            record.planner = planner
        transport = self._select_transport()
        plan = planner.start(record.ml_correlation_id, model)
        record.workspace_plan = plan.spec.owner_plan_id
        procedure = self._parts.procedures.start(plan.spec, transport=transport)
        with self._condition:
            record.procedure = procedure
        procedure.add_participants(plan.targets)
        planner.on_prepared(procedure, procedure.collect_preparation())
        logger.info(
            "Federated preparation complete process_id=%s participants=%s",
            record.ml_correlation_id,
            sorted(planner.pool()),
        )
        current = self._parts.catalog.current(record.request.model_family_id)
        if current is None or current.artifact.key != record.base_artifact_key:
            raise RuntimeError("FL base model changed while participants were preparing")
        return procedure, planner

    def _select_transport(self) -> ModelTransport:
        try:
            return self._parts.transports.select()
        except (DiscoveryError, TransportError) as error:
            raise FLDiscoveryError(f"ADRF discovery failed: {error}") from error

    def _train(
        self,
        record: _Record,
        procedure: FLProcedure,
        planner: ParticipantPlanner,
        model: CatalogModel,
    ) -> tuple[FLWorkspaceArtifact, int]:
        """Run rounds until enough are accepted; return the last global model and its round.

        roundInd grows with every round, accepted or not (A-T1).
        """
        source = self._loader.load(model.artifact)
        aggregate: FLWorkspaceArtifact | None = None
        accepted_round = -1
        round_indicator = 0
        while record.completed_rounds < self._settings.round_count:
            outcome = self._round(record, procedure, planner, source, round_indicator)
            if outcome.accepted:
                if outcome.aggregate is None:
                    raise RuntimeError("accepted round has no aggregate")
                aggregate, accepted_round = outcome.aggregate, round_indicator
                source = self._loader.load(artifact_metadata(aggregate))
                self._accept_round(record, round_indicator, aggregate, source)
            round_indicator += 1
        if aggregate is None:
            raise RuntimeError("training finished without an accepted round")
        return aggregate, accepted_round

    def _round(
        self,
        record: _Record,
        procedure: FLProcedure,
        planner: ParticipantPlanner,
        source: LoadedBundle,
        round_indicator: int,
    ) -> RoundOutcome:
        planner.wait_ready()
        policy = planner.policy()
        selected = select_round(planner.pool(), policy)
        self._set_round_state(record, FLProcedureState.ROUND_DISPATCH, round_indicator)
        round_input = self._parts.workspace.publish_round_input(
            process_id=record.ml_correlation_id,
            server_nf_instance_id=self._parts.nwdaf_context.get().nf_instance_id,
            round_indicator=round_indicator,
            base=source,
            epochs=self._settings.client_training.epochs,
            owner_plan_id=record.workspace_plan,
        )
        outcome = procedure.run_round(
            round_indicator=round_indicator,
            round_input=artifact_metadata(round_input),
            selected=selected,
            policy=policy,
            observer=lambda state, current=round_indicator: self._observe(record, current, state),
        )
        recorded_at = datetime.now(UTC)
        if self._parts.recorder is not None:
            self._parts.recorder.record_root_round_outcome(
                ml_correlation_id=record.ml_correlation_id,
                round_indicator=round_indicator,
                accepted=outcome.accepted,
                selected_nf_instance_ids=outcome.selected,
                successful_nf_instance_ids=outcome.successful,
                failed_nf_instance_ids=outcome.failed,
                recorded_at=recorded_at,
            )
        self._check_open()
        completed = record.completed_rounds + int(outcome.accepted)
        planner.on_round_outcome(
            round_indicator,
            outcome,
            recorded_at=recorded_at,
            repair=completed < self._settings.round_count,
        )
        logger.info(
            "FL round outcome process_id=%s round=%s accepted=%s selected=%s successful=%s "
            "failed=%s",
            record.ml_correlation_id,
            round_indicator,
            outcome.accepted,
            ",".join(outcome.selected),
            ",".join(outcome.successful),
            ",".join(outcome.failed),
        )
        return outcome

    def _accept_round(
        self,
        record: _Record,
        round_indicator: int,
        aggregate: FLWorkspaceArtifact,
        bundle: LoadedBundle,
    ) -> None:
        recorder = self._parts.recorder
        if recorder is not None and recorder.validation_enabled:
            recorder.record_model_evaluation(
                ml_correlation_id=record.ml_correlation_id,
                evaluation_stage="ROOT_GLOBAL",
                round_indicator=round_indicator,
                model=bundle.model,
                manifest=bundle.manifest,
            )
        with self._condition:
            self._check_open()
            record.completed_rounds += 1
            record.candidate_digest = aggregate.digest
        logger.info(
            "Federated round aggregated process_id=%s round=%s artifact=%s",
            record.ml_correlation_id,
            round_indicator,
            aggregate.url,
        )

    def _record_initial_model(self, record: _Record, model: CatalogModel) -> None:
        recorder = self._parts.recorder
        if recorder is not None and recorder.validation_enabled:
            base = self._loader.load(model.artifact)
            recorder.record_model_evaluation(
                ml_correlation_id=record.ml_correlation_id,
                evaluation_stage="ROOT_INITIAL",
                model=base.model,
                manifest=base.manifest,
            )

    # The end of a request

    def _conclude(
        self,
        record: _Record,
        procedure: FLProcedure,
        model: CatalogModel,
        last: FLWorkspaceArtifact,
        last_round: int,
    ) -> Conclusion:
        """B validates and publishes the candidate (B-S9, B-S10); A saves the final model."""
        if self._closed_loop is not None:
            return self._closed_loop.conclude(
                record.request,
                procedure,
                model,
                artifact_metadata(last),
                lambda state, published: self._progress(record, state, published),
            )
        if self._parts.recorder is not None:
            self._parts.recorder.save_final_model(
                ml_correlation_id=record.ml_correlation_id,
                round_indicator=last_round,
                artifact_path=last.path,
                artifact_digest=last.digest,
            )
        return Conclusion(FLProcedureState.COMPLETE)

    def _succeed(self, record: _Record, conclusion: Conclusion) -> None:
        self._check_open()
        with self._condition:
            record.published_model_id = conclusion.published_model_id
            record.workspace_retained = record.workspace_plan is not None
            # The last consumer scope may have adopted the model while the Clients were deleted.
            if record.state is not FLProcedureState.COMPLETE:
                self._enter_state_locked(record, conclusion.state)
            state = record.state
        logger.info(
            "Federated process finished process_id=%s state=%s", record.ml_correlation_id, state
        )

    def _fail(self, record: _Record, error: Exception) -> None:
        cause = self._failure_cause(record, error)
        procedure, planner = record.procedure, record.planner
        if procedure is not None:
            procedure.cancel(str(error))
        if planner is not None:
            planner.close()
        with self._condition:
            record.failure_cause = cause.value
            record.failure_detail = _FAILURE_DETAIL[cause]
            self._failure_latched = True
            self._enter_state_locked(record, FLProcedureState.FAILED)

    def _failure_cause(self, record: _Record, error: Exception) -> FLFailureCause:
        if self._closing or isinstance(error, CoordinatorUnavailableError):
            return FLFailureCause.SHUTDOWN
        if isinstance(error, FLDiscoveryError):
            return FLFailureCause.DISCOVERY_FAILED
        if isinstance(error, PreparationError):
            return (
                FLFailureCause.PREPARATION_TIMEOUT
                if error.timed_out
                else FLFailureCause.PREPARATION_FAILED
            )
        if record.state is FLProcedureState.PREPARING:
            return FLFailureCause.PREPARATION_FAILED
        return FLFailureCause.ROUND_FAILED

    def _finish(self, record: _Record) -> None:
        planner = record.planner
        if planner is not None:
            planner.close()
        if record.state is FLProcedureState.FAILED:
            self._release_workspace(record)
        if record.state is not FLProcedureState.CUTOVER_PENDING:
            self._release_retrain(record.request.model_family_id, record)

    def cutover_adopted(self, family_key: FamilyKey, model_id: int, scope_key: str) -> bool:
        """A consumer scope adopted the published model; the last one completes the request."""
        loop = self._closed_loop
        if loop is None or not loop.mark_scope_adopted(family_key, model_id, scope_key):
            return False
        with self._condition:
            record = next(
                (
                    item
                    for item in self._records.values()
                    if item.published_model_id == model_id
                    and item.request.model_family_id == family_key
                ),
                None,
            )
            if record is not None:
                self._enter_state_locked(record, FLProcedureState.COMPLETE)
        self._release_retrain(family_key, record)
        logger.info("Federated model cutover complete model_id=%s family=%s", model_id, family_key)
        return True

    # State

    def _set_state(self, record: _Record, state: FLProcedureState) -> None:
        self._progress(record, state, None)

    def _progress(
        self, record: _Record, state: FLProcedureState, published_model_id: int | None
    ) -> None:
        with self._condition:
            self._check_open()
            record.state = state
            if published_model_id is not None:
                record.published_model_id = published_model_id
            self._condition.notify_all()

    def _release_retrain(self, family_key: FamilyKey, record: _Record | None) -> None:
        """Give the family's retrain back to the policy, once per request."""
        loop = self._closed_loop
        with self._condition:
            if record is not None:
                if record.retrain_released:
                    return
                record.retrain_released = True
        if loop is not None:
            loop.policy.complete_retrain(family_key)

    def _set_round_state(
        self, record: _Record, state: FLProcedureState, round_indicator: int
    ) -> None:
        with self._condition:
            self._check_open()
            record.current_round = round_indicator
            record.state = state
            self._condition.notify_all()

    def _observe(
        self, record: _Record, round_indicator: int, state: FLProcedureState
    ) -> None:
        if state in _ROUND_STATES:
            self._set_round_state(record, state, round_indicator)

    def _enter_state_locked(self, record: _Record, state: FLProcedureState) -> None:
        record.state = state
        if state in _TERMINAL:
            record.terminal_deadline = time.monotonic() + self._terminal_status_ttl_seconds
            if self._active_request_id == record.request.request_id:
                self._active_request_id = None
        self._condition.notify_all()

    def _check_open(self) -> None:
        if self._closing:
            raise CoordinatorUnavailableError("FL coordinator is closing")

    def _prune_locked(self) -> None:
        now = time.monotonic()
        expired = [
            record
            for record in self._records.values()
            if record.terminal_deadline is not None and record.terminal_deadline <= now
        ]
        for record in expired:
            del self._records[record.request.request_id]
            self._release_workspace(record)

    def _release_workspace(self, record: _Record) -> None:
        """The workspace a hierarchical request owns goes with the request's status."""
        plan, record.workspace_plan = record.workspace_plan, None
        if plan is None:
            return
        try:
            self._parts.workspace.release_plan(plan)
        except RuntimeError:
            logger.exception("Failed to release the FL workspace plan_id=%s", plan)

    def close(self) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()
            active = (
                self._records.get(self._active_request_id) if self._active_request_id else None
            )
        if active is not None and active.procedure is not None:
            active.procedure.cancel("FL coordinator is closing")
        self._executor.shutdown(wait=True, cancel_futures=False)
        with self._condition:
            retained = [record for record in self._records.values() if record.workspace_retained]
        for record in retained:
            self._release_workspace(record)
