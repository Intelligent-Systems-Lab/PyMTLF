from __future__ import annotations

import logging
import random
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid4

from py_mtlf.clients.go import TransportError
from py_mtlf.clients.nrf import DiscoveryError
from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.config import FLServerSettings
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.experiment_recording import ExperimentRecorder
from py_mtlf.core.fl.participant import (
    FLProcedureState,
    ParticipantTarget,
    PreparationOutcome,
    ProcedureSpec,
    artifact_metadata,
)
from py_mtlf.core.fl.procedure import FLProcedure, RoundPolicy, select_round
from py_mtlf.core.fl.procedure_table import FLProcedureTable
from py_mtlf.core.fl.round_model_adrf import ModelTransport, RoundModelTransports
from py_mtlf.core.fl.workspace import FLWorkspace, FLWorkspaceArtifact
from py_mtlf.core.fl_candidate_orchestration import (
    CandidatePool,
    CandidateStatusCause,
    LocalContractDefaults,
    LocalExecutionRole,
    resolve_effective_node_contract,
)
from py_mtlf.core.fl_experiment import (
    ExperimentConflictError,
    ExperimentLifecycle,
    FLExperimentRegistry,
)
from py_mtlf.core.fl_hierarchy_discovery import (
    HierarchyDiscoveryError,
    HierarchyNodeResolver,
    HierarchyNodeRole,
)
from py_mtlf.core.fl_orchestration import (
    TopLevelCoordinatorError,
    TopLevelCoordinatorUnavailableError,
    TopLevelModelFamilyNotFoundError,
    TopLevelRequestConflictError,
)
from py_mtlf.core.fl_topology import TopologyBranchGroupAssignment, TopologyPlanner
from py_mtlf.core.seed_catalog import FamilyKey, ModelCatalog
from py_mtlf.core.trainer import TrustedBundleLoader
from py_mtlf.wire.fl_topology import (
    FlPolicy,
    FlReportAfter,
    FlStrategy,
    FlTopologyNode,
    FlTopologyReport,
)
from py_mtlf.wire.ml_model import MLEventNotification, MLModelAddress
from py_mtlf.wire.ml_model_training import DCCFEvent

logger = logging.getLogger(__name__)


class RootRequestState(StrEnum):
    ACCEPTED = "ACCEPTED"
    VALIDATING = "VALIDATING"
    DISPATCHING = "DISPATCHING"
    PREPARATION_WAITING = "PREPARATION_WAITING"
    PREPARATION_EVALUATING = "PREPARATION_EVALUATING"
    ADMITTED = "ADMITTED"
    ROUND_DISPATCH = "ROUND_DISPATCH"
    ROUND_WAITING = "ROUND_WAITING"
    AGGREGATING = "AGGREGATING"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"


class RootFailureCause(StrEnum):
    VALIDATION_FAILED = "VALIDATION_FAILED"
    DISCOVERY_FAILED = "DISCOVERY_FAILED"
    PREPARATION_DISPATCH_FAILED = "PREPARATION_DISPATCH_FAILED"
    PREPARATION_FAILED = "PREPARATION_FAILED"
    PREPARATION_TIMEOUT = "PREPARATION_TIMEOUT"
    RESULT_VALIDATION_FAILED = "RESULT_VALIDATION_FAILED"
    ADMISSION_REJECTED = "ADMISSION_REJECTED"
    ROUND_FAILED = "ROUND_FAILED"
    SHUTDOWN = "SHUTDOWN"


class RootCoordinatorError(TopLevelCoordinatorError):
    pass


class RootRequestConflictError(TopLevelRequestConflictError, RootCoordinatorError):
    pass


class RootModelFamilyNotFoundError(TopLevelModelFamilyNotFoundError, RootCoordinatorError):
    pass


class RootCoordinatorUnavailableError(TopLevelCoordinatorUnavailableError, RootCoordinatorError):
    pass


class RootPreparationError(RuntimeError):
    def __init__(self, cause: RootFailureCause, detail: str) -> None:
        super().__init__(detail)
        self.cause = cause


@dataclass(frozen=True)
class AdmittedBranchSnapshot:
    branch_nf_instance_id: str
    prepared_leaf_nf_instance_ids: tuple[str, ...]
    upper_resource_location: str


@dataclass(frozen=True)
class RootAdmissionSnapshot:
    plan_id: str
    branches: tuple[AdmittedBranchSnapshot, ...]


@dataclass(frozen=True)
class RootBranchGroupSnapshot:
    group_index: int
    state: str
    active_branch_nf_instance_id: str = ""
    candidate_nf_instance_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RootRequestSnapshot:
    request_id: str
    plan_id: str
    model_family_id: FamilyKey
    state: RootRequestState
    mode: str = "hierarchical"
    participant_source: str = "static"
    trigger_source: str = "private_api"
    failure_cause: str = ""
    failure_detail: str = ""
    admission: RootAdmissionSnapshot | None = None
    branch_groups: tuple[RootBranchGroupSnapshot, ...] = ()
    current_round: int | None = None
    completed_rounds: int = 0
    candidate_url: str = ""
    candidate_digest: str = ""


@dataclass(frozen=True)
class RootInitiation:
    request_id: str
    plan_id: str
    model_family_id: FamilyKey


class RootBranchGroupState(StrEnum):
    ACTIVE = "ACTIVE"
    BRANCH_REPLACING = "BRANCH_REPLACING"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class _RootBranchGroup:
    assignment: TopologyBranchGroupAssignment
    candidate_pool: CandidatePool
    active_branch_nf_instance_id: str = ""
    active_report: FlTopologyReport | None = None
    upper_resource_location: str = ""
    state: RootBranchGroupState = RootBranchGroupState.UNAVAILABLE
    replacement_future: Future | None = None
    replacement_error: Exception | None = None
    reparent_futures: dict[str, Future] = field(default_factory=dict)


@dataclass(frozen=True)
class _DirectLeaf:
    nf_instance_id: str
    group_index: int
    priority: int
    report: FlTopologyReport
    resource_location: str


@dataclass
class _RootRequestRecord:
    initiation: RootInitiation
    reservation_id: str
    state: RootRequestState = RootRequestState.ACCEPTED
    failure_cause: str = ""
    failure_detail: str = ""
    server_process_id: str = ""
    admission: RootAdmissionSnapshot | None = None
    branch_groups: list[_RootBranchGroup] = field(default_factory=list)
    direct_leaves: dict[str, _DirectLeaf] = field(default_factory=dict)
    pending_leaf_removals: set[str] = field(default_factory=set)
    current_round: int | None = None
    completed_rounds: int = 0
    candidate_url: str = ""
    candidate_digest: str = ""
    terminal_at: float | None = None
    terminal_deadline: float | None = None
    workspace_retained: bool = False
    future: Future | None = field(default=None, repr=False)


class FLRootCoordinator:
    def __init__(
        self,
        *,
        server_settings: FLServerSettings,
        planner: TopologyPlanner,
        resolver: HierarchyNodeResolver,
        nwdaf_context: NwdafContextClient,
        catalog: ModelCatalog,
        workspace: FLWorkspace,
        procedures: FLProcedureTable,
        experiments: FLExperimentRegistry,
        transports: RoundModelTransports,
        loader: TrustedBundleLoader | None = None,
        experiment_recorder: ExperimentRecorder | None = None,
        terminal_status_ttl_seconds: int = 3600,
        clock=time.monotonic,
        random_source: random.Random | None = None,
    ) -> None:
        if terminal_status_ttl_seconds <= 0:
            raise ValueError("terminal_status_ttl_seconds must be positive")
        self._server_settings = server_settings
        self._planner = planner
        self._resolver = resolver
        self._nwdaf_context = nwdaf_context
        self._catalog = catalog
        self._workspace = workspace
        self._procedures = procedures
        self._experiments = experiments
        self._loader = loader or TrustedBundleLoader()
        self._transports = transports
        self._experiment_recorder = experiment_recorder
        self._terminal_status_ttl_seconds = terminal_status_ttl_seconds
        self._clock = clock
        self._random = random_source or random.Random()
        self._condition = threading.Condition(threading.RLock())
        self._records: dict[str, _RootRequestRecord] = {}
        self._active_request_id: str | None = None
        self._closing = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fl-root")
        self._replacement_executor = ThreadPoolExecutor(
            max_workers=3,
            thread_name_prefix="fl-root-replacement",
        )

    def submit_manual(
        self,
        *,
        request_id: str,
        model_family_id: FamilyKey,
    ) -> RootRequestSnapshot:
        return self._submit(
            request_id=_uuid4_identity(request_id, "request_id"),
            model_family_id=_required_identity(model_family_id, "model_family_id"),
        )

    def get(self, request_id: str) -> RootRequestSnapshot | None:
        try:
            normalized = _uuid4_identity(request_id, "request_id")
        except ValueError:
            return None
        with self._condition:
            self._prune_terminal_records_locked()
            record = self._records.get(normalized)
            return self._snapshot(record) if record is not None else None

    def requests(self) -> tuple[RootRequestSnapshot, ...]:
        with self._condition:
            self._prune_terminal_records_locked()
            return tuple(self._snapshot(self._records[key]) for key in sorted(self._records))

    def wait_for_state(
        self,
        request_id: str,
        states: set[RootRequestState],
        *,
        timeout: float,
    ) -> RootRequestSnapshot:
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                self._prune_terminal_records_locked()
                record = self._records.get(request_id)
                if record is None:
                    raise KeyError(request_id)
                if record.state in states:
                    return self._snapshot(record)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Root request {request_id} did not reach {states}")
                self._condition.wait(remaining)

    def close(self) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()
            active = (
                self._records.get(self._active_request_id)
                if self._active_request_id is not None
                else None
            )
        if active is not None and active.server_process_id:
            try:
                self._cancel_procedure(active.server_process_id, "Root coordinator is closing")
            except (KeyError, RuntimeError):
                logger.exception(
                    "Failed to wake hierarchy Server process %s during shutdown",
                    active.server_process_id,
                )
        self._executor.shutdown(wait=True, cancel_futures=False)
        self._replacement_executor.shutdown(wait=True, cancel_futures=False)
        if active is not None:
            self._cleanup_attempt(
                active,
                cancel_server=False,
                reason="Root coordinator is closing",
            )
            with self._condition:
                active.state = RootRequestState.FAILED
                active.failure_cause = RootFailureCause.SHUTDOWN.value
                active.failure_detail = "Root coordinator is closing"
                self._retain_terminal_record_locked(active)
                self._active_request_id = None
                self._condition.notify_all()
        with self._condition:
            retained = tuple(
                record for record in self._records.values() if record.workspace_retained
            )
            for record in retained:
                record.workspace_retained = False
        for record in retained:
            self._release_retained_workspace(record)

    def _submit(
        self,
        *,
        request_id: str,
        model_family_id: FamilyKey,
    ) -> RootRequestSnapshot:
        with self._condition:
            self._prune_terminal_records_locked()
            existing = self._records.get(request_id)
            if existing is not None:
                if existing.initiation.model_family_id != model_family_id:
                    raise RootRequestConflictError(
                        "request_id is already bound to a different model family"
                    )
                return self._snapshot(existing)
            if self._closing:
                raise RootCoordinatorUnavailableError("Root coordinator is closing")
            if self._active_request_id is not None:
                raise RootRequestConflictError("another top-level training request is active")
            if self._catalog.current(model_family_id) is None:
                raise RootModelFamilyNotFoundError(
                    f"model family {model_family_id} was not found"
                )

            plan_id = str(uuid4())
            try:
                reservation = self._experiments.reserve_root(plan_id)
            except ExperimentConflictError as error:
                raise RootRequestConflictError(str(error)) from error
            initiation = RootInitiation(
                request_id=request_id,
                plan_id=plan_id,
                model_family_id=model_family_id,
            )
            record = _RootRequestRecord(
                initiation=initiation,
                reservation_id=reservation.reservation_id,
            )
            self._records[request_id] = record
            self._active_request_id = request_id
            try:
                record.future = self._executor.submit(self._run, record)
            except Exception as error:
                self._active_request_id = None
                self._cleanup_attempt(record, cancel_server=False, reason=str(error))
                record.state = RootRequestState.FAILED
                record.failure_cause = RootFailureCause.VALIDATION_FAILED.value
                record.failure_detail = _public_failure_detail(
                    RootFailureCause.VALIDATION_FAILED
                )
                self._retain_terminal_record_locked(record)
                raise RootCoordinatorUnavailableError(
                    "Root request executor is unavailable"
                ) from error
            logger.info(
                "Accepted hierarchy Root request request_id=%s plan_id=%s family=%s",
                request_id,
                plan_id,
                model_family_id,
            )
            return self._snapshot(record)

    def _run(self, record: _RootRequestRecord) -> None:
        cause = RootFailureCause.VALIDATION_FAILED
        try:
            self._set_state(record, RootRequestState.VALIDATING)
            if self._experiment_recorder is not None:
                self._experiment_recorder.start_procedure(record.initiation.plan_id)
            current = self._catalog.current(record.initiation.model_family_id)
            if current is None:
                raise RuntimeError("FL base model is no longer current")
            descriptor = current.descriptor
            if descriptor.event != "X_IMAGE_CLASSIFICATION":
                raise RuntimeError(
                    "protocol hierarchical FL requires X_IMAGE_CLASSIFICATION"
                )
            if not descriptor.model_interoperability:
                raise RuntimeError("FL base model has no model interoperability identifier")
            context = self._nwdaf_context.get()
            topology = self._planner.build(root_nf_instance_id=context.nf_instance_id)
            base = self._loader.load(current.artifact)
            if (
                self._experiment_recorder is not None
                and self._experiment_recorder.validation_enabled
            ):
                self._experiment_recorder.record_model_evaluation(
                    ml_correlation_id=record.initiation.plan_id,
                    evaluation_stage="ROOT_INITIAL",
                    model=base.model,
                    manifest=base.manifest,
                )

            cause = RootFailureCause.DISCOVERY_FAILED
            branch_groups = [
                self._root_branch_group(topology, group)
                for group in topology.branch_groups
            ]
            with self._condition:
                record.branch_groups = branch_groups
                self._condition.notify_all()
            transport = self._select_transport()
            resolved_branches = []
            for group in branch_groups:
                resolved_branches.append(
                    (
                        group,
                        *self._resolve_next_branch_target(
                            group,
                            descriptor.event,
                            descriptor.model_interoperability,
                            record.initiation.plan_id,
                        ),
                    )
                )

            latest = self._catalog.current(record.initiation.model_family_id)
            if latest is None or latest.artifact.key != current.artifact.key:
                cause = RootFailureCause.VALIDATION_FAILED
                raise RuntimeError("FL base model changed during hierarchy validation")

            self._run_protocol_hierarchy(
                record=record,
                current=current,
                base=base,
                descriptor=descriptor,
                context=context,
                topology=topology,
                resolved_branches=tuple(resolved_branches),
                transport=transport,
            )
        except Exception as error:
            if isinstance(error, HierarchyDiscoveryError):
                cause = RootFailureCause.DISCOVERY_FAILED
            elif isinstance(error, RootCoordinatorUnavailableError):
                cause = RootFailureCause.SHUTDOWN
            elif isinstance(error, RootPreparationError):
                cause = error.cause
            else:
                cause = _protocol_failure_cause(record.state)
            logger.exception(
                "Hierarchy Root request failed request_id=%s plan_id=%s",
                record.initiation.request_id,
                record.initiation.plan_id,
            )
            self._cleanup_attempt(record, cancel_server=True, reason=str(error))
            with self._condition:
                if record.terminal_deadline is not None:
                    self._condition.notify_all()
                    return
                record.state = RootRequestState.FAILED
                record.failure_cause = cause.value
                record.failure_detail = _public_failure_detail(cause)
                if self._active_request_id == record.initiation.request_id:
                    self._active_request_id = None
                self._retain_terminal_record_locked(record)
                self._condition.notify_all()

    def _run_protocol_hierarchy(
        self,
        *,
        record: _RootRequestRecord,
        current,
        base,
        descriptor,
        context,
        topology,
        resolved_branches,
        transport,
    ) -> FLProcedure:
        self._set_state(record, RootRequestState.DISPATCHING)
        targets = tuple(target for _group, _intent, target in resolved_branches)
        procedure = self._procedures.start(
            ProcedureSpec(
                ml_correlation_id=record.initiation.plan_id,
                ml_event=descriptor.event,
                ml_event_filter=descriptor.event_filter,
                model_interoperability=descriptor.model_interoperability,
                base_model=MLEventNotification(
                    event=descriptor.event,
                    mLFileAddr=MLModelAddress(mLModelUrl=current.artifact.url),
                ),
                data_event=DCCFEvent(nwdafEvent=descriptor.event),
                owner_plan_id=record.initiation.plan_id,
            ),
            transport=transport,
            reservation_id=record.reservation_id,
        )
        procedure.add_participants(targets)
        process_id = procedure.ml_correlation_id
        with self._condition:
            if self._active_request_id != record.initiation.request_id:
                raise RuntimeError("Root request became stale during protocol dispatch")
            record.server_process_id = process_id
            record.state = RootRequestState.PREPARATION_WAITING
            self._condition.notify_all()
        collection = procedure.collect_preparation()
        self._set_state(record, RootRequestState.PREPARATION_EVALUATING)
        for group, intent, target in resolved_branches:
            outcome = self._preparation_outcome(collection, target.nf_instance_id)
            while not self._apply_group_preparation(
                group, intent, outcome, record.initiation.plan_id
            ):
                if outcome.resource_location:
                    procedure.remove_participant(outcome.nf_instance_id)
                intent, target = self._resolve_next_branch_target(
                    group,
                    descriptor.event,
                    descriptor.model_interoperability,
                    record.initiation.plan_id,
                )
                procedure.add_participants((target,))
                collection = procedure.collect_preparation()
                outcome = self._preparation_outcome(collection, target.nf_instance_id)
        with self._condition:
            if self._active_request_id != record.initiation.request_id:
                raise RuntimeError("Root request became stale during protocol admission")
            self._refresh_admission_locked(record)
            record.state = RootRequestState.ADMITTED
            self._condition.notify_all()
        self._record_accepted_topology(record)

        round_policy = RoundPolicy(
            selection_method=topology.policy.selection_method,
            minimum_available_nodes=topology.policy.minimum_available_nodes,
            fraction_train=topology.policy.fraction_train,
            minimum_train_nodes=topology.policy.minimum_train_nodes,
            accept_failures=topology.policy.accept_failures,
            minimum_completion_rate=topology.policy.minimum_completion_rate,
        )
        source = base
        aggregate = None
        final_accepted_round_indicator: int | None = None
        round_indicator = 0
        while record.completed_rounds < self._server_settings.round_count:
            self._remove_pending_direct_leaves(record, process_id)
            self._wait_for_root_readiness(record, topology)
            active_groups, direct_leaves = self._direct_children_snapshot(record)
            expected_subordinates = {
                group.active_branch_nf_instance_id: _active_report_children(
                    group.active_report
                )
                for group in active_groups
            }
            direct_priorities = {
                group.active_branch_nf_instance_id: _branch_priority(
                    group,
                    group.active_branch_nf_instance_id,
                )
                for group in active_groups
            }
            direct_priorities.update(
                {leaf.nf_instance_id: leaf.priority for leaf in direct_leaves}
            )
            selected_ids = select_round(direct_priorities, round_policy, self._random)
            self._set_round_state(record, RootRequestState.ROUND_DISPATCH, round_indicator)
            round_input = self._workspace.publish_round_input(
                process_id=process_id,
                server_nf_instance_id=context.nf_instance_id,
                round_indicator=round_indicator,
                base=source,
                epochs=self._server_settings.client_training.epochs,
                owner_plan_id=record.initiation.plan_id,
            )
            outcome = procedure.run_round(
                round_indicator=round_indicator,
                round_input=artifact_metadata(round_input),
                selected=selected_ids,
                policy=round_policy,
                observer=lambda state, current_round=round_indicator: (
                    self._observe_server_round_state(record, current_round, state)
                ),
            )
            outcome_recorded_at = datetime.now(UTC)
            if self._experiment_recorder is not None:
                self._experiment_recorder.record_root_round_outcome(
                    ml_correlation_id=record.initiation.plan_id,
                    round_indicator=round_indicator,
                    accepted=outcome.accepted,
                    selected_nf_instance_ids=outcome.selected,
                    successful_nf_instance_ids=outcome.successful,
                    failed_nf_instance_ids=outcome.failed,
                    recorded_at=outcome_recorded_at,
                )
            self._ensure_active_request(record)
            failed_branches = tuple(
                nf_id for nf_id in outcome.failed
                if nf_id in expected_subordinates
            )
            if len(failed_branches) > 1:
                raise RuntimeError("multiple direct Branch failures are not recoverable")
            completed_after_attempt = record.completed_rounds + int(outcome.accepted)
            for failed_leaf_id in outcome.failed:
                if failed_leaf_id not in expected_subordinates:
                    self._retire_failed_direct_leaf(record, topology, failed_leaf_id)
            for failed_branch_id in failed_branches:
                if self._experiment_recorder is not None:
                    failed_group = next(
                        group
                        for group in record.branch_groups
                        if group.active_branch_nf_instance_id == failed_branch_id
                    )
                    self._experiment_recorder.record_decision(
                        ml_correlation_id=record.initiation.plan_id,
                        record_type="EDGE_UNAVAILABLE",
                        roundInd=round_indicator,
                        childNfInstanceId=failed_branch_id,
                        subscriptionId=unquote(
                            urlsplit(failed_group.upper_resource_location).path.rsplit("/", 1)[-1]
                        ),
                        recorded_at=outcome_recorded_at,
                    )
                self._retire_failed_branch(
                    record=record,
                    procedure=procedure,
                    descriptor=descriptor,
                    topology=topology,
                    failed_branch_nf_instance_id=failed_branch_id,
                    replace=(completed_after_attempt < self._server_settings.round_count),
                )
            if outcome.accepted:
                if outcome.aggregate is None:
                    raise RuntimeError("accepted Root round has no aggregate")
                aggregate = outcome.aggregate
                final_accepted_round_indicator = round_indicator
                source = self._loader.load(
                    ArtifactMetadata(
                        key=aggregate.digest,
                        size_bytes=aggregate.path.stat().st_size,
                        path=aggregate.path,
                        url=aggregate.url,
                    )
                )
                if (
                    self._experiment_recorder is not None
                    and self._experiment_recorder.validation_enabled
                ):
                    self._experiment_recorder.record_model_evaluation(
                        ml_correlation_id=record.initiation.plan_id,
                        evaluation_stage="ROOT_GLOBAL",
                        round_indicator=round_indicator,
                        model=source.model,
                        manifest=source.manifest,
                    )
            with self._condition:
                if (
                    self._closing
                    or self._active_request_id != record.initiation.request_id
                ):
                    raise RootCoordinatorUnavailableError("Root coordinator is closing")
                if outcome.accepted:
                    record.completed_rounds += 1
                    record.candidate_url = aggregate.url
                    record.candidate_digest = aggregate.digest
                self._refresh_admission_locked(record)
                self._condition.notify_all()
            logger.info(
                "Root hierarchy round outcome plan_id=%s round_ind=%s accepted=%s "
                "selected=%s successful=%s failed=%s completed_rounds=%s",
                record.initiation.plan_id,
                round_indicator,
                outcome.accepted,
                ",".join(outcome.selected),
                ",".join(outcome.successful),
                ",".join(outcome.failed),
                record.completed_rounds,
            )
            round_indicator += 1

        if aggregate is None:
            raise RuntimeError("protocol hierarchy completed without an aggregate")
        if final_accepted_round_indicator is None:
            raise RuntimeError("protocol hierarchy completed without an accepted round")
        self._ensure_active_request(record)
        self._complete_protocol_training(
            record,
            process_id,
            final_aggregate=aggregate,
            final_round_indicator=final_accepted_round_indicator,
        )
        return procedure

    def _protocol_branch_node(self, group, branch) -> FlTopologyNode:
        strategy = FlStrategy.model_validate(
            group.strategy.model_dump(by_alias=True, mode="json")
        )
        policy = FlPolicy.model_validate(
            group.policy.model_dump(by_alias=True, mode="json")
        )
        children = [
            FlTopologyNode(
                nfInstanceId=leaf.nf_instance_id,
                enabled=leaf.enabled,
                priority=leaf.priority,
                strategy=strategy,
                reportAfter=(
                    FlReportAfter.model_validate(
                        leaf.report_after.model_dump(by_alias=True, mode="json")
                    )
                    if leaf.report_after is not None
                    else None
                ),
            )
            for leaf in group.leaves
        ]
        return FlTopologyNode(
            nfInstanceId=branch.nf_instance_id,
            enabled=branch.enabled,
            priority=branch.priority,
            policy=policy,
            strategy=strategy,
            reportAfter=(
                FlReportAfter.model_validate(
                    branch.report_after.model_dump(by_alias=True, mode="json")
                )
                if branch.report_after is not None
                else None
            ),
            children=children,
        )

    def _root_branch_group(self, topology, group) -> _RootBranchGroup:
        root_node = FlTopologyNode(
            nfInstanceId=topology.root_nf_instance_id,
            policy=FlPolicy.model_validate(
                topology.policy.model_dump(by_alias=True, mode="json")
            ),
            strategy=FlStrategy.model_validate(
                topology.strategy.model_dump(by_alias=True, mode="json")
            ),
            reportAfter=FlReportAfter(count=1, unit="round"),
            children=[
                self._protocol_branch_node(group, branch)
                for branch in group.branches
            ],
        )
        contract = resolve_effective_node_contract(
            root_node,
            role=LocalExecutionRole.INTERMEDIATE,
            defaults=LocalContractDefaults(),
        )
        return _RootBranchGroup(
            assignment=group,
            candidate_pool=CandidatePool(contract, random_source=self._random),
        )

    def _resolve_next_branch_target(
        self,
        group: _RootBranchGroup,
        ml_event: str,
        model_interoperability: str,
        ml_correlation_id: str,
    ) -> tuple[object, ParticipantTarget]:
        while True:
            intents = group.candidate_pool.next_establishment_intents(1)
            if not intents:
                raise RootPreparationError(
                    RootFailureCause.PREPARATION_FAILED,
                    "Branch candidate pool is exhausted",
                )
            intent = intents[0]
            if self._experiment_recorder is not None:
                self._experiment_recorder.record_decision(
                    ml_correlation_id=ml_correlation_id,
                    record_type="CANDIDATE_SELECTION",
                    candidateNfInstanceIds=[
                        item.nf_instance_id for item in group.candidate_pool.records()
                    ],
                    selectedNfInstanceIds=[intent.nf_instance_id],
                )
            try:
                resolved = self._resolver.resolve(
                    nf_instance_id=intent.nf_instance_id,
                    role=HierarchyNodeRole.BRANCH,
                    ml_event=ml_event,
                    model_interoperability=model_interoperability,
                )
            except HierarchyDiscoveryError:
                group.candidate_pool.complete_establishment(
                    intent.nf_instance_id,
                    failure_cause=CandidateStatusCause.COMMUNICATION_FAILURE,
                )
                continue
            resolved_intent = group.candidate_pool.resolve_establishment_intent(
                intent,
                resolved,
            )
            return (
                resolved_intent,
                ParticipantTarget(
                    nf_instance_id=resolved_intent.nf_instance_id,
                    target=resolved.target,
                    topology=resolved_intent.instruction,
                ),
            )

    @staticmethod
    def _preparation_outcome(
        outcomes: tuple[PreparationOutcome, ...], nf_instance_id: str
    ) -> PreparationOutcome:
        for outcome in outcomes:
            if outcome.nf_instance_id == nf_instance_id:
                return outcome
        raise RootPreparationError(
            RootFailureCause.RESULT_VALIDATION_FAILED,
            "protocol preparation omitted the attempted Branch",
        )

    def _apply_group_preparation(
        self,
        group: _RootBranchGroup,
        intent,
        outcome: PreparationOutcome,
        ml_correlation_id: str,
    ) -> bool:
        if outcome.nf_instance_id != intent.nf_instance_id:
            raise RootPreparationError(
                RootFailureCause.RESULT_VALIDATION_FAILED,
                "Branch preparation outcome identity does not match the attempt",
            )
        report = (
            outcome.notification.fl_topology_report
            if outcome.notification is not None
            else None
        )
        if outcome.failure or report is None:
            if not group.candidate_pool.complete_establishment(
                intent.nf_instance_id,
                resource_location=outcome.resource_location,
                failure_cause=outcome.failure or CandidateStatusCause.REQUIREMENTS_NOT_MET,
            ):
                raise RuntimeError("Branch preparation completion became stale")
            return False
        self._validate_group_report(group, intent.nf_instance_id, report)
        if not group.candidate_pool.complete_establishment(
            intent.nf_instance_id,
            resource_location=outcome.resource_location,
        ):
            raise RuntimeError("Branch preparation completion became stale")
        group.candidate_pool.attach_child_report(intent.nf_instance_id, report)
        with self._condition:
            group.active_branch_nf_instance_id = intent.nf_instance_id
            group.active_report = report.model_copy(deep=True)
            group.upper_resource_location = outcome.resource_location
            group.state = RootBranchGroupState.ACTIVE
            group.replacement_error = None
            self._condition.notify_all()
        if self._experiment_recorder is not None:
            self._experiment_recorder.record_decision(
                ml_correlation_id=ml_correlation_id,
                record_type="EDGE_CONFIRMED",
                childNfInstanceId=intent.nf_instance_id,
                subscriptionId=unquote(urlsplit(outcome.resource_location).path.rsplit("/", 1)[-1]),
            )
        return True

    @staticmethod
    def _validate_group_report(
        group: _RootBranchGroup,
        branch_nf_instance_id: str,
        report: FlTopologyReport,
    ) -> None:
        if report.nf_instance_id != branch_nf_instance_id:
            raise RootPreparationError(
                RootFailureCause.RESULT_VALIDATION_FAILED,
                "Branch topology report identity does not match",
            )
        active_children = _active_report_children(report)
        configured = {leaf.nf_instance_id for leaf in group.assignment.leaves if leaf.enabled}
        if not set(active_children).issubset(configured):
            raise RootPreparationError(
                RootFailureCause.RESULT_VALIDATION_FAILED,
                "Branch topology report contains an unassigned active child",
            )
        policy = group.assignment.policy
        if (
            len(active_children) < policy.minimum_available_nodes
            or len(active_children) < policy.minimum_train_nodes
        ):
            raise RootPreparationError(
                RootFailureCause.ADMISSION_REJECTED,
                "Branch topology report does not satisfy its configured policy",
            )

    def _active_branch_groups(
        self,
        record: _RootRequestRecord,
    ) -> tuple[_RootBranchGroup, ...]:
        with self._condition:
            return tuple(
                group
                for group in record.branch_groups
                if group.state is RootBranchGroupState.ACTIVE
                and group.active_branch_nf_instance_id
                and group.active_report is not None
            )

    def _direct_children_snapshot(
        self, record: _RootRequestRecord
    ) -> tuple[tuple[_RootBranchGroup, ...], tuple[_DirectLeaf, ...]]:
        with self._condition:
            groups = tuple(
                group for group in record.branch_groups
                if group.state is RootBranchGroupState.ACTIVE
                and group.active_branch_nf_instance_id
                and group.active_report is not None
            )
            return groups, tuple(record.direct_leaves.values())

    def _remove_pending_direct_leaves(self, record: _RootRequestRecord, process_id: str) -> None:
        with self._condition:
            pending = tuple(sorted(record.pending_leaf_removals))
            record.pending_leaf_removals.clear()
        for nf_id in pending:
            try:
                self._procedures.get(process_id).remove_participant(nf_id)
            except KeyError:
                continue

    def _wait_for_root_readiness(self, record: _RootRequestRecord, topology) -> None:
        with self._condition:
            while True:
                self._ensure_active_request(record)
                errors = [
                    group.replacement_error
                    for group in record.branch_groups
                    if group.replacement_error is not None
                ]
                if errors:
                    raise errors[0]
                active_count = sum(
                    group.state is RootBranchGroupState.ACTIVE
                    for group in record.branch_groups
                ) + len(record.direct_leaves)
                if (
                    active_count >= topology.policy.minimum_available_nodes
                    and active_count >= topology.policy.minimum_train_nodes
                ):
                    return
                pending = any(
                    group.replacement_future is not None
                    and not group.replacement_future.done()
                    for group in record.branch_groups
                ) or any(
                    not future.done()
                    for group in record.branch_groups
                    for future in group.reparent_futures.values()
                )
                if not pending:
                    raise RuntimeError("Root direct-child pool cannot satisfy its readiness policy")
                self._condition.wait(timeout=0.1)

    def _retire_failed_branch(
        self,
        *,
        record: _RootRequestRecord,
        procedure: FLProcedure,
        descriptor,
        topology,
        failed_branch_nf_instance_id: str,
        replace: bool,
    ) -> None:
        group = next(
            (
                item
                for item in record.branch_groups
                if item.active_branch_nf_instance_id == failed_branch_nf_instance_id
            ),
            None,
        )
        if group is None:
            raise RuntimeError("failed Branch does not own an active group")
        confirmed_leaf_ids = _active_report_children(group.active_report)
        configured_leaves = {
            leaf.nf_instance_id: leaf
            for leaf in group.assignment.leaves
            if leaf.enabled
        }
        cleanup_failure = procedure.remove_participant(failed_branch_nf_instance_id)
        if cleanup_failure:
            logger.warning(
                "Failed Branch remote cleanup remains pending nf=%s error=%s",
                failed_branch_nf_instance_id,
                cleanup_failure,
            )
        group.candidate_pool.fail_relationship(
            failed_branch_nf_instance_id,
            cause=CandidateStatusCause.COMMUNICATION_FAILURE,
        )
        with self._condition:
            group.active_branch_nf_instance_id = ""
            group.active_report = None
            group.upper_resource_location = ""
            group.state = (
                RootBranchGroupState.BRANCH_REPLACING
                if replace and topology.on_branch_failure == "replace_branch"
                else RootBranchGroupState.UNAVAILABLE
            )
            self._refresh_admission_locked(record)
            self._condition.notify_all()
        if self._experiment_recorder is not None:
            self._record_topology_acceptance(record, topology)
        if not replace:
            return
        if topology.on_branch_failure == "reparent_leaves_to_root":
            group_index = record.branch_groups.index(group)
            for leaf_id in confirmed_leaf_ids:
                leaf = configured_leaves.get(leaf_id)
                if leaf is None:
                    continue
                future = self._replacement_executor.submit(
                    self._reparent_leaf,
                    record,
                    procedure.ml_correlation_id,
                    topology,
                    group,
                    group_index,
                    leaf,
                    descriptor.event,
                    descriptor.event_filter,
                    descriptor.model_interoperability,
                )
                with self._condition:
                    group.reparent_futures[leaf_id] = future
                    self._condition.notify_all()
            return
        logger.info(
            "Root Branch replacement started plan_id=%s failed_nf=%s",
            record.initiation.plan_id,
            failed_branch_nf_instance_id,
        )
        try:
            future = self._replacement_executor.submit(
                self._replace_branch_group,
                record,
                procedure.ml_correlation_id,
                group,
                failed_branch_nf_instance_id,
                descriptor.event,
                descriptor.event_filter,
                descriptor.model_interoperability,
            )
        except RuntimeError as error:
            with self._condition:
                group.replacement_error = error
                group.state = RootBranchGroupState.UNAVAILABLE
                self._condition.notify_all()
            raise
        with self._condition:
            group.replacement_future = future
            self._condition.notify_all()

    def _replace_branch_group(
        self,
        record: _RootRequestRecord,
        process_id: str,
        group: _RootBranchGroup,
        failed_branch_nf_instance_id: str,
        ml_event: str,
        ml_event_filter: dict,
        model_interoperability: str,
    ) -> None:
        try:
            while True:
                self._ensure_active_request(record)
                try:
                    intent, target = self._resolve_next_branch_target(
                        group,
                        ml_event,
                        model_interoperability,
                        record.initiation.plan_id,
                    )
                except RootPreparationError as error:
                    if error.cause is RootFailureCause.PREPARATION_FAILED:
                        with self._condition:
                            group.state = RootBranchGroupState.UNAVAILABLE
                            self._condition.notify_all()
                        return
                    raise
                if self._experiment_recorder is not None:
                    self._experiment_recorder.record_decision(
                        ml_correlation_id=record.initiation.plan_id,
                        record_type="REPAIR_SELECTION",
                        childNfInstanceId=failed_branch_nf_instance_id,
                        candidateNfInstanceIds=[
                            item.nf_instance_id for item in group.candidate_pool.records()
                        ],
                        selectedNfInstanceIds=[intent.nf_instance_id],
                    )
                outcome = self._procedures.get(process_id).prepare_replacement(target)
                try:
                    self._ensure_active_request(record)
                except RootCoordinatorError:
                    if outcome.resource_location:
                        try:
                            self._procedures.get(process_id).remove_participant(outcome.nf_instance_id,)
                        except (KeyError, RuntimeError):
                            logger.info(
                                "Replacement resource was already removed during Root reset nf=%s",
                                outcome.nf_instance_id,
                            )
                    raise
                if self._apply_group_preparation(group, intent, outcome, record.initiation.plan_id):
                    with self._condition:
                        self._refresh_admission_locked(record)
                        self._condition.notify_all()
                    logger.info(
                        "Root Branch replacement ready plan_id=%s replacement_nf=%s",
                        record.initiation.plan_id,
                        outcome.nf_instance_id,
                    )
                    if self._experiment_recorder is not None:
                        self._record_accepted_topology(record)
                    return
                if outcome.resource_location:
                    self._procedures.get(process_id).remove_participant(outcome.nf_instance_id,)
        except Exception as error:
            with self._condition:
                group.replacement_error = error
                group.state = RootBranchGroupState.UNAVAILABLE
                self._condition.notify_all()

    def _reparent_leaf(
        self,
        record: _RootRequestRecord,
        process_id: str,
        topology,
        group: _RootBranchGroup,
        group_index: int,
        leaf,
        ml_event: str,
        ml_event_filter: dict,
        model_interoperability: str,
    ) -> None:
        leaf_id = leaf.nf_instance_id
        try:
            self._ensure_active_request(record)
            if self._experiment_recorder is not None:
                self._experiment_recorder.record_decision(
                    ml_correlation_id=record.initiation.plan_id,
                    record_type="REPAIR_SELECTION",
                    childNfInstanceId=leaf_id,
                    candidateNfInstanceIds=[leaf_id],
                    selectedNfInstanceIds=[leaf_id],
                )
            resolved = self._resolver.resolve(
                nf_instance_id=leaf_id,
                role=HierarchyNodeRole.LEAF,
                ml_event=ml_event,
                model_interoperability=model_interoperability,
            )
            strategy = FlStrategy.model_validate(
                group.assignment.strategy.model_dump(by_alias=True, mode="json")
            )
            target = ParticipantTarget(
                nf_instance_id=leaf_id,
                target=resolved.target,
                topology=FlTopologyNode(
                    nfInstanceId=leaf_id,
                    enabled=True,
                    priority=leaf.priority,
                    strategy=strategy,
                    reportAfter=FlReportAfter.model_validate(
                        leaf.report_after.model_dump(by_alias=True, mode="json")
                    ),
                ),
            )
            outcome = self._procedures.get(process_id).prepare_replacement(target)
            self._ensure_active_request(record)
            report = outcome.notification.fl_topology_report if outcome.notification else None
            if (
                outcome.failure
                or not outcome.resource_location
                or report is None
                or report.nf_instance_id != leaf_id
                or _active_report_children(report)
            ):
                with self._condition:
                    record.pending_leaf_removals.add(leaf_id)
                    self._condition.notify_all()
                return
            with self._condition:
                self._ensure_active_request(record)
                record.direct_leaves[leaf_id] = _DirectLeaf(
                    nf_instance_id=leaf_id,
                    group_index=group_index,
                    priority=leaf.priority,
                    report=report.model_copy(deep=True),
                    resource_location=outcome.resource_location,
                )
                self._condition.notify_all()
            if self._experiment_recorder is not None:
                self._experiment_recorder.record_decision(
                    ml_correlation_id=record.initiation.plan_id,
                    record_type="EDGE_CONFIRMED",
                    childNfInstanceId=leaf_id,
                    subscriptionId=unquote(
                        urlsplit(outcome.resource_location).path.rsplit("/", 1)[-1]
                    ),
                )
                self._record_topology_acceptance(record, topology)
        except (HierarchyDiscoveryError, RuntimeError, ValueError) as error:
            logger.info("Direct Leaf reparenting did not confirm nf=%s: %s", leaf_id, error)
            with self._condition:
                record.pending_leaf_removals.add(leaf_id)
                self._condition.notify_all()

    def _retire_failed_direct_leaf(
        self, record: _RootRequestRecord, topology, leaf_id: str
    ) -> None:
        with self._condition:
            leaf = record.direct_leaves.pop(leaf_id, None)
            if leaf is None:
                raise RuntimeError("failed direct Leaf is not confirmed")
            record.pending_leaf_removals.add(leaf_id)
            self._condition.notify_all()
        if self._experiment_recorder is not None:
            self._experiment_recorder.record_decision(
                ml_correlation_id=record.initiation.plan_id,
                record_type="EDGE_UNAVAILABLE",
                childNfInstanceId=leaf_id,
                subscriptionId=unquote(urlsplit(leaf.resource_location).path.rsplit("/", 1)[-1]),
            )
            self._record_topology_acceptance(record, topology)

    def _refresh_admission_locked(self, record: _RootRequestRecord) -> None:
        record.admission = RootAdmissionSnapshot(
            plan_id=record.initiation.plan_id,
            branches=tuple(
                AdmittedBranchSnapshot(
                    branch_nf_instance_id=group.active_branch_nf_instance_id,
                    prepared_leaf_nf_instance_ids=_active_report_children(
                        group.active_report
                    ),
                    upper_resource_location=group.upper_resource_location,
                )
                for group in record.branch_groups
                if group.state is RootBranchGroupState.ACTIVE
                and group.active_report is not None
            ),
        )

    def _record_accepted_topology(self, record: _RootRequestRecord) -> None:
        topology = self._planner.build(
            root_nf_instance_id=self._nwdaf_context.get().nf_instance_id
        )
        self._record_topology_acceptance(record, topology)

    def _record_topology_acceptance(self, record: _RootRequestRecord, topology) -> None:
        if self._experiment_recorder is None:
            return
        groups, leaves = self._direct_children_snapshot(record)
        direct_count = len(groups) + len(leaves)
        self._experiment_recorder.record_decision(
            ml_correlation_id=record.initiation.plan_id,
            record_type="TOPOLOGY_ACCEPTANCE",
            accepted=(
                direct_count >= topology.policy.minimum_available_nodes
                and direct_count >= topology.policy.minimum_train_nodes
            ),
            realizedTopology=self._realized_topology(record),
        )

    def _realized_topology(self, record: _RootRequestRecord) -> dict[str, object]:
        with self._condition:
            children = [
                _realized_report(group.active_report)
                for group in record.branch_groups
                if group.state is RootBranchGroupState.ACTIVE and group.active_report is not None
            ]
            children.extend(
                _realized_report(leaf.report)
                for leaf in record.direct_leaves.values()
            )
            children.sort(key=lambda item: item["nfInstanceId"])
        return {
            "nfInstanceId": self._nwdaf_context.get().nf_instance_id,
            "children": children,
        }

    def _set_state(self, record: _RootRequestRecord, state: RootRequestState) -> None:
        with self._condition:
            if self._closing:
                raise RootCoordinatorUnavailableError("Root coordinator is closing")
            if self._active_request_id != record.initiation.request_id:
                raise RootRequestConflictError("Root request is stale")
            record.state = state
            self._condition.notify_all()

    def _ensure_active_request(self, record: _RootRequestRecord) -> None:
        with self._condition:
            if self._closing:
                raise RootCoordinatorUnavailableError("Root coordinator is closing")
            if self._active_request_id != record.initiation.request_id:
                raise RootRequestConflictError("Root request is stale")

    def _set_round_state(
        self,
        record: _RootRequestRecord,
        state: RootRequestState,
        round_indicator: int,
    ) -> None:
        with self._condition:
            if self._closing:
                raise RootCoordinatorUnavailableError("Root coordinator is closing")
            if self._active_request_id != record.initiation.request_id:
                raise RootRequestConflictError("Root request is stale")
            record.current_round = round_indicator
            record.state = state
            self._condition.notify_all()

    def _observe_server_round_state(
        self,
        record: _RootRequestRecord,
        round_indicator: int,
        state: FLProcedureState,
    ) -> None:
        projected = {
            FLProcedureState.ROUND_DISPATCH: RootRequestState.ROUND_DISPATCH,
            FLProcedureState.ROUND_WAITING: RootRequestState.ROUND_WAITING,
            FLProcedureState.AGGREGATING: RootRequestState.AGGREGATING,
        }.get(state)
        if projected is not None:
            self._set_round_state(record, projected, round_indicator)

    def _complete_protocol_training(
        self,
        record: _RootRequestRecord,
        process_id: str,
        *,
        final_aggregate: FLWorkspaceArtifact,
        final_round_indicator: int,
    ) -> None:
        self._procedures.get(process_id).close()
        if self._experiment_recorder is not None:
            self._experiment_recorder.save_final_model(
                ml_correlation_id=record.initiation.plan_id,
                round_indicator=final_round_indicator,
                artifact_path=final_aggregate.path,
                artifact_digest=final_aggregate.digest,
            )
        self._release_reservation(record, RootRequestState.COMPLETE.value)
        with self._condition:
            if (
                self._closing
                or self._active_request_id != record.initiation.request_id
            ):
                raise RootCoordinatorUnavailableError("Root coordinator is closing")
            record.state = RootRequestState.COMPLETE
            record.workspace_retained = True
            self._active_request_id = None
            self._retain_terminal_record_locked(record)
            self._condition.notify_all()

    def _select_transport(self) -> ModelTransport:
        try:
            return self._transports.select()
        except (DiscoveryError, TransportError) as error:
            raise HierarchyDiscoveryError(f"ADRF discovery failed: {error}") from error

    def _cancel_procedure(self, process_id: str, reason: str) -> None:
        try:
            procedure = self._procedures.get(process_id)
        except KeyError:
            return
        procedure.cancel(reason)

    def _cleanup_attempt(
        self,
        record: _RootRequestRecord,
        *,
        cancel_server: bool,
        reason: str,
    ) -> None:
        active = self._experiments.active()
        process_id = record.server_process_id
        if not process_id and active is not None and active.reservation_id == record.reservation_id:
            process_id = active.server_process_id or ""
        if cancel_server and process_id:
            try:
                self._cancel_procedure(process_id, reason)
            except (KeyError, RuntimeError):
                logger.exception("Failed to clean hierarchy Server process %s", process_id)
        try:
            self._workspace.release_plan(record.initiation.plan_id)
        except RuntimeError:
            logger.exception(
                "Failed to release hierarchy workspace plan_id=%s",
                record.initiation.plan_id,
            )
        self._release_reservation(record, RootRequestState.FAILED.value)

    def _release_reservation(self, record: _RootRequestRecord, outcome: str) -> None:
        active = self._experiments.active()
        if active is None or active.reservation_id != record.reservation_id:
            return
        try:
            if active.lifecycle in {ExperimentLifecycle.PROVISIONAL, ExperimentLifecycle.ACTIVE}:
                self._experiments.mark_terminal(record.reservation_id, outcome)
                active = self._experiments.active()
            if active is not None and active.lifecycle is ExperimentLifecycle.TERMINAL:
                self._experiments.begin_cleanup(record.reservation_id)
                active = self._experiments.active()
            if active is not None and active.lifecycle is ExperimentLifecycle.CLEANING:
                self._experiments.release(record.reservation_id)
        except RuntimeError:
            logger.exception(
                "Failed to release hierarchy registry reservation request_id=%s",
                record.initiation.request_id,
            )

    def _retain_terminal_record_locked(self, record: _RootRequestRecord) -> None:
        if not record.workspace_retained:
            record.candidate_url = ""
        if record.terminal_deadline is None:
            record.terminal_at = self._clock()
            record.terminal_deadline = record.terminal_at + self._terminal_status_ttl_seconds

    def _prune_terminal_records_locked(self) -> None:
        now = self._clock()
        expired = tuple(
            record
            for record in self._records.values()
            if record.terminal_deadline is not None and record.terminal_deadline <= now
        )
        for record in expired:
            if record.workspace_retained:
                record.workspace_retained = False
                self._release_retained_workspace(record)
        self._records = {
            request_id: record
            for request_id, record in self._records.items()
            if record.terminal_deadline is None or record.terminal_deadline > now
        }

    def _release_retained_workspace(self, record: _RootRequestRecord) -> None:
        try:
            self._workspace.release_plan(record.initiation.plan_id)
        except RuntimeError:
            logger.exception(
                "Failed to release retained protocol hierarchy workspace plan_id=%s",
                record.initiation.plan_id,
            )

    @staticmethod
    def _snapshot(record: _RootRequestRecord) -> RootRequestSnapshot:
        return RootRequestSnapshot(
            request_id=record.initiation.request_id,
            plan_id=record.initiation.plan_id,
            model_family_id=record.initiation.model_family_id,
            state=record.state,
            failure_cause=record.failure_cause,
            failure_detail=record.failure_detail,
            admission=record.admission,
            branch_groups=tuple(
                RootBranchGroupSnapshot(
                    group_index=index,
                    state=group.state.value,
                    active_branch_nf_instance_id=(
                        group.active_branch_nf_instance_id
                    ),
                    candidate_nf_instance_ids=tuple(
                        candidate.nf_instance_id
                        for candidate in group.assignment.branches
                    ),
                )
                for index, group in enumerate(record.branch_groups)
            ),
            current_round=record.current_round,
            completed_rounds=record.completed_rounds,
            candidate_url=record.candidate_url,
            candidate_digest=record.candidate_digest,
        )


def _required_identity(value: str, name: str) -> str:
    normalized = value.strip()
    if not normalized or normalized != value:
        raise ValueError(f"{name} must be a non-empty canonical value")
    return value


def _uuid4_identity(value: str, name: str) -> str:
    try:
        parsed = UUID(value)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a canonical UUIDv4") from error
    if parsed.version != 4 or str(parsed) != value:
        raise ValueError(f"{name} must be a canonical UUIDv4")
    return value


def _active_report_children(report: FlTopologyReport | None) -> tuple[str, ...]:
    if report is None:
        return ()
    return tuple(
        sorted(
            child.nf_instance_id
            for child in report.children or ()
            if child.status == "ACTIVE"
        )
    )


def _realized_report(report: FlTopologyReport) -> dict[str, object]:
    def confirmed_children(nodes) -> list[dict[str, object]]:
        return [
            {
                "nfInstanceId": node.nf_instance_id,
                "children": confirmed_children(node.children or ()),
            }
            for node in nodes
            if node.status == "ACTIVE"
        ]

    return {
        "nfInstanceId": report.nf_instance_id,
        "children": confirmed_children(report.children or ()),
    }


def _branch_priority(group: _RootBranchGroup, nf_instance_id: str) -> int:
    for candidate in group.assignment.branches:
        if candidate.nf_instance_id == nf_instance_id:
            return candidate.priority
    raise KeyError(nf_instance_id)


def _protocol_failure_cause(state: RootRequestState) -> RootFailureCause:
    if state in {
        RootRequestState.DISPATCHING,
        RootRequestState.PREPARATION_WAITING,
    }:
        return RootFailureCause.PREPARATION_DISPATCH_FAILED
    if state is RootRequestState.PREPARATION_EVALUATING:
        return RootFailureCause.RESULT_VALIDATION_FAILED
    return RootFailureCause.ROUND_FAILED


def _public_failure_detail(cause: RootFailureCause) -> str:
    return {
        RootFailureCause.VALIDATION_FAILED: "Root hierarchy validation failed",
        RootFailureCause.DISCOVERY_FAILED: "configured hierarchy node discovery failed",
        RootFailureCause.PREPARATION_DISPATCH_FAILED: "upper-tier preparation dispatch failed",
        RootFailureCause.PREPARATION_FAILED: "one or more Branch preparations failed",
        RootFailureCause.PREPARATION_TIMEOUT: "one or more Branch preparations timed out",
        RootFailureCause.RESULT_VALIDATION_FAILED: "Branch preparation result validation failed",
        RootFailureCause.ADMISSION_REJECTED: "complete-required hierarchy admission was rejected",
        RootFailureCause.ROUND_FAILED: "hierarchical training round failed",
        RootFailureCause.SHUTDOWN: "Root coordinator is shutting down",
    }[cause]
