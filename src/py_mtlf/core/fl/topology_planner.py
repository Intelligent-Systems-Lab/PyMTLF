"""TopologyPlanner: the participants of a hierarchical FL process come from a topology source.

The source is the topology file or the grouping of the monitored Leaves by tracking area.
The Root's direct children are the Branch of each group that has Branches, and the enabled
Leaves of each group that has none (a single-layer topology, unification design 1.4). A
Branch that fails a round is replaced by the next candidate of its group, or its Leaves are
reparented to the Root, in the background: the rounds go on with the children that remain.
A direct Leaf that fails is dropped and never repaired. A topology without a failure action
repairs nothing.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from urllib.parse import unquote, urlsplit

from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.core.experiment_recording import ExperimentRecorder
from py_mtlf.core.fl.discovery import FLDiscoveryError, NodeResolver, NodeRole
from py_mtlf.core.fl.participant import (
    Participant,
    ParticipantTarget,
    PreparationError,
    PreparationOutcome,
    ProcedureSpec,
    RoundOutcome,
    RoundPolicy,
    StartPlan,
    ranked,
)
from py_mtlf.core.fl.procedure import FLProcedure
from py_mtlf.core.fl.topology import (
    DataScope,
    StaticTopologyBranch,
    StaticTopologyLeaf,
    TopologyAssignment,
    TopologyBranchGroupAssignment,
    TopologySource,
    active_children,
    branch_node,
    branch_report_violation,
    leaf_node,
    realized_child,
)
from py_mtlf.core.seed_catalog import CatalogModel
from py_mtlf.wire.fl_topology import FlTopologyNode, FlTopologyReport
from py_mtlf.wire.ml_model import MLEventNotification, MLModelAddress
from py_mtlf.wire.private import SelectedTarget

logger = logging.getLogger(__name__)

REPLACEMENT_WORKERS = 3


class GroupState(StrEnum):
    ACTIVE = "ACTIVE"
    BRANCH_REPLACING = "BRANCH_REPLACING"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class _Group:
    """A group with Branch candidates, in the order to try them, and the Branch in service."""

    assignment: TopologyBranchGroupAssignment
    candidates: list[StaticTopologyBranch]
    next_candidate: int = 0
    active_branch: str = ""
    report: FlTopologyReport | None = None
    location: str = ""
    state: GroupState = GroupState.UNAVAILABLE
    replacement: Future | None = None
    replacement_error: Exception | None = None
    reparenting: dict[str, Future] = field(default_factory=dict)

    def priority(self) -> int:
        """The priority of the Branch in service."""
        return next(
            item.priority
            for item in self.assignment.branches
            if item.nf_instance_id == self.active_branch
        )


@dataclass(frozen=True)
class _DirectLeaf:
    nf_instance_id: str
    priority: int
    report: FlTopologyReport
    location: str


@dataclass(frozen=True)
class _Attempt:
    """The Branch candidate a group is establishing and its target."""

    nf_instance_id: str
    target: ParticipantTarget


class TopologyPlanner:
    def __init__(
        self,
        *,
        topology: TopologySource,
        resolver: NodeResolver,
        nwdaf_context: NwdafContextClient,
        recorder: ExperimentRecorder | None,
    ) -> None:
        self._source = topology
        self._resolver = resolver
        self._nwdaf_context = nwdaf_context
        self._recorder = recorder
        self._condition = threading.Condition(threading.RLock())
        self._executor = ThreadPoolExecutor(
            max_workers=REPLACEMENT_WORKERS, thread_name_prefix="fl-repair"
        )
        self._closed = False
        self._topology: TopologyAssignment | None = None
        self._data_scopes: Mapping[str, DataScope] = {}
        self._spec: ProcedureSpec | None = None
        self._procedure: FLProcedure | None = None
        self._groups: list[_Group] = []
        self._attempts: list[_Attempt] = []
        self._leaf_groups: list[TopologyBranchGroupAssignment] = []
        self._direct_leaves: dict[str, _DirectLeaf] = {}
        self._pending_removals: set[str] = set()
        self._round_branches: dict[str, _Group] = {}

    # Start

    def start(self, ml_correlation_id: str, model: CatalogModel) -> StartPlan:
        descriptor = model.descriptor
        if not descriptor.model_interoperability:
            raise RuntimeError("FL base model has no model interoperability identifier")
        planned = self._source.plan(
            root_nf_instance_id=self._nwdaf_context.get().nf_instance_id,
            ml_event=descriptor.event,
            model_interoperability=descriptor.model_interoperability,
        )
        topology = planned.assignment
        self._topology = topology
        self._data_scopes = planned.data_scopes
        self._spec = ProcedureSpec(
            ml_correlation_id=ml_correlation_id,
            ml_event=descriptor.event,
            ml_event_filter=descriptor.event_filter,
            model_interoperability=descriptor.model_interoperability,
            base_model=MLEventNotification(
                event=descriptor.event, mLFileAddr=MLModelAddress(mLModelUrl=model.artifact.url)
            ),
            data_event=planned.data_event,
            owner_plan_id=ml_correlation_id,
        )
        targets = []
        for assignment in topology.branch_groups:
            if not assignment.branches:
                self._leaf_groups.append(assignment)
                targets.extend(self._leaf_target(assignment, leaf) for leaf in _enabled(assignment))
                continue
            enabled = {item.nf_instance_id: item for item in assignment.branches if item.enabled}
            order = ranked(
                {nf_id: item.priority for nf_id, item in enabled.items()},
                topology.policy.selection_method,
            )
            group = _Group(assignment, [enabled[nf_id] for nf_id in order])
            attempt = self._next_branch(group)
            if attempt is None:
                raise PreparationError("Branch candidate pool is exhausted")
            self._groups.append(group)
            self._attempts.append(attempt)
            targets.append(attempt.target)
        return StartPlan(self._spec, tuple(targets))

    def _leaf_target(
        self, assignment: TopologyBranchGroupAssignment, leaf: StaticTopologyLeaf
    ) -> ParticipantTarget:
        spec = self._required_spec()
        node = self._resolver.resolve(
            nf_instance_id=leaf.nf_instance_id,
            role=NodeRole.LEAF,
            ml_event=spec.ml_event,
            model_interoperability=spec.model_interoperability,
        )
        return self._target(leaf.nf_instance_id, node.target, leaf_node(assignment, leaf))

    def _target(
        self, nf_instance_id: str, target: SelectedTarget, node: FlTopologyNode
    ) -> ParticipantTarget:
        scope = self._data_scopes.get(nf_instance_id)
        return ParticipantTarget(
            nf_instance_id=nf_instance_id,
            target=target,
            topology=node,
            ml_event_filter=scope.ml_event_filter if scope else None,
            target_ue=scope.target_ue if scope else None,
        )

    def _next_branch(self, group: _Group) -> _Attempt | None:
        """The next candidate of the group, resolved through the NRF; None when none is left."""
        spec = self._required_spec()
        while group.next_candidate < len(group.candidates):
            branch = group.candidates[group.next_candidate]
            group.next_candidate += 1
            self._record(
                "CANDIDATE_SELECTION",
                candidateNfInstanceIds=_candidate_ids(group),
                selectedNfInstanceIds=[branch.nf_instance_id],
            )
            try:
                resolved = self._resolver.resolve(
                    nf_instance_id=branch.nf_instance_id,
                    role=NodeRole.BRANCH,
                    ml_event=spec.ml_event,
                    model_interoperability=spec.model_interoperability,
                )
            except FLDiscoveryError:
                continue
            return _Attempt(
                branch.nf_instance_id,
                self._target(
                    branch.nf_instance_id,
                    resolved.target,
                    branch_node(group.assignment, branch),
                ),
            )
        return None

    # Preparation

    def on_prepared(
        self, procedure: FLProcedure, outcomes: tuple[PreparationOutcome, ...]
    ) -> None:
        self._procedure = procedure
        for group, attempt in zip(self._groups, self._attempts, strict=True):
            outcome = _outcome(outcomes, attempt.nf_instance_id)
            while not self._apply_preparation(group, attempt.nf_instance_id, outcome):
                if outcome.resource_location:
                    procedure.remove_participant(outcome.nf_instance_id)
                attempt = self._next_branch(group)
                if attempt is None:
                    raise PreparationError("Branch candidate pool is exhausted")
                procedure.add_participants((attempt.target,))
                outcome = _outcome(procedure.collect_preparation(), attempt.target.nf_instance_id)
        for assignment in self._leaf_groups:
            for leaf in _enabled(assignment):
                if not self._confirm_leaf(leaf, _outcome(outcomes, leaf.nf_instance_id)):
                    procedure.remove_participant(leaf.nf_instance_id)
        self._record_topology_acceptance()

    def _confirm_leaf(self, leaf: StaticTopologyLeaf, outcome: PreparationOutcome) -> bool:
        """Take a Leaf prepared as a direct child of the Root; False when it did not confirm."""
        report = outcome.notification.fl_topology_report if outcome.notification else None
        if (
            outcome.failure
            or not outcome.resource_location
            or report is None
            or report.nf_instance_id != leaf.nf_instance_id
            or active_children(report)
        ):
            return False
        with self._condition:
            self._direct_leaves[leaf.nf_instance_id] = _DirectLeaf(
                leaf.nf_instance_id,
                leaf.priority,
                report.model_copy(deep=True),
                outcome.resource_location,
            )
            self._condition.notify_all()
        self._record(
            "EDGE_CONFIRMED",
            childNfInstanceId=leaf.nf_instance_id,
            subscriptionId=_subscription_id(outcome.resource_location),
        )
        return True

    def _apply_preparation(
        self, group: _Group, nf_instance_id: str, outcome: PreparationOutcome
    ) -> bool:
        """Take a prepared Branch into its group; False when the candidate did not prepare."""
        report = outcome.notification.fl_topology_report if outcome.notification else None
        if outcome.failure or report is None:
            return False
        violation = branch_report_violation(group.assignment, nf_instance_id, report)
        if violation:
            raise PreparationError(violation)
        with self._condition:
            group.active_branch = nf_instance_id
            group.report = report.model_copy(deep=True)
            group.location = outcome.resource_location
            group.state = GroupState.ACTIVE
            group.replacement_error = None
            self._condition.notify_all()
        self._record(
            "EDGE_CONFIRMED",
            childNfInstanceId=nf_instance_id,
            subscriptionId=_subscription_id(outcome.resource_location),
        )
        return True

    # Rounds

    def policy(self) -> RoundPolicy:
        return RoundPolicy.from_wire(self._required_topology().policy)

    def wait_ready(self) -> None:
        """Wait until the Root's direct children satisfy its policy, while repairs may add more."""
        self._remove_pending_leaves()
        policy = self._required_topology().policy
        with self._condition:
            while True:
                errors = [g.replacement_error for g in self._groups if g.replacement_error]
                if errors:
                    raise errors[0]
                count = len(self._active_groups()) + len(self._direct_leaves)
                if count >= policy.minimum_available_nodes and count >= policy.minimum_train_nodes:
                    return
                if not self._repair_running():
                    raise RuntimeError("Root direct-child pool cannot satisfy its readiness policy")
                self._condition.wait(timeout=0.1)

    def pool(self) -> dict[str, int]:
        """The ACTIVE direct children by priority; the Branches are remembered for the outcome."""
        with self._condition:
            groups = self._active_groups()
            self._round_branches = {group.active_branch: group for group in groups}
            pool = {group.active_branch: group.priority() for group in groups}
            pool.update({nf_id: leaf.priority for nf_id, leaf in self._direct_leaves.items()})
            return pool

    def on_round_outcome(
        self,
        round_indicator: int,
        outcome: RoundOutcome,
        *,
        recorded_at: datetime,
        repair: bool,
    ) -> None:
        branches = [nf_id for nf_id in outcome.failed if nf_id in self._round_branches]
        if len(branches) > 1:
            raise RuntimeError("multiple direct Branch failures are not recoverable")
        for nf_id in outcome.failed:
            if nf_id not in self._round_branches:
                self._retire_direct_leaf(nf_id)
        for nf_id in branches:
            group = self._round_branches[nf_id]
            self._record(
                "EDGE_UNAVAILABLE",
                recorded_at=recorded_at,
                roundInd=round_indicator,
                childNfInstanceId=nf_id,
                subscriptionId=_subscription_id(group.location),
            )
            self._retire_branch(group, repair=repair)

    def _retire_direct_leaf(self, nf_instance_id: str) -> None:
        with self._condition:
            leaf = self._direct_leaves.pop(nf_instance_id, None)
            if leaf is None:
                raise RuntimeError("failed direct Leaf is not confirmed")
            self._pending_removals.add(nf_instance_id)
            self._condition.notify_all()
        self._record(
            "EDGE_UNAVAILABLE",
            childNfInstanceId=nf_instance_id,
            subscriptionId=_subscription_id(leaf.location),
        )
        self._record_topology_acceptance()

    def _remove_pending_leaves(self) -> None:
        with self._condition:
            pending = sorted(self._pending_removals)
            self._pending_removals.clear()
        for nf_id in pending:
            try:
                self._required_procedure().remove_participant(nf_id)
            except KeyError:
                continue

    # Repair

    def _retire_branch(self, group: _Group, *, repair: bool) -> None:
        """Drop the failed Branch; when more rounds follow, start repairing its group."""
        failed = group.active_branch
        confirmed = active_children(group.report)
        procedure = self._required_procedure()
        on_failure = self._required_topology().on_branch_failure
        # Without a failure action the process fails, and closing it deletes every subscription.
        participant = None if on_failure is None else procedure.forget_participant(failed)
        with self._condition:
            group.active_branch = ""
            group.report = None
            group.location = ""
            replacing = repair and on_failure == "replace_branch"
            group.state = GroupState.BRANCH_REPLACING if replacing else GroupState.UNAVAILABLE
            self._condition.notify_all()
        self._record_topology_acceptance()
        if participant is None:
            return
        # The DELETE can wait for the failed node's request timeout, so it runs beside the repair.
        self._executor.submit(self._delete_branch, procedure, participant)
        if not repair:
            return
        if on_failure == "reparent_leaves_to_root":
            leaves = {leaf.nf_instance_id: leaf for leaf in _enabled(group.assignment)}
            for leaf_id in confirmed:
                if leaf_id in leaves:
                    self._submit(group, leaf_id, self._reparent_leaf, group, leaves[leaf_id])
            return
        logger.info("Root Branch replacement started failed_nf=%s", failed)
        self._submit(group, "", self._replace_branch, group, failed)

    def _delete_branch(self, procedure: FLProcedure, participant: Participant) -> None:
        failure = procedure.delete_participant(participant)
        if failure:
            logger.warning(
                "Failed Branch cleanup remains pending nf=%s error=%s",
                participant.nf_instance_id,
                failure,
            )

    def _submit(self, group: _Group, leaf_id: str, task, *args) -> None:
        try:
            future = self._executor.submit(task, *args)
        except RuntimeError as error:
            with self._condition:
                group.replacement_error = error
                group.state = GroupState.UNAVAILABLE
                self._condition.notify_all()
            raise
        with self._condition:
            if leaf_id:
                group.reparenting[leaf_id] = future
            else:
                group.replacement = future
            self._condition.notify_all()

    def _replace_branch(self, group: _Group, failed_branch: str) -> None:
        """Prepare the group's next candidate until one confirms (a background task)."""
        procedure = self._required_procedure()
        try:
            while True:
                self._ensure_open()
                attempt = self._next_branch(group)
                if attempt is None:
                    with self._condition:
                        group.state = GroupState.UNAVAILABLE
                        self._condition.notify_all()
                    return
                self._record(
                    "REPAIR_SELECTION",
                    childNfInstanceId=failed_branch,
                    candidateNfInstanceIds=_candidate_ids(group),
                    selectedNfInstanceIds=[attempt.nf_instance_id],
                )
                outcome = procedure.prepare_replacement(attempt.target)
                self._ensure_open()
                if self._apply_preparation(group, attempt.nf_instance_id, outcome):
                    logger.info(
                        "Root Branch replacement ready replacement_nf=%s", outcome.nf_instance_id
                    )
                    self._record_topology_acceptance()
                    return
                if outcome.resource_location:
                    procedure.remove_participant(outcome.nf_instance_id)
        except Exception as error:
            logger.exception("Root Branch replacement failed failed_nf=%s", failed_branch)
            with self._condition:
                group.replacement_error = error
                group.state = GroupState.UNAVAILABLE
                self._condition.notify_all()

    def _reparent_leaf(self, group: _Group, leaf: StaticTopologyLeaf) -> None:
        """Make a Leaf of the failed Branch a direct child of the Root (a background task)."""
        leaf_id = leaf.nf_instance_id
        try:
            self._ensure_open()
            self._record(
                "REPAIR_SELECTION",
                childNfInstanceId=leaf_id,
                candidateNfInstanceIds=[leaf_id],
                selectedNfInstanceIds=[leaf_id],
            )
            target = self._leaf_target(group.assignment, leaf)
            outcome = self._required_procedure().prepare_replacement(target)
            self._ensure_open()
            if not self._confirm_leaf(leaf, outcome):
                with self._condition:
                    self._pending_removals.add(leaf_id)
                    self._condition.notify_all()
                return
            self._record_topology_acceptance()
        except (FLDiscoveryError, RuntimeError, ValueError) as error:
            logger.info("Direct Leaf reparenting did not confirm nf=%s: %s", leaf_id, error)
            with self._condition:
                self._pending_removals.add(leaf_id)
                self._condition.notify_all()

    # Evidence

    def _record_topology_acceptance(self) -> None:
        if self._recorder is None:
            return
        policy = self._required_topology().policy
        with self._condition:
            groups = self._active_groups()
            count = len(groups) + len(self._direct_leaves)
            children = [realized_child(group.report) for group in groups]
            children.extend(realized_child(leaf.report) for leaf in self._direct_leaves.values())
        children.sort(key=lambda item: item["nfInstanceId"])
        self._record(
            "TOPOLOGY_ACCEPTANCE",
            accepted=(
                count >= policy.minimum_available_nodes and count >= policy.minimum_train_nodes
            ),
            realizedTopology={
                "nfInstanceId": self._nwdaf_context.get().nf_instance_id,
                "children": children,
            },
        )

    def _record(self, record_type: str, recorded_at: datetime | None = None, **fields) -> None:
        if self._recorder is not None:
            self._recorder.record_decision(
                ml_correlation_id=self._required_spec().ml_correlation_id,
                record_type=record_type,
                recorded_at=recorded_at,
                **fields,
            )

    # State

    def _active_groups(self) -> list[_Group]:
        return [
            group
            for group in self._groups
            if group.state is GroupState.ACTIVE and group.active_branch and group.report
        ]

    def _repair_running(self) -> bool:
        return any(
            group.replacement is not None and not group.replacement.done()
            for group in self._groups
        ) or any(
            not future.done() for group in self._groups for future in group.reparenting.values()
        )

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("topology planner is closed")

    def _required_topology(self) -> TopologyAssignment:
        if self._topology is None:
            raise RuntimeError("topology planner has not started")
        return self._topology

    def _required_spec(self) -> ProcedureSpec:
        if self._spec is None:
            raise RuntimeError("topology planner has not started")
        return self._spec

    def _required_procedure(self) -> FLProcedure:
        if self._procedure is None:
            raise RuntimeError("topology planner has no procedure")
        return self._procedure

    def close(self) -> None:
        """Stop the repairs; one waiting on a participant ends when its procedure is cancelled."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._executor.shutdown(wait=False, cancel_futures=True)


def _enabled(assignment: TopologyBranchGroupAssignment) -> list[StaticTopologyLeaf]:
    return [leaf for leaf in assignment.leaves if leaf.enabled]


def _candidate_ids(group: _Group) -> list[str]:
    """Every Branch candidate of the group, as the decision records list them."""
    return sorted(item.nf_instance_id for item in group.assignment.branches)


def _outcome(outcomes: tuple[PreparationOutcome, ...], nf_instance_id: str) -> PreparationOutcome:
    for outcome in outcomes:
        if outcome.nf_instance_id == nf_instance_id:
            return outcome
    raise PreparationError(f"preparation omitted {nf_instance_id}")


def _subscription_id(resource_location: str) -> str:
    return unquote(urlsplit(resource_location).path.rsplit("/", 1)[-1])
