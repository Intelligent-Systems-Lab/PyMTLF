"""The explicit children of a node and the state of each child relationship (Branch or Root)."""

from __future__ import annotations

import math
import random
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from py_mtlf.core.fl.discovery import (
    NodeRole,
    ResolvedNode,
)
from py_mtlf.core.fl_hierarchy import normalize_nf_instance_id
from py_mtlf.wire.fl_topology import (
    FlPolicy,
    FlReportAfter,
    FlStrategy,
    FlTopologyNode,
    FlTopologyReport,
    FlTopologyReportNode,
)
from py_mtlf.wire.training_errors import InvalidParameter, RequirementsError


class LocalExecutionRole(StrEnum):
    LEAF = "LEAF"
    INTERMEDIATE = "INTERMEDIATE"


class CandidateRelationshipStatus(StrEnum):
    UNCONFIRMED = "UNCONFIRMED"
    DEPLOYING = "DEPLOYING"
    ACTIVE = "ACTIVE"
    FAILED = "FAILED"


class CandidateStatusCause(StrEnum):
    RESPONSE_TIMEOUT = "RESPONSE_TIMEOUT"
    COMMUNICATION_FAILURE = "COMMUNICATION_FAILURE"
    REQUIREMENTS_NOT_MET = "REQUIREMENTS_NOT_MET"
    FEATURE_NOT_SUPPORTED = "FEATURE_NOT_SUPPORTED"


@dataclass(frozen=True)
class EffectivePolicy:
    selection_method: str
    minimum_available_nodes: int
    fraction_train: float
    minimum_train_nodes: int
    accept_failures: bool
    minimum_completion_rate: float

    def as_wire(self) -> FlPolicy:
        return FlPolicy(
            selectionMethod=self.selection_method,
            minAvailableNodes=self.minimum_available_nodes,
            fractionTrain=self.fraction_train,
            minTrainNodes=self.minimum_train_nodes,
            acceptFailures=self.accept_failures,
            minCompletionRate=self.minimum_completion_rate,
        )


@dataclass(frozen=True)
class EffectiveStrategy:
    method: str
    aggregation: str
    proximal_mu: float

    def as_wire(self) -> FlStrategy:
        return FlStrategy(
            method=self.method,
            aggregation=self.aggregation,
            methodParameters={"proximalMu": self.proximal_mu},
        )


@dataclass(frozen=True)
class EffectiveReportAfter:
    count: int
    unit: str

    def as_wire(self) -> FlReportAfter:
        return FlReportAfter(count=self.count, unit=self.unit)


@dataclass(frozen=True)
class LocalContractDefaults:
    policy: FlPolicy | None = None
    strategy: FlStrategy | None = None
    report_after: FlReportAfter | None = None


@dataclass(frozen=True)
class EffectiveNodeContract:
    nf_instance_id: str
    policy: EffectivePolicy
    strategy: EffectiveStrategy
    report_after: EffectiveReportAfter
    explicit_children: tuple[FlTopologyNode, ...]


@dataclass
class CandidateRecord:
    nf_instance_id: str
    instruction: FlTopologyNode
    status_timestamp: datetime
    resolved: ResolvedNode | None = None
    status: CandidateRelationshipStatus = CandidateRelationshipStatus.UNCONFIRMED
    status_cause: str | None = None
    resource_location: str = ""
    child_report: FlTopologyReport | None = None


@dataclass(frozen=True)
class EstablishmentIntent:
    nf_instance_id: str
    role: NodeRole
    target: ResolvedNode | None
    instruction: FlTopologyNode


@dataclass(frozen=True)
class RoundSelection:
    participant_nf_instance_ids: tuple[str, ...]


def _policy_violations(
    node: FlTopologyNode, defaults: LocalContractDefaults
) -> tuple[dict[str, object], list[InvalidParameter]]:
    """The node's policy values (its own, else the local default) and what is wrong with them."""
    wire_policy = node.policy
    default_policy = defaults.policy
    values: dict[str, object] = {}
    for name in (
        "selection_method",
        "minimum_available_nodes",
        "fraction_train",
        "minimum_train_nodes",
        "accept_failures",
        "minimum_completion_rate",
    ):
        value = getattr(wire_policy, name) if wire_policy is not None else None
        if value is None and default_policy is not None:
            value = getattr(default_policy, name)
        values[name] = value
    required = (
        ("policy.selectionMethod", "selection_method"),
        ("policy.minAvailableNodes", "minimum_available_nodes"),
        ("policy.fractionTrain", "fraction_train"),
        ("policy.minTrainNodes", "minimum_train_nodes"),
        ("policy.acceptFailures", "accept_failures"),
    )
    violations = [
        InvalidParameter(path, "has no protocol value or local default")
        for path, name in required
        if values[name] is None
    ]
    if wire_policy is not None and wire_policy.allow_additional_candidates is True:
        violations.append(
            InvalidParameter(
                "policy.allowAdditionalCandidates",
                "additional candidate discovery is not supported",
            )
        )
    if values["selection_method"] not in {None, "priority", "random"}:
        violations.append(
            InvalidParameter("policy.selectionMethod", "has no supported local executor")
        )
    minimum_available = values["minimum_available_nodes"]
    minimum_train = values["minimum_train_nodes"]
    if (
        minimum_available is not None
        and minimum_train is not None
        and minimum_available < minimum_train
    ):
        violations.append(
            InvalidParameter("policy.minAvailableNodes", "must be >= minTrainNodes")
        )
    if values["accept_failures"] is True and values["minimum_completion_rate"] is None:
        violations.append(
            InvalidParameter(
                "policy.minCompletionRate", "is required when acceptFailures is true"
            )
        )
    if values["minimum_completion_rate"] is None:
        values["minimum_completion_rate"] = 1.0
    return values, violations


def _strategy_and_report_violations(
    node: FlTopologyNode, defaults: LocalContractDefaults, role: LocalExecutionRole
) -> tuple[FlStrategy | None, FlReportAfter | None, list[InvalidParameter]]:
    violations: list[InvalidParameter] = []
    strategy = node.strategy or defaults.strategy
    if strategy is None:
        violations.append(InvalidParameter("strategy", "has no protocol value or local default"))
    else:
        if strategy.method != "fedProx":
            violations.append(InvalidParameter("strategy.method", "has no supported executor"))
        if strategy.aggregation != "sampleWeighted":
            violations.append(
                InvalidParameter("strategy.aggregation", "has no supported executor")
            )
    report_after = node.report_after or defaults.report_after
    if report_after is None:
        violations.append(
            InvalidParameter("reportAfter", "has no protocol value or local default")
        )
    else:
        expected_unit = "epoch" if role is LocalExecutionRole.LEAF else "round"
        if report_after.unit != expected_unit:
            violations.append(
                InvalidParameter(
                    "reportAfter.unit",
                    f"must be {expected_unit} for the receiving local role",
                )
            )
    return strategy, report_after, violations


def resolve_effective_node_contract(
    node: FlTopologyNode,
    *,
    role: LocalExecutionRole,
    defaults: LocalContractDefaults,
) -> EffectiveNodeContract:
    values, violations = _policy_violations(node, defaults)
    strategy, report_after, more = _strategy_and_report_violations(node, defaults, role)
    violations.extend(more)
    if violations:
        raise RequirementsError(violations)
    assert strategy is not None
    assert report_after is not None
    return EffectiveNodeContract(
        nf_instance_id=normalize_nf_instance_id(node.nf_instance_id),
        policy=EffectivePolicy(
            selection_method=values["selection_method"],
            minimum_available_nodes=values["minimum_available_nodes"],
            fraction_train=values["fraction_train"],
            minimum_train_nodes=values["minimum_train_nodes"],
            accept_failures=values["accept_failures"],
            minimum_completion_rate=values["minimum_completion_rate"],
        ),
        strategy=EffectiveStrategy(
            method=strategy.method,
            aggregation=strategy.aggregation,
            proximal_mu=strategy.method_parameters.proximal_mu,
        ),
        report_after=EffectiveReportAfter(
            count=report_after.count,
            unit=report_after.unit,
        ),
        explicit_children=tuple(
            child.model_copy(deep=True) for child in node.children or ()
        ),
    )


class CandidatePool:
    """The explicit children of one node and the state of each child relationship."""

    def __init__(
        self,
        contract: EffectiveNodeContract,
        *,
        random_source: random.Random | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._contract = contract
        self._random = random_source or random.Random()
        self._clock = clock or (lambda: datetime.now(UTC))
        self._lock = threading.RLock()
        self._records: dict[str, CandidateRecord] = {}
        for child in contract.explicit_children:
            nf_id = normalize_nf_instance_id(child.nf_instance_id)
            self._records[nf_id] = CandidateRecord(
                nf_instance_id=nf_id,
                instruction=child.model_copy(deep=True),
                status_timestamp=self._clock(),
            )

    @property
    def contract(self) -> EffectiveNodeContract:
        with self._lock:
            return self._contract

    def records(self) -> tuple[CandidateRecord, ...]:
        with self._lock:
            return tuple(self._copy_record(self._records[key]) for key in sorted(self._records))

    def set_resolved(self, node: ResolvedNode) -> None:
        nf_id = normalize_nf_instance_id(node.nf_instance_id)
        with self._lock:
            record = self._required_locked(nf_id)
            if node.role is not _required_child_role(record.instruction):
                raise ValueError("resolved candidate role does not match child instruction")
            record.resolved = node

    def resolve_establishment_intent(
        self,
        intent: EstablishmentIntent,
        node: ResolvedNode,
    ) -> EstablishmentIntent:
        nf_id = normalize_nf_instance_id(node.nf_instance_id)
        with self._lock:
            record = self._required_locked(nf_id)
            if (
                intent.nf_instance_id != nf_id
                or record.status is not CandidateRelationshipStatus.DEPLOYING
            ):
                raise RuntimeError("candidate establishment intent is not deploying")
            if node.role is not intent.role:
                raise ValueError("resolved candidate role does not match establishment intent")
            record.resolved = node
            return EstablishmentIntent(
                nf_instance_id=intent.nf_instance_id,
                role=intent.role,
                target=node,
                instruction=intent.instruction.model_copy(deep=True),
            )

    def fail_relationship(
        self,
        nf_instance_id: str,
        *,
        cause: str | CandidateStatusCause,
    ) -> None:
        nf_id = normalize_nf_instance_id(nf_instance_id)
        cause_value = cause.value if isinstance(cause, CandidateStatusCause) else cause
        with self._lock:
            record = self._required_locked(nf_id)
            self._transition_locked(record, CandidateRelationshipStatus.FAILED, cause_value)

    def next_establishment_intents(self, capacity: int) -> tuple[EstablishmentIntent, ...]:
        if capacity <= 0:
            return ()
        with self._lock:
            eligible = [
                record
                for record in self._records.values()
                if record.instruction.enabled is not False
                and record.status is CandidateRelationshipStatus.UNCONFIRMED
            ]
            intents = []
            for record in self._ordered(eligible)[:capacity]:
                self._transition_locked(record, CandidateRelationshipStatus.DEPLOYING)
                intents.append(
                    EstablishmentIntent(
                        nf_instance_id=record.nf_instance_id,
                        role=_required_child_role(record.instruction),
                        target=record.resolved,
                        instruction=record.instruction.model_copy(deep=True),
                    )
                )
            return tuple(intents)

    def complete_establishment(
        self,
        nf_instance_id: str,
        *,
        resource_location: str = "",
        failure_cause: str | CandidateStatusCause | None = None,
    ) -> bool:
        nf_id = normalize_nf_instance_id(nf_instance_id)
        with self._lock:
            record = self._required_locked(nf_id)
            if record.status is not CandidateRelationshipStatus.DEPLOYING:
                return False
            if failure_cause is None:
                record.resource_location = resource_location
                self._transition_locked(record, CandidateRelationshipStatus.ACTIVE)
            else:
                self._transition_locked(
                    record,
                    CandidateRelationshipStatus.FAILED,
                    str(failure_cause),
                )
            return True

    def ready(self) -> bool:
        with self._lock:
            active = self._active_locked()
            return (
                len(active) >= self._contract.policy.minimum_available_nodes
                and len(active) >= self._contract.policy.minimum_train_nodes
            )

    def select_round(self) -> RoundSelection:
        with self._lock:
            active = self._active_locked()
            if (
                len(active) < self._contract.policy.minimum_available_nodes
                or len(active) < self._contract.policy.minimum_train_nodes
            ):
                raise RuntimeError("candidate pool is not ready for a training round")
            count = min(
                len(active),
                max(
                    math.floor(len(active) * self._contract.policy.fraction_train),
                    self._contract.policy.minimum_train_nodes,
                ),
            )
            selected = self._ordered(active)[:count]
            return RoundSelection(
                participant_nf_instance_ids=tuple(
                    sorted(record.nf_instance_id for record in selected)
                ),
            )

    def attach_child_report(
        self,
        nf_instance_id: str,
        report: FlTopologyReport,
    ) -> None:
        nf_id = normalize_nf_instance_id(nf_instance_id)
        if normalize_nf_instance_id(report.nf_instance_id) != nf_id:
            raise ValueError("child report identity does not match candidate")
        with self._lock:
            record = self._required_locked(nf_id)
            record.child_report = report.model_copy(deep=True)

    def snapshot(self) -> FlTopologyReport:
        with self._lock:
            children = []
            for nf_id in sorted(self._records):
                record = self._records[nf_id]
                nested = (
                    tuple(record.child_report.children or ())
                    if record.child_report is not None
                    else ()
                )
                value = {
                    "nfInstanceId": nf_id,
                    "status": record.status.value,
                    "statusTimestamp": _timestamp(record.status_timestamp),
                }
                if record.status_cause is not None:
                    value["statusCause"] = record.status_cause
                if record.child_report is not None:
                    if record.child_report.policy is not None:
                        value["policy"] = record.child_report.policy
                    if record.child_report.strategy is not None:
                        value["strategy"] = record.child_report.strategy
                    if record.child_report.report_after is not None:
                        value["reportAfter"] = record.child_report.report_after
                if nested:
                    value["children"] = list(nested)
                children.append(FlTopologyReportNode.model_validate(value))
            return FlTopologyReport(
                nfInstanceId=self._contract.nf_instance_id,
                policy=self._contract.policy.as_wire(),
                strategy=self._contract.strategy.as_wire(),
                reportAfter=self._contract.report_after.as_wire(),
                children=children or None,
            )

    def _active_locked(self) -> list[CandidateRecord]:
        return [
            record
            for record in self._records.values()
            if record.status is CandidateRelationshipStatus.ACTIVE
        ]

    def _ordered(self, records: list[CandidateRecord]) -> list[CandidateRecord]:
        values = list(records)
        if self._contract.policy.selection_method == "priority":
            values.sort(
                key=lambda record: (-(record.instruction.priority or 0), record.nf_instance_id)
            )
        else:
            self._random.shuffle(values)
        return values

    def _transition_locked(
        self,
        record: CandidateRecord,
        status: CandidateRelationshipStatus,
        cause: str | None = None,
    ) -> None:
        if record.status is status and record.status_cause == cause:
            return
        record.status = status
        record.status_cause = cause
        record.status_timestamp = self._clock()

    def _required_locked(self, nf_instance_id: str) -> CandidateRecord:
        try:
            return self._records[nf_instance_id]
        except KeyError as error:
            raise KeyError(nf_instance_id) from error

    @staticmethod
    def _copy_record(record: CandidateRecord) -> CandidateRecord:
        return CandidateRecord(
            nf_instance_id=record.nf_instance_id,
            instruction=record.instruction.model_copy(deep=True),
            status_timestamp=record.status_timestamp,
            resolved=record.resolved,
            status=record.status,
            status_cause=record.status_cause,
            resource_location=record.resource_location,
            child_report=(
                record.child_report.model_copy(deep=True)
                if record.child_report is not None
                else None
            ),
        )


def _timestamp(value: datetime) -> str:
    normalized = value.astimezone(UTC).isoformat(timespec="milliseconds")
    return normalized.replace("+00:00", "Z")


def _required_child_role(instruction: FlTopologyNode) -> NodeRole:
    if instruction.children or instruction.policy is not None:
        return NodeRole.BRANCH
    return NodeRole.LEAF
