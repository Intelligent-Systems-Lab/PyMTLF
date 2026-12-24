from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol
from uuid import UUID

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

from py_mtlf.wire.fl_topology import (
    FlPolicy,
    FlReportAfter,
    FlStrategy,
    FlTopologyNode,
    FlTopologyReport,
)
from py_mtlf.wire.ml_model_training import DCCFEvent


class TopologyConfigurationError(ValueError):
    pass


class TopologyContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _normalize_uuid4(value: str, name: str) -> str:
    try:
        parsed = UUID(value)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a UUIDv4") from error
    if parsed.version != 4 or str(parsed) != value:
        raise ValueError(f"{name} must be a UUIDv4")
    return str(parsed)


class StaticTopologyPolicy(FlPolicy):
    minimum_available_nodes: int | None = Field(
        default=None,
        validation_alias="min_available_nodes",
        serialization_alias="minAvailableNodes",
        ge=1,
    )
    minimum_train_nodes: int | None = Field(
        default=None,
        validation_alias="min_train_nodes",
        serialization_alias="minTrainNodes",
        ge=1,
    )
    minimum_completion_rate: float | None = Field(
        default=None,
        validation_alias="min_completion_rate",
        serialization_alias="minCompletionRate",
        gt=0,
        le=1,
    )
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        strict=True,
    )

    @model_validator(mode="after")
    def validate_complete_policy(self) -> StaticTopologyPolicy:
        required = {
            "allow_additional_candidates": self.allow_additional_candidates,
            "additional_candidate_priority": self.additional_candidate_priority,
            "selection_method": self.selection_method,
            "minimum_available_nodes": self.minimum_available_nodes,
            "fraction_train": self.fraction_train,
            "minimum_train_nodes": self.minimum_train_nodes,
            "accept_failures": self.accept_failures,
            "minimum_completion_rate": self.minimum_completion_rate,
        }
        missing = sorted(name for name, value in required.items() if value is None)
        if missing:
            raise ValueError(
                "static topology policy requires: " + ", ".join(missing)
            )
        if self.selection_method not in {"priority", "random"}:
            raise ValueError("selection_method must be priority or random")
        if self.minimum_available_nodes < self.minimum_train_nodes:
            raise ValueError("min_available_nodes must be >= min_train_nodes")
        return self


class StaticTopologyStrategy(FlStrategy):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        strict=True,
    )

    @model_validator(mode="after")
    def validate_supported_strategy(self) -> StaticTopologyStrategy:
        if self.aggregation != "sampleWeighted":
            raise ValueError("aggregation must be sampleWeighted")
        return self


class StaticTopologyReportAfter(FlReportAfter):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        strict=True,
    )


class StaticTopologyLeaf(TopologyContractModel):
    nf_instance_id: str
    enabled: StrictBool = True
    priority: int = Field(default=0, ge=0, strict=True)
    report_after: StaticTopologyReportAfter | None = None

    @field_validator("nf_instance_id")
    @classmethod
    def validate_nf_instance_id(cls, value: str) -> str:
        return _normalize_uuid4(value, "Leaf NF instance ID")

    @model_validator(mode="after")
    def validate_leaf_instruction(self) -> StaticTopologyLeaf:
        if self.enabled and self.report_after is None:
            raise ValueError("enabled Leaf requires report_after")
        if self.report_after is not None and self.report_after.unit != "epoch":
            raise ValueError("Leaf report_after unit must be epoch")
        return self


class StaticTopologyBranch(TopologyContractModel):
    nf_instance_id: str
    enabled: StrictBool = True
    priority: int = Field(default=0, ge=0, strict=True)
    report_after: StaticTopologyReportAfter | None = None

    @field_validator("nf_instance_id")
    @classmethod
    def validate_nf_instance_id(cls, value: str) -> str:
        return _normalize_uuid4(value, "Branch NF instance ID")

    @model_validator(mode="after")
    def validate_branch_instruction(self) -> StaticTopologyBranch:
        if self.enabled and self.report_after is None:
            raise ValueError("enabled Branch requires report_after")
        if self.report_after is not None and (
            self.report_after.unit != "round" or self.report_after.count != 1
        ):
            raise ValueError("Branch report_after must be one round")
        return self


class StaticTopologyBranchGroup(TopologyContractModel):
    """A group of Leaves under one of its Branch candidates, or directly under the Root.

    A group without Branches has no policy (that is the Branch's, and there is no Branch to
    read it); its enabled Leaves are direct children of the Root (unification design 1.4).
    """

    branches: tuple[StaticTopologyBranch, ...] = ()
    policy: StaticTopologyPolicy | None = None
    strategy: StaticTopologyStrategy
    leaves: tuple[StaticTopologyLeaf, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_group(self) -> StaticTopologyBranchGroup:
        branch_ids = tuple(branch.nf_instance_id for branch in self.branches)
        if len(branch_ids) != len(set(branch_ids)):
            raise ValueError("Branch candidate NF instance IDs must be unique")
        leaf_ids = tuple(leaf.nf_instance_id for leaf in self.leaves)
        if len(leaf_ids) != len(set(leaf_ids)):
            raise ValueError("Leaf NF instance IDs must be unique within a branch group")
        if set(branch_ids).intersection(leaf_ids):
            raise ValueError("Branch and Leaf NF instance IDs must be distinct")
        if not self.branches:
            if self.policy is not None:
                raise ValueError("a group without a Branch takes no policy")
            return self
        if self.policy is None:
            raise ValueError("a branch group requires a policy")
        if not any(branch.enabled for branch in self.branches):
            raise ValueError("branch group requires an enabled Branch candidate")
        if self.policy.selection_method == "priority" and any(
            leaf.enabled and "priority" not in leaf.model_fields_set
            for leaf in self.leaves
        ):
            raise ValueError(
                "enabled Leaf candidates require priority for priority selection"
            )
        if self.policy.allow_additional_candidates:
            raise ValueError("Branch group policy does not support additional Leaf discovery")
        enabled_leaves = sum(leaf.enabled for leaf in self.leaves)
        if (
            self.policy.minimum_available_nodes > enabled_leaves
            or self.policy.minimum_train_nodes > enabled_leaves
        ):
            raise ValueError("branch group policy exceeds enabled explicit Leaves")
        return self


class StaticTopologyFile(TopologyContractModel):
    on_branch_failure: Literal["replace_branch", "reparent_leaves_to_root"] | None = None
    policy: StaticTopologyPolicy
    strategy: StaticTopologyStrategy
    branch_groups: tuple[StaticTopologyBranchGroup, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_tree_identities(self) -> StaticTopologyFile:
        branch_ids = tuple(
            branch.nf_instance_id
            for group in self.branch_groups
            for branch in group.branches
        )
        if len(branch_ids) != len(set(branch_ids)):
            raise ValueError("Branch NF instance IDs must be globally unique")
        leaf_ids = tuple(
            leaf.nf_instance_id
            for group in self.branch_groups
            for leaf in group.leaves
        )
        if len(leaf_ids) != len(set(leaf_ids)):
            raise ValueError("Leaf NF instance IDs must be globally unique")
        if set(branch_ids).intersection(leaf_ids):
            raise ValueError("Branch and Leaf NF instance IDs must be distinct")
        if self.policy.allow_additional_candidates:
            raise ValueError("Root policy does not support additional Branch discovery")
        if (self.on_branch_failure is None) == bool(branch_ids):
            raise ValueError("on_branch_failure is required when, and only when, a Branch exists")
        direct_leaves = [
            leaf for group in self.branch_groups if not group.branches for leaf in group.leaves
        ]
        if self.policy.selection_method == "priority" and (
            any(
                branch.enabled and "priority" not in branch.model_fields_set
                for group in self.branch_groups
                for branch in group.branches
            )
            or any(
                leaf.enabled and "priority" not in leaf.model_fields_set for leaf in direct_leaves
            )
        ):
            raise ValueError(
                "enabled Branch and direct Leaf candidates require priority for priority selection"
            )
        children = sum(
            any(branch.enabled for branch in group.branches) for group in self.branch_groups
        ) + sum(leaf.enabled for leaf in direct_leaves)
        if (
            self.policy.minimum_available_nodes > children
            or self.policy.minimum_train_nodes > children
        ):
            raise ValueError("Root policy exceeds the configured direct children")
        return self


class TopologyBranchGroupAssignment(TopologyContractModel):
    branches: tuple[StaticTopologyBranch, ...] = ()
    policy: StaticTopologyPolicy | None = None
    strategy: StaticTopologyStrategy
    leaves: tuple[StaticTopologyLeaf, ...] = Field(min_length=1)


class TopologyAssignment(TopologyContractModel):
    root_nf_instance_id: str
    on_branch_failure: Literal["replace_branch", "reparent_leaves_to_root"] | None
    policy: StaticTopologyPolicy
    strategy: StaticTopologyStrategy
    branch_groups: tuple[TopologyBranchGroupAssignment, ...] = Field(min_length=1)


@dataclass(frozen=True)
class DataScope:
    """What a direct child of the Root is asked to take data from, in place of the model's own."""

    ml_event_filter: dict
    target_ue: dict | None


@dataclass(frozen=True)
class TopologyPlan:
    """One process's assignment and the data requirement of its direct children."""

    assignment: TopologyAssignment
    data_event: DCCFEvent
    data_scopes: Mapping[str, DataScope] = field(default_factory=dict)  # by direct child


class TopologySource(Protocol):
    """Where a hierarchical process's topology comes from: the file or the tracking areas."""

    def plan(
        self, *, root_nf_instance_id: str, ml_event: str, model_interoperability: str
    ) -> TopologyPlan: ...


class StaticTopology:
    def __init__(self, topology: StaticTopologyFile) -> None:
        self._topology = topology

    @classmethod
    def load(cls, path: str | Path) -> StaticTopology:
        topology_path = Path(path)
        try:
            with topology_path.open(encoding="utf-8") as stream:
                raw = yaml.safe_load(stream)
        except (OSError, yaml.YAMLError) as error:
            raise TopologyConfigurationError(
                f"failed to read static topology: {topology_path}"
            ) from error
        if not isinstance(raw, dict):
            raise TopologyConfigurationError("static topology must be a YAML mapping")
        return cls(StaticTopologyFile.model_validate(raw))

    def plan(
        self, *, root_nf_instance_id: str, ml_event: str, model_interoperability: str
    ) -> TopologyPlan:
        """The file's assignment; every child is asked for the model's own data."""
        del model_interoperability
        return TopologyPlan(
            self.build(root_nf_instance_id=root_nf_instance_id), DCCFEvent(nwdafEvent=ml_event)
        )

    def build(self, *, root_nf_instance_id: str) -> TopologyAssignment:
        root_id = _normalize_uuid4(root_nf_instance_id, "containing Root NF instance ID")
        assigned_ids = {
            branch.nf_instance_id
            for group in self._topology.branch_groups
            for branch in group.branches
        } | {
            leaf.nf_instance_id
            for group in self._topology.branch_groups
            for leaf in group.leaves
        }
        if root_id in assigned_ids:
            raise TopologyConfigurationError(
                "containing Root NF instance ID must not appear in the topology assignment"
            )
        branch_groups = tuple(
            TopologyBranchGroupAssignment(
                branches=tuple(
                    branch.model_copy(deep=True)
                    for branch in sorted(
                        group.branches,
                        key=lambda item: item.nf_instance_id,
                    )
                ),
                policy=group.policy.model_copy(deep=True) if group.policy else None,
                strategy=group.strategy.model_copy(deep=True),
                leaves=tuple(
                    leaf.model_copy(deep=True)
                    for leaf in sorted(
                        group.leaves,
                        key=lambda item: item.nf_instance_id,
                    )
                ),
            )
            for group in sorted(
                self._topology.branch_groups,
                key=lambda item: (
                    tuple(sorted(branch.nf_instance_id for branch in item.branches)),
                    tuple(sorted(leaf.nf_instance_id for leaf in item.leaves)),
                ),
            )
        )
        return TopologyAssignment(
            root_nf_instance_id=root_id,
            on_branch_failure=self._topology.on_branch_failure,
            policy=self._topology.policy.model_copy(deep=True),
            strategy=self._topology.strategy.model_copy(deep=True),
            branch_groups=branch_groups,
        )


def _wire[T](model_type: type[T], value) -> T:
    return model_type.model_validate(value.model_dump(by_alias=True, mode="json"))


def leaf_node(group: TopologyBranchGroupAssignment, leaf: StaticTopologyLeaf) -> FlTopologyNode:
    """The flTopology of a Leaf edge: its priority, the group's strategy and its epochs."""
    return FlTopologyNode(
        nfInstanceId=leaf.nf_instance_id,
        enabled=leaf.enabled,
        priority=leaf.priority,
        strategy=_wire(FlStrategy, group.strategy),
        reportAfter=_wire(FlReportAfter, leaf.report_after) if leaf.report_after else None,
    )


def branch_node(
    group: TopologyBranchGroupAssignment, branch: StaticTopologyBranch
) -> FlTopologyNode:
    """The flTopology subtree of a Branch edge: the group's policy and Leaves below it."""
    return FlTopologyNode(
        nfInstanceId=branch.nf_instance_id,
        enabled=branch.enabled,
        priority=branch.priority,
        policy=_wire(FlPolicy, group.policy),
        strategy=_wire(FlStrategy, group.strategy),
        reportAfter=_wire(FlReportAfter, branch.report_after) if branch.report_after else None,
        children=[leaf_node(group, leaf) for leaf in group.leaves],
    )


def active_children(report: FlTopologyReport | None) -> tuple[str, ...]:
    """The NF instance IDs of the ACTIVE children in a topology report."""
    if report is None:
        return ()
    return tuple(
        sorted(child.nf_instance_id for child in report.children or () if child.status == "ACTIVE")
    )


def realized_child(report: FlTopologyReport) -> dict[str, object]:
    """A report as the realized topology records it: the ACTIVE nodes below it."""

    def confirmed(nodes) -> list[dict[str, object]]:
        return [
            {"nfInstanceId": node.nf_instance_id, "children": confirmed(node.children or ())}
            for node in nodes
            if node.status == "ACTIVE"
        ]

    return {"nfInstanceId": report.nf_instance_id, "children": confirmed(report.children or ())}


def branch_report_violation(
    group: TopologyBranchGroupAssignment, branch_nf_instance_id: str, report: FlTopologyReport
) -> str:
    """Why a Branch's preparation report does not fit its group; empty when it does."""
    if report.nf_instance_id != branch_nf_instance_id:
        return "Branch topology report identity does not match"
    children = active_children(report)
    configured = {leaf.nf_instance_id for leaf in group.leaves if leaf.enabled}
    if not set(children).issubset(configured):
        return "Branch topology report contains an unassigned active child"
    policy = group.policy
    if len(children) < policy.minimum_available_nodes or len(children) < policy.minimum_train_nodes:
        return "Branch topology report does not satisfy its configured policy"
    return ""
