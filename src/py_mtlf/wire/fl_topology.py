"""Project-defined hierarchical FL extension of Model Training (candidate schema).

The fields are negotiated with supported feature 3 (HierarchicalFLOrch). Their
rules live here so the receiving PyMTLF enforces them; Go forwards them unchanged.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import ConfigDict, Field, StrictBool, field_validator

from py_mtlf.wire.features import HIERARCHICAL_FL_ORCHESTRATION_FEATURE, includes_feature
from py_mtlf.wire.reporting import StandardModel
from py_mtlf.wire.training_errors import (
    InvalidMessageError,
    InvalidParameter,
    RequirementsError,
)

CANDIDATE_TOPOLOGY_MAX_DEPTH = 16
CANDIDATE_TOPOLOGY_MAX_NODES = 1024
_RFC3339_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)


class StrictCandidateModel(StandardModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, strict=True)


def reject_explicit_null(value):
    if value is None:
        raise ValueError("null is not allowed")
    return value


class FlPolicy(StrictCandidateModel):
    allow_additional_candidates: bool | None = Field(
        default=None,
        alias="allowAdditionalCandidates",
    )
    additional_candidate_priority: int | None = Field(
        default=None,
        alias="additionalCandidatePriority",
        ge=0,
    )
    selection_method: str | None = Field(default=None, alias="selectionMethod")
    minimum_available_nodes: int | None = Field(
        default=None,
        alias="minAvailableNodes",
        ge=1,
    )
    fraction_train: float | None = Field(
        default=None,
        alias="fractionTrain",
        gt=0,
        le=1,
    )
    minimum_train_nodes: int | None = Field(
        default=None,
        alias="minTrainNodes",
        ge=1,
    )
    accept_failures: bool | None = Field(default=None, alias="acceptFailures")
    minimum_completion_rate: float | None = Field(
        default=None,
        alias="minCompletionRate",
        gt=0,
        le=1,
    )

    _reject_nulls = field_validator(
        "allow_additional_candidates",
        "additional_candidate_priority",
        "selection_method",
        "minimum_available_nodes",
        "fraction_train",
        "minimum_train_nodes",
        "accept_failures",
        "minimum_completion_rate",
        mode="before",
    )(reject_explicit_null)


class FedProxParameters(StrictCandidateModel):
    proximal_mu: float = Field(alias="proximalMu", ge=0)


class FlStrategy(StrictCandidateModel):
    method: Literal["fedProx"]
    aggregation: str = Field(min_length=1)
    method_parameters: FedProxParameters = Field(alias="methodParameters")


class FlReportAfter(StrictCandidateModel):
    count: int = Field(ge=1)
    unit: str = Field(min_length=1)


class FlTopologyNode(StrictCandidateModel):
    nf_instance_id: str = Field(min_length=1, alias="nfInstanceId")
    enabled: bool | None = None
    priority: int | None = Field(default=None, ge=0)
    policy: FlPolicy | None = None
    strategy: FlStrategy | None = None
    report_after: FlReportAfter | None = Field(default=None, alias="reportAfter")
    retained_result_request: StrictBool | None = Field(
        default=None,
        alias="retainedResultReq",
    )
    children: list[FlTopologyNode] | None = Field(default=None, min_length=1)

    _reject_nulls = field_validator(
        "enabled",
        "priority",
        "policy",
        "strategy",
        "report_after",
        "retained_result_request",
        "children",
        mode="before",
    )(reject_explicit_null)


class FlTopologyReportNode(StrictCandidateModel):
    nf_instance_id: str = Field(min_length=1, alias="nfInstanceId")
    status: str = Field(min_length=1)
    status_timestamp: str = Field(min_length=1, alias="statusTimestamp")
    status_cause: str | None = Field(default=None, alias="statusCause")
    policy: FlPolicy | None = None
    strategy: FlStrategy | None = None
    report_after: FlReportAfter | None = Field(default=None, alias="reportAfter")
    children: list[FlTopologyReportNode] | None = Field(default=None, min_length=1)

    _reject_nulls = field_validator(
        "status_cause",
        "policy",
        "strategy",
        "report_after",
        "children",
        mode="before",
    )(reject_explicit_null)


class FlTopologyReport(StrictCandidateModel):
    nf_instance_id: str = Field(min_length=1, alias="nfInstanceId")
    policy: FlPolicy | None = None
    strategy: FlStrategy | None = None
    report_after: FlReportAfter | None = Field(default=None, alias="reportAfter")
    children: list[FlTopologyReportNode] | None = Field(default=None, min_length=1)

    _reject_nulls = field_validator(
        "policy",
        "strategy",
        "report_after",
        "children",
        mode="before",
    )(reject_explicit_null)


class FlPolicyPatch(StrictCandidateModel):
    allow_additional_candidates: bool | None = Field(
        default=None,
        alias="allowAdditionalCandidates",
    )
    additional_candidate_priority: int | None = Field(
        default=None,
        alias="additionalCandidatePriority",
        ge=0,
    )
    selection_method: str | None = Field(default=None, alias="selectionMethod")
    minimum_available_nodes: int | None = Field(
        default=None,
        alias="minAvailableNodes",
        ge=1,
    )
    fraction_train: float | None = Field(
        default=None,
        alias="fractionTrain",
        gt=0,
        le=1,
    )
    minimum_train_nodes: int | None = Field(
        default=None,
        alias="minTrainNodes",
        ge=1,
    )
    accept_failures: bool | None = Field(default=None, alias="acceptFailures")
    minimum_completion_rate: float | None = Field(
        default=None,
        alias="minCompletionRate",
        gt=0,
        le=1,
    )


class FedProxParametersPatch(StrictCandidateModel):
    proximal_mu: float | None = Field(default=None, alias="proximalMu", ge=0)


class FlStrategyPatch(StrictCandidateModel):
    method: Literal["fedProx"] | None = None
    aggregation: str | None = Field(default=None, min_length=1)
    method_parameters: FedProxParametersPatch | None = Field(
        default=None,
        alias="methodParameters",
    )


class FlReportAfterPatch(StrictCandidateModel):
    count: int | None = Field(default=None, ge=1)
    unit: str | None = Field(default=None, min_length=1)


class FlTopologyNodePatch(StrictCandidateModel):
    nf_instance_id: str | None = Field(default=None, min_length=1, alias="nfInstanceId")
    enabled: bool | None = None
    priority: int | None = Field(default=None, ge=0)
    policy: FlPolicyPatch | None = None
    strategy: FlStrategyPatch | None = None
    report_after: FlReportAfterPatch | None = Field(default=None, alias="reportAfter")
    retained_result_request: StrictBool | None = Field(
        default=None,
        alias="retainedResultReq",
    )
    children: list[FlTopologyNode] | None = Field(default=None, min_length=1)


def candidate_invalid(path: str, reason: str) -> InvalidMessageError:
    return InvalidMessageError([InvalidParameter(path, reason)])


def _canonical_nf_instance_id(value: str, path: str) -> str:
    try:
        return str(UUID(value))
    except (AttributeError, TypeError, ValueError) as error:
        raise candidate_invalid(path, "must be a UUID") from error


def same_nf_instance_id(first: str, second: str) -> bool:
    try:
        return UUID(first) == UUID(second)
    except (AttributeError, TypeError, ValueError):
        return False


def _validate_policy(
    policy: FlPolicy | None,
    children: list[FlTopologyNode] | None,
    path: str,
    children_path: str,
) -> None:
    if policy is None:
        return
    if (
        policy.minimum_available_nodes is not None
        and policy.minimum_train_nodes is not None
        and policy.minimum_available_nodes < policy.minimum_train_nodes
    ):
        raise candidate_invalid(path + ".minAvailableNodes", "must be at least minTrainNodes")
    if policy.selection_method == "priority":
        for index, child in enumerate(children or ()):
            if child.enabled is not False and child.priority is None:
                raise candidate_invalid(
                    f"{children_path}[{index}].priority",
                    "is required for an enabled child when selectionMethod is priority",
                )


def _validate_strategy(strategy: FlStrategy | None, path: str) -> None:
    if strategy is not None and not strategy.aggregation.strip():
        raise candidate_invalid(path + ".aggregation", "is required")


def _validate_report_after(value: FlReportAfter | None, path: str) -> None:
    if value is not None and not value.unit.strip():
        raise candidate_invalid(path + ".unit", "is required")


def _validate_rfc3339(value: str, path: str) -> None:
    if _RFC3339_PATTERN.fullmatch(value) is None:
        raise candidate_invalid(path, "must be an RFC3339 date-time")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise candidate_invalid(path, "must be an RFC3339 date-time") from error
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise candidate_invalid(path, "must be an RFC3339 date-time")


def validate_topology(node: FlTopologyNode | None, path: str) -> None:
    if node is None:
        return
    seen: set[str] = set()
    count = 0

    def walk(item: FlTopologyNode, item_path: str, depth: int) -> None:
        nonlocal count
        if depth > CANDIDATE_TOPOLOGY_MAX_DEPTH:
            raise candidate_invalid(item_path, "exceeds the maximum topology depth")
        count += 1
        if count > CANDIDATE_TOPOLOGY_MAX_NODES:
            raise candidate_invalid(item_path, "exceeds the maximum topology node count")
        identity = _canonical_nf_instance_id(item.nf_instance_id, item_path + ".nfInstanceId")
        if identity in seen:
            raise candidate_invalid(
                item_path + ".nfInstanceId",
                "must be unique within the subtree",
            )
        seen.add(identity)
        if item.retained_result_request is True and item.enabled is False:
            raise candidate_invalid(
                item_path + ".retainedResultReq",
                "cannot be true when the node is disabled",
            )
        _validate_policy(item.policy, item.children, item_path + ".policy", item_path + ".children")
        _validate_strategy(item.strategy, item_path + ".strategy")
        _validate_report_after(item.report_after, item_path + ".reportAfter")
        for index, child in enumerate(item.children or ()):
            walk(child, f"{item_path}.children[{index}]", depth + 1)

    walk(node, path, 1)


def validate_topology_report(report: FlTopologyReport | None, path: str) -> None:
    if report is None:
        return
    seen = {_canonical_nf_instance_id(report.nf_instance_id, path + ".nfInstanceId")}
    count = 1
    _validate_policy(report.policy, None, path + ".policy", path + ".children")
    _validate_strategy(report.strategy, path + ".strategy")
    _validate_report_after(report.report_after, path + ".reportAfter")

    def walk(item: FlTopologyReportNode, item_path: str, depth: int) -> None:
        nonlocal count
        if depth > CANDIDATE_TOPOLOGY_MAX_DEPTH:
            raise candidate_invalid(item_path, "exceeds the maximum topology depth")
        count += 1
        if count > CANDIDATE_TOPOLOGY_MAX_NODES:
            raise candidate_invalid(item_path, "exceeds the maximum topology node count")
        identity = _canonical_nf_instance_id(item.nf_instance_id, item_path + ".nfInstanceId")
        if identity in seen:
            raise candidate_invalid(
                item_path + ".nfInstanceId",
                "must be unique within the subtree",
            )
        seen.add(identity)
        if not item.status.strip():
            raise candidate_invalid(item_path + ".status", "is required")
        known_failure = item.status in {"FAILED", "INACTIVE"}
        known_non_failure = item.status in {"UNCONFIRMED", "DEPLOYING", "ACTIVE"}
        _validate_rfc3339(item.status_timestamp, item_path + ".statusTimestamp")
        if known_failure and not (item.status_cause or "").strip():
            raise candidate_invalid(
                item_path + ".statusCause",
                "is required for FAILED or INACTIVE",
            )
        if known_non_failure and (item.status_cause or "") != "":
            raise candidate_invalid(
                item_path + ".statusCause",
                "is not allowed for this status",
            )
        _validate_policy(item.policy, None, item_path + ".policy", item_path + ".children")
        _validate_strategy(item.strategy, item_path + ".strategy")
        _validate_report_after(item.report_after, item_path + ".reportAfter")
        for index, child in enumerate(item.children or ()):
            walk(child, f"{item_path}.children[{index}]", depth + 1)

    for index, child in enumerate(report.children or ()):
        walk(child, f"{path}.children[{index}]", 2)


def require_candidate_feature(has_candidate_fields: bool, negotiated_features: str) -> None:
    """Reject candidate fields on a resource that did not negotiate feature 3 (403)."""
    if has_candidate_fields and not includes_feature(
        negotiated_features, HIERARCHICAL_FL_ORCHESTRATION_FEATURE
    ):
        raise RequirementsError(
            [
                InvalidParameter(
                    "suppFeats",
                    "HierarchicalFLOrch was not negotiated for this resource",
                )
            ]
        )
