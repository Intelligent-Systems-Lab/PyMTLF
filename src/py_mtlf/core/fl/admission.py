"""Admission checks of an FL Client request, the same for flat and hierarchical FL."""

import re

from py_mtlf.wire.ml_model_training import NwdafMLModelTrainSubsc, split_candidate_operations
from py_mtlf.wire.training_errors import InvalidParameter, RequirementsError


def preparation_violations(
    value: NwdafMLModelTrainSubsc, callback_margin_seconds: int
) -> list[InvalidParameter]:
    """Preparation requirements of this FL Client, the same for flat and hierarchical FL."""
    violations: list[InvalidParameter] = []
    if value.ml_preparation_flag is not True:
        violations.append(
            InvalidParameter("mLPreFlag", "must be true when creating an FL Client resource")
        )
    events = value.ml_event_subscriptions
    if len(events) != 1:
        violations.append(
            InvalidParameter("mLEventSubscs", "the current FL Client profile requires one item")
        )
    if len(value.ml_model_training_infos or ()) != len(events):
        violations.append(
            InvalidParameter("mLModelTrainInfos", "must correspond one-to-one with mLEventSubscs")
        )
    # D19, D21: preparation carries the parent's base model, by mLFileAddr or by mLModelAdrf;
    # the node echoes that reference back. An ADRF record is read with the model's unique ID.
    models = value.ml_model_infos or ()
    if (
        len(models) != 1
        or models[0].event != events[0].ml_event
        or (models[0].model_adrf is not None and models[0].model_unique_id is None)
    ):
        violations.append(
            InvalidParameter(
                "mLModelInfos",
                "must provide one base model for mLEventSubscs[0], "
                "with modelUniqueId when it is referenced by mLModelAdrf",
            )
        )
    for index, info in enumerate(value.ml_model_training_infos or ()):
        duration = info.time_availability_requirement
        if duration is not None and not _is_positive_iso_duration(duration):
            violations.append(
                InvalidParameter(
                    f"mLModelTrainInfos[{index}].timeAvReq",
                    "must be a positive ISO 8601 day/time duration",
                )
            )
    report = value.ml_training_report_info
    if (
        report is not None
        and report.maximum_response_time is not None
        and report.maximum_response_time <= callback_margin_seconds
    ):
        violations.append(
            InvalidParameter(
                "mLTrainRepInfo.maxResTime", "does not leave a positive callback window"
            )
        )
    return violations


def check_validation(value: NwdafMLModelTrainSubsc, *, prepared: bool) -> None:
    """Final validation (B-S9) needs what preparation established; the LocalWork says so."""
    violations: list[InvalidParameter] = []
    if value.ml_accuracy_check_flag is not True:
        violations.append(InvalidParameter("mLAccChkFlg", "must be true for final validation"))
    if value.skip_fl_indicator is not True:
        violations.append(InvalidParameter("skipFlInd", "must be true for final validation"))
    if value.round_indicator is None:
        violations.append(InvalidParameter("roundInd", "is required for final validation"))
    if len(value.ml_model_infos or ()) != 1:
        violations.append(
            InvalidParameter(
                "mLModelInfos", "must provide exactly one final candidate for validation"
            )
        )
    if not prepared:
        violations.append(
            InvalidParameter("mLAccChkFlg", "this resource is not prepared for final validation")
        )
    if violations:
        raise RequirementsError(violations)


def reject_retained_instruction(value: NwdafMLModelTrainSubsc) -> None:
    """D18-7: retained-result execution is not implemented; the schema keeps the fields."""
    _persistent, operation = split_candidate_operations(value)
    violations = []
    if operation.top_level_retained_result_request:
        violations.append(
            InvalidParameter("retainedResultReq", "retained-result execution is not supported")
        )
    violations.extend(
        InvalidParameter(
            "flTopology", f"retained-result execution is not supported for node {node_id}"
        )
        for node_id in operation.node_requests
    )
    if violations:
        raise RequirementsError(violations)


def reject_unsupported_instruction(value: NwdafMLModelTrainSubsc) -> None:
    """Candidate schema sections 5 (rule 18) and 5.1: an instruction this node cannot follow
    gets 403 instead of being carried out differently. Each receiver checks its own node."""
    node = value.fl_topology
    if node is None:
        return
    violations: list[InvalidParameter] = []
    policy = node.policy
    if policy is not None and policy.selection_method not in {None, "priority", "random"}:
        violations.append(
            InvalidParameter("flTopology.policy.selectionMethod", "must be priority or random")
        )
    if node.strategy is not None and node.strategy.aggregation != "sampleWeighted":
        violations.append(
            InvalidParameter("flTopology.strategy.aggregation", "must be sampleWeighted")
        )
    report_after = node.report_after
    unit = "round" if node.children else "epoch"
    if report_after is not None and report_after.unit != unit:
        violations.append(
            InvalidParameter("flTopology.reportAfter.unit", f"must be {unit} for this node")
        )
    elif report_after is not None and node.children and report_after.count > 1:
        violations.append(
            InvalidParameter(
                "flTopology.reportAfter",
                "Branch reporting after more than one round is not supported",
            )
        )
    if violations:
        raise RequirementsError(violations)


def reject_topology_update(topology_present: bool) -> None:
    """D21: the topology is fixed at Create; a PUT or PATCH that carries flTopology gets 403."""
    if topology_present:
        raise RequirementsError(
            [InvalidParameter("flTopology", "topology update during training is not supported")]
        )


_ISO_DURATION = re.compile(
    r"^P(?:(?P<days>\d+)D)?"
    r"(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?"
    r"(?:(?P<seconds>\d+(?:\.\d+)?)S)?)?$"
)


def _is_positive_iso_duration(value: str) -> bool:
    match = _ISO_DURATION.fullmatch(value.strip())
    if match is None:
        return False
    if "T" in value and not any(
        match.group(name) is not None for name in ("hours", "minutes", "seconds")
    ):
        return False
    components = [item for item in match.groupdict().values() if item is not None]
    return bool(components) and any(float(item) > 0 for item in components)
