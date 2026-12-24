from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    Field,
    TypeAdapter,
    field_validator,
    model_validator,
)

from py_mtlf.core.fl.trainer import FederatedTrainer
from py_mtlf.core.trainer import LoadedBundle
from py_mtlf.core.training_scope import TrainingScopeDescriptor
from py_mtlf.core.validation_evidence import (
    ArtifactContractModel,
    ValidationSummary,
    WapeComponents,
)
from py_mtlf.models import ModelIdentity


class ArtifactRole(StrEnum):
    ROUND_INPUT = "ROUND_INPUT"
    ROUND_LOCAL = "ROUND_LOCAL"
    ROUND_GLOBAL = "ROUND_GLOBAL"
    FINAL_MODEL = "FINAL_MODEL"


class RoundLocalResultType(StrEnum):
    TRAINING = "TRAINING"
    ACCURACY_CHECK = "ACCURACY_CHECK"
    HIERARCHY_AGGREGATE = "HIERARCHY_AGGREGATE"


class ClientTrainingDirective(ArtifactContractModel):
    epochs: int = Field(gt=0, strict=True)


class ParticipantSample(ArtifactContractModel):
    participant_nf_instance_id: str
    training_sample_count: int = Field(gt=0)

    @field_validator("participant_nf_instance_id")
    @classmethod
    def normalize_nf_instance_id(cls, value: str) -> str:
        return str(UUID(value))


class CommonFLMetadata(ArtifactContractModel):
    ml_corre_id: str = Field(min_length=1)


class RoundInputMetadata(ArtifactContractModel):
    ml_corre_id: str = Field(min_length=1)
    round_ind: int = Field(ge=0)
    client_training: ClientTrainingDirective


class RoundLocalCommonMetadata(CommonFLMetadata):
    round_ind: int = Field(ge=0)
    participant_nf_instance_id: str
    training_scope: TrainingScopeDescriptor

    @field_validator("participant_nf_instance_id")
    @classmethod
    def normalize_nf_instance_id(cls, value: str) -> str:
        return str(UUID(value))


class TrafficDatasetEvidence(ArtifactContractModel):
    workload_profile: Literal["ue_communication_forecasting"]
    observation_count: int = Field(gt=0)
    training_sample_count: int = Field(gt=0)
    validation_sample_count: int = Field(gt=0)


class ImageDatasetEvidence(ArtifactContractModel):
    workload_profile: Literal["image_classification"]
    dataset: Literal["mnist", "cifar10"]
    training_sample_count: int = Field(gt=0)


DatasetEvidence = Annotated[
    TrafficDatasetEvidence | ImageDatasetEvidence,
    Field(discriminator="workload_profile"),
]


class RoundLocalTrainingMetadata(RoundLocalCommonMetadata):
    training_sample_count: int = Field(gt=0)
    dataset_evidence: DatasetEvidence

    @model_validator(mode="after")
    def validate_dataset_evidence(self) -> RoundLocalTrainingMetadata:
        if self.dataset_evidence.training_sample_count != self.training_sample_count:
            raise ValueError(
                "dataset evidence sample count must match training sample count"
            )
        return self


class RoundLocalHierarchyAggregateMetadata(RoundLocalCommonMetadata):
    training_sample_count: int = Field(gt=0)
    subordinate_participants: tuple[ParticipantSample, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_subordinates(self) -> RoundLocalHierarchyAggregateMetadata:
        identifiers = [item.participant_nf_instance_id for item in self.subordinate_participants]
        if identifiers != sorted(identifiers):
            raise ValueError("subordinate participants must use canonical NF instance ID ordering")
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("subordinate participants must be unique")
        if self.participant_nf_instance_id in identifiers:
            raise ValueError("Branch participant cannot also be a subordinate participant")
        sample_count = sum(item.training_sample_count for item in self.subordinate_participants)
        if self.training_sample_count != sample_count:
            raise ValueError("training sample count must equal subordinate sample counts")
        return self


class AccuracyCheckEvaluation(ArtifactContractModel):
    evaluation_stage: Literal["FINAL_VALIDATION"]
    evaluation_sample_count: int = Field(gt=0)
    start_time: AwareDatetime
    end_time: AwareDatetime
    base: WapeComponents
    candidate: WapeComponents

    @model_validator(mode="after")
    def validate_window(self) -> AccuracyCheckEvaluation:
        if self.end_time <= self.start_time:
            raise ValueError("evaluation end_time must be after start_time")
        return self


class RoundLocalAccuracyCheckMetadata(RoundLocalCommonMetadata):
    evaluation: AccuracyCheckEvaluation
    subordinate_validation_summaries: tuple[ValidationSummary, ...] | None = Field(
        default=None,
        min_length=1,
    )

    @model_validator(mode="after")
    def validate_unchanged_candidate(self) -> RoundLocalAccuracyCheckMetadata:
        if self.subordinate_validation_summaries is not None:
            _validate_subordinate_validation_summaries(
                self.participant_nf_instance_id,
                self.evaluation,
                self.subordinate_validation_summaries,
            )
        return self


class RoundGlobalMetadata(CommonFLMetadata):
    round_ind: int = Field(ge=0)
    participants: tuple[ParticipantSample, ...] = Field(min_length=1)
    aggregated_training_sample_count: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_participants(self) -> RoundGlobalMetadata:
        identifiers = [participant.participant_nf_instance_id for participant in self.participants]
        if identifiers != sorted(identifiers):
            raise ValueError("round participants must use canonical NF instance ID ordering")
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("round participants must be unique")
        sample_count = sum(item.training_sample_count for item in self.participants)
        if self.aggregated_training_sample_count != sample_count:
            raise ValueError("aggregated sample count must equal participant sample counts")
        return self


class FinalModelMetadata(CommonFLMetadata):
    previous_model_unique_id: int | None = Field(default=None, ge=0)
    participants: tuple[ParticipantSample, ...] = Field(min_length=1)
    validation_summary: tuple[ValidationSummary, ...] = Field(min_length=1)
    global_gate_accepted: bool
    created_at: AwareDatetime

    @model_validator(mode="after")
    def validate_final(self) -> FinalModelMetadata:
        identifiers = [participant.participant_nf_instance_id for participant in self.participants]
        if identifiers != sorted(identifiers) or len(set(identifiers)) != len(identifiers):
            raise ValueError("final participants must be unique and canonically ordered")
        summary_ids = [item.participant_nf_instance_id for item in self.validation_summary]
        if (
            summary_ids != sorted(summary_ids)
            or set(summary_ids) != set(identifiers)
            or len(summary_ids) != len(set(summary_ids))
        ):
            raise ValueError(
                "validation summary must cover every participant once in canonical order"
            )
        if not self.global_gate_accepted:
            raise ValueError("FINAL_MODEL requires an accepted global gate")
        return self


def _validate_subordinate_validation_summaries(
    branch_nf_instance_id: str,
    aggregate: AccuracyCheckEvaluation | ValidationSummary,
    summaries: tuple[ValidationSummary, ...],
) -> None:
    identifiers = [item.participant_nf_instance_id for item in summaries]
    if identifiers != sorted(identifiers):
        raise ValueError(
            "subordinate validation summaries must use canonical NF instance ID ordering"
        )
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("subordinate validation summaries must be unique")
    if branch_nf_instance_id in identifiers:
        raise ValueError("Branch cannot also be a subordinate validation participant")
    if aggregate.evaluation_sample_count != sum(
        item.evaluation_sample_count for item in summaries
    ):
        raise ValueError(
            "aggregate evaluation sample count must equal subordinate validation summaries"
        )
    if aggregate.start_time != min(item.start_time for item in summaries):
        raise ValueError("aggregate start time must cover subordinate validation summaries")
    if aggregate.end_time != max(item.end_time for item in summaries):
        raise ValueError("aggregate end time must cover subordinate validation summaries")
    for label in ("base", "candidate"):
        aggregate_components = getattr(aggregate, label)
        subordinate_error = sum(
            getattr(item, label).absolute_error_sum for item in summaries
        )
        subordinate_actual = sum(
            getattr(item, label).absolute_actual_sum for item in summaries
        )
        if not math.isclose(
            aggregate_components.absolute_error_sum,
            subordinate_error,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ) or not math.isclose(
            aggregate_components.absolute_actual_sum,
            subordinate_actual,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "aggregate WAPE components must equal subordinate validation summaries"
            )


class RoundInputArtifact(ArtifactContractModel):
    artifact_role: Literal[ArtifactRole.ROUND_INPUT]
    fl_metadata: RoundInputMetadata


class RoundLocalArtifact(ArtifactContractModel):
    artifact_role: Literal[ArtifactRole.ROUND_LOCAL]
    result_type: RoundLocalResultType
    fl_metadata: (
        RoundLocalTrainingMetadata
        | RoundLocalAccuracyCheckMetadata
        | RoundLocalHierarchyAggregateMetadata
    )

    @model_validator(mode="after")
    def validate_result_type(self) -> RoundLocalArtifact:
        expected_type = {
            RoundLocalResultType.TRAINING: RoundLocalTrainingMetadata,
            RoundLocalResultType.ACCURACY_CHECK: RoundLocalAccuracyCheckMetadata,
            RoundLocalResultType.HIERARCHY_AGGREGATE: RoundLocalHierarchyAggregateMetadata,
        }[self.result_type]
        if type(self.fl_metadata) is not expected_type:
            raise ValueError(f"{self.result_type.value} requires {expected_type.__name__}")
        return self


class RoundGlobalArtifact(ArtifactContractModel):
    artifact_role: Literal[ArtifactRole.ROUND_GLOBAL]
    fl_metadata: RoundGlobalMetadata


class FinalModelArtifact(ArtifactContractModel):
    artifact_role: Literal[ArtifactRole.FINAL_MODEL]
    model_identity: ModelIdentity
    fl_metadata: FinalModelMetadata


FLArtifactContract = Annotated[
    RoundInputArtifact
    | RoundLocalArtifact
    | RoundGlobalArtifact
    | FinalModelArtifact,
    Field(discriminator="artifact_role"),
]

_ARTIFACT_ADAPTER = TypeAdapter(FLArtifactContract)


def validate_fl_artifact(value: object) -> FLArtifactContract:
    """Validate a role-aware training artifact projection without publishing it."""

    return _ARTIFACT_ADAPTER.validate_python(value)


def fl_artifact_projection(manifest: Mapping[str, object]) -> dict[str, object]:
    """Extract one strict role-specific projection from a complete model manifest."""

    try:
        role = ArtifactRole(manifest["artifact_role"])
    except (KeyError, ValueError) as error:
        raise ValueError("FL artifact role is missing or unsupported") from error

    base_fields = {"artifact_role"}
    role_fields = {
        ArtifactRole.ROUND_INPUT: {"fl_metadata"},
        ArtifactRole.ROUND_LOCAL: {"result_type", "fl_metadata"},
        ArtifactRole.ROUND_GLOBAL: {"fl_metadata"},
        ArtifactRole.FINAL_MODEL: {"model_identity", "fl_metadata"},
    }[role]
    known_role_fields = {
        "result_type",
        "fl_metadata",
        "model_identity",
    }
    unexpected = sorted((known_role_fields - role_fields).intersection(manifest))
    if unexpected:
        raise ValueError(f"FL artifact role contains incompatible fields: {unexpected}")

    required = base_fields | role_fields
    missing = sorted(required - manifest.keys())
    if missing:
        raise ValueError(f"FL artifact role is missing required fields: {missing}")
    return {key: manifest[key] for key in required}


def validate_fl_artifact_manifest(manifest: Mapping[str, object]) -> FLArtifactContract:
    """Validate the role-aware projection contained in a complete model manifest."""

    return validate_fl_artifact(fl_artifact_projection(manifest))


class FLArtifactContractError(RuntimeError):
    pass


def validate_model_compatibility(base: LoadedBundle, candidate: LoadedBundle) -> None:
    contract_fields = (
        "workload_profile",
        "analytics_event",
        "model_interoperability",
        "runtime_compatibility",
        "model",
        "inference",
    )
    if any(base.manifest.get(field) != candidate.manifest.get(field) for field in contract_fields):
        raise FLArtifactContractError("FL artifact model contract is incompatible")
    base_state = base.model.state_dict()
    candidate_state = candidate.model.state_dict()
    if set(base_state) != set(candidate_state):
        raise FLArtifactContractError("FL artifact parameter keys are incompatible")
    for name, value in base_state.items():
        other = candidate_state[name]
        if value.shape != other.shape or value.dtype != other.dtype:
            raise FLArtifactContractError("FL artifact parameter shape or dtype is incompatible")


def manifest_projection(manifest: Mapping[str, object]) -> dict[str, object]:
    """The role-aware fields of a bundle manifest that the artifact contract validates."""

    keys = {"artifact_role", "fl_metadata"}
    if "result_type" in manifest:
        keys.add("result_type")
    return {key: manifest[key] for key in keys}


@dataclass(frozen=True)
class LocalResultExpectation:
    """What the Server assigned to one participant for a round."""

    participant_nf_instance_id: str
    result_type: RoundLocalResultType
    training_scope: TrainingScopeDescriptor | None
    # A Branch result must list exactly the children its last topology report confirmed.
    subordinates: tuple[str, ...] | None = None


def check_round_input(base: LoadedBundle, ml_correlation_id: str, round_indicator: int) -> None:
    contract = validate_fl_artifact(manifest_projection(base.manifest))
    if not isinstance(contract, RoundInputArtifact):
        raise RuntimeError("Server aggregation input is not a ROUND_INPUT artifact")
    if (
        contract.fl_metadata.ml_corre_id != ml_correlation_id
        or contract.fl_metadata.round_ind != round_indicator
    ):
        raise RuntimeError("Server aggregation input identity does not match round")


def accepted_local_result(
    base: LoadedBundle,
    result: LoadedBundle,
    expected: LocalResultExpectation,
    *,
    ml_correlation_id: str,
    round_indicator: int,
) -> RoundLocalTrainingMetadata | RoundLocalHierarchyAggregateMetadata:
    """Check one downloaded local result against its assignment; return its metadata."""

    contract = validate_fl_artifact(manifest_projection(result.manifest))
    if not isinstance(contract, RoundLocalArtifact):
        raise RuntimeError("participant returned a non-local FL artifact")
    if contract.result_type is not expected.result_type:
        raise RuntimeError("participant returned an unexpected local artifact type")
    metadata = contract.fl_metadata
    validate_model_compatibility(base, result)
    if expected.result_type is RoundLocalResultType.HIERARCHY_AGGREGATE:
        if not isinstance(metadata, RoundLocalHierarchyAggregateMetadata):
            raise RuntimeError("Branch result lacks hierarchy aggregate metadata")
        actual = tuple(
            item.participant_nf_instance_id for item in metadata.subordinate_participants
        )
        if expected.subordinates is None or actual != expected.subordinates:
            raise RuntimeError(
                "Branch hierarchy aggregate subordinate set does not match admission"
            )
    if (
        metadata.ml_corre_id != ml_correlation_id
        or metadata.round_ind != round_indicator
        or metadata.participant_nf_instance_id != expected.participant_nf_instance_id
        or metadata.training_scope != expected.training_scope
    ):
        raise RuntimeError("participant local artifact identity does not match assignment")
    return metadata


def weighted_aggregate(base: LoadedBundle, results: Sequence[tuple[LoadedBundle, int]]):
    """Sample-count weighted average of the local models over the round input."""

    return FederatedTrainer.aggregate(base, tuple(results))


def round_global_metadata(
    ml_correlation_id: str, round_indicator: int, sample_counts: Mapping[str, int]
) -> dict[str, object]:
    participants = [
        {"participant_nf_instance_id": nf_id, "training_sample_count": count}
        for nf_id, count in sorted(sample_counts.items())
    ]
    return {
        "artifact_role": "ROUND_GLOBAL",
        "fl_metadata": {
            "ml_corre_id": ml_correlation_id,
            "round_ind": round_indicator,
            "participants": participants,
            "aggregated_training_sample_count": sum(sample_counts.values()),
        },
    }


def hierarchy_aggregate_metadata(
    *,
    ml_correlation_id: str,
    round_indicator: int,
    branch_nf_instance_id: str,
    training_scope: TrainingScopeDescriptor,
    lower_global: RoundGlobalMetadata,
) -> dict[str, object]:
    """The ROUND_LOCAL metadata a Branch publishes for its lower round."""

    return {
        "artifact_role": "ROUND_LOCAL",
        "result_type": "HIERARCHY_AGGREGATE",
        "fl_metadata": {
            "ml_corre_id": ml_correlation_id,
            "round_ind": round_indicator,
            "participant_nf_instance_id": branch_nf_instance_id,
            "training_scope": training_scope.model_dump(by_alias=True, mode="json"),
            "training_sample_count": lower_global.aggregated_training_sample_count,
            "subordinate_participants": [
                item.model_dump(mode="python") for item in lower_global.participants
            ],
        },
    }


def hierarchy_accuracy_metadata(
    *,
    ml_correlation_id: str,
    round_indicator: int,
    branch_nf_instance_id: str,
    training_scope: TrainingScopeDescriptor,
    subordinates: Sequence[ValidationSummary],
) -> dict[str, object]:
    """The ROUND_LOCAL metadata a Branch publishes for its children's final validation."""

    ordered = sorted(subordinates, key=lambda item: item.participant_nf_instance_id)

    def sums(components: Sequence[WapeComponents]) -> dict[str, float]:
        return {
            "absolute_error_sum": sum(item.absolute_error_sum for item in components),
            "absolute_actual_sum": sum(item.absolute_actual_sum for item in components),
        }

    return {
        "artifact_role": "ROUND_LOCAL",
        "result_type": "ACCURACY_CHECK",
        "fl_metadata": {
            "ml_corre_id": ml_correlation_id,
            "round_ind": round_indicator,
            "participant_nf_instance_id": branch_nf_instance_id,
            "training_scope": training_scope.model_dump(by_alias=True, mode="json"),
            "evaluation": {
                "evaluation_stage": "FINAL_VALIDATION",
                "evaluation_sample_count": sum(item.evaluation_sample_count for item in ordered),
                "start_time": min(item.start_time for item in ordered).isoformat(),
                "end_time": max(item.end_time for item in ordered).isoformat(),
                "base": sums([item.base for item in ordered]),
                "candidate": sums([item.candidate for item in ordered]),
            },
            "subordinate_validation_summaries": [
                item.model_dump(mode="json") for item in ordered
            ],
        },
    }
