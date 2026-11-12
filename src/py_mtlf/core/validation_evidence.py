"""Final-validation evidence records.

They are persisted with the durable model state (core/model_records.py) and carried by the
FINAL_MODEL artifact (core/fl/artifacts.py), so they live below both.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from py_mtlf.core.fl_hierarchy import normalize_plan_id
from py_mtlf.core.training_scope import TrainingScopeDescriptor


class ArtifactContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WapeComponents(ArtifactContractModel):
    absolute_error_sum: float = Field(ge=0)
    absolute_actual_sum: float = Field(ge=0)


class ValidationSummary(ArtifactContractModel):
    participant_nf_instance_id: str
    training_scope: TrainingScopeDescriptor
    evaluation_sample_count: int = Field(gt=0)
    start_time: AwareDatetime
    end_time: AwareDatetime
    base: WapeComponents
    candidate: WapeComponents

    @field_validator("participant_nf_instance_id")
    @classmethod
    def normalize_nf_instance_id(cls, value: str) -> str:
        return str(UUID(value))

    @model_validator(mode="after")
    def validate_window(self) -> ValidationSummary:
        if self.end_time <= self.start_time:
            raise ValueError("validation summary end_time must be after start_time")
        return self


class HierarchyBranchValidation(ArtifactContractModel):
    branch_nf_instance_id: str
    subordinate_validation_summaries: tuple[ValidationSummary, ...] = Field(min_length=1)

    @field_validator("branch_nf_instance_id")
    @classmethod
    def normalize_nf_instance_id(cls, value: str) -> str:
        return str(UUID(value))

    @model_validator(mode="after")
    def validate_subordinates(self) -> HierarchyBranchValidation:
        identifiers = [
            item.participant_nf_instance_id
            for item in self.subordinate_validation_summaries
        ]
        if identifiers != sorted(identifiers):
            raise ValueError(
                "subordinate validation summaries must use canonical NF instance ID ordering"
            )
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("subordinate validation summaries must be unique")
        if self.branch_nf_instance_id in identifiers:
            raise ValueError("Branch cannot also be a subordinate validation participant")
        return self


class HierarchyValidation(ArtifactContractModel):
    plan_id: str
    branches: tuple[HierarchyBranchValidation, ...] = Field(min_length=1)

    @field_validator("plan_id")
    @classmethod
    def validate_plan_id(cls, value: str) -> str:
        return normalize_plan_id(value)

    @model_validator(mode="after")
    def validate_topology(self) -> HierarchyValidation:
        branch_ids = [item.branch_nf_instance_id for item in self.branches]
        if branch_ids != sorted(branch_ids):
            raise ValueError("hierarchy validation branches must use canonical ordering")
        if len(set(branch_ids)) != len(branch_ids):
            raise ValueError("hierarchy validation branches must be unique")
        leaf_ids = [
            summary.participant_nf_instance_id
            for branch in self.branches
            for summary in branch.subordinate_validation_summaries
        ]
        if len(set(leaf_ids)) != len(leaf_ids):
            raise ValueError("hierarchy validation Leaves must be globally unique")
        if set(branch_ids).intersection(leaf_ids):
            raise ValueError("hierarchy validation Branches and Leaves must be disjoint")
        return self


def wape(components: WapeComponents) -> float | None:
    if components.absolute_actual_sum == 0:
        return None
    return components.absolute_error_sum / components.absolute_actual_sum
