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


def wape(components: WapeComponents) -> float | None:
    if components.absolute_actual_sum == 0:
        return None
    return components.absolute_error_sum / components.absolute_actual_sum
