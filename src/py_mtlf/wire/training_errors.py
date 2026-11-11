"""Validation errors of Model Training messages and their problem causes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class InvalidParameter:
    parameter: str
    reason: str


class RequirementsError(ValueError):
    cause = "ML_MODEL_TRAINING_REQS_NOT_MET"

    def __init__(self, violations: list[InvalidParameter]) -> None:
        super().__init__(self.cause)
        self.violations = tuple(violations)


class InvalidMessageError(ValueError):
    cause = "INVALID_MSG_FORMAT"

    def __init__(self, violations: list[InvalidParameter]) -> None:
        self.violations = tuple(violations)
        detail = "; ".join(
            f"{violation.parameter}: {violation.reason}" for violation in self.violations
        )
        super().__init__(detail or self.cause)
