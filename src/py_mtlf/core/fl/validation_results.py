"""Reading one participant's final validation result, for the Root and for a Branch."""

from __future__ import annotations

from py_mtlf.core.fl.artifacts import (
    RoundLocalAccuracyCheckMetadata,
    RoundLocalArtifact,
    RoundLocalResultType,
    manifest_projection,
    validate_fl_artifact,
    validate_model_compatibility,
)
from py_mtlf.core.fl.participant import Participant
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.trainer import LoadedBundle, TrustedBundleLoader
from py_mtlf.core.validation_evidence import ValidationSummary
from py_mtlf.wire.ml_model_training import NwdafMLModelTrainNotif


def read_validation_result(
    workspace: FLWorkspace,
    participant: Participant,
    notification: NwdafMLModelTrainNotif,
    candidate: LoadedBundle,
    *,
    ml_correlation_id: str,
    round_indicator: int,
) -> tuple[ValidationSummary, ...]:
    """Download a participant's result and check it against what was assigned.

    Returns the evidence per training node: the participant's own, or for a Branch that of
    every child its topology report confirmed.
    """
    if not notification.ml_model_infos:
        raise RuntimeError("participant final validation result is missing")
    address = notification.ml_model_infos[0].model_file_address
    if address is None or address.model_url is None:
        raise RuntimeError("participant final validation result has no model URL")
    artifact = workspace.download(
        str(address.model_url), ml_correlation_id, f"validation-{participant.nf_instance_id}"
    )
    bundle = TrustedBundleLoader().load(artifact)
    contract = validate_fl_artifact(manifest_projection(bundle.manifest))
    if (
        not isinstance(contract, RoundLocalArtifact)
        or contract.result_type is not RoundLocalResultType.ACCURACY_CHECK
        or not isinstance(contract.fl_metadata, RoundLocalAccuracyCheckMetadata)
    ):
        raise RuntimeError("participant returned a non-validation local artifact")
    metadata = contract.fl_metadata
    validate_model_compatibility(candidate, bundle)
    if (
        metadata.ml_corre_id != ml_correlation_id
        or metadata.round_ind != round_indicator
        or metadata.participant_nf_instance_id != participant.nf_instance_id
        or metadata.training_scope != participant.expected_scope
    ):
        raise RuntimeError("participant final validation identity does not match assignment")
    summaries = _summaries(participant, metadata)
    if any(
        min(item.base.absolute_actual_sum, item.candidate.absolute_actual_sum) <= 0
        for item in summaries
    ):
        raise RuntimeError("participant final validation has a zero denominator")
    return summaries


def _summaries(
    participant: Participant, metadata: RoundLocalAccuracyCheckMetadata
) -> tuple[ValidationSummary, ...]:
    if participant.is_branch:
        subordinates = metadata.subordinate_validation_summaries or ()
        identifiers = tuple(item.participant_nf_instance_id for item in subordinates)
        if identifiers != participant.reported_children:
            raise RuntimeError(
                "Branch final validation subordinate set does not match admission"
            )
        return subordinates
    evaluation = metadata.evaluation
    return (
        ValidationSummary(
            participant_nf_instance_id=metadata.participant_nf_instance_id,
            training_scope=metadata.training_scope,
            evaluation_sample_count=evaluation.evaluation_sample_count,
            start_time=evaluation.start_time,
            end_time=evaluation.end_time,
            base=evaluation.base,
            candidate=evaluation.candidate,
        ),
    )
