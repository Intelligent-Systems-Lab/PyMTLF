"""B's closed loop after the rounds: final validation, publication and the cutover.

FLCoordinator runs the rounds; this module owns what B does with the candidate they produced.
The split of final validation into its own module is left to the final cleanup.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

from py_mtlf.config import FLServerSettings
from py_mtlf.core.accuracy_policy import AccuracyPolicy
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.artifacts import (
    RoundLocalAccuracyCheckMetadata,
    RoundLocalArtifact,
    RoundLocalResultType,
    manifest_projection,
    validate_fl_artifact,
    validate_model_compatibility,
)
from py_mtlf.core.fl.coordinator import Conclusion, TrainingRequest
from py_mtlf.core.fl.participant import FLProcedureState
from py_mtlf.core.fl.procedure import FLProcedure
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.model_records import ParticipantSampleCount
from py_mtlf.core.notification_delivery import ProvisionNotificationDispatcher
from py_mtlf.core.publication import PublicationCoordinator, ValidatedCandidate
from py_mtlf.core.seed_catalog import CatalogModel, FamilyKey, ModelCatalog
from py_mtlf.core.trainer import LoadedBundle, TrustedBundleLoader
from py_mtlf.core.training_scope import TrainingScopeDescriptor
from py_mtlf.core.validation_evidence import ValidationSummary, wape
from py_mtlf.wire.ml_model_training import NwdafMLModelTrainNotif

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClosedLoop:
    """What B's closed loop contributes around the rounds: the trigger, the base model and
    the publication of the result."""

    policy: AccuracyPolicy
    catalog: ModelCatalog
    publication: PublicationCoordinator | None = None
    provision_notifications: ProvisionNotificationDispatcher | None = None


@dataclass(frozen=True)
class GateVerdict:
    """Every Client's validation evidence and what the performance gate made of it."""

    summaries: tuple[ValidationSummary, ...]
    would_accept: bool
    rejection_reasons: tuple[str, ...]


class FLServerEngine:
    def __init__(
        self, server_settings: FLServerSettings, loop: ClosedLoop, workspace: FLWorkspace
    ) -> None:
        self._server_settings = server_settings
        self._policy = loop.policy
        self._catalog = loop.catalog
        self._workspace = workspace
        self._publication = loop.publication
        self._provision_notifications = loop.provision_notifications
        self._loader = TrustedBundleLoader()

    def mark_scope_adopted(self, family_key: FamilyKey, model_id: int, scope_key: str) -> bool:
        if self._publication is None:
            return False
        return self._publication.mark_scope_adopted(family_key, model_id, scope_key)

    def conclude(
        self,
        request: TrainingRequest,
        procedure: FLProcedure,
        model: CatalogModel,
        candidate: ArtifactMetadata,
        progress: Callable[[FLProcedureState, int | None], None],
    ) -> Conclusion:
        """Validate the candidate on the Clients' frozen data, then reject or publish it."""
        progress(FLProcedureState.FINAL_VALIDATION, None)
        verdict = self._validate(request, procedure, model.artifact, candidate)
        if (
            self._server_settings.final_validation.enforce_performance_gate
            and not verdict.would_accept
        ):
            state, published = FLProcedureState.VALIDATION_REJECTED, None
            logger.warning(
                "Federated candidate rejected process_id=%s reasons=%s",
                procedure.ml_correlation_id,
                verdict.rejection_reasons,
            )
        elif self._publication is None:
            state, published = FLProcedureState.CANDIDATE_READY, None
        else:
            progress(FLProcedureState.PUBLISHING, None)
            state, published = self._publish(
                request, procedure, model, candidate, verdict, progress
            )
        logger.info(
            "Federated final validation complete process_id=%s state=%s artifact=%s",
            procedure.ml_correlation_id,
            state,
            candidate.url,
        )
        return Conclusion(state, published)

    def _validate(
        self,
        request: TrainingRequest,
        procedure: FLProcedure,
        base: ArtifactMetadata,
        candidate: ArtifactMetadata,
    ) -> GateVerdict:
        """Have every Client evaluate base and candidate on its frozen data (B-S9)."""
        round_indicator = self._server_settings.round_count
        outcome = procedure.run_validation_round(
            round_indicator=round_indicator, candidate=candidate
        )
        base_bundle = self._loader.load(base)
        candidate_bundle = self._loader.load(candidate)
        validate_model_compatibility(base_bundle, candidate_bundle)
        summaries = {
            participant.nf_instance_id: self._validation_summary(
                procedure.ml_correlation_id,
                candidate_bundle,
                participant.nf_instance_id,
                participant.expected_scope,
                round_indicator,
                outcome.notifications[participant.nf_instance_id],
            )
            for participant in procedure.participants
        }
        scope_keys = {scope.consumer_id: scope.scope_key for scope in request.scopes}
        return self._apply_gate(request, procedure.ml_correlation_id, summaries, scope_keys)

    def _validation_summary(
        self,
        ml_correlation_id: str,
        candidate: LoadedBundle,
        nf_instance_id: str,
        expected_scope: TrainingScopeDescriptor | None,
        round_indicator: int,
        notification: NwdafMLModelTrainNotif,
    ) -> ValidationSummary:
        """Read one Client's validation result and check it against what was assigned."""
        if not notification.ml_model_infos:
            raise RuntimeError("participant final validation result is missing")
        address = notification.ml_model_infos[0].model_file_address
        if address is None or address.model_url is None:
            raise RuntimeError("participant final validation result has no model URL")
        artifact = self._workspace.download(
            str(address.model_url), ml_correlation_id, f"validation-{nf_instance_id}"
        )
        bundle = self._loader.load(artifact)
        contract = validate_fl_artifact(manifest_projection(bundle.manifest))
        if (
            not isinstance(contract, RoundLocalArtifact)
            or contract.result_type is not RoundLocalResultType.ACCURACY_CHECK
            or not isinstance(contract.fl_metadata, RoundLocalAccuracyCheckMetadata)
        ):
            raise RuntimeError("participant returned a non-validation local artifact")
        metadata = contract.fl_metadata
        evaluation = metadata.evaluation
        validate_model_compatibility(candidate, bundle)
        if (
            metadata.ml_corre_id != ml_correlation_id
            or metadata.round_ind != round_indicator
            or metadata.participant_nf_instance_id != nf_instance_id
            or metadata.training_scope != expected_scope
        ):
            raise RuntimeError("participant final validation identity does not match assignment")
        if min(evaluation.base.absolute_actual_sum, evaluation.candidate.absolute_actual_sum) <= 0:
            raise RuntimeError("participant final validation has a zero denominator")
        return ValidationSummary(
            participant_nf_instance_id=metadata.participant_nf_instance_id,
            training_scope=metadata.training_scope,
            evaluation_sample_count=evaluation.evaluation_sample_count,
            start_time=evaluation.start_time,
            end_time=evaluation.end_time,
            base=evaluation.base,
            candidate=evaluation.candidate,
        )

    def _apply_gate(
        self,
        request: TrainingRequest,
        ml_correlation_id: str,
        summaries: dict[str, ValidationSummary],
        scope_keys: dict[str, str],
    ) -> GateVerdict:
        """The performance gate (B-S9): recorded always, enforced only when configured."""
        ordered = [summaries[key] for key in sorted(summaries)]
        base_error = sum(item.base.absolute_error_sum for item in ordered)
        base_actual = sum(item.base.absolute_actual_sum for item in ordered)
        candidate_error = sum(item.candidate.absolute_error_sum for item in ordered)
        candidate_actual = sum(item.candidate.absolute_actual_sum for item in ordered)
        aggregate_base = base_error / base_actual
        aggregate_candidate = candidate_error / candidate_actual
        triggering = request.triggering_scope_key
        reasons: list[str] = []
        if triggering is not None:
            trigger = next(
                (item for nf_id, item in summaries.items() if scope_keys[nf_id] == triggering), None
            )
            if trigger is None:
                raise RuntimeError("triggering scope has no final validation evidence")
            if wape(trigger.candidate) >= wape(trigger.base):
                reasons.append("triggering_scope_not_improved")
        if aggregate_candidate >= aggregate_base:
            reasons.append("aggregate_not_improved")
        limit = self._server_settings.final_validation.max_scope_wape_regression
        for nf_id, item in summaries.items():
            if scope_keys[nf_id] == triggering:
                continue
            if (wape(item.candidate) or 0.0) - (wape(item.base) or 0.0) > limit:
                reasons.append(f"scope_regression_exceeded:{scope_keys[nf_id]}")
        logger.info(
            "Federated final validation evaluated process_id=%s "
            "base_wape=%s candidate_wape=%s gate_would_accept=%s enforced=%s",
            ml_correlation_id,
            aggregate_base,
            aggregate_candidate,
            not reasons,
            self._server_settings.final_validation.enforce_performance_gate,
        )
        return GateVerdict(tuple(ordered), not reasons, tuple(reasons))

    def _publish(
        self,
        request: TrainingRequest,
        procedure: FLProcedure,
        model: CatalogModel,
        candidate: ArtifactMetadata,
        verdict: GateVerdict,
        progress: Callable[[FLProcedureState, int | None], None],
    ) -> tuple[FLProcedureState, int]:
        """Publish the candidate and begin the cutover generation (B-S10)."""
        published = self._publication.publish(
            ValidatedCandidate(
                process_id=procedure.ml_correlation_id,
                family_key=request.model_family_id,
                base_artifact=model.artifact,
                candidate_artifact=candidate,
                participants=tuple(
                    ParticipantSampleCount(participantNfInstanceId=nf_id, sampleCount=count)
                    for nf_id, count in sorted(procedure.sample_counts().items())
                ),
                validation_summaries=verdict.summaries,
                required_scope_keys=request.required_cutover_scope_keys,
                gate_would_accept=verdict.would_accept,
                gate_rejection_reasons=verdict.rejection_reasons,
            )
        )
        # Consumers can adopt the model once they are told about it, below.
        progress(FLProcedureState.PUBLISHING, published.model_id)
        self._policy.begin_generation(
            request.model_family_id,
            self._catalog.version_key_for_id(model.model_id),
            published.version_key,
            request.required_cutover_scope_keys,
        )
        if self._provision_notifications is not None:
            self._provision_notifications.reconcile_family(request.model_family_id)
        state = (
            FLProcedureState.CUTOVER_PENDING
            if request.required_cutover_scope_keys
            else FLProcedureState.COMPLETE
        )
        return state, published.model_id
