"""B's closed loop after the rounds: final validation, publication and the cutover.

FLCoordinator runs the rounds; this module owns what B does with the candidate they produced:
the validation round on the Clients' frozen data (mLAccChkFlg), the WAPE comparison and the
performance gate, then the call to publication that starts the cutover.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

from py_mtlf.config import FLServerSettings
from py_mtlf.core.accuracy_policy import AccuracyPolicy
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.artifacts import validate_model_compatibility
from py_mtlf.core.fl.coordinator import Conclusion, TrainingRequest
from py_mtlf.core.fl.participant import FLProcedureState
from py_mtlf.core.fl.procedure import FLProcedure
from py_mtlf.core.fl.publication import PublicationCoordinator, ValidatedCandidate
from py_mtlf.core.fl.validation_results import read_validation_result
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.fl_hierarchy import normalize_nf_instance_id
from py_mtlf.core.model_records import ParticipantSampleCount
from py_mtlf.core.notification_delivery import ProvisionNotificationDispatcher
from py_mtlf.core.seed_catalog import CatalogModel, FamilyKey, ModelCatalog
from py_mtlf.core.trainer import TrustedBundleLoader
from py_mtlf.core.validation_evidence import ValidationSummary, wape

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GateVerdict:
    """Every training node's validation evidence and what the performance gate made of it."""

    summaries: tuple[ValidationSummary, ...]
    would_accept: bool
    rejection_reasons: tuple[str, ...]


class FinalValidation:
    def __init__(
        self,
        server_settings: FLServerSettings,
        workspace: FLWorkspace,
        policy: AccuracyPolicy,
        catalog: ModelCatalog,
        publication: PublicationCoordinator,
        provision_notifications: ProvisionNotificationDispatcher,
    ) -> None:
        self._server_settings = server_settings
        self._workspace = workspace
        self._policy = policy
        self._catalog = catalog
        self._publication = publication
        self._provision_notifications = provision_notifications
        self._loader = TrustedBundleLoader()

    def mark_scope_adopted(self, family_key: FamilyKey, model_id: int, scope_key: str) -> bool:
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
        # One summary per training node; a Branch answers for its children.
        summaries = {
            summary.participant_nf_instance_id: summary
            for participant in procedure.participants
            for summary in read_validation_result(
                self._workspace,
                participant,
                outcome.notifications[participant.nf_instance_id],
                candidate_bundle,
                ml_correlation_id=procedure.ml_correlation_id,
                round_indicator=round_indicator,
            )
        }
        scope_keys = {
            normalize_nf_instance_id(scope.consumer_id): scope.scope_key
            for scope in request.scopes
        }
        return self._apply_gate(request, procedure.ml_correlation_id, summaries, scope_keys)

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
        self._provision_notifications.reconcile_family(request.model_family_id)
        state = (
            FLProcedureState.CUTOVER_PENDING
            if request.required_cutover_scope_keys
            else FLProcedureState.COMPLETE
        )
        return state, published.model_id
