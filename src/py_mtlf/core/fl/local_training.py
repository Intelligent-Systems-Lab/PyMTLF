"""LocalTraining: the LocalWork of a flat FL Client and of a hierarchical Leaf."""

import logging
from typing import Protocol

from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.experiment_recording import ExperimentRecorder
from py_mtlf.core.fl.artifacts import (
    RoundGlobalArtifact,
    validate_fl_artifact_manifest,
    validate_model_compatibility,
)
from py_mtlf.core.fl.client import ClientJob, RoundInput
from py_mtlf.core.fl.trainer import FederatedTrainer
from py_mtlf.core.fl.workloads import Evaluation, TrainingData
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.trainer import LoadedBundle, TrustedBundleLoader
from py_mtlf.wire.fl_topology import FlTopologyNode, FlTopologyReport
from py_mtlf.wire.ml_model import MLEventSubscription
from py_mtlf.wire.ml_model_training import NwdafMLModelTrainSubsc
from py_mtlf.wire.training_errors import InvalidParameter

logger = logging.getLogger(__name__)


class Workload(Protocol):
    """The Client's data and model kind: TrafficWorkload (B) or ImageWorkload (A)."""

    def violations(self, event: MLEventSubscription) -> list[InvalidParameter]: ...

    def check_base(self, bundle: LoadedBundle, event: MLEventSubscription) -> None: ...

    def prepare(self, job: ClientJob) -> None: ...

    def training_data(self, job: ClientJob, bundle: LoadedBundle) -> TrainingData: ...

    def validation_metrics(
        self, job: ClientJob, base: LoadedBundle, candidate: LoadedBundle
    ) -> Evaluation: ...


class LocalTraining:
    """Train the round input on the workload's data and publish ROUND_LOCAL.

    The local objective comes from flTopology when the parent sent one (reportAfter epochs and
    FedProx proximalMu, A-T3), otherwise from the round input's client_training epochs.
    """

    def __init__(
        self,
        workload: Workload,
        trainer: FederatedTrainer,
        workspace: FLWorkspace,
        nwdaf_context: NwdafContextClient,
        recorder: ExperimentRecorder | None,
    ) -> None:
        self._workload = workload
        self._trainer = trainer
        self._workspace = workspace
        self._nwdaf_context = nwdaf_context
        self._recorder = recorder
        self._loader = TrustedBundleLoader()

    def violations(self, value: NwdafMLModelTrainSubsc) -> list[InvalidParameter]:
        violations = self._workload.violations(value.ml_event_subscriptions[0])
        node = value.fl_topology
        if node is not None and (node.strategy is None or node.report_after is None):
            violations.append(
                InvalidParameter("flTopology", "a training node requires strategy and reportAfter")
            )
        return violations

    def prepare(self, job: ClientJob) -> FlTopologyReport | None:
        self._workload.prepare(job)
        node = job.value.fl_topology
        if node is None:
            return None
        return _leaf_report(self._nwdaf_context.get().nf_instance_id, node)

    def check_base(self, bundle: LoadedBundle, event: MLEventSubscription) -> None:
        self._workload.check_base(bundle, event)

    def run_round(self, job: ClientJob, round_input: RoundInput) -> str:
        value = job.value
        data = self._workload.training_data(job, round_input.bundle)
        epochs = round_input.contract.fl_metadata.client_training.epochs
        proximal_mu = None
        node = value.fl_topology
        if node is not None and node.report_after is not None and node.strategy is not None:
            epochs = node.report_after.count
            proximal_mu = node.strategy.method_parameters.proximal_mu
        result = self._trainer.train(
            round_input.bundle, data.dataset, epochs=epochs, proximal_mu=proximal_mu
        )
        if data.sample_count != result.training_sample_count:
            raise RuntimeError("local training sample count does not match dataset evidence")
        ml_correlation_id = value.ml_correlation_id or ""
        if self._recorder is not None and self._recorder.validation_enabled:
            self._recorder.record_model_evaluation(
                ml_correlation_id=ml_correlation_id,
                evaluation_stage="LEAF_LOCAL",
                round_indicator=value.round_indicator,
                model=result.model,
                manifest=round_input.bundle.manifest,
            )
        published = self._publish(
            job,
            round_input.bundle,
            result.model,
            {
                "result_type": "TRAINING",
                "training_sample_count": result.training_sample_count,
                "dataset_evidence": data.evidence,
            },
        )
        logger.info(
            "FL client local result ready subscription_id=%s round=%s samples=%s artifact=%s",
            job.subscription_id,
            value.round_indicator,
            result.training_sample_count,
            published,
        )
        return published

    def can_validate(self, job: ClientJob) -> bool:
        """Final validation needs the base model and the dataset that preparation froze."""
        return job.inputs.base is not None and job.inputs.snapshot is not None

    def validate(self, job: ClientJob, candidate_artifact: ArtifactMetadata) -> str:
        """B's final validation: WAPE of the candidate and the base on the frozen data."""
        value = job.value
        if job.inputs.base is None or job.inputs.snapshot is None:
            raise RuntimeError("final validation has no frozen preparation inputs")
        base = self._loader.load(job.inputs.base)
        candidate = self._loader.load(candidate_artifact)
        contract = validate_fl_artifact_manifest(candidate.manifest)
        if not isinstance(contract, RoundGlobalArtifact):
            raise RuntimeError("final validation candidate is not a ROUND_GLOBAL artifact")
        validate_model_compatibility(base, candidate)
        if value.fl_topology is None and (
            value.round_indicator is None
            or contract.fl_metadata.round_ind != value.round_indicator - 1
        ):
            # B: the candidate is the Server's previous round. A hierarchical Leaf receives the
            # Root's reference, whose round may differ from its parent's command.
            raise RuntimeError("final validation candidate identity does not match the command")
        if contract.fl_metadata.ml_corre_id != value.ml_correlation_id:
            raise RuntimeError("final validation candidate does not match the upper process")
        evaluation = self._workload.validation_metrics(job, base, candidate)
        window = job.inputs.snapshot.time_window
        published = self._publish(
            job,
            candidate,
            candidate.model,
            {
                "result_type": "ACCURACY_CHECK",
                "evaluation": {
                    "evaluation_stage": "FINAL_VALIDATION",
                    "evaluation_sample_count": evaluation.sample_count,
                    "start_time": window.start_time.isoformat(),
                    "end_time": window.stop_time.isoformat(),
                    "base": {
                        "absolute_error_sum": evaluation.base_error,
                        "absolute_actual_sum": evaluation.base_actual,
                    },
                    "candidate": {
                        "absolute_error_sum": evaluation.candidate_error,
                        "absolute_actual_sum": evaluation.candidate_actual,
                    },
                },
            },
        )
        logger.info(
            "FL client final validation ready subscription_id=%s round=%s samples=%s",
            job.subscription_id,
            value.round_indicator,
            evaluation.sample_count,
        )
        return published

    def cancel(self, ml_correlation_id: str) -> None:
        """Local training holds no lower resources; a dropped round just goes unreported."""
        del ml_correlation_id

    def _publish(self, job: ClientJob, base: LoadedBundle, model, result: dict) -> str:
        """Publish a ROUND_LOCAL artifact; result carries result_type and its evidence."""
        value = job.value
        participant_id = self._nwdaf_context.get().nf_instance_id
        if not participant_id:
            raise RuntimeError("containing NWDAF identity is unavailable")
        result_type = result.pop("result_type")
        published = self._workspace.publish(
            process_id=value.ml_correlation_id or "",
            participant_id=participant_id,
            round_indicator=value.round_indicator or 0,
            role="ROUND_LOCAL",
            base=base,
            model=model,
            owner_plan_id=value.ml_correlation_id,
            metadata={
                "artifact_role": "ROUND_LOCAL",
                "result_type": result_type,
                "fl_metadata": {
                    "ml_corre_id": value.ml_correlation_id,
                    "round_ind": value.round_indicator,
                    "participant_nf_instance_id": participant_id,
                    "training_scope": job.scope.model_dump(by_alias=True, mode="json"),
                    **result,
                },
            },
        )
        return published.url


def _leaf_report(nf_instance_id: str, node: FlTopologyNode) -> FlTopologyReport:
    """The preparation flTopologyReport of a training node: itself, without children."""
    values: dict[str, object] = {"nfInstanceId": nf_instance_id}
    if node.policy is not None:
        values["policy"] = node.policy.model_dump(by_alias=True, mode="json")
    if node.strategy is not None:
        values["strategy"] = node.strategy.model_dump(by_alias=True, mode="json")
    if node.report_after is not None:
        values["reportAfter"] = node.report_after.model_dump(by_alias=True, mode="json")
    return FlTopologyReport.model_validate(values)
