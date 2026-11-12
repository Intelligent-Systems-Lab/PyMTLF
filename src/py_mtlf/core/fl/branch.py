"""BranchWork: the LocalWork of a hierarchical Branch, one lower round per upper round."""

from py_mtlf.core.fl.client import ClientJob, RoundInput
from py_mtlf.core.fl_branch import FLBranchPreparationCoordinator
from py_mtlf.core.fl_candidate_orchestration import (
    LocalContractDefaults,
    LocalExecutionRole,
    resolve_effective_node_contract,
)
from py_mtlf.core.fl_experiment import ExperimentRole, FLExperimentRegistry
from py_mtlf.core.trainer import LoadedBundle
from py_mtlf.core.workloads import (
    IMAGE_CLASSIFICATION_EVENT,
    WorkloadContractError,
    WorkloadProfile,
    image_training_contract,
    validate_image_manifest,
)
from py_mtlf.wire.fl_topology import FlTopologyReport
from py_mtlf.wire.ml_model import MLEventSubscription
from py_mtlf.wire.ml_model_training import NwdafMLModelTrainSubsc
from py_mtlf.wire.training_errors import InvalidParameter, RequirementsError


class BranchWork:
    """Run the Branch's children through the lower FL Server process.

    The Branch forwards the upper model reference unchanged (reportAfter is one round) and
    reports HIERARCHY_AGGREGATE. The lower process is the existing Branch coordinator.
    """

    def __init__(
        self,
        coordinator: FLBranchPreparationCoordinator,
        experiments: FLExperimentRegistry,
        callback_margin_seconds: int,
    ) -> None:
        self._coordinator = coordinator
        self._experiments = experiments
        self._callback_margin_seconds = callback_margin_seconds

    def violations(self, value: NwdafMLModelTrainSubsc) -> list[InvalidParameter]:
        event = value.ml_event_subscriptions[0]
        node = value.fl_topology
        if node is None:
            return [InvalidParameter("flTopology", "is required for a Branch")]
        try:
            image_training_contract(event.ml_event, event.model_interoperability)
            resolve_effective_node_contract(
                node, role=LocalExecutionRole.INTERMEDIATE, defaults=LocalContractDefaults()
            )
        except RequirementsError as error:
            return list(error.violations)
        except WorkloadContractError as error:
            return [InvalidParameter("mLEventSubscs[0]", str(error))]
        return []

    def prepare(self, job: ClientJob) -> FlTopologyReport | None:
        """Bind the experiment to this Branch, then prepare every child (lower Create)."""
        ml_correlation_id = job.value.ml_correlation_id or ""
        experiment = self._experiments.for_client_subscription(job.subscription_id)
        if experiment is None:
            raise RuntimeError("Branch resource has no experiment reservation")
        if experiment.plan_id is None:
            self._experiments.bind_plan(
                job.reservation_id, ml_correlation_id, ExperimentRole.BRANCH
            )
        elif (
            experiment.plan_id != ml_correlation_id
            or experiment.assigned_role is not ExperimentRole.BRANCH
        ):
            raise RuntimeError("protocol hierarchy binding changed")
        return self._coordinator.prepare_protocol(
            representation=job.value, reservation_id=job.reservation_id
        )

    def check_base(self, bundle: LoadedBundle, event: MLEventSubscription) -> None:
        if bundle.manifest.get("model_interoperability") != event.model_interoperability:
            raise RuntimeError("FL preparation base model interoperability is incompatible")
        if bundle.workload_profile is not WorkloadProfile.IMAGE_CLASSIFICATION:
            raise RuntimeError("FL preparation model workload is incompatible")
        if (
            event.ml_event != IMAGE_CLASSIFICATION_EVENT
            or bundle.manifest.get("analytics_event") != event.ml_event
        ):
            raise RuntimeError("FL preparation image analytics event is incompatible")
        expected = image_training_contract(event.ml_event, event.model_interoperability)
        if validate_image_manifest(bundle.manifest) != expected:
            raise RuntimeError("FL preparation image dataset is incompatible")

    def run_round(self, job: ClientJob, round_input: RoundInput) -> str:
        published = self._coordinator.execute_protocol_round(
            representation=job.value,
            upper_input=round_input.bundle,
            upper_input_artifact=round_input.artifact,
            upper_model=round_input.model,
            upper_client_subscription_id=job.subscription_id,
            upper_training_scope=job.scope,
            callback_margin_seconds=self._callback_margin_seconds,
        )
        return published.url

    def validate(self, job: ClientJob, candidate: LoadedBundle) -> str:
        """Never reached: a Branch freezes no dataset, so validation is refused with 403."""
        del job, candidate
        raise RuntimeError("a Branch does not run final validation")

    def cancel(self, ml_correlation_id: str) -> None:
        self._coordinator.cancel(ml_correlation_id, "parent cancelled preparation")
