"""BranchWork: the LocalWork of a hierarchical Branch, one lower round per upper round."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.config import FLServerSettings
from py_mtlf.core.experiment_recording import ExperimentRecorder
from py_mtlf.core.fl.artifacts import (
    FLArtifactContractError,
    RoundGlobalArtifact,
    hierarchy_aggregate_metadata,
    validate_model_compatibility,
)
from py_mtlf.core.fl.client import ClientJob, RoundInput
from py_mtlf.core.fl.participant import (
    ParticipantTarget,
    ProcedureSpec,
    artifact_metadata,
)
from py_mtlf.core.fl.procedure import FLProcedure, RoundPolicy
from py_mtlf.core.fl.procedure_table import FLProcedureTable
from py_mtlf.core.fl.workspace import FLWorkspace, FLWorkspaceArtifact
from py_mtlf.core.fl_candidate_orchestration import (
    CandidatePool,
    CandidateStatusCause,
    LocalContractDefaults,
    LocalExecutionRole,
    resolve_effective_node_contract,
)
from py_mtlf.core.fl_experiment import ExperimentRole, FLExperimentRegistry
from py_mtlf.core.fl_hierarchy_discovery import HierarchyNodeResolver, HierarchyNodeRole
from py_mtlf.core.trainer import LoadedBundle, TrustedBundleLoader
from py_mtlf.core.workloads import (
    IMAGE_CLASSIFICATION_EVENT,
    WorkloadContractError,
    WorkloadProfile,
    image_training_contract,
    validate_image_manifest,
)
from py_mtlf.wire.fl_topology import FlReportAfter, FlTopologyReport
from py_mtlf.wire.ml_model import MLEventSubscription
from py_mtlf.wire.ml_model_training import DCCFEvent, NwdafMLModelTrainSubsc
from py_mtlf.wire.training_errors import InvalidParameter, RequirementsError


@dataclass
class _LowerProcess:
    procedure: FLProcedure
    candidate_pool: CandidatePool
    next_round: int = 0


class BranchWork:
    """Run the Branch's children through a lower FLProcedure.

    The Branch forwards the model reference it received unchanged (reportAfter is one round)
    and reports HIERARCHY_AGGREGATE; it does not choose a ModelTransport.
    """

    def __init__(
        self,
        *,
        resolver: HierarchyNodeResolver,
        nwdaf_context: NwdafContextClient,
        workspace: FLWorkspace,
        procedures: FLProcedureTable,
        experiments: FLExperimentRegistry,
        server_settings: FLServerSettings,
        callback_margin_seconds: int,
        experiment_recorder: ExperimentRecorder | None = None,
    ) -> None:
        self._resolver = resolver
        self._nwdaf_context = nwdaf_context
        self._workspace = workspace
        self._procedures = procedures
        self._experiments = experiments
        self._server_settings = server_settings
        self._callback_margin_seconds = callback_margin_seconds
        self._experiment_recorder = experiment_recorder
        self._loader = TrustedBundleLoader()
        self._lock = threading.RLock()
        self._lower: dict[str, _LowerProcess] = {}
        self._closing = False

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
        return self._prepare_children(job.value, job.reservation_id)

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

    def validate(self, job: ClientJob, candidate: LoadedBundle) -> str:
        """Never reached: a Branch freezes no dataset, so validation is refused with 403."""
        del job, candidate
        raise RuntimeError("a Branch does not run final validation")

    def cancel(self, ml_correlation_id: str) -> None:
        with self._lock:
            lower = self._lower.pop(ml_correlation_id, None)
        if lower is not None:
            lower.procedure.cancel("parent cancelled preparation")

    def close(self) -> None:
        with self._lock:
            self._closing = True
            lowers = tuple(self._lower.values())
            self._lower.clear()
        for lower in lowers:
            lower.procedure.cancel("Branch preparation coordinator is closing")

    def _prepare_children(
        self, representation: NwdafMLModelTrainSubsc, reservation_id: str
    ) -> FlTopologyReport:
        node = representation.fl_topology
        ml_correlation_id = representation.ml_correlation_id or ""
        if node is None or not ml_correlation_id.strip():
            raise ValueError("protocol Branch preparation requires topology and mlCorreId")
        event = representation.ml_event_subscriptions[0]
        if self._nwdaf_context.get().nf_instance_id != node.nf_instance_id:
            raise RuntimeError("protocol Branch topology recipient changed")
        contract = resolve_effective_node_contract(
            node, role=LocalExecutionRole.INTERMEDIATE, defaults=LocalContractDefaults()
        )
        with self._lock:
            if ml_correlation_id in self._lower:
                raise RuntimeError("protocol Branch preparation already exists")
        pool = CandidatePool(contract)
        for child in contract.explicit_children:
            if child.enabled is False:
                continue
            role = HierarchyNodeRole.BRANCH if child.children else HierarchyNodeRole.LEAF
            pool.set_resolved(
                self._resolver.resolve(
                    nf_instance_id=child.nf_instance_id,
                    role=role,
                    ml_event=event.ml_event,
                    model_interoperability=event.model_interoperability,
                )
            )
        procedure = self._procedures.start(
            ProcedureSpec(
                ml_correlation_id=ml_correlation_id,
                ml_event=event.ml_event,
                ml_event_filter=dict(event.ml_event_filter),
                model_interoperability=event.model_interoperability,
                base_model=representation.ml_model_infos[0],
                data_event=DCCFEvent(nwdafEvent=event.ml_event),
                owner_plan_id=ml_correlation_id,
            ),
            transport=None,
            reservation_id=reservation_id,
        )
        try:
            self._establish(procedure, pool, contract, ml_correlation_id)
            with self._lock:
                if self._closing:
                    raise RuntimeError("Branch preparation coordinator is closing")
                self._lower[ml_correlation_id] = _LowerProcess(procedure, pool)
        except Exception:
            procedure.cancel("Branch preparation failed")
            raise
        return pool.snapshot()

    def _establish(
        self, procedure: FLProcedure, pool: CandidatePool, contract, ml_correlation_id: str
    ) -> None:
        """Prepare candidates one at a time until the pool has enough ACTIVE children."""
        recorder = self._experiment_recorder
        while not pool.ready():
            intents = pool.next_establishment_intents(1)
            if not intents:
                raise RuntimeError("protocol Branch candidate pool did not reach readiness")
            intent = intents[0]
            if recorder is not None:
                recorder.record_decision(
                    ml_correlation_id=ml_correlation_id,
                    record_type="CANDIDATE_SELECTION",
                    candidateNfInstanceIds=[item.nf_instance_id for item in pool.records()],
                    selectedNfInstanceIds=[intent.nf_instance_id],
                )
            procedure.add_participants((self._target(intent, contract),))
            outcome = next(
                item
                for item in procedure.collect_preparation()
                if item.nf_instance_id == intent.nf_instance_id
            )
            report = outcome.notification.fl_topology_report if outcome.notification else None
            failure = outcome.failure
            if report is None and not failure:
                failure = CandidateStatusCause.REQUIREMENTS_NOT_MET.value
            applied = pool.complete_establishment(
                intent.nf_instance_id,
                resource_location=outcome.resource_location,
                failure_cause=failure or None,
            )
            if not applied:
                raise RuntimeError("protocol Branch candidate completion became stale")
            if report is not None and not failure:
                pool.attach_child_report(intent.nf_instance_id, report)
                if recorder is not None:
                    recorder.record_decision(
                        ml_correlation_id=ml_correlation_id,
                        record_type="EDGE_CONFIRMED",
                        childNfInstanceId=intent.nf_instance_id,
                        subscriptionId=unquote(
                            urlsplit(outcome.resource_location).path.rsplit("/", 1)[-1]
                        ),
                    )

    def _target(self, intent, contract) -> ParticipantTarget:
        if intent.target is None:
            raise RuntimeError("protocol Branch candidate target is unresolved")
        instruction = intent.instruction
        updates = {}
        if instruction.strategy is None:
            updates["strategy"] = contract.strategy.as_wire()
        if instruction.report_after is None:
            branch = intent.role is HierarchyNodeRole.BRANCH
            updates["report_after"] = FlReportAfter(
                count=1 if branch else self._server_settings.client_training.epochs,
                unit="round" if branch else "epoch",
            )
        if updates:
            instruction = instruction.model_copy(update=updates, deep=True)
        return ParticipantTarget(
            nf_instance_id=intent.nf_instance_id,
            target=intent.target.target,
            topology=instruction,
        )

    def run_round(self, job: ClientJob, round_input: RoundInput) -> str:
        """One lower round per upper round, forwarding the upper model reference."""
        representation = job.value
        ml_correlation_id = representation.ml_correlation_id or ""
        upper_round = representation.round_indicator
        if not ml_correlation_id or upper_round is None:
            raise ValueError("protocol Branch round requires procedure and round identity")
        report = representation.ml_training_report_info
        parent_budget = report.maximum_response_time if report is not None else None
        if parent_budget is None or parent_budget <= self._callback_margin_seconds:
            raise RuntimeError("protocol Branch budget cannot contain lower execution")
        input_contract = round_input.contract
        if input_contract.fl_metadata.ml_corre_id != ml_correlation_id:
            raise RuntimeError("protocol Branch input belongs to another procedure")
        with self._lock:
            lower = self._lower.get(ml_correlation_id)
            if lower is None:
                raise RuntimeError("protocol Branch lower process is unavailable")
            lower_round = lower.next_round
            lower.next_round += 1
        policy = lower.candidate_pool.contract.policy
        outcome = lower.procedure.run_round(
            round_indicator=lower_round,
            round_input=round_input.artifact,
            selected=lower.candidate_pool.select_round().participant_nf_instance_ids,
            policy=RoundPolicy(
                selection_method=policy.selection_method,
                minimum_available_nodes=policy.minimum_available_nodes,
                fraction_train=policy.fraction_train,
                minimum_train_nodes=policy.minimum_train_nodes,
                accept_failures=policy.accept_failures,
                minimum_completion_rate=policy.minimum_completion_rate,
            ),
            reference=round_input.model.model_copy(deep=True),
            input_round=input_contract.fl_metadata.round_ind,
            timeout_seconds=parent_budget - self._callback_margin_seconds,
        )
        if self._experiment_recorder is not None:
            self._experiment_recorder.record_decision(
                ml_correlation_id=ml_correlation_id,
                record_type="ROUND_AGGREGATION",
                roundInd=lower_round,
                accepted=outcome.accepted,
                selectedNfInstanceIds=list(outcome.selected),
                successfulNfInstanceIds=list(outcome.successful),
                failedNfInstanceIds=list(outcome.failed),
            )
        if not outcome.accepted or outcome.aggregate is None:
            raise RuntimeError("protocol Branch lower round did not reach completion policy")
        return self._publish_aggregate(
            job, round_input.bundle, outcome.aggregate, lower_round, upper_round
        ).url

    def _publish_aggregate(
        self,
        job: ClientJob,
        upper_input: LoadedBundle,
        lower_global: FLWorkspaceArtifact,
        lower_round: int,
        upper_round: int,
    ) -> FLWorkspaceArtifact:
        """Publish the lower ROUND_GLOBAL as this Branch's HIERARCHY_AGGREGATE result."""
        ml_correlation_id = job.value.ml_correlation_id or ""
        if not isinstance(lower_global.contract, RoundGlobalArtifact):
            raise RuntimeError("protocol Branch lower result is not ROUND_GLOBAL")
        lower_model = self._loader.load(artifact_metadata(lower_global))
        recorder = self._experiment_recorder
        if recorder is not None and recorder.validation_enabled:
            recorder.record_model_evaluation(
                ml_correlation_id=ml_correlation_id,
                evaluation_stage="BRANCH_DOMAIN",
                round_indicator=lower_round,
                model=lower_model.model,
                manifest=lower_model.manifest,
            )
        try:
            validate_model_compatibility(upper_input, lower_model)
        except FLArtifactContractError as error:
            raise RuntimeError("lower ROUND_GLOBAL does not match the upper round input") from error
        return self._workspace.publish(
            process_id=ml_correlation_id,
            participant_id=self._nwdaf_context.get().nf_instance_id,
            round_indicator=upper_round,
            role="ROUND_LOCAL",
            base=upper_input,
            model=lower_model.model,
            owner_plan_id=ml_correlation_id,
            metadata=hierarchy_aggregate_metadata(
                ml_correlation_id=ml_correlation_id,
                round_indicator=upper_round,
                branch_nf_instance_id=self._nwdaf_context.get().nf_instance_id,
                training_scope=job.scope,
                lower_global=lower_global.contract.fl_metadata,
            ),
        )
