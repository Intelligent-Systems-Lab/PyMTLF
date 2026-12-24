"""BranchWork: the LocalWork of a hierarchical Branch, one lower round per upper round."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import unquote, urlsplit

from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.config import FLClientSettings
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.experiment_recording import ExperimentRecorder
from py_mtlf.core.fl.artifacts import (
    FLArtifactContractError,
    RoundGlobalArtifact,
    hierarchy_accuracy_metadata,
    hierarchy_aggregate_metadata,
    validate_model_compatibility,
)
from py_mtlf.core.fl.client import ClientJob, RoundInput
from py_mtlf.core.fl.discovery import (
    NodeResolver,
    NodeRole,
    ResolvedNode,
    tracking_area_keys,
)
from py_mtlf.core.fl.participant import (
    CandidateStatusCause,
    ParticipantTarget,
    ProcedureSpec,
    RoundPolicy,
    artifact_metadata,
    ranked,
    select_round,
)
from py_mtlf.core.fl.procedure import FLProcedure
from py_mtlf.core.fl.procedure_table import FLProcedureTable
from py_mtlf.core.fl.validation_results import read_validation_result
from py_mtlf.core.fl.workloads import TRAFFIC_EVENT, check_traffic_base, traffic_violations
from py_mtlf.core.fl.workspace import FLWorkspace, FLWorkspaceArtifact
from py_mtlf.core.fl_hierarchy import normalize_nf_instance_id
from py_mtlf.core.trainer import LoadedBundle, TrustedBundleLoader
from py_mtlf.core.workloads import (
    IMAGE_CLASSIFICATION_EVENT,
    WorkloadContractError,
    WorkloadProfile,
    image_training_contract,
    validate_image_manifest,
)
from py_mtlf.wire.fl_topology import (
    FlReportAfter,
    FlTopologyNode,
    FlTopologyReport,
    FlTopologyReportNode,
)
from py_mtlf.wire.ml_model import MLEventSubscription
from py_mtlf.wire.ml_model_training import NwdafMLModelTrainSubsc
from py_mtlf.wire.training_errors import InvalidParameter


@dataclass
class _Child:
    """One explicit child of the Branch and how far its preparation got."""

    node: FlTopologyNode
    changed_at: datetime
    status: str = "UNCONFIRMED"
    cause: str | None = None
    report: FlTopologyReport | None = None

    @property
    def priority(self) -> int:
        return self.node.priority or 0

    def set(self, status: str, cause: str | None = None) -> None:
        self.status = status
        self.cause = cause
        self.changed_at = datetime.now(UTC)


@dataclass
class _LowerProcess:
    procedure: FLProcedure
    policy: RoundPolicy
    priorities: dict[str, int]  # the ACTIVE children; they take part in every lower round
    next_round: int = 0


class BranchWork:
    """Run the Branch's children through a lower FLProcedure.

    The Branch forwards the model reference it received unchanged (reportAfter is one round)
    and reports HIERARCHY_AGGREGATE; it does not choose a ModelTransport. Final validation is
    forwarded the same way: the Branch holds no data, so its children evaluate for it.
    """

    def __init__(
        self,
        *,
        resolver: NodeResolver,
        nwdaf_context: NwdafContextClient,
        workspace: FLWorkspace,
        procedures: FLProcedureTable,
        settings: FLClientSettings,
        experiment_recorder: ExperimentRecorder | None = None,
    ) -> None:
        self._resolver = resolver
        self._nwdaf_context = nwdaf_context
        self._workspace = workspace
        self._procedures = procedures
        self._callback_margin_seconds = settings.callback_deadline_margin_seconds
        self._interoperability = frozenset(settings.model_interoperability_ids)
        self._experiment_recorder = experiment_recorder
        self._loader = TrustedBundleLoader()
        self._lock = threading.RLock()
        # A procedure is in _preparing while its children are prepared, then in _lower.
        self._preparing: dict[str, FLProcedure] = {}
        self._lower: dict[str, _LowerProcess] = {}
        self._closing = False

    def violations(self, value: NwdafMLModelTrainSubsc) -> list[InvalidParameter]:
        event = value.ml_event_subscriptions[0]
        node = value.fl_topology
        if node is None:
            return [InvalidParameter("flTopology", "is required for a Branch")]
        violations = self._model_violations(event)
        if violations:
            return violations
        policy = node.policy
        return [
            InvalidParameter(path, "has no protocol value")
            for path, value in (
                ("policy.selectionMethod", policy and policy.selection_method),
                ("policy.minAvailableNodes", policy and policy.minimum_available_nodes),
                ("policy.fractionTrain", policy and policy.fraction_train),
                ("policy.minTrainNodes", policy and policy.minimum_train_nodes),
                ("policy.acceptFailures", policy and policy.accept_failures),
                ("strategy", node.strategy),
            )
            if value is None
        ]

    def _model_violations(self, event: MLEventSubscription) -> list[InvalidParameter]:
        """A Branch passes on traffic and image models; it trains neither."""
        if event.ml_event == TRAFFIC_EVENT:
            return traffic_violations(event, self._interoperability)
        try:
            image_training_contract(event.ml_event, event.model_interoperability)
        except WorkloadContractError as error:
            return [InvalidParameter("mLEventSubscs[0]", str(error))]
        return []

    def prepare(self, job: ClientJob) -> FlTopologyReport | None:
        """Prepare every child (lower Create) and report them."""
        return self._prepare_children(job)

    def check_base(self, bundle: LoadedBundle, event: MLEventSubscription) -> None:
        if event.ml_event == TRAFFIC_EVENT:
            check_traffic_base(bundle, event)
            return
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

    def can_validate(self, job: ClientJob) -> bool:
        """The children hold the data, so validation needs the lower process."""
        with self._lock:
            return job.value.ml_correlation_id in self._lower

    def validate(self, job: ClientJob, candidate: ArtifactMetadata) -> str:
        """Have every child validate the parent's candidate and report their results together."""
        representation = job.value
        ml_correlation_id = representation.ml_correlation_id or ""
        lower_timeout = self._lower_timeout(representation)
        lower, lower_round = self._next_lower_round(ml_correlation_id)
        outcome = lower.procedure.run_validation_round(
            round_indicator=lower_round,
            candidate=candidate,
            reference=representation.ml_model_infos[0].model_copy(deep=True),
            timeout_seconds=lower_timeout,
        )
        bundle = self._loader.load(candidate)
        subordinates = [
            summary
            for participant in lower.procedure.participants
            for summary in read_validation_result(
                self._workspace,
                participant,
                outcome.notifications[participant.nf_instance_id],
                bundle,
                ml_correlation_id=ml_correlation_id,
                round_indicator=lower_round,
            )
        ]
        upper_round = representation.round_indicator or 0
        branch_id = self._nwdaf_context.get().nf_instance_id
        return self._workspace.publish(
            process_id=ml_correlation_id,
            participant_id=branch_id,
            round_indicator=upper_round,
            role="ROUND_LOCAL",
            base=bundle,
            model=bundle.model,
            owner_plan_id=ml_correlation_id,
            metadata=hierarchy_accuracy_metadata(
                ml_correlation_id=ml_correlation_id,
                round_indicator=upper_round,
                branch_nf_instance_id=branch_id,
                training_scope=job.scope,
                subordinates=subordinates,
            ),
        ).url

    def cancel(self, ml_correlation_id: str) -> None:
        with self._lock:
            preparing = self._preparing.pop(ml_correlation_id, None)
            lower = self._lower.pop(ml_correlation_id, None)
        for procedure in (preparing, lower.procedure if lower is not None else None):
            if procedure is not None:
                procedure.cancel("parent deleted the Branch resource")

    def close(self) -> None:
        with self._lock:
            self._closing = True
            procedures = [*self._preparing.values()]
            procedures += [lower.procedure for lower in self._lower.values()]
            self._preparing.clear()
            self._lower.clear()
        for procedure in procedures:
            procedure.cancel("Branch preparation coordinator is closing")

    def _prepare_children(self, job: ClientJob) -> FlTopologyReport:
        representation = job.value
        node = representation.fl_topology
        ml_correlation_id = representation.ml_correlation_id or ""
        if node is None or not ml_correlation_id.strip():
            raise ValueError("protocol Branch preparation requires topology and mlCorreId")
        event = representation.ml_event_subscriptions[0]
        if self._nwdaf_context.get().nf_instance_id != node.nf_instance_id:
            raise RuntimeError("protocol Branch topology recipient changed")
        with self._lock:
            if ml_correlation_id in self._preparing or ml_correlation_id in self._lower:
                raise RuntimeError("protocol Branch preparation already exists")
        policy = RoundPolicy.from_wire(node.policy)
        now = datetime.now(UTC)
        children = {
            normalize_nf_instance_id(child.nf_instance_id): _Child(child, now)
            for child in node.children
        }
        targets = {
            nf_id: self._target(representation, child)
            for nf_id, child in children.items()
            if child.node.enabled is not False
        }
        # The children are asked for the data the parent asked this Branch for.
        requirement = representation.ml_model_training_infos[0].data_availability_requirement
        procedure = self._procedures.start(
            ProcedureSpec(
                ml_correlation_id=ml_correlation_id,
                ml_event=event.ml_event,
                ml_event_filter=dict(event.ml_event_filter),
                model_interoperability=event.model_interoperability,
                base_model=representation.ml_model_infos[0],
                data_event=requirement.input_events[0],
                owner_plan_id=ml_correlation_id,
                time_window=requirement.time_windows[0],
            ),
            transport=None,
        )
        try:
            self._register(job, ml_correlation_id, procedure)
            self._establish(procedure, node, policy, children, targets, ml_correlation_id)
            active = {
                nf_id: child.priority
                for nf_id, child in children.items()
                if child.status == "ACTIVE"
            }
            self._ready(ml_correlation_id, _LowerProcess(procedure, policy, active))
        except Exception:
            with self._lock:
                if self._preparing.get(ml_correlation_id) is procedure:
                    del self._preparing[ml_correlation_id]
            procedure.cancel("Branch preparation failed")
            raise
        return _report(node, policy, children)

    def _register(self, job: ClientJob, ml_correlation_id: str, procedure: FLProcedure) -> None:
        """Make the procedure reachable by cancel and close before the first child Create."""
        with self._lock:
            if self._closing:
                raise RuntimeError("Branch preparation coordinator is closing")
            self._preparing[ml_correlation_id] = procedure
        # A DELETE that came before the registration found nothing to cancel.
        if not job.wanted():
            raise RuntimeError("protocol Branch resource was deleted")

    def _ready(self, ml_correlation_id: str, lower: _LowerProcess) -> None:
        """Rounds and validation may use the process from here on."""
        with self._lock:
            # cancel and close take the procedure out of _preparing.
            if self._preparing.get(ml_correlation_id) is not lower.procedure:
                raise RuntimeError("protocol Branch preparation was cancelled")
            del self._preparing[ml_correlation_id]
            self._lower[ml_correlation_id] = lower

    def _establish(
        self,
        procedure: FLProcedure,
        node: FlTopologyNode,
        policy: RoundPolicy,
        children: dict[str, _Child],
        targets: dict[str, ParticipantTarget],
        ml_correlation_id: str,
    ) -> None:
        """Prepare the children one at a time, best first, until enough of them are ACTIVE."""
        recorder = self._experiment_recorder
        priorities = {nf_id: children[nf_id].priority for nf_id in targets}
        order = ranked(priorities, policy.selection_method)
        for nf_id in order:
            active = sum(child.status == "ACTIVE" for child in children.values())
            if active >= policy.minimum_available_nodes and active >= policy.minimum_train_nodes:
                return
            child = children[nf_id]
            if recorder is not None:
                recorder.record_decision(
                    ml_correlation_id=ml_correlation_id,
                    record_type="CANDIDATE_SELECTION",
                    candidateNfInstanceIds=sorted(children),
                    selectedNfInstanceIds=[nf_id],
                )
            child.set("DEPLOYING")
            procedure.add_participants((targets[nf_id],))
            outcome = next(
                item
                for item in procedure.collect_preparation()
                if item.nf_instance_id == nf_id
            )
            report = outcome.notification.fl_topology_report if outcome.notification else None
            failure = outcome.failure
            if report is None and not failure:
                failure = CandidateStatusCause.REQUIREMENTS_NOT_MET.value
            if failure:
                child.set("FAILED", failure)
                continue
            child.set("ACTIVE")
            child.report = report
            if recorder is not None:
                recorder.record_decision(
                    ml_correlation_id=ml_correlation_id,
                    record_type="EDGE_CONFIRMED",
                    childNfInstanceId=nf_id,
                    subscriptionId=unquote(
                        urlsplit(outcome.resource_location).path.rsplit("/", 1)[-1]
                    ),
                )
        active = sum(child.status == "ACTIVE" for child in children.values())
        if active < policy.minimum_available_nodes or active < policy.minimum_train_nodes:
            raise RuntimeError("protocol Branch candidate pool did not reach readiness")

    def _target(self, representation: NwdafMLModelTrainSubsc, child: _Child) -> ParticipantTarget:
        """The lower Create of one child: its instruction and its part of the requested data."""
        node = representation.fl_topology
        event = representation.ml_event_subscriptions[0]
        resolved = self._resolver.resolve(
            nf_instance_id=child.node.nf_instance_id,
            role=NodeRole.BRANCH if child.node.children else NodeRole.LEAF,
            ml_event=event.ml_event,
            model_interoperability=event.model_interoperability,
        )
        updates = {}
        if child.node.strategy is None:
            updates["strategy"] = node.strategy
        if child.node.report_after is None and child.node.children:
            updates["report_after"] = FlReportAfter(count=1, unit="round")
        return ParticipantTarget(
            nf_instance_id=resolved.nf_instance_id,
            target=resolved.target,
            topology=child.node.model_copy(update=updates, deep=True),
            ml_event_filter=_child_filter(event.ml_event_filter, resolved),
            target_ue=representation.target_reporting_ue,
        )

    def run_round(self, job: ClientJob, round_input: RoundInput) -> str:
        """One lower round per upper round, forwarding the upper model reference."""
        representation = job.value
        ml_correlation_id = representation.ml_correlation_id or ""
        upper_round = representation.round_indicator
        if not ml_correlation_id or upper_round is None:
            raise ValueError("protocol Branch round requires procedure and round identity")
        lower_timeout = self._lower_timeout(representation)
        input_contract = round_input.contract
        if input_contract.fl_metadata.ml_corre_id != ml_correlation_id:
            raise RuntimeError("protocol Branch input belongs to another procedure")
        lower, lower_round = self._next_lower_round(ml_correlation_id)
        outcome = lower.procedure.run_round(
            round_indicator=lower_round,
            round_input=round_input.artifact,
            selected=select_round(lower.priorities, lower.policy),
            policy=lower.policy,
            reference=round_input.model.model_copy(deep=True),
            input_round=input_contract.fl_metadata.round_ind,
            timeout_seconds=lower_timeout,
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

    def _lower_timeout(self, representation: NwdafMLModelTrainSubsc) -> int:
        """The parent's budget for this command less the time to report back."""
        report = representation.ml_training_report_info
        budget = report.maximum_response_time if report is not None else None
        if budget is None or budget <= self._callback_margin_seconds:
            raise RuntimeError("protocol Branch budget cannot contain lower execution")
        return budget - self._callback_margin_seconds

    def _next_lower_round(self, ml_correlation_id: str) -> tuple[_LowerProcess, int]:
        with self._lock:
            lower = self._lower.get(ml_correlation_id)
            if lower is None:
                raise RuntimeError("protocol Branch lower process is unavailable")
            lower_round = lower.next_round
            lower.next_round += 1
        return lower, lower_round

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


def _child_filter(event_filter: dict, child: ResolvedNode) -> dict | None:
    """The received filter with its TAIs limited to the ones the child serves.

    None, to forward the filter unchanged, when it names no TAI. The TAI objects stay as
    received: a Leaf compares its networkArea with the stored records for equality.
    """
    area = event_filter.get("networkArea") or {}
    tais = area.get("tais")
    if not tais:
        return None
    served = [tai for tai in tais if tracking_area_keys([tai]) & child.tracking_areas]
    if not served:
        raise RuntimeError(
            f"Branch child {child.nf_instance_id} serves none of the requested tracking areas"
        )
    return {**event_filter, "networkArea": {**area, "tais": served}}


def _report(
    node: FlTopologyNode, policy: RoundPolicy, children: dict[str, _Child]
) -> FlTopologyReport:
    """What the Branch tells its parent: its own values and the state of every child."""
    nodes = []
    for nf_id in sorted(children):
        child = children[nf_id]
        value: dict[str, object] = {
            "nfInstanceId": nf_id,
            "status": child.status,
            "statusTimestamp": child.changed_at.astimezone(UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
        }
        if child.cause is not None:
            value["statusCause"] = child.cause
        if child.report is not None:
            below = child.report
            for key, field in (
                ("policy", below.policy),
                ("strategy", below.strategy),
                ("reportAfter", below.report_after),
            ):
                if field is not None:
                    value[key] = field
            if below.children:
                value["children"] = list(below.children)
        nodes.append(FlTopologyReportNode.model_validate(value))
    return FlTopologyReport(
        nfInstanceId=normalize_nf_instance_id(node.nf_instance_id),
        policy=policy.as_wire(),
        strategy=node.strategy,
        reportAfter=node.report_after,
        children=nodes or None,
    )
