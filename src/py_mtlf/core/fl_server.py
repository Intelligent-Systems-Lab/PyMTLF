"""The flat FL Server: discover the Clients of the monitored scopes, train, validate, publish.

The rounds themselves are an FLProcedure; this module owns what surrounds them for B: choosing
the Clients, the final validation, publication and cutover.
"""

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from uuid import uuid4

from py_mtlf.clients.nrf import NrfClient
from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.config import FLServerSettings
from py_mtlf.core.accuracy_policy import AccuracyPolicy, ScopeReference
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.artifacts import (
    RoundLocalAccuracyCheckMetadata,
    RoundLocalArtifact,
    RoundLocalResultType,
    manifest_projection,
    validate_fl_artifact,
    validate_model_compatibility,
)
from py_mtlf.core.fl.participant import (
    ParticipantTarget,
    ProcedureSpec,
    artifact_metadata,
)
from py_mtlf.core.fl.procedure import FLProcedure, RoundPolicy
from py_mtlf.core.fl.procedure_table import FLProcedureTable
from py_mtlf.core.fl.round_model_adrf import RoundModelTransports
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.fl_experiment import (
    ExperimentLifecycle,
    ExperimentRegistryError,
    FLExperimentRegistry,
)
from py_mtlf.core.fl_orchestration import FlatExecutionRequest, FlatParticipantScope
from py_mtlf.core.model_records import ParticipantSampleCount
from py_mtlf.core.notification_delivery import ProvisionNotificationDispatcher
from py_mtlf.core.publication import PublicationCoordinator, ValidatedCandidate
from py_mtlf.core.seed_catalog import ModelCatalog
from py_mtlf.core.trainer import LoadedBundle, TrustedBundleLoader
from py_mtlf.core.training_scope import TrainingScopeDescriptor
from py_mtlf.core.validation_evidence import ValidationSummary, wape
from py_mtlf.wire.ml_model import MLEventNotification, MLModelAddress
from py_mtlf.wire.ml_model_training import DCCFEvent, NwdafMLModelTrainNotif
from py_mtlf.wire.private import SelectedTarget

logger = logging.getLogger(__name__)


class FLServerState(StrEnum):
    CREATED = "CREATED"
    DISCOVERING = "DISCOVERING"
    PREPARING = "PREPARING"
    TRAINING = "TRAINING"
    FINAL_VALIDATION = "FINAL_VALIDATION"
    VALIDATION_REJECTED = "VALIDATION_REJECTED"
    CANDIDATE_READY = "CANDIDATE_READY"
    PUBLISHING = "PUBLISHING"
    CUTOVER_PENDING = "CUTOVER_PENDING"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"


class FLServerAdmissionClosedError(RuntimeError):
    pass


class FLServerProcessConflictError(RuntimeError):
    pass


@dataclass(frozen=True)
class FLClientCandidate:
    target: SelectedTarget
    tracking_areas: tuple[str, ...]


@dataclass
class FLProcess:
    """One flat training request: the status the coordinator and cutover read."""

    process_id: str
    execution: FlatExecutionRequest
    state: FLServerState = FLServerState.CREATED
    current_round: int | None = None
    completed_rounds: int = 0
    failure: str = ""
    cleanup_failure: str = ""
    base_artifact_key: str = ""
    published_model_id: int | None = None
    experiment_reservation_id: str = ""
    validation_summaries: tuple[ValidationSummary, ...] = ()
    gate_would_accept: bool = False
    gate_rejection_reasons: tuple[str, ...] = ()
    condition: threading.Condition = field(
        default_factory=lambda: threading.Condition(threading.RLock())
    )


class FLClientResolver:
    def __init__(self, nwdaf_context: NwdafContextClient, nrf: NrfClient) -> None:
        self._nwdaf_context = nwdaf_context
        self._nrf = nrf

    def discover(
        self,
        scope: FlatParticipantScope,
        model_interoperability: str,
    ) -> tuple[FLClientCandidate, ...]:
        context = self._nwdaf_context.get()
        owner_id = _participant_nf_instance_id(scope)
        if not owner_id:
            raise RuntimeError(f"FL scope {scope.scope_key} has no participant NF instance ID")
        tracking_areas = _scope_tracking_area_values(scope)
        if not tracking_areas:
            raise RuntimeError(f"FL scope {scope.scope_key} has no tracking area")
        result = self._nrf.search(
            {
                "target-nf-type": "NWDAF",
                "requester-nf-type": "NWDAF",
                "target-nf-instance-id": owner_id,
                "service-names": "nnwdaf-mlmodeltraining",
                "ml-analytics-info-list": json.dumps(
                    [
                        {
                            "mlAnalyticsIds": [scope.ml_event],
                            "trackingAreaList": tracking_areas,
                            "flCapabilityType": "FL_CLIENT",
                            "mlModelInterInfo": {
                                "vendorList": [model_interoperability],
                            },
                        }
                    ],
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            }
        )
        profiles = result.get("nfInstances")
        if not isinstance(profiles, list):
            raise RuntimeError("NRF discovery returned malformed nfInstances")
        candidates = []
        required_areas = _scope_tais(scope)
        for profile in profiles:
            if not isinstance(profile, dict) or profile.get("nfStatus") != "REGISTERED":
                continue
            nf_id = str(profile.get("nfInstanceId", ""))
            areas = _fl_client_tracking_areas(profile, scope.ml_event, model_interoperability)
            if (
                not nf_id
                or nf_id != owner_id
                or nf_id == context.nf_instance_id
                or areas is None
                or not required_areas.issubset(areas)
            ):
                continue
            for service_id, service in _services(profile):
                if (
                    service.get("serviceName") != "nnwdaf-mlmodeltraining"
                    or service.get("nfServiceStatus") != "REGISTERED"
                ):
                    continue
                root = service.get("apiPrefix") or _derive_root(profile, service)
                if root:
                    candidates.append(
                        FLClientCandidate(
                            target=SelectedTarget(
                                nfInstanceId=nf_id,
                                nfServiceInstanceId=service_id,
                                serviceName="nnwdaf-mlmodeltraining",
                                apiRoot=str(root).rstrip("/"),
                            ),
                            tracking_areas=areas,
                        )
                    )
        return tuple(
            sorted(
                candidates,
                key=lambda item: (
                    item.target.nf_instance_id,
                    item.target.nf_service_instance_id,
                    item.target.api_root,
                ),
            )
        )


@dataclass(frozen=True)
class ClosedLoop:
    """What B's closed loop contributes around the rounds: the trigger, the base model and
    the publication of the result."""

    policy: AccuracyPolicy
    catalog: ModelCatalog
    publication: PublicationCoordinator | None = None
    provision_notifications: ProvisionNotificationDispatcher | None = None


class FLServerEngine:
    def __init__(
        self,
        server_settings: FLServerSettings,
        nwdaf_context: NwdafContextClient,
        loop: ClosedLoop,
        workspace: FLWorkspace,
        resolver: FLClientResolver,
        procedures: FLProcedureTable,
        transports: RoundModelTransports,
        experiments: FLExperimentRegistry | None = None,
    ) -> None:
        self._server_settings = server_settings
        self._nwdaf_context = nwdaf_context
        self._policy = loop.policy
        self._catalog = loop.catalog
        self._workspace = workspace
        self._resolver = resolver
        self._procedures = procedures
        self._transports = transports
        self._publication = loop.publication
        self._provision_notifications = loop.provision_notifications
        self._experiments = experiments or FLExperimentRegistry()
        self._loader = TrustedBundleLoader()
        self._lock = threading.RLock()
        self._processes: dict[str, FLProcess] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fl-server")
        self._closing = threading.Event()

    def close(self) -> None:
        self._closing.set()
        self._procedures.close()
        self._executor.shutdown(wait=True, cancel_futures=False)

    def start_flat(self, execution: FlatExecutionRequest) -> FLProcess:
        if self._closing.is_set():
            raise FLServerAdmissionClosedError("FL Server is closing")
        process = FLProcess(process_id=str(uuid4()), execution=execution)
        try:
            reservation = self._experiments.reserve_server(process.process_id)
            process.experiment_reservation_id = reservation.reservation_id
        except ExperimentRegistryError as error:
            raise FLServerProcessConflictError(str(error)) from error
        with self._lock:
            self._processes[process.process_id] = process
        try:
            self._executor.submit(self._run, process)
        except RuntimeError as error:
            process.state = FLServerState.FAILED
            process.failure = "FL Server request executor is unavailable"
            self._finish_experiment(process)
            with self._lock:
                self._processes.pop(process.process_id, None)
            raise FLServerAdmissionClosedError(process.failure) from error
        return process

    def mark_scope_adopted(
        self,
        family_key: tuple[str, str],
        model_id: int,
        scope_key: str,
    ) -> bool:
        if self._publication is None:
            return False
        completed = self._publication.mark_scope_adopted(family_key, model_id, scope_key)
        if not completed:
            return False
        with self._lock:
            process = next(
                (
                    item
                    for item in self._processes.values()
                    if item.published_model_id == model_id
                    and item.execution.model_family_id == family_key
                ),
                None,
            )
        if process is not None:
            process.state = FLServerState.COMPLETE
            self._finish_experiment(process)
        self._policy.complete_retrain(family_key)
        logger.info(
            "Federated model cutover complete model_id=%s family=%s",
            model_id,
            family_key,
        )
        return True

    def _run(self, process: FLProcess) -> None:
        execution = process.execution
        procedure: FLProcedure | None = None
        try:
            scopes = execution.participant_selection.participants
            logger.info(
                "Federated process started process_id=%s scopes=%s",
                process.process_id,
                [scope.scope_key for scope in scopes],
            )
            process.state = FLServerState.DISCOVERING
            current = self._catalog.current(execution.model_family_id)
            if current is None:
                raise RuntimeError("FL base model is no longer current")
            interoperability = current.descriptor.model_interoperability
            if not interoperability:
                raise RuntimeError("FL base model has no model interoperability identifier")
            process.base_artifact_key = current.artifact.key
            targets, scope_keys = self._discover(scopes, interoperability)
            procedure = self._procedures.start(
                ProcedureSpec(
                    ml_correlation_id=process.process_id,
                    ml_event=scopes[0].ml_event,
                    ml_event_filter={},
                    model_interoperability=interoperability,
                    base_model=MLEventNotification(
                        event=scopes[0].ml_event,
                        mLFileAddr=MLModelAddress(mLModelUrl=current.artifact.url),
                    ),
                    data_event=DCCFEvent(upfEvent="USER_DATA_USAGE_TRENDS"),
                ),
                transport=self._transports.select(),
            )
            self._prepare(process, procedure, targets)
            candidate = self._train(process, procedure, current.artifact)
            process.state = FLServerState.FINAL_VALIDATION
            self._validate(process, procedure, current.artifact, candidate, scope_keys)
            self._conclude(process, procedure, current, candidate)
        except Exception as error:
            process.state = FLServerState.FAILED
            process.failure = str(error)
            logger.exception("Federated process failed process_id=%s", process.process_id)
        finally:
            self._finish(process, procedure)

    def _discover(
        self, scopes: tuple[FlatParticipantScope, ...], interoperability: str
    ) -> tuple[list[ParticipantTarget], dict[str, str]]:
        discovered = [
            candidate
            for scope in sorted(scopes, key=lambda item: item.scope_key)
            for candidate in self._resolver.discover(scope, interoperability)
        ]
        assignments = _assign(scopes, tuple(discovered))
        targets = [
            ParticipantTarget(
                nf_instance_id=candidate.target.nf_instance_id,
                target=candidate.target,
                ml_event_filter=scope.ml_event_filter,
                target_ue=scope.target_ue,
            )
            for scope, candidate in assignments
        ]
        scope_keys = {c.target.nf_instance_id: scope.scope_key for scope, c in assignments}
        return sorted(targets, key=lambda item: item.nf_instance_id), scope_keys

    def _prepare(
        self, process: FLProcess, procedure: FLProcedure, targets: list[ParticipantTarget]
    ) -> None:
        process.state = FLServerState.PREPARING
        procedure.add_participants(targets)
        outcomes = procedure.collect_preparation()
        unprepared = [
            f"{item.nf_instance_id}: "
            + (item.failure or "no preparation result or training was terminated")
            for item in outcomes
            if item.failure
            or item.notification is None
            or item.notification.termination_request is not None
        ]
        if unprepared:
            raise RuntimeError("participant preparation failed: " + "; ".join(unprepared))
        logger.info(
            "Federated preparation complete process_id=%s participants=%s",
            process.process_id,
            [item.nf_instance_id for item in outcomes],
        )

    def _train(
        self, process: FLProcess, procedure: FLProcedure, base: ArtifactMetadata
    ) -> ArtifactMetadata:
        """Run the configured rounds over every participant; return the last global model."""
        current = self._catalog.current(process.execution.model_family_id)
        if current is None or current.artifact.key != process.base_artifact_key:
            raise RuntimeError("FL base model changed while participants were preparing")
        participant_ids = [item.nf_instance_id for item in procedure.participants]
        policy = RoundPolicy.all_required(len(participant_ids))
        process.state = FLServerState.TRAINING
        global_model = base
        for round_indicator in range(self._server_settings.round_count):
            process.current_round = round_indicator
            round_input = self._workspace.publish_round_input(
                process_id=process.process_id,
                server_nf_instance_id=self._nwdaf_context.get().nf_instance_id,
                round_indicator=round_indicator,
                base=self._loader.load(global_model),
                epochs=self._server_settings.client_training.epochs,
            )
            outcome = procedure.run_round(
                round_indicator=round_indicator,
                round_input=artifact_metadata(round_input),
                selected=participant_ids,
                policy=policy,
            )
            if not outcome.accepted or outcome.aggregate is None:
                raise RuntimeError(
                    f"round {round_indicator} failed at participants {list(outcome.failed)}"
                )
            global_model = artifact_metadata(outcome.aggregate)
            process.completed_rounds = round_indicator + 1
            logger.info(
                "Federated round aggregated process_id=%s round=%s artifact=%s",
                process.process_id,
                round_indicator,
                global_model.url,
            )
        return global_model

    def _validate(
        self,
        process: FLProcess,
        procedure: FLProcedure,
        base: ArtifactMetadata,
        candidate: ArtifactMetadata,
        scope_keys: dict[str, str],
    ) -> None:
        """Have every Client evaluate base and candidate on its frozen data (B-S9)."""
        round_indicator = self._server_settings.round_count
        process.current_round = round_indicator
        outcome = procedure.run_validation_round(
            round_indicator=round_indicator,
            candidate=candidate,
        )
        base_bundle = self._loader.load(base)
        candidate_bundle = self._loader.load(candidate)
        validate_model_compatibility(base_bundle, candidate_bundle)
        summaries = {
            participant.nf_instance_id: self._validation_summary(
                process,
                candidate_bundle,
                participant.nf_instance_id,
                participant.expected_scope,
                round_indicator,
                outcome.notifications[participant.nf_instance_id],
            )
            for participant in procedure.participants
        }
        self._apply_gate(process, summaries, scope_keys)

    def _validation_summary(
        self,
        process: FLProcess,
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
            str(address.model_url), process.process_id, f"validation-{nf_instance_id}"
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
            metadata.ml_corre_id != process.process_id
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
        process: FLProcess,
        summaries: dict[str, ValidationSummary],
        scope_keys: dict[str, str],
    ) -> None:
        """The performance gate (B-S9): recorded always, enforced only when configured."""
        ordered = [summaries[key] for key in sorted(summaries)]
        base_error = sum(item.base.absolute_error_sum for item in ordered)
        base_actual = sum(item.base.absolute_actual_sum for item in ordered)
        candidate_error = sum(item.candidate.absolute_error_sum for item in ordered)
        candidate_actual = sum(item.candidate.absolute_actual_sum for item in ordered)
        aggregate_base = base_error / base_actual
        aggregate_candidate = candidate_error / candidate_actual
        triggering = process.execution.triggering_scope_key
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
        process.validation_summaries = tuple(ordered)
        process.gate_would_accept = not reasons
        process.gate_rejection_reasons = tuple(reasons)
        logger.info(
            "Federated final validation evaluated process_id=%s "
            "base_wape=%s candidate_wape=%s gate_would_accept=%s enforced=%s",
            process.process_id,
            aggregate_base,
            aggregate_candidate,
            process.gate_would_accept,
            self._server_settings.final_validation.enforce_performance_gate,
        )

    def _conclude(
        self,
        process: FLProcess,
        procedure: FLProcedure,
        current,
        candidate: ArtifactMetadata,
    ) -> None:
        """Reject the candidate, or publish it and wait for the cutover (B-S10)."""
        if (
            self._server_settings.final_validation.enforce_performance_gate
            and not process.gate_would_accept
        ):
            process.state = FLServerState.VALIDATION_REJECTED
            logger.warning(
                "Federated candidate rejected process_id=%s reasons=%s",
                process.process_id,
                process.gate_rejection_reasons,
            )
        else:
            process.state = FLServerState.CANDIDATE_READY
            if self._publication is not None:
                self._publish(process, procedure, current, candidate)
        logger.info(
            "Federated final validation complete process_id=%s state=%s artifact=%s",
            process.process_id,
            process.state,
            candidate.url,
        )

    def _publish(
        self,
        process: FLProcess,
        procedure: FLProcedure,
        current,
        candidate: ArtifactMetadata,
    ) -> None:
        execution = process.execution
        process.state = FLServerState.PUBLISHING
        published = self._publication.publish(
            ValidatedCandidate(
                process_id=process.process_id,
                family_key=execution.model_family_id,
                base_artifact=current.artifact,
                candidate_artifact=candidate,
                participants=tuple(
                    ParticipantSampleCount(participantNfInstanceId=nf_id, sampleCount=count)
                    for nf_id, count in sorted(procedure.sample_counts().items())
                ),
                validation_summaries=process.validation_summaries,
                required_scope_keys=execution.required_cutover_scope_keys,
                gate_would_accept=process.gate_would_accept,
                gate_rejection_reasons=process.gate_rejection_reasons,
            )
        )
        process.published_model_id = published.model_id
        self._policy.begin_generation(
            execution.model_family_id,
            self._catalog.version_key_for_id(current.model_id),
            published.version_key,
            execution.required_cutover_scope_keys,
        )
        if self._provision_notifications is not None:
            self._provision_notifications.reconcile_family(execution.model_family_id)
        process.state = (
            FLServerState.CUTOVER_PENDING
            if execution.required_cutover_scope_keys
            else FLServerState.COMPLETE
        )

    def _finish(self, process: FLProcess, procedure: FLProcedure | None) -> None:
        awaiting_cutover = process.state is FLServerState.CUTOVER_PENDING
        if not awaiting_cutover:
            self._begin_experiment_cleanup(process)
        if procedure is not None:
            procedure.close()
            process.cleanup_failure = procedure.cleanup_failure
        if not awaiting_cutover:
            self._policy.complete_retrain(process.execution.model_family_id)
            self._release_experiment(process)

    def _begin_experiment_cleanup(self, process: FLProcess) -> None:
        reservation_id = process.experiment_reservation_id
        if not reservation_id:
            return
        active = self._experiments.active()
        if active is None or active.reservation_id != reservation_id:
            return
        if active.lifecycle in {ExperimentLifecycle.PROVISIONAL, ExperimentLifecycle.ACTIVE}:
            active = self._experiments.mark_terminal(reservation_id, process.state.value)
        if active.lifecycle is ExperimentLifecycle.TERMINAL:
            self._experiments.begin_cleanup(reservation_id)

    def _release_experiment(self, process: FLProcess) -> None:
        active = self._experiments.active()
        if (
            process.experiment_reservation_id
            and active is not None
            and active.reservation_id == process.experiment_reservation_id
            and active.lifecycle is ExperimentLifecycle.CLEANING
        ):
            self._experiments.release(process.experiment_reservation_id)

    def _finish_experiment(self, process: FLProcess) -> None:
        self._begin_experiment_cleanup(process)
        self._release_experiment(process)


def _scope_tais(scope: FlatParticipantScope | ScopeReference) -> set[str]:
    return {_tai_key(item) for item in _scope_tracking_area_values(scope) if _tai_key(item)}


def _scope_tracking_area_values(
    scope: FlatParticipantScope | ScopeReference,
) -> list[dict]:
    area = scope.ml_event_filter.get("networkArea") or scope.ml_event_filter.get("aoi") or {}
    tais = area.get("tais") if isinstance(area, dict) else []
    return [dict(item) for item in tais or [] if isinstance(item, dict) and _tai_key(item)]


def _participant_nf_instance_id(scope: FlatParticipantScope | ScopeReference) -> str:
    value = getattr(scope, "participant_nf_instance_id", None)
    if value is None:
        value = getattr(scope, "consumer_id", "")
    return str(value).strip()


def _fl_client_tracking_areas(
    profile: dict,
    ml_event: str,
    model_interoperability: str,
) -> tuple[str, ...] | None:
    infos = []
    if isinstance(profile.get("nwdafInfo"), dict):
        infos.append(profile["nwdafInfo"])
    if isinstance(profile.get("nwdafInfoList"), dict):
        infos.extend(
            value for value in profile["nwdafInfoList"].values() if isinstance(value, dict)
        )
    areas = set()
    supported = False
    for info in infos:
        for entry in info.get("mlAnalyticsList") or []:
            if not isinstance(entry, dict):
                continue
            if ml_event not in (entry.get("mlAnalyticsIds") or []):
                continue
            if entry.get("flCapabilityType") not in {"FL_CLIENT", "FL_SERVER_AND_CLIENT"}:
                continue
            interoperability = entry.get("mlModelInterInfo") or {}
            if model_interoperability not in (interoperability.get("vendorList") or []):
                continue
            supported = True
            areas.update(
                _tai_key(item)
                for item in entry.get("trackingAreaList") or []
                if isinstance(item, dict) and _tai_key(item)
            )
    return tuple(sorted(areas)) if supported else None


def _services(profile: dict):
    values = [
        (str(item.get("serviceInstanceId", "")), item)
        for item in profile.get("nfServices") or []
        if isinstance(item, dict)
    ]
    values.extend(
        (str(item.get("serviceInstanceId") or key), item)
        for key, item in (profile.get("nfServiceList") or {}).items()
        if isinstance(item, dict)
    )
    return values


def _derive_root(profile: dict, service: dict) -> str:
    scheme = service.get("scheme")
    endpoints = service.get("ipEndPoints") or []
    endpoint = endpoints[0] if endpoints else {}
    host = service.get("fqdn") or profile.get("fqdn") or endpoint.get("ipv4Address")
    port = endpoint.get("port")
    if scheme not in {"http", "https"} or not host:
        return ""
    return f"{scheme}://{host}{f':{port}' if port else ''}"


def _tai_key(value: dict) -> str:
    plmn = value.get("plmnId") or {}
    mcc = str(plmn.get("mcc", ""))
    mnc = str(plmn.get("mnc", ""))
    tac = str(value.get("tac", ""))
    return f"{mcc}-{mnc}-{tac}" if mcc and mnc and tac else ""


def _assign(
    scopes: tuple[FlatParticipantScope | ScopeReference, ...],
    candidates: tuple[FLClientCandidate, ...],
) -> tuple[tuple[FlatParticipantScope | ScopeReference, FLClientCandidate], ...]:
    assignments = []
    used = set()
    for scope in sorted(scopes, key=lambda item: item.scope_key):
        owner_id = _participant_nf_instance_id(scope)
        required = _scope_tais(scope)
        eligible = tuple(
            item
            for item in candidates
            if item.target.nf_instance_id == owner_id
            and item.target.nf_instance_id not in used
            and (not required or required.intersection(item.tracking_areas))
        )
        if len(eligible) != 1:
            raise RuntimeError(
                f"configured participant {owner_id or '<missing>'} is not an eligible "
                f"unique FL Client for scope {scope.scope_key}"
            )
        candidate = eligible[0]
        assignments.append((scope, candidate))
        used.add(candidate.target.nf_instance_id)
    if len(assignments) < 2:
        raise RuntimeError("the first FL profile requires two distinct clients")
    return tuple(assignments)
