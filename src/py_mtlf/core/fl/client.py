"""The FL Client resource of TS 29.520 Nnwdaf_MLModelTraining, for flat and hierarchical FL.

One engine owns every resource. What a resource does with a round is a LocalWork: local
training, or one lower round on its children for a Branch. The only flat/hierarchical
distinction here is the choice of LocalWork: feature 3 (HierarchicalFLOrch) negotiated and
flTopology.children present selects the Branch work (unification design section 1.3).
"""

import copy
import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Protocol

from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.config import FLClientSettings
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.dataset import DatasetSnapshot
from py_mtlf.core.fl.admission import (
    check_validation,
    preparation_violations,
    reject_multi_round_branch,
    reject_retained_instruction,
    reject_topology_update,
)
from py_mtlf.core.fl.artifacts import (
    RoundInputArtifact,
    validate_fl_artifact_manifest,
    validate_model_compatibility,
)
from py_mtlf.core.fl.client_notify import Delivery, Outcome, ParentNotifier, deadline_after
from py_mtlf.core.fl.model_fetch import ModelFetcher
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.fl_experiment import (
    ExperimentLifecycle,
    ExperimentRegistryError,
    FLExperimentRegistry,
)
from py_mtlf.core.trainer import LoadedBundle, TrustedBundleLoader
from py_mtlf.core.training_scope import TrainingScopeDescriptor
from py_mtlf.wire.features import (
    HIERARCHICAL_FL_ORCHESTRATION_FEATURE,
    feature_intersection,
    feature_mask,
    includes_feature,
)
from py_mtlf.wire.fl_topology import FlTopologyReport, require_candidate_feature
from py_mtlf.wire.ml_model import MLEventNotification, MLEventSubscription, MLModelAddress
from py_mtlf.wire.ml_model_training import (
    DelayEventNotif,
    NwdafMLModelTrainNotif,
    NwdafMLModelTrainSubsc,
    NwdafMLModelTrainSubscPatch,
    TrainingResourceIdentity,
    apply_subscription_patch,
    has_candidate_patch_fields,
    has_candidate_subscription_fields,
    split_candidate_operations,
    validate_candidate_subscription_receiver,
    validate_fl_patch,
    validate_fl_subscription,
)
from py_mtlf.wire.training_errors import InvalidParameter, RequirementsError

logger = logging.getLogger(__name__)


class FLClientState(StrEnum):
    PREPARING = "PREPARING"
    PREPARED = "PREPARED"
    ROUND_RUNNING = "ROUND_RUNNING"
    VALIDATION_RUNNING = "VALIDATION_RUNNING"
    RESULT_PENDING = "RESULT_PENDING"
    READY = "READY"
    SUPERSEDED = "SUPERSEDED"
    FAILED = "FAILED"


RUNNING = frozenset(
    {FLClientState.PREPARING, FLClientState.ROUND_RUNNING, FLClientState.VALIDATION_RUNNING}
)
BUSY = RUNNING | {FLClientState.RESULT_PENDING}


class FLClientCapacityError(RuntimeError):
    pass


@dataclass
class PreparedInputs:
    """What preparation froze for the rounds: the base model and, for traffic, the dataset."""

    base: ArtifactMetadata | None = None
    snapshot: DatasetSnapshot | None = None
    sample_count: int = 0


@dataclass(frozen=True)
class ClientJob:
    subscription_id: str
    value: NwdafMLModelTrainSubsc
    scope: TrainingScopeDescriptor
    inputs: PreparedInputs
    reservation_id: str


@dataclass(frozen=True)
class RoundInput:
    bundle: LoadedBundle
    artifact: ArtifactMetadata
    contract: RoundInputArtifact
    model: MLEventNotification


class LocalWork(Protocol):
    """What a Client resource does for its parent: LocalTraining or BranchWork."""

    def violations(self, value: NwdafMLModelTrainSubsc) -> list[InvalidParameter]: ...

    def prepare(self, job: ClientJob) -> FlTopologyReport | None: ...

    def check_base(self, bundle: LoadedBundle, event: MLEventSubscription) -> None: ...

    def run_round(self, job: ClientJob, round_input: RoundInput) -> str: ...

    def validate(self, job: ClientJob, candidate: LoadedBundle) -> str: ...

    def cancel(self, ml_correlation_id: str) -> None: ...


@dataclass
class FLClientResource:
    subscription_id: str
    representation: NwdafMLModelTrainSubsc
    state: FLClientState
    scope: TrainingScopeDescriptor
    reservation_id: str
    work: LocalWork
    inputs: PreparedInputs = field(default_factory=PreparedInputs)
    work_slot: bool = False
    callback_slot: bool = False

    @property
    def identity(self) -> TrainingResourceIdentity:
        value = self.representation
        return TrainingResourceIdentity(
            subscription_id=self.subscription_id,
            ml_correlation_id=value.ml_correlation_id or "",
            notification_correlation_id=value.notification_correlation_id,
            expected_round_indicator=None if value.ml_preparation_flag else value.round_indicator,
            notification_method=(
                value.event_request.notification_method if value.event_request else None
            ),
        )


class FLClientEngine:
    def __init__(
        self,
        settings: FLClientSettings,
        nwdaf_context: NwdafContextClient,
        models: ModelFetcher,
        notifier: ParentNotifier,
        experiments: FLExperimentRegistry,
        workspace: FLWorkspace,
        local_training: LocalWork,
        branch_work: LocalWork | None,
    ) -> None:
        self._settings = settings
        self._nwdaf_context = nwdaf_context
        self._models = models
        self._notifier = notifier
        self._experiments = experiments
        self._workspace = workspace
        self._local = local_training
        self._branch = branch_work
        self._loader = TrustedBundleLoader()
        self._lock = threading.RLock()
        self._resources: dict[str, FLClientResource] = {}
        self._delay_timers: dict[str, threading.Timer] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=settings.max_concurrent_jobs, thread_name_prefix="fl-client"
        )
        self._work_capacity = threading.BoundedSemaphore(settings.max_concurrent_jobs)
        self._callback_capacity = threading.BoundedSemaphore(settings.callback_queue_size)
        self._closing = threading.Event()

    def close(self) -> None:
        self._closing.set()
        with self._lock:
            timers = tuple(self._delay_timers.values())
            self._delay_timers.clear()
        for timer in timers:
            timer.cancel()
        self._executor.shutdown(wait=True, cancel_futures=False)
        self._notifier.close()

    def get(self, subscription_id: str) -> FLClientResource:
        with self._lock:
            return self._view(self._required(subscription_id))

    def create(self, subscription_id: str, value: NwdafMLModelTrainSubsc) -> FLClientResource:
        if value.fl_topology is not None and not includes_feature(
            value.supported_features or "", HIERARCHICAL_FL_ORCHESTRATION_FEATURE
        ):
            # TS 29.500 6.6.2: the fields of a feature that was not negotiated take no effect, so
            # the request is a flat FL Client request.
            value = value.model_copy(update={"fl_topology": None}, deep=True)
        validate_fl_subscription(value)
        work = self._admit(value)
        accepted = (
            feature_mask(HIERARCHICAL_FL_ORCHESTRATION_FEATURE)
            if value.fl_topology is not None
            else ""
        )
        # TS 29.520 5.5.6 (suppFeats): the 201 response always carries the negotiated suppFeats.
        value = value.model_copy(
            update={
                "supported_features": feature_intersection(value.supported_features or "", accepted)
            },
            deep=True,
        )
        persistent, _operation = split_candidate_operations(value)
        self._reject_bound_branch_takeover(persistent.ml_correlation_id or "")
        try:
            reservation = self._experiments.reserve_client(
                subscription_id, persistent.ml_correlation_id or ""
            )
        except ExperimentRegistryError as error:
            raise FLClientCapacityError(str(error)) from error
        resource = FLClientResource(
            subscription_id=subscription_id,
            representation=persistent,
            state=FLClientState.PREPARING,
            scope=TrainingScopeDescriptor.from_training_request(persistent, 0),
            reservation_id=reservation.reservation_id,
            work=work,
        )
        try:
            superseded = self._insert(resource)
        except Exception:
            self._release_slots(resource)
            self._experiments.rollback_client(reservation.reservation_id, subscription_id)
            raise
        for old in superseded:
            self._terminate_superseded(old)
        return self.get(subscription_id)

    def replace(self, subscription_id: str, value: NwdafMLModelTrainSubsc) -> FLClientResource:
        validate_fl_subscription(value)
        if has_candidate_subscription_fields(value):
            with self._lock:
                resource = self._required(subscription_id)
                _ensure_mutable(resource)
                require_candidate_feature(True, resource.representation.supported_features or "")
            reject_topology_update(value.fl_topology is not None)
            reject_retained_instruction(value)
        persistent, _operation = split_candidate_operations(value)
        return self._replace(subscription_id, value, persistent)

    def patch(self, subscription_id: str, patch: NwdafMLModelTrainSubscPatch) -> FLClientResource:
        with self._lock:
            resource = self._required(subscription_id)
            _ensure_mutable(resource)
            validate_fl_patch(patch, resource.identity)
            require_candidate_feature(
                has_candidate_patch_fields(patch),
                resource.representation.supported_features or "",
            )
            reject_topology_update("fl_topology" in patch.model_fields_set)
            update = patch.model_dump(by_alias=True, exclude_unset=True, mode="json")
            value = apply_subscription_patch(resource.representation, patch)
            reject_retained_instruction(value)
            persistent, _operation = split_candidate_operations(value)
            if set(update) == {"mLTrainRepInfo"} and resource.state in RUNNING:
                # TS 23.288 6.2C.2.2 step 4a: a new deadline for the running operation.
                resource.representation = persistent
                self._schedule_delay(resource)
                return self._view(resource)
            if _same_representation(persistent, resource.representation):
                return self._view(resource)
            current_round = resource.representation.round_indicator
            if (
                current_round is not None
                and value.round_indicator is not None
                and value.round_indicator <= current_round
            ):
                raise RuntimeError("stale or conflicting FL round command")
        return self._replace(subscription_id, value, persistent)

    def delete(self, subscription_id: str) -> None:
        """DELETE removes the resource at any time; running work is dropped (section 3.4)."""
        with self._lock:
            resource = self._required(subscription_id)
            del self._resources[subscription_id]
            self._retire(resource)
        if resource.state is FLClientState.SUPERSEDED:
            return
        ml_correlation_id = resource.representation.ml_correlation_id or ""
        try:
            resource.work.cancel(ml_correlation_id)
            self._workspace.release_plan(ml_correlation_id)
        except (RuntimeError, ValueError):
            # Section 3.5: a failed cleanup is logged, not retried.
            logger.exception(
                "FL Client cleanup failed subscription_id=%s", resource.subscription_id
            )
        self._leave_experiment(resource)

    def _admit(self, value: NwdafMLModelTrainSubsc) -> LocalWork:
        """Return the LocalWork for an accepted Create; a request it cannot serve gets 403."""
        node = value.fl_topology
        if node is not None:
            reject_retained_instruction(value)
            reject_multi_round_branch(value)
            validate_candidate_subscription_receiver(
                value, self._nwdaf_context.get().nf_instance_id
            )
        violations = preparation_violations(value, self._settings.callback_deadline_margin_seconds)
        if violations:
            raise RequirementsError(violations)
        work = self._branch if node is not None and node.children else self._local
        if work is None:
            raise RequirementsError(
                [InvalidParameter("flTopology.children", "this FL Client does not act as a Branch")]
            )
        violations = work.violations(value)
        if violations:
            raise RequirementsError(violations)
        return work

    def _reject_bound_branch_takeover(self, ml_correlation_id: str) -> None:
        """Refuse a Create for a procedure a Branch resource has bound, before any change.

        A bound Branch leaves its experiment only through cleanup (_leave_experiment), which
        a new parent's Create cannot start; section 3.6 rebinds Leaves, never a Branch.
        """
        experiment = self._experiments.active()
        if (
            experiment is not None
            and experiment.plan_id is not None
            and experiment.upper_client_ml_correlation_id == ml_correlation_id
        ):
            raise RequirementsError(
                [InvalidParameter("mlCorreId", "is bound to a Branch resource of this FL Client")]
            )

    def _insert(self, resource: FLClientResource) -> list[FLClientResource]:
        """Store a new resource and start its preparation; return the resources it replaces.

        A-S9, D21: a Create for the same mlCorreId from another parent replaces the old
        resource as soon as it is accepted, and takes over the old resource's slots.
        """
        with self._lock:
            value = resource.representation
            if any(
                item.representation.notification_correlation_id == value.notification_correlation_id
                for item in self._resources.values()
            ):
                raise ValueError("notifCorreId must be unique")
            replaced = [
                item
                for item in self._resources.values()
                if item.state is not FLClientState.SUPERSEDED
                and item.representation.ml_correlation_id == value.ml_correlation_id
            ]
            self._acquire_slots(resource, replaced)
            self._resources[resource.subscription_id] = resource
            try:
                self._supersede(replaced)
                self._start(resource)
            except Exception:
                del self._resources[resource.subscription_id]
                raise
            return replaced

    def _replace(
        self,
        subscription_id: str,
        requested: NwdafMLModelTrainSubsc,
        persistent: NwdafMLModelTrainSubsc,
    ) -> FLClientResource:
        scope = TrainingScopeDescriptor.from_training_request(persistent, 0)
        with self._lock:
            resource = self._required(subscription_id)
            _ensure_mutable(resource)
            validate_fl_subscription(requested, resource.identity)
            if _same_representation(persistent, resource.representation):
                return self._view(resource)
            if resource.state in BUSY:
                raise RuntimeError("training resource has an operation in progress")
            previous = (resource.representation, resource.scope, resource.state)
            resource.representation = persistent.model_copy(deep=True)
            resource.scope = scope
            self._acquire_slots(resource, [])
            try:
                self._start(resource)
            except Exception:
                resource.representation, resource.scope, resource.state = previous
                self._release_slots(resource)
                raise
            return self._view(resource)

    def _start(self, resource: FLClientResource) -> None:
        """Start the operation the representation asks for; the caller holds the lock."""
        value = resource.representation
        target: Callable[[FLClientResource, int | None], None]
        if value.ml_preparation_flag:
            resource.state, target = FLClientState.PREPARING, self._run_preparation
        elif value.ml_accuracy_check_flag is not None or value.skip_fl_indicator is not None:
            check_validation(
                resource.representation,
                prepared=resource.inputs.base is not None and resource.inputs.snapshot is not None,
            )
            resource.state, target = FLClientState.VALIDATION_RUNNING, self._run_validation
        elif value.ml_model_infos and value.round_indicator is not None:
            resource.state, target = FLClientState.ROUND_RUNNING, self._run_round
        else:
            resource.state = FLClientState.READY
            self._release_slots(resource)
            return
        self._schedule_delay(resource)
        self._executor.submit(target, resource, value.round_indicator)

    def _run_preparation(self, resource: FLClientResource, round_indicator: int | None) -> None:
        job = self._job(resource)
        try:
            report = resource.work.prepare(job)
            # D19: the notification echoes mLModelInfos[0]; a hierarchical node adds its report.
            notification = NwdafMLModelTrainNotif(
                notifCorreId=job.value.notification_correlation_id,
                mlCorreId=job.value.ml_correlation_id,
                mLModelInfos=job.value.ml_model_infos[:1],
                **({"flTopologyReport": report} if report is not None else {}),
            )
        except Exception as error:
            logger.exception(
                "FL client preparation failed subscription_id=%s", resource.subscription_id
            )
            self._fail(resource, round_indicator, error)
            return
        self._complete(resource, round_indicator, notification, FLClientState.PREPARED)

    def _run_round(self, resource: FLClientResource, round_indicator: int | None) -> None:
        job = self._job(resource)
        try:
            round_input = self._round_input(job)
            if job.inputs.base is None:
                # Image and Branch work do not download the base at preparation (D21); the
                # first round input becomes the reference the later rounds must match.
                resource.work.check_base(round_input.bundle, job.value.ml_event_subscriptions[0])
                job.inputs.base = round_input.artifact
            validate_model_compatibility(self._loader.load(job.inputs.base), round_input.bundle)
            url = resource.work.run_round(job, round_input)
        except Exception as error:
            logger.exception("FL client round failed subscription_id=%s", resource.subscription_id)
            self._fail(resource, round_indicator, error)
            return
        self._complete(resource, round_indicator, _result(job.value, url), FLClientState.READY)

    def _run_validation(self, resource: FLClientResource, round_indicator: int | None) -> None:
        job = self._job(resource)
        try:
            artifact = self._models.fetch(
                job.value.ml_model_infos[0],
                job.value.ml_correlation_id or "",
                f"validation-{round_indicator}-candidate",
            )
            url = resource.work.validate(job, self._loader.load(artifact))
        except Exception as error:
            logger.exception(
                "FL client final validation failed subscription_id=%s", resource.subscription_id
            )
            self._fail(resource, round_indicator, error)
            return
        self._complete(resource, round_indicator, _result(job.value, url), FLClientState.READY)

    def _round_input(self, job: ClientJob) -> RoundInput:
        model = job.value.ml_model_infos[0]
        artifact = self._models.fetch(
            model,
            job.value.ml_correlation_id or "",
            f"round-{job.value.round_indicator}-input",
        )
        bundle = self._loader.load(artifact)
        contract = validate_fl_artifact_manifest(bundle.manifest)
        if not isinstance(contract, RoundInputArtifact):
            raise RuntimeError("FL round input is not a ROUND_INPUT artifact")
        if contract.fl_metadata.ml_corre_id != job.value.ml_correlation_id:
            raise RuntimeError("FL round input belongs to another procedure")
        if (
            job.value.fl_topology is None
            and contract.fl_metadata.round_ind != job.value.round_indicator
        ):
            # B: a flat round input is the Server's own round. A Leaf or Branch receives the
            # Root's reference forwarded unchanged, whose round may differ (A-S5).
            raise RuntimeError("FL round input identity does not match the command")
        return RoundInput(bundle=bundle, artifact=artifact, contract=contract, model=model)

    def _job(self, resource: FLClientResource) -> ClientJob:
        with self._lock:
            return ClientJob(
                subscription_id=resource.subscription_id,
                value=resource.representation.model_copy(deep=True),
                scope=resource.scope,
                inputs=resource.inputs,
                reservation_id=resource.reservation_id,
            )

    def _current(self, resource: FLClientResource, round_indicator: int | None) -> bool:
        """Background work is still wanted: same resource object, same round, still running."""
        return (
            self._resources.get(resource.subscription_id) is resource
            and resource.state in RUNNING
            and resource.representation.round_indicator == round_indicator
        )

    def _complete(
        self,
        resource: FLClientResource,
        round_indicator: int | None,
        notification: NwdafMLModelTrainNotif,
        success_state: FLClientState,
    ) -> None:
        with self._lock:
            current = self._current(resource, round_indicator)
            self._release_work_slot(resource)
            if not current:
                return
            resource.state = FLClientState.RESULT_PENDING
            self._cancel_delay(resource.subscription_id)
        self._deliver(resource, notification, success_state)

    def _fail(
        self, resource: FLClientResource, round_indicator: int | None, error: Exception
    ) -> None:
        with self._lock:
            current = self._current(resource, round_indicator)
            self._release_work_slot(resource)
            if not current:
                return
            resource.state = FLClientState.FAILED
            self._cancel_delay(resource.subscription_id)
        self._deliver(resource, _termination(resource.representation), FLClientState.FAILED)

    def _deliver(
        self,
        resource: FLClientResource,
        notification: NwdafMLModelTrainNotif,
        success_state: FLClientState,
    ) -> None:
        preparing = success_state is FLClientState.PREPARED

        def finished(outcome: Outcome) -> None:
            with self._lock:
                if self._is_live(resource) and outcome.status != "ABANDONED":
                    resource.state = (
                        success_state if outcome.status == "SUCCESS" else FLClientState.FAILED
                    )
                self._release_callback_slot(resource)

        self._notifier.deliver(
            self._delivery(resource, notification, self._response_seconds(resource, preparing)),
            wanted=lambda: not self._closing.is_set() and self._is_live(resource),
            finished=finished,
        )

    def _is_live(self, resource: FLClientResource) -> bool:
        with self._lock:
            return (
                self._resources.get(resource.subscription_id) is resource
                and resource.state is not FLClientState.SUPERSEDED
            )

    def _supersede(self, replaced: list[FLClientResource]) -> None:
        """Retire the resources a new Create replaces; the caller holds the lock."""
        for old in replaced:
            self._retire(old)
            old.state = FLClientState.SUPERSEDED
            old.inputs = PreparedInputs()
            self._experiments.remove_client(old.reservation_id, old.subscription_id)

    def _terminate_superseded(self, old: FLClientResource) -> None:
        """Tell the old parent once; a failed delivery does not affect the new parent (A-S9)."""

        def finished(outcome: Outcome) -> None:
            if outcome.status == "SUCCESS":
                logger.info(
                    "Delivered superseded FL Client termination subscription_id=%s",
                    old.subscription_id,
                )
            elif outcome.status_code is not None:
                with self._lock:
                    if self._resources.get(old.subscription_id) is old:
                        del self._resources[old.subscription_id]
                logger.info(
                    "Discarded superseded FL Client resource after explicit delivery "
                    "failure subscription_id=%s status=%s",
                    old.subscription_id,
                    outcome.status_code,
                )
            elif outcome.status == "FAILED":
                logger.warning(
                    "Superseded FL Client termination delivery remains pending "
                    "subscription_id=%s error=%s",
                    old.subscription_id,
                    outcome.detail,
                )

        self._notifier.deliver(
            self._delivery(old, _termination(old.representation), 0),
            wanted=lambda: self._resources.get(old.subscription_id) is old,
            finished=finished,
            resend=False,
        )

    def _leave_experiment(self, resource: FLClientResource) -> None:
        experiment = self._experiments.for_client_subscription(resource.subscription_id)
        if experiment is None:
            return
        reservation_id = experiment.reservation_id
        if experiment.plan_id is None:
            self._experiments.remove_client(reservation_id, resource.subscription_id)
            return
        # A Branch bound the experiment to its lower FL Server process.
        if experiment.lifecycle in {ExperimentLifecycle.PROVISIONAL, ExperimentLifecycle.ACTIVE}:
            experiment = self._experiments.mark_terminal(reservation_id, "CANCELLED")
        if experiment.lifecycle is ExperimentLifecycle.TERMINAL:
            self._experiments.begin_cleanup(reservation_id)
        remaining = self._experiments.remove_client(reservation_id, resource.subscription_id)
        if (
            remaining is not None
            and not remaining.upper_client_subscription_ids
            and remaining.server_process_id is None
        ):
            self._experiments.release(reservation_id)

    def _delivery(
        self,
        resource: FLClientResource,
        notification: NwdafMLModelTrainNotif,
        seconds: float,
    ) -> Delivery:
        return Delivery(
            notification_uri=str(resource.representation.notification_uri),
            payload=notification.model_dump(by_alias=True, exclude_none=True, mode="json"),
            ml_correlation_id=resource.representation.ml_correlation_id or "",
            subscription_id=resource.subscription_id,
            deadline=deadline_after(seconds),
        )

    def _response_seconds(self, resource: FLClientResource, preparing: bool) -> int:
        """maxResTime of the current request, or the configured fallback when it has none."""
        report = resource.representation.ml_training_report_info
        if report is not None and report.maximum_response_time is not None:
            return report.maximum_response_time
        fallback = self._settings.fallback_deadlines
        return fallback.preparation_timeout_seconds if preparing else fallback.round_timeout_seconds

    def _schedule_delay(self, resource: FLClientResource) -> None:
        """Ask for more time callback_deadline_margin_seconds before maxResTime ends (4a)."""
        self._cancel_delay(resource.subscription_id)
        maximum = self._response_seconds(resource, resource.state is FLClientState.PREPARING)
        delay = max(0.001, maximum - self._settings.callback_deadline_margin_seconds)
        timer = threading.Timer(
            delay,
            self._send_delay,
            args=(resource, resource.representation.round_indicator, maximum),
        )
        timer.daemon = True
        self._delay_timers[resource.subscription_id] = timer
        timer.start()

    def _cancel_delay(self, subscription_id: str) -> None:
        timer = self._delay_timers.pop(subscription_id, None)
        if timer is not None:
            timer.cancel()

    def _send_delay(
        self, resource: FLClientResource, round_indicator: int | None, expected_seconds: int
    ) -> None:
        with self._lock:
            if not self._current(resource, round_indicator):
                return
            value = resource.representation
            notification = NwdafMLModelTrainNotif(
                notifCorreId=value.notification_correlation_id,
                mlCorreId=value.ml_correlation_id,
                roundInd=(
                    None if resource.state is FLClientState.PREPARING else value.round_indicator
                ),
                delayEventNotif=DelayEventNotif(
                    delayEventInd=True,
                    delayCause="NEED_MORE_TIME",
                    expCompTime=expected_seconds,
                ),
            )
            delivery = self._delivery(
                resource, notification, self._settings.callback_deadline_margin_seconds
            )
        self._notifier.notify(delivery, wanted=lambda: True)

    def _acquire_slots(self, resource: FLClientResource, donors: list[FLClientResource]) -> None:
        """Give the resource a work and a callback slot, taken over from a donor that holds one
        or acquired from the capacity. The caller holds the lock."""
        work = next((item for item in donors if item.work_slot), None)
        callback = next((item for item in donors if item.callback_slot), None)
        if work is None and not self._work_capacity.acquire(blocking=False):
            raise FLClientCapacityError("FL client work capacity is exhausted")
        if callback is None and not self._callback_capacity.acquire(blocking=False):
            if work is None:
                self._work_capacity.release()
            raise FLClientCapacityError("FL client callback outbox is full")
        if work is not None:
            work.work_slot = False
        if callback is not None:
            callback.callback_slot = False
        resource.work_slot = resource.callback_slot = True

    def _release_work_slot(self, resource: FLClientResource) -> None:
        with self._lock:
            if resource.work_slot:
                resource.work_slot = False
                self._work_capacity.release()

    def _release_callback_slot(self, resource: FLClientResource) -> None:
        with self._lock:
            if resource.callback_slot:
                resource.callback_slot = False
                self._callback_capacity.release()

    def _release_slots(self, resource: FLClientResource) -> None:
        self._release_work_slot(resource)
        self._release_callback_slot(resource)

    def _retire(self, resource: FLClientResource) -> None:
        """Stop a deleted or superseded resource: its work and callback slots return now."""
        self._cancel_delay(resource.subscription_id)
        self._release_slots(resource)

    def _required(self, subscription_id: str) -> FLClientResource:
        resource = self._resources.get(subscription_id)
        if resource is None:
            raise KeyError(subscription_id)
        return resource

    @staticmethod
    def _view(resource: FLClientResource) -> FLClientResource:
        return replace(
            resource,
            representation=resource.representation.model_copy(deep=True),
            inputs=copy.copy(resource.inputs),
        )


def _ensure_mutable(resource: FLClientResource) -> None:
    if resource.state in {FLClientState.FAILED, FLClientState.SUPERSEDED}:
        raise RuntimeError("NOT_AVAILABLE_FOR_FL_PROCESS_ANYMORE")


def _same_representation(left: NwdafMLModelTrainSubsc, right: NwdafMLModelTrainSubsc) -> bool:
    return left.model_dump(by_alias=True, exclude_none=True, mode="json") == right.model_dump(
        by_alias=True, exclude_none=True, mode="json"
    )


def _result(value: NwdafMLModelTrainSubsc, url: str) -> NwdafMLModelTrainNotif:
    return NwdafMLModelTrainNotif(
        notifCorreId=value.notification_correlation_id,
        mlCorreId=value.ml_correlation_id,
        roundInd=value.round_indicator,
        mLModelInfos=[
            MLEventNotification(
                event=value.ml_event_subscriptions[0].ml_event,
                mLFileAddr=MLModelAddress(mLModelUrl=url),
            )
        ],
    )


def _termination(value: NwdafMLModelTrainSubsc) -> NwdafMLModelTrainNotif:
    return NwdafMLModelTrainNotif(
        notifCorreId=value.notification_correlation_id,
        mlCorreId=value.ml_correlation_id,
        roundInd=value.round_indicator,
        termTrainReq="NOT_AVAILABLE_ML_TRAIN",
    )
