"""FLProcedure: a node's local FL process as an FL Server, for flat and hierarchical FL alike.

One procedure is identified by mlCorreId. It creates the preparation subscriptions, patches each
round, waits for the results (extending the deadline on request), aggregates them and deletes the
subscriptions. Who the participants are, how a failed one is replaced, and what happens before
and after the rounds belong to the caller: the flat Server, the Root coordinator or BranchWork.
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from uuid import uuid4

from py_mtlf.clients.go import Reply, TransportError
from py_mtlf.config import FLServerSettings
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.artifacts import (
    LocalResultExpectation,
    RoundLocalResultType,
    accepted_sample_count,
    check_round_input,
    round_global_metadata,
    weighted_aggregate,
)
from py_mtlf.core.fl.candidates import CandidateStatusCause
from py_mtlf.core.fl.participant import (
    FLProcedureState,
    Participant,
    ParticipantTarget,
    PreparationOutcome,
    ProcedureSpec,
    RoundOutcome,
    Slot,
    creation_request,
    round_patch,
)
from py_mtlf.core.fl.round_model_adrf import ModelTransport
from py_mtlf.core.fl.training_ops import TrainingOperations
from py_mtlf.core.fl.workspace import FLWorkspace, FLWorkspaceArtifact
from py_mtlf.core.trainer import TrustedBundleLoader
from py_mtlf.core.training_scope import TrainingScopeDescriptor
from py_mtlf.wire.features import HIERARCHICAL_FL_ORCHESTRATION_FEATURE, includes_feature
from py_mtlf.wire.fl_topology import FlTopologyReport, require_candidate_feature
from py_mtlf.wire.ml_model import MLEventNotification
from py_mtlf.wire.ml_model_training import (
    MLTrainReportInfo,
    NwdafMLModelTrainNotif,
    NwdafMLModelTrainSubsc,
    NwdafMLModelTrainSubscPatch,
    has_candidate_notification_fields,
    validate_fl_notification,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RoundPolicy:
    """Who is selected each round and when the round counts (TS 23.288 section 6.2C.2.2)."""

    selection_method: str
    minimum_available_nodes: int
    fraction_train: float
    minimum_train_nodes: int
    accept_failures: bool
    minimum_completion_rate: float

    @classmethod
    def all_required(cls, node_count: int) -> RoundPolicy:
        """Select everyone and accept only if everyone succeeds (B)."""
        return cls("priority", node_count, 1.0, node_count, False, 1.0)

    def accepts(self, successful: int, selected: int) -> bool:
        if not self.accept_failures:
            return successful == selected
        return successful / selected >= self.minimum_completion_rate


def select_round(
    priorities: Mapping[str, int], policy: RoundPolicy, rng: random.Random | None = None
) -> tuple[str, ...]:
    """The participants of one round, by NF instance ID, out of the ACTIVE ones."""
    count = min(
        len(priorities),
        max(math.floor(len(priorities) * policy.fraction_train), policy.minimum_train_nodes),
    )
    ordered = sorted(priorities)
    if policy.selection_method == "priority":
        ordered.sort(key=lambda nf_id: (-priorities[nf_id], nf_id))
    else:
        (rng or random).shuffle(ordered)
    return tuple(sorted(ordered[:count]))


_TIMEOUT = CandidateStatusCause.RESPONSE_TIMEOUT.value
CLOSED_REASON = "FL procedure is closed"


class FeatureNotSupportedError(RuntimeError):
    pass


@dataclass(frozen=True)
class ProcedureEnv:
    """What a procedure needs from the node it runs on (assembled by FLProcedureTable)."""

    settings: FLServerSettings
    workspace: FLWorkspace
    operations: TrainingOperations
    callback_uri: Callable[[str], str]
    server_id: Callable[[], str]
    bind: Callable[[str, FLProcedure], None]
    unbind: Callable[[str], None]
    discard: Callable[[FLProcedure], None]


class FLProcedure:
    def __init__(
        self,
        env: ProcedureEnv,
        spec: ProcedureSpec,
        transport: ModelTransport | None,
    ) -> None:
        self._env = env
        self._settings = env.settings
        self.spec = spec
        self.ml_correlation_id = spec.ml_correlation_id
        self._transport = transport
        self._condition = threading.Condition(threading.RLock())
        self._participants: dict[str, Participant] = {}
        self._loader = TrustedBundleLoader()
        self.state = FLProcedureState.PREPARING
        self._cancelled = ""
        self._closed = False
        self.cleanup_failure = ""

    @property
    def participants(self) -> tuple[Participant, ...]:
        with self._condition:
            return tuple(self._participants[key] for key in sorted(self._participants))

    def sample_counts(self) -> dict[str, int]:
        return {item.nf_instance_id: item.sample_count for item in self.participants}

    # Preparation

    def add_participants(self, targets: Sequence[ParticipantTarget]) -> None:
        """Create a subscription at each target; collect_preparation waits for the results."""
        for participant in self._register(targets):
            self._create(participant)

    def prepare_replacement(self, target: ParticipantTarget) -> PreparationOutcome:
        """Create one more participant and wait for its preparation alone."""
        (participant,) = self._register((target,))
        self._create(participant)
        timeout = self._settings.preparation_timeout_seconds
        slots = [(participant, participant.preparation)]
        self._wait(slots, timeout, _TIMEOUT)
        self._remove_terminated(slots)
        return self._outcome(participant)

    def collect_preparation(self) -> tuple[PreparationOutcome, ...]:
        """Wait for every participant's preparation; the procedure is READY afterwards."""
        pending = [(p, p.preparation) for p in self.participants if p.preparation is not None]
        self._wait(pending, self._settings.preparation_timeout_seconds, _TIMEOUT)
        self._remove_terminated(pending)
        with self._condition:
            if self.state is FLProcedureState.PREPARING:
                self.state = FLProcedureState.READY
        return tuple(self._outcome(p) for p in self.participants)

    def remove_participant(self, nf_instance_id: str) -> str:
        """Forget the participant and DELETE its subscription; returns a cleanup failure."""
        return self.delete_participant(self.forget_participant(nf_instance_id))

    def forget_participant(self, nf_instance_id: str) -> Participant:
        """Take the participant out of the table so no later round is dispatched to it."""
        with self._condition:
            participant = self._participants.pop(nf_instance_id, None)
        if participant is None:
            raise KeyError(nf_instance_id)
        return participant

    def delete_participant(self, participant: Participant) -> str:
        """DELETE a forgotten participant's subscription; returns a cleanup failure."""
        failure = self._delete(participant) if participant.resource_location else ""
        self._env.unbind(participant.notification_correlation_id)
        return failure

    def _register(self, targets: Sequence[ParticipantTarget]) -> list[Participant]:
        added = []
        with self._condition:
            self._ensure_open()
            if any(item.nf_instance_id in self._participants for item in targets):
                raise ValueError("participant target already exists")
            for target in targets:
                participant = Participant(target, str(uuid4()))
                participant.preparation = Slot(round_indicator=None)
                self._participants[target.nf_instance_id] = participant
                self._env.bind(participant.notification_correlation_id, self)
                added.append(participant)
        return added

    def _create(self, participant: Participant) -> None:
        slot = participant.preparation
        try:
            self._create_subscription(participant)
        except (TransportError, RuntimeError, ValueError) as error:
            with self._condition:
                slot.failure = _creation_failure(error)
                slot.done = True
                self._condition.notify_all()

    def _create_subscription(self, participant: Participant) -> None:
        request = creation_request(
            self.spec,
            participant,
            callback_uri=self._env.callback_uri(participant.notification_correlation_id),
            data_window_seconds=self._settings.preparation_data_window_seconds,
            preparation_timeout_seconds=self._settings.preparation_timeout_seconds,
        )
        wire = request.model_dump(by_alias=True, exclude_none=True, mode="json")
        extended = participant.target.topology is not None
        participant.features_pending = extended
        try:
            response = self._env.operations.create(self.ml_correlation_id, participant, wire)
            if response.status_code != 201 or not response.location:
                raise RuntimeError(
                    f"participant preparation create failed with {response.status_code}"
                )
            participant.resource_location = response.location
            if extended:
                self._check_accepted(participant, response)
        finally:
            participant.features_pending = False
        participant.expected_scope = TrainingScopeDescriptor.from_training_request(request, 0)
        logger.info(
            "FL participant resource created process_id=%s nf=%s notif_corre_id=%s location=%s",
            self.ml_correlation_id,
            participant.nf_instance_id,
            participant.notification_correlation_id,
            participant.resource_location,
        )
        with self._condition:
            cancelled = self._cancelled or (CLOSED_REASON if self._closed else "")
        if cancelled:
            self._delete(participant)
            participant.resource_location = ""
            raise RuntimeError(cancelled)

    def _check_accepted(self, participant: Participant, response: Reply) -> None:
        """A participant with a topology must have accepted feature 3 and kept the identity."""
        try:
            accepted = NwdafMLModelTrainSubsc.model_validate(response.json())
        except ValueError as error:
            self._discard_resource(participant)
            raise RuntimeError("participant returned an invalid accepted representation") from error
        participant.accepted_features = accepted.supported_features or ""
        if not includes_feature(
            participant.accepted_features, HIERARCHICAL_FL_ORCHESTRATION_FEATURE
        ):
            self._discard_resource(participant)
            raise FeatureNotSupportedError("FEATURE_NOT_SUPPORTED")
        if (
            accepted.ml_correlation_id != self.ml_correlation_id
            or accepted.notification_correlation_id != participant.notification_correlation_id
        ):
            self._discard_resource(participant)
            raise RuntimeError("participant changed the accepted resource identity")

    def _discard_resource(self, participant: Participant) -> None:
        self._delete(participant)
        participant.resource_location = ""

    def _outcome(self, participant: Participant) -> PreparationOutcome:
        slot = participant.preparation
        with self._condition:
            return PreparationOutcome(
                nf_instance_id=participant.nf_instance_id,
                resource_location=participant.resource_location,
                notification=(
                    slot.notification.model_copy(deep=True) if slot.notification else None
                ),
                failure=slot.failure,
            )

    # Rounds

    def run_round(
        self,
        *,
        round_indicator: int,
        round_input: ArtifactMetadata,
        selected: Sequence[str],
        policy: RoundPolicy,
        reference: MLEventNotification | None = None,
        input_round: int | None = None,
        timeout_seconds: int | None = None,
        observer: Callable[[FLProcedureState], None] | None = None,
    ) -> RoundOutcome:
        """One round: PATCH the selected participants, wait, accept, aggregate.

        reference is the model reference of the parent (a Branch forwards it unchanged);
        without it the procedure's ModelTransport delivers round_input.
        """
        participants = self._select(selected)
        timeout = min(
            timeout_seconds or self._settings.round_timeout_seconds,
            self._settings.round_timeout_seconds,
        )
        try:
            model = reference or self._deliver(round_indicator, round_input, participants)
            try:
                outcome = self._run_round(
                    round_indicator,
                    round_input,
                    participants,
                    policy,
                    model,
                    input_round,
                    timeout,
                    observer,
                )
            finally:
                if reference is None:
                    self._release(round_indicator)
            return outcome
        except Exception as error:
            self.cancel(str(error))
            raise

    def _run_round(
        self,
        round_indicator: int,
        round_input: ArtifactMetadata,
        participants: list[Participant],
        policy: RoundPolicy,
        model: MLEventNotification,
        input_round: int | None,
        timeout: int,
        observer: Callable[[FLProcedureState], None] | None,
    ) -> RoundOutcome:
        slots = self._dispatch(
            participants, round_indicator, model, timeout, FLProcedureState.ROUND_DISPATCH, observer
        )
        self._set_state(FLProcedureState.ROUND_WAITING, observer)
        self._wait(slots, timeout, f"round {round_indicator} deadline expired")
        self._remove_terminated(slots)
        succeeded = [p for p in participants if not _failed(p.round)]
        accepted = policy.accepts(len(succeeded), len(participants))
        aggregate = None
        if accepted:
            self._set_state(FLProcedureState.AGGREGATING, observer)
            aggregate = self._aggregate(
                round_indicator,
                round_input,
                succeeded,
                round_indicator if input_round is None else input_round,
            )
        self._set_state(FLProcedureState.READY, observer)
        return RoundOutcome(
            aggregate=aggregate,
            accepted=accepted,
            selected=tuple(sorted(p.nf_instance_id for p in participants)),
            successful=tuple(sorted(p.nf_instance_id for p in succeeded)),
            failed=tuple(sorted(p.nf_instance_id for p in participants if _failed(p.round))),
            notifications={},
        )

    def run_validation_round(
        self, *, round_indicator: int, candidate: ArtifactMetadata
    ) -> RoundOutcome:
        """Final validation (B): every participant evaluates the candidate; none may fail."""
        participants = self._select([p.nf_instance_id for p in self.participants])
        timeout = self._settings.round_timeout_seconds
        try:
            model = self._deliver(round_indicator, candidate, participants)
            try:
                slots = self._dispatch(
                    participants, round_indicator, model, timeout, None, None, validation=True
                )
                self._wait(slots, timeout, f"round {round_indicator} deadline expired")
            finally:
                self._release(round_indicator)
            failed = [p.nf_instance_id for p in participants if _failed(p.round)]
            if failed:
                raise RuntimeError(f"participant final validation failed: {','.join(failed)}")
            return RoundOutcome(
                None,
                True,
                tuple(p.nf_instance_id for p in participants),
                tuple(p.nf_instance_id for p in participants),
                (),
                {p.nf_instance_id: p.round.notification for p in participants},
            )
        except Exception as error:
            self.cancel(str(error))
            raise

    def _select(self, selected: Sequence[str]) -> list[Participant]:
        with self._condition:
            self._ensure_open()
            if self.state is not FLProcedureState.READY:
                raise RuntimeError("FL procedure is not ready for a round")
            ids = list(selected)
            if not ids or len(set(ids)) != len(ids):
                raise ValueError("round selection must be non-empty and unique")
            unknown = sorted(set(ids) - set(self._participants))
            if unknown:
                raise ValueError(
                    "round selection contains unknown participants: " + ",".join(unknown)
                )
            return [self._participants[nf_id] for nf_id in sorted(ids)]

    def _set_state(
        self, state: FLProcedureState, observer: Callable[[FLProcedureState], None] | None
    ) -> None:
        with self._condition:
            self.state = state
        if observer is not None:
            observer(state)

    def _dispatch(
        self,
        participants: list[Participant],
        round_indicator: int,
        model: MLEventNotification,
        timeout: int,
        state: FLProcedureState | None,
        observer: Callable[[FLProcedureState], None] | None,
        *,
        validation: bool = False,
    ) -> list[tuple[Participant, Slot]]:
        if state is not None:
            self._set_state(state, observer)
        slots = []
        with self._condition:
            for participant in participants:
                participant.round = Slot(round_indicator)
                slots.append((participant, participant.round))
        patch = round_patch(model, round_indicator, timeout, validation=validation)
        for participant, slot in slots:
            try:
                response = self._send_patch(participant, patch)
            except TransportError:
                self._fail_slot(slot, "participant round patch transport failed")
                continue
            if response.peer_unreachable or response.status_code in {404, 410, 503}:
                self._fail_slot(slot, f"participant round patch failed with {response.status_code}")
            elif response.status_code not in {200, 204}:
                raise RuntimeError(
                    f"participant round patch failed with {response.status_code}"
                )
        return slots

    def _deliver(
        self,
        round_indicator: int,
        round_input: ArtifactMetadata,
        participants: list[Participant],
    ) -> MLEventNotification:
        if self._transport is None:
            raise RuntimeError("FL procedure has no model transport")
        return self._transport.deliver(
            ml_correlation_id=self.ml_correlation_id,
            round_indicator=round_indicator,
            ml_event=self.spec.ml_event,
            artifact=round_input,
            allowed_consumer_ids=_allowed_consumers(participants),
        )

    def _release(self, round_indicator: int) -> None:
        if self._transport is not None:
            self._transport.release(self.ml_correlation_id, round_indicator)

    def _aggregate(
        self,
        round_indicator: int,
        round_input: ArtifactMetadata,
        participants: list[Participant],
        input_round: int,
    ) -> FLWorkspaceArtifact:
        base = self._loader.load(round_input)
        check_round_input(base, self.ml_correlation_id, input_round)
        results = []
        for participant in participants:
            notification = participant.round.notification
            model_infos = notification.ml_model_infos if notification is not None else None
            if (
                model_infos is None
                or len(model_infos) != 1
                or model_infos[0].event != self.spec.ml_event
            ):
                raise RuntimeError("participant local result notification is missing or invalid")
            address = model_infos[0].model_file_address
            if address is None or address.model_url is None:
                raise RuntimeError("participant local result has no model URL")
            downloaded = self._env.workspace.download(
                str(address.model_url),
                self.ml_correlation_id,
                f"round-{round_indicator}-{participant.nf_instance_id}",
                owner_plan_id=self.spec.owner_plan_id,
            )
            bundle = self._loader.load(downloaded)
            topology = participant.target.topology
            branch = topology is not None and bool(topology.children)
            count = accepted_sample_count(
                base,
                bundle,
                LocalResultExpectation(
                    participant.nf_instance_id,
                    RoundLocalResultType.HIERARCHY_AGGREGATE
                    if branch
                    else RoundLocalResultType.TRAINING,
                    participant.expected_scope,
                    _reported_children(participant) if branch else None,
                ),
                ml_correlation_id=self.ml_correlation_id,
                round_indicator=round_indicator,
            )
            participant.sample_count = count
            results.append((bundle, count))
        model = weighted_aggregate(base, results)
        return self._env.workspace.publish(
            process_id=self.ml_correlation_id,
            participant_id=self._env.server_id(),
            round_indicator=round_indicator,
            role="ROUND_GLOBAL",
            base=base,
            model=model,
            owner_plan_id=self.spec.owner_plan_id,
            metadata=round_global_metadata(
                self.ml_correlation_id,
                round_indicator,
                {p.nf_instance_id: p.sample_count for p in participants},
            ),
        )

    # Waiting

    def _wait(
        self, slots: list[tuple[Participant, Slot]], timeout: int, expiry: str
    ) -> None:
        """Wait until every slot is done; an expired deadline fails the slots still open.

        A participant's delay notification extends the deadline by what the delay policy allows
        (TS 23.288 section 6.2C.2.2 step 4a); the PATCH granting it is sent outside the lock.
        """
        deadline = time.monotonic() + timeout
        while True:
            grant: tuple[Participant, Slot, int] | None = None
            with self._condition:
                if self._cancelled or self._closed:
                    raise RuntimeError(self._cancelled or CLOSED_REASON)
                open_slots = [(p, s) for p, s in slots if not s.done]
                if not open_slots:
                    return
                for participant, slot in open_slots:
                    if slot.requested_extension:
                        seconds = self._extension(slot, timeout)
                        slot.requested_extension = 0
                        if seconds <= 0:
                            slot.failure = "participant delay extension budget is exhausted"
                            slot.done = True
                            continue
                        grant = (participant, slot, seconds)
                        break
                if grant is None:
                    if all(slot.done for _participant, slot in open_slots):
                        continue
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        self._condition.wait(timeout=remaining)
                        continue
                    for _participant, slot in open_slots:
                        slot.failure = expiry
                        slot.done = True
                    return
            participant, slot, seconds = grant
            try:
                self._grant_extension(participant, seconds)
            except (TransportError, RuntimeError) as error:
                self._fail_slot(slot, f"participant delay extension failed: {error}")
                continue
            with self._condition:
                slot.extensions += 1
                slot.granted_seconds += seconds
                deadline = max(deadline, time.monotonic() + seconds)

    def _extension(self, slot: Slot, timeout: int) -> int:
        policy = self._settings.delay_policy
        if slot.extensions >= policy.max_extensions:
            return 0
        budget = policy.max_extension_seconds - slot.granted_seconds
        return min(slot.requested_extension, timeout, budget)

    def _grant_extension(self, participant: Participant, seconds: int) -> None:
        patch = NwdafMLModelTrainSubscPatch(mLTrainRepInfo=MLTrainReportInfo(maxResTime=seconds))
        response = self._send_patch(participant, patch)
        if response.status_code not in {200, 204}:
            raise RuntimeError("participant delay extension PATCH failed")

    def _fail_slot(self, slot: Slot, failure: str) -> None:
        with self._condition:
            if not slot.done:
                slot.failure = failure
                slot.done = True
            self._condition.notify_all()

    # Notifications

    def receive(self, participant: Participant, notification: NwdafMLModelTrainNotif) -> None:
        with self._condition:
            slot = self._open_slot(participant)
            if slot is None:
                if _is_result(notification) and _repeats_result(participant, notification):
                    return
                raise ValueError("callback arrived outside the expected stage")
            if not participant.features_pending:
                require_candidate_feature(
                    has_candidate_notification_fields(notification), participant.accepted_features
                )
            try:
                identity = participant.identity(self.ml_correlation_id, slot)
                validate_fl_notification(notification, identity)
                self._record(participant, slot, notification)
            except ValueError as error:
                self._fail_slot(slot, str(error))
                raise
            self._condition.notify_all()

    def _open_slot(self, participant: Participant) -> Slot | None:
        for slot in (participant.round, participant.preparation):
            if slot is not None and not slot.done:
                return slot
        return None

    def _record(
        self, participant: Participant, slot: Slot, notification: NwdafMLModelTrainNotif
    ) -> None:
        preparation = slot.round_indicator is None
        if preparation and notification.round_indicator is not None:
            raise ValueError("preparation callback must not include roundInd")
        if notification.delay_event_notification is not None:
            if notification.ml_model_infos or notification.termination_request:
                raise ValueError("delay callback cannot also contain a terminal outcome")
            slot.requested_extension = (
                notification.delay_event_notification.expected_completion_time or 0
            )
            return
        report = preparation and participant.target.topology is not None
        if not (
            notification.ml_model_infos
            or notification.termination_request
            or (report and notification.fl_topology_report is not None)
        ):
            raise ValueError("notification does not contain a stage outcome")
        slot.notification = notification.model_copy(deep=True)
        slot.done = True

    # Ending

    def cancel(self, reason: str) -> None:
        """Fail the procedure: wake the waiters and delete every subscription."""
        with self._condition:
            if not self._cancelled:
                self._cancelled = reason or "FL procedure cancelled"
            self.state = FLProcedureState.FAILED
            self._condition.notify_all()
        self.close()

    def close(self) -> None:
        """DELETE every remaining subscription once and leave the table."""
        with self._condition:
            if self._closed:
                return
            self._closed = True
            if self.state is not FLProcedureState.FAILED:
                self.state = FLProcedureState.CLOSED
            self._condition.notify_all()
            participants = list(self._participants.values())
        for participant in participants:
            if participant.resource_location:
                failure = self._delete(participant)
                if failure:
                    self.cleanup_failure = f"{self.cleanup_failure}; {failure}".strip("; ")
        self._env.discard(self)

    def _ensure_open(self) -> None:
        if self._cancelled:
            raise RuntimeError(self._cancelled)
        if self._closed:
            raise RuntimeError(CLOSED_REASON)

    def _delete(self, participant: Participant) -> str:
        return self._env.operations.delete(self.ml_correlation_id, participant)

    def _send_patch(self, participant: Participant, patch: NwdafMLModelTrainSubscPatch) -> Reply:
        return self._env.operations.patch(self.ml_correlation_id, participant, patch)

    def _remove_terminated(self, slots: Iterable[tuple[Participant, Slot]]) -> None:
        """DELETE the subscription of every participant that ended its training (termTrainReq)."""
        for participant, slot in slots:
            if (
                slot.notification is not None
                and slot.notification.termination_request is not None
                and participant.resource_location
                and not self._delete(participant)
            ):
                participant.resource_location = ""


def _creation_failure(error: Exception) -> str:
    """The candidate status cause that a failed Create maps to."""
    if isinstance(error, FeatureNotSupportedError):
        return CandidateStatusCause.FEATURE_NOT_SUPPORTED.value
    if isinstance(error, TransportError):
        return CandidateStatusCause.COMMUNICATION_FAILURE.value
    return CandidateStatusCause.REQUIREMENTS_NOT_MET.value


def _failed(slot: Slot | None) -> bool:
    return slot is None or bool(slot.failure) or (
        slot.notification is not None and slot.notification.termination_request is not None
    )


def _reported_children(participant: Participant) -> tuple[str, ...]:
    report = _topology_report(participant)
    children = report.children if report else None
    return tuple(sorted(c.nf_instance_id for c in children or () if c.status == "ACTIVE"))


def _topology_report(participant: Participant) -> FlTopologyReport | None:
    slot = participant.preparation
    return slot.notification.fl_topology_report if slot and slot.notification else None


def _allowed_consumers(participants: Iterable[Participant]) -> tuple[str, ...]:
    """The round's participants and the ACTIVE descendants of their last topology report."""
    allowed = set()
    for participant in participants:
        allowed.add(participant.nf_instance_id)
        report = _topology_report(participant)
        pending = list(report.children or ()) if report else []
        while pending:
            node = pending.pop()
            if node.status == "ACTIVE":
                allowed.add(node.nf_instance_id)
                pending.extend(node.children or ())
    return tuple(sorted(allowed))


def _repeats_result(participant: Participant, notification: NwdafMLModelTrainNotif) -> bool:
    return any(
        slot is not None
        and slot.done
        and slot.notification is not None
        and slot.round_indicator == notification.round_indicator
        for slot in (participant.round, participant.preparation)
    )


def _is_result(notification: NwdafMLModelTrainNotif) -> bool:
    return bool(
        notification.ml_model_infos
        or notification.termination_request
        or notification.fl_topology_report
    )
