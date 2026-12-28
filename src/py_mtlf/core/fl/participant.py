"""What an FL Server procedure keeps for each participant, and the messages it sends them."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from urllib.parse import unquote, urlsplit

from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.workspace import FLWorkspaceArtifact
from py_mtlf.core.training_scope import TrainingScopeDescriptor
from py_mtlf.wire.features import HIERARCHICAL_FL_ORCHESTRATION_FEATURE, feature_mask
from py_mtlf.wire.fl_topology import FlPolicy, FlTopologyNode, FlTopologyReport
from py_mtlf.wire.ml_model import MLEventNotification, MLEventSubscription
from py_mtlf.wire.ml_model_training import (
    DataAvReq,
    DCCFEvent,
    MLModelTrainInfo,
    MLTrainReportInfo,
    NwdafMLModelTrainNotif,
    NwdafMLModelTrainSubsc,
    NwdafMLModelTrainSubscPatch,
    TimeWindow,
    TrainingResourceIdentity,
)
from py_mtlf.wire.private import SelectedTarget
from py_mtlf.wire.reporting import ReportingInformation


class FLProcedureState(StrEnum):
    """The state of an FL procedure, and of the top-level request that runs it (A-X1)."""

    ACCEPTED = "ACCEPTED"
    PREPARING = "PREPARING"
    READY = "READY"
    ROUND_DISPATCH = "ROUND_DISPATCH"
    ROUND_WAITING = "ROUND_WAITING"
    AGGREGATING = "AGGREGATING"
    FINAL_VALIDATION = "FINAL_VALIDATION"
    VALIDATION_REJECTED = "VALIDATION_REJECTED"
    PUBLISHING = "PUBLISHING"
    CUTOVER_PENDING = "CUTOVER_PENDING"
    COMPLETE = "COMPLETE"
    CLOSED = "CLOSED"
    FAILED = "FAILED"


class CandidateStatusCause(StrEnum):
    """Why a participant's preparation failed (statusCause of a topology report child)."""

    RESPONSE_TIMEOUT = "RESPONSE_TIMEOUT"
    COMMUNICATION_FAILURE = "COMMUNICATION_FAILURE"
    REQUIREMENTS_NOT_MET = "REQUIREMENTS_NOT_MET"
    FEATURE_NOT_SUPPORTED = "FEATURE_NOT_SUPPORTED"


class PreparationError(RuntimeError):
    """The participants a planner chose did not prepare; timed_out marks a missed deadline."""

    def __init__(self, detail: str, *, timed_out: bool = False) -> None:
        super().__init__(detail)
        self.timed_out = timed_out


@dataclass(frozen=True)
class ParticipantTarget:
    """One FL Client (or Branch) to create a training subscription at.

    topology is the planner's extension of the edge: absent for a plain Rel-18 participant
    (B), present when the edge carries suppFeats "4" and flTopology (A).
    """

    nf_instance_id: str
    target: SelectedTarget
    topology: FlTopologyNode | None = None
    ml_event_filter: dict | None = None
    target_ue: dict | None = None


@dataclass(frozen=True)
class ProcedureSpec:
    """The procedure-wide content of every subscription it creates."""

    ml_correlation_id: str
    ml_event: str
    ml_event_filter: dict
    model_interoperability: str
    base_model: MLEventNotification
    data_event: DCCFEvent
    # Plan that owns the workspace directories of this procedure; None keeps them until startup.
    owner_plan_id: str | None = None
    # The requested data's time window; None asks for the server's window up to now.
    time_window: TimeWindow | None = None


@dataclass(frozen=True)
class StartPlan:
    """What a planner starts a procedure with: its spec and the first participants."""

    spec: ProcedureSpec
    targets: tuple[ParticipantTarget, ...]


@dataclass
class Slot:
    """One outstanding request to a participant: its preparation, or one round."""

    round_indicator: int | None
    notification: NwdafMLModelTrainNotif | None = None
    failure: str = ""
    done: bool = False
    requested_extension: int = 0
    extensions: int = 0
    granted_seconds: int = 0


@dataclass
class Participant:
    target: ParticipantTarget
    notification_correlation_id: str
    expected_scope: TrainingScopeDescriptor | None = None
    resource_location: str = ""
    accepted_features: str = ""
    # True from sending Create until the 201 fixes accepted_features: the participant can
    # notify before the response reaches us.
    features_pending: bool = False
    preparation: Slot | None = None
    round: Slot | None = None
    sample_count: int = 0
    # A Branch only: the samples each of its children contributed to sample_count.
    subordinate_sample_counts: dict[str, int] = field(default_factory=dict)

    @property
    def nf_instance_id(self) -> str:
        return self.target.nf_instance_id

    @property
    def is_branch(self) -> bool:
        topology = self.target.topology
        return topology is not None and bool(topology.children)

    @property
    def topology_report(self) -> FlTopologyReport | None:
        """What the participant reported when it prepared."""
        slot = self.preparation
        return slot.notification.fl_topology_report if slot and slot.notification else None

    @property
    def reported_children(self) -> tuple[str, ...]:
        """The ACTIVE children of the topology report; a Branch result covers exactly these."""
        report = self.topology_report
        children = report.children if report else None
        return tuple(sorted(c.nf_instance_id for c in children or () if c.status == "ACTIVE"))

    @property
    def subscription_id(self) -> str:
        return unquote(urlsplit(self.resource_location).path.rsplit("/", 1)[-1])

    def identity(self, ml_correlation_id: str, slot: Slot) -> TrainingResourceIdentity:
        return TrainingResourceIdentity(
            subscription_id=self.subscription_id,
            ml_correlation_id=ml_correlation_id,
            notification_correlation_id=self.notification_correlation_id,
            expected_round_indicator=slot.round_indicator,
            notification_method="ON_EVENT_DETECTION",
            bound_participant_nf_instance_id=self.nf_instance_id,
        )


@dataclass(frozen=True)
class PreparationOutcome:
    nf_instance_id: str
    resource_location: str
    notification: NwdafMLModelTrainNotif | None
    failure: str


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

    @classmethod
    def from_wire(cls, policy: FlPolicy) -> RoundPolicy:
        """The values of a topology policy; an unset completion rate means everyone must succeed."""
        rate = policy.minimum_completion_rate
        return cls(
            policy.selection_method,
            policy.minimum_available_nodes,
            policy.fraction_train,
            policy.minimum_train_nodes,
            policy.accept_failures,
            1.0 if rate is None else rate,
        )

    def as_wire(self) -> FlPolicy:
        return FlPolicy(
            selectionMethod=self.selection_method,
            minAvailableNodes=self.minimum_available_nodes,
            fractionTrain=self.fraction_train,
            minTrainNodes=self.minimum_train_nodes,
            acceptFailures=self.accept_failures,
            minCompletionRate=self.minimum_completion_rate,
        )

    def accepts(self, successful: int, selected: int) -> bool:
        if not self.accept_failures:
            return successful == selected
        return successful / selected >= self.minimum_completion_rate


def ranked(priorities: Mapping[str, int], selection_method: str) -> list[str]:
    """The NF instance IDs in the order a policy prefers them: by priority, or shuffled."""
    ordered = sorted(priorities)
    if selection_method == "priority":
        ordered.sort(key=lambda nf_id: (-priorities[nf_id], nf_id))
    else:
        random.shuffle(ordered)
    return ordered


def select_round(priorities: Mapping[str, int], policy: RoundPolicy) -> tuple[str, ...]:
    """The participants of one round, by NF instance ID, out of the ACTIVE ones."""
    count = min(
        len(priorities),
        max(math.floor(len(priorities) * policy.fraction_train), policy.minimum_train_nodes),
    )
    return tuple(sorted(ranked(priorities, policy.selection_method)[:count]))


@dataclass(frozen=True)
class RoundOutcome:
    aggregate: FLWorkspaceArtifact | None
    accepted: bool
    selected: tuple[str, ...]
    successful: tuple[str, ...]
    failed: tuple[str, ...]
    # Results of the successful participants; a validation round reads them directly.
    notifications: dict[str, NwdafMLModelTrainNotif]


def recent_time_window(window_seconds: int, delay_seconds: int) -> TimeWindow:
    """The data window a Server asks for when no parent named one."""
    # The newest data may still be arriving, so the window can end before now.
    stop = datetime.now(UTC) - timedelta(seconds=delay_seconds)
    return TimeWindow(startTime=stop - timedelta(seconds=window_seconds), stopTime=stop)


def creation_request(
    spec: ProcedureSpec,
    participant: Participant,
    *,
    callback_uri: str,
    time_window: TimeWindow,
    preparation_timeout_seconds: int,
) -> NwdafMLModelTrainSubsc:
    target = participant.target
    # A candidate field is absent, never null, on a plain Rel-18 edge.
    extension = {"fl_topology": target.topology} if target.topology is not None else {}
    event = MLEventSubscription(
        mLEvent=spec.ml_event,
        mLEventFilter=target.ml_event_filter or spec.ml_event_filter,
        tgtUe=target.target_ue,
        modelInterInfo=spec.model_interoperability,
    )
    return NwdafMLModelTrainSubsc(
        mLEventSubscs=[event],
        notifUri=callback_uri,
        notifCorreId=participant.notification_correlation_id,
        mlCorreId=spec.ml_correlation_id,
        suppFeats=(
            feature_mask(HIERARCHICAL_FL_ORCHESTRATION_FEATURE)
            if target.topology is not None
            else feature_mask()
        ),
        mLPreFlag=True,
        mLModelInfos=[spec.base_model],
        eventReq=ReportingInformation(notifMethod="ON_EVENT_DETECTION"),
        tgtRepUe=target.target_ue,
        mLModelTrainInfos=[
            MLModelTrainInfo(
                dataAvReq=DataAvReq(
                    inpEvents=[spec.data_event],
                    minNumSamples=1,
                    timeWindows=[time_window],
                ),
                timeAvReq=f"PT{preparation_timeout_seconds}S",
            )
        ],
        mLTrainRepInfo=MLTrainReportInfo(maxResTime=preparation_timeout_seconds),
        **extension,
    )


def round_patch(
    model: MLEventNotification,
    round_indicator: int,
    timeout_seconds: int,
    *,
    validation: bool = False,
) -> NwdafMLModelTrainSubscPatch:
    """The PATCH that starts a training round, or the final validation round."""
    options = {"mLAccChkFlg": True, "skipFlInd": True} if validation else {"mLPreFlag": False}
    return NwdafMLModelTrainSubscPatch(
        roundInd=round_indicator,
        mLModelInfos=[model.model_copy(deep=True)],
        mLTrainRepInfo=MLTrainReportInfo(maxResTime=timeout_seconds),
        **options,
    )


def artifact_metadata(artifact: FLWorkspaceArtifact) -> ArtifactMetadata:
    return ArtifactMetadata(
        key=artifact.digest,
        size_bytes=artifact.path.stat().st_size,
        path=artifact.path,
        url=artifact.url,
    )
