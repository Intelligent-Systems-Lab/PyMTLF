"""What an FL Server procedure keeps for each participant, and the messages it sends them."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from urllib.parse import unquote, urlsplit

from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.workspace import FLWorkspaceArtifact
from py_mtlf.core.training_scope import TrainingScopeDescriptor
from py_mtlf.wire.features import HIERARCHICAL_FL_ORCHESTRATION_FEATURE, feature_mask
from py_mtlf.wire.fl_topology import FlTopologyNode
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
    CANDIDATE_READY = "CANDIDATE_READY"
    PUBLISHING = "PUBLISHING"
    CUTOVER_PENDING = "CUTOVER_PENDING"
    COMPLETE = "COMPLETE"
    CLOSED = "CLOSED"
    FAILED = "FAILED"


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

    @property
    def nf_instance_id(self) -> str:
        return self.target.nf_instance_id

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
class RoundOutcome:
    aggregate: FLWorkspaceArtifact | None
    accepted: bool
    selected: tuple[str, ...]
    successful: tuple[str, ...]
    failed: tuple[str, ...]
    # Results of the successful participants; a validation round reads them directly.
    notifications: dict[str, NwdafMLModelTrainNotif]


def creation_request(
    spec: ProcedureSpec,
    participant: Participant,
    *,
    callback_uri: str,
    data_window_seconds: int,
    preparation_timeout_seconds: int,
) -> NwdafMLModelTrainSubsc:
    target = participant.target
    now = datetime.now(UTC)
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
                    timeWindows=[
                        TimeWindow(
                            startTime=now - timedelta(seconds=data_window_seconds),
                            stopTime=now,
                        )
                    ],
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
