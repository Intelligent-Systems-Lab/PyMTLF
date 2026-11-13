"""MonitorScopePlanner: the participants of a flat FL process are the monitored scopes' Clients.

Every monitored scope names the NF that owns it (B-S6). The planner looks that NF up as an
FL Client serving the scope's tracking areas, takes exactly one Client per scope, and needs
every one of them for every round: the policy is all_required and a failed Client fails the
process. The edges carry no extension, so the messages stay plain Rel-18.
"""

from __future__ import annotations

from datetime import datetime

from py_mtlf.core.accuracy_policy import ScopeReference
from py_mtlf.core.fl.candidates import CandidateStatusCause
from py_mtlf.core.fl.discovery import NodeResolver, NodeRole, tracking_area_keys
from py_mtlf.core.fl.participant import (
    ParticipantTarget,
    PreparationError,
    PreparationOutcome,
    ProcedureSpec,
    RoundOutcome,
    RoundPolicy,
    StartPlan,
)
from py_mtlf.core.fl.procedure import FLProcedure
from py_mtlf.core.seed_catalog import CatalogModel
from py_mtlf.wire.ml_model import MLEventNotification, MLModelAddress
from py_mtlf.wire.ml_model_training import DCCFEvent

MINIMUM_SCOPES = 2


class MonitorScopePlanner:
    def __init__(self, resolver: NodeResolver, scopes: tuple[ScopeReference, ...]) -> None:
        self._resolver = resolver
        self._scopes = scopes
        self._members: tuple[str, ...] = ()
        self._failed: set[str] = set()

    def start(self, ml_correlation_id: str, model: CatalogModel) -> StartPlan:
        interoperability = model.descriptor.model_interoperability
        if not interoperability:
            raise RuntimeError("FL base model has no model interoperability identifier")
        targets = [
            self._target(scope, interoperability)
            for scope in sorted(self._scopes, key=lambda item: item.scope_key)
        ]
        if len({item.nf_instance_id for item in targets}) != len(targets):
            raise RuntimeError("two monitored scopes resolve to the same FL Client")
        if len(targets) < MINIMUM_SCOPES:
            raise RuntimeError("the first FL profile requires two distinct clients")
        event = self._scopes[0].ml_event
        spec = ProcedureSpec(
            ml_correlation_id=ml_correlation_id,
            ml_event=event,
            ml_event_filter={},
            model_interoperability=interoperability,
            base_model=MLEventNotification(
                event=event, mLFileAddr=MLModelAddress(mLModelUrl=model.artifact.url)
            ),
            data_event=DCCFEvent(upfEvent="USER_DATA_USAGE_TRENDS"),
        )
        return StartPlan(spec, tuple(sorted(targets, key=lambda item: item.nf_instance_id)))

    def _target(self, scope: ScopeReference, interoperability: str) -> ParticipantTarget:
        areas = scope_tracking_areas(scope)
        if not areas:
            raise RuntimeError(f"FL scope {scope.scope_key} has no tracking area")
        node = self._resolver.resolve(
            nf_instance_id=scope.consumer_id,
            role=NodeRole.LEAF,
            ml_event=scope.ml_event,
            model_interoperability=interoperability,
            tracking_areas=areas,
        )
        return ParticipantTarget(
            nf_instance_id=node.nf_instance_id,
            target=node.target,
            ml_event_filter=scope.ml_event_filter,
            target_ue=scope.target_ue,
        )

    def on_prepared(
        self, procedure: FLProcedure, outcomes: tuple[PreparationOutcome, ...]
    ) -> None:
        del procedure
        unprepared = [
            item
            for item in outcomes
            if item.failure
            or item.notification is None
            or item.notification.termination_request is not None
        ]
        if unprepared:
            raise PreparationError(
                "participant preparation failed: "
                + "; ".join(
                    f"{item.nf_instance_id}: "
                    + (item.failure or "no preparation result or training was terminated")
                    for item in unprepared
                ),
                timed_out=all(
                    item.failure == CandidateStatusCause.RESPONSE_TIMEOUT.value
                    for item in unprepared
                ),
            )
        self._members = tuple(sorted(item.nf_instance_id for item in outcomes))

    def policy(self) -> RoundPolicy:
        return RoundPolicy.all_required(len(self._members))

    def wait_ready(self) -> None:
        if self._failed:
            raise RuntimeError(
                f"round failed at participants {sorted(self._failed)}; "
                "a flat process needs every Client"
            )

    def pool(self) -> dict[str, int]:
        return {nf_id: 0 for nf_id in self._members if nf_id not in self._failed}

    def on_round_outcome(
        self,
        round_indicator: int,
        outcome: RoundOutcome,
        *,
        recorded_at: datetime,
        repair: bool,
    ) -> None:
        del round_indicator, recorded_at, repair
        self._failed.update(outcome.failed)

    def close(self) -> None:
        """Nothing runs in the background."""


def scope_tracking_areas(scope: ScopeReference) -> list[dict]:
    """The TAIs of a scope's network area (or area of interest) as the NRF query lists them."""
    area = scope.ml_event_filter.get("networkArea") or scope.ml_event_filter.get("aoi") or {}
    tais = area.get("tais") if isinstance(area, dict) else []
    return [dict(item) for item in tais or [] if tracking_area_keys([item])]
