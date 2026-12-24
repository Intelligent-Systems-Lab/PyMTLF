"""TrackingAreaTopology: the monitored Leaves grouped under Branches by tracking area.

Every monitored scope of the model family is a Leaf. A Leaf goes to the Branch whose NRF
profile serves all of its tracking areas, or directly under the Root when none does; a Branch
is asked for the data of its Leaves' areas. The result is the assignment a topology file
produces, with a fixed policy: everyone takes part, and a failed node fails the training
without repair.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from py_mtlf.core.accuracy_policy import ScopeReference
from py_mtlf.core.fl.discovery import NodeResolver, scope_tracking_areas, tracking_area_keys
from py_mtlf.core.fl.participant import PreparationError
from py_mtlf.core.fl.topology import (
    DataScope,
    StaticTopologyBranch,
    StaticTopologyLeaf,
    StaticTopologyPolicy,
    StaticTopologyReportAfter,
    StaticTopologyStrategy,
    TopologyAssignment,
    TopologyBranchGroupAssignment,
    TopologyPlan,
)
from py_mtlf.core.fl_hierarchy import normalize_nf_instance_id
from py_mtlf.wire.fl_topology import FedProxParameters
from py_mtlf.wire.ml_model_training import DCCFEvent


@dataclass(frozen=True)
class _Leaf:
    scope: ScopeReference
    areas: list[dict]


class TrackingAreaTopology:
    """The TopologySource of one request: its monitored scopes and the NRF's Branches."""

    def __init__(
        self,
        resolver: NodeResolver,
        scopes: Sequence[ScopeReference],
        *,
        epochs: int,
        proximal_mu: float,
    ) -> None:
        self._resolver = resolver
        self._scopes = tuple(scopes)
        self._epochs = epochs
        self._strategy = StaticTopologyStrategy(
            method="fedProx",
            aggregation="sampleWeighted",
            method_parameters=FedProxParameters(proximalMu=proximal_mu),
        )

    def plan(
        self, *, root_nf_instance_id: str, ml_event: str, model_interoperability: str
    ) -> TopologyPlan:
        root_id = normalize_nf_instance_id(root_nf_instance_id)
        leaves = self._leaves()
        branches = self._resolver.branches(
            ml_event=ml_event,
            model_interoperability=model_interoperability,
            tracking_areas=_distinct_areas(leaves.values()),
        )
        for nf_id in (root_id, *leaves):
            branches.pop(nf_id, None)
        members, direct = _group(leaves, branches)

        groups = []
        data_scopes = {}
        if direct:
            groups.append(self._group_assignment(direct))
            for nf_id in direct:
                scope = leaves[nf_id].scope
                data_scopes[nf_id] = DataScope(scope.ml_event_filter, scope.target_ue)
        for branch_id in sorted(members):
            groups.append(self._group_assignment(members[branch_id], branch_id))
            data_scopes[branch_id] = _branch_scope(
                branch_id, [leaves[nf_id] for nf_id in members[branch_id]]
            )
        assignment = TopologyAssignment(
            root_nf_instance_id=root_id,
            on_branch_failure=None,
            policy=_all_required(len(direct) + len(members)),
            strategy=self._strategy,
            branch_groups=tuple(groups),
        )
        return TopologyPlan(assignment, DCCFEvent(upfEvent="USER_DATA_USAGE_TRENDS"), data_scopes)

    def _leaves(self) -> dict[str, _Leaf]:
        """One Leaf per scope, by NF instance ID."""
        leaves = {}
        for scope in sorted(self._scopes, key=lambda item: item.consumer_id):
            nf_id = normalize_nf_instance_id(scope.consumer_id)
            if nf_id in leaves:
                raise RuntimeError("two monitored scopes resolve to the same FL Client")
            areas = scope_tracking_areas(scope)
            if not areas:
                raise RuntimeError(f"FL scope {scope.scope_key} has no tracking area")
            leaves[nf_id] = _Leaf(scope, areas)
        return leaves

    def _group_assignment(
        self, leaf_ids: Sequence[str], branch_id: str = ""
    ) -> TopologyBranchGroupAssignment:
        """The Leaves under a Branch, or directly under the Root without one."""
        epochs = StaticTopologyReportAfter(count=self._epochs, unit="epoch")
        leaves = tuple(
            StaticTopologyLeaf(nf_instance_id=nf_id, priority=0, report_after=epochs)
            for nf_id in leaf_ids
        )
        if not branch_id:
            return TopologyBranchGroupAssignment(strategy=self._strategy, leaves=leaves)
        branch = StaticTopologyBranch(
            nf_instance_id=branch_id,
            priority=0,
            report_after=StaticTopologyReportAfter(count=1, unit="round"),
        )
        return TopologyBranchGroupAssignment(
            branches=(branch,),
            policy=_all_required(len(leaves)),
            strategy=self._strategy,
            leaves=leaves,
        )


def _group(
    leaves: dict[str, _Leaf], branches: dict[str, frozenset[str]]
) -> tuple[dict[str, list[str]], list[str]]:
    """The Leaves of each Branch that serves all of their areas, and the uncovered ones."""
    members: dict[str, list[str]] = {}
    direct = []
    for nf_id, leaf in leaves.items():
        areas = tracking_area_keys(leaf.areas)
        covering = sorted(branch for branch, served in branches.items() if areas <= served)
        if len(covering) > 1:
            raise PreparationError(
                f"Leaf {nf_id} is covered by more than one Branch: {', '.join(covering)}"
            )
        if covering:
            members.setdefault(covering[0], []).append(nf_id)
        else:
            direct.append(nf_id)
    return members, direct


def _branch_scope(branch_id: str, leaves: Sequence[_Leaf]) -> DataScope:
    """What a Branch is asked for: its Leaves' common filter over all of their areas."""
    first = leaves[0].scope
    common = _without_area(first)
    if any(
        leaf.scope.target_ue != first.target_ue or _without_area(leaf.scope) != common
        for leaf in leaves
    ):
        raise PreparationError(
            f"the Leaves of Branch {branch_id} differ in target UE or event filter"
        )
    return DataScope({**common, "networkArea": {"tais": _distinct_areas(leaves)}}, first.target_ue)


def _without_area(scope: ScopeReference) -> dict:
    return {key: value for key, value in scope.ml_event_filter.items() if key != "networkArea"}


def _distinct_areas(leaves: Iterable[_Leaf]) -> list[dict]:
    """The Leaves' TAI objects in Leaf order, each tracking area once."""
    areas = {}
    for leaf in leaves:
        for area in leaf.areas:
            areas.setdefault(frozenset(tracking_area_keys([area])), area)
    return list(areas.values())


def _all_required(children: int) -> StaticTopologyPolicy:
    """Select every child and accept a round only when every one of them succeeds."""
    return StaticTopologyPolicy(
        allow_additional_candidates=False,
        additional_candidate_priority=0,
        selection_method="priority",
        minimum_available_nodes=children,
        fraction_train=1.0,
        minimum_train_nodes=children,
        accept_failures=False,
        minimum_completion_rate=1.0,
    )
