"""Grouping the monitored Leaves under Branches by tracking area, over a fake NRF."""

import json

import httpx
import pytest
from fl_coordinator_rig import branch_id, leaf_id
from fl_server_world import SERVER_ID
from nwdaf_context import go_api
from test_fl_discovery import profile

from py_mtlf.clients.nrf import NrfClient
from py_mtlf.core.accuracy_policy import ScopeReference
from py_mtlf.core.fl.discovery import FLDiscoveryError, NodeResolver
from py_mtlf.core.fl.participant import PreparationError
from py_mtlf.core.fl.topology import DataScope, TopologyPlan
from py_mtlf.core.fl.tracking_area_topology import TrackingAreaTopology

GROUP = {"intGroupIds": ["group-G"]}


def tai(tac: int) -> dict:
    return {"plmnId": {"mcc": "466", "mnc": "92"}, "tac": f"{tac:06d}"}


def scope(owner: str, *tacs: int, target_ue: dict = GROUP, **filters) -> ScopeReference:
    area = {"networkArea": {"tais": [tai(tac) for tac in tacs]}} if tacs else {}
    return ScopeReference(
        scope_key=f"scope-{owner[-3:]}-{'-'.join(map(str, tacs))}",
        consumer_id=owner,
        model_ids=(1,),
        ml_event="UE_COMMUNICATION",
        ml_event_filter={**filters, **area},
        target_ue=target_ue,
    )


def branch_profile(nf_id: str, *tacs: int, **values) -> dict:
    values.setdefault("capability", "FL_SERVER_AND_CLIENT")
    return profile(nf_id, tracking_areas=[tai(tac) for tac in tacs] or None, **values)


class Nrf:
    """Answers every discovery with the same profiles, as the lab NRF matches any overlap."""

    def __init__(self, *profiles: dict, status: int = 200) -> None:
        self.profiles = list(profiles)
        self.status = status
        self.queries: list[httpx.QueryParams] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.queries.append(request.url.params)
        return httpx.Response(self.status, request=request, json={"nfInstances": self.profiles})


def plan(nrf: Nrf, *scopes: ScopeReference) -> TopologyPlan:
    resolver = NodeResolver(NrfClient(go_api(nrf.handle), 30))
    source = TrackingAreaTopology(resolver, scopes, epochs=3, proximal_mu=0.0)
    return source.plan(
        root_nf_instance_id=SERVER_ID,
        ml_event="UE_COMMUNICATION",
        model_interoperability="001122",
    )


def tree(planned: TopologyPlan) -> dict[str, list[str]]:
    """The Leaves of each Branch, and under "" the direct children of the Root."""
    return {
        (group.branches[0].nf_instance_id if group.branches else ""): [
            leaf.nf_instance_id for leaf in group.leaves
        ]
        for group in planned.assignment.branch_groups
    }


def test_leaves_go_under_the_branch_that_serves_all_their_areas():
    nrf = Nrf(branch_profile(branch_id(1), 1, 2), branch_profile(branch_id(2), 3, 4))
    # The scopes come in no particular order; the Leaves are ordered by NF instance ID.
    planned = plan(
        nrf,
        scope(leaf_id(4), 4),
        scope(leaf_id(2), 2, 1),
        scope(leaf_id(1), 1),
        scope(leaf_id(3), 3),
    )

    assert tree(planned) == {
        branch_id(1): [leaf_id(1), leaf_id(2)],
        branch_id(2): [leaf_id(3), leaf_id(4)],
    }
    # One query for the Branches, naming every Leaf TAI once and no NF instance.
    (query,) = nrf.queries
    assert "target-nf-instance-id" not in query
    (entry,) = json.loads(query["ml-analytics-info-list"])
    assert entry["flCapabilityType"] == "FL_SERVER_AND_CLIENT"
    assert entry["trackingAreaList"] == [tai(1), tai(2), tai(3), tai(4)]
    # A Branch is asked for its Leaves' areas in Leaf order, and for their UE group.
    assert planned.data_scopes == {
        branch_id(1): DataScope({"networkArea": {"tais": [tai(1), tai(2)]}}, GROUP),
        branch_id(2): DataScope({"networkArea": {"tais": [tai(3), tai(4)]}}, GROUP),
    }
    assert planned.data_event.upf_event == "USER_DATA_USAGE_TRENDS"


def test_the_policy_is_all_required_without_repair_and_every_leaf_gets_the_epochs():
    planned = plan(
        Nrf(branch_profile(branch_id(1), 1, 2)),
        scope(leaf_id(1), 1),
        scope(leaf_id(2), 2),
        scope(leaf_id(3), 3),
    )
    assignment = planned.assignment

    assert assignment.root_nf_instance_id == SERVER_ID
    assert assignment.on_branch_failure is None
    assert assignment.strategy.aggregation == "sampleWeighted"
    assert assignment.strategy.method_parameters.proximal_mu == 0.0
    direct, under_branch = assignment.branch_groups
    assert direct.policy is None
    for policy, children in ((assignment.policy, 2), (under_branch.policy, 2)):
        assert policy.selection_method == "priority"
        assert (policy.minimum_available_nodes, policy.minimum_train_nodes) == (children, children)
        assert (policy.fraction_train, policy.minimum_completion_rate) == (1.0, 1.0)
        assert policy.accept_failures is False
    (branch,) = under_branch.branches
    assert (branch.priority, branch.report_after.unit, branch.report_after.count) == (0, "round", 1)
    for leaf in (*direct.leaves, *under_branch.leaves):
        assert (leaf.priority, leaf.report_after.unit, leaf.report_after.count) == (0, "epoch", 3)


@pytest.mark.parametrize(
    "profiles",
    [
        pytest.param((), id="no-branch"),
        pytest.param((branch_profile(branch_id(1), 2, 3),), id="partly-overlapping-branch"),
        pytest.param((branch_profile(branch_id(1)),), id="branch-without-tai"),
        pytest.param(
            (branch_profile(branch_id(1), 1, 2, status="SUSPENDED"),), id="branch-not-registered"
        ),
        pytest.param(
            (branch_profile(branch_id(1), 1, 2, capability="FL_CLIENT"),), id="not-a-branch"
        ),
        # The Root and the Leaves advertise the Branch capability too; they are never Branches.
        pytest.param(
            (branch_profile(SERVER_ID, 1, 2), branch_profile(leaf_id(2), 1, 2)),
            id="root-and-leaf",
        ),
    ],
)
def test_a_leaf_no_branch_covers_is_a_direct_child(profiles):
    planned = plan(Nrf(*profiles), scope(leaf_id(1), 1, 2), scope(leaf_id(2), 2, 4, app="video"))

    assert tree(planned) == {"": [leaf_id(1), leaf_id(2)]}
    # A direct Leaf is asked for its scope's own filter and UE group.
    assert planned.data_scopes == {
        leaf_id(1): DataScope({"networkArea": {"tais": [tai(1), tai(2)]}}, GROUP),
        leaf_id(2): DataScope({"app": "video", "networkArea": {"tais": [tai(2), tai(4)]}}, GROUP),
    }
    assert planned.assignment.policy.minimum_train_nodes == 2


def test_a_leaf_covered_by_two_branches_fails_the_training():
    nrf = Nrf(branch_profile(branch_id(2), 1), branch_profile(branch_id(1), 1, 2))

    with pytest.raises(PreparationError) as error:
        plan(nrf, scope(leaf_id(1), 1))

    assert str(error.value) == (
        f"Leaf {leaf_id(1)} is covered by more than one Branch: {branch_id(1)}, {branch_id(2)}"
    )


@pytest.mark.parametrize(
    "other",
    [
        pytest.param({"target_ue": {"intGroupIds": ["group-H"]}}, id="ue-group"),
        pytest.param({"app": "video"}, id="filter"),
    ],
)
def test_the_leaves_of_one_branch_must_ask_for_the_same_data(other):
    nrf = Nrf(branch_profile(branch_id(1), 1, 2))

    with pytest.raises(PreparationError, match=f"Leaves of Branch {branch_id(1)} differ"):
        plan(nrf, scope(leaf_id(1), 1), scope(leaf_id(2), 2, **other))


@pytest.mark.parametrize(
    ("scopes", "message"),
    [
        pytest.param(
            (scope(leaf_id(1), 1), scope(leaf_id(1), 2)),
            "two monitored scopes resolve to the same FL Client",
            id="two-scopes-of-one-consumer",
        ),
        pytest.param((scope(leaf_id(1)),), "has no tracking area", id="scope-without-tai"),
    ],
)
def test_scopes_that_name_no_leaf_fail_the_training(scopes, message):
    with pytest.raises(RuntimeError, match=message):
        plan(Nrf(), *scopes)


def test_a_failed_branch_query_is_a_discovery_failure():
    with pytest.raises(FLDiscoveryError):
        plan(Nrf(status=500), scope(leaf_id(1), 1))
