"""The hierarchical top-level request: the coordinator with the topology planner.

The participants (Branches, direct Leaves), the local Go (NRF, ADRF) and the model catalog are
fakes at the HTTP boundary; the coordinator, planner, procedure, workspace and recorder run as
they are. The expectations are the A experiment's: the status the runner reads (A-X1), the
records it compares (A-X2) and the shape of the repairs (E1, E2a, E2b).
"""

import threading
import time

import pytest
from fl_client_world import IMAGE_EVENT, MNIST_INTEROPERABILITY
from fl_coordinator_rig import (
    FAMILY,
    FINISHED,
    REQUEST_ID,
    Group,
    Rig,
    branch_id,
    leaf_id,
    topology_yaml,
)
from fl_server_world import first_weight, wait_until

from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.coordinator import (
    CoordinatorUnavailableError,
    ModelFamilyNotFoundError,
    RequestConflictError,
)
from py_mtlf.core.fl.participant import FLProcedureState
from py_mtlf.core.trainer import TrustedBundleLoader

BR1, BR1X, BR2, BR3 = (branch_id(number) for number in (1, 2, 3, 4))
L1A, L1B, L2A, L2B, L3A, L3B = (leaf_id(number) for number in (1, 2, 3, 4, 5, 6))


def base_model_json(rig: Rig) -> dict:
    return rig.world.model_json(rig.world.base_url)


def round_records(rig: Rig, plan_id: str) -> list[dict]:
    return rig.records(plan_id, "ROUND_AGGREGATION")


def round_patches(rig: Rig, nf_id: str) -> list[int]:
    return [patch["roundInd"] for patch in rig.world.patches(nf_id) if "roundInd" in patch]


@pytest.fixture
def two_branches(tmp_path):
    groups = (
        Group(((BR1, 100),), ((L1A, 10), (L1B, 20))),
        Group(((BR2, 100),), ((L2A, 10), (L2B, 20))),
    )
    rig = Rig(
        tmp_path,
        nodes=(BR1, BR2),
        topology=topology_yaml(groups, on_branch_failure="replace_branch", minimum_nodes=2),
    )
    yield rig
    rig.close()


def test_every_round_sends_one_patch_per_edge_and_the_status_goes_through_the_round_states(
    two_branches,
):
    rig = two_branches
    # The Branch of the second group needs more time, so the round waits visibly.
    rig.world.clients[BR2].delay_before_result = 4
    states: list[FLProcedureState] = []
    accepted = rig.submit()
    deadline = time.monotonic() + 60
    while not states or states[-1] not in FINISHED:
        assert time.monotonic() < deadline
        state = rig.coordinator.get(REQUEST_ID).state
        if not states or states[-1] != state:
            states.append(state)
        time.sleep(0.005)
    status = rig.coordinator.get(REQUEST_ID)

    assert accepted.state is FLProcedureState.ACCEPTED
    assert states[-1] is FLProcedureState.COMPLETE
    assert states.index(FLProcedureState.ROUND_DISPATCH) < states.index(
        FLProcedureState.ROUND_WAITING
    )
    # A-X1: what the experiment runner reads.
    assert (status.mode, status.participant_source, status.trigger_source) == (
        "hierarchical",
        "static",
        "private_api",
    )
    assert status.completed_rounds == 2
    assert len(status.candidate_digest) == 64
    for nf_id in (BR1, BR2):
        assert round_patches(rig, nf_id) == [0, 1]
        assert rig.world.clients[nf_id].deleted == 1
    # The Branch is created with its Leaves under it and the base model to hand on.
    (create,) = rig.world.clients[BR1].creates
    assert create["suppFeats"] == "4"
    assert create["mLModelInfos"] == [base_model_json(rig)]
    assert [child["nfInstanceId"] for child in create["flTopology"]["children"]] == [L1A, L1B]
    assert create["mlCorreId"] == status.plan_id
    # One round model in ADRF per round, stored and deleted in turn.
    assert len(rig.world.adrf_requests("POST")) == len(rig.world.adrf_requests("DELETE")) == 2


def test_the_experiment_records_follow_the_topology_and_the_rounds(two_branches):
    rig = two_branches

    status = rig.run()

    plan_id = status.plan_id
    types = rig.record_types(plan_id)
    assert types.count("CANDIDATE_SELECTION") == 2
    assert types.count("EDGE_CONFIRMED") == 2
    (acceptance,) = rig.records(plan_id, "TOPOLOGY_ACCEPTANCE")
    assert acceptance["accepted"] is True
    assert [child["nfInstanceId"] for child in acceptance["realizedTopology"]["children"]] == [
        BR1,
        BR2,
    ]
    assert types.index("TOPOLOGY_ACCEPTANCE") < types.index("ROUND_AGGREGATION")
    rounds = round_records(rig, plan_id)
    assert [(item["roundInd"], item["accepted"]) for item in rounds] == [(0, True), (1, True)]
    assert all(item["selectedNfInstanceIds"] == [BR1, BR2] for item in rounds)
    assert all(item["successfulNfInstanceIds"] == [BR1, BR2] for item in rounds)
    assert all(item["failedNfInstanceIds"] == [] for item in rounds)
    # Each edge's Create, round PATCHes and DELETE are on record with the real subscription.
    operations = rig.records(plan_id, "MODEL_TRAINING_OPERATION")
    assert {item["subscriptionId"] for item in operations} == {BR1, BR2}
    assert [item["operation"] for item in operations if item["subscriptionId"] == BR1] == [
        "CREATE",
        "PATCH",
        "PATCH",
        "DELETE",
    ]
    # The last global model is the experiment's final model (A-X3).
    (saved,) = rig.records(plan_id, "MODEL_ARTIFACT_SAVED")
    assert saved["roundInd"] == 1
    assert (rig.records_directory / plan_id / "final-model.tar.gz").is_file()


def test_a_single_layer_topology_runs_the_leaves_as_direct_children(tmp_path):
    topology = topology_yaml(
        (Group((), ((L1A, 10), (L1B, 20))),), on_branch_failure=None, minimum_nodes=2
    )
    rig = Rig(tmp_path, nodes=(L1A, L1B), topology=topology)
    try:
        status = rig.run()

        assert status.state is FLProcedureState.COMPLETE
        assert status.completed_rounds == 2
        for nf_id in (L1A, L1B):
            (create,) = rig.world.clients[nf_id].creates
            # A Leaf edge: the extension without children, and the base model to prepare with.
            assert create["suppFeats"] == "4"
            assert create["flTopology"]["nfInstanceId"] == nf_id
            assert "children" not in create["flTopology"]
            assert create["mLModelInfos"] == [base_model_json(rig)]
            assert round_patches(rig, nf_id) == [0, 1]
            assert rig.world.clients[nf_id].deleted == 1
        types = rig.record_types(status.plan_id)
        assert types.count("EDGE_CONFIRMED") == 2
        assert "CANDIDATE_SELECTION" not in types
        (acceptance,) = rig.records(status.plan_id, "TOPOLOGY_ACCEPTANCE")
        assert acceptance["accepted"] is True
        assert [
            (item["selectedNfInstanceIds"], item["successfulNfInstanceIds"])
            for item in round_records(rig, status.plan_id)
        ] == [([L1A, L1B], [L1A, L1B])] * 2
        assert (rig.records_directory / status.plan_id / "final-model.tar.gz").is_file()
    finally:
        rig.close()


def test_a_single_layer_leaf_failing_a_round_fails_the_request_without_repair(tmp_path):
    topology = topology_yaml(
        (Group((), ((L1A, 10), (L1B, 20))),), on_branch_failure=None, minimum_nodes=2
    )
    rig = Rig(tmp_path, nodes=(L1A, L1B), topology=topology)
    try:
        rig.world.clients[L1B].patch_status = 503

        status = rig.run()

        assert status.state is FLProcedureState.FAILED
        assert status.failure_cause == "ROUND_FAILED"
        assert status.completed_rounds == 0
        types = rig.record_types(status.plan_id)
        assert types.count("EDGE_UNAVAILABLE") == 1
        assert "REPAIR_SELECTION" not in types
        assert [client.deleted for client in rig.world.clients.values()] == [1, 1]
    finally:
        rig.close()


def test_two_branches_failing_in_the_same_round_abandon_the_request(tmp_path):
    groups = tuple(
        Group(((branch_id(number), 100),), ((leaf_id(number), 10),)) for number in (1, 2, 3)
    )
    rig = Rig(
        tmp_path,
        nodes=tuple(branch_id(number) for number in (1, 2, 3)),
        topology=topology_yaml(
            groups,
            on_branch_failure="replace_branch",
            minimum_nodes=1,
            accept_failures=True,
            completion_rate=0.3,
        ),
    )
    try:
        rig.world.clients[BR1].patch_status = 503
        rig.world.clients[BR2].patch_status = 503

        status = rig.run()

        assert status.state is FLProcedureState.FAILED
        assert status.failure_cause == "ROUND_FAILED"
        assert status.completed_rounds == 0
        assert [client.deleted for client in rig.world.clients.values()] == [1, 1, 1]
    finally:
        rig.close()


def test_e1_a_failed_branch_is_replaced_by_the_next_candidate_while_rounds_go_on(tmp_path):
    groups = (
        Group(((BR1, 100), (BR1X, 50)), ((L1A, 10), (L1B, 20))),
        Group(((BR2, 100),), ((L2A, 10), (L2B, 20))),
        Group(((BR3, 100),), ((L3A, 10), (L3B, 20))),
    )
    rig = Rig(
        tmp_path,
        nodes=(BR1, BR1X, BR2, BR3),
        topology=topology_yaml(
            groups,
            on_branch_failure="replace_branch",
            minimum_nodes=3,
            accept_failures=True,
            completion_rate=0.66,
        ),
    )
    try:
        rig.world.clients[BR1].patch_status = 503

        status = rig.run()

        assert status.state is FLProcedureState.COMPLETE
        assert status.completed_rounds == 2
        rounds = round_records(rig, status.plan_id)
        # A fails round 0; 2 of 3 complete it. Round 1 is the replacement's, with B and C.
        assert (rounds[0]["accepted"], rounds[0]["failedNfInstanceIds"]) == (True, [BR1])
        assert rounds[1]["selectedNfInstanceIds"] == [BR1X, BR2, BR3]
        (create,) = rig.world.clients[BR1X].creates
        assert [child["nfInstanceId"] for child in create["flTopology"]["children"]] == [L1A, L1B]
        assert rig.world.clients[BR1].deleted == 1
        # The records tell the repair in order: the edge is lost and the topology accepted
        # without it, the next candidate is selected and confirmed, the topology is accepted again.
        types = rig.record_types(status.plan_id)
        assert types[types.index("EDGE_UNAVAILABLE") :].count("ROUND_AGGREGATION") >= 1
        assert [
            item
            for item in types[types.index("EDGE_UNAVAILABLE") :]
            if item != "ROUND_AGGREGATION" and not item.startswith("MODEL_")
        ] == [
            "EDGE_UNAVAILABLE",
            "TOPOLOGY_ACCEPTANCE",
            "CANDIDATE_SELECTION",
            "REPAIR_SELECTION",
            "EDGE_CONFIRMED",
            "TOPOLOGY_ACCEPTANCE",
        ]
        (selection,) = rig.records(status.plan_id, "REPAIR_SELECTION")
        assert selection["selectedNfInstanceIds"] == [BR1X]
    finally:
        rig.close()


@pytest.mark.parametrize(
    ("refused", "reparented"),
    [
        pytest.param(None, [L1A, L1B], id="E2a: both Leaves are reparented"),
        pytest.param(L1B, [L1A], id="E2b: only the first Leaf is reparented"),
    ],
)
def test_e2_the_leaves_of_a_failed_branch_become_direct_children_of_the_root(
    tmp_path, refused, reparented
):
    groups = (
        Group(((BR1, 100),), ((L1A, 10), (L1B, 20))),
        Group(((BR2, 100),), ((L2A, 10), (L2B, 20))),
    )
    rig = Rig(
        tmp_path,
        nodes=(BR1, BR2, L1A, L1B),
        round_count=3,
        topology=topology_yaml(
            groups,
            on_branch_failure="reparent_leaves_to_root",
            minimum_nodes=1,
            accept_failures=True,
            completion_rate=0.5,
        ),
    )
    try:
        rig.world.clients[BR1].patch_status = 503
        if refused:
            rig.world.clients[refused].create_status = 403
        plan = {}

        def hold_round_one_until_the_leaves_joined(patch: dict) -> None:
            # B's round 1 ends only when the reparented Leaves are confirmed, so round 2 has them.
            if patch.get("roundInd") == 1:
                plan["id"] = rig.coordinator.get(REQUEST_ID).plan_id
                wait_until(
                    lambda: {
                        item["childNfInstanceId"]
                        for item in rig.records(plan["id"], "EDGE_CONFIRMED")
                    }
                    >= set(reparented)
                )

        rig.world.clients[BR2].on_patch = hold_round_one_until_the_leaves_joined

        status = rig.run()

        assert status.state is FLProcedureState.COMPLETE
        assert status.completed_rounds == 3
        last = round_records(rig, status.plan_id)[-1]
        assert last["selectedNfInstanceIds"] == sorted([BR2, *reparented])
        assert last["successfulNfInstanceIds"] == sorted([BR2, *reparented])
        for nf_id in reparented:
            (create,) = rig.world.clients[nf_id].creates
            assert "children" not in create["flTopology"]
            assert round_patches(rig, nf_id) == [2]
        assert [
            item["childNfInstanceId"] for item in rig.records(status.plan_id, "REPAIR_SELECTION")
        ] == [L1A, L1B]
        if refused:
            assert rig.world.clients[refused].deleted == 0
            assert round_patches(rig, refused) == []
    finally:
        rig.close()


def test_a_failing_adrf_discovery_ends_the_request_as_discovery_failed(tmp_path):
    groups = (Group(((BR1, 100),), ((L1A, 10),)),)
    rig = Rig(
        tmp_path,
        nodes=(BR1,),
        topology=topology_yaml(groups, on_branch_failure="replace_branch", minimum_nodes=1),
    )
    try:
        rig.world.adrf_discovery_status = 503

        status = rig.run()

        assert status.state is FLProcedureState.FAILED
        assert status.failure_cause == "DISCOVERY_FAILED"
        assert rig.world.clients[BR1].creates == []
    finally:
        rig.close()


def test_a_branch_group_without_a_registered_candidate_cannot_prepare(two_branches):
    two_branches.world.unregistered.add(BR2)

    status = two_branches.run()

    assert status.state is FLProcedureState.FAILED
    assert status.failure_cause == "PREPARATION_FAILED"
    assert two_branches.world.clients[BR1].creates == []


def test_a_direct_leaf_the_nrf_does_not_list_ends_the_request_as_discovery_failed(tmp_path):
    topology = topology_yaml(
        (Group((), ((L1A, 10), (L1B, 20))),), on_branch_failure=None, minimum_nodes=2
    )
    rig = Rig(tmp_path, nodes=(L1A, L1B), topology=topology)
    try:
        rig.world.unregistered.add(L1B)

        status = rig.run()

        assert status.failure_cause == "DISCOVERY_FAILED"
        assert rig.world.clients[L1A].creates == []
    finally:
        rig.close()


def test_a_branch_that_never_prepares_ends_the_request_as_preparation_failed(two_branches):
    two_branches.world.clients[BR2].create_status = 403

    status = two_branches.run()

    assert status.state is FLProcedureState.FAILED
    assert status.failure_cause == "PREPARATION_FAILED"
    assert two_branches.world.clients[BR1].deleted == 1


def test_requests_are_idempotent_and_one_runs_at_a_time(two_branches):
    rig = two_branches
    release = threading.Event()
    rig.world.clients[BR1].on_patch = lambda patch: release.wait(30)
    first = rig.submit()

    again = rig.submit()
    with pytest.raises(RequestConflictError, match="different model family"):
        rig.submit(family="another-family")
    with pytest.raises(RequestConflictError, match="active"):
        rig.submit("00000000-0000-4000-8000-000000000702")
    release.set()
    status = rig.wait()

    assert again.plan_id == first.plan_id == status.plan_id
    # The finished request answers a repeated requestId with its status, no new run.
    assert rig.submit().state is FLProcedureState.COMPLETE
    assert len(rig.world.clients[BR1].creates) == 1


def test_a_failed_request_does_not_latch_the_private_api(two_branches):
    rig = two_branches
    rig.world.adrf_discovery_status = 503
    assert rig.run().state is FLProcedureState.FAILED
    rig.world.adrf_discovery_status = 200

    second = rig.run("00000000-0000-4000-8000-000000000702")

    assert second.state is FLProcedureState.COMPLETE


def test_a_request_for_an_unknown_family_is_refused_and_a_closed_coordinator_is_unavailable(
    two_branches,
):
    with pytest.raises(ModelFamilyNotFoundError):
        two_branches.submit(family="missing-family")

    two_branches.coordinator.close()

    with pytest.raises(CoordinatorUnavailableError):
        two_branches.submit()


def test_closing_the_coordinator_ends_the_request_in_flight_as_shutdown(two_branches):
    rig = two_branches
    entered = threading.Event()

    def never_answer(patch: dict) -> None:
        # The round starts and no Branch ever reports.
        for client in rig.world.clients.values():
            client.notify = lambda payload: None
        entered.set()

    rig.world.clients[BR1].on_patch = never_answer
    rig.submit()
    assert entered.wait(30)

    rig.coordinator.close()

    status = rig.coordinator.get(REQUEST_ID)
    assert (status.state, status.failure_cause) == (FLProcedureState.FAILED, "SHUTDOWN")
    assert [client.deleted for client in rig.world.clients.values()] == [1, 1]


def test_the_procedure_identity_is_the_status_plan_and_the_event_comes_from_the_family(
    two_branches,
):
    status = two_branches.run()

    (create,) = two_branches.world.clients[BR1].creates
    assert create["mlCorreId"] == status.plan_id
    assert create["mLEventSubscs"][0]["mLEvent"] == IMAGE_EVENT
    assert create["mLEventSubscs"][0]["modelInterInfo"] == MNIST_INTEROPERABILITY
    assert status.model_family_id == FAMILY


def round_inputs(rig: Rig) -> dict[int, float]:
    """The first weight of the model each round started from, read from the Server's workspace."""
    weights = {}
    for path in (rig.world.tmp_path / "server").rglob("*.tar.gz"):
        bundle = TrustedBundleLoader().load(
            ArtifactMetadata(key="x", size_bytes=path.stat().st_size, path=path, url=str(path))
        )
        if bundle.manifest.get("artifact_role") == "ROUND_INPUT":
            weights[bundle.manifest["fl_metadata"]["round_ind"]] = first_weight(bundle)
    return weights


def test_a_round_that_is_not_accepted_leaves_the_model_and_the_next_round_continues(tmp_path):
    leaves = (L1A, L1B, L2A)
    topology = topology_yaml(
        (Group((), tuple((nf_id, 10) for nf_id in leaves)),),
        on_branch_failure=None,
        minimum_nodes=2,
        accept_failures=True,
        completion_rate=1.0,
    )
    rig = Rig(tmp_path, nodes=leaves, topology=topology)
    try:
        failing = rig.world.clients[L2A]
        # Round 0 is accepted; in round 1 one Leaf fails, which the policy does not accept.
        failing.on_patch = lambda patch: setattr(
            failing, "patch_status", 503 if patch["roundInd"] == 1 else 204
        )

        status = rig.run()

        assert status.state is FLProcedureState.COMPLETE
        assert status.completed_rounds == 2
        rounds = [
            (item["roundInd"], item["accepted"], item["failedNfInstanceIds"])
            for item in round_records(rig, status.plan_id)
        ]
        assert rounds == [(0, True, []), (1, False, [L2A]), (2, True, [])]
        # roundInd keeps counting, and the rounds after the rejected one start from the model
        # of the last accepted round: the base plus the 0.5 every fake Leaf adds.
        assert round_patches(rig, L1A) == [0, 1, 2]
        assert round_patches(rig, L2A) == [0, 1]
        base = first_weight(rig.world.base)
        assert round_inputs(rig) == {
            0: pytest.approx(base),
            1: pytest.approx(base + 0.5),
            2: pytest.approx(base + 0.5),
        }
        assert rig.world.clients[L2A].deleted == 1
    finally:
        rig.close()


def test_the_rounds_go_on_with_the_remaining_children_while_a_replacement_is_prepared(tmp_path):
    groups = (
        Group(((BR1, 100), (BR1X, 50)), ((L1A, 10), (L1B, 20))),
        Group(((BR2, 100),), ((L2A, 10), (L2B, 20))),
        Group(((BR3, 100),), ((L3A, 10), (L3B, 20))),
    )
    rig = Rig(
        tmp_path,
        nodes=(BR1, BR1X, BR2, BR3),
        round_count=3,
        topology=topology_yaml(
            groups,
            on_branch_failure="replace_branch",
            minimum_nodes=2,
            accept_failures=True,
            completion_rate=0.66,
        ),
    )
    try:
        rig.world.clients[BR1].patch_status = 503
        # The replacement cannot be created until round 1 is under way.
        started, proceed = threading.Event(), threading.Event()
        rig.world.clients[BR1X].on_create = lambda: (started.set(), proceed.wait(30))

        def join_during_round_one(patch: dict) -> None:
            if patch.get("roundInd") == 1:
                assert started.wait(30)
                proceed.set()
                plan_id = rig.coordinator.get(REQUEST_ID).plan_id
                wait_until(
                    lambda: any(
                        item["childNfInstanceId"] == BR1X
                        for item in rig.records(plan_id, "EDGE_CONFIRMED")
                    )
                )

        rig.world.clients[BR2].on_patch = join_during_round_one

        status = rig.run()

        assert status.state is FLProcedureState.COMPLETE
        selected = [item["selectedNfInstanceIds"] for item in round_records(rig, status.plan_id)]
        # Round 1 does not wait for the replacement: B and C are enough. Round 2 has it.
        assert selected == [[BR1, BR2, BR3], [BR2, BR3], [BR1X, BR2, BR3]]
    finally:
        rig.close()


def test_a_candidate_that_does_not_prepare_is_replaced_by_the_next_of_its_group(tmp_path):
    groups = (
        Group(((BR1, 100), (BR1X, 50)), ((L1A, 10), (L1B, 20))),
        Group(((BR2, 100),), ((L2A, 10), (L2B, 20))),
    )
    rig = Rig(
        tmp_path,
        nodes=(BR1, BR1X, BR2),
        topology=topology_yaml(groups, on_branch_failure="replace_branch", minimum_nodes=2),
    )
    try:
        rig.world.clients[BR1].create_status = 403

        status = rig.run()

        assert status.state is FLProcedureState.COMPLETE
        assert round_patches(rig, BR1) == []
        assert round_patches(rig, BR1X) == [0, 1]
        assert [
            item["selectedNfInstanceIds"] for item in round_records(rig, status.plan_id)
        ] == [[BR1X, BR2]] * 2
        selections = rig.records(status.plan_id, "CANDIDATE_SELECTION")
        assert [item["selectedNfInstanceIds"] for item in selections] == [[BR1], [BR2], [BR1X]]
    finally:
        rig.close()


@pytest.mark.parametrize(
    ("minimum", "state"),
    [
        pytest.param(2, FLProcedureState.COMPLETE, id="the other groups satisfy readiness"),
        pytest.param(3, FLProcedureState.FAILED, id="readiness needs the lost group"),
    ],
)
def test_a_group_with_no_candidate_left_is_unavailable_and_readiness_decides(
    tmp_path, minimum, state
):
    groups = tuple(
        Group(((branch_id(number), 100),), ((leaf_id(number), 10),)) for number in (1, 2, 3)
    )
    rig = Rig(
        tmp_path,
        nodes=tuple(branch_id(number) for number in (1, 2, 3)),
        topology=topology_yaml(
            groups,
            on_branch_failure="replace_branch",
            minimum_nodes=minimum,
            accept_failures=True,
            completion_rate=0.66,
        ),
    )
    try:
        rig.world.clients[branch_id(1)].patch_status = 503

        status = rig.run()

        assert status.state is state
        if state is FLProcedureState.COMPLETE:
            assert status.completed_rounds == 2
            last = round_records(rig, status.plan_id)[-1]
            assert last["selectedNfInstanceIds"] == [branch_id(2), branch_id(3)]
        else:
            assert status.failure_cause == "ROUND_FAILED"
            assert status.completed_rounds == 1
        assert rig.records(status.plan_id, "REPAIR_SELECTION") == []
    finally:
        rig.close()
