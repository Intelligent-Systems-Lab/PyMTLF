"""FLProcedure through its public entry points.

The FL Clients, the local Go, NRF and ADRF are behind httpx.MockTransport. A fake Client answers
the Server's Create, PATCH and DELETE and notifies the procedure through the table, as the
Server's callback route does.
"""

import threading
from datetime import UTC, datetime, timedelta

import pytest
from fl_client_world import IMAGE_EVENT
from fl_server_world import (
    CLIENT_A,
    CLIENT_B,
    LEAF,
    LEAF_TOPOLOGY,
    ROOT,
    World,
    first_weight,
)

from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.artifacts import RoundGlobalArtifact
from py_mtlf.core.fl.participant import ParticipantTarget, RoundPolicy, select_round
from py_mtlf.core.trainer import TrustedBundleLoader
from py_mtlf.wire.fl_topology import FlTopologyNode
from py_mtlf.wire.ml_model import MLEventNotification, MLModelAddress
from py_mtlf.wire.private import SelectedTarget


@pytest.fixture
def world(tmp_path):
    value = World(tmp_path)
    yield value
    value.close()


def metadata(artifact) -> ArtifactMetadata:
    return ArtifactMetadata(
        key=artifact.digest,
        size_bytes=artifact.path.stat().st_size,
        path=artifact.path,
        url=artifact.url,
    )


def test_round_is_delivered_through_adrf_and_aggregated_by_sample_count(world):
    procedure = world.start()
    outcomes = world.prepared(procedure)
    assert [item.nf_instance_id for item in outcomes] == [CLIENT_A, CLIENT_B]
    # A plain Rel-18 edge: the preparation Create carries the base model and no candidate field.
    (create,) = world.clients[CLIENT_A].creates
    assert create["suppFeats"] == "0"
    assert "flTopology" not in create
    assert create["mLPreFlag"] is True
    assert create["mLModelInfos"] == [world.model_json(world.base_url)]

    outcome = procedure.run_round(
        round_indicator=0,
        round_input=metadata(world.round_input),
        selected=[CLIENT_B, CLIENT_A],
        policy=RoundPolicy.all_required(2),
    )

    assert outcome.accepted
    assert (outcome.selected, outcome.successful, outcome.failed) == (
        (CLIENT_A, CLIENT_B),
        (CLIENT_A, CLIENT_B),
        (),
    )
    # One ADRF record per round, readable by the round's Clients, deleted when the round ends.
    (stored,) = world.adrf_requests("POST")
    assert {item["nfInstanceId"] for item in stored["mlModelInfo"][0]["allowConsumerList"]} == {
        CLIENT_A,
        CLIENT_B,
    }
    assert len(world.adrf_requests("DELETE")) == 1
    for nf_id in ROOT:
        (patch,) = world.patches(nf_id)
        (model,) = patch["mLModelInfos"]
        assert patch["roundInd"] == 0
        assert patch["mLPreFlag"] is False
        assert patch["mLTrainRepInfo"]["maxResTime"] == world.settings.round_timeout_seconds
        assert "mLFileAddr" not in model
        assert model["mLModelAdrf"]["storTransId"] == "store-1"
        assert model["modelUniqueId"] == stored["mlModelInfo"][0]["modelUniqueId"]
    # FedAvg over the local results: base + (1 * 0.1 + 3 * 0.5) / 4 on every parameter.
    aggregate = TrustedBundleLoader().load(metadata(outcome.aggregate))
    assert isinstance(outcome.aggregate.contract, RoundGlobalArtifact)
    assert outcome.aggregate.contract.fl_metadata.aggregated_training_sample_count == 4
    assert first_weight(aggregate) == pytest.approx(first_weight(world.base) + 0.4)
    # Closing the procedure deletes each Client's subscription once.
    procedure.close()
    assert [client.deleted for client in world.clients.values()] == [1, 1]


def test_round_is_delivered_by_url_when_nrf_lists_no_adrf(tmp_path):
    world = World(tmp_path, adrf=False)
    try:
        procedure = world.start()
        world.prepared(procedure)

        outcome = procedure.run_round(
            round_indicator=0,
            round_input=metadata(world.round_input),
            selected=[CLIENT_A, CLIENT_B],
            policy=RoundPolicy.all_required(2),
        )

        assert outcome.accepted
        assert world.adrf_requests("POST") == []
        (model,) = world.patches(CLIENT_A)[0]["mLModelInfos"]
        assert model["mLFileAddr"]["mLModelUrl"] == world.round_input.url
        assert "mLModelAdrf" not in model
    finally:
        world.close()


def test_a_branch_forwards_the_reference_it_was_given_without_storing_a_model(world):
    procedure = world.start()
    world.prepared(procedure)
    reference = MLEventNotification(
        event=IMAGE_EVENT, mLFileAddr=MLModelAddress(mLModelUrl="http://upper.example/model")
    )

    outcome = procedure.run_round(
        round_indicator=0,
        round_input=metadata(world.round_input),
        selected=[CLIENT_A, CLIENT_B],
        policy=RoundPolicy.all_required(2),
        reference=reference,
    )

    assert outcome.accepted
    assert world.adrf_requests("POST") == []
    assert world.patches(CLIENT_A)[0]["mLModelInfos"] == [
        {"event": IMAGE_EVENT, "mLFileAddr": {"mLModelUrl": "http://upper.example/model"}}
    ]


def test_allowed_consumers_include_the_active_children_a_branch_reported(world):
    procedure = world.start()
    world.prepared(procedure, {CLIENT_A: {"nfInstanceId": CLIENT_A, "children": [LEAF_TOPOLOGY]}})

    outcome = procedure.run_round(
        round_indicator=0,
        round_input=metadata(world.round_input),
        selected=[CLIENT_A, CLIENT_B],
        policy=RoundPolicy.all_required(2),
    )

    assert outcome.accepted
    (stored,) = world.adrf_requests("POST")
    assert {item["nfInstanceId"] for item in stored["mlModelInfo"][0]["allowConsumerList"]} == {
        CLIENT_A,
        CLIENT_B,
        LEAF,
    }


def test_a_client_that_is_gone_fails_the_round_under_all_required(world):
    procedure = world.start()
    world.prepared(procedure)
    world.clients[CLIENT_B].patch_status = 404

    outcome = procedure.run_round(
        round_indicator=0,
        round_input=metadata(world.round_input),
        selected=[CLIENT_A, CLIENT_B],
        policy=RoundPolicy.all_required(2),
    )

    assert not outcome.accepted
    assert outcome.aggregate is None
    assert (outcome.successful, outcome.failed) == ((CLIENT_A,), (CLIENT_B,))
    assert len(world.adrf_requests("DELETE")) == 1


def test_a_round_with_enough_completions_is_accepted_without_the_failed_client(world):
    procedure = world.start()
    world.prepared(procedure)
    world.clients[CLIENT_B].patch_status = 503
    policy = RoundPolicy("priority", 1, 1.0, 1, True, 0.5)

    outcome = procedure.run_round(
        round_indicator=0,
        round_input=metadata(world.round_input),
        selected=[CLIENT_A, CLIENT_B],
        policy=policy,
    )

    assert outcome.accepted
    assert outcome.failed == (CLIENT_B,)
    assert outcome.aggregate.contract.fl_metadata.aggregated_training_sample_count == 1


def test_a_delay_notification_extends_the_deadline_once(world):
    procedure = world.start()
    world.prepared(procedure)
    world.clients[CLIENT_A].delay_before_result = 4

    outcome = procedure.run_round(
        round_indicator=0,
        round_input=metadata(world.round_input),
        selected=[CLIENT_A, CLIENT_B],
        policy=RoundPolicy.all_required(2),
    )

    assert outcome.accepted
    grants = [patch for patch in world.patches(CLIENT_A) if "roundInd" not in patch]
    assert grants == [{"mLTrainRepInfo": {"maxResTime": 4}}]


def test_a_preparation_result_that_beats_the_create_response_is_accepted(world):
    procedure = world.start()
    world.clients[CLIENT_A].notify_during_create = True
    world.clients[CLIENT_B].notify_during_create = True
    topologies = {nf_id: FlTopologyNode(nfInstanceId=nf_id, priority=1) for nf_id in ROOT}

    procedure.add_participants(
        [
            ParticipantTarget(
                nf_id,
                SelectedTarget(
                    nfInstanceId=nf_id,
                    nfServiceInstanceId="svc",
                    serviceName="nnwdaf-mlmodeltraining",
                    apiRoot=ROOT[nf_id],
                ),
                topology=topology,
            )
            for nf_id, topology in topologies.items()
        ]
    )
    outcomes = procedure.collect_preparation()

    assert [item.failure for item in outcomes] == ["", ""]
    assert all(item.notification.fl_topology_report for item in outcomes)
    assert world.clients[CLIENT_A].creates[0]["suppFeats"] == "4"


def test_a_rejected_creation_is_reported_for_that_participant_only(world):
    procedure = world.start()
    world.clients[CLIENT_B].create_status = 403

    outcomes = {item.nf_instance_id: item for item in world.prepared(procedure)}

    assert outcomes[CLIENT_A].failure == ""
    assert outcomes[CLIENT_A].resource_location
    assert outcomes[CLIENT_B].failure == "REQUIREMENTS_NOT_MET"
    assert outcomes[CLIENT_B].resource_location == ""


def test_select_round_orders_by_priority_and_honours_fraction_and_minimum():
    priorities = {"a": 10, "b": 30, "c": 20, "d": 30}
    policy = RoundPolicy("priority", 1, 0.5, 1, False, 1.0)
    assert select_round(priorities, policy) == ("b", "d")
    assert select_round(priorities, RoundPolicy("priority", 1, 0.1, 3, False, 1.0)) == (
        "b",
        "c",
        "d",
    )
    assert select_round(priorities, RoundPolicy.all_required(4)) == ("a", "b", "c", "d")


def test_random_selection_follows_the_policy_counts_out_of_the_active_participants():
    priorities = {"a": 4, "b": 3, "c": 2, "d": 1}

    chosen = select_round(priorities, RoundPolicy("random", 4, 0.5, 2, False, 1.0))
    everyone = select_round(priorities, RoundPolicy("random", 1, 1.0, 1, False, 1.0))

    assert len(chosen) == 2
    assert set(chosen) <= set(priorities)
    assert everyone == ("a", "b", "c", "d")


def test_equal_priorities_are_selected_in_nf_instance_id_order():
    policy = RoundPolicy("priority", 1, 0.5, 1, False, 1.0)
    assert select_round({"b": 5, "a": 5, "c": 1, "d": 1}, policy) == ("a", "b")


def test_the_completion_rate_decides_acceptance_only_when_failures_are_accepted():
    strict = RoundPolicy.all_required(3)
    lenient = RoundPolicy("priority", 1, 1.0, 1, True, 0.66)
    assert not strict.accepts(2, 3)
    assert lenient.accepts(2, 3)
    assert not lenient.accepts(1, 3)


def test_a_cancelled_procedure_wakes_its_waiter(world):
    procedure = world.start()
    world.prepared(procedure)
    world.clients[CLIENT_A].patch_status = 204
    results = []

    def run():
        try:
            # The Clients never answer: they neither fail nor notify.
            world.clients[CLIENT_A].notify = lambda payload: None
            world.clients[CLIENT_B].notify = lambda payload: None
            procedure.run_round(
                round_indicator=0,
                round_input=metadata(world.round_input),
                selected=[CLIENT_A, CLIENT_B],
                policy=RoundPolicy.all_required(2),
            )
        except RuntimeError as error:
            results.append(str(error))

    worker = threading.Thread(target=run)
    worker.start()
    while len(world.patches(CLIENT_B)) < 1:
        threading.Event().wait(0.01)
    procedure.cancel("parent cancelled")
    worker.join(10)

    assert results == ["parent cancelled"]
    assert [client.deleted for client in world.clients.values()] == [1, 1]


def test_closing_a_procedure_wakes_a_participant_still_preparing(world):
    procedure = world.start()
    procedure.add_participants(
        [
            ParticipantTarget(
                CLIENT_A,
                SelectedTarget(
                    nfInstanceId=CLIENT_A,
                    nfServiceInstanceId="svc",
                    serviceName="nnwdaf-mlmodeltraining",
                    apiRoot=ROOT[CLIENT_A],
                ),
            )
        ]
    )
    results = []

    def wait_for_preparation():
        try:
            procedure.collect_preparation()
        except RuntimeError as error:
            results.append(str(error))

    waiter = threading.Thread(target=wait_for_preparation)
    waiter.start()
    # The Client never reports its preparation; closing the procedure ends the wait.
    procedure.close()
    waiter.join(10)

    assert results == ["FL procedure is closed"]
    assert world.clients[CLIENT_A].deleted == 1


@pytest.mark.parametrize(("configured", "delay"), [({}, 0), ({"delay": 120}, 120)])
def test_the_requested_data_window_ends_the_configured_delay_before_now(
    tmp_path, configured, delay
):
    server = {"preparation_data_window_seconds": 600}
    if "delay" in configured:
        server["preparation_data_delay_seconds"] = configured["delay"]
    world = World(tmp_path, server=server)
    try:
        before = datetime.now(UTC)
        world.prepared(world.start())
        after = datetime.now(UTC)
    finally:
        world.close()

    (create,) = world.clients[CLIENT_A].creates
    (window,) = create["mLModelTrainInfos"][0]["dataAvReq"]["timeWindows"]
    start, stop = (datetime.fromisoformat(window[key]) for key in ("startTime", "stopTime"))
    assert before - timedelta(seconds=delay) <= stop <= after - timedelta(seconds=delay)
    assert stop - start == timedelta(seconds=600)


def test_every_participant_of_a_procedure_is_asked_for_the_same_data_window(tmp_path):
    world = World(tmp_path, nodes=(CLIENT_A, CLIENT_B, LEAF))
    try:
        procedure = world.start()
        procedure.add_participants([world.target(CLIENT_A), world.target(CLIENT_B)])
        # One more while the procedure is still preparing.
        procedure.add_participants([world.target(LEAF)])
    finally:
        world.close()

    windows = [
        client.creates[0]["mLModelTrainInfos"][0]["dataAvReq"]["timeWindows"]
        for client in world.clients.values()
    ]
    assert len(windows) == 3
    assert windows[1:] == windows[:-1]
