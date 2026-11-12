"""The flat FL Server (B): from the monitored scopes to the cutover, through start_flat.

The FL Clients and Go are the fakes of test_fl_procedure; the rounds run through a real
FLProcedure, so the messages the Clients see are the ones the Server sends.
"""

import logging
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fl_client_world import IMAGE_EVENT, MNIST_INTEROPERABILITY
from harness_log_lines import assert_logged
from nwdaf_context import context_client
from test_fl_procedure import CLIENT_A, CLIENT_B, ROOT, SAMPLES, SERVER_ID, World

from py_mtlf.core.fl_experiment import FLExperimentRegistry
from py_mtlf.core.fl_orchestration import (
    FlatExecutionRequest,
    FlatParticipantScope,
    MonitorParticipantSelection,
)
from py_mtlf.core.fl_server import (
    ClosedLoop,
    FLClientCandidate,
    FLServerEngine,
    FLServerState,
)
from py_mtlf.wire.private import SelectedTarget

FAMILY = "ue-communication-default"
TAI = {"tais": [{"plmnId": {"mcc": "466", "mnc": "92"}, "tac": "000001"}]}
FINISHED = {
    FLServerState.CUTOVER_PENDING,
    FLServerState.COMPLETE,
    FLServerState.VALIDATION_REJECTED,
    FLServerState.FAILED,
}


def scopes() -> tuple[FlatParticipantScope, ...]:
    return tuple(
        FlatParticipantScope(
            scope_key=f"scope-{name}",
            participant_nf_instance_id=nf_id,
            model_ids=(1,),
            ml_event=IMAGE_EVENT,
            ml_event_filter={"networkArea": TAI},
            target_ue=None,
        )
        for name, nf_id in (("a", CLIENT_A), ("b", CLIENT_B))
    )


def discover(scope: FlatParticipantScope, _interoperability: str):
    nf_id = scope.participant_nf_instance_id
    return (
        FLClientCandidate(
            target=SelectedTarget(
                nfInstanceId=nf_id,
                nfServiceInstanceId="svc",
                serviceName="nnwdaf-mlmodeltraining",
                apiRoot=ROOT[nf_id],
            ),
            tracking_areas=("466-92-000001",),
        ),
    )


class Flat:
    def __init__(self, tmp_path, *, round_count: int, final_validation: dict | None = None) -> None:
        self.world = World(tmp_path, round_count=round_count, final_validation=final_validation)
        for client in self.world.clients.values():
            client.auto_prepare = True
        self.policy = Mock()
        self.publication = Mock()
        self.publication.publish.return_value = SimpleNamespace(model_id=2, version_key=(FAMILY, 2))
        catalog = Mock()
        catalog.current.return_value = SimpleNamespace(
            model_id=1,
            artifact=self.world.base_artifact,
            descriptor=SimpleNamespace(model_interoperability=MNIST_INTEROPERABILITY),
        )
        catalog.version_key_for_id.return_value = (FAMILY, 1)
        resolver = Mock()
        resolver.discover.side_effect = discover
        self.engine = FLServerEngine(
            self.world.settings,
            context_client(nf_instance_id=SERVER_ID),
            ClosedLoop(self.policy, catalog, self.publication),
            self.world.server_workspace,
            resolver,
            self.world.table,
            self.world.transports,
            experiments=FLExperimentRegistry(),
        )

    def run(self):
        process = self.engine.start_flat(
            FlatExecutionRequest(
                model_family_id=FAMILY,
                participant_selection=MonitorParticipantSelection(participants=scopes()),
                required_cutover_scope_keys=("scope-a", "scope-b"),
                triggering_scope_key="scope-a",
            )
        )
        deadline = time.monotonic() + 30
        while process.state not in FINISHED:
            assert time.monotonic() < deadline, f"process stayed {process.state}"
            time.sleep(0.02)
        return process

    def close(self) -> None:
        self.engine.close()
        self.world.close()


@pytest.fixture
def flat(tmp_path):
    value = Flat(tmp_path, round_count=2)
    yield value
    value.close()


def test_two_rounds_and_a_validation_round_are_delivered_through_adrf_then_published(flat, caplog):
    caplog.set_level(logging.INFO)
    world = flat.world
    process = flat.run()

    assert process.state is FLServerState.CUTOVER_PENDING
    assert process.completed_rounds == 2
    # Two rounds and the validation round: one ADRF record each, stored and deleted in turn.
    stored = world.adrf_requests("POST")
    assert len(stored) == 3
    assert len(world.adrf_requests("DELETE")) == 3
    assert all(
        {item["nfInstanceId"] for item in body["mlModelInfo"][0]["allowConsumerList"]}
        == {CLIENT_A, CLIENT_B}
        for body in stored
    )
    for nf_id in ROOT:
        rounds = [patch for patch in world.patches(nf_id) if patch.get("roundInd") is not None]
        assert [patch["roundInd"] for patch in rounds] == [0, 1, 2]
        assert [bool(patch.get("mLAccChkFlg")) for patch in rounds] == [False, False, True]
        assert all(patch["mLModelInfos"][0]["mLModelAdrf"] for patch in rounds)
    # The validated candidate is published with the Clients' sample counts (B-S10), and
    # its gate evidence comes from their validation results.
    (candidate,) = [call.args[0] for call in flat.publication.publish.call_args_list]
    assert {
        item.participant_nf_instance_id: item.sample_count for item in candidate.participants
    } == {nf_id: SAMPLES[nf_id] for nf_id in ROOT}
    assert candidate.gate_would_accept
    assert candidate.required_scope_keys == ("scope-a", "scope-b")
    # The Clients' subscriptions end with the process.
    assert [client.deleted for client in world.clients.values()] == [1, 1]
    assert_logged(
        caplog.text,
        "process_started",
        "preparation_complete",
        "round_aggregated",
        "final_validation_evaluated",
    )

    flat.publication.mark_scope_adopted.return_value = True
    assert flat.engine.mark_scope_adopted(FAMILY, 2, "scope-a")
    assert process.state is FLServerState.COMPLETE
    flat.policy.complete_retrain.assert_called_once_with(FAMILY)
    assert_logged(caplog.text, "cutover_complete")


def test_a_client_failing_a_round_fails_the_process_and_deletes_every_subscription(flat, caplog):
    caplog.set_level(logging.INFO)
    flat.world.clients[CLIENT_B].patch_status = 503

    process = flat.run()

    assert process.state is FLServerState.FAILED
    assert process.completed_rounds == 0
    assert "failed at participants" in process.failure
    flat.publication.publish.assert_not_called()
    assert [client.deleted for client in flat.world.clients.values()] == [1, 1]
    flat.policy.complete_retrain.assert_called_once_with(FAMILY)
    assert_logged(caplog.text, "process_started", "preparation_complete", "process_failed")


# (base, candidate) absolute error sums over 10 actual units, per Client; WAPE = error / 10.
@pytest.mark.parametrize(
    ("errors", "enforce", "state", "reasons"),
    [
        pytest.param(
            {CLIENT_A: (2.0, 5.0), CLIENT_B: (5.0, 2.0)},
            True,
            FLServerState.VALIDATION_REJECTED,
            ("triggering_scope_not_improved", "aggregate_not_improved"),
            id="trigger scope not improved, gate enforced",
        ),
        pytest.param(
            {CLIENT_A: (9.0, 1.0), CLIENT_B: (2.0, 4.0)},
            True,
            FLServerState.VALIDATION_REJECTED,
            ("scope_regression_exceeded:scope-b",),
            id="another scope regressed beyond the limit, gate enforced",
        ),
        pytest.param(
            {CLIENT_A: (9.0, 1.0), CLIENT_B: (2.0, 2.1)},
            True,
            FLServerState.CUTOVER_PENDING,
            (),
            id="regression of 0.01 stays within the 0.02 limit",
        ),
        pytest.param(
            {CLIENT_A: (2.0, 5.0), CLIENT_B: (5.0, 2.0)},
            False,
            FLServerState.CUTOVER_PENDING,
            ("triggering_scope_not_improved", "aggregate_not_improved"),
            id="gate only observed, candidate published with its rejection reasons",
        ),
    ],
)
def test_final_validation_gate_decides_between_rejection_and_publication(
    tmp_path, errors, enforce, state, reasons
):
    flat = Flat(
        tmp_path,
        round_count=1,
        final_validation={"enforce_performance_gate": enforce, "max_scope_wape_regression": 0.02},
    )
    try:
        flat.world.validation_errors.update(errors)

        process = flat.run()

        assert process.state is state
        assert process.gate_rejection_reasons == reasons
        assert process.gate_would_accept is (not reasons)
        if state is FLServerState.VALIDATION_REJECTED:
            flat.publication.publish.assert_not_called()
        else:
            (candidate,) = [call.args[0] for call in flat.publication.publish.call_args_list]
            assert candidate.gate_would_accept is (not reasons)
            assert candidate.gate_rejection_reasons == reasons
        # Either way the Clients' subscriptions end with the process.
        assert [client.deleted for client in flat.world.clients.values()] == [1, 1]
    finally:
        flat.close()
