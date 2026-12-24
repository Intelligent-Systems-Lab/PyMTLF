"""The flat top-level request (B): degradation intents, monitored scopes, final validation, cutover.

The Clients, Go, NRF and ADRF are the fakes of fl_server_world; the coordinator, the monitor-scope
planner, the procedure and the final validation run as they are. Expectations are B's: the
ml-status log lines, the plain Rel-18 messages and the order of validation, publication and
cutover.
"""

import logging
import re
import threading
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fl_client_world import IMAGE_EVENT
from fl_coordinator_rig import DEGRADATION_NONE, FAMILY, Rig
from fl_server_world import CLIENT_A, CLIENT_B, ROOT, SAMPLES, wait_until
from harness_log_lines import assert_logged

from py_mtlf.core.accuracy_policy import RetrainIntent, ScopeReference
from py_mtlf.core.fl.coordinator import ClosedLoopHooks
from py_mtlf.core.fl.final_validation import FinalValidation
from py_mtlf.core.fl.monitor_planner import MonitorScopePlanner
from py_mtlf.core.fl.participant import FLProcedureState

TAI = {"tais": [{"plmnId": {"mcc": "466", "mnc": "92"}, "tac": "000001"}]}


def scopes(*owners: str) -> tuple[ScopeReference, ...]:
    return tuple(
        ScopeReference(
            scope_key=f"scope-{'ab'[index]}",
            consumer_id=owner,
            model_ids=(1,),
            ml_event=IMAGE_EVENT,
            ml_event_filter={"networkArea": TAI},
            target_ue=None,
        )
        for index, owner in enumerate(owners)
    )


def intent(*owners: str) -> RetrainIntent:
    active = scopes(*owners)
    return RetrainIntent(
        family_key=FAMILY,
        triggering_scope_key=active[0].scope_key,
        active_scope_keys=tuple(scope.scope_key for scope in active),
        active_scopes=active,
        created_at=Mock(),
    )


class Flat:
    """B's coordinator with the closed loop around it; the policy and publication are mocks."""

    def __init__(
        self,
        tmp_path,
        *,
        round_count: int = 2,
        final_validation=None,
        trigger_delay_seconds: float = 0,
    ) -> None:
        self.policy = Mock()
        self.publication = Mock()
        self.provision_notifications = Mock()
        self.publication.publish.return_value = SimpleNamespace(model_id=2, version_key=(FAMILY, 2))
        self.rig = Rig(
            tmp_path,
            nodes=(CLIENT_A, CLIENT_B),
            round_count=round_count,
            # A fraction of a second, which the configured integer cannot express.
            orchestration=DEGRADATION_NONE.model_copy(
                update={"trigger_delay_seconds": trigger_delay_seconds}
            ),
            planner_for=lambda resolver: lambda request: MonitorScopePlanner(
                resolver, request.scopes
            ),
            closed_loop=self.closed_loop,
            final_validation=final_validation,
        )

    def closed_loop(self, rig: Rig) -> ClosedLoopHooks:
        engine = FinalValidation(
            rig.world.settings,
            rig.world.server_workspace,
            self.policy,
            rig.catalog,
            self.publication,
            self.provision_notifications,
        )
        return ClosedLoopHooks(self.policy, engine.conclude, engine.mark_scope_adopted)

    @property
    def coordinator(self):
        return self.rig.coordinator

    def trigger(self, *owners: str) -> str:
        """Deliver a degradation intent; return the request it started."""
        self.policy.take_intents.return_value = (intent(*(owners or (CLIENT_A, CLIENT_B))),)
        self.coordinator.accept_policy_intents()
        wait_until(lambda: self.rig.requests)
        return self.rig.requests[-1].request_id

    def run(self, *owners: str):
        request_id = self.trigger(*owners)
        return self.rig.wait(request_id)

    def close(self) -> None:
        self.rig.close()


@pytest.fixture
def flat(tmp_path):
    value = Flat(tmp_path)
    yield value
    value.close()


def test_two_rounds_and_a_validation_round_are_delivered_through_adrf_then_published(flat, caplog):
    caplog.set_level(logging.INFO)
    world = flat.rig.world

    status = flat.run()

    assert status.state is FLProcedureState.CUTOVER_PENDING
    assert status.completed_rounds == 2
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
        # A plain Rel-18 edge: no candidate field in any message.
        (create,) = world.clients[nf_id].creates
        assert create["suppFeats"] == "0"
        assert "flTopology" not in create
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
    assert flat.coordinator.cutover_adopted(FAMILY, 2, "scope-a")
    done = flat.coordinator.get(flat.rig.requests[0].request_id)
    assert done.state is FLProcedureState.COMPLETE
    flat.policy.complete_retrain.assert_called_once_with(FAMILY)
    assert_logged(caplog.text, "cutover_complete")


def test_a_client_failing_a_round_fails_the_process_and_deletes_every_subscription(flat, caplog):
    caplog.set_level(logging.INFO)
    flat.rig.world.clients[CLIENT_B].patch_status = 503

    status = flat.run()

    assert status.state is FLProcedureState.FAILED
    assert status.completed_rounds == 0
    assert status.failure_cause == "ROUND_FAILED"
    flat.publication.publish.assert_not_called()
    assert [client.deleted for client in flat.rig.world.clients.values()] == [1, 1]
    flat.policy.complete_retrain.assert_called_once_with(FAMILY)
    assert_logged(caplog.text, "process_started", "preparation_complete", "process_failed")


# (base, candidate) absolute error sums over 10 actual units, per Client; WAPE = error / 10.
@pytest.mark.parametrize(
    ("errors", "enforce", "state", "reasons"),
    [
        pytest.param(
            {CLIENT_A: (2.0, 5.0), CLIENT_B: (5.0, 2.0)},
            True,
            FLProcedureState.VALIDATION_REJECTED,
            ("triggering_scope_not_improved", "aggregate_not_improved"),
            id="trigger scope not improved, gate enforced",
        ),
        pytest.param(
            {CLIENT_A: (9.0, 1.0), CLIENT_B: (2.0, 4.0)},
            True,
            FLProcedureState.VALIDATION_REJECTED,
            ("scope_regression_exceeded:scope-b",),
            id="another scope regressed beyond the limit, gate enforced",
        ),
        pytest.param(
            {CLIENT_A: (9.0, 1.0), CLIENT_B: (2.0, 2.1)},
            True,
            FLProcedureState.CUTOVER_PENDING,
            (),
            id="regression of 0.01 stays within the 0.02 limit",
        ),
        pytest.param(
            {CLIENT_A: (2.0, 5.0), CLIENT_B: (5.0, 2.0)},
            False,
            FLProcedureState.CUTOVER_PENDING,
            ("triggering_scope_not_improved", "aggregate_not_improved"),
            id="gate only observed, candidate published with its rejection reasons",
        ),
    ],
)
def test_final_validation_gate_decides_between_rejection_and_publication(
    tmp_path, errors, enforce, state, reasons
):
    gate = {"enforce_performance_gate": enforce, "max_scope_wape_regression": 0.02}
    flat = Flat(tmp_path, round_count=1, final_validation=gate)
    try:
        flat.rig.world.validation_errors.update(errors)

        status = flat.run()

        assert status.state is state
        if state is FLProcedureState.VALIDATION_REJECTED:
            flat.publication.publish.assert_not_called()
        else:
            (candidate,) = [call.args[0] for call in flat.publication.publish.call_args_list]
            assert candidate.gate_would_accept is (not reasons)
            assert candidate.gate_rejection_reasons == reasons
        # Either way the Clients' subscriptions end with the process.
        assert [client.deleted for client in flat.rig.world.clients.values()] == [1, 1]
    finally:
        flat.close()


def test_a_degradation_intent_while_a_process_runs_is_discarded_and_extra_intents_released(flat):
    release = threading.Event()
    flat.rig.world.clients[CLIENT_A].on_patch = lambda patch: release.wait(30)
    first, second = intent(CLIENT_A, CLIENT_B), intent(CLIENT_A, CLIENT_B)
    flat.policy.take_intents.return_value = (first, second)
    flat.coordinator.accept_policy_intents()
    wait_until(lambda: flat.rig.requests)

    # Only the first intent started; the second is released at once.
    flat.policy.complete_retrain.assert_called_once_with(FAMILY)
    flat.policy.reset_mock()
    flat.coordinator.accept_policy_intents()

    flat.policy.discard_intents.assert_called_once_with()
    flat.policy.take_intents.assert_not_called()
    release.set()
    flat.rig.wait(flat.rig.requests[0].request_id)


def test_a_failed_process_latches_later_degradation_intents(flat):
    flat.rig.world.clients[CLIENT_B].create_status = 403
    assert flat.run().state is FLProcedureState.FAILED
    flat.policy.reset_mock()

    flat.coordinator.accept_policy_intents()

    flat.policy.discard_intents.assert_called_once_with()
    flat.policy.take_intents.assert_not_called()


def test_an_intent_that_cannot_be_accepted_releases_policy_ownership_and_latches(flat):
    flat.policy.take_intents.return_value = (
        RetrainIntent(
            family_key="missing-family",
            triggering_scope_key="scope-a",
            active_scope_keys=("scope-a",),
            active_scopes=scopes(CLIENT_A),
            created_at=Mock(),
        ),
    )

    flat.coordinator.accept_policy_intents()

    flat.policy.complete_retrain.assert_called_once_with("missing-family")
    flat.policy.reset_mock()
    flat.coordinator.accept_policy_intents()
    flat.policy.discard_intents.assert_called_once_with()


def test_the_first_profile_needs_two_distinct_clients(flat):
    status = flat.run(CLIENT_A)

    assert status.state is FLProcedureState.FAILED
    assert flat.rig.world.clients[CLIENT_A].creates == []


def test_a_scope_whose_owner_the_nrf_does_not_list_ends_as_discovery_failed(flat):
    flat.rig.world.unregistered.add(CLIENT_B)

    status = flat.run()

    assert status.failure_cause == "DISCOVERY_FAILED"
    assert flat.rig.world.clients[CLIENT_A].creates == []


def test_a_cutover_completed_while_the_clients_are_deleted_still_completes_the_request(
    flat, caplog
):
    caplog.set_level(logging.INFO)
    flat.publication.mark_scope_adopted.return_value = True
    adopted = []

    def adopt_before_the_request_returns() -> None:
        # The last scope adopts the published model while the coordinator is still closing
        # the procedure, before the request has been marked as waiting for its cutover.
        if not adopted:
            adopted.append(flat.coordinator.cutover_adopted(FAMILY, 2, "scope-a"))

    flat.rig.world.clients[CLIENT_A].on_delete = adopt_before_the_request_returns

    request_id = flat.trigger()
    flat.policy.take_intents.return_value = ()
    wait_until(lambda: "Federated process finished" in caplog.text)

    assert adopted == [True]
    assert flat.coordinator.get(request_id).state is FLProcedureState.COMPLETE
    flat.policy.complete_retrain.assert_called_once_with(FAMILY)
    # Nothing is left active, so the next degradation intent is taken, not discarded.
    flat.coordinator.accept_policy_intents()
    flat.policy.discard_intents.assert_not_called()


def test_a_client_failing_the_last_round_ends_the_process_before_validation(flat):
    client = flat.rig.world.clients[CLIENT_B]

    def fail_the_last_round(patch: dict) -> None:
        client.patch_status = 503 if patch["roundInd"] == 1 else 204

    client.on_patch = fail_the_last_round

    status = flat.run()

    assert status.state is FLProcedureState.FAILED
    assert status.completed_rounds == 1
    flat.publication.publish.assert_not_called()
    for nf_id in ROOT:
        assert [patch.get("mLAccChkFlg") for patch in flat.rig.world.patches(nf_id)] == [
            None,
            None,
        ]
    assert len(flat.rig.world.adrf_requests("POST")) == 2
    assert [client.deleted for client in flat.rig.world.clients.values()] == [1, 1]


def accept(flat, caplog) -> str:
    """Deliver a degradation intent and return the accepted request, which may still wait."""
    caplog.set_level(logging.INFO)
    flat.policy.take_intents.return_value = (intent(CLIENT_A, CLIENT_B),)
    flat.coordinator.accept_policy_intents()
    return re.search(r"Accepted FL request request_id=(\S+)", caplog.text).group(1)


def test_an_accepted_degradation_waits_before_preparing(tmp_path, caplog):
    flat = Flat(tmp_path, round_count=1, trigger_delay_seconds=0.5)
    try:
        accepted_at = datetime.now(UTC)
        request_id = accept(flat, caplog)
        flat.policy.reset_mock()

        # A second degradation during the wait is discarded as one during training is.
        flat.coordinator.accept_policy_intents()
        assert flat.coordinator.get(request_id).state is FLProcedureState.ACCEPTED
        assert flat.rig.world.clients[CLIENT_A].creates == []
        flat.policy.discard_intents.assert_called_once_with()
        flat.policy.take_intents.assert_not_called()

        assert flat.rig.wait(request_id).state is FLProcedureState.CUTOVER_PENDING
    finally:
        flat.close()
    # The data window is the one up to the end of the wait, not up to the degradation.
    (create,) = flat.rig.world.clients[CLIENT_A].creates
    (window,) = create["mLModelTrainInfos"][0]["dataAvReq"]["timeWindows"]
    assert datetime.fromisoformat(window["stopTime"]) - accepted_at >= timedelta(seconds=0.5)


def test_closing_ends_the_wait_after_a_degradation(tmp_path, caplog):
    flat = Flat(tmp_path, trigger_delay_seconds=3600)
    request_id = accept(flat, caplog)

    started = time.monotonic()
    flat.close()

    assert time.monotonic() - started < 5
    status = flat.coordinator.get(request_id)
    assert status.state is FLProcedureState.FAILED
    assert status.failure_cause == "SHUTDOWN"
    assert flat.rig.world.clients[CLIENT_A].creates == []
    flat.policy.complete_retrain.assert_called_once_with(FAMILY)
