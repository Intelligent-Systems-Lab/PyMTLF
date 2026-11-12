from types import SimpleNamespace
from unittest.mock import Mock

from py_mtlf.config import FederatedLearningSettings, FLServerSettings, OrchestrationSettings
from py_mtlf.core.accuracy_policy import RetrainIntent, ScopeReference
from py_mtlf.core.fl_experiment import FLExperimentRegistry
from py_mtlf.core.fl_flat import FlatFLCoordinator
from py_mtlf.core.fl_server import FLProcess, FLServerEngine, FLServerState

SERVER_ID = "00000000-0000-4000-8000-000000000001"
CLIENT_A_ID = "00000000-0000-4000-8000-000000000301"
CLIENT_B_ID = "00000000-0000-4000-8000-000000000302"
FAMILY_ID = "ue-communication-default"


def catalog():
    value = Mock()
    value.current.return_value = SimpleNamespace(
        model_id=1,
        descriptor=SimpleNamespace(
            event="UE_COMMUNICATION",
            event_filter={},
            target_ue={"intGroupIds": ["group-a"]},
        ),
    )
    return value


def context():
    value = Mock()
    value.get.return_value = SimpleNamespace(
        nf_instance_id=SERVER_ID, internal_api_root="http://go-internal.example"
    )
    return value


def monitor_scope(scope_key: str, consumer_id: str) -> ScopeReference:
    return ScopeReference(
        scope_key=scope_key,
        consumer_id=consumer_id,
        model_ids=(1,),
        ml_event="UE_COMMUNICATION",
        ml_event_filter={},
        target_ue=None,
    )


def intent_for(*scopes: ScopeReference) -> RetrainIntent:
    return RetrainIntent(
        family_key=FAMILY_ID,
        triggering_scope_key=scopes[0].scope_key,
        active_scope_keys=tuple(scope.scope_key for scope in scopes),
        active_scopes=scopes,
        created_at=Mock(),
    )


def process_for(execution):
    return FLProcess(
        process_id="process-1",
        intent=None,
        execution=execution,
    )


def test_monitor_degradation_preserves_cutover_and_trigger_scope_separately():
    scopes = (
        ScopeReference(
            scope_key="scope-a",
            consumer_id=CLIENT_A_ID,
            model_ids=(1,),
            ml_event="UE_COMMUNICATION",
            ml_event_filter={
                "networkArea": {
                    "tais": [
                        {
                            "plmnId": {"mcc": "466", "mnc": "92"},
                            "tac": "001101",
                        }
                    ]
                }
            },
            target_ue=None,
        ),
        ScopeReference(
            scope_key="scope-b",
            consumer_id=CLIENT_B_ID,
            model_ids=(1,),
            ml_event="UE_COMMUNICATION",
            ml_event_filter={
                "networkArea": {
                    "tais": [
                        {
                            "plmnId": {"mcc": "466", "mnc": "92"},
                            "tac": "001102",
                        }
                    ]
                }
            },
            target_ue=None,
        ),
    )
    intent = RetrainIntent(
        family_key=FAMILY_ID,
        triggering_scope_key="scope-a",
        active_scope_keys=("scope-a", "scope-b"),
        active_scopes=scopes,
        created_at=Mock(),
    )
    policy = Mock()
    policy.take_intents.return_value = (intent,)
    server = Mock()
    server.start_flat.side_effect = process_for
    coordinator = FlatFLCoordinator(
        orchestration=OrchestrationSettings(
            mode="flat",
            participant_source="monitor_scopes",
        ),
        server=server,
        policy=policy,
        catalog=catalog(),
        terminal_status_ttl_seconds=60,
    )

    coordinator.accept_policy_intents()

    execution = server.start_flat.call_args.args[0]
    assert execution.required_cutover_scope_keys == ("scope-a", "scope-b")
    assert execution.triggering_scope_key == "scope-a"
    assert tuple(
        item.participant_nf_instance_id
        for item in execution.participant_selection.participants
    ) == (CLIENT_A_ID, CLIENT_B_ID)

    policy.reset_mock()
    coordinator.accept_policy_intents()
    policy.discard_intents.assert_called_once_with()
    policy.take_intents.assert_not_called()


def test_degradation_admission_failure_releases_policy_ownership_once(tmp_path):
    participant = ScopeReference(
        scope_key="scope-a",
        consumer_id=CLIENT_A_ID,
        model_ids=(1,),
        ml_event="UE_COMMUNICATION",
        ml_event_filter={
            "networkArea": {
                "tais": [
                    {
                        "plmnId": {"mcc": "466", "mnc": "92"},
                        "tac": "001101",
                    }
                ]
            }
        },
        target_ue=None,
    )
    intent = RetrainIntent(
        family_key=FAMILY_ID,
        triggering_scope_key=participant.scope_key,
        active_scope_keys=(participant.scope_key,),
        active_scopes=(participant,),
        created_at=Mock(),
    )
    policy = Mock()
    policy.take_intents.return_value = (intent,)
    registry = FLExperimentRegistry()
    registry.reserve_client("upper-subscription", "upper-correlation")
    server = FLServerEngine(
        FederatedLearningSettings(workspace_root=tmp_path),
        FLServerSettings(),
        context(),
        policy,
        catalog(),
        Mock(),
        Mock(),
        client=Mock(),
        experiments=registry,
    )
    coordinator = FlatFLCoordinator(
        orchestration=OrchestrationSettings(
            mode="flat",
            participant_source="monitor_scopes",
        ),
        server=server,
        policy=policy,
        catalog=catalog(),
        terminal_status_ttl_seconds=60,
    )
    try:
        coordinator.accept_policy_intents()

        policy.complete_retrain.assert_called_once_with(FAMILY_ID)
    finally:
        server.close()


def test_failed_process_latches_later_degradation_intents():
    server = Mock()
    process = FLProcess(process_id="process-1", intent=None)
    server.start_flat.return_value = process
    policy = Mock()
    policy.take_intents.return_value = (intent_for(monitor_scope("scope-a", CLIENT_A_ID)),)
    coordinator = FlatFLCoordinator(
        orchestration=OrchestrationSettings(mode="flat", participant_source="monitor_scopes"),
        server=server,
        policy=policy,
        catalog=catalog(),
        terminal_status_ttl_seconds=5,
    )
    coordinator.accept_policy_intents()
    process.state = FLServerState.FAILED
    policy.reset_mock()

    coordinator.accept_policy_intents()

    policy.discard_intents.assert_called_once_with()
    policy.take_intents.assert_not_called()
