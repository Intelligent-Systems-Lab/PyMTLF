import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
from nwdaf_context import context_client, go_api
from test_fl_server import BASE_MODEL_JSON, TRAINING, candidate, flat_execution, scope

from py_mtlf.api.ml_model_training import receive_training_notification
from py_mtlf.clients.model_training import ModelTrainingClient
from py_mtlf.config import FederatedLearningSettings, FLServerSettings
from py_mtlf.core.fl_experiment import FLExperimentRegistry
from py_mtlf.core.fl_server import (
    FLServerEngine,
    FLServerState,
    ProtocolPreparationTarget,
)
from py_mtlf.wire.fl_topology import FlTopologyNode
from py_mtlf.wire.ml_model import MLEventNotification
from py_mtlf.wire.ml_model_training import NwdafMLModelTrainNotif


def test_flat_preparation_create_carries_supp_feats(tmp_path):
    first_id = "11111111-1111-4111-8111-111111111111"
    second_id = "22222222-2222-4222-8222-222222222222"
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500, request=request)

    catalog = Mock()
    catalog.current.return_value = SimpleNamespace(
        artifact=Mock(key="a" * 64, url="http://root.example/base.tar.gz"),
        descriptor=Mock(model_interoperability="001122"),
    )
    resolver = Mock()
    resolver.discover.side_effect = (
        (candidate(first_id, "000001"),),
        (candidate(second_id, "000002"),),
    )
    orchestrator = FLServerEngine(
        FederatedLearningSettings(workspace_root=tmp_path),
        FLServerSettings(cleanup={"max_attempts": 1}),
        context_client(),
        Mock(),
        catalog,
        Mock(),
        resolver,
        training=ModelTrainingClient(go_api(handler), 30),
    )
    execution = flat_execution(
        "ue-communication-default",
        (scope("scope-a", "000001", first_id), scope("scope-b", "000002", second_id)),
    )
    try:
        process = orchestrator.start_flat(execution)
        deadline = time.monotonic() + 5
        while process.state is not FLServerState.FAILED and time.monotonic() < deadline:
            time.sleep(0.01)
        assert process.state is FLServerState.FAILED

        creates = [item for item in requests if item.method == "POST"]
        assert creates
        # TS 29.520: the consumer shall supply suppFeats in the create request.
        assert all(json.loads(item.content)["suppFeats"] == "0" for item in creates)
    finally:
        orchestrator.close()


def test_preparation_echo_arriving_before_the_create_response_is_accepted(tmp_path):
    root_id = "11111111-1111-4111-8111-111111111111"
    leaf_id = "22222222-2222-4222-8222-222222222222"
    procedure_id = "99999999-9999-4999-8999-999999999999"
    early_statuses = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204, request=request)
        payload = json.loads(request.content)
        # A fast participant notifies before its 201 reaches the consumer.
        notification = NwdafMLModelTrainNotif.model_validate(
            {
                "notifCorreId": payload["notifCorreId"],
                "mlCorreId": procedure_id,
                "mLModelInfos": payload["mLModelInfos"][:1],
                "flTopologyReport": {"nfInstanceId": leaf_id},
            }
        )
        state = SimpleNamespace(fl_server=orchestrator, experiment_recorder=None)
        reply = receive_training_notification(
            payload["notifCorreId"],
            notification,
            SimpleNamespace(app=SimpleNamespace(state=state)),
        )
        early_statuses.append(reply.status_code)
        return httpx.Response(
            201,
            request=request,
            headers={"Location": f"http://leaf.example{TRAINING}/resource-a"},
            json=payload,
        )

    registry = FLExperimentRegistry()
    orchestrator = FLServerEngine(
        FederatedLearningSettings(workspace_root=tmp_path),
        FLServerSettings(),
        context_client(nf_instance_id=root_id, api_root="http://root.example"),
        Mock(),
        Mock(),
        Mock(),
        Mock(),
        training=ModelTrainingClient(go_api(handler), 30),
        experiments=registry,
    )
    try:
        process = orchestrator.start_protocol_preparation(
            ml_correlation_id=procedure_id,
            reservation_id=registry.reserve_root(procedure_id).reservation_id,
            ml_event="X_IMAGE_CLASSIFICATION",
            ml_event_filter={},
            model_interoperability="pymtlf-image-classification-mnist",
            base_model=MLEventNotification.model_validate(BASE_MODEL_JSON),
            targets=(
                ProtocolPreparationTarget(
                    participant_nf_instance_id=leaf_id,
                    candidate=candidate(leaf_id, "leaf"),
                    topology=FlTopologyNode.model_validate({"nfInstanceId": leaf_id}),
                ),
            ),
        )
        collected = orchestrator.collect_hierarchy_preparation(process.process_id)

        assert early_statuses == [204]
        assert collected.participants[0].notification.fl_topology_report.nf_instance_id == leaf_id
    finally:
        orchestrator.close()
