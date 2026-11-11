import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
from nwdaf_context import context_client
from test_fl_server import candidate, flat_execution, scope

from py_mtlf.config import FederatedLearningSettings, FLServerSettings
from py_mtlf.core.fl_server import FLServerEngine, FLServerState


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
        client=httpx.Client(transport=httpx.MockTransport(handler)),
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
