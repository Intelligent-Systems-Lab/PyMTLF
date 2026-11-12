import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from nwdaf_context import context_client, go_api

from py_mtlf.clients.adrf import AdrfModelClient
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.round_model_adrf import (
    AdrfModelTransport,
    RoundModelDistributionError,
    RoundModelTransports,
    UrlModelTransport,
)
from py_mtlf.wire.ml_model import MLModelAdrf
from py_mtlf.wire.private import SelectedTarget

ROOT_ID = "11111111-1111-4111-8111-111111111111"
ADRF_ID = "22222222-2222-4222-8222-222222222222"
BRANCH_A = "33333333-3333-4333-8333-333333333333"
BRANCH_B = "44444444-4444-4444-8444-444444444444"
LEAF_A = "55555555-5555-4555-8555-555555555555"
DIGEST = "a" * 64


def _context():
    return context_client(
        nf_instance_id=ROOT_ID,
        api_root="http://root.example",
    )


def _target():
    return SelectedTarget(
        nfInstanceId=ADRF_ID,
        nfServiceInstanceId="adrf-model",
        serviceName="nadrf-mlmodelmanagement",
        apiRoot="http://adrf.example",
    )


def _artifact():
    return ArtifactMetadata(
        key=DIGEST,
        size_bytes=4096,
        path=Path("/tmp/model.tar.gz"),
        url=f"http://root.example/internal/v1/artifacts/{DIGEST}",
    )


def _record(model_id, consumers, *, store_id="store-a", owner=ROOT_ID):
    return {
        "nfInstanceId": owner,
        "mlModelInfo": [
            {
                "modelUniqueId": model_id,
                "mlFileAddr": {
                    "mLModelUrl": (
                        "http://adrf.example/nadrf-mlmodelmanagement/v1/"
                        f"mlmodel-store-records/{store_id}/model"
                    )
                },
                "mlStorageSize": 4096,
                "allowConsumerList": [{"nfInstanceId": consumer} for consumer in consumers],
            }
        ],
        "modelStoreResult": {
            "modelUniqueId": model_id,
            "storeResult": "ML_MODEL_FILE_STORED_IN_ADRF",
        },
    }


def _distribution(handler, model_ids):
    resolver = Mock(resolve_model=Mock(return_value=_target()))
    values = iter(model_ids)
    distribution = AdrfModelTransport(
        resolver,
        _context(),
        AdrfModelClient(go_api(handler), 30),
        model_id_source=lambda: next(values),
    )
    return distribution, resolver


def test_round_model_is_stored_retrieved_and_deleted_through_the_go_proxy():
    requests: list[httpx.Request] = []
    current_consumers = [BRANCH_A, LEAF_A]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal current_consumers
        requests.append(request)
        if request.method == "POST":
            body = json.loads(request.content)
            assert body["nfInstanceId"] == ROOT_ID
            assert body["mlModelInfo"][0]["modelUniqueId"] == 73
            assert body["mlModelInfo"][0]["mlFileAddr"] == {"mLModelUrl": _artifact().url}
            assert body["mlModelInfo"][0]["allowConsumerList"] == [
                {"nfInstanceId": BRANCH_A},
                {"nfInstanceId": LEAF_A},
            ]
            return httpx.Response(
                201,
                request=request,
                headers={
                    "Location": (
                        "http://adrf.example/nadrf-mlmodelmanagement/v1/"
                        "mlmodel-store-records/store-a"
                    )
                },
                json=_record(73, current_consumers),
            )
        if request.method == "GET":
            return httpx.Response(200, request=request, json=_record(73, current_consumers))
        return httpx.Response(204, request=request)

    distribution, resolver = _distribution(handler, [73])
    stored = distribution.deliver(
        ml_correlation_id="procedure-a",
        round_indicator=1,
        ml_event="X_IMAGE_CLASSIFICATION",
        artifact=_artifact(),
        allowed_consumer_ids=[LEAF_A, BRANCH_A, LEAF_A],
    )

    assert stored.event == "X_IMAGE_CLASSIFICATION"
    assert stored.model_unique_id == 73
    assert stored.model_adrf == MLModelAdrf(adrfId=ADRF_ID, storTransId="store-a")
    assert stored.model_file_address is None

    retrieved = distribution.retrieve(
        reference=stored.model_adrf,
        model_unique_id=73,
        consumer_nf_instance_id=BRANCH_A,
    )
    assert retrieved.model_url.endswith("/store-a/model")
    assert retrieved.model_size == 4096

    distribution.release("procedure-a", 1)
    assert distribution.snapshot() == ()
    records = "/nadrf-mlmodelmanagement/v1/mlmodel-store-records"
    assert [(request.method, request.url.path) for request in requests] == [
        ("POST", records),
        ("GET", records),
        ("DELETE", f"{records}/store-a"),
    ]
    assert requests[1].url.params["store-trans-id"] == "store-a"
    assert {request.headers["X-NWDAF-Target-Api-Root"] for request in requests} == {
        "http://adrf.example"
    }
    assert resolver.resolve_model.call_args_list[-1].args == (ADRF_ID,)


def test_model_id_collision_retries_only_against_active_round_records():
    def handler(request: httpx.Request) -> httpx.Response:
        model_id = json.loads(request.content)["mlModelInfo"][0]["modelUniqueId"]
        store_id = f"store-{model_id}"
        return httpx.Response(
            201,
            request=request,
            headers={
                "Location": (
                    "http://adrf.example/nadrf-mlmodelmanagement/v1/"
                    f"mlmodel-store-records/{store_id}"
                )
            },
            json=_record(model_id, [BRANCH_A], store_id=store_id),
        )

    distribution, _ = _distribution(handler, [11, 11, 12])
    first, second = (
        distribution.deliver(
            ml_correlation_id="procedure-a",
            round_indicator=round_indicator,
            ml_event="UE_COMMUNICATION",
            artifact=_artifact(),
            allowed_consumer_ids=[BRANCH_A],
        )
        for round_indicator in (1, 2)
    )

    assert first.model_unique_id == 11
    assert second.model_unique_id == 12


@pytest.mark.parametrize(
    ("mutation", "status"),
    [("store", 500), ("retrieve", 404), ("delete", 500)],
)
def test_round_model_failure_does_not_claim_success(mutation, status):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                201 if mutation != "store" else status,
                request=request,
                headers={
                    "Location": (
                        "http://adrf.example/nadrf-mlmodelmanagement/v1/"
                        "mlmodel-store-records/store-a"
                    )
                },
                json=_record(9, [BRANCH_A]),
            )
        if request.method == "GET":
            return httpx.Response(
                status if mutation == "retrieve" else 200,
                request=request,
                json=_record(9, [BRANCH_A]),
            )
        return httpx.Response(status if mutation == "delete" else 204, request=request)

    distribution, _ = _distribution(handler, [9])

    def deliver():
        return distribution.deliver(
            ml_correlation_id="procedure-a",
            round_indicator=1,
            ml_event="UE_COMMUNICATION",
            artifact=_artifact(),
            allowed_consumer_ids=[BRANCH_A],
        )

    if mutation == "store":
        with pytest.raises(RoundModelDistributionError, match="store returned status"):
            deliver()
        assert distribution.snapshot() == ()
        return

    stored = deliver()
    if mutation == "retrieve":

        def operation():
            return distribution.retrieve(
                reference=stored.model_adrf,
                model_unique_id=stored.model_unique_id,
                consumer_nf_instance_id=BRANCH_A,
            )

    else:

        def operation():
            return distribution.release("procedure-a", 1)

    with pytest.raises(RoundModelDistributionError):
        operation()
    assert len(distribution.snapshot()) == 1


def test_retrieval_requires_exact_adrf_and_allowed_consumer():
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, request=request, json=_record(4, [BRANCH_A]))

    distribution, resolver = _distribution(handler, [4])
    resolver.resolve_model.return_value = None
    with pytest.raises(RoundModelDistributionError, match="resolved exactly"):
        distribution.retrieve(
            reference=MLModelAdrf(adrfId=ADRF_ID, storTransId="store-a"),
            model_unique_id=4,
            consumer_nf_instance_id=BRANCH_A,
        )
    assert requests == 0

    resolver.resolve_model.return_value = _target()
    with pytest.raises(RoundModelDistributionError, match="inconsistent record"):
        distribution.retrieve(
            reference=MLModelAdrf(adrfId=ADRF_ID, storTransId="store-a"),
            model_unique_id=4,
            consumer_nf_instance_id=BRANCH_B,
        )


def test_transport_is_adrf_only_when_nrf_lists_an_adrf_with_model_storage():
    adrf = AdrfModelTransport(Mock(), _context(), Mock())
    resolver = Mock()
    transports = RoundModelTransports(resolver, adrf)

    resolver.resolve_model.return_value = _target()
    assert transports.select() is adrf

    resolver.resolve_model.return_value = None
    assert isinstance(transports.select(), UrlModelTransport)

    resolver.resolve_model.side_effect = RuntimeError("NRF is down")
    with pytest.raises(RuntimeError):
        transports.select()


def test_url_transport_points_the_participants_at_the_server_artifact():
    reference = UrlModelTransport().deliver(
        ml_correlation_id="procedure-a",
        round_indicator=1,
        ml_event="UE_COMMUNICATION",
        artifact=_artifact(),
        allowed_consumer_ids=[BRANCH_A],
    )
    assert reference.model_adrf is None
    assert str(reference.model_file_address.model_url) == _artifact().url
