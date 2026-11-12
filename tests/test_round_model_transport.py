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


RECORDS = "/nadrf-mlmodelmanagement/v1/mlmodel-store-records"


class FakeAdrf:
    """The ADRF behind the Go proxy: it stores what it is sent and answers like TS 29.581."""

    def __init__(self, *, store_status=201, find_status=200, delete_status=204) -> None:
        self.statuses = {"POST": store_status, "GET": find_status, "DELETE": delete_status}
        self.requests: list[httpx.Request] = []
        self.records: dict[str, dict] = {}

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status = self.statuses[request.method]
        if request.method == "POST":
            body = json.loads(request.content)
            store = f"store-{len(self.records) + 1}"
            info = body["mlModelInfo"][0]
            info["mlFileAddr"] = {
                "mLModelUrl": f"http://adrf.example{RECORDS}/{store}/model"
            }
            body["modelStoreResult"] = {
                "modelUniqueId": info["modelUniqueId"],
                "storeResult": "ML_MODEL_FILE_STORED_IN_ADRF",
            }
            self.records[store] = body
            return httpx.Response(
                status,
                request=request,
                headers={"Location": f"http://adrf.example{RECORDS}/{store}"},
                json=body,
            )
        if request.method == "GET":
            record = self.records[request.url.params["store-trans-id"]]
            return httpx.Response(status, request=request, json=record)
        return httpx.Response(status, request=request)

    def methods(self) -> list[tuple[str, str]]:
        return [(request.method, request.url.path) for request in self.requests]


def _transport(adrf: FakeAdrf):
    resolver = Mock(resolve_model=Mock(return_value=_target()))
    transport = AdrfModelTransport(
        resolver, _context(), AdrfModelClient(go_api(adrf.handle), 30)
    )
    return transport, resolver


def _deliver(transport, round_indicator=1, consumers=(LEAF_A, BRANCH_A, LEAF_A)):
    return transport.deliver(
        ml_correlation_id="procedure-a",
        round_indicator=round_indicator,
        ml_event="X_IMAGE_CLASSIFICATION",
        artifact=_artifact(),
        allowed_consumer_ids=consumers,
    )


def test_round_model_is_stored_retrieved_and_deleted_through_the_go_proxy():
    adrf = FakeAdrf()
    transport, resolver = _transport(adrf)

    stored = _deliver(transport)

    (post,) = adrf.requests
    body = json.loads(post.content)
    info = body["mlModelInfo"][0]
    assert body["nfInstanceId"] == ROOT_ID
    assert info["mlFileAddr"] == {"mLModelUrl": _artifact().url}
    assert info["mlStorageSize"] == _artifact().size_bytes
    assert info["allowConsumerList"] == [{"nfInstanceId": BRANCH_A}, {"nfInstanceId": LEAF_A}]
    assert stored.event == "X_IMAGE_CLASSIFICATION"
    assert stored.model_unique_id == info["modelUniqueId"]
    assert stored.model_adrf == MLModelAdrf(adrfId=ADRF_ID, storTransId="store-1")
    assert stored.model_file_address is None

    retrieved = transport.retrieve(
        reference=stored.model_adrf,
        model_unique_id=stored.model_unique_id,
        consumer_nf_instance_id=BRANCH_A,
    )
    assert retrieved.model_url.endswith("/store-1/model")
    assert retrieved.model_size == _artifact().size_bytes

    transport.release("procedure-a", 1)
    assert adrf.methods() == [
        ("POST", RECORDS),
        ("GET", RECORDS),
        ("DELETE", f"{RECORDS}/store-1"),
    ]
    assert adrf.requests[1].url.params["store-trans-id"] == "store-1"
    assert {request.headers["X-NWDAF-Target-Api-Root"] for request in adrf.requests} == {
        "http://adrf.example"
    }
    assert resolver.resolve_model.call_args_list[-1].args == (ADRF_ID,)
    # Released: another delete finds nothing to do.
    transport.release("procedure-a", 1)
    assert len(adrf.requests) == 3


def test_every_round_gets_its_own_record_and_model_id():
    adrf = FakeAdrf()
    transport, _ = _transport(adrf)

    first, second = _deliver(transport, 1), _deliver(transport, 2)

    assert first.model_unique_id != second.model_unique_id
    assert [first.model_adrf.storage_transaction_id, second.model_adrf.storage_transaction_id] == [
        "store-1",
        "store-2",
    ]


@pytest.mark.parametrize(
    ("statuses", "operation"),
    [
        ({"store_status": 500}, "store"),
        ({"find_status": 404}, "retrieve"),
        ({"delete_status": 500}, "delete"),
    ],
)
def test_round_model_failure_does_not_claim_success(statuses, operation):
    adrf = FakeAdrf(**statuses)
    transport, _ = _transport(adrf)

    def run():
        stored = _deliver(transport)
        if operation == "retrieve":
            transport.retrieve(
                reference=stored.model_adrf,
                model_unique_id=stored.model_unique_id,
                consumer_nf_instance_id=LEAF_A,
            )
        elif operation == "delete":
            transport.release("procedure-a", 1)

    with pytest.raises(RoundModelDistributionError):
        run()


def test_retrieval_requires_exact_adrf_and_allowed_consumer():
    adrf = FakeAdrf()
    transport, resolver = _transport(adrf)
    stored = _deliver(transport, consumers=[BRANCH_A])
    adrf.requests.clear()

    resolver.resolve_model.return_value = None
    with pytest.raises(RoundModelDistributionError, match="resolved exactly"):
        transport.retrieve(
            reference=stored.model_adrf,
            model_unique_id=stored.model_unique_id,
            consumer_nf_instance_id=BRANCH_A,
        )
    assert adrf.requests == []

    resolver.resolve_model.return_value = _target()
    with pytest.raises(RoundModelDistributionError, match="inconsistent record"):
        transport.retrieve(
            reference=stored.model_adrf,
            model_unique_id=stored.model_unique_id,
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
