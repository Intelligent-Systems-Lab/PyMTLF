"""Seed models stored in an ADRF before consumers are told of them.

The app runs as the factory builds it; only the Go behind the HTTP boundary is replaced. It
answers the NWDAF context, NRF discovery of the ADRF and the ADRF's ML model store, and takes
the Model Provision notifications.
"""

import json
import logging
import shutil
import time

import httpx
import pytest
from adrf_fake import search_result
from fastapi.testclient import TestClient
from nwdaf_context import GoContext
from polling import wait_until

import py_mtlf.app
from py_mtlf.app import create_app
from py_mtlf.config import AdrfSettings, ModelProvisionSettings, SeedModelSettings
from py_mtlf.core.artifacts import ArtifactNotFoundError, ArtifactRepository
from py_mtlf.wire.internal_api import (
    ADRF_MODEL_RECORDS_PATH,
    NRF_DISCOVERY_PATH,
    NWDAF_CONTEXT_PATH,
)

ADRF_ID = "22222222-2222-4222-8222-222222222222"
ADRF_ROOT = "http://adrf.example"
RECORDS = f"{ADRF_ROOT}/nadrf-mlmodelmanagement/v1/mlmodel-store-records"
SUBSCRIPTIONS = "/nnwdaf-mlmodelprovision/v1/subscriptions"
REFERENCE = {"adrfId": ADRF_ID, "storTransId": "store-seed"}


class Network:
    def __init__(self) -> None:
        self.adrf_registered = True
        self.store_failures = 0
        self.record: dict | None = None
        self.record_requests: list[httpx.Request] = []
        self.notifications: list[dict] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == NWDAF_CONTEXT_PATH:
            return httpx.Response(200, json=GoContext().payload())
        if path == NRF_DISCOVERY_PATH:
            root = ADRF_ROOT if self.adrf_registered else None
            service = request.url.params["service-names"]
            return httpx.Response(200, json=search_result(service, root))
        if path == ADRF_MODEL_RECORDS_PATH:
            return self.records(request)
        assert path.startswith("/internal/notifications/")
        self.notifications.extend(json.loads(request.content))
        return httpx.Response(204)

    def records(self, request: httpx.Request) -> httpx.Response:
        self.record_requests.append(request)
        if request.method == "GET":
            if self.record is None:
                return httpx.Response(204)
            return httpx.Response(200, json=self.record)
        if self.store_failures:
            self.store_failures -= 1
            return httpx.Response(500)
        record = json.loads(request.content)
        info = record["mlModelInfo"][0]
        info["mlFileAddr"] = {"mLModelUrl": f"{RECORDS}/store-seed/model"}
        record["modelStoreResult"] = {
            "modelUniqueId": info["modelUniqueId"],
            "storeResult": "ML_MODEL_FILE_STORED_IN_ADRF",
        }
        self.record = record
        return httpx.Response(201, headers={"Location": f"{RECORDS}/store-seed"}, json=record)

    def stores(self) -> list[dict]:
        return [json.loads(r.content) for r in self.record_requests if r.method == "POST"]


@pytest.fixture
def network(monkeypatch) -> Network:
    value = Network()
    monkeypatch.setattr(
        py_mtlf.app,
        "http_client",
        lambda timeout: httpx.Client(transport=httpx.MockTransport(value.handle)),
    )
    return value


@pytest.fixture
def seeded(settings, bundle_path):
    """Settings with one seed model that is offered through the ADRF."""
    repository = ArtifactRepository(
        settings.storage.artifact_root, settings.artifact, settings.external_server.base_url
    )
    repository.open()
    seed = SeedModelSettings(
        family_id="ue-communication-default",
        model_id=1,
        artifact_key=repository.publish(bundle_path).key,
        event="UE_COMMUNICATION",
    )
    return settings.model_copy(
        update={
            "model_provision": ModelProvisionSettings(
                seed_models=(seed,), store_seed_models_in_adrf=True
            ),
            "adrf": AdrfSettings(
                retry_initial_backoff_seconds=0.01, retry_max_backoff_seconds=0.02
            ),
        }
    )


def subscribe(client: TestClient, *, immediate: bool) -> dict:
    response = client.post(
        SUBSCRIPTIONS,
        json={
            "mLEventSubscs": [{"mLEvent": "UE_COMMUNICATION", "mLEventFilter": {}}],
            "notifUri": "http://go.internal/provision-callback",
            "notifCorreId": "corr-1",
            "eventReq": {"immRep": immediate},
            "suppFeats": "8",
        },
    )
    assert response.status_code == 201
    return response.json()


def offered(subscription: dict) -> list[tuple]:
    return [
        (item["modelUniqueId"], item.get("mLModelAdrf"), item.get("mLFileAddr"))
        for item in subscription.get("mLEventNotifs", [])
    ]


def test_a_seed_model_is_offered_only_once_it_is_stored_in_the_adrf(network, seeded, caplog):
    network.adrf_registered = False
    network.store_failures = 1

    with TestClient(create_app(seeded)) as client:
        assert offered(subscribe(client, immediate=True)) == []
        subscribe(client, immediate=False)
        wait_until(lambda: "Seed model is not in an ADRF yet" in caplog.text)
        assert network.notifications == []

        network.adrf_registered = True
        # Both subscriptions were made before the model could be offered.
        wait_until(lambda: len(network.notifications) == 2)
        late = subscribe(client, immediate=True)

    assert offered(late) == [(1, REFERENCE, None)]
    for notification in network.notifications:
        (item,) = notification["eventNotifs"]
        assert item["modelUniqueId"] == 1
        assert item["mLModelAdrf"] == REFERENCE
        assert "mLFileAddr" not in item
    failed, stored = network.stores()
    assert failed == stored
    # The consumers of a seed model are not known in advance.
    assert "allowConsumerList" not in stored["mlModelInfo"][0]
    retries = [r for r in caplog.records if r.name == "py_mtlf.core.seed_storage"]
    assert any("returned status 500" in r.getMessage() for r in retries)
    assert all(r.exc_info is None for r in retries if r.levelno == logging.WARNING)


def test_a_restart_keeps_the_reference_without_asking_the_adrf(network, seeded):
    with TestClient(create_app(seeded)):
        wait_until(lambda: network.record is not None)
    network.record_requests.clear()

    with TestClient(create_app(seeded)) as client:
        response = subscribe(client, immediate=True)

    assert offered(response) == [(1, REFERENCE, None)]
    assert network.record_requests == []


def test_a_server_without_state_reuses_the_record_the_adrf_holds(network, seeded):
    with TestClient(create_app(seeded)):
        wait_until(lambda: network.record is not None)
    shutil.rmtree(seeded.model_state.directory)

    with TestClient(create_app(seeded)) as client:
        subscribe(client, immediate=False)
        wait_until(lambda: network.notifications)

    (item,) = network.notifications[0]["eventNotifs"]
    assert item["mLModelAdrf"] == REFERENCE
    assert len(network.stores()) == 1


def test_shutdown_does_not_wait_out_the_retry_backoff(network, seeded):
    network.adrf_registered = False
    slow = seeded.model_copy(
        update={
            "adrf": AdrfSettings(retry_initial_backoff_seconds=60, retry_max_backoff_seconds=60)
        }
    )
    started = time.monotonic()

    with TestClient(create_app(slow)):
        pass

    assert time.monotonic() - started < 30


def test_by_default_the_seed_model_is_served_by_url_and_nothing_is_stored(network, seeded):
    default = seeded.model_copy(
        update={
            "model_provision": ModelProvisionSettings(
                seed_models=seeded.model_provision.seed_models
            )
        }
    )

    with TestClient(create_app(default)) as client:
        response = subscribe(client, immediate=True)

    ((model_id, reference, address),) = offered(response)
    assert (model_id, reference) == (1, None)
    assert address["mLModelUrl"].startswith(default.external_server.base_url)
    assert network.record_requests == []


def test_a_failing_startup_surfaces_its_own_error(network, seeded):
    """The app is closed again although the storage worker never started."""
    (seed,) = seeded.model_provision.seed_models
    provision = seeded.model_provision.model_copy(
        update={"seed_models": (seed.model_copy(update={"artifact_key": "0" * 64}),)}
    )
    broken = seeded.model_copy(update={"model_provision": provision})

    with pytest.raises(ArtifactNotFoundError), TestClient(create_app(broken)):
        pass
