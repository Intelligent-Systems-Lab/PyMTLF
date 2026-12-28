import json
import threading
import time

import httpx
from conftest import build_bundle
from nwdaf_context import go_api

from py_mtlf.clients.model_provision import ModelProvisionClient
from py_mtlf.config import (
    ModelProvisionSettings,
    NotificationSettings,
    SeedModelSettings,
)
from py_mtlf.core.artifacts import ArtifactRepository
from py_mtlf.core.model_records import AdrfReference
from py_mtlf.core.notification_delivery import ProvisionNotificationDispatcher
from py_mtlf.core.provision_store import ProvisionResourceStore
from py_mtlf.core.seed_catalog import ModelCatalog
from py_mtlf.wire.ml_model import MLModelProvisionSubscription


def wait_until(predicate, timeout: float = 2) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not reached before timeout")


def seeded_state(settings, bundle_path):
    repository = ArtifactRepository(
        settings.storage.artifact_root,
        settings.artifact,
        settings.external_server.base_url,
    )
    repository.open()
    seed = repository.publish(bundle_path)
    catalog = ModelCatalog(
        ModelProvisionSettings(
            seed_models=(
                SeedModelSettings(
                    family_id="ue-communication-default",
                    model_id=1,
                    artifact_key=seed.key,
                    event="UE_COMMUNICATION",
                ),
            ),
        ),
        repository,
    )
    catalog.open()
    store = ProvisionResourceStore(catalog)
    resource = store.create(
        MLModelProvisionSubscription.model_validate(
            {
                "mLEventSubscs": [
                    {
                        "mLEvent": "UE_COMMUNICATION",
                        "mLEventFilter": {},
                    }
                ],
                "notifUri": "http://go.internal/model-update",
                "notifCorreId": "corr-1",
                "suppFeats": "8",
            }
        )
    )
    return repository, seed, catalog, store, resource


def test_retry_coalesces_to_latest_promoted_artifact(
    settings,
    bundle_path,
    tmp_path,
):
    repository, seed, catalog, store, resource = seeded_state(settings, bundle_path)
    candidate_path = tmp_path / "candidate.tar.gz"
    build_bundle(
        candidate_path,
        mutate_manifest={
            "model_generation": 2,
            "model_identity": {"model_unique_id": 2},
        },
    )
    candidate = repository.publish(candidate_path)
    first_started = threading.Event()
    allow_first = threading.Event()
    requests: list[list[dict]] = []
    delivered = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            first_started.set()
            assert allow_first.wait(timeout=2)
            return httpx.Response(503)
        return httpx.Response(204)

    dispatcher = ProvisionNotificationDispatcher(
        NotificationSettings(initial_backoff_seconds=0, max_backoff_seconds=0),
        store,
        catalog,
        ModelProvisionClient(go_api(handler), 30),
        delivered.append,
    )
    dispatcher.open()
    dispatcher.enqueue(resource)
    assert first_started.wait(timeout=2)

    family_key = "ue-communication-default"
    version_key = catalog.restore_reserved_version(family_key, 2)
    promoted = catalog.promote(
        family_key,
        expected_generation=1,
        expected_artifact_key=seed.key,
        version_key=version_key,
        artifact=candidate,
        adrf_reference=AdrfReference(
            adrfInstanceId="00000000-0000-4000-8000-000000000010",
            storeTransId="store-2",
            resourceLocation="http://adrf.example/models/store-2",
        ),
    )
    assert dispatcher.reconcile_family(family_key) == 1
    allow_first.set()
    wait_until(lambda: len(requests) == 2)
    dispatcher.shutdown()

    assert promoted.generation == 2
    assert len(requests) == 2
    latest = requests[-1][0]["eventNotifs"][0]
    assert latest["modelUniqueId"] == 2
    assert latest["mLModelAdrf"] == {
        "adrfId": "00000000-0000-4000-8000-000000000010",
        "storTransId": "store-2",
    }
    assert delivered == [(family_key,)]


def test_deleted_resource_cancels_retry(
    settings,
    bundle_path,
):
    _repository, _seed, catalog, store, resource = seeded_state(
        settings,
        bundle_path,
    )
    attempted = threading.Event()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        assert json.loads(request.content)
        calls += 1
        attempted.set()
        return httpx.Response(503)

    dispatcher = ProvisionNotificationDispatcher(
        NotificationSettings(
            initial_backoff_seconds=1,
            max_backoff_seconds=1,
        ),
        store,
        catalog,
        ModelProvisionClient(go_api(handler), 30),
    )
    dispatcher.open()
    dispatcher.enqueue(resource)
    assert attempted.wait(timeout=2)

    assert store.delete(resource.subscription_id)
    dispatcher.cancel(resource.subscription_id)
    dispatcher.shutdown()

    assert calls == 1


def test_repeated_enqueue_does_not_redeliver_unchanged_model(
    settings,
    bundle_path,
):
    _repository, _seed, catalog, store, resource = seeded_state(
        settings,
        bundle_path,
    )
    requests: list[list[dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(204)

    dispatcher = ProvisionNotificationDispatcher(
        NotificationSettings(),
        store,
        catalog,
        ModelProvisionClient(go_api(handler), 30),
    )
    dispatcher.open()
    dispatcher.enqueue(resource)
    wait_until(lambda: len(requests) == 1)

    dispatcher.enqueue(resource)
    time.sleep(0.05)
    assert len(requests) == 1

    changed_representation = resource.representation.model_copy(
        update={"notification_correlation_id": "corr-2"},
        deep=True,
    )
    changed = store.replace(resource.subscription_id, changed_representation)
    assert changed is not None
    assert changed.revision == resource.revision + 1
    dispatcher.enqueue(changed)
    wait_until(lambda: len(requests) == 2)
    dispatcher.shutdown()


def test_a_model_offered_later_is_delivered_although_another_one_already_was(
    settings, bundle_path, tmp_path
):
    """Two families behind one subscription; their seed models reach the ADRF one at a time."""
    repository = ArtifactRepository(
        settings.storage.artifact_root, settings.artifact, settings.external_server.base_url
    )
    repository.open()
    second_bundle = tmp_path / "second.tar.gz"
    build_bundle(
        second_bundle, mutate_manifest={"model_identity": {"model_unique_id": 2}}
    )
    seeds = (
        SeedModelSettings(
            family_id=f"family-{model_id}",
            model_id=model_id,
            artifact_key=repository.publish(path).key,
            event="UE_COMMUNICATION",
        )
        for model_id, path in ((1, bundle_path), (2, second_bundle))
    )
    catalog = ModelCatalog(
        ModelProvisionSettings(seed_models=tuple(seeds), store_seed_models_in_adrf=True),
        repository,
    )
    catalog.open()
    store = ProvisionResourceStore(catalog)
    store.create(
        MLModelProvisionSubscription.model_validate(
            {
                "mLEventSubscs": [
                    {"mLEvent": "UE_COMMUNICATION", "mLEventFilter": {}, "modelId": model_id}
                    for model_id in (1, 2)
                ],
                "notifUri": "http://go.internal/model-update",
                "notifCorreId": "corr-1",
                "suppFeats": "8",
            }
        )
    )
    delivered: list[list[int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        (notification,) = json.loads(request.content)
        delivered.append([item["modelUniqueId"] for item in notification["eventNotifs"]])
        return httpx.Response(204)

    dispatcher = ProvisionNotificationDispatcher(
        NotificationSettings(), store, catalog, ModelProvisionClient(go_api(handler), 30)
    )
    dispatcher.open()
    for model_id in (1, 2):
        catalog.attach_adrf_reference(
            f"family-{model_id}",
            model_id,
            AdrfReference(
                adrfInstanceId="00000000-0000-4000-8000-000000000010",
                storeTransId=f"store-{model_id}",
                resourceLocation=f"http://adrf.example/models/store-{model_id}",
            ),
        )
        dispatcher.reconcile_family(f"family-{model_id}")
        wait_until(lambda count=model_id: len(delivered) == count)
    dispatcher.shutdown()

    assert delivered == [[1], [1, 2]]
