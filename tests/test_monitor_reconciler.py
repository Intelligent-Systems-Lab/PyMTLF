import json
import threading
from unittest.mock import Mock

import httpx
from nwdaf_context import context_client, go_api
from polling import wait_until

from py_mtlf.clients.model_monitor import ModelMonitorClient
from py_mtlf.core.monitor_reconciler import (
    MonitorSubscriptionEvents,
    MonitorSubscriptionReconciler,
)
from py_mtlf.core.monitor_store import (
    MonitorRegistrationStore,
    MonitorSubscriptionProjectionStore,
)
from py_mtlf.wire.ml_model_monitor import (
    MLModelMonitorRegistration,
)
from py_mtlf.wire.private import SelectedTarget


def resolver() -> Mock:
    return Mock(
        resolve=Mock(
            return_value=SelectedTarget(
                nfInstanceId="11111111-1111-4111-8111-111111111111",
                nfServiceInstanceId="monitor-a",
                serviceName="nnwdaf-mlmodelmonitor",
                apiRoot="http://nwdaf-a.example",
            )
        )
    )


def test_subscription_create_and_delete_follow_the_go_internal_api_example(
    settings,
):
    # Contract section 9.8 (B9): PyMTLF-C subscribes at AnLF-A through Go-C.
    location = (
        "http://127.0.0.1:8080/nnwdaf-mlmodelmonitor/v1/subscriptions/"
        "0d4e8b6a-3f2c-4a1e-8b7d-6c5e4f3a2b1c"
    )
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "DELETE":
            return httpx.Response(204, headers={"X-NWDAF-Response-Source": "PEER"})
        return httpx.Response(
            201,
            headers={"Location": location, "X-NWDAF-Response-Source": "PEER"},
            content=request.content,
        )

    state_lock = threading.RLock()
    registrations = MonitorRegistrationStore(state_lock)
    subscriptions = MonitorSubscriptionProjectionStore(state_lock)
    registration = registrations.create(
        MLModelMonitorRegistration(
            consumerId="11111111-1111-4111-8111-111111111111",
            modelId=1,
            mLEvent="UE_COMMUNICATION",
        )
    )
    target = SelectedTarget(
        nfInstanceId="11111111-1111-4111-8111-111111111111",
        nfServiceInstanceId="monitor-a",
        serviceName="nnwdaf-mlmodelmonitor",
        apiRoot="http://127.0.0.1:8080",
    )
    reconciler = MonitorSubscriptionReconciler(
        settings.model_monitor,
        context_client(
            nf_instance_id="33333333-3333-4333-8333-333333333333",
            api_root="http://127.0.0.1:8280",
            mtlf_endpoint="http://127.0.0.1:9292",
        ),
        registrations,
        subscriptions,
        Mock(resolve=Mock(return_value=target)),
        ModelMonitorClient(go_api(handler, "http://127.0.0.1:8290"), 30),
        state_lock,
    )

    subscription_id = "0d4e8b6a-3f2c-4a1e-8b7d-6c5e4f3a2b1c"
    reconciler.open()
    try:
        wait_until(lambda: reconciler.owns(registration.registration_id, subscription_id))
        registrations.delete(registration.registration_id)
        reconciler.refresh()
        wait_until(lambda: len(requests) == 2 and not subscriptions.snapshot())
    finally:
        reconciler.shutdown()

    create, delete = requests
    body = json.loads(create.content)
    assert (create.method, str(create.url)) == (
        "POST",
        "http://127.0.0.1:8290/nnwdaf-mlmodelmonitor/v1/subscriptions",
    )
    assert create.headers["X-NWDAF-Target-Api-Root"] == "http://127.0.0.1:8080"
    assert body["modelIds"] == [1]
    assert body["notificationUri"] == (
        f"http://127.0.0.1:9292/callbacks/monitor/{body['notifCorrId']}"
    )
    assert (delete.method, str(delete.url)) == (
        "DELETE",
        f"http://127.0.0.1:8290/nnwdaf-mlmodelmonitor/v1/subscriptions/{subscription_id}",
    )
    assert delete.headers["X-NWDAF-Target-Api-Root"] == "http://127.0.0.1:8080"
    assert subscriptions.snapshot() == ()


def test_newer_model_subscription_retires_old_same_scope_before_deregistration(
    settings,
):
    state_lock = threading.RLock()
    registrations = MonitorRegistrationStore(state_lock)
    subscriptions = MonitorSubscriptionProjectionStore(state_lock)
    old = registrations.create(
        MLModelMonitorRegistration(
            consumerId="11111111-1111-4111-8111-111111111111",
            modelId=100,
            mLEvent="UE_COMMUNICATION",
            mLEventFilter={"areaOfInterest": {"tais": [{"plmnId": {"mcc": "001"}}]}},
        )
    )
    created = []
    deleted = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            deleted.append(request.url.path.rsplit("/", 1)[-1])
            return httpx.Response(status_code=204)
        suffix = "old" if not created else "new"
        created.append(json.loads(request.content)["modelIds"])
        return httpx.Response(
            status_code=201,
            headers={
                "Location": (
                    "http://nwdaf-a.example/nnwdaf-mlmodelmonitor/v1/subscriptions/"
                    f"monitor-{suffix}"
                )
            },
            content=request.content,
        )

    reconciler = MonitorSubscriptionReconciler(
        settings.model_monitor,
        context_client(),
        registrations,
        subscriptions,
        resolver(),
        ModelMonitorClient(go_api(handler), 30),
        state_lock,
    )

    reconciler.open()
    try:
        wait_until(lambda: reconciler.owns(old.registration_id, "monitor-old"))
        new = registrations.create(old.representation.model_copy(update={"model_id": 200}))
        reconciler.refresh()
        wait_until(lambda: reconciler.owns(new.registration_id, "monitor-new"))
        wait_until(lambda: not reconciler.owns(old.registration_id, "monitor-old"))
    finally:
        reconciler.shutdown()

    assert created == [[100], [200]]
    assert deleted == ["monitor-old"]
    assert reconciler.snapshot() == {new.registration_id: "monitor-new"}


def test_watchdog_expires_monitor_without_replaying_failed_cleanup(settings):
    state_lock = threading.RLock()
    registrations = MonitorRegistrationStore(state_lock)
    subscriptions = MonitorSubscriptionProjectionStore(state_lock)
    registration = registrations.create(
        MLModelMonitorRegistration(
            consumerId="11111111-1111-4111-8111-111111111111",
            modelId=1,
            mLEvent="UE_COMMUNICATION",
        )
    )
    timed_out = Mock()
    monitor_settings = settings.model_monitor.model_copy(
        update={
            "report_period_seconds": 1,
            "missed_report_threshold": 1,
            "watchdog_grace_seconds": 0,
        }
    )
    deletes = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            deletes.append(request)
            return httpx.Response(status_code=503)
        return httpx.Response(
            status_code=201,
            headers={
                "Location": "http://nwdaf-a.example/nnwdaf-mlmodelmonitor/v1/subscriptions/monitor-a"
            },
            content=request.content,
        )

    reconciler = MonitorSubscriptionReconciler(
        monitor_settings,
        context_client(),
        registrations,
        subscriptions,
        resolver(),
        ModelMonitorClient(go_api(handler), 30),
        state_lock,
        MonitorSubscriptionEvents(timed_out=timed_out),
    )

    reconciler.open()
    try:
        wait_until(lambda: timed_out.called)
    finally:
        reconciler.shutdown()

    assert len(deletes) == 1
    assert registrations.get(registration.registration_id) is None
    assert subscriptions.find_by_id("monitor-a") is None
    assert not reconciler.owns(registration.registration_id, "monitor-a")
    timed_out.assert_called_once_with(registration.representation)
