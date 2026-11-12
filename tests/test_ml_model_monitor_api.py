import threading
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from go_stand_in import GoStandIn
from nwdaf_context import context_client, recovering_context_client
from polling import wait_until

from py_mtlf.app import create_app
from py_mtlf.config import AccuracyPolicySettings
from py_mtlf.core.accuracy_policy import AccuracyPolicy
from py_mtlf.wire.ml_model_monitor import (
    MLModelMonitorSubscription,
)


def registration_body() -> dict[str, object]:
    return {
        "consumerId": "11111111-1111-4111-8111-111111111111",
        "modelId": 1,
        "modelAccuInd": True,
        "mLEvent": "UE_COMMUNICATION",
        "mLEventFilter": {},
        "tgtUe": {"intGroupIds": ["group-a"]},
    }


def monitor_subscription() -> MLModelMonitorSubscription:
    return MLModelMonitorSubscription(
        modelIds=[1],
        notificationUri="http://127.0.0.1:9292/callbacks/monitor/corr-a",
        notifCorrId="corr-a",
        modelMetric="ACCURACY",
        mLEvent="UE_COMMUNICATION",
        mLEventFilter={},
        tgtUe={"intGroupIds": ["group-a"]},
    )


class CatalogStub:
    family_key = "ue-communication-default"
    version_key = 1

    def version_key_for_id(self, model_id):
        return model_id

    def family_for_version(self, version_key):
        return self.family_key if version_key == self.version_key else None

    def current(self, family_key):
        if family_key != self.family_key:
            return None
        return type("Current", (), {"version_key": self.version_key})()


def test_registration_resource_uses_standard_create_and_delete_semantics(settings):
    app = create_app(settings, nwdaf_context_client=context_client(api_root="http://go.example"))
    with TestClient(app) as client:
        created = client.post(
            "/nnwdaf-mlmodelmonitor/v1/registrations",
            json=registration_body(),
        )
        deleted = client.delete(created.headers["location"])
        missing = client.delete(created.headers["location"])

    assert created.status_code == 201
    assert created.headers["location"].startswith(
        "http://go.example/nnwdaf-mlmodelmonitor/v1/registrations/"
    )
    assert created.json() == registration_body()
    assert deleted.status_code == 204
    assert missing.status_code == 404
    assert missing.headers["content-type"].startswith("application/problem+json")


def test_registration_is_not_created_when_go_api_root_is_unavailable(settings):
    context, recover = recovering_context_client()
    app = create_app(settings, nwdaf_context_client=context)
    with TestClient(app) as client:
        rejected = client.post("/nnwdaf-mlmodelmonitor/v1/registrations", json=registration_body())
        stored_after_rejection = app.state.monitor_registrations.snapshot()
        recover()
        created = client.post("/nnwdaf-mlmodelmonitor/v1/registrations", json=registration_body())

    assert rejected.status_code == 503
    assert rejected.headers["content-type"].startswith("application/problem+json")
    assert stored_after_rejection == ()
    assert created.status_code == 201
    assert len(app.state.monitor_registrations.snapshot()) == 1


def test_consumer_set_registration_is_rejected_before_resource_creation(settings):
    app = create_app(settings)
    body = registration_body()
    del body["consumerId"]
    body["consumerSetId"] = "monitoring-consumers"

    with TestClient(app) as client:
        response = client.post(
            "/nnwdaf-mlmodelmonitor/v1/registrations",
            json=body,
        )

    assert response.status_code == 503
    assert response.json()["cause"] == "SERVICE_NOT_AVAILABLE"
    assert app.state.monitor_registrations.snapshot() == ()


def test_orphan_monitor_notification_does_not_update_accuracy_policy(settings):
    app = create_app(settings)
    orphan = monitor_subscription()
    app.state.monitor_subscriptions.upsert(
        "orphan-subscription",
        "deleted-registration",
        orphan,
    )
    before = app.state.accuracy_policy.snapshot()

    with TestClient(app) as client:
        response = client.post(
            f"/callbacks/monitor/{orphan.notification_id}",
            json={
                "notifCorrId": orphan.notification_id,
                "modelAccuInfos": [
                    {
                        "modelId": 1,
                        "deviation": 0.9,
                    }
                ],
            },
        )

    assert response.status_code == 404
    assert app.state.accuracy_policy.snapshot() == before


@contextmanager
def active_monitor(settings):
    """An app whose registration has an active subscription at a stand-in for Go.

    Yields the app, a client and the notifCorrId that Go would call back with.
    """
    go = GoStandIn()
    threading.Thread(target=go.serve_forever, daemon=True).start()
    settings = settings.model_copy(
        update={
            "containing_nwdaf": settings.containing_nwdaf.model_copy(
                update={"internal_api_root": go.url}
            )
        }
    )
    app = create_app(settings, nwdaf_context_client=context_client())
    app.state.accuracy_policy = AccuracyPolicy(settings.accuracy_policy, CatalogStub())
    try:
        with TestClient(app) as client:
            created = client.post(
                "/nnwdaf-mlmodelmonitor/v1/registrations", json=registration_body()
            )
            assert created.status_code == 201
            wait_until(lambda: app.state.monitor_subscriptions.snapshot())
            (subscription,) = app.state.monitor_subscriptions.snapshot()
            yield app, client, subscription.representation.notification_id
    finally:
        go.shutdown()
        go.server_close()


def report(client, corr_id: str, deviation: float | None):
    accuracy = {
        "modelId": 1,
        "inferenceNum": 2,
        "monitorInterval": {
            "startTime": "2026-01-01T00:00:00Z",
            "stopTime": "2026-01-01T00:01:30Z",
        },
    }
    if deviation is not None:
        accuracy.update({"deviation": deviation, "modelMetric": "ACCURACY"})
    return client.post(
        f"/callbacks/monitor/{corr_id}",
        json={
            "notifCorrId": corr_id,
            "modelAccuInfos": [accuracy],
            "mLEvent": "UE_COMMUNICATION",
        },
    )


@pytest.mark.harness_logs("accuracy_report_processed")
def test_notification_correlates_subscription_and_updates_policy(settings):
    with active_monitor(settings) as (app, client, corr_id):
        sufficient = report(client, corr_id, 0.1)
        insufficient = report(client, corr_id, None)
        unknown = client.post(
            "/callbacks/monitor/unknown",
            json={
                "notifCorrId": "unknown",
                "modelAccuInfos": [{"modelId": 1}],
            },
        )
        snapshot = app.state.accuracy_policy.snapshot()

    assert sufficient.status_code == 204
    assert insufficient.status_code == 204
    assert snapshot["scope_count"] == 1
    assert snapshot["insufficient_reports"] == 1
    assert unknown.status_code == 404


def test_degradation_without_a_federated_coordinator_discards_the_retrain_intent(settings):
    policy = AccuracyPolicySettings(
        reference_buffer_size=1, min_reference_samples=1, decision_window_size=1, required_hits=1
    )
    with active_monitor(settings.model_copy(update={"accuracy_policy": policy})) as (
        app,
        client,
        corr_id,
    ):
        report(client, corr_id, 0.1)
        degraded = report(client, corr_id, 0.9)
        intents = app.state.accuracy_policy.intents()

    assert degraded.status_code == 204
    assert app.state.fl_coordinator is None
    assert intents == ()
