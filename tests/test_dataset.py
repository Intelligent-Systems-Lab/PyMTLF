"""Training-data retrieval for tgtRepUe (D20): UDM expansion, ADRF retrieval, scope filtering.

Expected requests come from the backend interaction contract (sections 9.1, 9.2, 9.4): standard
paths on the Go internal API with X-NWDAF-Target-Api-Root; the retrieval notificationURI points
at this backend's external listener and Go does not rewrite it.
"""

import threading

import httpx
from adrf_fake import (
    ADRF,
    AREA_1,
    AREA_2,
    GO,
    NOTIFICATION_URI,
    RETRIEVAL,
    UDM,
    FakeGo,
    intent_for,
    new_coordinator,
    run_external,
    scope_for,
    three_ue_fake,
)
from fastapi.testclient import TestClient
from nwdaf_context import context_client

from py_mtlf.app import create_app, create_external_app
from py_mtlf.config import AccuracyPolicySettings
from py_mtlf.core.accuracy_policy import AccuracyPolicy
from py_mtlf.core.dataset import DatasetJobState
from py_mtlf.wire.ml_model_monitor import (
    MLModelMonitorNotification,
    MLModelMonitorRegistration,
    MLModelMonitorSubscription,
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


def test_tgt_rep_ue_group_is_expanded_and_retrieved_from_adrf_by_supi_and_time_window():
    fake = three_ue_fake()
    coordinator = new_coordinator(fake)
    intent = intent_for(scope_for({"intGroupIds": ["group-G"]}, {"networkArea": AREA_1}))

    job = run_external(coordinator, intent)

    assert job.state is DatasetJobState.READY
    udm_lookup = fake.requests_to("GET", "/nudm-sdm/v2/group-data/group-identifiers")[0]
    assert dict(udm_lookup.url.params) == {"int-group-id": "group-G", "ue-id-ind": "true"}
    assert udm_lookup.headers["X-NWDAF-Target-Api-Root"] == UDM
    assert str(udm_lookup.url).startswith(GO + "/nudm-sdm/v2/")
    adrf_discovery = [
        r for r in fake.requests if r.url.params.get("service-names") == "nadrf-datamanagement"
    ]
    assert adrf_discovery[0].url.params["target-nf-type"] == "ADRF"
    subscriptions = fake.requests_to("POST", RETRIEVAL)
    assert len(subscriptions) == 3
    bodies = [httpx.Response(200, content=r.content).json() for r in subscriptions]
    assert sorted(b["dataSub"]["smfDataSub"]["supi"] for b in bodies) == [
        "imsi-1",
        "imsi-2",
        "imsi-3",
    ]
    for request, body in zip(subscriptions, bodies, strict=True):
        assert str(request.url) == GO + RETRIEVAL
        assert request.headers["X-NWDAF-Target-Api-Root"] == ADRF
        assert body["notificationURI"] == NOTIFICATION_URI
        assert body["timePeriod"] == {
            "startTime": "2026-11-11T09:00:00Z",
            "stopTime": "2026-11-11T09:30:00Z",
        }
        assert body["consTrigNotif"] is True
    # The scope's network area is judged by MTLF: imsi-3 was collected in the other area.
    assert job.snapshot is not None
    samples = [
        record.record["dataNotif"]["upfEventNotifs"][0]["sample"]
        for record in job.snapshot.records
    ]
    assert sorted(samples) == ["imsi-1/0", "imsi-1/1", "imsi-2/0", "imsi-2/1"]
    # Each subscription is deleted at ADRF through Go, addressed by the Location ADRF returned.
    deletes = [r for r in fake.requests if r.method == "DELETE"]
    assert sorted(r.url.path for r in deletes) == sorted(
        f"{RETRIEVAL}/{body['notifCorrId']}" for body in bodies
    )
    assert all(r.headers["X-NWDAF-Target-Api-Root"] == ADRF for r in deletes)


def test_tgt_rep_ue_supis_are_retrieved_without_asking_the_udm():
    fake = three_ue_fake()
    coordinator = new_coordinator(fake)
    intent = intent_for(scope_for({"supis": ["imsi-1"]}))

    job = run_external(coordinator, intent)

    assert job.state is DatasetJobState.READY
    assert fake.requests_to("GET", "/nudm-sdm/v2/group-data/group-identifiers") == []
    assert len(fake.requests_to("POST", RETRIEVAL)) == 1


def test_job_fails_when_nrf_has_no_adrf_for_the_data():
    fake = three_ue_fake(adrf=False)
    coordinator = new_coordinator(fake)

    job = run_external(coordinator, intent_for(scope_for({"intGroupIds": ["group-G"]})))

    assert job.state is DatasetJobState.FAILED
    assert "ADRF" in job.failure
    assert fake.requests_to("POST", RETRIEVAL) == []


def test_job_fails_when_tgt_rep_ue_names_no_ue():
    fake = three_ue_fake()
    coordinator = new_coordinator(fake)

    job = run_external(coordinator, intent_for(scope_for({"anyUe": True})))

    assert job.state is DatasetJobState.FAILED
    assert fake.requests_to("POST", RETRIEVAL) == []


def test_job_fails_when_no_record_matches_the_scope_area():
    fake = three_ue_fake()
    coordinator = new_coordinator(fake)
    other_area = {"tais": [{"plmnId": {"mcc": "466", "mnc": "92"}, "tac": "000009"}]}

    job = run_external(
        coordinator,
        intent_for(scope_for({"intGroupIds": ["group-G"]}, {"networkArea": other_area})),
    )

    assert job.state is DatasetJobState.FAILED
    assert "no valid records" in job.failure


def test_fetch_follows_a_same_origin_redirect_and_retrieval_subscriptions_are_deleted():
    fake = three_ue_fake(redirect_fetch=True, delete_failures=1)
    coordinator = new_coordinator(fake, max_retry_attempts=2)

    job = run_external(coordinator, intent_for(scope_for({"supis": ["imsi-1"]})))

    assert job.state is DatasetJobState.READY
    assert fake.requests_to("GET", "/redirected-records")
    # The first DELETE answered 503; the retry removed the subscription.
    assert sum(r.method == "DELETE" for r in fake.requests) == 2
    assert job.cleanup_failure == ""


def test_job_fails_when_adrf_notifies_more_fetch_ids_than_the_job_limit():
    fake = three_ue_fake(records_per_ue=2)
    coordinator = new_coordinator(fake, max_records_per_job=1)

    job = run_external(coordinator, intent_for(scope_for({"supis": ["imsi-1"]})))

    assert job.state is DatasetJobState.FAILED
    assert "max_records_per_job" in job.failure


def accuracy_policy_with_intent() -> AccuracyPolicy:
    def monitor(group):
        return MLModelMonitorSubscription(
            modelIds=[1],
            notificationUri="http://go.example/notify",
            notifCorrId=f"monitor-{group}",
            mLEvent="UE_COMMUNICATION",
            mLEventFilter={},
            tgtUe={"intGroupIds": [group]},
        )

    def registration(group):
        return MLModelMonitorRegistration(
            consumerId="11111111-1111-4111-8111-111111111111",
            modelId=1,
            mLEvent="UE_COMMUNICATION",
            mLEventFilter={},
            tgtUe={"intGroupIds": [group]},
        )

    def report(group, deviation):
        return MLModelMonitorNotification(
            notifCorrId=f"monitor-{group}",
            modelAccuInfos=[{"modelId": 1, "deviation": deviation}],
        )

    policy = AccuracyPolicy(
        AccuracyPolicySettings(
            reference_buffer_size=2,
            min_reference_samples=1,
            min_std=0.1,
            fixed_floor=0.05,
            z_score_threshold=1,
            decision_window_size=1,
            required_hits=1,
        ),
        CatalogStub(),
    )
    for group in ("group-a", "group-b"):
        policy.observe(monitor(group), report(group, 0.1), registration(group))
    policy.observe(monitor("group-a"), report("group-a", 0.5), registration("group-a"))
    return policy


def test_ready_snapshot_is_claimed_once_and_records_the_terminal_outcome():
    fake = FakeGo(
        {"group-a": ["imsi-1"], "group-b": ["imsi-2"]},
        {"imsi-1": AREA_1, "imsi-2": AREA_2},
    )
    coordinator = new_coordinator(fake, accuracy_policy_with_intent())
    ready = threading.Event()
    coordinator.set_ready_handler(lambda job_id: ready.set())

    coordinator.accept_policy_intents()

    assert ready.wait(10)
    (job,) = coordinator.jobs()
    assert job.state is DatasetJobState.READY
    assert job.snapshot is not None
    assert len(job.snapshot.records) == 4
    assert coordinator.claim_ready(job.job_id) is job.snapshot
    assert coordinator.claim_ready(job.job_id) is None
    coordinator.finish_claim(job.job_id, success=True)
    assert job.state is DatasetJobState.COMPLETED
    coordinator.shutdown()


def test_retrieval_notification_route_is_on_the_external_listener(settings):
    app = create_app(settings, nwdaf_context_client=context_client())
    notification = {
        "notifCorrId": "unknown",
        "timeStamp": "2026-11-11T09:31:00Z",
        "fetchInstruct": {"fetchUri": f"{ADRF}/snapshot", "fetchCorrIds": ["a"]},
    }

    with TestClient(app) as internal, TestClient(create_external_app(app)) as external:
        path = "/callbacks/adrf-data-retrieval"
        unknown = external.post(path, json=notification)
        invalid = external.post(path, json={"notifCorrId": ""})
        on_internal = internal.post(path, json=notification)

    assert unknown.status_code == 404
    assert unknown.json()["cause"] == "RESOURCE_NOT_FOUND"
    assert invalid.status_code == 400
    assert invalid.json()["cause"] == "INVALID_MSG_FORMAT"
    assert on_internal.status_code == 404
