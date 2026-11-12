"""Log lines the experiment harness reads (testing.md, category 4).

The table is in harness_log_lines.py. Lines that need a whole FL run are asserted in the tests
that already drive that run (FL server, FL client, publication, monitor API); this module covers
the two that have no other test: Model Monitor routes and scope adoption.
"""

import re
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock

import httpx
from harness_log_lines import HARNESS_LOG_LINES, assert_logged
from nwdaf_context import context_client
from test_publication import ADRF_ID, DIGEST, pending_publication

from py_mtlf.clients.go import GoApi
from py_mtlf.clients.model_monitor import ModelMonitorClient
from py_mtlf.core.fl.publication import PublicationCoordinator
from py_mtlf.core.model_records import (
    AdrfReference,
    CompletedRevision,
    DurableModelState,
    DurableModelStateRepository,
    ModelCatalogRecord,
    PublicationState,
    RevisionOrigin,
)
from py_mtlf.core.monitor_reconciler import MonitorSubscriptionReconciler
from py_mtlf.core.monitor_store import (
    MonitorRegistrationStore,
    MonitorSubscriptionProjectionStore,
)
from py_mtlf.wire.ml_model_monitor import MLModelMonitorRegistration
from py_mtlf.wire.private import SelectedTarget

SUBSCRIPTION_PATH = "/nnwdaf-mlmodelmonitor/v1/subscriptions"


class GoStandIn(ThreadingHTTPServer):
    """A local server answering Go's internal Model Monitor API for one subscription."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _GoHandler)
        self.url = f"http://127.0.0.1:{self.server_port}"


class _GoHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(201)
        self.send_header("Location", f"http://127.0.0.1:8080{SUBSCRIPTION_PATH}/sub-1")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_DELETE(self) -> None:  # noqa: N802
        self.send_response(204)
        self.end_headers()

    def log_message(self, *_args) -> None:
        pass


def wait_until(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.01)


def test_monitor_route_lines_carry_the_ids_the_harness_extracts(settings, caplog):
    caplog.set_level("INFO", logger="py_mtlf.core.monitor_reconciler")
    go = GoStandIn()
    threading.Thread(target=go.serve_forever, daemon=True).start()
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
    reconciler = MonitorSubscriptionReconciler(
        settings.model_monitor,
        context_client(),
        registrations,
        subscriptions,
        Mock(
            resolve=Mock(
                return_value=SelectedTarget(
                    nfInstanceId="11111111-1111-4111-8111-111111111111",
                    nfServiceInstanceId="monitor-a",
                    serviceName="nnwdaf-mlmodelmonitor",
                    apiRoot="http://127.0.0.1:8080",
                )
            )
        ),
        ModelMonitorClient(GoApi(httpx.Client(), go.url), 30),
        state_lock,
    )
    reconciler.open()
    try:
        wait_until(lambda: "subscription active" in caplog.text)
        active = HARNESS_LOG_LINES["monitor_active"]

        subscription_id, registration_id, correlation_id = re.findall(active, caplog.text)[0]
        assert subscription_id == "sub-1"
        assert registration_id == registration.registration_id
        assert correlation_id

        registrations.delete(registration.registration_id)
        reconciler.refresh()
        wait_until(lambda: "subscription removed" in caplog.text)
        assert_logged(caplog.text, "monitor_removed")
        assert re.findall(HARNESS_LOG_LINES["monitor_removed"], caplog.text) == ["sub-1"]
    finally:
        reconciler.shutdown()
        go.shutdown()
        go.server_close()


def test_scope_adoption_logs_the_model_and_whether_cutover_completed(tmp_path, caplog):
    caplog.set_level("INFO", logger="py_mtlf.core.fl.publication")
    publication = pending_publication().model_copy(
        update={
            "state": PublicationState.CUTOVER_PENDING,
            "selected_adrf_target": "http://adrf.example",
            "selected_adrf_instance_id": ADRF_ID,
            "store_trans_id": "store-a",
            "resource_location": "http://adrf.example/records/store-a",
        }
    )
    created_at = datetime(2026, 7, 31, tzinfo=UTC)
    state = DurableModelStateRepository(tmp_path / "state")
    state.open(
        DurableModelState(
            lastAllocatedModelId=publication.reserved_model_id,
            families={
                publication.family_id: ModelCatalogRecord(
                    latestModelId=publication.reserved_model_id,
                    nextModelId=publication.reserved_model_id + 1,
                    revisions=(
                        CompletedRevision(
                            modelUniqueId=publication.previous_model_id,
                            origin=RevisionOrigin.SEED,
                            artifactKey="c" * 64,
                            artifactDigest="c" * 64,
                            createdAt=created_at,
                        ),
                        CompletedRevision(
                            modelUniqueId=publication.reserved_model_id,
                            previousModelUniqueId=publication.previous_model_id,
                            origin=RevisionOrigin.FEDERATED,
                            artifactKey=DIGEST,
                            artifactDigest=DIGEST,
                            createdAt=created_at,
                            mlCorreId=publication.ml_corre_id,
                            participants=publication.participants_and_sample_counts,
                            adrfReference=AdrfReference(
                                adrfInstanceId=ADRF_ID,
                                storeTransId="store-a",
                                resourceLocation="http://adrf.example/records/store-a",
                            ),
                        ),
                    ),
                )
            },
            pendingPublications=(publication,),
        )
    )
    coordinator = PublicationCoordinator(
        Mock(),
        state,
        Mock(),
        Mock(),
        Mock(),
        Mock(),
        context_client(),
        Mock(),
    )

    adopted = coordinator.mark_scope_adopted(
        publication.family_id, publication.reserved_model_id, "scope-a"
    )

    assert adopted is True
    assert_logged(caplog.text, "scope_adopted")
    assert f"model_id={publication.reserved_model_id} scope=scope-a complete=True" in caplog.text
