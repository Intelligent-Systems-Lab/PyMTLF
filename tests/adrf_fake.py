"""A fake Go internal API with NRF, UDM and ADRF behind it, for D20 training-data retrieval.

Paths and headers follow the backend interaction contract, sections 9.1 and 9.2. Tests use it
with httpx.MockTransport; ADRF's retrieval notification is delivered through the public
DatasetCoordinator.receive_notification, as the external listener route does.
"""

import threading
from collections.abc import Callable
from datetime import UTC, datetime

import httpx

from py_mtlf.clients.adrf import AdrfRetrievalClient
from py_mtlf.clients.artifacts import AdrfRecordFetcher
from py_mtlf.clients.go import GoApi
from py_mtlf.clients.nrf import NrfClient
from py_mtlf.clients.udm import UdmGroupClient
from py_mtlf.config import AdrfSettings, DatasetSettings
from py_mtlf.core.accuracy_policy import RetrainIntent, ScopeReference
from py_mtlf.core.adrf_discovery import AdrfResolver
from py_mtlf.core.dataset import DatasetCoordinator, DatasetJob
from py_mtlf.wire.adrf import NadrfDataRetrievalNotification, TimeWindow

GO = "http://go-internal.example"
ADRF = "http://adrf.example"
UDM = "http://udm.example"
NOTIFICATION_URI = "http://pymtlf-external.example/callbacks/adrf-data-retrieval"
RETRIEVAL = "/nadrf-datamanagement/v1/data-retrieval-subscriptions"
WINDOW = TimeWindow(
    startTime=datetime(2026, 11, 11, 9, tzinfo=UTC),
    stopTime=datetime(2026, 11, 11, 9, 30, tzinfo=UTC),
)
AREA_1 = {"tais": [{"plmnId": {"mcc": "466", "mnc": "92"}, "tac": "000001"}]}
AREA_2 = {"tais": [{"plmnId": {"mcc": "466", "mnc": "92"}, "tac": "000002"}]}


def search_result(service: str, api_root: str | None) -> dict:
    if api_root is None:
        return {"validityPeriod": 0, "nfInstances": []}
    return {
        "validityPeriod": 0,
        "nfInstances": [
            {
                "nfInstanceId": "22222222-2222-4222-8222-222222222222",
                "nfStatus": "REGISTERED",
                "nfServices": [
                    {
                        "serviceInstanceId": "svc-1",
                        "serviceName": service,
                        "nfServiceStatus": "REGISTERED",
                        "apiPrefix": api_root,
                    }
                ],
            }
        ],
    }


class FakeGo:
    """Go internal API, NRF, UDM and ADRF behind one MockTransport."""

    def __init__(
        self,
        groups: dict[str, list[str]],
        areas: dict[str, dict],
        *,
        adrf: bool = True,
        records_per_ue: int = 2,
        redirect_fetch: bool = False,
        delete_failures: int = 0,
        notifications: Callable[[str], list[dict]] | None = None,
    ) -> None:
        self.groups = groups
        self.areas = areas
        self.adrf = adrf
        self.records_per_ue = records_per_ue
        self.redirect_fetch = redirect_fetch
        self.delete_failures = delete_failures
        self.notifications = notifications or (lambda fetch_id: [{"sample": fetch_id}])
        self.requests: list[httpx.Request] = []
        self.coordinator: DatasetCoordinator | None = None
        self.client = httpx.Client(transport=httpx.MockTransport(self.handle))

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/nnrf-disc/v1/nf-instances":
            service = request.url.params["service-names"]
            roots = {"nudm-sdm": UDM, "nadrf-datamanagement": ADRF if self.adrf else None}
            return httpx.Response(200, json=search_result(service, roots[service]))
        if path == "/nudm-sdm/v2/group-data/group-identifiers":
            group = request.url.params["int-group-id"]
            return httpx.Response(
                200,
                json={
                    "intGroupId": group,
                    "ueIdList": [{"supi": supi} for supi in self.groups[group]],
                },
            )
        if request.method == "POST" and path == RETRIEVAL:
            return self.create_retrieval(request)
        if request.method == "DELETE" and path.startswith(RETRIEVAL):
            if self.delete_failures:
                self.delete_failures -= 1
                return httpx.Response(503)
            return httpx.Response(204)
        if path == "/redirected-records":
            return self.record(request.url.params["fetch-correlation-ids"])
        if path == "/nadrf-datamanagement/v1/data-store-records":
            if self.redirect_fetch:
                fetch_id = request.url.params["fetch-correlation-ids"]
                location = f"/redirected-records?fetch-correlation-ids={fetch_id}"
                return httpx.Response(307, headers={"Location": location})
            return self.record(request.url.params["fetch-correlation-ids"])
        return httpx.Response(404)

    def create_retrieval(self, request: httpx.Request) -> httpx.Response:
        body = request.read()
        subscription = httpx.Response(200, content=body).json()
        supi = subscription["dataSub"]["smfDataSub"]["supi"]
        # ADRF returns the records of any asked area; a subscription without one takes all.
        areas = [
            event.get("networkArea")
            for event in subscription["dataSub"]["smfDataSub"]["eventSubs"]
        ]
        wanted = None in areas or self.areas[supi] in areas
        ids = [f"{supi}/{index}" for index in range(self.records_per_ue if wanted else 0)]
        # ADRF sends the notification right after answering; the route is already registered.
        assert self.coordinator is not None
        self.coordinator.receive_notification(
            NadrfDataRetrievalNotification.model_validate(
                {
                    "notifCorrId": subscription["notifCorrId"],
                    "timeStamp": "2026-11-11T09:31:00Z",
                    "fetchInstruct": {"fetchUri": f"{ADRF}/snapshot", "fetchCorrIds": ids},
                    "terminationReq": True,
                }
            )
        )
        return httpx.Response(
            201,
            headers={"Location": f"{ADRF}{RETRIEVAL}/{subscription['notifCorrId']}"},
            json=subscription,
        )

    def record(self, fetch_id: str) -> httpx.Response:
        supi = fetch_id.split("/")[0]
        return httpx.Response(
            200,
            json={
                "dataSub": [
                    {
                        "smfDataSub": {
                            "supi": supi,
                            "eventSubs": [
                                {"event": "UPF_EVENT", "networkArea": self.areas[supi]}
                            ],
                        }
                    }
                ],
                "dataNotif": {"upfEventNotifs": self.notifications(fetch_id)},
            },
        )

    def requests_to(self, method: str, path: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.method == method and r.url.path == path]


def new_coordinator(fake: FakeGo, **settings) -> DatasetCoordinator:
    dataset = DatasetSettings(retry_initial_backoff_seconds=0, **settings)
    go = GoApi(fake.client, GO)
    nrf = NrfClient(go, 30)
    coordinator = DatasetCoordinator(
        dataset,
        AdrfResolver(AdrfSettings(), nrf),
        UdmGroupClient(go, nrf, 30),
        AdrfRetrievalClient(go, 30),
        AdrfRecordFetcher(fake.client, 30, dataset.max_redirects),
        NOTIFICATION_URI,
    )
    fake.coordinator = coordinator
    return coordinator


def scope_for(target_ue: dict | None, event_filter: dict | None = None, key="fl:sub:event:0"):
    return ScopeReference(
        scope_key=key,
        consumer_id="",
        model_ids=(),
        ml_event="UE_COMMUNICATION",
        ml_event_filter=event_filter or {},
        target_ue=target_ue,
    )


def intent_for(*scopes: ScopeReference) -> RetrainIntent:
    return RetrainIntent(
        family_key=("UE_COMMUNICATION", "model"),
        triggering_scope_key=scopes[0].scope_key,
        active_scope_keys=tuple(scope.scope_key for scope in scopes),
        active_scopes=scopes,
        created_at=datetime.now(UTC),
    )


def run_external(coordinator: DatasetCoordinator, intent: RetrainIntent) -> DatasetJob:
    done = threading.Event()
    finished: list[DatasetJob] = []

    def completed(job: DatasetJob) -> None:
        finished.append(job)
        done.set()

    coordinator.submit_external(intent, WINDOW, completed)
    assert done.wait(10)
    return finished[0]


def three_ue_fake(**kwargs) -> FakeGo:
    return FakeGo(
        {"group-G": ["imsi-1", "imsi-2", "imsi-3"]},
        {"imsi-1": AREA_1, "imsi-2": AREA_1, "imsi-3": AREA_2},
        **kwargs,
    )
