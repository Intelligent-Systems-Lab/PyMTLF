"""A fake FL world for the Server side: FL Clients, Branches and the Go behind MockTransport.

A fake node answers the Server's Create, PATCH and DELETE and notifies the procedure table as the
Server's callback route does. The local Go also answers NRF discovery of ADRF and of the nodes, and
stores the round models in a fake ADRF. Shared by the FLProcedure and FLCoordinator tests.
"""

import copy
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import httpx
import torch
from adrf_fake import search_result
from fl_client_world import IMAGE_EVENT, MNIST_INTEROPERABILITY, SEEDS
from nwdaf_context import context_client, go_api

from py_mtlf.clients.adrf import AdrfModelClient
from py_mtlf.clients.artifacts import ArtifactDownloader
from py_mtlf.clients.model_training import ModelTrainingClient
from py_mtlf.clients.nrf import NrfClient
from py_mtlf.config import (
    AdrfSettings,
    ArtifactSettings,
    FederatedLearningSettings,
    FLServerSettings,
)
from py_mtlf.core.adrf_discovery import AdrfResolver
from py_mtlf.core.artifacts import ArtifactRepository
from py_mtlf.core.experiment_recording import ExperimentRecorder
from py_mtlf.core.fl.participant import ParticipantTarget, ProcedureSpec
from py_mtlf.core.fl.procedure_table import FLProcedureTable
from py_mtlf.core.fl.round_model_adrf import AdrfModelTransport, RoundModelTransports
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.seed_import import build_seed_bundle
from py_mtlf.core.trainer import TrustedBundleLoader
from py_mtlf.core.training_scope import TrainingScopeDescriptor
from py_mtlf.wire.fl_topology import FlTopologyNode
from py_mtlf.wire.internal_api import (
    ADRF_MODEL_RECORDS_PATH,
    ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH,
    NRF_DISCOVERY_PATH,
    TARGET_API_ROOT_HEADER,
)
from py_mtlf.wire.ml_model import MLEventNotification, MLModelAddress
from py_mtlf.wire.ml_model_training import (
    DCCFEvent,
    NwdafMLModelTrainNotif,
    NwdafMLModelTrainSubsc,
)
from py_mtlf.wire.private import SelectedTarget

SERVER_ID = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
SERVER_URL = "http://server.example"
CLIENT_A = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
CLIENT_B = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
LEAF = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
ADRF_ROOT = "http://adrf.example"
RECORDS = f"{ADRF_ROOT}/nadrf-mlmodelmanagement/v1/mlmodel-store-records"
ROOT = {CLIENT_A: "http://client-a.example", CLIENT_B: "http://client-b.example"}
SAMPLES = {CLIENT_A: 1, CLIENT_B: 3}
LEAF_TOPOLOGY = {"nfInstanceId": LEAF, "priority": 100}
DEFAULT_SAMPLES = 2


def root_of(nf_id: str) -> str:
    """The API root a fake node is served at."""
    return ROOT.get(nf_id, f"http://{nf_id}.example")


def children_of(create: dict) -> list[str]:
    """The enabled children the Create's flTopology gives a Branch."""
    node = create.get("flTopology") or {}
    return [item["nfInstanceId"] for item in node.get("children", []) if item.get("enabled", True)]


def sample_count(nf_id: str, create: dict) -> int:
    children = children_of(create)
    if children:
        return sum(SAMPLES.get(child, DEFAULT_SAMPLES) for child in children)
    return SAMPLES.get(nf_id, DEFAULT_SAMPLES)


class FakeClient:
    """One FL Client behind the Go: it answers Create, PATCH and DELETE and reports results."""

    def __init__(self, world: "World", nf_id: str) -> None:
        self.world = world
        self.nf_id = nf_id
        self.creates: list[dict] = []
        self.patches: list[dict] = []
        self.deleted = 0
        self.create_status = 201
        self.auto_prepare = False
        self.notify_during_create = False
        self.patch_status = 204
        self.delay_before_result = 0
        # Called with each PATCH body before the Client answers it.
        self.on_patch = None
        # Called before the Client answers a Create or a DELETE.
        self.on_create = None
        self.on_delete = None

    def create(self, body: dict) -> dict:
        self.creates.append(body)
        if self.on_create is not None:
            self.on_create()
        if self.notify_during_create:
            self.notify(self.world.preparation_result(self.nf_id, body))
        if self.auto_prepare:
            # Preparing takes the Client a moment; its result is a notification.
            threading.Timer(
                0.05, lambda: self.notify(self.world.preparation_result(self.nf_id, body))
            ).start()
        return body

    def patch(self, body: dict) -> int:
        self.patches.append(body)
        if self.on_patch is not None:
            self.on_patch(body)
        if "roundInd" not in body or self.patch_status != 204:
            return self.patch_status
        result = self.world.local_result(self, body)
        if self.delay_before_result:
            # The Client asks for more time, then answers after the Server granted it.
            self.notify(
                {
                    "roundInd": body["roundInd"],
                    "delayEventNotif": {
                        "delayEventInd": True,
                        "expCompTime": self.delay_before_result,
                    },
                }
            )
            threading.Timer(0.3, lambda: self.notify(result)).start()
        else:
            self.notify(result)
        return 204

    def notify(self, payload: dict) -> None:
        create = self.creates[0]
        self.world.table.receive_notification(
            NwdafMLModelTrainNotif.model_validate(
                {
                    "notifCorreId": create["notifCorreId"],
                    "mlCorreId": create["mlCorreId"],
                    **payload,
                }
            )
        )


class World:
    def __init__(
        self,
        tmp_path: Path,
        *,
        adrf: bool = True,
        round_count: int = 1,
        final_validation: dict | None = None,
        server: dict | None = None,
        nodes: tuple[str, ...] = (CLIENT_A, CLIENT_B),
        recorder: ExperimentRecorder | None = None,
    ) -> None:
        self.tmp_path = tmp_path
        self.adrf = adrf
        # (base, candidate) absolute error sums a Client reports in its final validation.
        self.validation_errors: dict[str, tuple[float, float]] = {}
        # The children a Branch reports results for, where they are not those it prepared.
        self.validated_children: dict[str, list[str]] = {}
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict] = []
        self.files: dict[str, bytes] = {}
        self.clients = {nf_id: FakeClient(self, nf_id) for nf_id in nodes}
        # NRF knows none of these nodes; ADRF discovery answers with this status unless it is 200.
        self.unregistered: set[str] = set()
        self.adrf_discovery_status = 200
        self.go = go_api(self.handle)
        repository = ArtifactRepository(tmp_path / "repository", ArtifactSettings(), SERVER_URL)
        repository.open()
        bundle_path = tmp_path / "mnist.tar.gz"
        build_seed_bundle(
            SEEDS / "image_classification/mnist",
            bundle_path,
            model_id=1,
            event=None,
            model_interoperability=MNIST_INTEROPERABILITY,
        )
        self.base_artifact = repository.publish(bundle_path)
        self.base_url = self.base_artifact.url
        self.files[self.base_url] = self.base_artifact.path.read_bytes()
        self.base = TrustedBundleLoader().load(self.base_artifact)
        self.client_workspace = _workspace(
            tmp_path / "clients", self.files, "http://clients.example"
        )
        self.server_workspace = _workspace(tmp_path / "server", self.files, "http://server.example")
        context = context_client(nf_instance_id=SERVER_ID)
        self.settings = FLServerSettings(
            round_count=round_count,
            final_validation=final_validation or {},
            delay_policy={"max_extensions": 1, "max_extension_seconds": 5},
            **(server or {}),
        )
        self.table = FLProcedureTable(
            server_settings=self.settings,
            nwdaf_context=context,
            workspace=self.server_workspace,
            training=ModelTrainingClient(self.go, 30),
            recorder=recorder,
        )
        self.transports = RoundModelTransports(
            AdrfResolver(AdrfSettings(), NrfClient(self.go, 30)),
            AdrfModelTransport(
                AdrfResolver(AdrfSettings(), NrfClient(self.go, 30)),
                context,
                AdrfModelClient(self.go, 30),
            ),
        )
        self.ml_correlation_id = str(uuid4())
        self.round_input = self.server_workspace.publish_round_input(
            process_id=self.ml_correlation_id,
            server_nf_instance_id=SERVER_ID,
            round_indicator=0,
            base=self.base,
            epochs=1,
        )

    def start(self, **options):
        procedure = self.table.start(
            ProcedureSpec(
                ml_correlation_id=self.ml_correlation_id,
                ml_event=IMAGE_EVENT,
                ml_event_filter={},
                model_interoperability=MNIST_INTEROPERABILITY,
                base_model=MLEventNotification(
                    event=IMAGE_EVENT, mLFileAddr=MLModelAddress(mLModelUrl=self.base_url)
                ),
                data_event=DCCFEvent(upfEvent="USER_DATA_USAGE_TRENDS"),
            ),
            transport=self.transports.select(),
            **options,
        )
        return procedure

    def prepared(self, procedure, topologies: dict | None = None):
        """Create the two Clients and deliver their preparation notifications."""
        topologies = topologies or {}
        procedure.add_participants(
            [
                ParticipantTarget(
                    nf_id,
                    SelectedTarget(
                        nfInstanceId=nf_id,
                        nfServiceInstanceId="svc",
                        serviceName="nnwdaf-mlmodeltraining",
                        apiRoot=root_of(nf_id),
                    ),
                    topology=(
                        FlTopologyNode.model_validate(topologies[nf_id])
                        if nf_id in topologies
                        else None
                    ),
                )
                for nf_id in self.clients
            ]
        )
        for nf_id, client in self.clients.items():
            if client.creates and not client.notify_during_create:
                client.notify(self.preparation_result(nf_id, client.creates[0]))
        return procedure.collect_preparation()

    def preparation_result(self, nf_id: str, create: dict) -> dict:
        """Echo the base model; an edge with a topology also reports its prepared child."""
        payload = {"mLModelInfos": [self.model_json(self.base_url)]}
        if create.get("flTopology"):
            report: dict = {"nfInstanceId": nf_id}
            if children_of(create):
                report["children"] = [
                    {
                        "nfInstanceId": child,
                        "status": "ACTIVE",
                        "statusTimestamp": "2026-11-13T00:00:00Z",
                    }
                    for child in children_of(create)
                ]
            payload["flTopologyReport"] = report
        return payload

    @staticmethod
    def model_json(url: str) -> dict:
        return {"event": IMAGE_EVENT, "mLFileAddr": {"mLModelUrl": url}}

    def local_result(self, client: FakeClient, patch: dict) -> dict:
        """The Client's ROUND_LOCAL result for the round input the PATCH delivered."""
        correlation_id = client.creates[0]["mlCorreId"]
        if patch.get("mLAccChkFlg"):
            return self.validation_result(client, patch)
        children = children_of(client.creates[0])
        branch = bool(children)
        scope = TrainingScopeDescriptor.from_training_request(
            NwdafMLModelTrainSubsc.model_validate(client.creates[0]), 0
        )
        model = copy.deepcopy(self.base.model)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.1 if client.nf_id == CLIENT_A else 0.5)
        published = self.client_workspace.publish(
            process_id=correlation_id,
            participant_id=client.nf_id,
            round_indicator=patch["roundInd"],
            role="ROUND_LOCAL",
            base=self.base,
            model=model,
            metadata={
                "artifact_role": "ROUND_LOCAL",
                "result_type": "HIERARCHY_AGGREGATE" if branch else "TRAINING",
                "fl_metadata": {
                    "ml_corre_id": correlation_id,
                    "round_ind": patch["roundInd"],
                    "participant_nf_instance_id": client.nf_id,
                    "training_scope": scope.model_dump(by_alias=True, mode="json"),
                    "training_sample_count": sample_count(client.nf_id, client.creates[0]),
                    **(
                        {
                            "subordinate_participants": [
                                {
                                    "participant_nf_instance_id": child,
                                    "training_sample_count": SAMPLES.get(child, DEFAULT_SAMPLES),
                                }
                                for child in children
                            ]
                        }
                        if branch
                        else {
                            "dataset_evidence": {
                                "workload_profile": "image_classification",
                                "dataset": "mnist",
                                "training_sample_count": sample_count(
                                    client.nf_id, client.creates[0]
                                ),
                            }
                        }
                    ),
                },
            },
        )
        self.files[published.url] = published.path.read_bytes()
        return {"roundInd": patch["roundInd"], "mLModelInfos": [self.model_json(published.url)]}

    def validation_result(self, client: FakeClient, patch: dict) -> dict:
        """The ACCURACY_CHECK result: the candidate is better than the base unless
        validation_errors says otherwise. A Branch reports the sums of its children's."""
        correlation_id = client.creates[0]["mlCorreId"]
        scope = TrainingScopeDescriptor.from_training_request(
            NwdafMLModelTrainSubsc.model_validate(client.creates[0]), 0
        ).model_dump(by_alias=True, mode="json")
        children = self.validated_children.get(client.nf_id, children_of(client.creates[0]))
        branch = {}
        if children:
            summaries = [
                {
                    "participant_nf_instance_id": child,
                    "training_scope": scope,
                    **self.evaluation(child),
                }
                for child in sorted(children)
            ]
            branch = {"subordinate_validation_summaries": summaries}
            evaluation = {
                **self.evaluation(client.nf_id),
                "evaluation_sample_count": 10 * len(summaries),
                **{
                    side: {
                        key: sum(item[side][key] for item in summaries)
                        for key in ("absolute_error_sum", "absolute_actual_sum")
                    }
                    for side in ("base", "candidate")
                },
            }
        else:
            evaluation = self.evaluation(client.nf_id)
        published = self.client_workspace.publish(
            process_id=correlation_id,
            participant_id=client.nf_id,
            round_indicator=patch["roundInd"],
            role="ROUND_LOCAL",
            base=self.base,
            model=self.base.model,
            metadata={
                "artifact_role": "ROUND_LOCAL",
                "result_type": "ACCURACY_CHECK",
                "fl_metadata": {
                    "ml_corre_id": correlation_id,
                    "round_ind": patch["roundInd"],
                    "participant_nf_instance_id": client.nf_id,
                    "training_scope": scope,
                    "evaluation": {"evaluation_stage": "FINAL_VALIDATION", **evaluation},
                    **branch,
                },
            },
        )
        self.files[published.url] = published.path.read_bytes()
        return {"roundInd": patch["roundInd"], "mLModelInfos": [self.model_json(published.url)]}

    def evaluation(self, nf_id: str) -> dict:
        base_error, candidate_error = self.validation_errors.get(nf_id, (5.0, 2.0))
        return {
            "evaluation_sample_count": 10,
            "start_time": "2026-11-13T00:00:00Z",
            "end_time": "2026-11-13T00:10:00Z",
            "base": {"absolute_error_sum": base_error, "absolute_actual_sum": 10.0},
            "candidate": {"absolute_error_sum": candidate_error, "absolute_actual_sum": 10.0},
        }

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content) if request.content else {}
        self.bodies.append(body)
        path = request.url.path
        if path == NRF_DISCOVERY_PATH and "target-nf-instance-id" in request.url.params:
            return httpx.Response(200, request=request, json=self.node_search(request))
        if path == NRF_DISCOVERY_PATH:
            if self.adrf_discovery_status != 200:
                return httpx.Response(self.adrf_discovery_status, request=request)
            return httpx.Response(
                200,
                request=request,
                json=search_result(
                    request.url.params["service-names"], ADRF_ROOT if self.adrf else None
                ),
            )
        if path.startswith(ADRF_MODEL_RECORDS_PATH):
            return self.adrf_answer(request, body)
        client = self.clients[self.client_of(request)]
        if request.method == "POST" and client.create_status != 201:
            return httpx.Response(client.create_status, request=request)
        if request.method == "POST":
            subscription = f"{ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH}/{client.nf_id}"
            location = root_of(client.nf_id) + subscription
            return httpx.Response(
                201, request=request, headers={"Location": location}, json=client.create(body)
            )
        if request.method == "PATCH":
            return httpx.Response(client.patch(body), request=request)
        client.deleted += 1
        if client.on_delete is not None:
            client.on_delete()
        return httpx.Response(204, request=request)

    def node_search(self, request: httpx.Request) -> dict:
        """The NRF's answer for one node: a profile that fits exactly what the query asked."""
        nf_id = request.url.params["target-nf-instance-id"]
        if nf_id not in self.clients or nf_id in self.unregistered:
            return {"validityPeriod": 0, "nfInstances": []}
        query = json.loads(request.url.params["ml-analytics-info-list"])[0]
        return {
            "validityPeriod": 0,
            "nfInstances": [
                {
                    "nfInstanceId": nf_id,
                    "nfStatus": "REGISTERED",
                    "nwdafInfo": {"mlAnalyticsList": [query]},
                    "nfServices": [
                        {
                            "serviceInstanceId": f"training-{nf_id}",
                            "serviceName": "nnwdaf-mlmodeltraining",
                            "nfServiceStatus": "REGISTERED",
                            "apiPrefix": root_of(nf_id),
                        }
                    ],
                }
            ],
        }

    def client_of(self, request: httpx.Request) -> str:
        root = request.headers[TARGET_API_ROOT_HEADER]
        return next(nf_id for nf_id in self.clients if root_of(nf_id) == root)

    def adrf_answer(self, request: httpx.Request, body: dict) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204, request=request)
        stored = [r for r in self.requests if r.method == "POST" and "records" in str(r.url)]
        store = f"store-{len(stored)}"
        info = body["mlModelInfo"][0]
        info["mlFileAddr"] = {"mLModelUrl": f"{RECORDS}/{store}/model"}
        body["modelStoreResult"] = {
            "modelUniqueId": info["modelUniqueId"],
            "storeResult": "ML_MODEL_FILE_STORED_IN_ADRF",
        }
        return httpx.Response(
            201, request=request, headers={"Location": f"{RECORDS}/{store}"}, json=body
        )

    def adrf_requests(self, method: str) -> list[dict]:
        return [
            body
            for request, body in zip(self.requests, self.bodies, strict=True)
            if request.url.path.startswith(ADRF_MODEL_RECORDS_PATH) and request.method == method
        ]

    def patches(self, nf_id: str) -> list[dict]:
        return self.clients[nf_id].patches

    def close(self) -> None:
        self.table.close()


def _workspace(root: Path, files: dict[str, bytes], base_url: str) -> FLWorkspace:
    def serve(request: httpx.Request) -> httpx.Response:
        content = files.get(str(request.url))
        if content is None:
            return httpx.Response(404, request=request)
        return httpx.Response(200, request=request, content=content)

    workspace = FLWorkspace(
        FederatedLearningSettings(workspace_root=root),
        ArtifactSettings(),
        base_url,
        ArtifactDownloader(httpx.Client(transport=httpx.MockTransport(serve)), 30),
    )
    workspace.open()
    return workspace


def wait_until(condition: Callable[[], bool], timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.01)


def first_weight(bundle) -> float:
    return next(iter(bundle.model.state_dict().values())).flatten()[0].item()
