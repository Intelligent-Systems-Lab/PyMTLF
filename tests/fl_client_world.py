"""An FL Client engine wired as app.py wires it, with its peers behind httpx.MockTransport.

The local Go answers NRF discovery, ADRF model records and parent notifications; artifact
downloads (the D2 exception) are served by URL. Bundles are real seed models, so the engine
trains and evaluates for real on small data. A Branch runs BranchWork over a real lower FL
Server process; its Leaf is another engine reached through the Branch's Go.
"""

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np
from adrf_fake import search_result
from nwdaf_context import context_client, go_api

from py_mtlf.clients.adrf import AdrfModelClient
from py_mtlf.clients.artifacts import ArtifactDownloader
from py_mtlf.clients.model_training import ModelTrainingClient
from py_mtlf.clients.nrf import NrfClient
from py_mtlf.config import (
    AdrfSettings,
    ArtifactSettings,
    ExperimentRecordingSettings,
    FederatedLearningSettings,
    FLClientSettings,
    FLServerSettings,
    NotificationSettings,
)
from py_mtlf.core.adrf_discovery import AdrfResolver
from py_mtlf.core.artifacts import ArtifactMetadata, ArtifactRepository
from py_mtlf.core.dataset import DatasetCoordinator
from py_mtlf.core.experiment_recording import ExperimentRecorder
from py_mtlf.core.federated_trainer import FederatedTrainer
from py_mtlf.core.fl.branch import BranchWork
from py_mtlf.core.fl.client import FLClientEngine, FLClientResource, FLClientState, LocalWork
from py_mtlf.core.fl.client_notify import ParentNotifier
from py_mtlf.core.fl.local_training import LocalTraining
from py_mtlf.core.fl.model_fetch import ModelFetcher
from py_mtlf.core.fl.workloads import ImageWorkload, TrafficWorkload
from py_mtlf.core.fl_branch import FLBranchPreparationCoordinator
from py_mtlf.core.fl_experiment import FLExperimentRegistry
from py_mtlf.core.fl_hierarchy_artifacts import HierarchyArtifactService
from py_mtlf.core.fl_hierarchy_discovery import HierarchyNodeResolver
from py_mtlf.core.fl_round_model_distribution import RoundModelDistribution
from py_mtlf.core.fl_server import FLClientResolver, FLServerEngine
from py_mtlf.core.fl_workspace import FLWorkspace
from py_mtlf.core.seed_import import build_seed_bundle
from py_mtlf.core.trainer import LoadedBundle, TrustedBundleLoader
from py_mtlf.wire.internal_api import (
    ADRF_MODEL_RECORDS_PATH,
    ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH,
    NRF_DISCOVERY_PATH,
    TARGET_API_ROOT_HEADER,
)
from py_mtlf.wire.ml_model_training import (
    NwdafMLModelTrainNotif,
    NwdafMLModelTrainSubsc,
    NwdafMLModelTrainSubscPatch,
)

NODE_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
SERVER_ID = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
LEAF_ID = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
LEAF_ROOT = "http://leaf.example"
ADRF_ID = "22222222-2222-4222-8222-222222222222"
SERVER = "http://server.example"
ADRF = "http://adrf.example"
TRAFFIC_INTEROPERABILITY = "001122"
MNIST_INTEROPERABILITY = "pymtlf-image-classification-mnist"
IMAGE_EVENT = "X_IMAGE_CLASSIFICATION"
SEEDS = Path(__file__).resolve().parent.parent / "seed_models"


class Go:
    """The local Go: parent notifications, NRF discovery of ADRF, and ADRF model records."""

    def __init__(self, answer: Callable[[dict], int] = lambda _payload: 204) -> None:
        self.answer = answer
        self.notifications: list[dict] = []
        self.targets: list[str] = []
        self.adrf_records: dict[str, dict] = {}
        self._condition = threading.Condition()

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.startswith("/internal/notifications/"):
            payload = json.loads(request.content)
            with self._condition:
                self.notifications.append(payload)
                self.targets.append(request.headers["X-NWDAF-Target-URI"])
                self._condition.notify_all()
            status = self.answer(payload)
            if status == 0:
                raise httpx.ConnectError("the parent's Go is unreachable", request=request)
            return httpx.Response(status, request=request)
        if path == "/nnrf-disc/v1/nf-instances":
            service = request.url.params["service-names"]
            return httpx.Response(200, request=request, json=search_result(service, ADRF))
        if request.method == "GET" and path == ADRF_MODEL_RECORDS_PATH:
            record = self.adrf_records[request.url.params["store-trans-id"]]
            return httpx.Response(200, request=request, json=record)
        return httpx.Response(404, request=request)

    def wait_for(self, predicate: Callable[[dict], bool], timeout: float = 20) -> dict:
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                for payload in self.notifications:
                    if predicate(payload):
                        return payload
                remaining = deadline - time.monotonic()
                assert remaining > 0, f"no matching notification in {self.notifications}"
                self._condition.wait(remaining)

    def sent(self, notification_correlation_id: str) -> list[dict]:
        with self._condition:
            return [
                item
                for item in self.notifications
                if item["notifCorreId"] == notification_correlation_id
            ]


class Artifacts:
    """Artifact URLs served directly (D2 exception); a URL can be held until released."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.requested: list[str] = []
        self.held: dict[str, threading.Event] = {}

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requested.append(url)
        if url in self.held:
            assert self.held[url].wait(20)
        if url not in self.files:
            return httpx.Response(404, request=request)
        return httpx.Response(200, request=request, content=self.files[url])

    def hold(self, url: str) -> threading.Event:
        self.held[url] = threading.Event()
        return self.held[url]


class Server:
    """The parent's side: the base model and the round models it delivers."""

    def __init__(self, tmp_path: Path, artifacts: Artifacts, go: Go) -> None:
        self._tmp_path = tmp_path
        self._artifacts = artifacts
        self._go = go
        self._repository = ArtifactRepository(tmp_path / "server-repo", ArtifactSettings(), SERVER)
        self._repository.open()
        self.workspace = FLWorkspace(
            FederatedLearningSettings(workspace_root=tmp_path / "server-workspace"),
            ArtifactSettings(),
            SERVER,
            ArtifactDownloader(httpx.Client(), 30),
        )
        self.workspace.open()

    def base(self, seed: str, event: str | None, interoperability: str) -> tuple[str, LoadedBundle]:
        path = self._tmp_path / f"{seed.replace('/', '-')}.tar.gz"
        build_seed_bundle(
            SEEDS / seed, path, model_id=1, event=event, model_interoperability=interoperability
        )
        metadata = self._repository.publish(path)
        self._artifacts.files[metadata.url] = metadata.path.read_bytes()
        return metadata.url, TrustedBundleLoader().load(metadata)

    def round_input(
        self, process: str, base: LoadedBundle, round_ind: int, *, epochs: int = 1
    ) -> str:
        published = self.workspace.publish_round_input(
            process_id=process,
            server_nf_instance_id=SERVER_ID,
            round_indicator=round_ind,
            base=base,
            epochs=epochs,
        )
        self._artifacts.files[published.url] = published.path.read_bytes()
        return published.url

    def round_global(self, process: str, base: LoadedBundle, round_ind: int) -> str:
        published = self.workspace.publish(
            process_id=process,
            participant_id=SERVER_ID,
            round_indicator=round_ind,
            role="ROUND_GLOBAL",
            base=base,
            model=base.model,
            metadata={
                "artifact_role": "ROUND_GLOBAL",
                "fl_metadata": {
                    "ml_corre_id": process,
                    "round_ind": round_ind,
                    "participants": [
                        {
                            "participant_nf_instance_id": NODE_ID,
                            "training_sample_count": 1,
                            "local_artifact_digest": "4" * 64,
                        }
                    ],
                    "aggregated_training_sample_count": 1,
                },
            },
        )
        self._artifacts.files[published.url] = published.path.read_bytes()
        return published.url

    def through_adrf(self, url: str, event: str, model_id: int = 7) -> dict:
        """Store the model in ADRF for this node (TS 23.288 6.2B.5) and return the reference."""
        store = f"store-{uuid4()}"
        model_url = f"{ADRF}/nadrf-mlmodelmanagement/v1/mlmodel-store-records/{store}/model"
        content = self._artifacts.files[url]
        self._artifacts.files[model_url] = content
        self._go.adrf_records[store] = {
            "nfInstanceId": SERVER_ID,
            "mlModelInfo": [
                {
                    "modelUniqueId": model_id,
                    "mlFileAddr": {"mLModelUrl": model_url},
                    "mlStorageSize": len(content),
                    "allowConsumerList": [{"nfInstanceId": NODE_ID}],
                }
            ],
        }
        return {
            "event": event,
            "mLModelAdrf": {"adrfId": ADRF_ID, "storTransId": store},
            "modelUniqueId": model_id,
        }


def traffic_settings(**values) -> FLClientSettings:
    return FLClientSettings(
        training_data={"collection_trigger": "consumer_subscription"},
        model_interoperability_ids=(TRAFFIC_INTEROPERABILITY,),
        training={"device": "cpu", "batch_size": 16, "random_seed": 7},
        **values,
    )


def mnist_shard(path: Path, sample_count: int = 4) -> Path:
    generator = np.random.default_rng(sample_count)
    images = generator.integers(0, 256, size=(sample_count, 1, 28, 28), dtype=np.uint8)
    np.savez(path, images=images, labels=np.arange(sample_count, dtype=np.int64) % 10)
    return path


def image_settings(tmp_path: Path, **values) -> FLClientSettings:
    shard = mnist_shard(tmp_path / "leaf.npz")
    return FLClientSettings(
        workload={"profile": "image_classification"},
        training_data={"collection_trigger": "local", "dataset": "mnist", "shard_path": shard},
        model_interoperability_ids=(MNIST_INTEROPERABILITY,),
        training={"device": "cpu", "batch_size": 2, "random_seed": 7},
        **values,
    )


def recorder(tmp_path: Path, **values) -> ExperimentRecorder:
    value = ExperimentRecorder(
        ExperimentRecordingSettings.model_validate({"directory": tmp_path / "records", **values})
    )
    value.open(NODE_ID)
    return value


def client_workspace(tmp_path: Path, artifacts: Artifacts) -> FLWorkspace:
    workspace = FLWorkspace(
        FederatedLearningSettings(workspace_root=tmp_path / "client-workspace"),
        ArtifactSettings(),
        "http://client.example",
        ArtifactDownloader(httpx.Client(transport=httpx.MockTransport(artifacts.handle)), 30),
    )
    workspace.open()
    return workspace


@dataclass(frozen=True)
class Wiring:
    """What a test replaces in client_engine; the defaults are app.py's choices."""

    node_id: str = NODE_ID
    datasets: DatasetCoordinator | None = None
    branch: LocalWork | None = None
    experiments: FLExperimentRegistry | None = None
    workspace: FLWorkspace | None = None
    trainer: FederatedTrainer | None = None
    experiment_recorder: ExperimentRecorder | None = None
    notification: NotificationSettings | None = None


def client_engine(
    tmp_path: Path, go: Go, artifacts: Artifacts, settings: FLClientSettings, **options
) -> FLClientEngine:
    """An engine with a traffic workload when options name datasets, else an image one."""
    wiring = Wiring(**options)
    context = context_client(nf_instance_id=wiring.node_id)
    workspace = wiring.workspace or client_workspace(tmp_path, artifacts)
    local_go = go_api(go.handle)
    round_models = RoundModelDistribution(
        AdrfResolver(AdrfSettings(), NrfClient(local_go, 30)),
        context,
        AdrfModelClient(local_go, 30),
    )
    models = ModelFetcher(workspace, round_models, context)
    workload = (
        ImageWorkload(settings)
        if wiring.datasets is None
        else TrafficWorkload(settings, wiring.datasets, models)
    )
    notification = wiring.notification or NotificationSettings(
        initial_backoff_seconds=0, max_backoff_seconds=0
    )
    return FLClientEngine(
        settings,
        context,
        models,
        ParentNotifier(
            ModelTrainingClient(local_go, 30), notification, wiring.experiment_recorder, 2
        ),
        wiring.experiments or FLExperimentRegistry(),
        workspace,
        LocalTraining(
            workload,
            wiring.trainer or FederatedTrainer(settings.training),
            workspace,
            context,
            wiring.experiment_recorder,
        ),
        wiring.branch,
    )


def published_manifest(tmp_path: Path, url: str) -> dict:
    """Read an artifact the Client published, as its parent would after downloading it."""
    digest = url.rsplit("/", 1)[-1]
    (path,) = (tmp_path / "client-workspace").rglob(f"{digest}.tar.gz")
    metadata = ArtifactMetadata(key=digest, size_bytes=path.stat().st_size, path=path, url=url)
    return TrustedBundleLoader().load(metadata).manifest


def wait_state(
    engine: FLClientEngine, subscription_id: str, *states: FLClientState, timeout: float = 20
) -> FLClientResource:
    deadline = time.monotonic() + timeout
    while True:
        resource = engine.get(subscription_id)
        if resource.state in states:
            return resource
        assert time.monotonic() < deadline, f"resource stayed {resource.state}"
        time.sleep(0.01)


class Leaf:
    """A lower Leaf: an FL Client engine behind its own Go, whose notifications reach the
    Branch's FL Server and whose published results the Branch downloads (D2 exception)."""

    def __init__(self, tmp_path: Path, artifacts: Artifacts) -> None:
        root = tmp_path / "leaf"
        root.mkdir()
        self._root = root
        self._artifacts = artifacts
        self.go = Go(answer=self._deliver)
        self.engine = client_engine(root, self.go, artifacts, image_settings(root), node_id=LEAF_ID)
        self.server: FLServerEngine | None = None
        self.requests: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request.method)
        if request.method == "POST":
            subscription_id = f"leaf-{len(self.requests)}"
            created = self.engine.create(
                subscription_id, NwdafMLModelTrainSubsc.model_validate_json(request.content)
            )
            location = f"{LEAF_ROOT}{ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH}/{subscription_id}"
            return httpx.Response(
                201,
                request=request,
                headers={"Location": location},
                json=created.representation.model_dump(
                    by_alias=True, exclude_none=True, mode="json"
                ),
            )
        subscription_id = request.url.path.rsplit("/", 1)[-1]
        if request.method == "PATCH":
            patch = NwdafMLModelTrainSubscPatch.model_validate_json(request.content)
            self.engine.patch(subscription_id, patch)
            return httpx.Response(204, request=request)
        self.engine.delete(subscription_id)
        return httpx.Response(204, request=request)

    def _deliver(self, payload: dict) -> int:
        if "roundInd" in payload:
            for info in payload.get("mLModelInfos", []):
                url = info["mLFileAddr"]["mLModelUrl"]
                digest = url.rsplit("/", 1)[-1]
                (path,) = (self._root / "client-workspace").rglob(f"{digest}.tar.gz")
                self._artifacts.files[url] = path.read_bytes()
        assert self.server is not None
        self.server.receive_notification(NwdafMLModelTrainNotif.model_validate(payload))
        return 204


class BranchGo(Go):
    """The Branch's Go: NRF resolves the Leaf, and training requests to it reach the Leaf."""

    def __init__(self, leaf: Leaf) -> None:
        super().__init__()
        self._leaf = leaf

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == NRF_DISCOVERY_PATH and "target-nf-instance-id" in request.url.params:
            assert request.url.params["target-nf-instance-id"] == LEAF_ID
            return httpx.Response(200, request=request, json=_leaf_search_result())
        if path.startswith(ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH):
            assert request.headers[TARGET_API_ROOT_HEADER] == LEAF_ROOT
            return self._leaf.handle(request)
        return super().handle(request)


def branch_engine(
    tmp_path: Path, go: BranchGo, leaf: Leaf, artifacts: Artifacts
) -> tuple[FLClientEngine, FLExperimentRegistry, FLServerEngine]:
    """A Branch wired as app.py wires it: BranchWork over the lower FL Server process."""
    settings = image_settings(tmp_path)
    context = context_client(nf_instance_id=NODE_ID)
    local_go = go_api(go.handle)
    workspace = client_workspace(tmp_path, artifacts)
    experiments = FLExperimentRegistry()
    server = FLServerEngine(
        FederatedLearningSettings(workspace_root=tmp_path / "client-workspace"),
        FLServerSettings(),
        context,
        None,  # accuracy policy and model catalog: a Branch's lower process reads neither
        None,
        workspace,
        FLClientResolver(context, NrfClient(local_go, 30)),
        ModelTrainingClient(local_go, 30),
        experiments=experiments,
    )
    leaf.server = server
    coordinator = FLBranchPreparationCoordinator(
        resolver=HierarchyNodeResolver(NrfClient(local_go, 30)),
        nwdaf_context=context,
        artifact_service=HierarchyArtifactService(workspace),
        server=server,
    )
    work = BranchWork(coordinator, experiments, settings.callback_deadline_margin_seconds)
    engine = client_engine(
        tmp_path,
        go,
        artifacts,
        settings,
        branch=work,
        experiments=experiments,
        workspace=workspace,
    )
    return engine, experiments, server


def _leaf_search_result() -> dict:
    return {
        "validityPeriod": 0,
        "nfInstances": [
            {
                "nfInstanceId": LEAF_ID,
                "nfStatus": "REGISTERED",
                "nwdafInfo": {
                    "mlAnalyticsList": [
                        {
                            "mlAnalyticsIds": [IMAGE_EVENT],
                            "flCapabilityType": "FL_CLIENT",
                            "mlModelInterInfo": {"vendorList": ["001122"]},
                        }
                    ]
                },
                "nfServices": [
                    {
                        "serviceInstanceId": "training-leaf",
                        "serviceName": "nnwdaf-mlmodeltraining",
                        "nfServiceStatus": "REGISTERED",
                        "apiPrefix": LEAF_ROOT,
                    }
                ],
            }
        ],
    }
