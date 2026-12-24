"""A degradation-triggered hierarchical run on traffic data, two layers, in one process.

The Root coordinator groups the monitored Leaves by tracking area; the Branches and the Leaves
are real FL Client engines, and every Leaf trains on the records it retrieves from ADRF. Only
the NRF, ADRF, UDM and the transport between the nodes are fakes. What follows the last round
(final validation and publication) is replaced.
"""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest
from adrf_fake import RETRIEVAL, FakeGo, new_coordinator
from fl_client_world import (
    SEEDS,
    TRAFFIC_INTEROPERABILITY,
    Go,
    client_engine,
    client_workspace,
    traffic_settings,
)
from fl_coordinator_rig import FINISHED, branch_id, leaf_id
from fl_server_world import SERVER_ID, wait_until
from nwdaf_context import context_client, go_api
from test_fl_client import upf_notifications
from test_fl_discovery import profile
from test_fl_tracking_area_topology import tai

from py_mtlf.clients.adrf import AdrfModelClient
from py_mtlf.clients.artifacts import ArtifactDownloader
from py_mtlf.clients.model_training import ModelTrainingClient
from py_mtlf.clients.nrf import NrfClient
from py_mtlf.config import (
    AdrfSettings,
    ArtifactSettings,
    FederatedLearningSettings,
    FLServerSettings,
    OrchestrationSettings,
)
from py_mtlf.core.accuracy_policy import RetrainIntent, ScopeReference
from py_mtlf.core.adrf_discovery import AdrfResolver
from py_mtlf.core.artifacts import ArtifactRepository
from py_mtlf.core.fl.branch import BranchWork
from py_mtlf.core.fl.coordinator import (
    ClosedLoopHooks,
    Conclusion,
    CoordinatorParts,
    FLCoordinator,
)
from py_mtlf.core.fl.discovery import NodeResolver
from py_mtlf.core.fl.participant import FLProcedureState
from py_mtlf.core.fl.procedure_table import FLProcedureTable
from py_mtlf.core.fl.round_model_adrf import AdrfModelTransport, RoundModelTransports
from py_mtlf.core.fl.topology_planner import TopologyPlanner
from py_mtlf.core.fl.tracking_area_topology import TrackingAreaTopology
from py_mtlf.core.fl.trainer import FederatedTrainer
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.seed_import import build_seed_bundle
from py_mtlf.wire.internal_api import (
    ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH,
    NRF_DISCOVERY_PATH,
    TARGET_API_ROOT_HEADER,
)
from py_mtlf.wire.ml_model_training import (
    NwdafMLModelTrainNotif,
    NwdafMLModelTrainSubsc,
    NwdafMLModelTrainSubscPatch,
)

FAMILY = "ue-communication-default"
GROUP = {"intGroupIds": ["group-G"]}
ROUNDS = 2
# Each Branch and Leaf by the tracking areas it serves; UE number k is in area k.
BRANCHES = {branch_id(1): (1, 2), branch_id(2): (3, 4)}
LEAVES = {leaf_id(number): number for number in (1, 2, 3, 4)}
UNCOVERED = {leaf_id(5): 5}
UPF_EVENT = [{"upfEvent": "USER_DATA_USAGE_TRENDS"}]


def area(*tacs: int) -> dict:
    return {"tais": [tai(tac) for tac in tacs]}


def records_of(fetch_id: str) -> list[dict]:
    """100 observations of the last half hour; the uplink volume names the UE."""
    ue = int(fetch_id.split("/")[0].removeprefix("imsi-"))
    (notification,) = upf_notifications(fetch_id)
    start = datetime.now(UTC) - timedelta(minutes=30)
    for index, item in enumerate(notification["notificationItems"]):
        item["timeStamp"] = (start + timedelta(seconds=index)).isoformat()
        measurement = item["userDataUsageMeasurements"][0]["volumeMeasurement"]
        item["userDataUsageMeasurements"][0]["volumeMeasurement"] = {
            **measurement,
            "ulVolume": ue,
        }
    return [notification]


class LeafTrainer(FederatedTrainer):
    """The real trainer, keeping which UEs' records each round trained on."""

    def __init__(self, settings) -> None:
        super().__init__(settings)
        self.trained: list[tuple[set[float], int, float | None]] = []
        self.fail = False

    def train(self, base, dataset, *, epochs, proximal_mu=None):
        if self.fail:
            raise RuntimeError("the Leaf cannot train")
        uplink = dataset.feature_order.index("ul_vol")
        ues = set()
        for scope in dataset.training_scopes:
            ues.update(scope.observations[:, uplink].tolist())
        self.trained.append((ues, epochs, proximal_mu))
        return super().train(base, dataset, epochs=epochs, proximal_mu=proximal_mu)


class NodeGo(Go):
    """One node's Go: NRF and training requests go to the network, notifications to its parent."""

    def __init__(self, network: "Network", parent: str) -> None:
        super().__init__(answer=self._to_parent)
        self._network = network
        self._parent = parent

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == NRF_DISCOVERY_PATH:
            return self._network.discover(request)
        if request.url.path.startswith(ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH):
            return self._network.training(request)
        return super().handle(request)

    def _to_parent(self, payload: dict) -> int:
        table = self._network.tables[self._parent]
        table.receive_notification(NwdafMLModelTrainNotif.model_validate(payload))
        return 204


class Network:
    """The Root, the Branches and the Leaves, and the NRF and artifact endpoints they share."""

    def __init__(self, tmp_path) -> None:
        self.tmp_path = tmp_path
        self.profiles: dict[str, dict] = {}
        self.engines = {}
        self.tables: dict[str, FLProcedureTable] = {}
        self.trainers: dict[str, LeafTrainer] = {}
        self.adrfs: dict[str, FakeGo] = {}
        self.creates: list[tuple[str, dict]] = []
        self.deletes: list[str] = []
        # The requests the Root planned for.
        self.requests = []
        self.files: dict[str, bytes] = {}
        self._coordinators = []
        self._datasets = []

    # The fakes of the network

    def handle(self, request: httpx.Request) -> httpx.Response:
        """Artifact downloads: the base model, or whatever a node published by its digest."""
        url = str(request.url)
        content = self.files.get(url)
        if content is None:
            digest = url.rsplit("/", 1)[-1]
            content = next(self.tmp_path.rglob(f"{digest}.tar.gz")).read_bytes()
        return httpx.Response(200, request=request, content=content)

    def discover(self, request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if "ml-analytics-info-list" not in params:
            found = []  # no ADRF stores models: the round models are delivered by URL
        elif "target-nf-instance-id" in params:
            found = [self.profiles[params["target-nf-instance-id"]]]
        else:
            found = list(self.profiles.values())
        result = {"validityPeriod": 0, "nfInstances": found}
        return httpx.Response(200, request=request, json=result)

    def training(self, request: httpx.Request) -> httpx.Response:
        root = request.headers[TARGET_API_ROOT_HEADER]
        nf_id = root.removeprefix("http://").removesuffix(".example")
        engine = self.engines[nf_id]
        if request.method == "POST":
            body = json.loads(request.content)
            self.creates.append((nf_id, body))
            subscription_id = str(uuid4())
            created = engine.create(subscription_id, NwdafMLModelTrainSubsc.model_validate(body))
            location = f"{root}{ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH}/{subscription_id}"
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
            engine.patch(subscription_id, patch)
        else:
            self.deletes.append(nf_id)
            engine.delete(subscription_id)
        return httpx.Response(204, request=request)

    # The nodes

    def add_branch(self, nf_id: str, tacs: tuple[int, ...]) -> None:
        self._advertise(nf_id, "FL_SERVER_AND_CLIENT", tacs)
        root = self.tmp_path / nf_id
        root.mkdir()
        go = NodeGo(self, SERVER_ID)
        settings = traffic_settings()
        context = context_client(nf_instance_id=nf_id)
        local_go = go_api(go.handle)
        workspace = client_workspace(root, self)
        table = self._table(context, workspace, local_go)
        self.tables[nf_id] = table
        work = BranchWork(
            resolver=NodeResolver(NrfClient(local_go, 30)),
            nwdaf_context=context,
            workspace=workspace,
            procedures=table,
            settings=settings,
        )
        self.engines[nf_id] = client_engine(
            root, go, self, settings, node_id=nf_id, branch=work, workspace=workspace
        )

    def add_leaf(self, nf_id: str, tac: int, parent: str) -> None:
        self._advertise(nf_id, "FL_CLIENT", (tac,))
        root = self.tmp_path / nf_id
        root.mkdir()
        # Every Leaf monitors the same UE group; ADRF holds records of every area.
        areas = {f"imsi-{number}": area(number) for number in range(1, 6)}
        adrf = FakeGo({"group-G": list(areas)}, areas, records_per_ue=1, notifications=records_of)
        datasets = new_coordinator(adrf)
        self._datasets.append(datasets)
        self.adrfs[nf_id] = adrf
        settings = traffic_settings()
        self.trainers[nf_id] = LeafTrainer(settings.training)
        self.engines[nf_id] = client_engine(
            root,
            NodeGo(self, parent),
            self,
            settings,
            node_id=nf_id,
            datasets=datasets,
            trainer=self.trainers[nf_id],
        )

    def _advertise(self, nf_id: str, capability: str, tacs: tuple[int, ...]) -> None:
        self.profiles[nf_id] = profile(
            nf_id, capability=capability, tracking_areas=[tai(tac) for tac in tacs]
        )

    def _table(self, context, workspace, local_go) -> FLProcedureTable:
        return FLProcedureTable(
            server_settings=FLServerSettings(round_count=ROUNDS),
            nwdaf_context=context,
            workspace=workspace,
            training=ModelTrainingClient(local_go, 30),
            recorder=None,
        )

    # The Root

    def root(self, scopes: tuple[ScopeReference, ...]) -> FLCoordinator:
        """The coordinator of orchestration (degradation, tracking_area), triggered once."""
        go = NodeGo(self, "")
        local_go = go_api(go.handle)
        context = context_client(nf_instance_id=SERVER_ID)
        workspace = FLWorkspace(
            FederatedLearningSettings(workspace_root=self.tmp_path / "root-workspace"),
            ArtifactSettings(),
            "http://root.example",
            ArtifactDownloader(httpx.Client(transport=httpx.MockTransport(self.handle)), 30),
        )
        workspace.open()
        table = self._table(context, workspace, local_go)
        self.tables[SERVER_ID] = table
        model = SimpleNamespace(
            artifact=self._publish_base_model(),
            descriptor=SimpleNamespace(
                event="UE_COMMUNICATION",
                event_filter={},
                model_interoperability=TRAFFIC_INTEROPERABILITY,
            ),
        )
        resolver = NodeResolver(NrfClient(local_go, 30))

        def planner(request):
            self.requests.append(request)
            source = TrackingAreaTopology(resolver, request.scopes, epochs=1, proximal_mu=0.01)
            return TopologyPlanner(
                topology=source, resolver=resolver, nwdaf_context=context, recorder=None
            )

        policy = Mock()
        policy.take_intents.return_value = (
            RetrainIntent(
                family_key=FAMILY,
                triggering_scope_key=scopes[0].scope_key,
                active_scope_keys=tuple(scope.scope_key for scope in scopes),
                active_scopes=scopes,
                created_at=datetime.now(UTC),
            ),
        )
        resolver_adrf = AdrfResolver(AdrfSettings(), NrfClient(local_go, 30))
        coordinator = FLCoordinator(
            orchestration=OrchestrationSettings(trigger="degradation", topology="tracking_area"),
            server_settings=FLServerSettings(round_count=ROUNDS),
            parts=CoordinatorParts(
                nwdaf_context=context,
                catalog=SimpleNamespace(current=lambda family: model),
                workspace=workspace,
                procedures=table,
                transports=RoundModelTransports(
                    resolver_adrf,
                    AdrfModelTransport(resolver_adrf, context, AdrfModelClient(local_go, 30)),
                ),
                planners=planner,
            ),
            closed_loop=ClosedLoopHooks(
                policy, lambda *_args: Conclusion(FLProcedureState.COMPLETE), Mock()
            ),
            terminal_status_ttl_seconds=60,
        )
        self._coordinators.append(coordinator)
        coordinator.accept_policy_intents()
        return coordinator

    def _publish_base_model(self):
        repository = ArtifactRepository(
            self.tmp_path / "repository", ArtifactSettings(), "http://root.example"
        )
        repository.open()
        path = self.tmp_path / "initial.tar.gz"
        build_seed_bundle(
            SEEDS / "initial",
            path,
            model_id=1,
            event=None,
            model_interoperability=TRAFFIC_INTEROPERABILITY,
        )
        artifact = repository.publish(path)
        self.files[artifact.url] = artifact.path.read_bytes()
        return artifact

    def close(self) -> None:
        for coordinator in self._coordinators:
            coordinator.close()
        for datasets in self._datasets:
            datasets.shutdown()
        for engine in self.engines.values():
            engine.close()
        for table in self.tables.values():
            table.close()


def monitored(leaves: dict[str, int]) -> tuple[ScopeReference, ...]:
    return tuple(
        ScopeReference(
            scope_key=f"scope-{tac}",
            consumer_id=nf_id,
            model_ids=(1,),
            ml_event="UE_COMMUNICATION",
            ml_event_filter={"networkArea": area(tac)},
            target_ue=GROUP,
        )
        for nf_id, tac in leaves.items()
    )


def build(tmp_path) -> Network:
    """Two Branches over two Leaves each, and one Leaf no Branch covers."""
    network = Network(tmp_path)
    for nf_id, tacs in BRANCHES.items():
        network.add_branch(nf_id, tacs)
        for leaf, tac in LEAVES.items():
            if tac in tacs:
                network.add_leaf(leaf, tac, nf_id)
    for leaf, tac in UNCOVERED.items():
        network.add_leaf(leaf, tac, SERVER_ID)
    return network


@pytest.fixture
def network(tmp_path):
    """Two Branches over two Leaves each, and one Leaf no Branch covers."""
    value = Network(tmp_path)
    for nf_id, tacs in BRANCHES.items():
        value.add_branch(nf_id, tacs)
        for leaf, tac in LEAVES.items():
            if tac in tacs:
                value.add_leaf(leaf, tac, nf_id)
    for leaf, tac in UNCOVERED.items():
        value.add_leaf(leaf, tac, SERVER_ID)
    yield value
    value.close()


def run(network: Network):
    """Trigger the Root and return the status the request ended with."""
    coordinator = network.root(monitored({**LEAVES, **UNCOVERED}))
    wait_until(lambda: network.requests)
    (request,) = network.requests
    wait_until(lambda: coordinator.get(request.request_id).state in FINISHED, timeout=60)
    return coordinator.get(request.request_id)


def test_two_layers_train_each_leaf_on_the_records_of_its_own_area(network):
    status = run(network)

    assert status.state is FLProcedureState.COMPLETE, status.failure_detail
    assert status.completed_rounds == ROUNDS
    # Every Leaf trained every round, on its own UE's records only, with the Root's epochs.
    for nf_id, number in {**LEAVES, **UNCOVERED}.items():
        assert network.trainers[nf_id].trained == [({number}, 1, 0.01)] * ROUNDS
    # One subscription per node, all deleted at the end.
    nodes = {*BRANCHES, *LEAVES, *UNCOVERED}
    assert sorted(nf_id for nf_id, _body in network.creates) == sorted(nodes)
    assert sorted(network.deletes) == sorted(nodes)


def test_the_creates_carry_the_data_requirement_down_to_each_leaf(network):
    status = run(network)

    assert status.state is FLProcedureState.COMPLETE, status.failure_detail
    creates = dict(network.creates)
    asked = {nf_id: body["mLEventSubscs"][0]["mLEventFilter"] for nf_id, body in creates.items()}
    assert asked == {
        **{nf_id: {"networkArea": area(*tacs)} for nf_id, tacs in BRANCHES.items()},
        **{nf_id: {"networkArea": area(tac)} for nf_id, tac in {**LEAVES, **UNCOVERED}.items()},
    }
    requirements = {}
    for nf_id, body in creates.items():
        assert body["mLEventSubscs"][0]["tgtUe"] == GROUP
        assert body["tgtRepUe"] == GROUP
        requirements[nf_id] = body["mLModelTrainInfos"][0]["dataAvReq"]
        assert requirements[nf_id]["inpEvents"] == UPF_EVENT
    for nf_id, tacs in BRANCHES.items():
        children = creates[nf_id]["flTopology"]["children"]
        assert [child["nfInstanceId"] for child in children] == [
            leaf for leaf, tac in LEAVES.items() if tac in tacs
        ]
        # A Branch hands its own time window on, and each Leaf retrieves that window.
        window = requirements[nf_id]["timeWindows"]
        for child in children:
            assert requirements[child["nfInstanceId"]]["timeWindows"] == window
            (retrieval, *_others) = network.adrfs[child["nfInstanceId"]].requests_to(
                "POST", RETRIEVAL
            )
            assert json.loads(retrieval.content)["timePeriod"] == window[0]


@pytest.mark.parametrize(
    "failing", [leaf_id(1), leaf_id(5)], ids=("leaf-under-a-branch", "direct-leaf")
)
def test_a_failed_leaf_fails_the_round_and_the_training_without_repair(network, failing):
    network.trainers[failing].fail = True

    status = run(network)

    assert status.state is FLProcedureState.FAILED
    assert status.failure_cause == "ROUND_FAILED"
    assert status.completed_rounds == 0
    # No node is asked again, and every subscription is deleted.
    nodes = sorted({*BRANCHES, *LEAVES, *UNCOVERED})
    assert sorted(nf_id for nf_id, _body in network.creates) == nodes
    assert sorted(network.deletes) == nodes
