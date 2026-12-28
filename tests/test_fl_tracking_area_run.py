"""A degradation-triggered hierarchical run on traffic data, two layers, in one process.

The Root coordinator groups the monitored Leaves by tracking area; the Branches and the Leaves
are real FL Client engines, and every Leaf trains on the records it retrieves from ADRF. The
Root then validates the candidate through the Branches and publishes it. Only the NRF, ADRF,
UDM and the transport between the nodes are fakes.
"""

import json
import threading
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest
from adrf_fake import ADRF, RETRIEVAL, FakeGo, new_coordinator, search_result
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
from test_fl_client import two_input_seed, upf_notifications
from test_fl_discovery import profile
from test_fl_tracking_area_topology import tai
from test_publication import seed_state, stored_record

from py_mtlf.app import _planners
from py_mtlf.clients.adrf import AdrfModelClient
from py_mtlf.clients.artifacts import ArtifactDownloader
from py_mtlf.clients.model_training import ModelTrainingClient
from py_mtlf.clients.nrf import NrfClient
from py_mtlf.config import (
    AdrfSettings,
    ArtifactSettings,
    ClientTrainingSettings,
    FederatedLearningSettings,
    FLServerSettings,
    ModelProvisionSettings,
    OrchestrationSettings,
    PublicationSettings,
    SeedModelSettings,
    ValidationSettings,
)
from py_mtlf.core.accuracy_policy import RetrainIntent, ScopeReference
from py_mtlf.core.adrf_discovery import AdrfResolver
from py_mtlf.core.artifacts import ArtifactRepository
from py_mtlf.core.fl.branch import BranchWork
from py_mtlf.core.fl.coordinator import (
    ClosedLoopHooks,
    CoordinatorParts,
    FLCoordinator,
)
from py_mtlf.core.fl.discovery import NodeResolver
from py_mtlf.core.fl.final_validation import FinalValidation
from py_mtlf.core.fl.participant import FLProcedureState
from py_mtlf.core.fl.procedure_table import FLProcedureTable
from py_mtlf.core.fl.publication import PublicationCoordinator
from py_mtlf.core.fl.round_model_adrf import AdrfModelTransport, RoundModelTransports
from py_mtlf.core.fl.trainer import FederatedTrainer
from py_mtlf.core.fl.workloads import TrafficWorkload
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.model_records import DurableModelStateRepository
from py_mtlf.core.seed_catalog import ModelCatalog
from py_mtlf.core.seed_import import build_seed_bundle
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

FAMILY = "ue-communication-default"
GROUP = {"intGroupIds": ["group-G"]}
ROUNDS = 2
# Each Branch and Leaf by the tracking areas it serves; UE number k is in area k.
BRANCHES = {branch_id(1): (1, 2), branch_id(2): (3, 4)}
LEAVES = {leaf_id(number): number for number in (1, 2, 3, 4)}
UNCOVERED = {leaf_id(5): 5}
UPF_EVENT = [{"upfEvent": "USER_DATA_USAGE_TRENDS"}]
NODES = sorted({*BRANCHES, *LEAVES, *UNCOVERED})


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
        if request.url.path.startswith(ADRF_MODEL_RECORDS_PATH):
            return self._network.round_model(request)
        return super().handle(request)

    def _to_parent(self, payload: dict) -> int:
        table = self._network.tables[self._parent]
        table.receive_notification(NwdafMLModelTrainNotif.model_validate(payload))
        return 204


class Network:
    """The Root, the Branches and the Leaves, and the NRF and artifact endpoints they share."""

    def __init__(self, tmp_path, *, leaf_training: dict | None = None) -> None:
        self.tmp_path = tmp_path
        # What the Leaves' client.training sets besides the defaults.
        self.leaf_training = leaf_training or {}
        # Read when the Root starts.
        self.server_settings = FLServerSettings(
            round_count=ROUNDS,
            client_training=ClientTrainingSettings(epochs=1, proximal_mu=0.01),
        )
        self.trigger_delay_seconds: float = 0
        self.seed_dir = SEEDS / "initial"
        # With an ADRF for the round models, what it stored, was asked for and deleted.
        self.adrf_round_models = False
        self.round_models: dict[str, dict] = {}
        self.round_model_reads: list[str] = []
        self.round_model_deletes: list[str] = []
        self.works: dict[str, BranchWork] = {}
        self.profiles: dict[str, dict] = {}
        self.engines = {}
        self.tables: dict[str, FLProcedureTable] = {}
        self.trainers: dict[str, LeafTrainer] = {}
        self.adrfs: dict[str, FakeGo] = {}
        self.creates: list[tuple[str, dict]] = []
        self.deletes: list[str] = []
        # The requests the Root planned for.
        self.requests = []
        # A node in this set is handed the base model to validate instead of the candidate.
        self.wrong_candidate: set[str] = set()
        # What the Root published: its catalog, journal and the ADRF store request.
        self.catalog: ModelCatalog | None = None
        self.model_state: DurableModelStateRepository | None = None
        self.stored_models: list[dict] = []
        self.files: dict[str, bytes] = {}
        self.coordinators = []
        self._publications = []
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
            # The ADRF's model service; without one the round models are delivered by URL.
            adrf = ADRF if self.adrf_round_models else None
            result = search_result(params["service-names"], adrf)
            return httpx.Response(200, request=request, json=result)
        if "target-nf-instance-id" in params:
            found = [self.profiles[params["target-nf-instance-id"]]]
        else:
            found = list(self.profiles.values())
        result = {"validityPeriod": 0, "nfInstances": found}
        return httpx.Response(200, request=request, json=result)

    def round_model(self, request: httpx.Request) -> httpx.Response:
        """The ADRF's ML model store for the round models; it serves its own copy of each."""
        if request.method == "DELETE":
            self.round_model_deletes.append(request.url.path.rsplit("/", 1)[-1])
            return httpx.Response(204, request=request)
        if request.method == "GET":
            store = request.url.params["store-trans-id"]
            self.round_model_reads.append(store)
            return httpx.Response(200, request=request, json=self.round_models[store])
        record = json.loads(request.content)
        store = f"store-{len(self.round_models)}"
        info = record["mlModelInfo"][0]
        url = f"{ADRF}{ADRF_MODEL_RECORDS_PATH}/{store}/model"
        original = httpx.Request("GET", info["mlFileAddr"]["mLModelUrl"])
        self.files[url] = self.handle(original).content
        info["mlFileAddr"] = {"mLModelUrl": url}
        record["modelStoreResult"] = {
            "modelUniqueId": info["modelUniqueId"],
            "storeResult": "ML_MODEL_FILE_STORED_IN_ADRF",
        }
        self.round_models[store] = record
        location = f"{ADRF}{ADRF_MODEL_RECORDS_PATH}/{store}"
        return httpx.Response(201, request=request, headers={"Location": location}, json=record)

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
            if nf_id in self.wrong_candidate and patch.ml_accuracy_check_flag:
                model = patch.ml_model_infos[0].model_dump(by_alias=True, mode="json")
                model["mLFileAddr"] = {"mLModelUrl": self.base_url}
                patch = NwdafMLModelTrainSubscPatch.model_validate(
                    {**json.loads(request.content), "mLModelInfos": [model]}
                )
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
        self.works[nf_id] = work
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
        training = settings.training.model_copy(update=self.leaf_training)
        settings = settings.model_copy(update={"training": training})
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
        repository = self._open_catalog()
        orchestration = OrchestrationSettings(trigger="degradation", topology="tracking_area")
        planners = self._planners(orchestration, context, local_go)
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
            # A delay under a second, which the configured integer cannot express.
            orchestration=orchestration.model_copy(
                update={"trigger_delay_seconds": self.trigger_delay_seconds}
            ),
            server_settings=self.server_settings,
            parts=CoordinatorParts(
                nwdaf_context=context,
                catalog=self.catalog,
                workspace=workspace,
                procedures=table,
                transports=RoundModelTransports(
                    resolver_adrf,
                    AdrfModelTransport(resolver_adrf, context, AdrfModelClient(local_go, 30)),
                ),
                planners=planners,
            ),
            closed_loop=self._closed_loop(policy, repository, workspace, context),
            terminal_status_ttl_seconds=60,
        )
        self.coordinators.append(coordinator)
        coordinator.accept_policy_intents()
        return coordinator

    def _planners(self, orchestration, context, local_go):
        """The planners as app.py wires them from the settings, keeping each request."""
        settings = FederatedLearningSettings(
            server=self.server_settings, orchestration=orchestration
        )
        services = SimpleNamespace(nwdaf_context=context, recorder=None)
        planners = _planners(settings, services, NodeResolver(NrfClient(local_go, 30)))

        def planner(request):
            self.requests.append(request)
            return planners(request)

        return planner

    def _open_catalog(self) -> ArtifactRepository:
        """The Root's catalog with the traffic seed model, which the nodes download."""
        repository = ArtifactRepository(
            self.tmp_path / "repository", ArtifactSettings(), "http://root.example"
        )
        repository.open()
        path = self.tmp_path / "initial.tar.gz"
        build_seed_bundle(
            self.seed_dir,
            path,
            model_id=1,
            event="UE_COMMUNICATION",
            model_interoperability=TRAFFIC_INTEROPERABILITY,
        )
        artifact = repository.publish(path)
        self.base_url = artifact.url
        self.files[artifact.url] = artifact.path.read_bytes()
        seed = SeedModelSettings(
            family_id=FAMILY,
            model_id=1,
            artifact_key=artifact.key,
            event="UE_COMMUNICATION",
            model_interoperability=TRAFFIC_INTEROPERABILITY,
        )
        self.catalog = ModelCatalog(ModelProvisionSettings(seed_models=(seed,)), repository)
        self.catalog.open()
        self.model_state = DurableModelStateRepository(self.tmp_path / "model-state")
        self.model_state.open(seed_state(FAMILY, artifact.key))
        self.catalog.restore(self.model_state.snapshot())
        return repository

    def _closed_loop(self, policy, repository, workspace, context) -> ClosedLoopHooks:
        """Final validation and publication as app.py wires them, with an ADRF model store."""

        def model_store(request: httpx.Request) -> httpx.Response:
            if request.url.path == NRF_DISCOVERY_PATH:
                service = request.url.params["service-names"]
                return httpx.Response(200, json=search_result(service, ADRF))
            assert request.url.path == ADRF_MODEL_RECORDS_PATH
            if request.method == "GET":
                return httpx.Response(204)
            record = stored_record(request.content)
            self.stored_models.append(record)
            location = f"{ADRF}{ADRF_MODEL_RECORDS_PATH}/store-a"
            return httpx.Response(201, headers={"Location": location}, json=record)

        go = go_api(model_store)
        publication = PublicationCoordinator(
            PublicationSettings(directory=self.tmp_path / "publications"),
            self.model_state,
            self.catalog,
            repository,
            workspace,
            AdrfResolver(AdrfSettings(), NrfClient(go, 30)),
            context,
            AdrfModelClient(go, 30),
        )
        publication.open()
        self._publications.append(publication)
        tail = FinalValidation(
            self.server_settings,
            workspace,
            policy,
            self.catalog,
            publication,
            Mock(),
        )
        return ClosedLoopHooks(policy, tail.conclude, tail.mark_scope_adopted)

    def close(self) -> None:
        for coordinator in self.coordinators:
            coordinator.close()
        for publication in self._publications:
            publication.stop()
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


def build(tmp_path, **options) -> Network:
    """Two Branches over two Leaves each, and one Leaf no Branch covers."""
    network = Network(tmp_path, **options)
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
    value = build(tmp_path)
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

    assert status.state is FLProcedureState.CUTOVER_PENDING, status.failure_detail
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

    assert status.state is FLProcedureState.CUTOVER_PENDING, status.failure_detail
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


def test_the_candidate_is_validated_and_published_with_one_record_per_leaf(network):
    status = run(network)

    assert status.state is FLProcedureState.CUTOVER_PENDING, status.failure_detail
    leaves = {**LEAVES, **UNCOVERED}
    (publication,) = network.model_state.snapshot().pending_publications
    # Each Leaf's sample count and evidence, over its own area; no Branch in either.
    assert [
        item.participant_nf_instance_id for item in publication.participants_and_sample_counts
    ] == sorted(leaves)
    evidence = {item.participant_nf_instance_id: item for item in publication.validation_evidence}
    assert sorted(evidence) == sorted(leaves)
    for nf_id, number in leaves.items():
        summary = evidence[nf_id]
        event = summary.training_scope.event_subscription
        assert event["mLEventFilter"] == {"networkArea": area(number)}
        assert summary.evaluation_sample_count > 0
        assert summary.base.absolute_actual_sum > 0
    # The published model replaces the seed, and the Leaves may fetch it.
    assert network.catalog.current(FAMILY).model_id == publication.reserved_model_id != 1
    (stored,) = network.stored_models
    allowed = {item["nfInstanceId"] for item in stored["mlModelInfo"][0]["allowConsumerList"]}
    assert allowed == {SERVER_ID, *leaves}
    # The last Leaf scope to adopt the model completes the request.
    (coordinator,) = network.coordinators
    scopes = [scope.scope_key for scope in network.requests[0].scopes]
    adopted = [
        coordinator.cutover_adopted(FAMILY, publication.reserved_model_id, scope)
        for scope in scopes
    ]
    assert adopted == [False] * (len(scopes) - 1) + [True]
    assert coordinator.get(status.request_id).state is FLProcedureState.COMPLETE
    # The Root's workspace files are released with the request.
    coordinator.close()
    assert list((network.tmp_path / "root-workspace").iterdir()) == []


@pytest.mark.parametrize(
    "failing", [leaf_id(1), leaf_id(5)], ids=("leaf-under-a-branch", "direct-leaf")
)
def test_a_leaf_failing_final_validation_fails_the_training(network, failing):
    network.wrong_candidate.add(failing)

    status = run(network)

    assert status.state is FLProcedureState.FAILED
    assert status.completed_rounds == ROUNDS
    assert network.stored_models == []
    assert network.catalog.current(FAMILY).model_id == 1
    assert sorted(network.deletes) == sorted({*BRANCHES, *LEAVES, *UNCOVERED})


def test_the_round_models_reach_both_layers_through_adrf(network):
    network.adrf_round_models = True

    status = run(network)

    assert status.state is FLProcedureState.CUTOVER_PENDING, status.failure_detail
    # One record per fitting round and one for the candidate, each naming every node.
    assert len(network.round_models) == ROUNDS + 1
    for record in network.round_models.values():
        consumers = record["mlModelInfo"][0]["allowConsumerList"]
        assert sorted(item["nfInstanceId"] for item in consumers) == NODES
    # Every node fetched every model from ADRF, and the Root removed them all.
    assert Counter(network.round_model_reads) == dict.fromkeys(network.round_models, len(NODES))
    assert sorted(network.round_model_deletes) == sorted(network.round_models)


def test_the_configured_local_training_reaches_every_leaf(network):
    network.server_settings = network.server_settings.model_copy(
        update={"client_training": ClientTrainingSettings(epochs=2, proximal_mu=0.05)}
    )

    status = run(network)

    assert status.state is FLProcedureState.CUTOVER_PENDING, status.failure_detail
    creates = dict(network.creates)
    for nf_id, number in {**LEAVES, **UNCOVERED}.items():
        instruction = creates[nf_id]["flTopology"]
        assert instruction["reportAfter"] == {"count": 2, "unit": "epoch"}
        assert instruction["strategy"]["methodParameters"] == {"proximalMu": 0.05}
        assert network.trainers[nf_id].trained == [({number}, 2, 0.05)] * ROUNDS


@pytest.mark.parametrize(
    ("candidate_error", "state", "published"),
    [
        pytest.param(30.0, FLProcedureState.VALIDATION_REJECTED, 0, id="beyond-the-limit"),
        pytest.param(21.0, FLProcedureState.CUTOVER_PENDING, 1, id="within-the-limit"),
    ],
)
def test_the_enforced_gate_judges_the_regression_of_one_leaf(
    network, monkeypatch, caplog, candidate_error, state, published
):
    network.server_settings = network.server_settings.model_copy(
        update={"final_validation": ValidationSettings(enforce_performance_gate=True)}
    )
    measure = TrafficWorkload.validation_metrics

    def measured(workload, job, base, candidate):
        """WAPE 0.2 for the base everywhere; 0.1 for the candidate except in area 2."""
        evaluation = measure(workload, job, base, candidate)
        (event,) = job.value.ml_event_subscriptions
        regressing = event.ml_event_filter == {"networkArea": area(2)}
        return replace(
            evaluation,
            base_error=20.0,
            base_actual=100.0,
            candidate_error=candidate_error if regressing else 10.0,
            candidate_actual=100.0,
        )

    monkeypatch.setattr(TrafficWorkload, "validation_metrics", measured)

    status = run(network)

    assert status.state is state, status.failure_detail
    # The Leaf's regression is the only reason: the run as a whole improved.
    rejected = "reasons=('scope_regression_exceeded:scope-2',)" in caplog.text
    assert rejected is (published == 0)
    assert len(network.stored_models) == published
    assert (network.catalog.current(FAMILY).model_id == 1) is (published == 0)
    assert sorted(network.deletes) == NODES


def test_the_experiment_settings_work_together_in_two_layers(tmp_path):
    network = build(
        tmp_path,
        leaf_training={
            "validation_split": "oldest_and_newest",
            "training_window_seconds": 30,
        },
    )
    network.seed_dir = two_input_seed(tmp_path / "two-input")
    network.trigger_delay_seconds = 0.3
    try:
        triggered_at = datetime.now(UTC)
        status = run(network)

        assert status.state is FLProcedureState.CUTOVER_PENDING, status.failure_detail
        (publication,) = network.model_state.snapshot().pending_publications
        # Of the 88 windows of 100 rows, three from each end validate, and the last 30 s of
        # the rows between hold 18.
        counts = publication.participants_and_sample_counts
        assert [item.sample_count for item in counts] == [18] * 5
        evidence = publication.validation_evidence
        assert [item.evaluation_sample_count for item in evidence] == [6] * 5
        # The data was asked for after the wait.
        (window,) = network.creates[0][1]["mLModelTrainInfos"][0]["dataAvReq"]["timeWindows"]
        stop = datetime.fromisoformat(window["stopTime"])
        assert stop - triggered_at >= timedelta(seconds=0.3)
    finally:
        network.close()


def hold_data_retrieval(network: Network, nf_id: str):
    """Keep the Leaf in its data retrieval until the second event is set."""
    reached, release = threading.Event(), threading.Event()

    def held(fetch_id: str) -> list[dict]:
        reached.set()
        release.wait(30)
        return records_of(fetch_id)

    network.adrfs[nf_id].notifications = held
    return reached, release


def test_deleting_a_branch_during_preparation_leaves_nothing_below_it(network):
    reached, release = hold_data_retrieval(network, leaf_id(1))
    coordinator = network.root(monitored({**LEAVES, **UNCOVERED}))
    assert reached.wait(20)

    # The Root gives up, deleting its Branches while one still waits for its first Leaf.
    coordinator.close()

    wait_until(lambda: {nf_id for nf_id, _body in network.creates} == set(network.deletes))
    created = [nf_id for nf_id, _body in network.creates]
    assert leaf_id(1) in created
    assert leaf_id(2) not in created
    release.set()
    # No Leaf kept a resource, so the next training gets every one of them.
    network.requests.clear()
    status = run(network)
    assert status.state is FLProcedureState.CUTOVER_PENDING, status.failure_detail


def test_a_closing_branch_deletes_what_it_created_and_creates_no_more(network):
    reached, release = hold_data_retrieval(network, leaf_id(1))
    coordinator = network.root(monitored({**LEAVES, **UNCOVERED}))
    assert reached.wait(20)

    network.works[branch_id(1)].close()

    (request,) = network.requests
    wait_until(lambda: coordinator.get(request.request_id).state in FINISHED)
    release.set()
    assert coordinator.get(request.request_id).state is FLProcedureState.FAILED
    created = [nf_id for nf_id, _body in network.creates]
    assert leaf_id(2) not in created
    wait_until(lambda: set(network.deletes) == set(created))


def test_a_later_procedure_hands_the_published_model_down_as_an_adrf_reference(network):
    network.adrf_round_models = True
    first = run(network)
    assert first.state is FLProcedureState.CUTOVER_PENDING, first.failure_detail
    published = network.catalog.current(FAMILY)
    # The Root's ADRF keeps the published record the nodes now read.
    (stored,) = network.stored_models
    store = published.adrf_reference.store_trans_id
    network.round_models[store] = stored
    network.files[stored["mlModelInfo"][0]["mlFileAddr"]["mLModelUrl"]] = (
        published.artifact.path.read_bytes()
    )
    (coordinator,) = network.coordinators
    for scope in network.requests[0].scopes:
        coordinator.cutover_adopted(FAMILY, published.model_id, scope.scope_key)
    nodes = {*BRANCHES, *LEAVES, *UNCOVERED}
    creates, reads = len(network.creates), Counter(network.round_model_reads)
    # The first procedure started from the seed model, which is served by URL.
    seed = {"event": "UE_COMMUNICATION", "mLFileAddr": {"mLModelUrl": network.base_url}}
    assert [body["mLModelInfos"] for _nf_id, body in network.creates] == [[seed]] * len(nodes)

    coordinator.accept_policy_intents()
    wait_until(lambda: len(network.requests) == 2)
    request = network.requests[1]
    wait_until(lambda: coordinator.get(request.request_id).state in FINISHED, timeout=60)

    second = coordinator.get(request.request_id)
    assert second.state is FLProcedureState.CUTOVER_PENDING, second.failure_detail
    base = {
        "event": "UE_COMMUNICATION",
        "modelUniqueId": published.model_id,
        "mLModelAdrf": {"adrfId": published.adrf_reference.adrf_instance_id, "storTransId": store},
    }
    # The Root and each Branch hand the same reference down, and every Leaf reads it.
    later = network.creates[creates:]
    assert sorted(nf_id for nf_id, _body in later) == sorted(nodes)
    assert [body["mLModelInfos"] for _nf_id, body in later] == [[base]] * len(nodes)
    assert (Counter(network.round_model_reads) - reads)[store] == len({*LEAVES, *UNCOVERED})
