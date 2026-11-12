"""FLProcedure through its public entry points.

The FL Clients, the local Go, NRF and ADRF are behind httpx.MockTransport. A fake Client answers
the Server's Create, PATCH and DELETE and notifies the procedure through the table, as the
Server's callback route does.
"""

import copy
import json
import threading
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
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
from py_mtlf.core.artifacts import ArtifactMetadata, ArtifactRepository
from py_mtlf.core.fl.artifacts import RoundGlobalArtifact
from py_mtlf.core.fl.participant import ParticipantTarget, ProcedureSpec
from py_mtlf.core.fl.procedure import RoundPolicy, select_round
from py_mtlf.core.fl.procedure_table import FLProcedureTable
from py_mtlf.core.fl.round_model_adrf import AdrfModelTransport, RoundModelTransports
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.fl_experiment import FLExperimentRegistry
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

    def create(self, body: dict) -> dict:
        self.creates.append(body)
        if self.notify_during_create:
            self.notify(self.world.preparation_result(self.nf_id, body))
        if self.auto_prepare:
            # Preparing takes the Client a moment; its result is a notification.
            threading.Timer(
                0.05,
                lambda: self.notify({"mLModelInfos": [self.world.model_json(self.world.base_url)]}),
            ).start()
        return body

    def patch(self, body: dict) -> int:
        self.patches.append(body)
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
    ) -> None:
        self.tmp_path = tmp_path
        self.adrf = adrf
        # (base, candidate) absolute error sums a Client reports in its final validation.
        self.validation_errors: dict[str, tuple[float, float]] = {}
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict] = []
        self.files: dict[str, bytes] = {}
        self.clients = {nf_id: FakeClient(self, nf_id) for nf_id in ROOT}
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
        )
        self.table = FLProcedureTable(
            server_settings=self.settings,
            nwdaf_context=context,
            workspace=self.server_workspace,
            training=ModelTrainingClient(self.go, 30),
            experiments=FLExperimentRegistry(),
            recorder=None,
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
                        apiRoot=ROOT[nf_id],
                    ),
                    topology=(
                        FlTopologyNode.model_validate(topologies[nf_id])
                        if nf_id in topologies
                        else None
                    ),
                )
                for nf_id in ROOT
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
            payload["flTopologyReport"] = {
                "nfInstanceId": nf_id,
                "children": [
                    {
                        "nfInstanceId": LEAF,
                        "status": "ACTIVE",
                        "statusTimestamp": "2026-11-13T00:00:00Z",
                    }
                ],
            }
        return payload

    @staticmethod
    def model_json(url: str) -> dict:
        return {"event": IMAGE_EVENT, "mLFileAddr": {"mLModelUrl": url}}

    def local_result(self, client: FakeClient, patch: dict) -> dict:
        """The Client's ROUND_LOCAL result for the round input the PATCH delivered."""
        correlation_id = client.creates[0]["mlCorreId"]
        if patch.get("mLAccChkFlg"):
            return self.validation_result(client, patch)
        branch = bool(client.creates[0].get("flTopology", {}).get("children"))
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
                    "training_sample_count": SAMPLES[client.nf_id],
                    **(
                        {
                            "subordinate_participants": [
                                {
                                    "participant_nf_instance_id": LEAF,
                                    "training_sample_count": SAMPLES[client.nf_id],
                                }
                            ]
                        }
                        if branch
                        else {
                            "dataset_evidence": {
                                "workload_profile": "image_classification",
                                "dataset": "mnist",
                                "training_sample_count": SAMPLES[client.nf_id],
                            }
                        }
                    ),
                },
            },
        )
        self.files[published.url] = published.path.read_bytes()
        return {"roundInd": patch["roundInd"], "mLModelInfos": [self.model_json(published.url)]}

    def validation_result(self, client: FakeClient, patch: dict) -> dict:
        """The Client's ACCURACY_CHECK result: the candidate is better than the base."""
        correlation_id = client.creates[0]["mlCorreId"]
        base_error, candidate_error = self.validation_errors.get(client.nf_id, (5.0, 2.0))
        scope = TrainingScopeDescriptor.from_training_request(
            NwdafMLModelTrainSubsc.model_validate(client.creates[0]), 0
        )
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
                    "training_scope": scope.model_dump(by_alias=True, mode="json"),
                    "evaluation": {
                        "evaluation_stage": "FINAL_VALIDATION",
                        "evaluation_sample_count": 10,
                        "start_time": "2026-11-13T00:00:00Z",
                        "end_time": "2026-11-13T00:10:00Z",
                        "base": {"absolute_error_sum": base_error, "absolute_actual_sum": 10.0},
                        "candidate": {
                            "absolute_error_sum": candidate_error,
                            "absolute_actual_sum": 10.0,
                        },
                    },
                },
            },
        )
        self.files[published.url] = published.path.read_bytes()
        return {"roundInd": patch["roundInd"], "mLModelInfos": [self.model_json(published.url)]}

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content) if request.content else {}
        self.bodies.append(body)
        path = request.url.path
        if path == NRF_DISCOVERY_PATH:
            return httpx.Response(
                200,
                request=request,
                json=search_result(
                    request.url.params["service-names"], ADRF_ROOT if self.adrf else None
                ),
            )
        if path.startswith(ADRF_MODEL_RECORDS_PATH):
            return self.adrf_answer(request, body)
        client = self.clients[_client_of(request)]
        if request.method == "POST" and client.create_status != 201:
            return httpx.Response(client.create_status, request=request)
        if request.method == "POST":
            location = f"{ROOT[client.nf_id]}{ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH}/{client.nf_id}"
            return httpx.Response(
                201, request=request, headers={"Location": location}, json=client.create(body)
            )
        if request.method == "PATCH":
            return httpx.Response(client.patch(body), request=request)
        client.deleted += 1
        return httpx.Response(204, request=request)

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


def _client_of(request: httpx.Request) -> str:
    root = request.headers[TARGET_API_ROOT_HEADER]
    return next(nf_id for nf_id, value in ROOT.items() if value == root)


@pytest.fixture
def world(tmp_path):
    value = World(tmp_path)
    yield value
    value.close()


def metadata(artifact) -> ArtifactMetadata:
    return ArtifactMetadata(
        key=artifact.digest,
        size_bytes=artifact.path.stat().st_size,
        path=artifact.path,
        url=artifact.url,
    )


def first_weight(bundle):
    return next(iter(bundle.model.state_dict().values())).flatten()[0].item()


def test_round_is_delivered_through_adrf_and_aggregated_by_sample_count(world):
    procedure = world.start()
    outcomes = world.prepared(procedure)
    assert [item.nf_instance_id for item in outcomes] == [CLIENT_A, CLIENT_B]
    # A plain Rel-18 edge: the preparation Create carries the base model and no candidate field.
    (create,) = world.clients[CLIENT_A].creates
    assert create["suppFeats"] == "0"
    assert "flTopology" not in create
    assert create["mLPreFlag"] is True
    assert create["mLModelInfos"] == [world.model_json(world.base_url)]

    outcome = procedure.run_round(
        round_indicator=0,
        round_input=metadata(world.round_input),
        selected=[CLIENT_B, CLIENT_A],
        policy=RoundPolicy.all_required(2),
    )

    assert outcome.accepted
    assert (outcome.selected, outcome.successful, outcome.failed) == (
        (CLIENT_A, CLIENT_B),
        (CLIENT_A, CLIENT_B),
        (),
    )
    # One ADRF record per round, readable by the round's Clients, deleted when the round ends.
    (stored,) = world.adrf_requests("POST")
    assert {item["nfInstanceId"] for item in stored["mlModelInfo"][0]["allowConsumerList"]} == {
        CLIENT_A,
        CLIENT_B,
    }
    assert len(world.adrf_requests("DELETE")) == 1
    for nf_id in ROOT:
        (patch,) = world.patches(nf_id)
        (model,) = patch["mLModelInfos"]
        assert patch["roundInd"] == 0
        assert patch["mLPreFlag"] is False
        assert patch["mLTrainRepInfo"]["maxResTime"] == world.settings.round_timeout_seconds
        assert "mLFileAddr" not in model
        assert model["mLModelAdrf"]["storTransId"] == "store-1"
        assert model["modelUniqueId"] == stored["mlModelInfo"][0]["modelUniqueId"]
    # FedAvg over the local results: base + (1 * 0.1 + 3 * 0.5) / 4 on every parameter.
    aggregate = TrustedBundleLoader().load(metadata(outcome.aggregate))
    assert isinstance(outcome.aggregate.contract, RoundGlobalArtifact)
    assert outcome.aggregate.contract.fl_metadata.aggregated_training_sample_count == 4
    assert first_weight(aggregate) == pytest.approx(first_weight(world.base) + 0.4)
    # Closing the procedure deletes each Client's subscription once.
    procedure.close()
    assert [client.deleted for client in world.clients.values()] == [1, 1]


def test_round_is_delivered_by_url_when_nrf_lists_no_adrf(tmp_path):
    world = World(tmp_path, adrf=False)
    try:
        procedure = world.start()
        world.prepared(procedure)

        outcome = procedure.run_round(
            round_indicator=0,
            round_input=metadata(world.round_input),
            selected=[CLIENT_A, CLIENT_B],
            policy=RoundPolicy.all_required(2),
        )

        assert outcome.accepted
        assert world.adrf_requests("POST") == []
        (model,) = world.patches(CLIENT_A)[0]["mLModelInfos"]
        assert model["mLFileAddr"]["mLModelUrl"] == world.round_input.url
        assert "mLModelAdrf" not in model
    finally:
        world.close()


def test_a_branch_forwards_the_reference_it_was_given_without_storing_a_model(world):
    procedure = world.start()
    world.prepared(procedure)
    reference = MLEventNotification(
        event=IMAGE_EVENT, mLFileAddr=MLModelAddress(mLModelUrl="http://upper.example/model")
    )

    outcome = procedure.run_round(
        round_indicator=0,
        round_input=metadata(world.round_input),
        selected=[CLIENT_A, CLIENT_B],
        policy=RoundPolicy.all_required(2),
        reference=reference,
    )

    assert outcome.accepted
    assert world.adrf_requests("POST") == []
    assert world.patches(CLIENT_A)[0]["mLModelInfos"] == [
        {"event": IMAGE_EVENT, "mLFileAddr": {"mLModelUrl": "http://upper.example/model"}}
    ]


def test_allowed_consumers_include_the_active_children_a_branch_reported(world):
    procedure = world.start()
    world.prepared(procedure, {CLIENT_A: {"nfInstanceId": CLIENT_A, "children": [LEAF_TOPOLOGY]}})

    outcome = procedure.run_round(
        round_indicator=0,
        round_input=metadata(world.round_input),
        selected=[CLIENT_A, CLIENT_B],
        policy=RoundPolicy.all_required(2),
    )

    assert outcome.accepted
    (stored,) = world.adrf_requests("POST")
    assert {item["nfInstanceId"] for item in stored["mlModelInfo"][0]["allowConsumerList"]} == {
        CLIENT_A,
        CLIENT_B,
        LEAF,
    }


def test_a_client_that_is_gone_fails_the_round_under_all_required(world):
    procedure = world.start()
    world.prepared(procedure)
    world.clients[CLIENT_B].patch_status = 404

    outcome = procedure.run_round(
        round_indicator=0,
        round_input=metadata(world.round_input),
        selected=[CLIENT_A, CLIENT_B],
        policy=RoundPolicy.all_required(2),
    )

    assert not outcome.accepted
    assert outcome.aggregate is None
    assert (outcome.successful, outcome.failed) == ((CLIENT_A,), (CLIENT_B,))
    assert len(world.adrf_requests("DELETE")) == 1


def test_a_round_with_enough_completions_is_accepted_without_the_failed_client(world):
    procedure = world.start()
    world.prepared(procedure)
    world.clients[CLIENT_B].patch_status = 503
    policy = RoundPolicy("priority", 1, 1.0, 1, True, 0.5)

    outcome = procedure.run_round(
        round_indicator=0,
        round_input=metadata(world.round_input),
        selected=[CLIENT_A, CLIENT_B],
        policy=policy,
    )

    assert outcome.accepted
    assert outcome.failed == (CLIENT_B,)
    assert outcome.aggregate.contract.fl_metadata.aggregated_training_sample_count == 1


def test_a_delay_notification_extends_the_deadline_once(world):
    procedure = world.start()
    world.prepared(procedure)
    world.clients[CLIENT_A].delay_before_result = 4

    outcome = procedure.run_round(
        round_indicator=0,
        round_input=metadata(world.round_input),
        selected=[CLIENT_A, CLIENT_B],
        policy=RoundPolicy.all_required(2),
    )

    assert outcome.accepted
    grants = [patch for patch in world.patches(CLIENT_A) if "roundInd" not in patch]
    assert grants == [{"mLTrainRepInfo": {"maxResTime": 4}}]


def test_a_preparation_result_that_beats_the_create_response_is_accepted(world):
    procedure = world.start()
    world.clients[CLIENT_A].notify_during_create = True
    world.clients[CLIENT_B].notify_during_create = True
    topologies = {nf_id: FlTopologyNode(nfInstanceId=nf_id, priority=1) for nf_id in ROOT}

    procedure.add_participants(
        [
            ParticipantTarget(
                nf_id,
                SelectedTarget(
                    nfInstanceId=nf_id,
                    nfServiceInstanceId="svc",
                    serviceName="nnwdaf-mlmodeltraining",
                    apiRoot=ROOT[nf_id],
                ),
                topology=topology,
            )
            for nf_id, topology in topologies.items()
        ]
    )
    outcomes = procedure.collect_preparation()

    assert [item.failure for item in outcomes] == ["", ""]
    assert all(item.notification.fl_topology_report for item in outcomes)
    assert world.clients[CLIENT_A].creates[0]["suppFeats"] == "4"


def test_a_rejected_creation_is_reported_for_that_participant_only(world):
    procedure = world.start()
    world.clients[CLIENT_B].create_status = 403

    outcomes = {item.nf_instance_id: item for item in world.prepared(procedure)}

    assert outcomes[CLIENT_A].failure == ""
    assert outcomes[CLIENT_A].resource_location
    assert outcomes[CLIENT_B].failure == "REQUIREMENTS_NOT_MET"
    assert outcomes[CLIENT_B].resource_location == ""


def test_select_round_orders_by_priority_and_honours_fraction_and_minimum():
    priorities = {"a": 10, "b": 30, "c": 20, "d": 30}
    policy = RoundPolicy("priority", 1, 0.5, 1, False, 1.0)
    assert select_round(priorities, policy) == ("b", "d")
    assert select_round(priorities, RoundPolicy("priority", 1, 0.1, 3, False, 1.0)) == (
        "b",
        "c",
        "d",
    )
    assert select_round(priorities, RoundPolicy.all_required(4)) == ("a", "b", "c", "d")


def test_the_completion_rate_decides_acceptance_only_when_failures_are_accepted():
    strict = RoundPolicy.all_required(3)
    lenient = RoundPolicy("priority", 1, 1.0, 1, True, 0.66)
    assert not strict.accepts(2, 3)
    assert lenient.accepts(2, 3)
    assert not lenient.accepts(1, 3)


def test_a_cancelled_procedure_wakes_its_waiter(world):
    procedure = world.start()
    world.prepared(procedure)
    world.clients[CLIENT_A].patch_status = 204
    results = []

    def run():
        try:
            # The Clients never answer: they neither fail nor notify.
            world.clients[CLIENT_A].notify = lambda payload: None
            world.clients[CLIENT_B].notify = lambda payload: None
            procedure.run_round(
                round_indicator=0,
                round_input=metadata(world.round_input),
                selected=[CLIENT_A, CLIENT_B],
                policy=RoundPolicy.all_required(2),
            )
        except RuntimeError as error:
            results.append(str(error))

    worker = threading.Thread(target=run)
    worker.start()
    while len(world.patches(CLIENT_B)) < 1:
        threading.Event().wait(0.01)
    procedure.cancel("parent cancelled")
    worker.join(10)

    assert results == ["parent cancelled"]
    assert [client.deleted for client in world.clients.values()] == [1, 1]
