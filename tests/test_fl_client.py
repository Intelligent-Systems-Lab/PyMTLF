"""The FL Client resource (TS 29.520 Nnwdaf_MLModelTraining) through FLClientEngine.

Peers are behind httpx.MockTransport (fl_client_world.py); bundles are real seed models.
"""

import json
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pytest
from adrf_fake import RETRIEVAL, FakeGo, new_coordinator
from fl_client_world import (
    IMAGE_EVENT,
    LEAF_ID,
    MNIST_INTEROPERABILITY,
    NODE_ID,
    SEEDS,
    TRAFFIC_INTEROPERABILITY,
    Artifacts,
    BranchGo,
    Go,
    Leaf,
    Server,
    branch_engine,
    client_engine,
    image_settings,
    mnist_shard,
    published_manifest,
    recorder,
    traffic_settings,
    wait_state,
)
from harness_log_lines import assert_logged
from sklearn.preprocessing import StandardScaler

from py_mtlf.config import NotificationSettings
from py_mtlf.core.fl.client import FLClientCapacityError, FLClientState
from py_mtlf.core.fl.trainer import FederatedTrainer
from py_mtlf.wire.fl_topology import FlTopologyReport
from py_mtlf.wire.ml_model_training import NwdafMLModelTrainSubsc, NwdafMLModelTrainSubscPatch
from py_mtlf.wire.training_errors import InvalidMessageError, RequirementsError

CIFAR_INTEROPERABILITY = "pymtlf-image-classification-cifar10"
PROCESS = "99999999-9999-4999-8999-999999999999"
OTHER_PROCESS = "88888888-8888-4888-8888-888888888888"
PARENT = "http://parent-a.example/callbacks/training/prep-a"
AREA = {"tais": [{"plmnId": {"mcc": "466", "mnc": "92"}, "tac": "000001"}]}
LEAF_TOPOLOGY = {
    "nfInstanceId": NODE_ID,
    "strategy": {
        "method": "fedProx",
        "aggregation": "sampleWeighted",
        "methodParameters": {"proximalMu": 0.01},
    },
    "reportAfter": {"count": 1, "unit": "epoch"},
}


def preparation(base_url: str, event: str, interoperability: str, **values) -> dict:
    payload = {
        "mLEventSubscs": [
            {
                "mLEvent": event,
                "mLEventFilter": {"networkArea": AREA},
                "modelInterInfo": interoperability,
            }
        ],
        "notifUri": PARENT,
        "notifCorreId": "prep-a",
        "mlCorreId": PROCESS,
        "mLPreFlag": True,
        "mLModelInfos": [{"event": event, "mLFileAddr": {"mLModelUrl": base_url}}],
        "tgtRepUe": {"intGroupIds": ["group-G"]},
        "mLModelTrainInfos": [
            {
                "dataAvReq": {
                    "inpEvents": [{"upfEvent": "USER_DATA_USAGE_TRENDS"}],
                    "minNumSamples": 1,
                    "timeWindows": [
                        {"startTime": "2026-07-01T00:00:00Z", "stopTime": "2026-07-27T00:00:00Z"}
                    ],
                },
                "timeAvReq": "PT5M",
            }
        ],
        "mLTrainRepInfo": {"maxResTime": 60},
    }
    payload.update(values)
    return payload


def traffic_preparation(base_url: str, **values) -> NwdafMLModelTrainSubsc:
    payload = preparation(base_url, "UE_COMMUNICATION", TRAFFIC_INTEROPERABILITY, **values)
    return NwdafMLModelTrainSubsc.model_validate(payload)


def leaf_preparation(base_url: str = "http://server.example/base", **values) -> dict:
    values = {"suppFeats": "4", "flTopology": LEAF_TOPOLOGY, **values}
    return preparation(base_url, IMAGE_EVENT, MNIST_INTEROPERABILITY, **values)


def round_patch(model: dict, round_ind: int, **values) -> NwdafMLModelTrainSubscPatch:
    return NwdafMLModelTrainSubscPatch.model_validate(
        {
            "mLPreFlag": False,
            "roundInd": round_ind,
            "mLModelInfos": [model],
            "mLTrainRepInfo": {"maxResTime": 60},
            **values,
        }
    )


def file_model(event: str, url: str) -> dict:
    return {"event": event, "mLFileAddr": {"mLModelUrl": url}}


def upf_notifications(fetch_id: str) -> list[dict]:
    """One UPF notification with 100 per-second observations of the UE behind the fetch ID."""
    start = datetime(2026, 7, 20, tzinfo=UTC)
    volume = {
        "totalVolume": 1,
        "ulVolume": 2,
        "dlVolume": 3,
        "totalNbOfPackets": 4,
        "ulNbOfPackets": 5,
        "dlNbOfPackets": 6,
    }
    throughput = {
        "ulThroughput": "1 Mbps",
        "dlThroughput": "2 Mbps",
        "ulPacketThroughput": "3 kpps",
        "dlPacketThroughput": "4 kpps",
    }
    items = [
        {
            "eventType": "USER_DATA_USAGE_MEASURES",
            "ueIpv4Addr": f"10.0.0.{fetch_id.split('/')[0][-1]}",
            "timeStamp": (start + timedelta(seconds=index, milliseconds=index % 7)).isoformat(),
            "userDataUsageMeasurements": [
                {"volumeMeasurement": volume, "throughputMeasurement": throughput}
            ],
        }
        for index in range(100)
    ]
    return [{"correlationId": "upf-flat", "notificationItems": items}]


def adrf_go(*, adrf: bool = True) -> FakeGo:
    return FakeGo(
        {"group-G": ["imsi-1", "imsi-2", "imsi-3"]},
        {"imsi-1": AREA, "imsi-2": AREA, "imsi-3": {"tais": []}},
        adrf=adrf,
        records_per_ue=1,
        notifications=upf_notifications,
    )


class RecordingTrainer(FederatedTrainer):
    """The real trainer, keeping the local objective each round asked for."""

    def __init__(self, settings) -> None:
        super().__init__(settings)
        self.objectives: list[tuple[int, float | None]] = []

    def train(self, base, dataset, *, epochs, proximal_mu=None):
        self.objectives.append((epochs, proximal_mu))
        return super().train(base, dataset, epochs=epochs, proximal_mu=proximal_mu)


@pytest.fixture
def world(tmp_path):
    go, artifacts = Go(), Artifacts()
    return go, artifacts, Server(tmp_path, artifacts, go)


@pytest.mark.parametrize(
    ("minimum_samples", "adrf_available", "expected_state", "expected_error"),
    [
        (1, True, FLClientState.PREPARED, "none"),
        (10_000, True, FLClientState.FAILED, "minNumSamples"),
        (1, False, FLClientState.FAILED, "ADRF"),
    ],
    ids=("enough-samples", "below-minNumSamples", "no-adrf-in-nrf"),
)
@pytest.mark.harness_logs("client_preparation_terminal")
def test_flat_preparation_retrieves_tgt_rep_ue_data_from_adrf(
    tmp_path, world, caplog, minimum_samples, adrf_available, expected_state, expected_error
):
    caplog.set_level("INFO")
    go, artifacts, server = world
    base_url, _base = server.base("initial", None, TRAFFIC_INTEROPERABILITY)
    fake = adrf_go(adrf=adrf_available)
    datasets = new_coordinator(fake)
    engine = client_engine(tmp_path, go, artifacts, traffic_settings(), datasets=datasets)
    request = traffic_preparation(base_url)
    request.ml_model_training_infos[
        0
    ].data_availability_requirement.minimum_sample_count = minimum_samples
    try:
        created = engine.create("sub-a", request)
        # TS 29.520: the 201 representation carries suppFeats even when nothing was negotiated.
        assert created.representation.supported_features == "0"
        notification = go.wait_for(lambda item: item["notifCorreId"] == "prep-a")
        wait_state(engine, "sub-a", expected_state)
    finally:
        engine.close()
        datasets.shutdown()
    subscriptions = fake.requests_to("POST", RETRIEVAL)
    if adrf_available:
        # D21: training data is requested for tgtRepUe, expanded through UDM.
        assert sorted(
            json.loads(item.content)["dataSub"]["smfDataSub"]["supi"] for item in subscriptions
        ) == ["imsi-1", "imsi-2", "imsi-3"]
        assert json.loads(subscriptions[0].content)["timePeriod"] == {
            "startTime": "2026-07-01T00:00:00Z",
            "stopTime": "2026-07-27T00:00:00Z",
        }
    else:
        assert subscriptions == []
    if expected_state is FLClientState.PREPARED:
        # D19: the preparation notification echoes the base model reference.
        assert notification["mLModelInfos"] == [file_model("UE_COMMUNICATION", base_url)]
        assert "state=PREPARED records=2 " in caplog.text
    else:
        assert notification["termTrainReq"] == "NOT_AVAILABLE_ML_TRAIN"
    assert expected_error in caplog.text
    assert_logged(caplog.text, "client_preparation_terminal")


def prepared_traffic_client(tmp_path, world, trainer=None):
    go, artifacts, server = world
    base_url, base = server.base("initial", None, TRAFFIC_INTEROPERABILITY)
    datasets = new_coordinator(adrf_go())
    engine = client_engine(
        tmp_path, go, artifacts, traffic_settings(), datasets=datasets, trainer=trainer
    )
    engine.create("sub-a", traffic_preparation(base_url))
    wait_state(engine, "sub-a", FLClientState.PREPARED)
    return engine, datasets, base


@pytest.mark.parametrize("transport", ["mLFileAddr", "mLModelAdrf"])
@pytest.mark.harness_logs("client_local_result_ready", "client_final_validation_ready")
def test_flat_round_and_final_validation_use_the_prepared_data(tmp_path, world, caplog, transport):
    caplog.set_level("INFO")
    go, _artifacts, server = world
    trainer = RecordingTrainer(traffic_settings().training)
    engine, datasets, base = prepared_traffic_client(tmp_path, world, trainer)

    def delivered(url: str) -> dict:
        model = file_model("UE_COMMUNICATION", url)
        return server.through_adrf(url, "UE_COMMUNICATION") if transport == "mLModelAdrf" else model

    try:
        round_input = server.round_input(PROCESS, base, 0, epochs=3)
        engine.patch("sub-a", round_patch(delivered(round_input), 0))
        result = go.wait_for(lambda item: item.get("roundInd") == 0)
        wait_state(engine, "sub-a", FLClientState.READY)
        candidate = delivered(server.round_global(PROCESS, base, 0))
        engine.patch(
            "sub-a",
            round_patch(candidate, 1, mLAccChkFlg=True, skipFlInd=True),
        )
        validation = go.wait_for(lambda item: item.get("roundInd") == 1)
    finally:
        engine.close()
        datasets.shutdown()
    # B-S8: the epochs of the round input, plain FedAvg; validation trains nothing.
    assert trainer.objectives == [(3, None)]
    local = published_manifest(tmp_path, result["mLModelInfos"][0]["mLFileAddr"]["mLModelUrl"])
    assert local["result_type"] == "TRAINING"
    assert local["fl_metadata"]["round_ind"] == 0
    assert local["fl_metadata"]["dataset_evidence"]["workload_profile"] == (
        "ue_communication_forecasting"
    )
    samples = local["fl_metadata"]["training_sample_count"]
    assert f"samples={samples} " in caplog.text  # the count frozen at preparation
    check = published_manifest(tmp_path, validation["mLModelInfos"][0]["mLFileAddr"]["mLModelUrl"])
    assert check["result_type"] == "ACCURACY_CHECK"
    assert check["fl_metadata"]["evaluation"]["evaluation_stage"] == "FINAL_VALIDATION"
    assert check["fl_metadata"]["evaluation"]["start_time"] == "2026-07-01T00:00:00+00:00"
    assert_logged(caplog.text, "client_local_result_ready", "client_final_validation_ready")


def two_input_seed(directory: Path) -> Path:
    """The traffic seed model taking uplink and downlink volume, twelve rows in."""
    seed = SEEDS / "initial"
    directory.mkdir()
    config = json.loads((seed / "config.json").read_text(encoding="utf-8"))
    config["model"]["input_size"] = 2
    config["inference"].update(feature_order=["ul_vol", "dl_vol"], seq_length=12)
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    source = (seed / "model.py").read_text(encoding="utf-8")
    (directory / "model.py").write_text(source, encoding="utf-8")
    namespace: dict = {}
    exec(source, namespace)
    state = namespace["Model"](
        **{key: config["model"][key] for key in ("input_size", "output_size", "num_channels")}
    ).state_dict()
    weights = np.empty(len(state), dtype=object)
    weights[:] = [value.numpy() for value in state.values()]
    np.save(directory / "model.npy", weights, allow_pickle=True)
    rows = np.log1p(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 9.0]]))
    joblib.dump(StandardScaler().fit(rows), directory / "scaler.pkl")
    return directory


def test_a_client_trains_and_validates_a_two_input_model_on_its_configured_split(tmp_path, world):
    go, artifacts, server = world
    seed = two_input_seed(tmp_path / "two-input")
    base_url, base = server.base(str(seed), None, TRAFFIC_INTEROPERABILITY)
    datasets = new_coordinator(adrf_go())
    settings = traffic_settings()
    training = settings.training.model_copy(
        update={"validation_split": "oldest_and_newest", "training_window_seconds": 30}
    )
    settings = settings.model_copy(update={"training": training})
    engine = client_engine(tmp_path, go, artifacts, settings, datasets=datasets)
    try:
        engine.create("sub-a", traffic_preparation(base_url))
        wait_state(engine, "sub-a", FLClientState.PREPARED)
        round_input = file_model("UE_COMMUNICATION", server.round_input(PROCESS, base, 0))
        engine.patch("sub-a", round_patch(round_input, 0))
        result = go.wait_for(lambda item: item.get("roundInd") == 0)
        wait_state(engine, "sub-a", FLClientState.READY)
        candidate = file_model("UE_COMMUNICATION", server.round_global(PROCESS, base, 0))
        engine.patch("sub-a", round_patch(candidate, 1, mLAccChkFlg=True, skipFlInd=True))
        validation = go.wait_for(lambda item: item.get("roundInd") == 1)
    finally:
        engine.close()
        datasets.shutdown()
    local = published_manifest(tmp_path, result["mLModelInfos"][0]["mLFileAddr"]["mLModelUrl"])
    # 100 rows a second apart make 88 windows. Three from each end validate; of those left
    # for training, the ones within 30 s of the newest training row are 19.
    assert local["fl_metadata"]["training_sample_count"] == 19
    check = published_manifest(tmp_path, validation["mLModelInfos"][0]["mLFileAddr"]["mLModelUrl"])
    assert check["fl_metadata"]["evaluation"]["evaluation_sample_count"] == 6


def test_flat_round_input_of_another_round_is_terminated_with_the_command_round(tmp_path, world):
    go, _artifacts, server = world
    trainer = RecordingTrainer(traffic_settings().training)
    engine, datasets, base = prepared_traffic_client(tmp_path, world, trainer)
    stale = file_model("UE_COMMUNICATION", server.round_input(PROCESS, base, 1))
    try:
        engine.patch("sub-a", round_patch(stale, 2))
        termination = go.wait_for(lambda item: "termTrainReq" in item)
        wait_state(engine, "sub-a", FLClientState.FAILED)
    finally:
        engine.close()
        datasets.shutdown()
    # B: a flat round input is the Server's model of that round; another round's is not
    # trained on, and the termination names the round that failed.
    assert trainer.objectives == []
    assert termination == {
        "notifCorreId": "prep-a",
        "mlCorreId": PROCESS,
        "roundInd": 2,
        "termTrainReq": "NOT_AVAILABLE_ML_TRAIN",
    }


def test_leaf_preparation_echoes_base_reference_without_reading_model_or_data(tmp_path, world):
    go, artifacts, _server = world
    engine = client_engine(tmp_path, go, artifacts, image_settings(tmp_path))
    try:
        created = engine.create("sub-a", NwdafMLModelTrainSubsc.model_validate(leaf_preparation()))
        notification = go.wait_for(lambda item: item["notifCorreId"] == "prep-a")
        wait_state(engine, "sub-a", FLClientState.PREPARED)
    finally:
        engine.close()
    assert created.representation.supported_features == "4"
    # D19, D21: Leaf echoes mLModelInfos[0] and reports itself without children.
    assert notification == {
        "mlCorreId": PROCESS,
        "notifCorreId": "prep-a",
        "mLModelInfos": [file_model(IMAGE_EVENT, "http://server.example/base")],
        "flTopologyReport": {
            "nfInstanceId": NODE_ID,
            "strategy": LEAF_TOPOLOGY["strategy"],
            "reportAfter": LEAF_TOPOLOGY["reportAfter"],
        },
    }
    assert artifacts.requested == []


def test_leaf_round_trains_the_local_shard_on_an_adrf_delivered_model(tmp_path, world):
    go, artifacts, server = world
    _base_url, base = server.base("image_classification/mnist", None, MNIST_INTEROPERABILITY)
    # A's harness evaluates every Leaf's local model on held-out data (LEAF_LOCAL).
    held_out = mnist_shard(tmp_path / "held-out.npz", 3)
    records = recorder(tmp_path, validation={"dataset": "mnist", "path": held_out, "batch_size": 2})
    settings = image_settings(tmp_path)
    trainer = RecordingTrainer(settings.training)
    engine = client_engine(
        tmp_path, go, artifacts, settings, trainer=trainer, experiment_recorder=records
    )
    topology = {**LEAF_TOPOLOGY, "reportAfter": {"count": 2, "unit": "epoch"}}
    try:
        engine.create(
            "sub-a",
            NwdafMLModelTrainSubsc.model_validate(leaf_preparation(flTopology=topology)),
        )
        wait_state(engine, "sub-a", FLClientState.PREPARED)
        model = server.through_adrf(server.round_input(PROCESS, base, 3), IMAGE_EVENT)
        # A Branch forwards the Root's round model, so the Leaf's roundInd may differ (A-S5).
        engine.patch("sub-a", round_patch(model, 0))
        result = go.wait_for(lambda item: item.get("roundInd") == 0)
    finally:
        engine.close()
        records.close()
    assert "termTrainReq" not in result
    # A-T3: reportAfter epochs and the FedProx proximalMu of flTopology, not the round input's
    # epochs.
    assert trainer.objectives == [(2, 0.01)]
    local = published_manifest(tmp_path, result["mLModelInfos"][0]["mLFileAddr"]["mLModelUrl"])
    assert local["fl_metadata"]["training_sample_count"] == 4
    assert local["fl_metadata"]["dataset_evidence"] == {
        "workload_profile": "image_classification",
        "dataset": "mnist",
        "training_sample_count": 4,
    }
    observations = (tmp_path / "records" / PROCESS / "observations.jsonl").read_text()
    sent = [json.loads(line) for line in observations.splitlines()]
    assert [item.get("operation") for item in sent] == ["NOTIFY", None, "NOTIFY"]
    assert sent[1]["evaluationStage"] == "LEAF_LOCAL"
    assert sent[1]["roundInd"] == 0


@pytest.mark.parametrize(
    ("mutation", "parameters"),
    [
        ({"mLModelInfos": None}, ["mLModelInfos"]),
        (
            {
                "mLModelInfos": [
                    # An ADRF record is read with modelUniqueId.
                    {"event": IMAGE_EVENT, "mLModelAdrf": {"adrfId": NODE_ID, "storTransId": "s"}}
                ]
            },
            ["mLModelInfos"],
        ),
        (
            {"mLModelInfos": [file_model("UE_COMMUNICATION", "http://server.example/b")]},
            ["mLModelInfos"],
        ),
        ({"mLTrainRepInfo": {"maxResTime": 5}}, ["mLTrainRepInfo.maxResTime"]),
        ({"mLPreFlag": False}, ["mLPreFlag"]),
    ],
    ids=(
        "no-base-model",
        "adrf-without-model-id",
        "base-model-event",
        "max-res-time",
        "no-mlpreflag",
    ),
)
@pytest.mark.parametrize("hierarchical", [False, True])
def test_preparation_requirements_are_the_same_for_flat_and_hierarchical(
    tmp_path, world, mutation, parameters, hierarchical
):
    go, artifacts, _server = world
    payload = (
        leaf_preparation()
        if hierarchical
        else preparation("http://server.example/b", IMAGE_EVENT, MNIST_INTEROPERABILITY)
    )
    payload.update({key: value for key, value in mutation.items() if value is not None})
    for key in [key for key, value in mutation.items() if value is None]:
        payload.pop(key)
    engine = client_engine(tmp_path, go, artifacts, image_settings(tmp_path))
    try:
        with pytest.raises(RequirementsError) as captured:
            engine.create("sub-a", NwdafMLModelTrainSubsc.model_validate(payload))
        # The rejection left no reservation behind: the next Create is admitted.
        engine.create("sub-b", NwdafMLModelTrainSubsc.model_validate(leaf_preparation()))
    finally:
        engine.close()
    assert [item.parameter for item in captured.value.violations] == parameters


@pytest.mark.parametrize(
    ("payload", "parameters"),
    [
        (
            preparation("http://server.example/b", "UE_COMMUNICATION", TRAFFIC_INTEROPERABILITY),
            ["mLEventSubscs[0]"],
        ),
        (
            preparation(
                "http://server.example/b", IMAGE_EVENT, "pymtlf-image-classification-cifar10"
            ),
            ["mLEventSubscs[0].modelInterInfo", "mLEventSubscs[0].modelInterInfo"],
        ),
        (
            leaf_preparation(
                mLEventSubscs=[{"mLEvent": IMAGE_EVENT, "mLEventFilter": {}, "modelInterInfo": "x"}]
            ),
            ["mLEventSubscs[0]"],
        ),
    ],
    ids=("traffic-event", "other-dataset", "leaf-other-contract"),
)
def test_create_the_local_workload_cannot_serve_is_forbidden(tmp_path, world, payload, parameters):
    go, artifacts, _server = world
    engine = client_engine(tmp_path, go, artifacts, image_settings(tmp_path))
    try:
        with pytest.raises(RequirementsError) as captured:
            engine.create("sub-a", NwdafMLModelTrainSubsc.model_validate(payload))
    finally:
        engine.close()
    assert [item.parameter for item in captured.value.violations] == parameters


def test_hierarchical_create_rejects_unsupported_instructions(tmp_path, world):
    go, artifacts, _server = world
    engine = client_engine(tmp_path, go, artifacts, image_settings(tmp_path))
    retained = leaf_preparation(retainedResultReq=True)
    retained["flTopology"] = {**LEAF_TOPOLOGY, "retainedResultReq": True}
    branch = leaf_preparation()
    branch["flTopology"] = {
        "nfInstanceId": NODE_ID,
        "reportAfter": {"count": 2, "unit": "round"},
        "children": [{"nfInstanceId": "cccccccc-cccc-4ccc-8ccc-cccccccccccc", "priority": 1}],
    }
    other_receiver = leaf_preparation()
    other_receiver["flTopology"] = {**LEAF_TOPOLOGY, "nfInstanceId": OTHER_PROCESS}
    try:
        with pytest.raises(RequirementsError) as retained_error:
            engine.create("sub-a", NwdafMLModelTrainSubsc.model_validate(retained))
        with pytest.raises(RequirementsError) as branch_error:
            engine.create("sub-b", NwdafMLModelTrainSubsc.model_validate(branch))
        with pytest.raises(InvalidMessageError) as receiver_error:
            engine.create("sub-c", NwdafMLModelTrainSubsc.model_validate(other_receiver))
    finally:
        engine.close()
    assert [item.parameter for item in retained_error.value.violations] == [
        "retainedResultReq",
        "flTopology",
    ]
    assert [item.parameter for item in branch_error.value.violations] == ["flTopology.reportAfter"]
    assert [item.parameter for item in receiver_error.value.violations] == [
        "flTopology.nfInstanceId"
    ]


PARENT_B = "http://parent-b.example/callbacks/training/prep-b"
CHILD = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"


def rebound(**values) -> NwdafMLModelTrainSubsc:
    """The same procedure's Create from another parent (A-S9)."""
    payload = leaf_preparation(**{"notifUri": PARENT_B, "notifCorreId": "prep-b", **values})
    return NwdafMLModelTrainSubsc.model_validate(payload)


@pytest.mark.parametrize(
    ("old_parent_answer", "old_kept"),
    [(204, True), (502, False), (0, True)],
    ids=("delivered", "explicit-failure", "go-unreachable"),
)
def test_leaf_rebind_replaces_the_old_resource_when_the_new_create_is_accepted(
    tmp_path, world, caplog, old_parent_answer, old_kept
):
    caplog.set_level("INFO")
    go, artifacts, _server = world
    termination_sent = threading.Event()

    def answer(payload: dict) -> int:
        if payload.get("termTrainReq"):
            termination_sent.set()
            return old_parent_answer
        # D21: the old resource goes when the new Create is accepted, so its termination does
        # not wait for the new preparation to be acknowledged.
        if payload["notifCorreId"] == "prep-b":
            assert termination_sent.wait(10)
        return 204

    go.answer = answer
    engine = client_engine(tmp_path, go, artifacts, image_settings(tmp_path))
    try:
        engine.create("old", NwdafMLModelTrainSubsc.model_validate(leaf_preparation()))
        wait_state(engine, "old", FLClientState.PREPARED)
        engine.create("new", rebound())
        wait_state(engine, "new", FLClientState.PREPARED)
        if old_kept:
            wait_state(engine, "old", FLClientState.SUPERSEDED)
            with pytest.raises(RuntimeError):
                engine.patch("old", round_patch(file_model(IMAGE_EVENT, "http://x.example"), 0))
            engine.delete("old")
        with pytest.raises(KeyError):
            wait_state(engine, "old", FLClientState.READY, timeout=5)
        # The procedure stays with the new parent: another procedure is still refused.
        with pytest.raises(FLClientCapacityError):
            engine.create("other", rebound(mlCorreId=OTHER_PROCESS, notifCorreId="prep-c"))
    finally:
        engine.close()
    termination = go.wait_for(lambda item: "termTrainReq" in item)
    assert termination["notifCorreId"] == "prep-a"
    assert termination["mlCorreId"] == PROCESS
    assert go.targets[go.notifications.index(termination)] == PARENT
    assert len(go.sent("prep-a")) == 2  # preparation result, then one termination (A-S9)
    if old_parent_answer == 502:
        assert "Discarded superseded FL Client resource after explicit delivery" in caplog.text
    if old_parent_answer == 0:
        assert "Superseded FL Client termination delivery remains pending" in caplog.text


@pytest.mark.parametrize("retire", ["delete", "rebind"])
def test_a_retired_resource_drops_its_running_round_and_returns_its_capacity(
    tmp_path, world, retire
):
    go, artifacts, server = world
    _base_url, base = server.base("image_classification/mnist", None, MNIST_INTEROPERABILITY)
    settings = image_settings(tmp_path, max_concurrent_jobs=1, callback_queue_size=1)
    engine = client_engine(tmp_path, go, artifacts, settings)
    url = server.round_input(PROCESS, base, 0)
    release = artifacts.hold(url)
    try:
        engine.create("old", NwdafMLModelTrainSubsc.model_validate(leaf_preparation()))
        wait_state(engine, "old", FLClientState.PREPARED)
        engine.patch("old", round_patch(file_model(IMAGE_EVENT, url), 0))
        while url not in artifacts.requested:
            time.sleep(0.01)
        if retire == "delete":
            # Section 3.4: DELETE is accepted at any time, also while a round runs.
            engine.delete("old")
            replacement = rebound(mlCorreId=OTHER_PROCESS)
        else:
            replacement = rebound()
        # One work slot: the new Create is admitted only if the retired one gave its slot back.
        engine.create("new", replacement)
        del artifacts.files[url]
        release.set()
        wait_state(engine, "new", FLClientState.PREPARED)
    finally:
        engine.close()
    terminations = [item for item in go.sent("prep-a") if "termTrainReq" in item]
    # The failed download of the dropped round is not reported; a rebind reports once.
    assert len(terminations) == (1 if retire == "rebind" else 0)
    assert not any("roundInd" in item and "mLModelInfos" in item for item in go.sent("prep-a"))


def test_running_round_asks_for_more_time_and_accepts_a_new_deadline(tmp_path, world):
    go, artifacts, server = world
    _base_url, base = server.base("image_classification/mnist", None, MNIST_INTEROPERABILITY)
    settings = image_settings(tmp_path, callback_deadline_margin_seconds=1)
    engine = client_engine(tmp_path, go, artifacts, settings)
    url = server.round_input(PROCESS, base, 0)
    release = artifacts.hold(url)
    try:
        engine.create("sub-a", NwdafMLModelTrainSubsc.model_validate(leaf_preparation()))
        wait_state(engine, "sub-a", FLClientState.PREPARED)
        engine.patch(
            "sub-a", round_patch(file_model(IMAGE_EVENT, url), 0, mLTrainRepInfo={"maxResTime": 2})
        )
        # TS 23.288 6.2C.2.2 step 4a: the Client asks before maxResTime ends.
        delay = go.wait_for(lambda item: "delayEventNotif" in item)
        extended = engine.patch(
            "sub-a",
            NwdafMLModelTrainSubscPatch.model_validate({"mLTrainRepInfo": {"maxResTime": 30}}),
        )
        assert extended.state is FLClientState.ROUND_RUNNING
        release.set()
        result = go.wait_for(lambda item: "mLModelInfos" in item and item.get("roundInd") == 0)
    finally:
        release.set()
        engine.close()
    assert delay["roundInd"] == 0
    assert delay["delayEventNotif"] == {
        "delayEventInd": True,
        "delayCause": "NEED_MORE_TIME",
        "expCompTime": 2,
    }
    assert "termTrainReq" not in result


def test_result_notification_is_resent_until_the_parent_acknowledges(tmp_path, world):
    go, artifacts, _server = world
    answers = iter([503, 204])
    go.answer = lambda _payload: next(answers)
    records = recorder(tmp_path)
    engine = client_engine(
        tmp_path, go, artifacts, image_settings(tmp_path), experiment_recorder=records
    )
    try:
        engine.create("sub-a", NwdafMLModelTrainSubsc.model_validate(leaf_preparation()))
        wait_state(engine, "sub-a", FLClientState.PREPARED)
    finally:
        engine.close()
        records.close()
    first, second = go.notifications
    assert first == second
    # Contract section 9.2: Notify leaves through the containing Go toward notifUri.
    assert go.targets == [PARENT, PARENT]
    observations = (tmp_path / "records" / PROCESS / "observations.jsonl").read_text()
    (sent,) = [json.loads(line) for line in observations.splitlines()]
    assert (sent["operation"], sent["direction"], sent["outcome"]) == ("NOTIFY", "SENT", "SUCCESS")
    assert sent["subscriptionId"] == "sub-a"


def test_result_notification_gives_up_when_a_resend_would_pass_max_res_time(tmp_path, world):
    go, artifacts, _server = world
    go.answer = lambda _payload: 502
    engine = client_engine(
        tmp_path,
        go,
        artifacts,
        image_settings(tmp_path, callback_deadline_margin_seconds=1),
        # The first resend would wait 60 s, past the 2 s maxResTime.
        notification=NotificationSettings(initial_backoff_seconds=60, max_backoff_seconds=60),
    )
    payload = leaf_preparation(mLTrainRepInfo={"maxResTime": 2})
    try:
        engine.create("sub-a", NwdafMLModelTrainSubsc.model_validate(payload))
        wait_state(engine, "sub-a", FLClientState.FAILED)
    finally:
        engine.close()
    assert len(go.notifications) == 1


def test_round_commands_are_idempotent_and_reject_a_conflicting_round(tmp_path, world):
    go, artifacts, server = world
    _base_url, base = server.base("image_classification/mnist", None, MNIST_INTEROPERABILITY)
    engine = client_engine(tmp_path, go, artifacts, image_settings(tmp_path))
    url = server.round_input(PROCESS, base, 0)
    release = artifacts.hold(url)
    command = round_patch(file_model(IMAGE_EVENT, url), 0)
    try:
        engine.create("sub-a", NwdafMLModelTrainSubsc.model_validate(leaf_preparation()))
        wait_state(engine, "sub-a", FLClientState.PREPARED)
        engine.patch("sub-a", command)
        assert engine.patch("sub-a", command).state is FLClientState.ROUND_RUNNING
        with pytest.raises(RuntimeError, match="stale or conflicting"):
            engine.patch("sub-a", round_patch(file_model(IMAGE_EVENT, url + "0"), 0))
        release.set()
        go.wait_for(lambda item: item.get("roundInd") == 0)
        wait_state(engine, "sub-a", FLClientState.READY)
        with pytest.raises(RuntimeError, match="stale or conflicting"):
            engine.patch("sub-a", round_patch(file_model(IMAGE_EVENT, url + "0"), 0))
    finally:
        release.set()
        engine.close()
    assert [item.get("roundInd") for item in go.sent("prep-a")] == [None, 0]


def test_one_procedure_at_a_time_and_unique_notification_correlation(tmp_path, world):
    go, artifacts, _server = world
    engine = client_engine(tmp_path, go, artifacts, image_settings(tmp_path))
    try:
        engine.create("sub-a", NwdafMLModelTrainSubsc.model_validate(leaf_preparation()))
        with pytest.raises(ValueError, match="notifCorreId"):
            engine.create("sub-b", rebound(notifCorreId="prep-a"))
        # D18-7: one PyMTLF takes part in one mlCorreId at a time.
        with pytest.raises(FLClientCapacityError):
            engine.create("sub-c", rebound(mlCorreId=OTHER_PROCESS))
        engine.delete("sub-a")
        engine.create("sub-c", rebound(mlCorreId=OTHER_PROCESS))
        wait_state(engine, "sub-c", FLClientState.PREPARED)
    finally:
        engine.close()


@pytest.mark.parametrize("hierarchical", [False, True])
def test_only_a_plain_leaf_needs_the_candidate_of_the_previous_round(
    tmp_path, world, caplog, hierarchical
):
    go, artifacts, server = world
    base_url, base = server.base("initial", None, TRAFFIC_INTEROPERABILITY)
    datasets = new_coordinator(adrf_go())
    engine = client_engine(tmp_path, go, artifacts, traffic_settings(), datasets=datasets)
    extension = {"suppFeats": "4", "flTopology": LEAF_TOPOLOGY} if hierarchical else {}
    try:
        engine.create("sub-a", traffic_preparation(base_url, **extension))
        wait_state(engine, "sub-a", FLClientState.PREPARED)
        candidate = file_model("UE_COMMUNICATION", server.round_global(PROCESS, base, 0))
        # A Branch counts its own lower rounds; the Root's candidate keeps the Root's.
        engine.patch("sub-a", round_patch(candidate, 4, mLAccChkFlg=True, skipFlInd=True))
        result = go.wait_for(lambda item: item.get("roundInd") == 4)
    finally:
        engine.close()
        datasets.shutdown()
    assert ("termTrainReq" in result) is not hierarchical
    assert ("does not match the command" in caplog.text) is not hierarchical


def test_final_validation_and_topology_changes_are_refused_on_a_leaf(tmp_path, world):
    go, artifacts, _server = world
    engine = client_engine(tmp_path, go, artifacts, image_settings(tmp_path))
    request = NwdafMLModelTrainSubsc.model_validate(leaf_preparation())
    try:
        engine.create("sub-a", request)
        wait_state(engine, "sub-a", FLClientState.PREPARED)
        candidate = file_model(IMAGE_EVENT, "http://server.example/candidate")
        with pytest.raises(RequirementsError) as validation:
            engine.patch("sub-a", round_patch(candidate, 1, mLAccChkFlg=True, skipFlInd=True))
        topology = {"flTopology": {"reportAfter": {"count": 3, "unit": "epoch"}}}
        with pytest.raises(RequirementsError) as patched:
            engine.patch("sub-a", NwdafMLModelTrainSubscPatch.model_validate(topology))
        with pytest.raises(RequirementsError) as replaced:
            engine.replace("sub-a", request)
        assert engine.get("sub-a").state is FLClientState.PREPARED
    finally:
        engine.close()
    # Only traffic data is frozen for validation (B-S9); D21: the topology is fixed at Create.
    assert [item.parameter for item in validation.value.violations] == ["mLAccChkFlg"]
    assert [item.parameter for item in patched.value.violations] == ["flTopology"]
    assert [item.parameter for item in replaced.value.violations] == ["flTopology"]


class LowerTier:
    """Stands in for BranchWork: its lower FL procedure is outside the Client's claims."""

    def __init__(self) -> None:
        self.prepared: list[str] = []
        self.cancelled: list[str] = []

    def violations(self, value):
        return []

    def prepare(self, job):
        self.prepared.append(job.value.ml_correlation_id)
        return FlTopologyReport.model_validate(
            {
                "nfInstanceId": NODE_ID,
                "children": [
                    {"nfInstanceId": CHILD, "status": "ACTIVE", "statusTimestamp": "2026-11-12"}
                ],
            }
        )

    def check_base(self, bundle, event):
        raise AssertionError("not reached")

    def run_round(self, job, round_input):
        raise AssertionError("not reached")

    def validate(self, job, candidate):
        raise AssertionError("not reached")

    def cancel(self, ml_correlation_id):
        self.cancelled.append(ml_correlation_id)


@pytest.mark.parametrize(
    ("supported_features", "children", "branch_prepared"),
    [("4", True, True), ("", True, False), ("4", False, False)],
    ids=("feature-and-children", "children-without-feature", "feature-without-children"),
)
def test_branch_work_runs_only_with_feature_3_and_children(
    tmp_path, world, supported_features, children, branch_prepared
):
    go, artifacts, _server = world
    branch = LowerTier()
    engine = client_engine(tmp_path, go, artifacts, image_settings(tmp_path), branch=branch)
    topology = dict(LEAF_TOPOLOGY)
    if children:
        topology["reportAfter"] = {"count": 1, "unit": "round"}
        topology["children"] = [{"nfInstanceId": CHILD, "priority": 1}]
    payload = leaf_preparation(suppFeats=supported_features, flTopology=topology)
    try:
        created = engine.create("sub-a", NwdafMLModelTrainSubsc.model_validate(payload))
        notification = go.wait_for(lambda item: item["notifCorreId"] == "prep-a")
        engine.delete("sub-a")
    finally:
        engine.close()
    assert branch.prepared == ([PROCESS] if branch_prepared else [])
    assert branch.cancelled == ([PROCESS] if branch_prepared else [])
    if branch_prepared:
        assert notification["flTopologyReport"]["children"][0]["nfInstanceId"] == CHILD
    elif supported_features:
        assert "children" not in notification["flTopologyReport"]
    else:
        # TS 29.500 6.6.2: without feature 3 flTopology takes no effect; a flat Client.
        assert int(created.representation.supported_features or "0", 16) == 0
        assert created.representation.fl_topology is None
        assert "flTopologyReport" not in notification


BRANCH_TOPOLOGY = {
    "nfInstanceId": NODE_ID,
    "policy": {
        "allowAdditionalCandidates": False,
        "additionalCandidatePriority": 0,
        "selectionMethod": "priority",
        "minAvailableNodes": 1,
        "fractionTrain": 1.0,
        "minTrainNodes": 1,
        "acceptFailures": False,
        "minCompletionRate": 1.0,
    },
    "strategy": LEAF_TOPOLOGY["strategy"],
    "reportAfter": {"count": 1, "unit": "round"},
    "children": [{**LEAF_TOPOLOGY, "nfInstanceId": LEAF_ID, "priority": 100}],
}


def test_branch_prepares_only_the_children_its_policy_needs_and_reports_the_rest(tmp_path, world):
    _go, artifacts, server = world
    server.base("image_classification/mnist", None, MNIST_INTEROPERABILITY)
    leaf = Leaf(tmp_path, artifacts)
    go = BranchGo(leaf)
    engine, lower_server = branch_engine(tmp_path, go, leaf, artifacts)
    spare = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
    topology = {
        **BRANCH_TOPOLOGY,
        "children": [
            *BRANCH_TOPOLOGY["children"],
            {**LEAF_TOPOLOGY, "nfInstanceId": spare, "priority": 1, "enabled": False},
        ],
    }
    try:
        payload = leaf_preparation(flTopology=topology)
        engine.create("upper", NwdafMLModelTrainSubsc.model_validate(payload))
        preparation = go.wait_for(lambda item: item["notifCorreId"] == "prep-a")
    finally:
        engine.close()
        lower_server.close()
        leaf.engine.close()
    reported = preparation["flTopologyReport"]["children"]
    children = {child["nfInstanceId"]: child["status"] for child in reported}
    assert children == {LEAF_ID: "ACTIVE", spare: "UNCONFIRMED"}


def test_branch_runs_one_lower_round_per_upper_round_and_releases_it_on_delete(tmp_path, world):
    _go, artifacts, server = world
    _base_url, base = server.base("image_classification/mnist", None, MNIST_INTEROPERABILITY)
    leaf = Leaf(tmp_path, artifacts)
    go = BranchGo(leaf)
    engine, lower_server = branch_engine(tmp_path, go, leaf, artifacts)
    payload = leaf_preparation(flTopology=BRANCH_TOPOLOGY)
    try:
        created = engine.create("upper", NwdafMLModelTrainSubsc.model_validate(payload))
        preparation = go.wait_for(lambda item: item["notifCorreId"] == "prep-a")
        wait_state(engine, "upper", FLClientState.PREPARED)
        # A bound Branch is not taken over by another parent's Create; nothing changes.
        with pytest.raises(RequirementsError) as takeover:
            engine.create("other", rebound(flTopology=BRANCH_TOPOLOGY))
        assert engine.get("upper").state is FLClientState.PREPARED
        # The Root's round 5 model; the Branch runs its own lower round 0 with it (A-S5).
        url = server.round_input(PROCESS, base, 5)
        engine.patch("upper", round_patch(file_model(IMAGE_EVENT, url), 0))
        result = go.wait_for(lambda item: item.get("roundInd") == 0)
        wait_state(engine, "upper", FLClientState.READY)
        aggregate = published_manifest(
            tmp_path, result["mLModelInfos"][0]["mLFileAddr"]["mLModelUrl"]
        )
        engine.delete("upper")
        with pytest.raises(KeyError):
            leaf.engine.get("leaf-1")
        # The procedure is released: another one is admitted.
        engine.create("next", rebound(mlCorreId=OTHER_PROCESS, notifCorreId="prep-c"))
    finally:
        engine.close()
        lower_server.close()
        leaf.engine.close()
    assert created.representation.supported_features == "4"
    # D19: the Branch echoes the base model and reports its prepared child.
    assert preparation["mLModelInfos"] == [file_model(IMAGE_EVENT, "http://server.example/base")]
    (child,) = preparation["flTopologyReport"]["children"]
    assert (child["nfInstanceId"], child["status"]) == (LEAF_ID, "ACTIVE")
    assert [item.parameter for item in takeover.value.violations] == ["mlCorreId"]
    lower = [item for item in leaf.go.notifications if "roundInd" in item]
    assert [(item["roundInd"], "termTrainReq" in item) for item in lower] == [(0, False)]
    assert aggregate["result_type"] == "HIERARCHY_AGGREGATE"
    assert aggregate["fl_metadata"]["round_ind"] == 0
    assert [
        item["participant_nf_instance_id"]
        for item in aggregate["fl_metadata"]["subordinate_participants"]
    ] == [LEAF_ID]
    # Section 3.4: DELETE cancels the lower process, which deletes the Leaf resource.
    assert leaf.requests == ["POST", "PATCH", "DELETE"]
