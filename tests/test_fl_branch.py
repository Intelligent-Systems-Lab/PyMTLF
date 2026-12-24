"""Which models a Branch passes on, and how it splits the requested data among its children."""

import threading
from unittest.mock import Mock

import httpx
import pytest
from fl_client_world import (
    IMAGE_EVENT,
    MNIST_INTEROPERABILITY,
    TRAFFIC_INTEROPERABILITY,
    Artifacts,
    BranchGo,
    Go,
    Leaf,
    Server,
    branch_engine,
    traffic_settings,
)
from test_fl_client import BRANCH_TOPOLOGY, preparation

from py_mtlf.core.fl.branch import BranchWork
from py_mtlf.wire.internal_api import ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH, NRF_DISCOVERY_PATH
from py_mtlf.wire.ml_model_training import NwdafMLModelTrainSubsc

MODELS = {
    "traffic": ("initial", None, "UE_COMMUNICATION", TRAFFIC_INTEROPERABILITY),
    "image": ("image_classification/mnist", None, IMAGE_EVENT, MNIST_INTEROPERABILITY),
}


def branch_work() -> BranchWork:
    return BranchWork(
        resolver=Mock(),
        nwdaf_context=Mock(),
        workspace=Mock(),
        procedures=Mock(),
        settings=traffic_settings(),
    )


def branch_request(event: str, interoperability: str) -> NwdafMLModelTrainSubsc:
    payload = preparation(
        "http://server.example/base",
        event,
        interoperability,
        suppFeats="4",
        flTopology=BRANCH_TOPOLOGY,
    )
    return NwdafMLModelTrainSubsc.model_validate(payload)


@pytest.mark.parametrize(
    ("event", "interoperability", "parameter"),
    [
        pytest.param("UE_COMMUNICATION", TRAFFIC_INTEROPERABILITY, None, id="traffic"),
        pytest.param(IMAGE_EVENT, MNIST_INTEROPERABILITY, None, id="image"),
        pytest.param(
            "UE_COMMUNICATION", "999999", "mLEventSubscs[0].modelInterInfo", id="traffic-format"
        ),
        pytest.param("NF_LOAD", TRAFFIC_INTEROPERABILITY, "mLEventSubscs[0]", id="other-event"),
    ],
)
def test_a_branch_accepts_traffic_and_image_models_only(event, interoperability, parameter):
    violations = branch_work().violations(branch_request(event, interoperability))

    assert [item.parameter for item in violations] == ([parameter] if parameter else [])


@pytest.mark.parametrize("model", MODELS)
def test_a_branch_checks_the_base_model_of_its_workload(tmp_path, model):
    server = Server(tmp_path, Artifacts(), Go())
    seed, seed_event, event, interoperability = MODELS[model]
    _url, base = server.base(seed, seed_event, interoperability)
    subscription = branch_request(event, interoperability).ml_event_subscriptions[0]
    other = "image" if model == "traffic" else "traffic"
    _other_url, wrong = server.base(MODELS[other][0], MODELS[other][1], interoperability)

    branch_work().check_base(base, subscription)
    with pytest.raises(RuntimeError, match="incompatible"):
        branch_work().check_base(wrong, subscription)


def test_a_child_that_serves_none_of_the_requested_areas_fails_the_preparation(tmp_path, caplog):
    go, artifacts = Go(), Artifacts()
    server = Server(tmp_path, artifacts, go)
    server.base("image_classification/mnist", None, MNIST_INTEROPERABILITY)
    leaf = Leaf(tmp_path, artifacts)
    branch_go = BranchGo(leaf)
    engine, lower_server = branch_engine(tmp_path, branch_go, leaf, artifacts)
    elsewhere = {"tais": [{"plmnId": {"mcc": "466", "mnc": "92"}, "tac": "000009"}]}
    payload = preparation(
        "http://server.example/base",
        IMAGE_EVENT,
        MNIST_INTEROPERABILITY,
        suppFeats="4",
        flTopology=BRANCH_TOPOLOGY,
    )
    payload["mLEventSubscs"][0]["mLEventFilter"] = {"networkArea": elsewhere}
    try:
        engine.create("upper", NwdafMLModelTrainSubsc.model_validate(payload))
        notification = branch_go.wait_for(lambda item: item["notifCorreId"] == "prep-a")
    finally:
        engine.close()
        lower_server.close()
        leaf.engine.close()

    assert notification["termTrainReq"] == "NOT_AVAILABLE_ML_TRAIN"
    assert "serves none of the requested tracking areas" in caplog.text
    assert leaf.requests == []


class DeletingGo(BranchGo):
    """The parent deletes the Branch resource while the Branch is at the given step."""

    def __init__(self, leaf: Leaf, step: str) -> None:
        super().__init__(leaf)
        self._step = step
        self.engine = None
        self.deleted = threading.Event()

    def handle(self, request: httpx.Request) -> httpx.Response:
        steps = {
            "resolve": "target-nf-instance-id" in request.url.params
            and request.url.path == NRF_DISCOVERY_PATH,
            "create": request.method == "POST"
            and request.url.path.startswith(ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH),
        }
        if steps[self._step]:
            self.engine.delete("upper")
            self.deleted.set()
        return super().handle(request)


@pytest.mark.parametrize(
    ("step", "leaf_requests"),
    [
        # Before the lower process exists: nothing is created.
        pytest.param("resolve", [], id="resolving-a-child"),
        # The child's Create is on its way: what it creates is deleted.
        pytest.param("create", ["POST", "DELETE"], id="creating-a-child"),
    ],
)
def test_a_delete_during_preparation_leaves_no_child_subscription(tmp_path, step, leaf_requests):
    artifacts = Artifacts()
    leaf = Leaf(tmp_path, artifacts)
    branch_go = DeletingGo(leaf, step)
    server = Server(tmp_path, artifacts, branch_go)
    server.base("image_classification/mnist", None, MNIST_INTEROPERABILITY)
    engine, lower_server = branch_engine(tmp_path, branch_go, leaf, artifacts)
    branch_go.engine = engine
    payload = preparation(
        "http://server.example/base",
        IMAGE_EVENT,
        MNIST_INTEROPERABILITY,
        suppFeats="4",
        flTopology=BRANCH_TOPOLOGY,
    )
    try:
        engine.create("upper", NwdafMLModelTrainSubsc.model_validate(payload))
        assert branch_go.deleted.wait(20)
        engine.close()  # waits for the preparation thread
        assert leaf.requests == leaf_requests
        with pytest.raises(KeyError):
            lower_server.get(payload["mlCorreId"])
    finally:
        lower_server.close()
        leaf.engine.close()
