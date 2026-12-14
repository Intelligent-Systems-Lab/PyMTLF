import json
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from fl_client_world import IMAGE_EVENT, MNIST_INTEROPERABILITY, mnist_shard

from py_mtlf.app import create_app
from py_mtlf.config import FederatedLearningSettings, FLClientSettings, Settings


def candidate_payload() -> dict:
    return {
        "mLEventSubscs": [
            {
                "mLEvent": "UE_COMMUNICATION",
                "mLEventFilter": {},
                "modelInterInfo": "001122",
            }
        ],
        "notifUri": "http://server.example/callback",
        "notifCorreId": "correlation-1",
        "suppFeats": "4",
        "mlCorreId": "training-1",
        "mLPreFlag": True,
        "mLModelInfos": [
            {
                "event": "UE_COMMUNICATION",
                "mLFileAddr": {"mLModelUrl": "http://root.example/internal/v1/artifacts/base"},
            }
        ],
        "mLModelTrainInfos": [
            {
                "dataAvReq": {"inpEvents": [{"upfEvent": "USER_DATA_USAGE_TRENDS"}]},
                "timeAvReq": "PT5M",
            }
        ],
        "flTopology": {
            "nfInstanceId": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "children": [
                {
                    "nfInstanceId": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",
                    "priority": 100,
                }
            ],
            "policy": {
                "selectionMethod": "priority",
                "minAvailableNodes": 1,
                "minTrainNodes": 1,
            },
        },
    }


def flat_payload() -> dict:
    """The candidate request without feature 3 offered: flTopology takes no effect (TS 29.500
    6.6.2), so this FL Client accepts it as a flat Client."""
    payload = candidate_payload()
    del payload["suppFeats"]
    return payload


def candidate_settings(settings, tmp_path) -> Settings:
    payload = settings.model_dump(mode="python")
    payload["federated_learning"] = FederatedLearningSettings(
        workspace_root=tmp_path / "fl-client",
        client=FLClientSettings(
            training_data={"collection_trigger": "consumer_subscription"},
            model_interoperability_ids=("001122",),
        ),
    )
    return Settings.model_validate(payload)


def image_client(settings, tmp_path) -> tuple[Settings, dict]:
    """A flat image FL Client and its request: its preparation reads no peer, so the resource
    stays available while the test acts on it."""
    payload = settings.model_dump(mode="python")
    payload["federated_learning"] = FederatedLearningSettings(
        workspace_root=tmp_path / "fl-client",
        client=FLClientSettings(
            workload={"profile": "image_classification"},
            training_data={
                "collection_trigger": "local",
                "dataset": "mnist",
                "shard_path": mnist_shard(tmp_path / "shard.npz"),
            },
            model_interoperability_ids=(MNIST_INTEROPERABILITY,),
        ),
    )
    request = flat_payload()
    request["mLEventSubscs"][0].update(mLEvent=IMAGE_EVENT, modelInterInfo=MNIST_INTEROPERABILITY)
    request["mLModelInfos"][0]["event"] = IMAGE_EVENT
    return Settings.model_validate(payload), request


@pytest.fixture(autouse=True)
def nwdaf_go(go_context):
    go_context.nf_instance_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    go_context.api_root = "http://nwdaf.example"
    return go_context


def test_training_create_returns_backend_owned_id_under_go_api_root(settings, tmp_path):
    # Contract section 3.3: the backend generates the ID; Location uses the Go API root.
    configured = candidate_settings(settings, tmp_path)
    with TestClient(create_app(configured)) as client:
        first = client.post("/nnwdaf-mlmodeltraining/v1/subscriptions", json=flat_payload())
        location = first.headers["Location"]
        resource_id = location.rsplit("/", 1)[-1]
        duplicate = client.post(
            "/nnwdaf-mlmodeltraining/v1/subscriptions",
            json=flat_payload(),
        )

        assert first.status_code == 201
        assert location == (
            "http://nwdaf.example/nnwdaf-mlmodeltraining/v1/subscriptions/" + resource_id
        )
        assert UUID(resource_id).version == 4
        assert client.app.state.fl_client.get(resource_id).subscription_id == resource_id
        assert duplicate.status_code == 403


def test_training_create_creates_nothing_when_go_api_root_is_unavailable(
    settings, tmp_path, nwdaf_go
):
    configured = candidate_settings(settings, tmp_path)
    nwdaf_go.available = False
    with TestClient(create_app(configured)) as client:
        rejected = client.post("/nnwdaf-mlmodeltraining/v1/subscriptions", json=flat_payload())
        nwdaf_go.recover()
        # A resource left behind by the rejected request would make this a duplicate (403).
        created = client.post("/nnwdaf-mlmodeltraining/v1/subscriptions", json=flat_payload())

    assert rejected.status_code == 503
    assert rejected.headers["content-type"].startswith("application/problem+json")
    assert created.status_code == 201


def test_receiving_create_records_actual_subscription_and_rejection(settings, tmp_path):
    configured = candidate_settings(settings, tmp_path)
    values = configured.model_dump(mode="python")
    values["federated_learning"]["experiment_recording"] = {"directory": tmp_path / "records"}
    configured = Settings.model_validate(values)
    procedure_id = str(uuid4())
    payload = flat_payload()
    payload["mlCorreId"] = procedure_id

    with TestClient(create_app(configured)) as client:
        first = client.post("/nnwdaf-mlmodeltraining/v1/subscriptions", json=payload)
        assert first.status_code == 201
        resource_id = first.headers["location"].rsplit("/", 1)[-1]
        duplicate = client.post("/nnwdaf-mlmodeltraining/v1/subscriptions", json=payload)
        assert duplicate.status_code == 403
        patch = client.patch(
            first.headers["location"],
            json={"flTopology": {"policy": {"minTrainNodes": 1}}},
            headers={"Content-Type": "application/merge-patch+json"},
        )
        assert patch.status_code == 403
        delete = client.delete(first.headers["location"])
        assert delete.status_code in {204, 403}

    path = tmp_path / "records" / procedure_id / "observations.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    creates = [
        record
        for record in records
        if record["recordType"] == "MODEL_TRAINING_OPERATION"
        and record["operation"] == "CREATE"
        and record["direction"] == "RECEIVED"
    ]
    assert [record["outcome"] for record in creates] == ["SUCCESS", "REJECTED"]
    assert creates[0]["subscriptionId"] == resource_id
    assert "subscriptionId" not in creates[1]
    assert creates[0]["message"]["flTopology"]["children"][0]["priority"] == 100
    received_patch = next(
        record
        for record in records
        if record["recordType"] == "MODEL_TRAINING_OPERATION" and record["operation"] == "PATCH"
    )
    assert received_patch["subscriptionId"] == resource_id
    assert received_patch["message"]["flTopology"] == {"policy": {"minTrainNodes": 1}}
    assert any(
        record["operation"] == "DELETE" and record["subscriptionId"] == resource_id
        for record in records
        if record["recordType"] == "MODEL_TRAINING_OPERATION"
    )


def test_training_requirements_failure_identifies_invalid_parameters(
    settings,
    tmp_path,
):
    payload = settings.model_dump(mode="python")
    payload["federated_learning"] = FederatedLearningSettings(
        workspace_root=tmp_path / "fl-client",
        client=FLClientSettings(
            training_data={"collection_trigger": "consumer_subscription"},
            model_interoperability_ids=("001122",),
        ),
    )
    configured = Settings.model_validate(payload)
    with TestClient(create_app(configured)) as client:
        response = client.post(
            "/nnwdaf-mlmodeltraining/v1/subscriptions",
            json={
                "mLEventSubscs": [
                    {
                        "mLEvent": "UE_COMMUNICATION",
                        "mLEventFilter": {},
                    }
                ],
                "notifUri": "http://server.example/callback",
                "notifCorreId": "correlation-1",
                "mLPreFlag": True,
            },
        )

    assert response.status_code == 403
    assert response.headers["content-type"].startswith("application/problem+json")
    assert response.json()["cause"] == "ML_MODEL_TRAINING_REQS_NOT_MET"
    assert response.json()["invalidParams"] == [
        {
            "param": "mlCorreId",
            "reason": "is required for federated learning",
        },
        {
            "param": "mLEventSubscs[0].modelInterInfo",
            "reason": "is required for federated learning",
        },
        {
            "param": "mLModelTrainInfos",
            "reason": "is required for training preparation",
        },
    ]


def test_candidate_create_without_feature_is_a_flat_client(settings, tmp_path):
    configured = candidate_settings(settings, tmp_path)
    with TestClient(create_app(configured)) as client:
        flat = client.post("/nnwdaf-mlmodeltraining/v1/subscriptions", json=flat_payload())
        # Feature 3 offered: a Branch request, which this flat-only FL Client cannot serve.
        branch = client.post(
            "/nnwdaf-mlmodeltraining/v1/subscriptions",
            json={**candidate_payload(), "notifCorreId": "correlation-2"},
        )

    assert flat.status_code == 201
    representation = flat.json()
    assert representation["suppFeats"] == "0"
    assert "flTopology" not in representation
    assert branch.status_code == 403
    assert branch.json()["invalidParams"][0]["param"] == "flTopology.children"


def test_candidate_retained_result_instruction_is_rejected_atomically(settings, tmp_path):
    configured = candidate_settings(settings, tmp_path)
    payload = candidate_payload()
    payload["retainedResultReq"] = True
    payload["flTopology"]["children"][0]["retainedResultReq"] = True
    with TestClient(create_app(configured)) as client:
        rejected = client.post(
            "/nnwdaf-mlmodeltraining/v1/subscriptions",
            json=payload,
        )
        valid = client.post(
            "/nnwdaf-mlmodeltraining/v1/subscriptions",
            json=flat_payload(),
        )

    assert rejected.status_code == 403
    assert rejected.json()["cause"] == "ML_MODEL_TRAINING_REQS_NOT_MET"
    assert valid.status_code == 201


def test_branch_reporting_after_several_rounds_is_rejected(settings, tmp_path):
    configured = candidate_settings(settings, tmp_path)
    payload = candidate_payload()
    payload["flTopology"]["reportAfter"] = {"count": 2, "unit": "round"}
    with TestClient(create_app(configured)) as client:
        response = client.post(
            "/nnwdaf-mlmodeltraining/v1/subscriptions",
            json=payload,
        )

    assert response.status_code == 403
    assert response.json()["cause"] == "ML_MODEL_TRAINING_REQS_NOT_MET"
    assert response.json()["invalidParams"][0]["param"] == "flTopology.reportAfter"


@pytest.mark.parametrize(
    ("param", "extension"),
    [
        ("policy.selectionMethod", {"policy": {"selectionMethod": "vendorSelection"}}),
        (
            "strategy.aggregation",
            {
                "strategy": {
                    "method": "fedProx",
                    "aggregation": "vendorWeighted",
                    "methodParameters": {"proximalMu": 0.01},
                }
            },
        ),
        ("reportAfter.unit", {"reportAfter": {"count": 1, "unit": "window"}}),
    ],
)
@pytest.mark.parametrize("has_children", [True, False])
def test_instruction_the_receiver_cannot_follow_is_rejected(
    settings, tmp_path, param, extension, has_children
):
    """Conformance TOP-09: known to the schema, not executable here, so 403 and no resource."""
    payload = candidate_payload()
    payload["flTopology"].update(extension)
    if not has_children:
        del payload["flTopology"]["children"]
    with TestClient(create_app(candidate_settings(settings, tmp_path))) as client:
        response = client.post("/nnwdaf-mlmodeltraining/v1/subscriptions", json=payload)

    assert response.status_code == 403
    assert response.json()["cause"] == "ML_MODEL_TRAINING_REQS_NOT_MET"
    assert [item["param"] for item in response.json()["invalidParams"]] == [f"flTopology.{param}"]


def test_candidate_nested_validation_reports_alias_path(settings, tmp_path):
    configured = candidate_settings(settings, tmp_path)
    payload = candidate_payload()
    payload["flTopology"]["strategy"] = {
        "method": "fedProx",
        "aggregation": "sampleWeighted",
        "methodParameters": {"proximalMu": 0.01, "unknown": True},
    }
    with TestClient(create_app(configured)) as client:
        response = client.post(
            "/nnwdaf-mlmodeltraining/v1/subscriptions",
            json=payload,
        )

    assert response.status_code == 400
    assert response.json()["cause"] == "INVALID_MSG_FORMAT"
    assert response.json()["invalidParams"] == [
        {
            "param": "flTopology.strategy.methodParameters.unknown",
            "reason": "Extra inputs are not permitted",
        }
    ]


def test_candidate_patch_is_rejected_when_feature_was_not_negotiated(settings, tmp_path):
    configured, request = image_client(settings, tmp_path)
    with TestClient(create_app(configured)) as client:
        created = client.post("/nnwdaf-mlmodeltraining/v1/subscriptions", json=request)
        response = client.patch(
            created.headers["location"],
            json={"flTopology": {"policy": {"minTrainNodes": 1}}},
            headers={"Content-Type": "application/merge-patch+json"},
        )

    assert created.status_code == 201
    assert response.status_code == 403
    assert response.json()["cause"] == "ML_MODEL_TRAINING_REQS_NOT_MET"
    assert response.json()["invalidParams"] == [
        {
            "param": "suppFeats",
            "reason": "HierarchicalFLOrch was not negotiated for this resource",
        }
    ]


def test_candidate_put_is_rejected_when_feature_was_not_negotiated(settings, tmp_path):
    configured, request = image_client(settings, tmp_path)
    with TestClient(create_app(configured)) as client:
        created = client.post("/nnwdaf-mlmodeltraining/v1/subscriptions", json=request)
        replacement = {**request, "suppFeats": "4"}
        replacement["flTopology"]["children"][0]["priority"] = 80
        response = client.put(created.headers["location"], json=replacement)

    assert created.status_code == 201
    assert response.status_code == 403
    assert response.json()["cause"] == "ML_MODEL_TRAINING_REQS_NOT_MET"
    assert response.json()["invalidParams"][0]["param"] == "suppFeats"


def test_candidate_receiver_mismatch_is_structured_bad_request(settings, tmp_path):
    configured = candidate_settings(settings, tmp_path)
    payload = candidate_payload()
    payload["flTopology"]["nfInstanceId"] = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    with TestClient(create_app(configured)) as client:
        response = client.post(
            "/nnwdaf-mlmodeltraining/v1/subscriptions",
            json=payload,
        )

    assert response.status_code == 400
    assert response.json()["cause"] == "INVALID_MSG_FORMAT"
    assert response.json()["invalidParams"] == [
        {
            "param": "flTopology.nfInstanceId",
            "reason": "must identify the request receiver",
        }
    ]
