import json

import httpx
import pytest
from nwdaf_context import go_api

from py_mtlf.clients.nrf import NrfClient
from py_mtlf.core.fl.discovery import (
    FLDiscoveryError,
    NodeResolver,
    NodeRole,
)
from py_mtlf.core.fl_hierarchy import normalize_nf_instance_id, normalize_plan_id

BRANCH_ID = "00000000-0000-4000-8000-000000000010"
LEAF_ID = "00000000-0000-4000-8000-000000000101"


def test_hierarchy_identifiers_normalize_uuid_and_require_uuid4_plan() -> None:
    assert normalize_nf_instance_id(BRANCH_ID.upper()) == BRANCH_ID
    assert normalize_plan_id(BRANCH_ID.upper()) == BRANCH_ID
    with pytest.raises(ValueError, match="UUIDv4"):
        normalize_plan_id("00000000-0000-1000-8000-000000000010")
    with pytest.raises(ValueError, match="UUID"):
        normalize_nf_instance_id("not-a-uuid")


def profile(
    nf_instance_id: str,
    *,
    capability: str,
    status: str = "REGISTERED",
    services: list[dict] | None = None,
    tracking_areas: list[dict] | None = None,
) -> dict:
    return {
        "nfInstanceId": nf_instance_id,
        "nfStatus": status,
        "nwdafInfo": {
            "mlAnalyticsList": [
                {
                    "mlAnalyticsIds": ["UE_COMMUNICATION"],
                    "flCapabilityType": capability,
                    "mlModelInterInfo": {"vendorList": ["001122"]},
                    **(
                        {"trackingAreaList": tracking_areas}
                        if tracking_areas is not None
                        else {}
                    ),
                }
            ]
        },
        "nfServices": services
        if services is not None
        else [
            {
                "serviceInstanceId": f"training-{nf_instance_id}",
                "serviceName": "nnwdaf-mlmodeltraining",
                "nfServiceStatus": "REGISTERED",
                "apiPrefix": f"http://{nf_instance_id}.example",
            }
        ],
    }


def resolver(handler) -> NodeResolver:
    return NodeResolver(NrfClient(go_api(handler), 30))


@pytest.mark.parametrize(
    ("role", "target_id", "capability", "query_capability"),
    [
        (NodeRole.BRANCH, BRANCH_ID, "FL_SERVER_AND_CLIENT", "FL_SERVER_AND_CLIENT"),
        (NodeRole.LEAF, LEAF_ID, "FL_CLIENT", "FL_CLIENT"),
        (NodeRole.LEAF, LEAF_ID, "FL_SERVER_AND_CLIENT", "FL_CLIENT"),
    ],
)
def test_exact_hierarchy_discovery_resolves_required_capabilities(
    role,
    target_id,
    capability,
    query_capability,
):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/nnrf-disc/v1/nf-instances"
        params = request.url.params
        assert params["target-nf-type"] == "NWDAF"
        assert params["requester-nf-type"] == "NWDAF"
        assert params["target-nf-instance-id"] == target_id
        assert params["service-names"] == "nnwdaf-mlmodeltraining"
        assert json.loads(params["ml-analytics-info-list"]) == [
            {
                "flCapabilityType": query_capability,
                "mlAnalyticsIds": ["UE_COMMUNICATION"],
                "mlModelInterInfo": {"vendorList": ["001122"]},
            }
        ]
        return httpx.Response(
            200,
            json={"validityPeriod": 60, "nfInstances": [profile(target_id, capability=capability)]},
            request=request,
        )

    instance = resolver(handler)

    resolved = instance.resolve(
        nf_instance_id=target_id,
        role=role,
        ml_event="UE_COMMUNICATION",
        model_interoperability="001122",
    )

    assert resolved.nf_instance_id == target_id
    assert resolved.role is role
    assert resolved.target.nf_instance_id == target_id
    assert resolved.target.service_name == "nnwdaf-mlmodeltraining"
    assert resolved.target.api_root == f"http://{target_id}.example"


def test_image_training_contract_maps_to_nrf_vendor_identity() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        query = json.loads(request.url.params["ml-analytics-info-list"])[0]
        assert query["mlAnalyticsIds"] == ["X_IMAGE_CLASSIFICATION"]
        assert query["mlModelInterInfo"] == {"vendorList": ["001122"]}
        value = profile(LEAF_ID, capability="FL_CLIENT")
        value["nwdafInfo"]["mlAnalyticsList"][0]["mlAnalyticsIds"] = [
            "X_IMAGE_CLASSIFICATION"
        ]
        return httpx.Response(
            200,
            json={"validityPeriod": 60, "nfInstances": [value]},
            request=request,
        )

    instance = resolver(handler)
    resolved = instance.resolve(
        nf_instance_id=LEAF_ID,
        role=NodeRole.LEAF,
        ml_event="X_IMAGE_CLASSIFICATION",
        model_interoperability="pymtlf-image-classification-mnist",
    )

    assert resolved.nf_instance_id == LEAF_ID
    assert resolved.role is NodeRole.LEAF


def test_hierarchy_discovery_rejects_unmapped_non_vendor_interoperability() -> None:
    instance = resolver(
        lambda request: httpx.Response(200, json={}, request=request)
    )

    with pytest.raises(ValueError, match="VendorId mapping"):
        instance.resolve(
            nf_instance_id=LEAF_ID,
            role=NodeRole.LEAF,
            ml_event="X_IMAGE_CLASSIFICATION",
            model_interoperability="unknown-image-contract",
        )


@pytest.mark.parametrize(
    "profiles",
    [
        [],
        [profile(LEAF_ID, capability="FL_CLIENT")],
        [profile(BRANCH_ID, capability="FL_SERVER_AND_CLIENT", status="SUSPENDED")],
        [profile(BRANCH_ID, capability="FL_CLIENT")],
        [
            profile(
                BRANCH_ID,
                capability="FL_SERVER_AND_CLIENT",
                services=[],
            )
        ],
        [
            profile(BRANCH_ID, capability="FL_SERVER_AND_CLIENT"),
            profile(BRANCH_ID, capability="FL_SERVER_AND_CLIENT"),
        ],
        [
            profile(
                BRANCH_ID,
                capability="FL_SERVER_AND_CLIENT",
                services=[
                    {
                        "serviceInstanceId": "training-a",
                        "serviceName": "nnwdaf-mlmodeltraining",
                        "nfServiceStatus": "REGISTERED",
                        "apiPrefix": "http://branch-a.example",
                    },
                    {
                        "serviceInstanceId": "training-b",
                        "serviceName": "nnwdaf-mlmodeltraining",
                        "nfServiceStatus": "REGISTERED",
                        "apiPrefix": "http://branch-b.example",
                    },
                ],
            )
        ],
    ],
)
def test_hierarchy_discovery_rejects_missing_ambiguous_or_ineligible_target(profiles):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"validityPeriod": 60, "nfInstances": profiles},
            request=request,
        )

    instance = resolver(handler)

    with pytest.raises(FLDiscoveryError):
        instance.resolve(
            nf_instance_id=BRANCH_ID,
            role=NodeRole.BRANCH,
            ml_event="UE_COMMUNICATION",
            model_interoperability="001122",
        )


def test_hierarchy_discovery_rejects_malformed_search_result_and_peer_error():
    responses = iter(
        [
            (200, {"nfInstances": {}}),
            (503, {"status": 503}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        status, payload = next(responses)
        return httpx.Response(status, json=payload, request=request)

    instance = resolver(handler)
    for _ in range(2):
        with pytest.raises(FLDiscoveryError):
            instance.resolve(
                nf_instance_id=BRANCH_ID,
                role=NodeRole.BRANCH,
                ml_event="UE_COMMUNICATION",
                model_interoperability="001122",
            )


TAI = {"plmnId": {"mcc": "466", "mnc": "92"}, "tac": "000001"}


def test_a_monitored_scope_asks_for_a_client_serving_its_tracking_areas() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        query = json.loads(request.url.params["ml-analytics-info-list"])[0]
        assert query["trackingAreaList"] == [TAI]
        assert query["flCapabilityType"] == "FL_CLIENT"
        return httpx.Response(
            200,
            json={
                "nfInstances": [profile(LEAF_ID, capability="FL_CLIENT", tracking_areas=[TAI])]
            },
            request=request,
        )

    resolved = resolver(handler).resolve(
        nf_instance_id=LEAF_ID,
        role=NodeRole.LEAF,
        ml_event="UE_COMMUNICATION",
        model_interoperability="001122",
        tracking_areas=[TAI],
    )

    assert resolved.target.api_root == f"http://{LEAF_ID}.example"


@pytest.mark.parametrize(
    "served",
    [
        pytest.param([{**TAI, "tac": "000999"}], id="another tracking area"),
        pytest.param(None, id="no tracking area advertised"),
    ],
)
def test_a_client_not_serving_the_scope_tracking_area_is_rejected(served) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "nfInstances": [profile(LEAF_ID, capability="FL_CLIENT", tracking_areas=served)]
            },
            request=request,
        )

    with pytest.raises(FLDiscoveryError, match="capability"):
        resolver(handler).resolve(
            nf_instance_id=LEAF_ID,
            role=NodeRole.LEAF,
            ml_event="UE_COMMUNICATION",
            model_interoperability="001122",
            tracking_areas=[TAI],
        )
