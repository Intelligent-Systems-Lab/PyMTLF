import json

import httpx
import pytest
from nwdaf_context import context_client, go_api

from py_mtlf.clients.nrf import NrfClient
from py_mtlf.core.accuracy_policy import ScopeReference
from py_mtlf.core.fl_orchestration import FlatParticipantScope
from py_mtlf.core.fl_server import FLClientCandidate, FLClientResolver
from py_mtlf.wire.private import SelectedTarget


def discovery_profile(target_id: str) -> dict:
    return {
        "nfInstanceId": target_id,
        "nfStatus": "REGISTERED",
        "nwdafInfo": {
            "mlAnalyticsList": [
                {
                    "mlAnalyticsIds": ["UE_COMMUNICATION"],
                    "trackingAreaList": [
                        {
                            "plmnId": {"mcc": "466", "mnc": "92"},
                            "tac": "000001",
                        }
                    ],
                    "mlModelInterInfo": {"vendorList": ["001122"]},
                    "flCapabilityType": "FL_CLIENT",
                }
            ]
        },
        "nfServices": [
            {
                "serviceInstanceId": "training-a",
                "serviceName": "nnwdaf-mlmodeltraining",
                "nfServiceStatus": "REGISTERED",
                "apiPrefix": "http://nwdaf-a.example",
            }
        ],
    }


def scope(name: str, tac: str, owner_id: str) -> ScopeReference:
    return ScopeReference(
        scope_key=name,
        consumer_id=owner_id,
        model_ids=(1,),
        ml_event="UE_COMMUNICATION",
        ml_event_filter={
            "networkArea": {
                "tais": [
                    {
                        "plmnId": {"mcc": "466", "mnc": "92"},
                        "tac": tac,
                    }
                ]
            }
        },
        target_ue={"intGroupIds": ["group-G"]},
    )


def test_fl_client_discovery_requests_training_capability_for_scope_tai():
    target_id = "11111111-1111-4111-8111-111111111111"
    projection = context_client(
        nf_instance_id="33333333-3333-4333-8333-333333333333",
        api_root="http://go-c.example",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        assert params["target-nf-type"] == "NWDAF"
        assert params["requester-nf-type"] == "NWDAF"
        assert params["target-nf-instance-id"] == target_id
        assert params["service-names"] == "nnwdaf-mlmodeltraining"
        assert json.loads(params["ml-analytics-info-list"]) == [
            {
                "flCapabilityType": "FL_CLIENT",
                "mlAnalyticsIds": ["UE_COMMUNICATION"],
                "mlModelInterInfo": {"vendorList": ["001122"]},
                "trackingAreaList": [
                    {
                        "plmnId": {"mcc": "466", "mnc": "92"},
                        "tac": "000001",
                    }
                ],
            }
        ]
        return httpx.Response(
            200,
            json={
                "nfInstances": [
                    {
                        "nfInstanceId": target_id,
                        "nfStatus": "REGISTERED",
                        "nwdafInfo": {
                            "mlAnalyticsList": [
                                {
                                    "mlAnalyticsIds": ["UE_COMMUNICATION"],
                                    "trackingAreaList": [
                                        {
                                            "plmnId": {"mcc": "466", "mnc": "92"},
                                            "tac": "000001",
                                        }
                                    ],
                                    "mlModelInterInfo": {"vendorList": ["001122"]},
                                    "flCapabilityType": "FL_CLIENT",
                                }
                            ]
                        },
                        "nfServices": [
                            {
                                "serviceInstanceId": "training-a",
                                "serviceName": "nnwdaf-mlmodeltraining",
                                "nfServiceStatus": "REGISTERED",
                                "apiPrefix": "http://nwdaf-a.example",
                            }
                        ],
                    }
                ]
            },
            request=request,
        )

    resolver = FLClientResolver(projection, NrfClient(go_api(handler), 30))

    assert resolver.discover(scope("scope-a", "000001", target_id), "001122") == (
        FLClientCandidate(
            target=SelectedTarget(
                nfInstanceId=target_id,
                nfServiceInstanceId="training-a",
                serviceName="nnwdaf-mlmodeltraining",
                apiRoot="http://nwdaf-a.example",
            ),
            tracking_areas=("466-92-000001",),
        ),
    )


@pytest.mark.parametrize(
    "mismatch",
    [
        "identity",
        "nf_status",
        "service_name",
        "service_status",
        "capability",
        "event",
        "interoperability",
        "tracking_area",
    ],
)
def test_fl_client_discovery_rejects_exact_profile_mismatch(mismatch):
    target_id = "11111111-1111-4111-8111-111111111111"
    profile = discovery_profile(target_id)
    analytics = profile["nwdafInfo"]["mlAnalyticsList"][0]
    service = profile["nfServices"][0]
    if mismatch == "identity":
        profile["nfInstanceId"] = "22222222-2222-4222-8222-222222222222"
    elif mismatch == "nf_status":
        profile["nfStatus"] = "SUSPENDED"
    elif mismatch == "service_name":
        service["serviceName"] = "nnwdaf-analyticsinfo"
    elif mismatch == "service_status":
        service["nfServiceStatus"] = "SUSPENDED"
    elif mismatch == "capability":
        analytics["flCapabilityType"] = "FL_SERVER"
    elif mismatch == "event":
        analytics["mlAnalyticsIds"] = ["DN_PERFORMANCE"]
    elif mismatch == "interoperability":
        analytics["mlModelInterInfo"] = {"vendorList": ["different"]}
    else:
        analytics["trackingAreaList"][0]["tac"] = "000999"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"nfInstances": [profile]},
            request=request,
        )

    resolver = FLClientResolver(
        context_client(nf_instance_id="33333333-3333-4333-8333-333333333333"),
        NrfClient(go_api(handler), 30),
    )
    participant_scope = FlatParticipantScope.from_monitor_scope(
        scope("scope-a", "000001", target_id)
    )
    assert resolver.discover(participant_scope, "001122") == ()
