import json

import httpx
from nwdaf_context import context_client, go_api

from py_mtlf.clients.nrf import NrfClient
from py_mtlf.core.nwdaf_discovery import NwdafMonitorResolver

TARGET_ID = "11111111-1111-4111-8111-111111111111"


def nwdaf_context():
    return context_client(
        nf_instance_id="33333333-3333-4333-8333-333333333333",
        api_root="http://go-c.example",
    )


def test_containing_nwdaf_monitor_uses_stateless_context_without_nrf():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500, request=request)

    nrf = NrfClient(go_api(handler), 30)
    context = nwdaf_context()
    resolver = NwdafMonitorResolver(context, nrf)

    target = resolver.resolve(context.get().nf_instance_id)

    assert target is not None
    assert target.nf_instance_id == context.get().nf_instance_id
    assert target.nf_service_instance_id == "containing-nwdaf-mlmodelmonitor"
    assert target.api_root == "http://go-c.example"
    assert calls == 0


def test_exact_monitor_discovery_selects_requested_nwdaf_and_caches():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        params = request.url.params
        assert params["target-nf-type"] == "NWDAF"
        assert params["requester-nf-type"] == "NWDAF"
        assert params["target-nf-instance-id"] == TARGET_ID
        assert params["service-names"] == "nnwdaf-mlmodelmonitor"
        assert json.loads(params["ml-analytics-info-list"]) == [
            {"mlAnalyticsIds": ["UE_COMMUNICATION"]}
        ]
        return httpx.Response(
            200,
            json={
                "validityPeriod": 60,
                "nfInstances": [
                    {
                        "nfInstanceId": "22222222-2222-4222-8222-222222222222",
                        "nfStatus": "REGISTERED",
                        "nwdafInfo": {
                            "mlAnalyticsList": [{"mlAnalyticsIds": ["UE_COMMUNICATION"]}]
                        },
                        "nfServices": [
                            {
                                "serviceInstanceId": "wrong-service",
                                "serviceName": "nnwdaf-mlmodelmonitor",
                                "nfServiceStatus": "REGISTERED",
                                "apiPrefix": "http://wrong.example",
                            }
                        ],
                    },
                    {
                        "nfInstanceId": TARGET_ID,
                        "nfStatus": "REGISTERED",
                        "nwdafInfo": {
                            "mlAnalyticsList": [{"mlAnalyticsIds": ["UE_COMMUNICATION"]}]
                        },
                        "nfServices": [
                            {
                                "serviceInstanceId": "monitor-a",
                                "serviceName": "nnwdaf-mlmodelmonitor",
                                "nfServiceStatus": "REGISTERED",
                                "apiPrefix": "http://nwdaf-a.example",
                            }
                        ],
                    },
                ],
            },
            request=request,
        )

    nrf = NrfClient(go_api(handler), 30)
    resolver = NwdafMonitorResolver(nwdaf_context(), nrf)

    first = resolver.resolve(TARGET_ID)
    second = resolver.resolve(TARGET_ID)

    assert first == second
    assert first is not None
    assert first.nf_instance_id == TARGET_ID
    assert first.nf_service_instance_id == "monitor-a"
    assert first.api_root == "http://nwdaf-a.example"
    assert calls == 1


def test_exact_monitor_discovery_keeps_missing_target_pending():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"validityPeriod": 0, "nfInstances": []},
            request=request,
        )

    nrf = NrfClient(go_api(handler), 30)
    resolver = NwdafMonitorResolver(nwdaf_context(), nrf)

    assert resolver.resolve(TARGET_ID) is None
