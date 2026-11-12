import httpx
import pytest
from nwdaf_context import go_api

from py_mtlf.clients.nrf import NrfClient
from py_mtlf.config import AdrfSettings
from py_mtlf.core.adrf_discovery import AdrfResolver


def test_nrf_model_resolution_passes_required_identity_to_go_discovery():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["service-names"] == "nadrf-mlmodelmanagement"
        assert request.url.params["ml-model-storage-ind"] == "true"
        assert request.url.params["target-nf-instance-id"] == "adrf-a"
        return httpx.Response(
            200,
            json={
                "validityPeriod": 60,
                "nfInstances": [
                    {
                        "nfInstanceId": "adrf-a",
                        "nfStatus": "REGISTERED",
                        "nfServices": [
                            {
                                "serviceName": "nadrf-mlmodelmanagement",
                                "nfServiceStatus": "REGISTERED",
                                "apiPrefix": "http://adrf-a.example:9888",
                            }
                        ],
                    }
                ],
            },
            request=request,
        )

    nrf = NrfClient(go_api(handler), 30)
    resolver = AdrfResolver(AdrfSettings(), nrf)

    target = resolver.resolve_model("adrf-a")
    assert target is not None
    assert target.nf_instance_id == "adrf-a"


def test_selects_deterministically_and_reuses_valid_result():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.params["target-nf-type"] == "ADRF"
        assert request.url.params["requester-nf-type"] == "NWDAF"
        assert request.url.params["service-names"] == "nadrf-datamanagement"
        return httpx.Response(
            200,
            json={
                "validityPeriod": 60,
                "nfInstances": [
                    {
                        "nfInstanceId": "b",
                        "nfStatus": "REGISTERED",
                        "nfServices": [
                            {
                                "serviceName": "nadrf-datamanagement",
                                "nfServiceStatus": "REGISTERED",
                                "apiPrefix": "http://adrf-b.example:9888",
                            }
                        ],
                    },
                    {
                        "nfInstanceId": "a",
                        "nfStatus": "REGISTERED",
                        "nfServices": [
                            {
                                "serviceName": "nadrf-datamanagement",
                                "nfServiceStatus": "REGISTERED",
                                "scheme": "http",
                                "ipEndPoints": [{"ipv4Address": "192.0.2.10", "port": 9888}],
                            }
                        ],
                    },
                ],
            },
            request=request,
        )

    nrf = NrfClient(go_api(handler), 30)
    resolver = AdrfResolver(AdrfSettings(), nrf)

    assert resolver.resolve() == "http://192.0.2.10:9888"
    assert resolver.resolve() == "http://192.0.2.10:9888"
    assert calls == 1


def test_uses_service_identity_before_api_root():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "validityPeriod": 60,
                "nfInstances": [
                    {
                        "nfInstanceId": "adrf-a",
                        "nfStatus": "REGISTERED",
                        "nfServices": [
                            {
                                "serviceInstanceId": "service-z",
                                "serviceName": "nadrf-datamanagement",
                                "nfServiceStatus": "REGISTERED",
                                "apiPrefix": "http://adrf-a.example:9888",
                            }
                        ],
                        "nfServiceList": {
                            "service-a": {
                                "serviceName": "nadrf-datamanagement",
                                "nfServiceStatus": "REGISTERED",
                                "apiPrefix": "http://adrf-z.example:9888",
                            }
                        },
                    }
                ],
            },
            request=request,
        )

    nrf = NrfClient(go_api(handler), 30)
    resolver = AdrfResolver(AdrfSettings(), nrf)

    assert resolver.resolve() == "http://adrf-z.example:9888"


@pytest.mark.parametrize(
    "body",
    [
        {"nfInstances": []},
        {"validityPeriod": -1, "nfInstances": []},
        {"validityPeriod": 10, "nfInstances": None},
    ],
)
def test_rejects_malformed_search_result(body):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body, request=request)

    nrf = NrfClient(go_api(handler), 30)
    resolver = AdrfResolver(AdrfSettings(), nrf)

    with pytest.raises(ValueError, match="malformed SearchResult"):
        resolver.resolve()
