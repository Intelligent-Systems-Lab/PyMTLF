import httpx
import pytest

from py_mtlf.core.nwdaf_context import NwdafContext, NwdafContextClient

# Contract section 9.8: the local information Go-C returns to PyMTLF-C.
GO_C_INTERNAL = "http://127.0.0.1:8290"
GO_C_CONTEXT = {
    "nfInstanceId": "33333333-3333-4333-8333-333333333333",
    "apiRoot": "http://127.0.0.1:8280",
    "roles": {"mtlf": {"endpoint": "http://127.0.0.1:9292"}},
}


def test_context_client_reads_local_information_from_go_internal_api():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json=GO_C_CONTEXT,
            headers={"X-NWDAF-Response-Source": "GO"},
            request=request,
        )

    client = _context_client(handler)

    first = client.get()
    second = client.get()

    assert first == NwdafContext(
        nf_instance_id="33333333-3333-4333-8333-333333333333",
        api_root="http://127.0.0.1:8280",
        internal_api_root=GO_C_INTERNAL,
        mtlf_endpoint="http://127.0.0.1:9292",
    )
    assert second == first
    assert [(request.method, str(request.url)) for request in requests] == [
        ("GET", "http://127.0.0.1:8290/internal/nwdaf-context")
    ]


def test_context_client_retries_until_go_answers():
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(502, request=request)
        return httpx.Response(200, json=GO_C_CONTEXT, request=request)

    client = _context_client(handler)

    with pytest.raises(RuntimeError, match="status 502"):
        client.get()
    assert client.get().nf_instance_id == GO_C_CONTEXT["nfInstanceId"]


@pytest.mark.parametrize(
    "payload",
    [
        {key: value for key, value in GO_C_CONTEXT.items() if key != "nfInstanceId"},
        {key: value for key, value in GO_C_CONTEXT.items() if key != "apiRoot"},
        {**GO_C_CONTEXT, "roles": {"anlf": {"endpoint": "http://127.0.0.1:9093"}}},
        {**GO_C_CONTEXT, "apiRoot": "not-a-uri"},
    ],
)
def test_context_client_rejects_local_information_without_its_own_role(payload):
    client = _context_client(lambda request: httpx.Response(200, json=payload, request=request))

    with pytest.raises(RuntimeError, match="malformed"):
        client.get()


def _context_client(handler) -> NwdafContextClient:
    return NwdafContextClient(
        GO_C_INTERNAL,
        30,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
