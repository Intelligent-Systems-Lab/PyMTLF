from collections.abc import Callable

import httpx

from py_mtlf.clients.go import GoApi
from py_mtlf.clients.model_training import ModelTrainingClient
from py_mtlf.clients.nwdaf_context import NwdafContextClient

GO_INTERNAL = "http://go-internal.example"


def go_api(
    handler: Callable[[httpx.Request], httpx.Response],
    internal_api_root: str = GO_INTERNAL,
) -> GoApi:
    """A Go internal API whose answers come from handler."""
    return GoApi(httpx.Client(transport=httpx.MockTransport(handler)), internal_api_root)


def unreachable_training() -> ModelTrainingClient:
    """Training operations and notifications to a Go that cannot be reached."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Go is unreachable", request=request)

    return ModelTrainingClient(go_api(handler), 30)


def context_client(
    *,
    nf_instance_id: str = "11111111-1111-4111-8111-111111111111",
    api_root: str = "http://go.example",
    mtlf_endpoint: str = "http://127.0.0.1:9292",
) -> NwdafContextClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            request=request,
            json={
                "nfInstanceId": nf_instance_id,
                "apiRoot": api_root,
                "roles": {"mtlf": {"endpoint": mtlf_endpoint}},
            },
        )

    return NwdafContextClient(go_api(handler), 30)


def recovering_context_client(
    *,
    nf_instance_id: str = "11111111-1111-4111-8111-111111111111",
    api_root: str = "http://go.example",
    mtlf_endpoint: str = "http://127.0.0.1:9292",
) -> tuple[NwdafContextClient, Callable[[], None]]:
    """A client whose Go context answers 503 until the returned function is called."""
    available = False

    def handler(request: httpx.Request) -> httpx.Response:
        if not available:
            return httpx.Response(503, request=request)
        return httpx.Response(
            200,
            request=request,
            json={
                "nfInstanceId": nf_instance_id,
                "apiRoot": api_root,
                "roles": {"mtlf": {"endpoint": mtlf_endpoint}},
            },
        )

    def recover() -> None:
        nonlocal available
        available = True

    return NwdafContextClient(go_api(handler), 30), recover
