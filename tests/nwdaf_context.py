from collections.abc import Callable

import httpx

from py_mtlf.clients.go import GoApi
from py_mtlf.clients.model_training import ModelTrainingClient
from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.wire.internal_api import NWDAF_CONTEXT_PATH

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


class GoContext:
    """The containing Go as the app factory's HTTP client reaches it.

    Only the NWDAF context endpoint answers (503 until recover() is called when available is
    False); every other request fails as if Go were unreachable.
    """

    def __init__(self) -> None:
        self.nf_instance_id = "11111111-1111-4111-8111-111111111111"
        self.api_root = "http://go.example"
        self.mtlf_endpoint = "http://127.0.0.1:9292"
        self.available = True

    def recover(self) -> None:
        self.available = True

    def payload(self) -> dict:
        return {
            "nfInstanceId": self.nf_instance_id,
            "apiRoot": self.api_root,
            "roles": {"mtlf": {"endpoint": self.mtlf_endpoint}},
        }

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.method != "GET" or request.url.path != NWDAF_CONTEXT_PATH:
            raise httpx.ConnectError("Go is unreachable", request=request)
        if not self.available:
            return httpx.Response(503, request=request)
        return httpx.Response(200, request=request, json=self.payload())
