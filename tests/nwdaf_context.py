from collections.abc import Callable

import httpx

from py_mtlf.core.nwdaf_context import NwdafContext, NwdafContextClient


def context_client(
    *,
    nf_instance_id: str = "11111111-1111-4111-8111-111111111111",
    api_root: str = "http://go.example",
    internal_api_root: str = "http://go-internal.example",
    mtlf_endpoint: str = "http://127.0.0.1:9292",
) -> NwdafContextClient:
    context = NwdafContext(
        nf_instance_id=nf_instance_id,
        api_root=api_root,
        internal_api_root=internal_api_root,
        mtlf_endpoint=mtlf_endpoint,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            request=request,
            json={
                "nfInstanceId": context.nf_instance_id,
                "apiRoot": context.api_root,
                "roles": {"mtlf": {"endpoint": context.mtlf_endpoint}},
            },
        )

    return NwdafContextClient(
        internal_api_root,
        30,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        initial=context,
    )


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

    client = NwdafContextClient(
        "http://go-internal.example",
        30,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return client, recover
