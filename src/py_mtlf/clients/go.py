"""Requests to the containing Go NWDAF's internal API.

The field-level contract is section 9 of the NWDAF backend interaction architecture: the
target headers, the response-source header, and Go's own 502/504 answers.
"""

import json
from dataclasses import dataclass
from typing import Any

import httpx

from py_mtlf.wire.internal_api import (
    RESPONSE_SOURCE_HEADER,
    TARGET_API_ROOT_HEADER,
    TARGET_URI_HEADER,
)


class TransportError(Exception):
    """The request got no usable HTTP response: connection failure, timeout, or protocol error."""


@dataclass(frozen=True)
class Reply:
    """The parts of an HTTP response that callers read."""

    status_code: int
    text: str = ""
    location: str = ""
    source: str = ""

    @classmethod
    def of(cls, response: httpx.Response) -> "Reply":
        return cls(
            status_code=response.status_code,
            text=response.text,
            location=response.headers.get("Location", ""),
            source=response.headers.get(RESPONSE_SOURCE_HEADER, ""),
        )

    def json(self) -> Any:
        return json.loads(self.text)

    @property
    def peer_unreachable(self) -> bool:
        """Go answered for a peer it could not reach (502) or that timed out (504)."""
        return self.status_code in {502, 504} and self.source == "GO"

    @property
    def problem_cause(self) -> str | None:
        """The ProblemDetails cause; HTTP_<status> when the body is not a JSON object."""
        try:
            return self.json().get("cause")
        except (ValueError, AttributeError):
            return f"HTTP_{self.status_code}"


def http_client(timeout: float) -> httpx.Client:
    """The connection pool the app factory creates and its lifespan closes."""
    return httpx.Client(follow_redirects=False, timeout=timeout)


def send(http: httpx.Client, method: str, url: str, **kwargs: Any) -> Reply:
    """Send one request without following redirects."""
    try:
        return Reply.of(http.request(method, url, follow_redirects=False, **kwargs))
    except httpx.HTTPError as error:
        raise TransportError(str(error)) from error


def split_location(location: str, api_name: str) -> tuple[str, str]:
    """Split a peer Location at /{apiName}/ into the target API root and the path."""
    index = location.find(f"/{api_name}/")
    if index <= 0:
        raise ValueError(f"Location does not identify a {api_name} resource: {location}")
    return location[:index], location[index:]


class GoApi:
    """The Go internal API at the configured root; every request carries its own timeout."""

    def __init__(self, http: httpx.Client, internal_api_root: str) -> None:
        self._http = http
        self._root = internal_api_root.rstrip("/")

    def request(
        self,
        method: str,
        path: str,
        *,
        timeout: float,
        target_api_root: str | None = None,
        **kwargs: Any,
    ) -> Reply:
        headers = dict(kwargs.pop("headers", {}))
        if target_api_root is not None:
            headers[TARGET_API_ROOT_HEADER] = target_api_root
        return send(
            self._http, method, self._root + path, headers=headers, timeout=timeout, **kwargs
        )

    def request_resource(
        self,
        method: str,
        location: str,
        api_name: str,
        *,
        timeout: float,
        **kwargs: Any,
    ) -> Reply:
        """Act on a peer resource: its Location splits into the target header and the path."""
        api_root, path = split_location(location, api_name)
        return self.request(method, path, timeout=timeout, target_api_root=api_root, **kwargs)

    def notify(self, api_name: str, target_uri: str, payload: object, *, timeout: float) -> Reply:
        """Send a notification; it leaves through Go (contract section 9.2)."""
        return self.request(
            "POST",
            f"/internal/notifications/{api_name}",
            timeout=timeout,
            headers={TARGET_URI_HEADER: target_uri},
            json=payload,
        )
