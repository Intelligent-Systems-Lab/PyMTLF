"""Downloads that do not pass through Go (D2 exception).

Peer PyMTLF artifacts and ADRF-owned model files are fetched from their URLs, and ADRF
data-store records from the ADRF's API root, directly.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from urllib.parse import urlencode, urljoin, urlsplit

import httpx

from py_mtlf.clients.go import Reply, TransportError, send
from py_mtlf.clients.nrf import normalize_api_root


class ArtifactDownloader:
    def __init__(self, http: httpx.Client, timeout: float) -> None:
        self._http = http
        self._timeout = timeout

    @contextmanager
    def open(self, url: str) -> Iterator[tuple[int, Iterator[bytes]]]:
        """Yield the response status and its body chunks."""
        try:
            with self._http.stream("GET", url, timeout=self._timeout) as response:
                yield response.status_code, response.iter_bytes()
        except httpx.HTTPError as error:
            raise TransportError(str(error)) from error


class AdrfRecordFetcher:
    """Fetch one data-store record by fetch correlation ID, following same-origin redirects."""

    def __init__(self, http: httpx.Client, timeout: float, max_redirects: int) -> None:
        self._http = http
        self._timeout = timeout
        self._max_redirects = max_redirects

    def fetch(self, api_root: str, fetch_id: str) -> Reply:
        current = (
            normalize_api_root(api_root)
            + "/nadrf-datamanagement/v1/data-store-records?"
            + urlencode({"fetch-correlation-ids": fetch_id})
        )
        for redirect_count in range(self._max_redirects + 1):
            response = send(self._http, "GET", current, timeout=self._timeout)
            if response.status_code not in {307, 308}:
                return response
            if redirect_count == self._max_redirects:
                raise RuntimeError("ADRF fetch exceeded max_redirects")
            target = urljoin(current, response.location)
            if not response.location or not _same_origin(target, api_root):
                raise RuntimeError("ADRF fetch redirect is missing or crosses origin")
            current = target
        raise RuntimeError("ADRF fetch redirect handling exhausted")


def _same_origin(left: str, right: str) -> bool:
    left_url = urlsplit(left)
    right_url = urlsplit(right)
    return (left_url.scheme.lower(), left_url.hostname, left_url.port) == (
        right_url.scheme.lower(),
        right_url.hostname,
        right_url.port,
    )
