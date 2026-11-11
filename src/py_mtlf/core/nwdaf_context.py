import threading
from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import UUID

import httpx

from py_mtlf.wire.internal_api import NWDAF_CONTEXT_PATH


@dataclass(frozen=True)
class NwdafContext:
    nf_instance_id: str
    api_root: str
    internal_api_root: str
    mtlf_endpoint: str


class NwdafContextClient:
    """Read the containing NWDAF identity once and keep it; Go never changes it at runtime."""

    def __init__(
        self,
        internal_api_root: str,
        request_timeout_seconds: float,
        *,
        client: httpx.Client | None = None,
        initial: NwdafContext | None = None,
    ) -> None:
        self._internal_api_root = _validate_root(internal_api_root)
        if request_timeout_seconds <= 0:
            raise ValueError("containing NWDAF request timeout must be positive")
        self._request_timeout_seconds = request_timeout_seconds
        self._client = client or httpx.Client(timeout=request_timeout_seconds)
        self._owns_client = client is None
        self._lock = threading.RLock()
        self._cached = initial

    def open(self) -> None:
        with self._lock:
            if self._owns_client and self._client.is_closed:
                self._client = httpx.Client(timeout=self._request_timeout_seconds)

    def get(self) -> NwdafContext:
        with self._lock:
            if self._cached is not None:
                return self._cached
        try:
            response = self._client.get(
                self._internal_api_root + NWDAF_CONTEXT_PATH,
                follow_redirects=False,
            )
        except httpx.HTTPError as error:
            raise RuntimeError("containing NWDAF context is unavailable") from error
        if response.status_code != 200:
            raise RuntimeError(
                f"containing NWDAF context returned status {response.status_code}"
            )
        try:
            payload = response.json()
            if not isinstance(payload, dict):
                raise TypeError("context response must be an object")
            context = NwdafContext(
                nf_instance_id=str(UUID(str(payload["nfInstanceId"]))),
                api_root=_validate_root(str(payload["apiRoot"])),
                internal_api_root=self._internal_api_root,
                mtlf_endpoint=_validate_root(str(payload["roles"]["mtlf"]["endpoint"])),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("containing NWDAF context is malformed") from error
        with self._lock:
            self._cached = context
        return context

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


def _validate_root(value: str) -> str:
    normalized = value.strip().rstrip("/")
    parsed = urlsplit(normalized)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("containing NWDAF API root must be an absolute HTTP(S) URI")
    return normalized
