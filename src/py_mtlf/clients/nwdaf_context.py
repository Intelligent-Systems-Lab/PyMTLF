import threading
from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import UUID

from py_mtlf.clients.go import GoApi, TransportError
from py_mtlf.wire.internal_api import NWDAF_CONTEXT_PATH


@dataclass(frozen=True)
class NwdafContext:
    nf_instance_id: str
    api_root: str
    mtlf_endpoint: str


class NwdafContextClient:
    """Read the containing NWDAF identity once and keep it; Go never changes it at runtime."""

    def __init__(self, go: GoApi, timeout: float) -> None:
        self._go = go
        self._timeout = timeout
        self._lock = threading.RLock()
        self._cached: NwdafContext | None = None

    def get(self) -> NwdafContext:
        with self._lock:
            if self._cached is not None:
                return self._cached
        try:
            response = self._go.request("GET", NWDAF_CONTEXT_PATH, timeout=self._timeout)
        except TransportError as error:
            raise RuntimeError("containing NWDAF context is unavailable") from error
        if response.status_code != 200:
            raise RuntimeError(f"containing NWDAF context returned status {response.status_code}")
        try:
            payload = response.json()
            if not isinstance(payload, dict):
                raise TypeError("context response must be an object")
            context = NwdafContext(
                nf_instance_id=str(UUID(str(payload["nfInstanceId"]))),
                api_root=_validate_root(str(payload["apiRoot"])),
                mtlf_endpoint=_validate_root(str(payload["roles"]["mtlf"]["endpoint"])),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError("containing NWDAF context is malformed") from error
        with self._lock:
            self._cached = context
        return context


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
