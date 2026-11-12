"""NRF discovery through Go, and reading its results: which API root serves a service."""

from typing import Any
from urllib.parse import urlsplit

from py_mtlf.clients.go import GoApi
from py_mtlf.wire.internal_api import NRF_DISCOVERY_PATH
from py_mtlf.wire.private import SelectedTarget


class DiscoveryError(Exception):
    """NRF discovery answered with a status other than 200."""


class NrfClient:
    """Nnrf_NFDiscovery sent to Go, which forwards it to the configured NRF."""

    def __init__(self, go: GoApi, timeout: float) -> None:
        self._go = go
        self._timeout = timeout

    def search(self, params: dict[str, str]) -> Any:
        """Return the decoded SearchResult of one discovery query."""
        response = self._go.request("GET", NRF_DISCOVERY_PATH, timeout=self._timeout, params=params)
        if response.status_code != 200:
            raise DiscoveryError(f"NRF discovery returned status {response.status_code}")
        return response.json()


def normalize_api_root(value: str) -> str:
    value = value.strip().rstrip("/")
    parsed = urlsplit(value)
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("ADRF API root has an invalid port") from error
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError("ADRF API root must be an HTTP(S) origin")
    return value


def select_service(
    result: object,
    service_name: str,
    required_nf_instance_id: str = "",
) -> tuple[SelectedTarget | None, int]:
    """Pick the registered instance of a service from an NRF SearchResult.

    Returns the lowest-ordered candidate (or None) and the result's validity period.
    """
    validity = result.get("validityPeriod") if isinstance(result, dict) else None
    instances = result.get("nfInstances") if isinstance(result, dict) else None
    if not isinstance(validity, int) or validity < 0 or not isinstance(instances, list):
        raise ValueError("NRF discovery returned a malformed SearchResult")
    candidates: list[tuple[str, str, str]] = []
    for profile in instances:
        if profile.get("nfStatus") not in {"", None, "REGISTERED"}:
            continue
        if required_nf_instance_id and profile.get("nfInstanceId") != required_nf_instance_id:
            continue
        services = [
            (str(service.get("serviceInstanceId", "")), service)
            for service in (profile.get("nfServices") or [])
        ]
        services.extend(
            (str(service.get("serviceInstanceId") or service_id), service)
            for service_id, service in (profile.get("nfServiceList") or {}).items()
        )
        for service_id, service in services:
            if (
                service.get("serviceName") != service_name
                or service.get("nfServiceStatus") != "REGISTERED"
            ):
                continue
            api_root = service.get("apiPrefix") or _derive_root(profile, service)
            if api_root:
                candidates.append(
                    (
                        str(profile.get("nfInstanceId", "")),
                        service_id,
                        normalize_api_root(api_root),
                    )
                )
    if not candidates:
        return None, validity
    candidates.sort()
    instance_id, service_id, api_root = candidates[0]
    selected = SelectedTarget(
        nfInstanceId=instance_id,
        nfServiceInstanceId=service_id or f"{instance_id}:{service_name}",
        serviceName=service_name,
        apiRoot=api_root,
    )
    return selected, validity


def _derive_root(profile: dict, service: dict) -> str:
    scheme = service.get("scheme")
    host = service.get("fqdn") or profile.get("fqdn")
    port = None
    endpoints = service.get("ipEndPoints") or []
    if not host and endpoints:
        host = endpoints[0].get("ipv4Address") or endpoints[0].get("ipv6Address")
        port = endpoints[0].get("port")
    if not host:
        addresses = profile.get("ipv4Addresses") or []
        host = addresses[0] if addresses else ""
    if not host or scheme not in {"http", "https"}:
        return ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"{scheme}://{host}{f':{port}' if port else ''}"
