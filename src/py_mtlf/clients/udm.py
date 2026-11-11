"""Group membership lookups at the UDM, sent through the Go internal API."""

import httpx

from py_mtlf.clients.nrf import select_service
from py_mtlf.wire.internal_api import (
    NRF_DISCOVERY_PATH,
    TARGET_API_ROOT_HEADER,
    UDM_GROUP_IDENTIFIERS_PATH,
    peer_response_invalid,
)


class UdmGroupClient:
    """Expand an Internal Group ID into its member SUPIs (Nudm_SDM group data)."""

    def __init__(self, http: httpx.Client, internal_api_root: str) -> None:
        self._http = http
        self._internal_api_root = internal_api_root

    @classmethod
    def create(cls, internal_api_root: str, timeout_seconds: float) -> "UdmGroupClient":
        return cls(httpx.Client(timeout=timeout_seconds), internal_api_root)

    def close(self) -> None:
        self._http.close()

    def members(self, group_id: str) -> tuple[str, ...]:
        discovery = self._http.get(
            self._internal_api_root + NRF_DISCOVERY_PATH,
            params={
                "target-nf-type": "UDM",
                "requester-nf-type": "NWDAF",
                "service-names": "nudm-sdm",
                "internal-group-identity": group_id,
            },
        )
        if discovery.status_code != 200 or peer_response_invalid(discovery.headers):
            raise RuntimeError(f"UDM discovery for group {group_id} failed")
        udm, _ = select_service(discovery.json(), "nudm-sdm")
        if udm is None:
            raise RuntimeError(f"no UDM serves group {group_id}")
        response = self._http.get(
            self._internal_api_root + UDM_GROUP_IDENTIFIERS_PATH,
            params={"int-group-id": group_id, "ue-id-ind": "true"},
            headers={TARGET_API_ROOT_HEADER: udm.api_root},
        )
        if response.status_code != 200 or peer_response_invalid(response.headers):
            raise RuntimeError(
                f"UDM group lookup for {group_id} failed with {response.status_code}"
            )
        body = response.json()
        if body.get("intGroupId") not in {None, "", group_id}:
            raise RuntimeError("UDM returned a different Internal Group ID")
        supis = tuple(
            str(member["supi"])
            for member in body.get("ueIdList") or []
            if isinstance(member, dict) and member.get("supi")
        )
        if not supis:
            raise RuntimeError(f"Internal Group {group_id} has no UE members")
        return supis
