"""Group membership lookups at the UDM, sent through the Go internal API."""

from py_mtlf.clients.go import GoApi
from py_mtlf.clients.nrf import DiscoveryError, NrfClient, select_service
from py_mtlf.wire.internal_api import UDM_GROUP_IDENTIFIERS_PATH


class UdmGroupClient:
    """Expand an Internal Group ID into its member SUPIs (Nudm_SDM group data)."""

    def __init__(self, go: GoApi, nrf: NrfClient, timeout: float) -> None:
        self._go = go
        self._nrf = nrf
        self._timeout = timeout

    def members(self, group_id: str) -> tuple[str, ...]:
        try:
            discovery = self._nrf.search(
                {
                    "target-nf-type": "UDM",
                    "requester-nf-type": "NWDAF",
                    "service-names": "nudm-sdm",
                    "internal-group-identity": group_id,
                }
            )
        except DiscoveryError as error:
            raise RuntimeError(f"UDM discovery for group {group_id} failed") from error
        udm, _ = select_service(discovery, "nudm-sdm")
        if udm is None:
            raise RuntimeError(f"no UDM serves group {group_id}")
        response = self._go.request(
            "GET",
            UDM_GROUP_IDENTIFIERS_PATH,
            timeout=self._timeout,
            target_api_root=udm.api_root,
            params={"int-group-id": group_id, "ue-id-ind": "true"},
        )
        if response.status_code != 200:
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
