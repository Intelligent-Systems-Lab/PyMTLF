import threading
import time

from py_mtlf.clients.nrf import NrfClient, select_service
from py_mtlf.config import AdrfSettings
from py_mtlf.wire.private import SelectedTarget


class AdrfResolver:
    def __init__(
        self,
        settings: AdrfSettings,
        nrf: NrfClient,
    ) -> None:
        self._settings = settings
        self._nrf = nrf
        self._lock = threading.RLock()
        self._cached: dict[str, tuple[SelectedTarget | None, float]] = {}

    def resolve(self, required_nf_instance_id: str = "") -> str | None:
        target = self.resolve_data(required_nf_instance_id)
        return target.api_root if target is not None else None

    def resolve_data(self, required_nf_instance_id: str = "") -> SelectedTarget | None:
        return self._resolve_service(
            "nadrf-datamanagement",
            "data-storage-ind",
            required_nf_instance_id,
        )

    def resolve_model(self, required_nf_instance_id: str = "") -> SelectedTarget | None:
        return self._resolve_service(
            "nadrf-mlmodelmanagement",
            "ml-model-storage-ind",
            required_nf_instance_id,
        )

    def invalidate(self, service_name: str | None = None) -> None:
        with self._lock:
            if service_name is None:
                self._cached.clear()
            else:
                for key in tuple(self._cached):
                    if key == service_name or key.startswith(service_name + "|"):
                        self._cached.pop(key, None)

    def _resolve_service(
        self,
        service_name: str,
        capability_indicator: str,
        required_nf_instance_id: str = "",
    ) -> SelectedTarget | None:
        if self._settings.mode == "configured":
            if (
                required_nf_instance_id
                and required_nf_instance_id != self._settings.configured_nf_instance_id
            ):
                return None
            return SelectedTarget(
                nfInstanceId=self._settings.configured_nf_instance_id,
                nfServiceInstanceId=f"configured-{service_name}",
                serviceName=service_name,
                apiRoot=self._settings.configured_endpoint,
            )
        now = time.monotonic()
        cache_key = f"{service_name}|{required_nf_instance_id}"
        with self._lock:
            cached = self._cached.get(cache_key)
            if cached is not None and now < cached[1]:
                return cached[0]
        params = {
            "target-nf-type": "ADRF",
            "requester-nf-type": "NWDAF",
            "service-names": service_name,
            capability_indicator: "true",
        }
        if required_nf_instance_id:
            params["target-nf-instance-id"] = required_nf_instance_id
        selected, validity = select_service(
            self._nrf.search(params), service_name, required_nf_instance_id
        )
        with self._lock:
            self._cached[cache_key] = (
                selected,
                now + validity if validity > 0 else now,
            )
        return selected
