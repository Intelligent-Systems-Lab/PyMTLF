from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import urlsplit

import httpx

from py_mtlf.config import FederatedLearningSettings
from py_mtlf.core.fl_hierarchy import normalize_nf_instance_id
from py_mtlf.core.nwdaf_context import NwdafContextClient
from py_mtlf.core.workloads import IMAGE_MODEL_INTEROPERABILITY
from py_mtlf.wire.internal_api import NRF_DISCOVERY_PATH
from py_mtlf.wire.private import SelectedTarget


class HierarchyDiscoveryError(RuntimeError):
    pass


class HierarchyNodeRole(StrEnum):
    BRANCH = "BRANCH"
    LEAF = "LEAF"


@dataclass(frozen=True)
class ResolvedHierarchyNode:
    nf_instance_id: str
    role: HierarchyNodeRole
    target: SelectedTarget


class HierarchyNodeResolver:
    def __init__(
        self,
        settings: FederatedLearningSettings,
        nwdaf_context: NwdafContextClient,
        client: httpx.Client | None = None,
    ) -> None:
        self._nwdaf_context = nwdaf_context
        self._client = client or httpx.Client(
            timeout=settings.request_timeout_seconds,
            follow_redirects=False,
        )
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def resolve(
        self,
        *,
        nf_instance_id: str,
        role: HierarchyNodeRole,
        ml_event: str,
        model_interoperability: str,
    ) -> ResolvedHierarchyNode:
        nf_id = normalize_nf_instance_id(nf_instance_id)
        if not isinstance(role, HierarchyNodeRole):
            raise ValueError("role must be a HierarchyNodeRole")
        if not ml_event.strip() or ml_event.strip() != ml_event:
            raise ValueError("ml_event must be a non-empty canonical value")
        if not model_interoperability.strip():
            raise ValueError("model_interoperability must not be blank")
        profile_interoperability = _profile_interoperability(model_interoperability)

        capability = (
            "FL_SERVER_AND_CLIENT"
            if role is HierarchyNodeRole.BRANCH
            else "FL_CLIENT"
        )
        query_entry = {
            "mlAnalyticsIds": [ml_event],
            "flCapabilityType": capability,
            "mlModelInterInfo": {"vendorList": [profile_interoperability]},
        }
        try:
            context = self._nwdaf_context.get()
            profiles = _search_result_profiles(
                self._search(
                    context.internal_api_root,
                    query_entry=query_entry,
                    target_nf_instance_id=nf_id,
                )
            )
        except (httpx.HTTPError, ValueError) as error:
            raise HierarchyDiscoveryError(
                f"NRF discovery failed for {role.value} {nf_id}"
            ) from error

        exact_profiles = []
        for profile in profiles:
            if not isinstance(profile, dict):
                raise HierarchyDiscoveryError("NRF discovery returned a malformed NF profile")
            if profile.get("nfInstanceId") == nf_id:
                exact_profiles.append(profile)
        if len(exact_profiles) != 1:
            raise HierarchyDiscoveryError(
                f"NRF discovery did not uniquely resolve {role.value} {nf_id}"
            )
        profile = exact_profiles[0]
        if profile.get("nfStatus") != "REGISTERED":
            raise HierarchyDiscoveryError(f"{role.value} {nf_id} is not REGISTERED")
        if not _supports_requirement(
            profile,
            role=role,
            ml_event=ml_event,
            model_interoperability=profile_interoperability,
        ):
            raise HierarchyDiscoveryError(
                f"{role.value} {nf_id} does not advertise the required FL capability"
            )

        targets = _service_targets(profile, nf_id)
        if len(targets) != 1:
            raise HierarchyDiscoveryError(
                f"NRF discovery did not uniquely resolve the Training service for {nf_id}"
            )
        return ResolvedHierarchyNode(nf_instance_id=nf_id, role=role, target=targets[0])

    def _search(
        self,
        internal_api_root: str,
        *,
        query_entry: dict[str, object],
        target_nf_instance_id: str,
    ) -> object:
        params = {
            "target-nf-type": "NWDAF",
            "requester-nf-type": "NWDAF",
            "service-names": "nnwdaf-mlmodeltraining",
            "ml-analytics-info-list": json.dumps(
                [query_entry],
                separators=(",", ":"),
                sort_keys=True,
            ),
        }
        params["target-nf-instance-id"] = target_nf_instance_id
        response = self._client.get(
            internal_api_root + NRF_DISCOVERY_PATH,
            params=params,
        )
        response.raise_for_status()
        return response.json()


def _supports_requirement(
    profile: dict,
    *,
    role: HierarchyNodeRole,
    ml_event: str,
    model_interoperability: str,
) -> bool:
    accepted_capabilities = (
        {"FL_SERVER_AND_CLIENT"}
        if role is HierarchyNodeRole.BRANCH
        else {"FL_CLIENT", "FL_SERVER_AND_CLIENT"}
    )
    for info in _nwdaf_infos(profile):
        entries = info.get("mlAnalyticsList") or []
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            interoperability = entry.get("mlModelInterInfo") or {}
            if (
                ml_event in (entry.get("mlAnalyticsIds") or [])
                and entry.get("flCapabilityType") in accepted_capabilities
                and isinstance(interoperability, dict)
                and model_interoperability in (interoperability.get("vendorList") or [])
            ):
                return True
    return False


def _nwdaf_infos(profile: dict) -> tuple[dict, ...]:
    values: list[dict] = []
    if isinstance(profile.get("nwdafInfo"), dict):
        values.append(profile["nwdafInfo"])
    info_list = profile.get("nwdafInfoList") or {}
    if isinstance(info_list, dict):
        values.extend(value for value in info_list.values() if isinstance(value, dict))
    elif isinstance(info_list, list):
        values.extend(value for value in info_list if isinstance(value, dict))
    return tuple(values)


def _services(profile: dict) -> tuple[tuple[str, dict], ...]:
    values = [
        (str(item.get("serviceInstanceId", "")), item)
        for item in profile.get("nfServices") or []
        if isinstance(item, dict)
    ]
    service_list = profile.get("nfServiceList") or {}
    if isinstance(service_list, dict):
        values.extend(
            (str(item.get("serviceInstanceId") or key), item)
            for key, item in service_list.items()
            if isinstance(item, dict)
        )
    return tuple(values)


def _derive_root(profile: dict, service: dict) -> str:
    scheme = service.get("scheme")
    endpoints = service.get("ipEndPoints") or []
    endpoint = endpoints[0] if endpoints and isinstance(endpoints[0], dict) else {}
    host = (
        service.get("fqdn")
        or profile.get("fqdn")
        or endpoint.get("ipv4Address")
        or endpoint.get("ipv6Address")
    )
    port = endpoint.get("port")
    if scheme not in {"http", "https"} or not host:
        return ""
    host = str(host)
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"{scheme}://{host}{f':{port}' if port else ''}"


def _normalize_api_root(value: str) -> str:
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
        raise HierarchyDiscoveryError("Training service API root must be an HTTP(S) URI")
    return normalized


def _search_result_profiles(result: object) -> tuple[object, ...]:
    profiles = result.get("nfInstances") if isinstance(result, dict) else None
    if not isinstance(profiles, list):
        raise HierarchyDiscoveryError("NRF discovery returned a malformed SearchResult")
    return tuple(profiles)


def _profile_interoperability(value: str) -> str:
    if re.fullmatch(r"[0-9]{6}", value):
        return value
    if value in IMAGE_MODEL_INTEROPERABILITY.values():
        return "001122"
    raise ValueError(
        "model interoperability has no configured NRF VendorId mapping"
    )


def _service_targets(profile: dict, nf_instance_id: str) -> tuple[SelectedTarget, ...]:
    candidates: list[SelectedTarget] = []
    for service_id, service in _services(profile):
        if (
            not service_id
            or service.get("serviceName") != "nnwdaf-mlmodeltraining"
            or service.get("nfServiceStatus") != "REGISTERED"
        ):
            continue
        root = service.get("apiPrefix") or _derive_root(profile, service)
        if not root:
            continue
        try:
            api_root = _normalize_api_root(str(root))
        except HierarchyDiscoveryError:
            continue
        candidates.append(
            SelectedTarget(
                nfInstanceId=nf_instance_id,
                nfServiceInstanceId=service_id,
                serviceName="nnwdaf-mlmodeltraining",
                apiRoot=api_root,
            )
        )
    unique = {
        (item.nf_service_instance_id, item.api_root): item for item in candidates
    }
    return tuple(
        sorted(
            unique.values(),
            key=lambda item: (item.nf_service_instance_id, item.api_root),
        )
    )
