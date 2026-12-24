"""Resolve an FL node (Client or Branch) from the NRF: its Training service and capabilities.

One query and one profile reading for every participant planner. A planner names the node, its
role and, for a monitored scope, the tracking areas the node must serve.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import urlsplit

from py_mtlf.clients.go import TransportError
from py_mtlf.clients.nrf import DiscoveryError, NrfClient
from py_mtlf.core.accuracy_policy import ScopeReference
from py_mtlf.core.fl_hierarchy import normalize_nf_instance_id
from py_mtlf.core.workloads import IMAGE_MODEL_INTEROPERABILITY
from py_mtlf.wire.private import SelectedTarget


class FLDiscoveryError(RuntimeError):
    pass


class NodeRole(StrEnum):
    BRANCH = "BRANCH"
    LEAF = "LEAF"


@dataclass(frozen=True)
class ResolvedNode:
    nf_instance_id: str
    role: NodeRole
    target: SelectedTarget
    tracking_areas: frozenset[str]  # the keys of the TAIs it serves for the requested training


class NodeResolver:
    def __init__(self, nrf: NrfClient) -> None:
        self._nrf = nrf

    def resolve(
        self,
        *,
        nf_instance_id: str,
        role: NodeRole,
        ml_event: str,
        model_interoperability: str,
        tracking_areas: Sequence[dict] = (),
    ) -> ResolvedNode:
        nf_id = normalize_nf_instance_id(nf_instance_id)
        if not isinstance(role, NodeRole):
            raise ValueError("role must be a NodeRole")
        if not ml_event.strip() or ml_event.strip() != ml_event:
            raise ValueError("ml_event must be a non-empty canonical value")
        if not model_interoperability.strip():
            raise ValueError("model_interoperability must not be blank")
        profile_interoperability = _profile_interoperability(model_interoperability)
        query_entry = _query_entry(role, ml_event, profile_interoperability, tracking_areas)
        try:
            profiles = _search_result_profiles(
                self._search(query_entry=query_entry, target_nf_instance_id=nf_id)
            )
        except (TransportError, DiscoveryError, ValueError) as error:
            raise FLDiscoveryError(
                f"NRF discovery failed for {role.value} {nf_id}"
            ) from error

        exact_profiles = []
        for profile in profiles:
            if not isinstance(profile, dict):
                raise FLDiscoveryError("NRF discovery returned a malformed NF profile")
            if profile.get("nfInstanceId") == nf_id:
                exact_profiles.append(profile)
        if len(exact_profiles) != 1:
            raise FLDiscoveryError(
                f"NRF discovery did not uniquely resolve {role.value} {nf_id}"
            )
        profile = exact_profiles[0]
        if profile.get("nfStatus") != "REGISTERED":
            raise FLDiscoveryError(f"{role.value} {nf_id} is not REGISTERED")
        served = _served_areas(
            profile,
            role=role,
            ml_event=ml_event,
            model_interoperability=profile_interoperability,
        )
        if served is None or not tracking_area_keys(tracking_areas) <= served:
            raise FLDiscoveryError(
                f"{role.value} {nf_id} does not advertise the required FL capability"
            )

        targets = _service_targets(profile, nf_id)
        if len(targets) != 1:
            raise FLDiscoveryError(
                f"NRF discovery did not uniquely resolve the Training service for {nf_id}"
            )
        return ResolvedNode(
            nf_instance_id=nf_id, role=role, target=targets[0], tracking_areas=served
        )

    def branches(
        self,
        *,
        ml_event: str,
        model_interoperability: str,
        tracking_areas: Sequence[dict],
    ) -> dict[str, frozenset[str]]:
        """Every REGISTERED Branch for the event and model format, with the TAI keys it serves.

        The NRF matches a profile that shares one TAI with the query, so the caller judges
        coverage. A profile that serves no TAI is left out.
        """
        interoperability = _profile_interoperability(model_interoperability)
        query_entry = _query_entry(NodeRole.BRANCH, ml_event, interoperability, tracking_areas)
        found: dict[str, frozenset[str]] = {}
        try:
            for profile in _search_result_profiles(self._search(query_entry=query_entry)):
                if not isinstance(profile, dict):
                    raise FLDiscoveryError("NRF discovery returned a malformed NF profile")
                if profile.get("nfStatus") != "REGISTERED":
                    continue
                served = _served_areas(
                    profile,
                    role=NodeRole.BRANCH,
                    ml_event=ml_event,
                    model_interoperability=interoperability,
                )
                if served:
                    found[normalize_nf_instance_id(profile.get("nfInstanceId"))] = served
        except (TransportError, DiscoveryError, ValueError) as error:
            raise FLDiscoveryError("NRF discovery of the Branches failed") from error
        return found

    def _search(
        self,
        *,
        query_entry: dict[str, object],
        target_nf_instance_id: str = "",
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
        if target_nf_instance_id:
            params["target-nf-instance-id"] = target_nf_instance_id
        return self._nrf.search(params)


def _query_entry(
    role: NodeRole,
    ml_event: str,
    model_interoperability: str,
    tracking_areas: Sequence[dict],
) -> dict[str, object]:
    entry: dict[str, object] = {
        "mlAnalyticsIds": [ml_event],
        "flCapabilityType": (
            "FL_SERVER_AND_CLIENT" if role is NodeRole.BRANCH else "FL_CLIENT"
        ),
        "mlModelInterInfo": {"vendorList": [model_interoperability]},
    }
    if tracking_areas:
        entry["trackingAreaList"] = list(tracking_areas)
    return entry


def _served_areas(
    profile: dict,
    *,
    role: NodeRole,
    ml_event: str,
    model_interoperability: str,
) -> frozenset[str] | None:
    """The TAI keys the profile serves for this training; None when it does not support it."""
    accepted_capabilities = (
        {"FL_SERVER_AND_CLIENT"}
        if role is NodeRole.BRANCH
        else {"FL_CLIENT", "FL_SERVER_AND_CLIENT"}
    )
    served: set[str] = set()
    supported = False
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
                supported = True
                served.update(tracking_area_keys(entry.get("trackingAreaList") or ()))
    return frozenset(served) if supported else None


def tracking_area_keys(areas: Sequence[object]) -> set[str]:
    """The "mcc-mnc-tac" keys of the TAIs in a list; incomplete entries are skipped."""
    keys = set()
    for area in areas:
        if not isinstance(area, dict):
            continue
        plmn = area.get("plmnId") or {}
        mcc, mnc, tac = plmn.get("mcc", ""), plmn.get("mnc", ""), area.get("tac", "")
        if mcc and mnc and tac:
            keys.add(f"{mcc}-{mnc}-{tac}")
    return keys


def scope_tracking_areas(scope: ScopeReference) -> list[dict]:
    """The TAIs of a scope's network area (or area of interest) as the NRF query lists them."""
    area = scope.ml_event_filter.get("networkArea") or scope.ml_event_filter.get("aoi") or {}
    tais = area.get("tais") if isinstance(area, dict) else []
    return [dict(item) for item in tais or [] if tracking_area_keys([item])]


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
        raise FLDiscoveryError("Training service API root must be an HTTP(S) URI")
    return normalized


def _search_result_profiles(result: object) -> tuple[object, ...]:
    profiles = result.get("nfInstances") if isinstance(result, dict) else None
    if not isinstance(profiles, list):
        raise FLDiscoveryError("NRF discovery returned a malformed SearchResult")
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
        except FLDiscoveryError:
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
