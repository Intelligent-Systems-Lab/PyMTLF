"""Paths and headers of the Go internal API and of this backend's listeners.

The field-level contract is section 9 of the NWDAF backend interaction architecture.
"""

from collections.abc import Mapping

NWDAF_CONTEXT_PATH = "/internal/nwdaf-context"

TARGET_API_ROOT_HEADER = "X-NWDAF-Target-Api-Root"
TARGET_URI_HEADER = "X-NWDAF-Target-Uri"
RESPONSE_SOURCE_HEADER = "X-NWDAF-Response-Source"

ML_MODEL_TRAINING_API = "nnwdaf-mlmodeltraining"
ML_MODEL_PROVISION_API = "nnwdaf-mlmodelprovision"
ML_MODEL_MONITOR_API = "nnwdaf-mlmodelmonitor"
ADRF_MODEL_MANAGEMENT_API = "nadrf-mlmodelmanagement"
ADRF_DATA_MANAGEMENT_API = "nadrf-datamanagement"

NRF_DISCOVERY_PATH = "/nnrf-disc/v1/nf-instances"
ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH = f"/{ML_MODEL_TRAINING_API}/v1/subscriptions"
ML_MODEL_PROVISION_SUBSCRIPTIONS_PATH = f"/{ML_MODEL_PROVISION_API}/v1/subscriptions"
ML_MODEL_MONITOR_SUBSCRIPTIONS_PATH = f"/{ML_MODEL_MONITOR_API}/v1/subscriptions"
ML_MODEL_MONITOR_REGISTRATIONS_PATH = f"/{ML_MODEL_MONITOR_API}/v1/registrations"
ADRF_MODEL_RECORDS_PATH = f"/{ADRF_MODEL_MANAGEMENT_API}/v1/mlmodel-store-records"
ADRF_DATA_RETRIEVAL_SUBSCRIPTIONS_PATH = (
    f"/{ADRF_DATA_MANAGEMENT_API}/v1/data-retrieval-subscriptions"
)
UDM_GROUP_IDENTIFIERS_PATH = "/nudm-sdm/v2/group-data/group-identifiers"

# Callback paths on the internal listener; Go rewrites them and routes back by path.
TRAINING_CALLBACK_PATH = "/callbacks/training"
MONITOR_CALLBACK_PATH = "/callbacks/monitor"

# ADRF sends data retrieval notifications straight to the external listener (contract D22-5).
ADRF_RETRIEVAL_CALLBACK_PATH = "/callbacks/adrf-data-retrieval"


def notification_path(api_name: str) -> str:
    return f"/internal/notifications/{api_name}"


def split_location(location: str, api_name: str) -> tuple[str, str]:
    """Split a peer Location at /{apiName}/ into the target API root and the path."""
    index = location.find(f"/{api_name}/")
    if index <= 0:
        raise ValueError(f"Location does not identify a {api_name} resource: {location}")
    return location[:index], location[index:]


def peer_unreachable(status_code: int, headers: Mapping[str, str]) -> bool:
    """Go answered for a peer it could not reach (502) or that timed out (504)."""
    return status_code in {502, 504} and headers.get(RESPONSE_SOURCE_HEADER) == "GO"


def peer_response_invalid(headers: Mapping[str, str]) -> bool:
    """Go forwarded the peer response unchanged but found it violates the specification."""
    return headers.get(RESPONSE_SOURCE_HEADER) == "PEER_INVALID"
