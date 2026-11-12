"""ADRF services sent through Go: ML model storage and data retrieval subscriptions."""

from urllib.parse import quote

from py_mtlf.clients.go import GoApi, Reply
from py_mtlf.wire.adrf import NadrfDataRetrievalSubscription, NadrfMLModelStoreRecord
from py_mtlf.wire.internal_api import (
    ADRF_DATA_MANAGEMENT_API,
    ADRF_DATA_RETRIEVAL_SUBSCRIPTIONS_PATH,
    ADRF_MODEL_RECORDS_PATH,
)


def _body(value: NadrfMLModelStoreRecord | NadrfDataRetrievalSubscription) -> dict:
    return value.model_dump(by_alias=True, exclude_none=True, mode="json")


class AdrfModelClient:
    """Nadrf_MLModelManagement store records at the ADRF whose API root is given."""

    def __init__(self, go: GoApi, timeout: float) -> None:
        self._go = go
        self._timeout = timeout

    def store(self, api_root: str, record: NadrfMLModelStoreRecord) -> Reply:
        return self._request("POST", api_root, ADRF_MODEL_RECORDS_PATH, json=_body(record))

    def find(self, api_root: str, query: dict[str, str]) -> Reply:
        return self._request("GET", api_root, ADRF_MODEL_RECORDS_PATH, params=query)

    def replace(self, api_root: str, store_trans_id: str, record: NadrfMLModelStoreRecord) -> Reply:
        return self._request("PUT", api_root, _record_path(store_trans_id), json=_body(record))

    def delete(self, api_root: str, store_trans_id: str) -> Reply:
        return self._request("DELETE", api_root, _record_path(store_trans_id))

    def _request(self, method: str, api_root: str, path: str, **kwargs) -> Reply:
        return self._go.request(
            method, path, timeout=self._timeout, target_api_root=api_root, **kwargs
        )


class AdrfRetrievalClient:
    """Nadrf_DataManagement data retrieval subscriptions."""

    def __init__(self, go: GoApi, timeout: float) -> None:
        self._go = go
        self._timeout = timeout

    def subscribe(self, api_root: str, subscription: NadrfDataRetrievalSubscription) -> Reply:
        return self._go.request(
            "POST",
            ADRF_DATA_RETRIEVAL_SUBSCRIPTIONS_PATH,
            timeout=self._timeout,
            target_api_root=api_root,
            json=_body(subscription),
        )

    def unsubscribe(self, location: str) -> Reply:
        return self._go.request_resource(
            "DELETE", location, ADRF_DATA_MANAGEMENT_API, timeout=self._timeout
        )


def _record_path(store_trans_id: str) -> str:
    return ADRF_MODEL_RECORDS_PATH + "/" + quote(store_trans_id, safe="")
