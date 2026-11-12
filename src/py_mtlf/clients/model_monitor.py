"""Nnwdaf_MLModelMonitor subscriptions at peer NWDAFs, sent through Go."""

from py_mtlf.clients.go import GoApi, Reply
from py_mtlf.wire.internal_api import ML_MODEL_MONITOR_API, ML_MODEL_MONITOR_SUBSCRIPTIONS_PATH
from py_mtlf.wire.ml_model_monitor import MLModelMonitorSubscription


class ModelMonitorClient:
    def __init__(self, go: GoApi, timeout: float) -> None:
        self._go = go
        self._timeout = timeout

    def subscribe(self, api_root: str, subscription: MLModelMonitorSubscription) -> Reply:
        return self._go.request(
            "POST",
            ML_MODEL_MONITOR_SUBSCRIPTIONS_PATH,
            timeout=self._timeout,
            target_api_root=api_root,
            json=subscription.model_dump(by_alias=True, exclude_none=True, mode="json"),
        )

    def unsubscribe(self, location: str) -> Reply:
        return self._go.request_resource(
            "DELETE", location, ML_MODEL_MONITOR_API, timeout=self._timeout
        )
