"""Nnwdaf_MLModelProvision notifications to subscribed consumers, sent through Go."""

from py_mtlf.clients.go import GoApi, Reply
from py_mtlf.wire.internal_api import ML_MODEL_PROVISION_API


class ModelProvisionClient:
    def __init__(self, go: GoApi, timeout: float) -> None:
        self._go = go
        self._timeout = timeout

    def notify(self, notification_uri: str, notifications: list[dict]) -> Reply:
        return self._go.notify(
            ML_MODEL_PROVISION_API, notification_uri, notifications, timeout=self._timeout
        )
