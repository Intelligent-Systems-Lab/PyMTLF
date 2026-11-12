"""Nnwdaf_MLModelTraining toward peer NWDAFs and its notifications, sent through Go."""

from py_mtlf.clients.go import GoApi, Reply
from py_mtlf.wire.internal_api import ML_MODEL_TRAINING_API, ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH
from py_mtlf.wire.ml_model_training import NwdafMLModelTrainSubscPatch


class ModelTrainingClient:
    def __init__(self, go: GoApi, timeout: float) -> None:
        self._go = go
        self._timeout = timeout

    def subscribe(self, api_root: str, subscription: dict) -> Reply:
        return self._go.request(
            "POST",
            ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH,
            timeout=self._timeout,
            target_api_root=api_root,
            json=subscription,
        )

    def modify(self, location: str, patch: NwdafMLModelTrainSubscPatch) -> Reply:
        return self._go.request_resource(
            "PATCH",
            location,
            ML_MODEL_TRAINING_API,
            timeout=self._timeout,
            headers={"Content-Type": "application/merge-patch+json"},
            content=patch.model_dump_json(by_alias=True, exclude_none=True),
        )

    def unsubscribe(self, location: str) -> Reply:
        return self._go.request_resource(
            "DELETE", location, ML_MODEL_TRAINING_API, timeout=self._timeout
        )

    def notify(self, notification_uri: str, notification: dict) -> Reply:
        return self._go.notify(
            ML_MODEL_TRAINING_API, notification_uri, notification, timeout=self._timeout
        )
