import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from py_mtlf.clients.go import Reply, TransportError
from py_mtlf.clients.model_provision import ModelProvisionClient
from py_mtlf.clients.retry import Backoff, RetryAbandoned, retry_unavailable
from py_mtlf.config import NotificationSettings
from py_mtlf.core.provision_store import ProvisionResource, ProvisionResourceStore
from py_mtlf.core.seed_catalog import FamilyKey, ModelCatalog, ModelVersionKey
from py_mtlf.wire.features import MODEL_PROVISION_EXT_FEATURE, includes_feature
from py_mtlf.wire.ml_model import MLModelProvisionNotification

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeliveryVersion:
    resource_revision: int
    models: tuple[tuple[FamilyKey, ModelVersionKey, int, str], ...]


@dataclass(frozen=True)
class DesiredDelivery:
    resource: ProvisionResource
    version: DeliveryVersion


class ProvisionNotificationDispatcher:
    def __init__(
        self,
        settings: NotificationSettings,
        store: ProvisionResourceStore,
        catalog: ModelCatalog,
        provision: ModelProvisionClient,
        on_delivered: Callable[[tuple[FamilyKey, ...]], None] | None = None,
    ) -> None:
        self._attempts = settings.max_attempts
        self._backoff = Backoff(settings.initial_backoff_seconds, settings.max_backoff_seconds)
        self._provision = provision
        self._store = store
        self._catalog = catalog
        self._on_delivered = on_delivered or (lambda _model_keys: None)
        self._condition = threading.Condition(threading.RLock())
        self._executor: ThreadPoolExecutor | None = None
        self._desired: dict[str, DesiredDelivery] = {}
        self._delivered: dict[str, DeliveryVersion] = {}
        self._active: set[str] = set()
        self._closed = threading.Event()
        self._closed.set()

    def open(self) -> None:
        with self._condition:
            if self._executor is not None:
                return
            self._closed.clear()
            self._executor = ThreadPoolExecutor(
                max_workers=2,
                thread_name_prefix="model-provision-notify",
            )

    def enqueue(self, resource: ProvisionResource) -> None:
        if not includes_feature(
            resource.representation.supported_features,
            MODEL_PROVISION_EXT_FEATURE,
        ):
            return
        models = []
        for key in resource.family_keys:
            current = self._catalog.current(key) if key is not None else None
            if key is not None and current is not None:
                models.append((key, current.version_key, current.generation, current.artifact.key))
        if not models:
            return
        desired = DesiredDelivery(
            resource=resource,
            version=DeliveryVersion(
                resource_revision=resource.revision,
                models=tuple(sorted(set(models))),
            ),
        )
        with self._condition:
            if self._closed.is_set() or self._executor is None:
                return
            if self._delivered.get(resource.subscription_id) == desired.version:
                return
            self._desired[resource.subscription_id] = desired
            if resource.subscription_id not in self._active:
                self._active.add(resource.subscription_id)
                self._executor.submit(self._deliver_loop, resource.subscription_id)
            self._condition.notify_all()

    def reconcile_family(self, family_key: FamilyKey) -> int:
        resources = self._store.resources_for_family(family_key)
        for resource in resources:
            self.enqueue(resource)
        return len(resources)

    def cancel(self, subscription_id: str) -> None:
        with self._condition:
            self._desired.pop(subscription_id, None)
            self._delivered.pop(subscription_id, None)
            self._condition.notify_all()

    def shutdown(self) -> None:
        with self._condition:
            self._closed.set()
            self._condition.notify_all()
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        with self._condition:
            self._active.clear()

    def _deliver_loop(self, subscription_id: str) -> None:
        try:
            while self._deliver_latest(subscription_id):
                pass
        finally:
            with self._condition:
                self._active.discard(subscription_id)
                if (
                    not self._closed.is_set()
                    and subscription_id in self._desired
                    and self._executor is not None
                ):
                    self._active.add(subscription_id)
                    self._executor.submit(self._deliver_loop, subscription_id)

    def _deliver_latest(self, subscription_id: str) -> bool:
        """Deliver the desired version once; True when a newer one arrived meanwhile."""
        sent: DesiredDelivery | None = None

        def send() -> Reply:
            nonlocal sent
            with self._condition:
                sent = self._desired.get(subscription_id)
            if (
                self._closed.is_set()
                or sent is None
                or not self._store.is_current(subscription_id, sent.resource.revision)
            ):
                raise RetryAbandoned
            payload = self._payload(sent.resource)
            if not payload:
                raise RetryAbandoned
            return self._provision.notify(
                str(sent.resource.representation.notification_uri), payload
            )

        try:
            response = retry_unavailable(
                send, attempts=self._attempts, backoff=self._backoff, stop=self._closed
            )
        except RetryAbandoned:
            self._discard(subscription_id, sent)
            return False
        except TransportError as error:
            logger.warning(
                "Model Provision notification transport failure subscription_id=%s error=%s",
                subscription_id,
                type(error.__cause__).__name__,
            )
            self._discard(subscription_id, sent)
            return False
        if response.status_code != 204:
            logger.warning(
                "Model Provision notification rejected subscription_id=%s status=%s",
                subscription_id,
                response.status_code,
            )
            self._discard(subscription_id, sent)
            return False
        assert sent is not None
        with self._condition:
            if self._desired.get(subscription_id) != sent:
                return True
            self._delivered[subscription_id] = sent.version
            self._desired.pop(subscription_id, None)
        self._on_delivered(tuple(sorted({key for key, *_ in sent.version.models})))
        return False

    def _discard(self, subscription_id: str, sent: DesiredDelivery | None) -> None:
        with self._condition:
            if sent is not None and self._desired.get(subscription_id) == sent:
                self._desired.pop(subscription_id, None)

    def _payload(self, resource: ProvisionResource) -> list[dict]:
        notifications = self._catalog.notifications(
            resource.family_keys,
            resource.representation.notification_correlation_id,
        )
        if not notifications:
            return []
        return [
            MLModelProvisionNotification(
                eventNotifs=notifications,
                subscriptionId=resource.subscription_id,
            ).model_dump(by_alias=True, exclude_none=True, mode="json")
        ]
