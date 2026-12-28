"""Store the seed models in an ADRF, after which consumers are told of them.

With model_provision.store_seed_models_in_adrf a seed model is offered only as an mLModelAdrf
reference. At startup the containing NWDAF and the ADRF are usually not registered yet, so a
background worker retries until every seed model is stored.
"""

import logging
import threading

from py_mtlf.clients.adrf import AdrfModelClient
from py_mtlf.clients.go import TransportError
from py_mtlf.clients.nrf import DiscoveryError
from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.config import AdrfSettings
from py_mtlf.core.adrf_discovery import AdrfResolver
from py_mtlf.core.adrf_model_store import (
    ensure_model_stored,
    model_store_record,
    store_transaction_id,
)
from py_mtlf.core.model_records import (
    AdrfReference,
    DurableModelState,
    DurableModelStateRepository,
)
from py_mtlf.core.notification_delivery import ProvisionNotificationDispatcher
from py_mtlf.core.seed_catalog import CatalogModel, ModelCatalog

logger = logging.getLogger(__name__)


class SeedModelStorage:
    def __init__(
        self,
        settings: AdrfSettings,
        catalog: ModelCatalog,
        state: DurableModelStateRepository,
        resolver: AdrfResolver,
        nwdaf_context: NwdafContextClient,
        adrf: AdrfModelClient,
        notifications: ProvisionNotificationDispatcher,
    ) -> None:
        self._settings = settings
        self._catalog = catalog
        self._state = state
        self._resolver = resolver
        self._nwdaf_context = nwdaf_context
        self._adrf = adrf
        self._notifications = notifications
        self._closing = threading.Event()
        self._worker: threading.Thread | None = None

    def open(self) -> None:
        self._worker = threading.Thread(target=self._run, name="seed-model-storage")
        self._worker.start()

    def close(self) -> None:
        """Stop the worker; open may not have been reached when startup fails."""
        self._closing.set()
        if self._worker is not None:
            self._worker.join()

    def _run(self) -> None:
        pending = [model for model in self._catalog.snapshot() if model.adrf_reference is None]
        delay = self._settings.retry_initial_backoff_seconds
        while pending and not self._closing.is_set():
            pending = [model for model in pending if not self._try_store(model)]
            if pending:
                self._closing.wait(delay)
                delay = min(delay * 2, self._settings.retry_max_backoff_seconds)

    def _try_store(self, model: CatalogModel) -> bool:
        try:
            self._store(model)
        except (DiscoveryError, TransportError, OSError, RuntimeError, ValueError) as error:
            logger.warning(
                "Seed model is not in an ADRF yet, will retry model_id=%s error=%s",
                model.model_id,
                error,
            )
            return False
        return True

    def _store(self, model: CatalogModel) -> None:
        target = self._resolver.resolve_model()
        if target is None:
            # Ask the NRF again next time instead of keeping its empty answer.
            self._resolver.invalidate()
            raise RuntimeError("no ADRF with ML model storage capability is available")
        owner = self._nwdaf_context.get().nf_instance_id
        location = ensure_model_stored(
            self._adrf,
            target.api_root,
            model_store_record(owner, model.model_id, model.artifact),
        )
        reference = AdrfReference(
            adrfInstanceId=target.nf_instance_id,
            storeTransId=store_transaction_id(location),
            resourceLocation=location,
        )
        self._commit(model, reference)
        self._notifications.reconcile_family(model.family_key)
        logger.info(
            "Seed model stored in ADRF model_id=%s adrf_id=%s store_trans_id=%s",
            model.model_id,
            reference.adrf_instance_id,
            reference.store_trans_id,
        )

    def _commit(self, model: CatalogModel, reference: AdrfReference) -> None:
        """Record the reference in the durable state and in the catalog, as publication does."""
        family_id = model.descriptor.family_id

        def update(state: DurableModelState) -> DurableModelState:
            family = state.families[family_id]
            revisions = tuple(
                item.model_copy(update={"adrf_reference": reference})
                if item.model_unique_id == model.model_id
                else item
                for item in family.revisions
            )
            families = dict(state.families)
            families[family_id] = family.model_copy(update={"revisions": revisions})
            return state.model_copy(update={"families": families})

        self._state.update(update)
        self._catalog.attach_adrf_reference(model.family_key, model.model_id, reference)
