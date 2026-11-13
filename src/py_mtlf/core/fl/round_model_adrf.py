"""How a round's input model reaches the participants: through an ADRF, or by URL.

An FL Server procedure picks one ModelTransport when it starts (RoundModelTransports.select) and
keeps it. The ADRF transport stores each round's input model in an ADRF and deletes it when the
round ends; the URL transport points the participants at the Server's own artifact endpoint.
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import unquote

from py_mtlf.clients.adrf import AdrfModelClient
from py_mtlf.clients.go import TransportError
from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.core.adrf_discovery import AdrfResolver
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.wire.adrf import (
    AllowedConsumer,
    MLModelAddress,
    MLModelInfo,
    NadrfMLModelStoreRecord,
)
from py_mtlf.wire.ml_model import MLEventNotification, MLModelAdrf
from py_mtlf.wire.ml_model import MLModelAddress as UrlModelAddress

_MAX_SIGNED_INT64 = (1 << 63) - 1

logger = logging.getLogger(__name__)


class RoundModelDistributionError(RuntimeError):
    """The temporary round model could not complete its ADRF lifecycle."""


@dataclass(frozen=True)
class RoundModelRecord:
    ml_correlation_id: str
    round_indicator: int
    model_unique_id: int
    adrf_instance_id: str
    adrf_api_root: str
    store_transaction_id: str
    resource_location: str
    model_url: str
    model_size: int
    allowed_consumer_ids: tuple[str, ...]

    @property
    def wire_reference(self) -> MLModelAdrf:
        return MLModelAdrf(
            adrfId=self.adrf_instance_id,
            storTransId=self.store_transaction_id,
        )


@dataclass(frozen=True)
class RetrievedRoundModel:
    model_unique_id: int
    model_url: str
    model_size: int
    adrf_instance_id: str
    store_transaction_id: str


class ModelTransport(Protocol):
    """Hand one round's input model to the participants, and release it when the round ends."""

    def deliver(
        self,
        *,
        ml_correlation_id: str,
        round_indicator: int,
        ml_event: str,
        artifact: ArtifactMetadata,
        allowed_consumer_ids: Iterable[str],
    ) -> MLEventNotification: ...

    def release(self, ml_correlation_id: str, round_indicator: int) -> None: ...


class UrlModelTransport:
    """The Server serves the round input at its own artifact URL (mLFileAddr)."""

    def deliver(
        self,
        *,
        ml_correlation_id: str,
        round_indicator: int,
        ml_event: str,
        artifact: ArtifactMetadata,
        allowed_consumer_ids: Iterable[str],
    ) -> MLEventNotification:
        del ml_correlation_id, round_indicator, allowed_consumer_ids
        return MLEventNotification(
            event=ml_event, mLFileAddr=UrlModelAddress(mLModelUrl=artifact.url)
        )

    def release(self, ml_correlation_id: str, round_indicator: int) -> None:
        del ml_correlation_id, round_indicator


class AdrfModelTransport:
    """Owns the temporary ADRF records of the round input models of active rounds."""

    def __init__(
        self,
        resolver: AdrfResolver,
        nwdaf_context: NwdafContextClient,
        adrf: AdrfModelClient,
    ) -> None:
        self._resolver = resolver
        self._nwdaf_context = nwdaf_context
        self._adrf = adrf
        self._records: dict[tuple[str, int], RoundModelRecord] = {}

    def deliver(
        self,
        *,
        ml_correlation_id: str,
        round_indicator: int,
        ml_event: str,
        artifact: ArtifactMetadata,
        allowed_consumer_ids: Iterable[str],
    ) -> MLEventNotification:
        """Store the round input in an ADRF and return the reference a PATCH carries."""
        key = _round_key(ml_correlation_id, round_indicator)
        consumers = _consumer_ids(allowed_consumer_ids)
        record = self._exchange(key, secrets.randbelow(_MAX_SIGNED_INT64 + 1), artifact, consumers)
        self._records[key] = record
        logger.info(
            "Stored temporary ADRF round model ml_corre_id=%s round_ind=%s "
            "adrf_id=%s store_trans_id=%s consumers=%s",
            record.ml_correlation_id,
            record.round_indicator,
            record.adrf_instance_id,
            record.store_transaction_id,
            ",".join(record.allowed_consumer_ids),
        )
        return MLEventNotification(
            event=ml_event,
            modelUniqueId=record.model_unique_id,
            mLModelAdrf=record.wire_reference,
        )

    def _exchange(
        self,
        key: tuple[str, int],
        model_unique_id: int,
        artifact: ArtifactMetadata,
        consumers: tuple[str, ...],
    ) -> RoundModelRecord:
        target = self._resolver.resolve_model()
        if target is None:
            raise RoundModelDistributionError(
                "no ADRF with ML model storage capability is available"
            )
        owner = self._nwdaf_context.get().nf_instance_id
        request_record = _request_record(
            owner_nf_instance_id=owner,
            model_unique_id=model_unique_id,
            model_url=artifact.url,
            model_size=artifact.size_bytes,
            consumers=consumers,
        )
        try:
            response = self._adrf.store(target.api_root, request_record)
        except TransportError as error:
            raise RoundModelDistributionError("ADRF round model store transport failed") from error
        if response.status_code != 201:
            raise RoundModelDistributionError(
                f"ADRF round model store returned status {response.status_code}"
            )
        location = response.location
        info = NadrfMLModelStoreRecord.model_validate(response.json()).ml_model_info[0]
        store_transaction_id = unquote(location.rstrip("/").rsplit("/", 1)[-1])
        return RoundModelRecord(
            ml_correlation_id=key[0],
            round_indicator=key[1],
            model_unique_id=model_unique_id,
            adrf_instance_id=target.nf_instance_id,
            adrf_api_root=target.api_root,
            store_transaction_id=store_transaction_id,
            resource_location=location.rstrip("/"),
            model_url=str(info.model_file_address.model_url),
            model_size=info.model_storage_size,
            allowed_consumer_ids=consumers,
        )

    def release(self, ml_correlation_id: str, round_indicator: int) -> None:
        key = _round_key(ml_correlation_id, round_indicator)
        current = self._records.get(key)
        if current is None:
            return
        try:
            response = self._adrf.delete(current.adrf_api_root, current.store_transaction_id)
        except TransportError as error:
            raise RoundModelDistributionError("ADRF round model delete transport failed") from error
        if response.status_code not in {200, 204, 404}:
            raise RoundModelDistributionError(
                f"ADRF round model delete returned status {response.status_code}"
            )
        self._records.pop(key, None)
        logger.info(
            "Deleted temporary ADRF round model ml_corre_id=%s round_ind=%s "
            "adrf_id=%s store_trans_id=%s",
            current.ml_correlation_id,
            current.round_indicator,
            current.adrf_instance_id,
            current.store_transaction_id,
        )

    def retrieve(
        self,
        *,
        reference: MLModelAdrf,
        model_unique_id: int,
        consumer_nf_instance_id: str,
    ) -> RetrievedRoundModel:
        if reference.adrf_id is None or not reference.storage_transaction_id:
            raise RoundModelDistributionError(
                "round model reference requires adrfId and storTransId"
            )
        target = self._resolver.resolve_model(reference.adrf_id)
        if target is None or target.nf_instance_id != reference.adrf_id:
            raise RoundModelDistributionError("referenced ADRF could not be resolved exactly")
        try:
            response = self._adrf.find(
                target.api_root, {"store-trans-id": reference.storage_transaction_id}
            )
        except TransportError as error:
            raise RoundModelDistributionError(
                "ADRF round model retrieval transport failed"
            ) from error
        if response.status_code != 200:
            raise RoundModelDistributionError(
                f"ADRF round model retrieval returned status {response.status_code}"
            )
        info = NadrfMLModelStoreRecord.model_validate(response.json()).ml_model_info[0]
        retrieved = RetrievedRoundModel(
            model_unique_id=model_unique_id,
            model_url=str(info.model_file_address.model_url),
            model_size=info.model_storage_size,
            adrf_instance_id=target.nf_instance_id,
            store_transaction_id=reference.storage_transaction_id,
        )
        logger.info(
            "Retrieved temporary ADRF round model consumer_nf_instance_id=%s "
            "adrf_id=%s store_trans_id=%s model_unique_id=%s",
            consumer_nf_instance_id,
            retrieved.adrf_instance_id,
            retrieved.store_transaction_id,
            retrieved.model_unique_id,
        )
        return retrieved


def _round_key(ml_correlation_id: str, round_indicator: int) -> tuple[str, int]:
    normalized = ml_correlation_id.strip()
    if not normalized:
        raise ValueError("mlCorreId must not be blank")
    if round_indicator < 0:
        raise ValueError("roundInd must be non-negative")
    return normalized, round_indicator


def _consumer_ids(values: Iterable[str]) -> tuple[str, ...]:
    normalized = tuple(sorted({value.strip() for value in values if value.strip()}))
    if not normalized:
        raise ValueError("at least one allowed consumer is required")
    return normalized


def _request_record(
    *,
    owner_nf_instance_id: str,
    model_unique_id: int,
    model_url: str,
    model_size: int,
    consumers: tuple[str, ...],
) -> NadrfMLModelStoreRecord:
    return NadrfMLModelStoreRecord(
        nfInstanceId=owner_nf_instance_id,
        mlModelInfo=[
            MLModelInfo(
                modelUniqueId=model_unique_id,
                mlFileAddr=MLModelAddress(mLModelUrl=model_url),
                mlStorageSize=model_size,
                allowConsumerList=[
                    AllowedConsumer(nfInstanceId=consumer) for consumer in consumers
                ],
            )
        ],
    )


class RoundModelTransports:
    """Picks a procedure's transport once, when the procedure starts (D21)."""

    def __init__(self, resolver: AdrfResolver, adrf: AdrfModelTransport) -> None:
        self._resolver = resolver
        self._adrf = adrf
        self._url = UrlModelTransport()

    def select(self) -> ModelTransport:
        """The ADRF transport when NRF lists an ADRF with ML model storage, else URL.

        A failed NRF query propagates (DiscoveryError, TransportError): the procedure ends
        with a discovery failure instead of guessing.
        """
        return self._adrf if self._resolver.resolve_model() is not None else self._url
