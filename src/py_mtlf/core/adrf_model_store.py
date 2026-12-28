"""The ADRF records of the models a Server offers: its seed models and the published ones.

Nadrf_MLModelManagement: a model is looked up by its unique ID, stored when the ADRF does not
hold it, and the ADRF must confirm what was sent.
"""

from collections.abc import Iterable

from py_mtlf.clients.adrf import AdrfModelClient
from py_mtlf.clients.go import Reply, TransportError
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.wire.adrf import (
    AllowedConsumer,
    MLModelAddress,
    MLModelInfo,
    NadrfMLModelStoreRecord,
)

_STORED = "ML_MODEL_FILE_STORED_IN_ADRF"


class AdrfUnavailableError(RuntimeError):
    """The ADRF could not serve the request now; the same request may succeed later."""


def model_store_record(
    owner_nf_instance_id: str,
    model_unique_id: int,
    artifact: ArtifactMetadata,
    consumers: Iterable[str] = (),
) -> NadrfMLModelStoreRecord:
    """The request that stores one URL-backed model; without consumers, any NF may use it."""
    allowed = [AllowedConsumer(nfInstanceId=consumer) for consumer in sorted(consumers)]
    return NadrfMLModelStoreRecord(
        nfInstanceId=owner_nf_instance_id,
        mlModelInfo=[
            MLModelInfo(
                modelUniqueId=model_unique_id,
                mlFileAddr=MLModelAddress(mLModelUrl=artifact.url),
                mlStorageSize=artifact.size_bytes,
                allowConsumerList=allowed or None,
            )
        ],
    )


def ensure_model_stored(
    adrf: AdrfModelClient, api_root: str, request: NadrfMLModelStoreRecord
) -> str:
    """The location of the ADRF record of request's model, which is stored first if absent.

    A record found under the model's unique ID is reused: it is left by a store whose response
    was lost, or by an earlier run of a Server that has since lost its state.
    """
    record = _find(adrf, api_root, request.ml_model_info[0].model_unique_id)
    if record is None:
        record, location = _store(adrf, api_root, request)
    else:
        location = _location_of(record)
    _check(record, request)
    return location


def store_transaction_id(location: str) -> str:
    transaction_id = location.rstrip("/").rsplit("/", 1)[-1]
    if not transaction_id:
        raise RuntimeError("ADRF store response has no transaction identity")
    return transaction_id


def _find(
    adrf: AdrfModelClient, api_root: str, model_unique_id: int
) -> NadrfMLModelStoreRecord | None:
    try:
        response = adrf.find(api_root, {"model-unique-ids": str(model_unique_id)})
    except TransportError as error:
        raise AdrfUnavailableError("ADRF ML model lookup transport failed") from error
    if response.status_code == 204:
        return None
    if response.status_code != 200:
        raise _failure("lookup", response)
    return NadrfMLModelStoreRecord.model_validate(response.json())


def _store(
    adrf: AdrfModelClient, api_root: str, request: NadrfMLModelStoreRecord
) -> tuple[NadrfMLModelStoreRecord, str]:
    try:
        response = adrf.store(api_root, request)
    except TransportError as error:
        raise AdrfUnavailableError("ADRF ML model store transport failed") from error
    if response.status_code != 201 or not response.location:
        raise _failure("store", response)
    return NadrfMLModelStoreRecord.model_validate(response.json()), response.location


def _failure(operation: str, response: Reply) -> RuntimeError:
    message = f"ADRF ML model {operation} returned status {response.status_code}"
    if response.status_code == 429 or response.status_code >= 500:
        return AdrfUnavailableError(message)
    return RuntimeError(message)


def _location_of(record: NadrfMLModelStoreRecord) -> str:
    """The store resource of a record the ADRF already holds, from its model URL."""
    stored_url = record.ml_model_info[0].model_file_address.model_url or ""
    suffix = "/model"
    if not stored_url.endswith(suffix):
        raise RuntimeError("recovered ADRF record has no derivable store resource identity")
    return stored_url[: -len(suffix)]


def _check(record: NadrfMLModelStoreRecord, request: NadrfMLModelStoreRecord) -> None:
    """ADRF must confirm the same model, owner, size and consumers that were sent."""
    sent = request.ml_model_info[0]
    stored = record.ml_model_info[0]
    result = record.model_store_result
    if (
        result is None
        or result.model_unique_id != sent.model_unique_id
        or result.store_result != _STORED
    ):
        raise RuntimeError("ADRF did not confirm successful ML model storage")
    if record.nf_instance_id != request.nf_instance_id:
        raise RuntimeError("ADRF record owner does not match the storing NWDAF")
    if stored.model_unique_id != sent.model_unique_id:
        raise RuntimeError("ADRF response changed the model identity")
    if stored.model_storage_size != sent.model_storage_size:
        raise RuntimeError("ADRF response changed the model storage size")
    if _consumers(stored) != _consumers(sent):
        raise RuntimeError("ADRF response changed the allowed consumer set")


def _consumers(info: MLModelInfo) -> set[str]:
    return {item.nf_instance_id for item in info.allowed_consumers or [] if item.nf_instance_id}
