from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from py_mtlf.clients.adrf import AdrfModelClient
from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.config import PublicationSettings
from py_mtlf.core.adrf_discovery import AdrfResolver
from py_mtlf.core.adrf_model_store import (
    AdrfUnavailableError,
    ensure_model_stored,
    model_store_record,
    store_transaction_id,
)
from py_mtlf.core.artifacts import ArtifactMetadata, ArtifactRepository
from py_mtlf.core.fl.artifacts import validate_model_compatibility
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.model_records import (
    AdrfReference,
    CatalogValidationSummary,
    CompletedRevision,
    DurableModelState,
    DurableModelStateRepository,
    ModelCatalogRecord,
    ParticipantSampleCount,
    PendingPublication,
    PublicationState,
    RevisionOrigin,
)
from py_mtlf.core.seed_catalog import CatalogModel, FamilyKey, ModelCatalog
from py_mtlf.core.trainer import TrustedBundleLoader
from py_mtlf.core.validation_evidence import ValidationSummary

logger = logging.getLogger(__name__)


class RecoverablePublicationError(RuntimeError):
    """A publication failure that may succeed without changing its identity."""


@dataclass(frozen=True)
class ValidatedCandidate:
    process_id: str
    family_key: FamilyKey
    base_artifact: ArtifactMetadata
    candidate_artifact: ArtifactMetadata
    participants: tuple[ParticipantSampleCount, ...]
    validation_summaries: tuple[ValidationSummary, ...]
    required_scope_keys: tuple[str, ...]
    gate_would_accept: bool
    gate_rejection_reasons: tuple[str, ...]


class PublicationCoordinator:
    """Durably promotes a validated FL candidate through ADRF before cutover."""

    def __init__(
        self,
        settings: PublicationSettings,
        state: DurableModelStateRepository,
        catalog: ModelCatalog,
        artifacts: ArtifactRepository,
        workspace: FLWorkspace,
        adrf_resolver: AdrfResolver,
        nwdaf_context: NwdafContextClient,
        adrf: AdrfModelClient,
    ) -> None:
        self._settings = settings
        self._state = state
        self._catalog = catalog
        self._artifacts = artifacts
        self._workspace = workspace
        self._adrf_resolver = adrf_resolver
        self._nwdaf_context = nwdaf_context
        self._loader = TrustedBundleLoader()
        self._adrf = adrf
        self._condition = threading.Condition(threading.RLock())
        self._closing = False

    def open(self) -> None:
        self._settings.directory.mkdir(parents=True, exist_ok=True)
        with self._condition:
            self._closing = False

    def stop(self) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()

    def publish(self, candidate: ValidatedCandidate) -> CatalogModel:
        publication = self._reserve(candidate)
        delay = self._settings.retry_interval_seconds
        while True:
            try:
                publication, model = self._advance(publication)
                return model
            except (RecoverablePublicationError, AdrfUnavailableError) as error:
                publication = self._record_retry(publication.publication_id, error)
                logger.warning(
                    "Federated model publication will retry publication_id=%s retry=%s error=%s",
                    publication.publication_id,
                    publication.retry_count,
                    error,
                )
                with self._condition:
                    if self._closing:
                        raise RuntimeError("publication coordinator is shutting down") from error
                    self._condition.wait(timeout=delay)
                delay = min(delay * 2, self._settings.retry_max_interval_seconds)
            except Exception as error:
                self._mark_terminal(publication.publication_id, error)
                raise

    def mark_scope_adopted(
        self,
        family_key: FamilyKey,
        model_id: int,
        scope_key: str,
    ) -> bool:
        family_id = family_key
        completed = False
        matched = False

        def update(state: DurableModelState) -> DurableModelState:
            nonlocal completed, matched
            publications = []
            for item in state.pending_publications:
                if (
                    item.family_id != family_id
                    or item.reserved_model_id != model_id
                    or item.state
                    not in {PublicationState.CATALOG_COMMITTED, PublicationState.CUTOVER_PENDING}
                    or scope_key not in item.required_cutover_scopes
                ):
                    publications.append(item)
                    continue
                adopted = tuple(sorted(set(item.adopted_cutover_scopes) | {scope_key}))
                matched = True
                completed = set(adopted) == set(item.required_cutover_scopes)
                publications.append(
                    item.model_copy(
                        update={
                            "adopted_cutover_scopes": adopted,
                            "state": (
                                PublicationState.COMPLETE
                                if completed
                                else PublicationState.CUTOVER_PENDING
                            ),
                            "updated_at": datetime.now(UTC),
                        }
                    )
                )
            return state.model_copy(update={"pending_publications": tuple(publications)})

        self._state.update(update)
        if matched:
            logger.info(
                "Federated model scope adopted model_id=%s scope=%s complete=%s",
                model_id,
                scope_key,
                completed,
            )
        return completed

    def _reserve(self, candidate: ValidatedCandidate) -> PendingPublication:
        current = self._catalog.current(candidate.family_key)
        if current is None or current.artifact.key != candidate.base_artifact.key:
            raise RuntimeError("catalog base changed before final publication")
        existing = next(
            (
                item
                for item in self._state.snapshot().pending_publications
                if item.ml_corre_id == candidate.process_id
            ),
            None,
        )
        if existing is not None:
            return existing
        now = datetime.now(UTC)
        created: PendingPublication | None = None

        def update(state: DurableModelState) -> DurableModelState:
            nonlocal created
            family = state.families.get(candidate.family_key)
            if family is None or family.latest_model_id != current.model_id:
                raise RuntimeError("durable catalog base changed before version reservation")
            model_id = max(
                int(now.timestamp() * 1000),
                state.last_allocated_model_id + 1,
                family.next_model_id,
            )
            created = PendingPublication(
                publicationId=str(uuid4()),
                state=PublicationState.RESERVED,
                mlCorreId=candidate.process_id,
                reservedModelId=model_id,
                previousModelId=current.model_id,
                familyId=candidate.family_key,
                expectedGeneration=current.generation,
                expectedArtifactDigest=current.artifact.key,
                participantsAndSampleCounts=candidate.participants,
                validationSummary=CatalogValidationSummary(
                    globalGateAccepted=True,
                    gateWouldAccept=candidate.gate_would_accept,
                    gateRejectionReasons=candidate.gate_rejection_reasons,
                ),
                validationEvidence=candidate.validation_summaries,
                candidatePath=str(candidate.candidate_artifact.path),
                candidateDigest=candidate.candidate_artifact.key,
                requiredCutoverScopes=candidate.required_scope_keys,
                updatedAt=now,
            )
            updated_family = family.model_copy(update={"next_model_id": model_id + 1})
            families = dict(state.families)
            families[candidate.family_key] = updated_family
            return state.model_copy(
                update={
                    "families": families,
                    "last_allocated_model_id": model_id,
                    "pending_publications": (*state.pending_publications, created),
                }
            )

        self._state.update(update)
        if created is None:
            raise RuntimeError("model ID reservation produced no publication")
        self._catalog.restore_reserved_version(candidate.family_key, created.reserved_model_id)
        return created

    def _build_final_bundle(self, publication: PendingPublication) -> PendingPublication:
        base = self._catalog.current(self._catalog.family_key_for_id(publication.family_id))
        if base is None or base.model_id != publication.previous_model_id:
            raise RuntimeError("publication base model is no longer current")
        base_bundle = self._loader.load(base.artifact)
        candidate_metadata = ArtifactMetadata(
            key=publication.candidate_digest,
            size_bytes=Path(publication.candidate_path).stat().st_size,
            path=Path(publication.candidate_path),
            url="",
        )
        candidate_bundle = self._loader.load(candidate_metadata)
        validate_model_compatibility(base_bundle, candidate_bundle)
        created_at = datetime.now(UTC)
        final = self._workspace.publish(
            process_id=publication.ml_corre_id,
            participant_id="fl-server",
            round_indicator=0,
            role="FINAL_MODEL",
            base=candidate_bundle,
            model=candidate_bundle.model,
            metadata={
                "artifact_role": "FINAL_MODEL",
                "model_identity": {"model_unique_id": publication.reserved_model_id},
                "model_generation": publication.expected_generation + 1,
                "created_at": created_at.isoformat(),
                "fl_metadata": {
                    "ml_corre_id": publication.ml_corre_id,
                    "previous_model_unique_id": publication.previous_model_id,
                    "participants": [
                        {
                            "participant_nf_instance_id": item.participant_nf_instance_id,
                            "training_sample_count": item.sample_count,
                        }
                        for item in publication.participants_and_sample_counts
                    ],
                    "validation_summary": [
                        item.model_dump(mode="json") for item in publication.validation_evidence
                    ],
                    "global_gate_accepted": True,
                    "created_at": created_at.isoformat(),
                },
            },
        )
        artifact = self._artifacts.publish(final.path)
        return self._replace_publication(
            publication.model_copy(
                update={
                    "state": PublicationState.FINAL_BUNDLE_READY,
                    "final_bundle_path": str(artifact.path),
                    "final_bundle_digest": artifact.key,
                    "updated_at": datetime.now(UTC),
                }
            )
        )

    def _store_in_adrf(self, publication: PendingPublication) -> PendingPublication:
        target_api_root, target_instance_id = self._adrf_target(publication)
        try:
            context = self._nwdaf_context.get()
        except RuntimeError as error:
            raise RecoverablePublicationError("containing NWDAF context is unavailable") from error
        artifact = self._artifacts.metadata(publication.final_bundle_digest or "")
        request_record = model_store_record(
            context.nf_instance_id,
            publication.reserved_model_id,
            artifact,
            _allowed_consumer_ids(publication, context.nf_instance_id),
        )
        if publication.state is PublicationState.FINAL_BUNDLE_READY:
            publication = self._replace_publication(
                publication.model_copy(
                    update={
                        "state": PublicationState.STORE_IN_FLIGHT,
                        "selected_adrf_target": target_api_root,
                        "selected_adrf_instance_id": target_instance_id,
                        "updated_at": datetime.now(UTC),
                    }
                )
            )

        resource_location = ensure_model_stored(self._adrf, target_api_root, request_record)
        store_trans_id = store_transaction_id(resource_location)
        return self._replace_publication(
            publication.model_copy(
                update={
                    "state": PublicationState.STORE_ACCEPTED,
                    "store_trans_id": store_trans_id,
                    "resource_location": resource_location,
                    "updated_at": datetime.now(UTC),
                }
            )
        )

    def _adrf_target(self, publication: PendingPublication) -> tuple[str, str]:
        """The ADRF api root and instance id: resolved for a new store, kept once in flight."""
        if publication.state is PublicationState.FINAL_BUNDLE_READY:
            target = self._adrf_resolver.resolve_model()
            if target is None:
                raise RecoverablePublicationError(
                    "no ADRF with ML model storage capability is available"
                )
            return target.api_root, target.nf_instance_id
        target_api_root = publication.selected_adrf_target or ""
        target_instance_id = publication.selected_adrf_instance_id or ""
        if not target_api_root or not target_instance_id:
            raise RuntimeError("in-flight publication lost its selected ADRF identity")
        return target_api_root, target_instance_id

    def _commit_catalog(self, publication: PendingPublication) -> PendingPublication:
        if not publication.store_trans_id or not publication.resource_location:
            raise RuntimeError("ADRF acceptance record is incomplete")
        family_key = self._catalog.family_key_for_id(publication.family_id)
        current = self._catalog.current(family_key)
        if (
            current is None
            or current.model_id != publication.previous_model_id
            or current.generation != publication.expected_generation
            or current.artifact.key != publication.expected_artifact_digest
        ):
            raise RuntimeError("catalog base changed before durable publication commit")
        artifact = self._artifacts.metadata(publication.final_bundle_digest or "")
        reference = AdrfReference(
            adrfInstanceId=publication.selected_adrf_instance_id,
            storeTransId=publication.store_trans_id,
            resourceLocation=publication.resource_location,
        )
        revision = CompletedRevision(
            modelUniqueId=publication.reserved_model_id,
            previousModelUniqueId=publication.previous_model_id,
            origin=RevisionOrigin.FEDERATED,
            artifactKey=artifact.key,
            artifactDigest=artifact.key,
            createdAt=datetime.now(UTC),
            generation=publication.expected_generation + 1,
            mlCorreId=publication.ml_corre_id,
            participants=publication.participants_and_sample_counts,
            validationSummary=publication.validation_summary,
            adrfReference=reference,
        )

        def update(state: DurableModelState) -> DurableModelState:
            family = state.families[publication.family_id]
            latest = next(
                item for item in family.revisions if item.model_unique_id == family.latest_model_id
            )
            if (
                family.latest_model_id != publication.previous_model_id
                or latest.generation != publication.expected_generation
                or latest.artifact_digest != publication.expected_artifact_digest
            ):
                raise RuntimeError("durable catalog base changed before publication commit")
            updated_family = ModelCatalogRecord(
                latestModelId=publication.reserved_model_id,
                nextModelId=max(family.next_model_id, publication.reserved_model_id + 1),
                revisions=(*family.revisions, revision),
            )
            families = dict(state.families)
            families[publication.family_id] = updated_family
            publications = tuple(
                item.model_copy(
                    update={
                        "state": PublicationState.CATALOG_COMMITTED,
                        "updated_at": datetime.now(UTC),
                    }
                )
                if item.publication_id == publication.publication_id
                else item
                for item in state.pending_publications
            )
            return state.model_copy(
                update={"families": families, "pending_publications": publications}
            )

        state = self._state.update(update)
        committed = next(
            item
            for item in state.pending_publications
            if item.publication_id == publication.publication_id
        )
        self._catalog.promote(
            family_key,
            expected_generation=publication.expected_generation,
            expected_artifact_key=publication.expected_artifact_digest or "",
            version_key=self._catalog.version_key_for_id(publication.reserved_model_id),
            artifact=artifact,
            adrf_reference=reference,
        )
        return committed

    def _replace_publication(self, publication: PendingPublication) -> PendingPublication:
        def update(state: DurableModelState) -> DurableModelState:
            publications = tuple(
                publication if item.publication_id == publication.publication_id else item
                for item in state.pending_publications
            )
            if publications == state.pending_publications:
                raise RuntimeError("publication journal entry is missing")
            return state.model_copy(update={"pending_publications": publications})

        state = self._state.update(update)
        return next(
            item
            for item in state.pending_publications
            if item.publication_id == publication.publication_id
        )

    def _advance(
        self,
        publication: PendingPublication,
    ) -> tuple[PendingPublication, CatalogModel]:
        if publication.state is PublicationState.RESERVED:
            publication = self._build_final_bundle(publication)
        if publication.state in {
            PublicationState.FINAL_BUNDLE_READY,
            PublicationState.STORE_IN_FLIGHT,
        }:
            publication = self._store_in_adrf(publication)
        if publication.state is PublicationState.STORE_ACCEPTED:
            publication = self._commit_catalog(publication)
        family_key = self._catalog.family_key_for_id(publication.family_id)
        model = self._catalog.current(family_key)
        if model is None or model.model_id != publication.reserved_model_id:
            raise RuntimeError("durable publication did not become the current catalog model")
        if publication.state is PublicationState.CATALOG_COMMITTED:
            publication = self._replace_publication(
                publication.model_copy(
                    update={
                        "state": (
                            PublicationState.CUTOVER_PENDING
                            if publication.required_cutover_scopes
                            else PublicationState.COMPLETE
                        ),
                        "updated_at": datetime.now(UTC),
                    }
                )
            )
        logger.info(
            "Federated model published publication_id=%s model_id=%s state=%s required_scopes=%s",
            publication.publication_id,
            publication.reserved_model_id,
            publication.state,
            len(publication.required_cutover_scopes),
        )
        return publication, model

    def _record_retry(
        self,
        publication_id: str,
        error: Exception,
    ) -> PendingPublication:
        updated: PendingPublication | None = None

        def update(state: DurableModelState) -> DurableModelState:
            nonlocal updated
            publications = []
            for item in state.pending_publications:
                if item.publication_id != publication_id:
                    publications.append(item)
                    continue
                updated = item.model_copy(
                    update={
                        "retry_count": item.retry_count + 1,
                        "last_error": str(error),
                        "updated_at": datetime.now(UTC),
                    }
                )
                publications.append(updated)
            return state.model_copy(update={"pending_publications": tuple(publications)})

        self._state.update(update)
        if updated is None:
            raise RuntimeError("publication journal entry is missing")
        return updated

    def _mark_terminal(self, publication_id: str, error: Exception) -> None:
        def update(state: DurableModelState) -> DurableModelState:
            publications = []
            tombstones = set(state.tombstoned_model_ids)
            for item in state.pending_publications:
                if item.publication_id != publication_id:
                    publications.append(item)
                    continue
                if item.state in {
                    PublicationState.CATALOG_COMMITTED,
                    PublicationState.CUTOVER_PENDING,
                    PublicationState.COMPLETE,
                }:
                    publications.append(item)
                    continue
                publications.append(
                    item.model_copy(
                        update={
                            "state": PublicationState.FAILED_TERMINAL,
                            "last_error": str(error),
                            "updated_at": datetime.now(UTC),
                        }
                    )
                )
                tombstones.add(item.reserved_model_id)
            return state.model_copy(
                update={
                    "pending_publications": tuple(publications),
                    "tombstoned_model_ids": tuple(sorted(tombstones)),
                }
            )

        self._state.update(update)


def _allowed_consumer_ids(publication: PendingPublication, owner_instance_id: str) -> set[str]:
    """Who may fetch the final model: the owner and the participants."""
    return {
        owner_instance_id,
        *(item.participant_nf_instance_id for item in publication.participants_and_sample_counts),
    }
