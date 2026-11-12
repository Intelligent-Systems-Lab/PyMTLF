import json
import tarfile
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from adrf_fake import search_result
from conftest import training_scope_descriptor
from fl_client_world import SEEDS
from nwdaf_context import context_client, go_api

from py_mtlf.clients.adrf import AdrfModelClient
from py_mtlf.clients.artifacts import ArtifactDownloader
from py_mtlf.clients.nrf import NrfClient
from py_mtlf.config import (
    AdrfSettings,
    ArtifactSettings,
    FederatedLearningSettings,
    ModelProvisionSettings,
    PublicationSettings,
    SeedModelSettings,
)
from py_mtlf.core.adrf_discovery import AdrfResolver
from py_mtlf.core.artifacts import ArtifactRepository
from py_mtlf.core.fl.publication import PublicationCoordinator, ValidatedCandidate
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.model_records import (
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
from py_mtlf.core.seed_catalog import ModelCatalog
from py_mtlf.core.seed_import import build_seed_bundle
from py_mtlf.core.validation_evidence import (
    HierarchyBranchValidation,
    HierarchyValidation,
    ValidationSummary,
    WapeComponents,
)
from py_mtlf.wire.internal_api import (
    ADRF_MODEL_RECORDS_PATH,
    NRF_DISCOVERY_PATH,
    TARGET_API_ROOT_HEADER,
)

NWDAF_ID = "11111111-1111-4111-8111-111111111111"
ADRF_ID = "22222222-2222-4222-8222-222222222222"
CLIENT_ID = "33333333-3333-4333-8333-333333333333"
LEAF_ID = "44444444-4444-4444-8444-444444444444"
DIGEST = "a" * 64


def pending_publication() -> PendingPublication:
    start = datetime(2026, 7, 31, tzinfo=UTC)
    return PendingPublication(
        publicationId="publication-a",
        state=PublicationState.FINAL_BUNDLE_READY,
        mlCorreId="process-a",
        reservedModelId=202607310001,
        previousModelId=1,
        familyId="ue-communication-default",
        expectedGeneration=1,
        expectedArtifactDigest="b" * 64,
        participantsAndSampleCounts=[
            ParticipantSampleCount(
                participantNfInstanceId=CLIENT_ID,
                sampleCount=100,
            )
        ],
        validationSummary=CatalogValidationSummary(globalGateAccepted=True),
        validationEvidence=[
            ValidationSummary(
                participant_nf_instance_id=CLIENT_ID,
                training_scope=training_scope_descriptor(),
                evaluation_sample_count=20,
                start_time=start,
                end_time=start + timedelta(minutes=1),
                base=WapeComponents(
                    absolute_error_sum=10,
                    absolute_actual_sum=100,
                ),
                candidate=WapeComponents(
                    absolute_error_sum=5,
                    absolute_actual_sum=100,
                ),
            )
        ],
        candidatePath="/tmp/candidate.tar.gz",
        candidateDigest="f" * 64,
        finalBundlePath="/tmp/final.tar.gz",
        finalBundleDigest=DIGEST,
        requiredCutoverScopes=["scope-a"],
        updatedAt=start,
    )


FAMILY = "ue-communication-default"
ADRF_ROOT = "http://adrf.example"
RECORDS = f"{ADRF_ROOT}/nadrf-mlmodelmanagement/v1/mlmodel-store-records"
PYMTLF_URL = "http://py-mtlf.example"


class PublicationRig:
    """A real PublicationCoordinator over a real catalog, repository and workspace.

    Only the Go behind the HTTP boundary is replaced: it answers NRF discovery of the ADRF and
    the ADRF's ML model store, and keeps the records it stored.
    """

    def __init__(self, tmp_path, *, lose_first_store_response: bool = False) -> None:
        self.requests: list[httpx.Request] = []
        self.record: dict | None = None
        self.lose_first_store_response = lose_first_store_response
        self.repository = ArtifactRepository(tmp_path / "artifacts", ArtifactSettings(), PYMTLF_URL)
        self.repository.open()
        self.base = self._seed(tmp_path / "base.tar.gz", model_id=1)
        self.candidate = self._seed(tmp_path / "candidate.tar.gz", model_id=2)
        self.catalog = ModelCatalog(
            ModelProvisionSettings(
                seed_models=(
                    SeedModelSettings(
                        family_id=FAMILY,
                        model_id=1,
                        artifact_key=self.base.key,
                        event="UE_COMMUNICATION",
                        model_interoperability="001122",
                    ),
                )
            ),
            self.repository,
        )
        self.catalog.open()
        self.state = DurableModelStateRepository(tmp_path / "state")
        self.state.open(self._initial_state())
        self.catalog.restore(self.state.snapshot())
        go = go_api(self.handle)
        self.workspace = FLWorkspace(
            FederatedLearningSettings(workspace_root=tmp_path / "workspace"),
            ArtifactSettings(),
            PYMTLF_URL,
            ArtifactDownloader(
                httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404))), 30
            ),
        )
        self.workspace.open()
        self.publication = PublicationCoordinator(
            PublicationSettings(directory=tmp_path / "publications", retry_interval_seconds=0.01),
            self.state,
            self.catalog,
            self.repository,
            self.workspace,
            AdrfResolver(AdrfSettings(), NrfClient(go, 30)),
            context_client(nf_instance_id=NWDAF_ID, api_root="http://nwdaf-c.example"),
            AdrfModelClient(go, 30),
        )
        self.publication.open()

    def _seed(self, path, *, model_id: int):
        build_seed_bundle(
            SEEDS / "initial",
            path,
            model_id=model_id,
            event="UE_COMMUNICATION",
            model_interoperability="001122",
        )
        return self.repository.publish(path)

    def _initial_state(self) -> DurableModelState:
        return DurableModelState(
            lastAllocatedModelId=1,
            families={
                FAMILY: ModelCatalogRecord(
                    latestModelId=1,
                    nextModelId=2,
                    revisions=(
                        CompletedRevision(
                            modelUniqueId=1,
                            origin=RevisionOrigin.SEED,
                            artifactKey=self.base.key,
                            artifactDigest=self.base.key,
                            createdAt=datetime(2026, 7, 1, tzinfo=UTC),
                        ),
                    ),
                )
            },
        )

    def validated_candidate(self, hierarchy: HierarchyValidation | None = None):
        return ValidatedCandidate(
            process_id="process-a",
            family_key=FAMILY,
            base_artifact=self.base,
            candidate_artifact=self.candidate,
            participants=(
                ParticipantSampleCount(participantNfInstanceId=CLIENT_ID, sampleCount=100),
            ),
            validation_summaries=pending_publication().validation_evidence,
            required_scope_keys=("scope-a",),
            gate_would_accept=True,
            gate_rejection_reasons=(),
            hierarchy_validation=hierarchy,
        )

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == NRF_DISCOVERY_PATH:
            return httpx.Response(
                200, json=search_result(request.url.params["service-names"], ADRF_ROOT)
            )
        assert request.url.path == ADRF_MODEL_RECORDS_PATH
        if request.method == "GET":
            if self.record is None:
                return httpx.Response(204)
            return httpx.Response(200, json=self.record)
        record = json.loads(request.content)
        info = record["mlModelInfo"][0]
        info["mlFileAddr"] = {"mLModelUrl": f"{RECORDS}/store-a/model"}
        record["modelStoreResult"] = {
            "modelUniqueId": info["modelUniqueId"],
            "storeResult": "ML_MODEL_FILE_STORED_IN_ADRF",
        }
        self.record = record
        if self.lose_first_store_response:
            self.lose_first_store_response = False
            return httpx.Response(503)
        return httpx.Response(201, headers={"Location": f"{RECORDS}/store-a"}, json=record)

    def methods(self) -> list[str]:
        return [r.method for r in self.requests if r.url.path == ADRF_MODEL_RECORDS_PATH]

    def close(self) -> None:
        self.publication.stop()


@pytest.fixture
def rig(tmp_path):
    value = PublicationRig(tmp_path)
    yield value
    value.close()


def hierarchy_validation() -> HierarchyValidation:
    return HierarchyValidation(
        plan_id="55555555-5555-4555-8555-555555555555",
        branches=(
            HierarchyBranchValidation(
                branch_nf_instance_id=CLIENT_ID,
                subordinate_validation_summaries=(
                    pending_publication()
                    .validation_evidence[0]
                    .model_copy(update={"participant_nf_instance_id": LEAF_ID}),
                ),
            ),
        ),
    )


def final_fl_metadata(model) -> dict:
    with tarfile.open(model.artifact.path, "r:gz") as archive:
        return json.load(archive.extractfile("config.json"))["fl_metadata"]


@pytest.mark.parametrize("hierarchical", [False, True], ids=("flat", "hierarchical"))
def test_publish_stores_the_final_model_in_adrf_through_go_and_commits_it(rig, hierarchical):
    hierarchy = hierarchy_validation() if hierarchical else None
    expected_consumers = [NWDAF_ID, CLIENT_ID] + ([LEAF_ID] if hierarchical else [])

    model = rig.publication.publish(rig.validated_candidate(hierarchy))

    find, store = [r for r in rig.requests if r.url.path == ADRF_MODEL_RECORDS_PATH]
    assert find.url.params["model-unique-ids"] == str(model.model_id)
    assert store.headers[TARGET_API_ROOT_HEADER] == ADRF_ROOT
    stored = json.loads(store.content)["mlModelInfo"][0]
    assert stored["modelUniqueId"] == model.model_id
    assert stored["allowConsumerList"] == [{"nfInstanceId": i} for i in expected_consumers]
    assert rig.catalog.current(FAMILY) == model
    assert model.model_id > 1
    assert model.adrf_reference.adrf_instance_id == ADRF_ID
    assert model.adrf_reference.store_trans_id == "store-a"
    (pending,) = rig.state.snapshot().pending_publications
    assert pending.state is PublicationState.CUTOVER_PENDING
    metadata = final_fl_metadata(model)
    if hierarchical:
        assert metadata["hierarchy_validation"] == hierarchy.model_dump(mode="json")
    else:
        assert "hierarchy_validation" not in metadata


def test_publish_after_a_lost_store_response_finds_the_record_instead_of_reposting(tmp_path):
    rig = PublicationRig(tmp_path, lose_first_store_response=True)
    try:
        model = rig.publication.publish(rig.validated_candidate())
    finally:
        rig.close()

    assert rig.methods() == ["GET", "POST", "GET"]
    assert rig.catalog.current(FAMILY) == model
    assert model.adrf_reference.store_trans_id == "store-a"
    (pending,) = rig.state.snapshot().pending_publications
    assert pending.state is PublicationState.CUTOVER_PENDING


def test_opening_does_not_resume_an_unfinished_publication(rig):
    unfinished = pending_publication().model_copy(
        update={
            "state": PublicationState.STORE_IN_FLIGHT,
            "selected_adrf_target": ADRF_ROOT,
            "selected_adrf_instance_id": ADRF_ID,
        }
    )
    rig.state.update(
        lambda state: state.model_copy(
            update={
                "pending_publications": (unfinished,),
                "last_allocated_model_id": unfinished.reserved_model_id,
            }
        )
    )
    before = rig.state.snapshot()

    rig.publication.open()

    assert rig.state.snapshot() == before
    assert rig.requests == []
