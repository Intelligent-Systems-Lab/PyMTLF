import logging
import os
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from py_mtlf.api import (
    adrf,
    artifacts,
    federated_learning,
    health,
    ml_model_monitor,
    ml_model_provision,
    ml_model_training,
)
from py_mtlf.api.problems import problem_response, validation_error_invalid_params
from py_mtlf.clients.adrf import AdrfModelClient, AdrfRetrievalClient
from py_mtlf.clients.artifacts import AdrfRecordFetcher, ArtifactDownloader
from py_mtlf.clients.go import GoApi, http_client
from py_mtlf.clients.model_monitor import ModelMonitorClient
from py_mtlf.clients.model_provision import ModelProvisionClient
from py_mtlf.clients.model_training import ModelTrainingClient
from py_mtlf.clients.nrf import NrfClient
from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.clients.udm import UdmGroupClient
from py_mtlf.config import (
    FederatedLearningSettings,
    FLClientSettings,
    FLServerSettings,
    ImageClassificationWorkloadSettings,
    Settings,
)
from py_mtlf.core.accuracy_policy import AccuracyPolicy
from py_mtlf.core.adrf_discovery import AdrfResolver
from py_mtlf.core.artifacts import ArtifactRepository
from py_mtlf.core.dataset import DatasetCoordinator
from py_mtlf.core.experiment_recording import ExperimentRecorder
from py_mtlf.core.fl.branch import BranchWork
from py_mtlf.core.fl.client import FLClientEngine
from py_mtlf.core.fl.client_notify import ParentNotifier
from py_mtlf.core.fl.coordinator import (
    ClosedLoopHooks,
    CoordinatorParts,
    FLCoordinator,
    ParticipantPlanner,
    TrainingRequest,
)
from py_mtlf.core.fl.discovery import NodeResolver
from py_mtlf.core.fl.final_validation import FinalValidation
from py_mtlf.core.fl.local_training import LocalTraining
from py_mtlf.core.fl.model_fetch import ModelFetcher
from py_mtlf.core.fl.monitor_planner import MonitorScopePlanner
from py_mtlf.core.fl.procedure_table import FLProcedureTable
from py_mtlf.core.fl.publication import PublicationCoordinator
from py_mtlf.core.fl.round_model_adrf import AdrfModelTransport, RoundModelTransports
from py_mtlf.core.fl.topology import StaticTopology, TopologySource
from py_mtlf.core.fl.topology_planner import TopologyPlanner
from py_mtlf.core.fl.tracking_area_topology import TrackingAreaTopology
from py_mtlf.core.fl.trainer import FederatedTrainer
from py_mtlf.core.fl.workloads import ImageWorkload, TrafficWorkload
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.model_records import (
    CompletedRevision,
    DurableModelState,
    DurableModelStateRepository,
    ModelCatalogRecord,
    RevisionOrigin,
)
from py_mtlf.core.monitor_reconciler import (
    MonitorSubscriptionEvents,
    MonitorSubscriptionReconciler,
)
from py_mtlf.core.monitor_store import (
    MonitorRegistrationStore,
    MonitorSubscriptionProjectionStore,
)
from py_mtlf.core.notification_delivery import ProvisionNotificationDispatcher
from py_mtlf.core.nwdaf_discovery import NwdafMonitorResolver
from py_mtlf.core.provision_store import ProvisionResourceStore
from py_mtlf.core.seed_catalog import SeedCatalog
from py_mtlf.core.seed_storage import SeedModelStorage
from py_mtlf.models import PrivateError
from py_mtlf.wire.internal_api import ADRF_RETRIEVAL_CALLBACK_PATH

logger = logging.getLogger(__name__)


@dataclass
class RuntimeState:
    artifact_status: str = "starting"
    accepting_requests: bool = False

    @property
    def ready(self) -> bool:
        return self.artifact_status == "ready" and self.accepting_requests


class Closable(Protocol):
    def close(self) -> None: ...


@dataclass(frozen=True)
class _Services:
    """The objects every role of the app shares, before the FL and monitor wiring."""

    state_lock: threading.RLock
    artifacts: ArtifactRepository
    catalog: SeedCatalog
    model_state: DurableModelStateRepository
    accuracy_policy: AccuracyPolicy
    provision_store: ProvisionResourceStore
    provision_notifications: ProvisionNotificationDispatcher
    go: GoApi
    http: Closable
    nwdaf_context: NwdafContextClient
    recorder: ExperimentRecorder | None
    adrf_models: AdrfModelTransport
    transports: RoundModelTransports
    workspace: FLWorkspace
    publication: PublicationCoordinator
    datasets: DatasetCoordinator


@dataclass(frozen=True)
class _FederatedLearning:
    procedures: FLProcedureTable | None
    branch: BranchWork | None
    client: FLClientEngine | None
    coordinator: FLCoordinator | None


@dataclass(frozen=True)
class _Monitoring:
    registrations: MonitorRegistrationStore
    subscriptions: MonitorSubscriptionProjectionStore
    resolver: NwdafMonitorResolver
    reconciler: MonitorSubscriptionReconciler


def _services(settings: Settings) -> _Services:
    artifacts = ArtifactRepository(
        settings.storage.artifact_root,
        settings.artifact,
        settings.external_server.base_url,
    )
    state_lock = threading.RLock()
    catalog = SeedCatalog(settings.model_provision, artifacts, state_lock)
    model_state = DurableModelStateRepository(settings.model_state.directory, state_lock)
    provision_store = ProvisionResourceStore(catalog, state_lock)
    http = http_client(settings.containing_nwdaf.request_timeout_seconds)
    go = GoApi(http, settings.containing_nwdaf.internal_api_root)
    nwdaf_context = NwdafContextClient(go, settings.containing_nwdaf.request_timeout_seconds)
    recording = settings.federated_learning.experiment_recording
    adrf_resolver = AdrfResolver(
        settings.adrf, NrfClient(go, settings.adrf.discovery_timeout_seconds)
    )
    adrf_models = AdrfModelTransport(
        adrf_resolver, nwdaf_context, AdrfModelClient(go, settings.adrf.request_timeout_seconds)
    )
    workspace = FLWorkspace(
        settings.federated_learning,
        settings.artifact,
        settings.external_server.base_url,
        ArtifactDownloader(http, settings.federated_learning.artifact_download.timeout_seconds),
    )
    dataset_timeout = settings.dataset.fetch_timeout_seconds
    return _Services(
        state_lock=state_lock,
        artifacts=artifacts,
        catalog=catalog,
        model_state=model_state,
        accuracy_policy=AccuracyPolicy(settings.accuracy_policy, catalog),
        provision_store=provision_store,
        provision_notifications=ProvisionNotificationDispatcher(
            settings.notification,
            provision_store,
            catalog,
            ModelProvisionClient(go, settings.notification.request_timeout_seconds),
        ),
        go=go,
        http=http,
        nwdaf_context=nwdaf_context,
        recorder=(
            ExperimentRecorder(
                recording, nf_instance_id_provider=lambda: nwdaf_context.get().nf_instance_id
            )
            if recording is not None
            else None
        ),
        adrf_models=adrf_models,
        transports=RoundModelTransports(adrf_resolver, adrf_models),
        workspace=workspace,
        publication=PublicationCoordinator(
            settings.publication,
            model_state,
            catalog,
            artifacts,
            workspace,
            adrf_resolver,
            nwdaf_context,
            AdrfModelClient(go, settings.publication.request_timeout_seconds),
        ),
        datasets=DatasetCoordinator(
            settings.dataset,
            adrf_resolver,
            UdmGroupClient(go, NrfClient(go, dataset_timeout), dataset_timeout),
            AdrfRetrievalClient(go, dataset_timeout),
            AdrfRecordFetcher(http, dataset_timeout, settings.dataset.max_redirects),
            settings.external_server.base_url + ADRF_RETRIEVAL_CALLBACK_PATH,
        ),
    )


def _seed_storage(settings: Settings, services: _Services) -> SeedModelStorage | None:
    """The worker that stores the seed models in an ADRF, where this node offers models."""
    if (
        settings.federated_learning.server is None
        or not settings.model_provision.store_seed_models_in_adrf
    ):
        return None
    return SeedModelStorage(
        settings.adrf,
        services.catalog,
        services.model_state,
        AdrfResolver(
            settings.adrf, NrfClient(services.go, settings.adrf.discovery_timeout_seconds)
        ),
        services.nwdaf_context,
        AdrfModelClient(services.go, settings.adrf.request_timeout_seconds),
        services.provision_notifications,
    )


def create_app(settings: Settings) -> FastAPI:
    services = _services(settings)
    fl = _federated_learning(settings, services)
    monitoring = _monitoring(settings, services, fl)
    runtime = RuntimeState()
    app = FastAPI(
        title="PyMTLF",
        version="0.1.0",
        lifespan=_lifespan(settings, services, fl, monitoring, runtime),
    )
    for name, value in _app_state(settings, services, fl, monitoring, runtime).items():
        setattr(app.state, name, value)
    app.include_router(health.router)
    if settings.federated_learning.server is not None:
        app.include_router(ml_model_provision.router)
        app.include_router(ml_model_monitor.router)
        app.include_router(ml_model_monitor.callback_router)
        app.include_router(ml_model_training.callback_router)
    if fl.client is not None:
        app.include_router(ml_model_training.router)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    return app


def _monitoring(settings: Settings, services: _Services, fl: _FederatedLearning) -> _Monitoring:
    """The Model Monitor side: registrations, their NRF resolution and the reconciler."""

    def created(registration) -> None:
        catalog = services.catalog
        family_key = catalog.family_for_version(catalog.version_key_for_id(registration.model_id))
        if family_key is not None and fl.coordinator is not None:
            fl.coordinator.cutover_adopted(
                family_key,
                registration.model_id,
                AccuracyPolicy.registration_scope_key(registration),
            )

    registrations = MonitorRegistrationStore(services.state_lock)
    subscriptions = MonitorSubscriptionProjectionStore(services.state_lock)
    resolver = NwdafMonitorResolver(
        services.nwdaf_context,
        NrfClient(services.go, settings.model_monitor.discovery_timeout_seconds),
    )
    return _Monitoring(
        registrations,
        subscriptions,
        resolver,
        MonitorSubscriptionReconciler(
            settings.model_monitor,
            services.nwdaf_context,
            registrations,
            subscriptions,
            resolver,
            ModelMonitorClient(services.go, settings.model_monitor.request_timeout_seconds),
            services.state_lock,
            MonitorSubscriptionEvents(
                created=created, timed_out=services.accuracy_policy.remove_registration
            ),
        ),
    )


def _lifespan(
    settings: Settings,
    services: _Services,
    fl: _FederatedLearning,
    monitoring: _Monitoring,
    runtime: RuntimeState,
):
    serves_training = settings.federated_learning.server is not None
    seed_storage = _seed_storage(settings, services)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        del app
        logger.info("MTLF backend startup begin")
        try:
            _open(settings, services, monitoring, serves_training=serves_training)
            if seed_storage is not None:
                seed_storage.open()
            runtime.artifact_status = "ready"
            runtime.accepting_requests = True
            logger.info("MTLF backend startup complete ready=%s", runtime.ready)
            yield
        finally:
            runtime.accepting_requests = False
            if seed_storage is not None:
                seed_storage.close()
            services.publication.stop()
            _close_federated_learning(fl, services.datasets)
            if serves_training:
                monitoring.reconciler.shutdown()
                services.provision_notifications.shutdown()
            services.http.close()
            if services.recorder is not None:
                services.recorder.close()
            runtime.artifact_status = "stopped"
            logger.info("MTLF backend shutdown complete")

    return lifespan


def _open(
    settings: Settings, services: _Services, monitoring: _Monitoring, *, serves_training: bool
) -> None:
    if services.recorder is not None:
        services.recorder.open()
    _prepare_workspace(settings.federated_learning.workspace_root)
    services.workspace.open()
    services.artifacts.open()
    services.catalog.open()
    durable_state = services.model_state.open(_initial_model_state(services.catalog))
    services.catalog.restore(durable_state)
    services.publication.open()
    if serves_training:
        services.provision_notifications.open()
        monitoring.reconciler.open()


def _app_state(
    settings: Settings,
    services: _Services,
    fl: _FederatedLearning,
    monitoring: _Monitoring,
    runtime: RuntimeState,
) -> dict[str, object]:
    return {
        "settings": settings,
        "runtime": runtime,
        "artifacts": services.artifacts,
        "seed_catalog": services.catalog,
        "model_catalog": services.catalog,
        "model_state": services.model_state,
        "provision_store": services.provision_store,
        "provision_notifications": services.provision_notifications,
        "nwdaf_context": services.nwdaf_context,
        "monitor_registrations": monitoring.registrations,
        "monitor_subscriptions": monitoring.subscriptions,
        "monitor_reconciler": monitoring.reconciler,
        "nwdaf_monitor_resolver": monitoring.resolver,
        "accuracy_policy": services.accuracy_policy,
        "dataset_coordinator": services.datasets,
        "fl_workspace": services.workspace,
        "fl_client": fl.client,
        "fl_procedures": fl.procedures,
        "fl_coordinator": fl.coordinator,
        "federated_degradation_enabled": _triggers_by_degradation(settings),
        "experiment_recorder": services.recorder,
        "publication": services.publication,
        "state_lock": services.state_lock,
    }


def _triggers_by_degradation(settings: Settings) -> bool:
    """Whether accuracy degradation, rather than the private API, starts training."""
    orchestration = settings.federated_learning.orchestration
    return orchestration is not None and orchestration.trigger == "degradation"


def _federated_learning(settings: Settings, services: _Services) -> _FederatedLearning:
    """The FL objects of this node: Server side, Branch, Client and top-level coordinator."""
    fl_settings = settings.federated_learning
    server_settings, client_settings = fl_settings.server, fl_settings.client
    training = ModelTrainingClient(services.go, fl_settings.request_timeout_seconds)
    nodes = NodeResolver(NrfClient(services.go, fl_settings.request_timeout_seconds))
    procedures = (
        FLProcedureTable(
            server_settings=server_settings,
            nwdaf_context=services.nwdaf_context,
            workspace=services.workspace,
            training=training,
            recorder=services.recorder,
        )
        if server_settings is not None
        else None
    )
    branch = None
    if (
        client_settings is not None
        and server_settings is not None
        and procedures is not None
        and fl_settings.orchestration is None
    ):
        branch = BranchWork(
            resolver=nodes,
            nwdaf_context=services.nwdaf_context,
            workspace=services.workspace,
            procedures=procedures,
            settings=client_settings,
            experiment_recorder=services.recorder,
        )
    client = None
    if client_settings is not None:
        models = ModelFetcher(services.workspace, services.adrf_models, services.nwdaf_context)
        client = FLClientEngine(
            client_settings,
            services.nwdaf_context,
            models,
            ParentNotifier(
                training,
                settings.notification,
                services.recorder,
                min(2, client_settings.max_concurrent_jobs),
            ),
            services.workspace,
            LocalTraining(
                _workload(client_settings, services.datasets, models),
                FederatedTrainer(client_settings.training),
                services.workspace,
                services.nwdaf_context,
                services.recorder,
            ),
            branch,
        )
    coordinator = None
    if fl_settings.orchestration is not None:
        if server_settings is None or procedures is None:
            raise RuntimeError("validated orchestration configuration is incomplete")
        coordinator = _coordinator(settings, services, nodes, procedures, server_settings)
    return _FederatedLearning(procedures, branch, client, coordinator)


def _coordinator(
    settings: Settings,
    services: _Services,
    nodes: NodeResolver,
    procedures: FLProcedureTable,
    server_settings: FLServerSettings,
) -> FLCoordinator:
    """The top-level coordinator: topology picks the planner, trigger whether B's loop follows."""
    fl_settings = settings.federated_learning
    closed_loop = (
        _closed_loop(services, server_settings) if _triggers_by_degradation(settings) else None
    )
    return FLCoordinator(
        orchestration=fl_settings.orchestration,
        server_settings=server_settings,
        parts=CoordinatorParts(
            nwdaf_context=services.nwdaf_context,
            catalog=services.catalog,
            workspace=services.workspace,
            procedures=procedures,
            transports=services.transports,
            planners=_planners(fl_settings, services, nodes),
            recorder=services.recorder,
        ),
        closed_loop=closed_loop,
        terminal_status_ttl_seconds=fl_settings.lifecycle.terminal_status_ttl_seconds,
    )


def _closed_loop(services: _Services, server_settings: FLServerSettings) -> ClosedLoopHooks:
    """B's closed loop: final validation, publication and cutover after the rounds."""
    tail = FinalValidation(
        server_settings,
        services.workspace,
        services.accuracy_policy,
        services.catalog,
        services.publication,
        services.provision_notifications,
    )
    return ClosedLoopHooks(services.accuracy_policy, tail.conclude, tail.mark_scope_adopted)


def _planners(
    fl_settings: FederatedLearningSettings, services: _Services, nodes: NodeResolver
) -> Callable[[TrainingRequest], ParticipantPlanner]:
    """The participant planner of the orchestration topology, built anew for every request."""
    if fl_settings.orchestration.topology == "none":

        def monitor_planner(request: TrainingRequest) -> ParticipantPlanner:
            return MonitorScopePlanner(nodes, request.scopes)

        return monitor_planner
    source = _topology_source(fl_settings, nodes)

    def topology_planner(request: TrainingRequest) -> ParticipantPlanner:
        return TopologyPlanner(
            topology=source(request),
            resolver=nodes,
            nwdaf_context=services.nwdaf_context,
            recorder=services.recorder,
        )

    return topology_planner


def _topology_source(
    fl_settings: FederatedLearningSettings, nodes: NodeResolver
) -> Callable[[TrainingRequest], TopologySource]:
    """The topology of each request: the file's, or one grouped from the request's scopes."""
    if fl_settings.orchestration.topology == "file":
        if fl_settings.topology is None:
            raise RuntimeError("validated topology configuration is incomplete")
        topology = StaticTopology.load(fl_settings.topology.config_file)
        return lambda request: topology
    if fl_settings.server is None:
        raise RuntimeError("validated orchestration configuration is incomplete")
    training = fl_settings.server.client_training
    return lambda request: TrackingAreaTopology(
        nodes,
        request.scopes,
        epochs=training.epochs,
        proximal_mu=training.proximal_mu or 0.0,
    )


def _close_federated_learning(fl: _FederatedLearning, datasets: DatasetCoordinator) -> None:
    """Stop the FL objects in the order their work depends on each other."""
    if fl.coordinator is not None:
        fl.coordinator.close()
    if fl.branch is not None:
        fl.branch.close()
    # A preparing Client waits for its ADRF retrieval, which shutdown completes.
    datasets.shutdown()
    if fl.client is not None:
        fl.client.close()
    if fl.procedures is not None:
        fl.procedures.close()


def _workload(
    settings: FLClientSettings, datasets: DatasetCoordinator, models: ModelFetcher
) -> ImageWorkload | TrafficWorkload:
    if isinstance(settings.workload, ImageClassificationWorkloadSettings):
        return ImageWorkload(settings)
    return TrafficWorkload(settings, datasets, models)


def create_external_app(app: FastAPI) -> FastAPI:
    """Build the listener for connections that do not pass through Go (contract section 3.3).

    It shares the objects of the internal app, whose lifespan opens and closes them.
    """
    external = FastAPI(title="PyMTLF external", version="0.1.0")
    external.state = app.state
    external.include_router(artifacts.router)
    external.include_router(adrf.router)
    orchestration = app.state.settings.federated_learning.orchestration
    if app.state.fl_coordinator is not None and orchestration.trigger == "api":
        external.include_router(federated_learning.router)
    external.add_exception_handler(RequestValidationError, _validation_error_handler)
    return external


async def _validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    if request.url.path.startswith(
        (
            "/nnwdaf-",
            "/callbacks/",
            "/internal/v1/federated-learning/",
        )
    ):
        return problem_response(
            status.HTTP_400_BAD_REQUEST,
            "Bad Request",
            "request validation failed",
            cause="INVALID_MSG_FORMAT",
            invalid_params=validation_error_invalid_params(exc.errors()),
        )
    payload = PrivateError(
        code="VALIDATION_ERROR",
        message="request validation failed",
        retryable=False,
    )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=payload.model_dump(mode="json"),
    )


def _prepare_workspace(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    probe = root / f".write-probe-{uuid4()}"
    try:
        with probe.open("x", encoding="utf-8") as stream:
            stream.write("ready")
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as error:
        raise RuntimeError(f"federated learning workspace is not writable: {root}") from error
    finally:
        probe.unlink(missing_ok=True)


def _initial_model_state(catalog: SeedCatalog) -> DurableModelState:
    families: dict[str, ModelCatalogRecord] = {}
    allocated = 0
    for model in catalog.snapshot():
        manifest = catalog.artifact_manifest(model.artifact.key)
        created_value = manifest.get("created_at")
        try:
            created_at = datetime.fromisoformat(str(created_value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            created_at = datetime.now(UTC)
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=UTC)
        revision = CompletedRevision(
            modelUniqueId=model.model_id,
            origin=RevisionOrigin.SEED,
            artifactKey=model.artifact.key,
            artifactDigest=model.artifact.key,
            createdAt=created_at,
            generation=model.generation,
        )
        families[model.descriptor.family_id] = ModelCatalogRecord(
            latestModelId=model.model_id,
            nextModelId=model.model_id + 1,
            revisions=(revision,),
        )
        allocated = max(allocated, model.model_id)
    return DurableModelState(
        lastAllocatedModelId=allocated,
        families=families,
    )
