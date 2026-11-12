import logging
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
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
from py_mtlf.config import FLClientSettings, ImageClassificationWorkloadSettings, Settings
from py_mtlf.core.accuracy_policy import AccuracyPolicy
from py_mtlf.core.adrf_discovery import AdrfResolver
from py_mtlf.core.artifacts import ArtifactRepository
from py_mtlf.core.dataset import DatasetCoordinator
from py_mtlf.core.experiment_recording import ExperimentRecorder
from py_mtlf.core.federated_trainer import FederatedTrainer
from py_mtlf.core.fl.branch import BranchWork
from py_mtlf.core.fl.client import FLClientEngine
from py_mtlf.core.fl.client_notify import ParentNotifier
from py_mtlf.core.fl.local_training import LocalTraining
from py_mtlf.core.fl.model_fetch import ModelFetcher
from py_mtlf.core.fl.procedure_table import FLProcedureTable
from py_mtlf.core.fl.round_model_adrf import AdrfModelTransport, RoundModelTransports
from py_mtlf.core.fl.workloads import ImageWorkload, TrafficWorkload
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.fl_experiment import FLExperimentRegistry
from py_mtlf.core.fl_flat import FlatFLCoordinator
from py_mtlf.core.fl_hierarchy_discovery import HierarchyNodeResolver
from py_mtlf.core.fl_root import FLRootCoordinator
from py_mtlf.core.fl_server import ClosedLoop, FLClientResolver, FLServerEngine
from py_mtlf.core.fl_topology import StaticTopologyPlanner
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
from py_mtlf.core.publication import PublicationCoordinator
from py_mtlf.core.seed_catalog import SeedCatalog
from py_mtlf.models import PrivateError
from py_mtlf.wire.internal_api import ADRF_RETRIEVAL_CALLBACK_PATH

logger = logging.getLogger(__name__)


@dataclass
class RuntimeState:
    mode: str
    artifact_status: str = "starting"
    accepting_requests: bool = False

    @property
    def ready(self) -> bool:
        return self.artifact_status == "ready" and self.accepting_requests


def create_app(
    settings: Settings,
    *,
    artifact_repository: ArtifactRepository | None = None,
    nwdaf_context_client: NwdafContextClient | None = None,
) -> FastAPI:
    artifact_repository = artifact_repository or ArtifactRepository(
        settings.storage.artifact_root,
        settings.artifact,
        settings.external_server.base_url,
    )
    state_lock = threading.RLock()
    seed_catalog = SeedCatalog(
        settings.model_provision,
        artifact_repository,
        state_lock,
    )
    model_state = DurableModelStateRepository(settings.model_state.directory, state_lock)
    accuracy_policy = AccuracyPolicy(
        settings.accuracy_policy,
        seed_catalog,
    )
    provision_store = ProvisionResourceStore(seed_catalog, state_lock)
    runtime = RuntimeState(mode=settings.runtime.mode)
    http = http_client(settings.containing_nwdaf.request_timeout_seconds)
    go = GoApi(http, settings.containing_nwdaf.internal_api_root)
    nwdaf_context = nwdaf_context_client or NwdafContextClient(
        go, settings.containing_nwdaf.request_timeout_seconds
    )
    provision_notifications = ProvisionNotificationDispatcher(
        settings.notification,
        provision_store,
        seed_catalog,
        ModelProvisionClient(go, settings.notification.request_timeout_seconds),
    )
    experiment_recording_settings = settings.federated_learning.experiment_recording
    experiment_recorder = (
        ExperimentRecorder(
            experiment_recording_settings,
            nf_instance_id_provider=lambda: nwdaf_context.get().nf_instance_id,
        )
        if experiment_recording_settings is not None
        else None
    )
    monitor_registrations = MonitorRegistrationStore(state_lock)
    monitor_subscriptions = MonitorSubscriptionProjectionStore(state_lock)
    adrf_resolver = AdrfResolver(
        settings.adrf, NrfClient(go, settings.adrf.discovery_timeout_seconds)
    )
    adrf_models = AdrfModelTransport(
        adrf_resolver,
        nwdaf_context,
        AdrfModelClient(go, settings.adrf.request_timeout_seconds),
    )
    round_transports = RoundModelTransports(adrf_resolver, adrf_models)
    fl_workspace = FLWorkspace(
        settings.federated_learning,
        settings.artifact,
        settings.external_server.base_url,
        ArtifactDownloader(http, settings.federated_learning.artifact_download.timeout_seconds),
    )
    fl_nrf = NrfClient(go, settings.federated_learning.request_timeout_seconds)
    fl_training = ModelTrainingClient(go, settings.federated_learning.request_timeout_seconds)
    fl_client_settings = settings.federated_learning.client
    fl_server_settings = settings.federated_learning.server
    fl_experiments = FLExperimentRegistry(
        tombstone_ttl_seconds=(
            settings.federated_learning.lifecycle.tombstone_ttl_seconds
        ),
    )

    publication = PublicationCoordinator(
        settings.publication,
        model_state,
        seed_catalog,
        artifact_repository,
        fl_workspace,
        adrf_resolver,
        nwdaf_context,
        AdrfModelClient(go, settings.publication.request_timeout_seconds),
    )
    fl_server_holder: dict[str, FLServerEngine] = {}

    def monitor_subscription_created(registration) -> None:
        family_key = seed_catalog.family_for_version(
            seed_catalog.version_key_for_id(registration.model_id)
        )
        server = fl_server_holder.get("server")
        if family_key is not None and server is not None:
            server.mark_scope_adopted(
                family_key,
                registration.model_id,
                AccuracyPolicy.registration_scope_key(registration),
            )

    def monitor_subscription_timed_out(registration) -> None:
        accuracy_policy.remove_registration(registration)

    nwdaf_monitor_resolver = NwdafMonitorResolver(
        nwdaf_context,
        NrfClient(go, settings.model_monitor.discovery_timeout_seconds),
    )
    monitor_reconciler = MonitorSubscriptionReconciler(
        settings.model_monitor,
        nwdaf_context,
        monitor_registrations,
        monitor_subscriptions,
        nwdaf_monitor_resolver,
        ModelMonitorClient(go, settings.model_monitor.request_timeout_seconds),
        state_lock,
        MonitorSubscriptionEvents(
            created=monitor_subscription_created, timed_out=monitor_subscription_timed_out
        ),
    )
    dataset_timeout = settings.dataset.fetch_timeout_seconds
    dataset_coordinator = DatasetCoordinator(
        settings.dataset,
        adrf_resolver,
        UdmGroupClient(go, NrfClient(go, dataset_timeout), dataset_timeout),
        AdrfRetrievalClient(go, dataset_timeout),
        AdrfRecordFetcher(http, dataset_timeout, settings.dataset.max_redirects),
        settings.external_server.base_url + ADRF_RETRIEVAL_CALLBACK_PATH,
    )
    fl_client_resolver = (
        FLClientResolver(nwdaf_context, fl_nrf) if fl_server_settings is not None else None
    )
    fl_procedures = (
        FLProcedureTable(
            server_settings=fl_server_settings,
            nwdaf_context=nwdaf_context,
            workspace=fl_workspace,
            training=fl_training,
            experiments=fl_experiments,
            recorder=experiment_recorder,
        )
        if fl_server_settings is not None
        else None
    )
    fl_server = (
        FLServerEngine(
            fl_server_settings,
            nwdaf_context,
            ClosedLoop(accuracy_policy, seed_catalog, publication, provision_notifications),
            fl_workspace,
            fl_client_resolver,
            fl_procedures,
            round_transports,
            experiments=fl_experiments,
        )
        if fl_server_settings is not None and fl_client_resolver is not None
        else None
    )
    if fl_server is not None:
        fl_server_holder["server"] = fl_server
    fl_branch = None
    orchestration_settings = settings.federated_learning.orchestration
    if (
        fl_client_settings is not None
        and fl_server_settings is not None
        and fl_procedures is not None
        and orchestration_settings is None
    ):
        fl_branch = BranchWork(
            resolver=HierarchyNodeResolver(fl_nrf),
            nwdaf_context=nwdaf_context,
            workspace=fl_workspace,
            procedures=fl_procedures,
            experiments=fl_experiments,
            server_settings=fl_server_settings,
            callback_margin_seconds=fl_client_settings.callback_deadline_margin_seconds,
            experiment_recorder=experiment_recorder,
        )
    fl_client = None
    if fl_client_settings is not None:
        fl_models = ModelFetcher(fl_workspace, adrf_models, nwdaf_context)
        fl_client = FLClientEngine(
            fl_client_settings,
            nwdaf_context,
            fl_models,
            ParentNotifier(
                fl_training,
                settings.notification,
                experiment_recorder,
                min(2, fl_client_settings.max_concurrent_jobs),
            ),
            fl_experiments,
            fl_workspace,
            LocalTraining(
                _workload(fl_client_settings, dataset_coordinator, fl_models),
                FederatedTrainer(fl_client_settings.training),
                fl_workspace,
                nwdaf_context,
                experiment_recorder,
            ),
            fl_branch,
        )
    topology_settings = settings.federated_learning.topology
    fl_coordinator = None
    fl_root = None
    if orchestration_settings is not None:
        if fl_server is None or fl_server_settings is None or fl_procedures is None:
            raise RuntimeError("validated orchestration configuration is incomplete")
        if orchestration_settings.mode == "hierarchical":
            if topology_settings is None:
                raise RuntimeError("validated hierarchy configuration is incomplete")
            topology_planner = StaticTopologyPlanner.load(topology_settings.config_file)
            hierarchy_resolver = HierarchyNodeResolver(fl_nrf)
            fl_root = FLRootCoordinator(
                server_settings=fl_server_settings,
                planner=topology_planner,
                resolver=hierarchy_resolver,
                nwdaf_context=nwdaf_context,
                catalog=seed_catalog,
                workspace=fl_workspace,
                procedures=fl_procedures,
                experiments=fl_experiments,
                transports=round_transports,
                experiment_recorder=experiment_recorder,
                terminal_status_ttl_seconds=(
                    settings.federated_learning.lifecycle.terminal_status_ttl_seconds
                ),
            )
            fl_coordinator = fl_root
        else:
            fl_coordinator = FlatFLCoordinator(
                orchestration=orchestration_settings,
                server=fl_server,
                policy=accuracy_policy,
                catalog=seed_catalog,
                terminal_status_ttl_seconds=(
                    settings.federated_learning.lifecycle.terminal_status_ttl_seconds
                ),
            )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        del app
        logger.info("MTLF backend startup begin mode=%s", settings.runtime.mode)
        try:
            if experiment_recorder is not None:
                experiment_recorder.open()
            _prepare_workspace(settings.federated_learning.workspace_root)
            fl_workspace.open()
            artifact_repository.open()
            seed_catalog.open()
            durable_state = model_state.open(_initial_model_state(seed_catalog))
            seed_catalog.restore(durable_state)
            publication.open()
            if fl_server is not None:
                provision_notifications.open()
                monitor_reconciler.open()
            runtime.artifact_status = "ready"
            runtime.accepting_requests = True
            logger.info("MTLF backend startup complete ready=%s", runtime.ready)
            yield
        finally:
            runtime.accepting_requests = False
            publication.stop()
            if fl_coordinator is not None:
                fl_coordinator.close()
            if fl_branch is not None:
                fl_branch.close()
            fl_experiments.shutdown()
            # A preparing Client waits for its ADRF retrieval, which shutdown completes.
            dataset_coordinator.shutdown()
            if fl_client is not None:
                fl_client.close()
            if fl_server is not None:
                fl_server.close()
            if fl_server is not None:
                monitor_reconciler.shutdown()
                provision_notifications.shutdown()
            http.close()
            if experiment_recorder is not None:
                experiment_recorder.close()
            runtime.artifact_status = "stopped"
            logger.info("MTLF backend shutdown complete")

    app = FastAPI(title="PyMTLF", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.runtime = runtime
    app.state.artifacts = artifact_repository
    app.state.seed_catalog = seed_catalog
    app.state.model_catalog = seed_catalog
    app.state.model_state = model_state
    app.state.provision_store = provision_store
    app.state.provision_notifications = provision_notifications
    app.state.nwdaf_context = nwdaf_context
    app.state.monitor_registrations = monitor_registrations
    app.state.monitor_subscriptions = monitor_subscriptions
    app.state.monitor_reconciler = monitor_reconciler
    app.state.nwdaf_monitor_resolver = nwdaf_monitor_resolver
    app.state.accuracy_policy = accuracy_policy
    app.state.dataset_coordinator = dataset_coordinator
    app.state.fl_workspace = fl_workspace
    app.state.fl_client = fl_client
    app.state.fl_server = fl_server
    app.state.fl_procedures = fl_procedures
    app.state.fl_branch = fl_branch
    app.state.fl_root = fl_root
    app.state.fl_coordinator = fl_coordinator
    app.state.federated_degradation_enabled = (
        settings.federated_learning.training_trigger.degradation.enabled
    )
    app.state.fl_experiments = fl_experiments
    app.state.experiment_recorder = experiment_recorder
    app.state.publication = publication
    app.state.state_lock = state_lock
    app.include_router(health.router)
    if fl_server is not None:
        app.include_router(ml_model_provision.router)
        app.include_router(ml_model_monitor.router)
        app.include_router(ml_model_monitor.callback_router)
    if fl_client is not None:
        app.include_router(ml_model_training.router)
    if fl_server is not None:
        app.include_router(ml_model_training.callback_router)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    return app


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
    settings = app.state.settings
    if (
        app.state.fl_coordinator is not None
        and settings.federated_learning.training_trigger.private_api.enabled
    ):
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
