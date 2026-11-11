import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from urllib.parse import urlencode, urljoin, urlsplit
from uuid import uuid4

import httpx

from py_mtlf.clients.nrf import normalize_api_root
from py_mtlf.clients.udm import UdmGroupClient
from py_mtlf.config import DatasetSettings
from py_mtlf.core.accuracy_policy import AccuracyPolicy, RetrainIntent, ScopeReference
from py_mtlf.core.adrf_discovery import AdrfResolver
from py_mtlf.core.nwdaf_context import NwdafContextClient
from py_mtlf.core.seed_catalog import FamilyKey
from py_mtlf.wire.adrf import (
    DataSubscription,
    NadrfDataRetrievalNotification,
    NadrfDataRetrievalSubscription,
    NadrfDataStoreRecord,
    TimeWindow,
)
from py_mtlf.wire.internal_api import (
    ADRF_DATA_MANAGEMENT_API,
    ADRF_DATA_RETRIEVAL_SUBSCRIPTIONS_PATH,
    TARGET_API_ROOT_HEADER,
    peer_response_invalid,
    split_location,
)

logger = logging.getLogger(__name__)


class DatasetJobState(StrEnum):
    PENDING = "PENDING"
    RESOLVING = "RESOLVING"
    RETRIEVING = "RETRIEVING"
    READY = "READY"
    CLAIMED = "CLAIMED"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class ResolvedResource:
    """One UE whose stored data the job retrieves, and the scopes that UE belongs to."""

    supi: str
    scope_keys: tuple[str, ...]


@dataclass(frozen=True)
class DatasetRecord:
    identity: str
    scope_keys: tuple[str, ...]
    source: str
    measurement_time: datetime | None
    record: dict


@dataclass(frozen=True)
class DatasetSnapshot:
    job_id: str
    family_key: FamilyKey
    triggering_scope_key: str
    required_scope_keys: tuple[str, ...]
    time_window: TimeWindow
    source: str
    records: tuple[DatasetRecord, ...]


@dataclass
class AdrfRoute:
    correlation_id: str
    resource: ResolvedResource
    peer_resource: tuple[str, str] | None = None
    terminated: bool = False
    fetch_uri: str = ""
    pending_fetch_ids: list[str] = field(default_factory=list)
    seen_fetch_ids: set[str] = field(default_factory=set)
    cleanup_complete: bool = False


@dataclass
class DatasetJob:
    job_id: str
    intent: RetrainIntent
    time_window: TimeWindow
    source: str
    state: DatasetJobState = DatasetJobState.PENDING
    resources: tuple[ResolvedResource, ...] = ()
    routes: dict[str, AdrfRoute] = field(default_factory=dict)
    records: list[DatasetRecord] = field(default_factory=list)
    failure: str = ""
    cleanup_failure: str = ""
    snapshot: DatasetSnapshot | None = None
    condition: threading.Condition = field(
        default_factory=lambda: threading.Condition(threading.RLock())
    )
    last_progress: float = field(default_factory=time.monotonic)
    policy_owned: bool = True
    completion_handler: Callable[["DatasetJob"], None] | None = None


class DatasetCoordinator:
    def __init__(
        self,
        settings: DatasetSettings,
        nwdaf_context: NwdafContextClient,
        policy: AccuracyPolicy,
        resolver: AdrfResolver,
        groups: UdmGroupClient,
        retrieval_notification_uri: str,
        client: httpx.Client | None = None,
        clock=lambda: datetime.now(UTC),
    ) -> None:
        self._settings = settings
        self._nwdaf_context = nwdaf_context
        self._policy = policy
        self._resolver = resolver
        self._groups = groups
        self._retrieval_notification_uri = retrieval_notification_uri
        self._client = client or httpx.Client(timeout=settings.fetch_timeout_seconds)
        self._owns_client = client is None
        self._clock = clock
        self._lock = threading.RLock()
        self._jobs: dict[str, DatasetJob] = {}
        self._routes: dict[str, str] = {}
        self._closing = threading.Event()
        self._executor = ThreadPoolExecutor(
            max_workers=settings.max_concurrent_jobs,
            thread_name_prefix="dataset",
        )
        self._futures: set[Future] = set()
        self._ready_handler: Callable[[str], None] | None = None

    def set_ready_handler(self, handler: Callable[[str], None] | None) -> None:
        with self._lock:
            self._ready_handler = handler

    def accept_policy_intents(self) -> None:
        if self._closing.is_set():
            return
        for intent in self._policy.take_intents():
            stop = self._clock().astimezone(UTC)
            window = TimeWindow(
                startTime=stop - timedelta(seconds=self._settings.retrieval_window_seconds),
                stopTime=stop,
            )
            self._start(DatasetJob(str(uuid4()), intent, window, "adrf"))

    def submit_external(
        self,
        intent: RetrainIntent,
        time_window: TimeWindow,
        completion_handler: Callable[[DatasetJob], None],
    ) -> str:
        if self._closing.is_set():
            raise RuntimeError("dataset coordinator is shutting down")
        job = DatasetJob(
            str(uuid4()),
            intent,
            time_window,
            "adrf",
            policy_owned=False,
            completion_handler=completion_handler,
        )
        self._start(job)
        return job.job_id

    def _start(self, job: DatasetJob) -> None:
        with self._lock:
            self._jobs[job.job_id] = job
        future = self._executor.submit(self._run_job, job)
        with self._lock:
            self._futures.add(future)
        future.add_done_callback(self._discard_future)

    def shutdown(self) -> None:
        self._closing.set()
        with self._lock:
            jobs = tuple(self._jobs.values())
        for job in jobs:
            with job.condition:
                job.condition.notify_all()
        self._executor.shutdown(wait=True, cancel_futures=False)
        for job in jobs:
            self._cleanup(job)
        self._resolver.close()
        self._groups.close()
        if self._owns_client:
            self._client.close()

    def jobs(self) -> tuple[DatasetJob, ...]:
        with self._lock:
            return tuple(self._jobs.values())

    def claim_ready(self, job_id: str) -> DatasetSnapshot | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state != DatasetJobState.READY or job.snapshot is None:
                return None
            job.state = DatasetJobState.CLAIMED
            return job.snapshot

    def finish_claim(
        self,
        job_id: str,
        *,
        success: bool,
        failure: str = "",
        cancelled: bool = False,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state != DatasetJobState.CLAIMED:
                raise RuntimeError("dataset snapshot is not claimed")
            job.failure = failure
            job.state = (
                DatasetJobState.COMPLETED
                if success
                else (DatasetJobState.CANCELLED if cancelled else DatasetJobState.FAILED)
            )
            family_key = job.intent.family_key
        self._policy.complete_retrain(family_key)

    def receive_notification(self, notification: NadrfDataRetrievalNotification) -> None:
        with self._lock:
            job_id = self._routes.get(notification.notif_corr_id)
            job = self._jobs.get(job_id) if job_id else None
        if job is None:
            raise KeyError(notification.notif_corr_id)
        with job.condition:
            route = job.routes.get(notification.notif_corr_id)
            if route is None:
                raise KeyError(notification.notif_corr_id)
            if notification.fetch_instruct is None:
                job.failure = "ADRF returned an unexpected retrieval notification profile"
            else:
                instruction = notification.fetch_instruct
                if instruction.expiry and instruction.expiry <= self._clock():
                    job.failure = "ADRF fetch instruction expired before retrieval"
                if route.fetch_uri and route.fetch_uri != instruction.fetch_uri:
                    job.failure = "ADRF changed fetchUri within one retrieval route"
                route.fetch_uri = instruction.fetch_uri
                for fetch_id in instruction.fetch_corr_ids:
                    if fetch_id not in route.seen_fetch_ids:
                        accepted_fetch_ids = sum(
                            len(item.seen_fetch_ids) for item in job.routes.values()
                        )
                        if accepted_fetch_ids >= self._settings.max_records_per_job:
                            job.failure = "ADRF fetch IDs exceed max_records_per_job"
                            break
                        route.seen_fetch_ids.add(fetch_id)
                        route.pending_fetch_ids.append(fetch_id)
            route.terminated = route.terminated or notification.termination_req
            job.last_progress = time.monotonic()
            job.condition.notify_all()
            if job.failure:
                raise RuntimeError(job.failure)

    def _run_job(self, job: DatasetJob) -> None:
        try:
            if self._closing.is_set():
                raise RuntimeError("dataset coordinator is shutting down")
            job.state = DatasetJobState.RESOLVING
            job.resources = self._resolve(job.intent)
            adrf_api_root = self._resolver.resolve()
            if not adrf_api_root:
                raise RuntimeError("NRF has no ADRF that provides nadrf-datamanagement")
            job.state = DatasetJobState.RETRIEVING
            self._retrieve_adrf(job, adrf_api_root)
            self._complete(job)
        except Exception as error:
            job.failure = str(error)
            job.state = DatasetJobState.FAILED
            logger.exception("Dataset retrieval failed job_id=%s", job.job_id)
        finally:
            self._cleanup(job)
            if job.policy_owned and job.state == DatasetJobState.FAILED:
                self._policy.complete_retrain(job.intent.family_key)
            if job.completion_handler is not None:
                try:
                    job.completion_handler(job)
                except Exception:
                    logger.exception(
                        "External dataset completion handler failed job_id=%s",
                        job.job_id,
                    )

    def _discard_future(self, future: Future) -> None:
        with self._lock:
            self._futures.discard(future)

    def _resolve(self, intent: RetrainIntent) -> tuple[ResolvedResource, ...]:
        """Expand each scope's target UEs (tgtRepUe) into SUPIs; a UE keeps every scope it is in."""
        scopes_by_supi: dict[str, set[str]] = {}
        for scope in intent.active_scopes:
            for supi in self._target_supis(scope):
                scopes_by_supi.setdefault(supi, set()).add(scope.scope_key)
        return tuple(
            ResolvedResource(supi, tuple(sorted(keys)))
            for supi, keys in sorted(scopes_by_supi.items())
        )

    def _target_supis(self, scope: ScopeReference) -> tuple[str, ...]:
        target = scope.target_ue or {}
        supis = list(target.get("supis") or [])
        group_ids = target.get("intGroupIds") or []
        if not supis and not group_ids:
            raise RuntimeError(
                f"scope {scope.scope_key} names no SUPI or Internal Group to take data from"
            )
        for group_id in group_ids:
            supis.extend(self._groups.members(group_id))
        return tuple(dict.fromkeys(supis))

    def _retrieve_adrf(self, job: DatasetJob, adrf_api_root: str) -> None:
        go_base = self._nwdaf_context.get().internal_api_root
        for resource in job.resources:
            correlation = str(uuid4())
            route = AdrfRoute(correlation, resource)
            with self._lock:
                job.routes[correlation] = route
                self._routes[correlation] = job.job_id
            payload = NadrfDataRetrievalSubscription(
                notifCorrId=correlation,
                notificationURI=self._retrieval_notification_uri,
                timePeriod=job.time_window,
                dataSub=DataSubscription(
                    smfDataSub={
                        "supi": resource.supi,
                        "notifId": correlation,
                        "notifUri": self._retrieval_notification_uri,
                        "eventSubs": [{"event": "UPF_EVENT"}],
                    }
                ),
                consTrigNotif=True,
            )
            response = self._client.post(
                go_base + ADRF_DATA_RETRIEVAL_SUBSCRIPTIONS_PATH,
                headers={TARGET_API_ROOT_HEADER: adrf_api_root},
                json=payload.model_dump(by_alias=True, exclude_none=True, mode="json"),
            )
            location = response.headers.get("Location", "")
            if (
                response.status_code != 201
                or not location
                or peer_response_invalid(response.headers)
            ):
                raise RuntimeError(
                    f"ADRF retrieval subscription create failed with {response.status_code}"
                )
            route.peer_resource = split_location(location, ADRF_DATA_MANAGEMENT_API)
        deadline = time.monotonic() + self._settings.watchdog_timeout_seconds
        while True:
            with job.condition:
                if self._closing.is_set():
                    raise RuntimeError("dataset coordinator is shutting down")
                if job.failure:
                    raise RuntimeError(job.failure)
                pending = [
                    (route, fetch_id)
                    for route in job.routes.values()
                    for fetch_id in route.pending_fetch_ids
                ]
                for route, fetch_id in pending:
                    route.pending_fetch_ids.remove(fetch_id)
                complete = all(route.terminated for route in job.routes.values()) and not pending
                if complete:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("ADRF retrieval watchdog expired before termination")
                if not pending:
                    job.condition.wait(timeout=remaining)
                    if job.last_progress:
                        deadline = job.last_progress + self._settings.watchdog_timeout_seconds
                    continue
            for route, fetch_id in pending:
                self._fetch_one(job, route, adrf_api_root, fetch_id)
                deadline = time.monotonic() + self._settings.watchdog_timeout_seconds

    def _fetch_one(self, job: DatasetJob, route: AdrfRoute, api_root: str, fetch_id: str) -> None:
        url = self._fetch_url(api_root, fetch_id)
        last_status = 0
        last_error = ""
        for attempt in range(self._settings.max_retry_attempts):
            if self._closing.is_set():
                raise RuntimeError("dataset coordinator is shutting down")
            try:
                response = self._get_with_same_origin_redirects(url, api_root)
            except httpx.TransportError as error:
                last_error = str(error)
                response = None
            if response is None:
                retryable = True
            else:
                last_error = ""
                last_status = response.status_code
                retryable = response.status_code in {429, 500, 502, 503, 504}
            if response is None:
                pass
            elif response.status_code == 204:
                return
            elif response.status_code == 200:
                record = NadrfDataStoreRecord.model_validate(response.json())
                returned_supi = str(record.data_sub[0].smf_data_sub.get("supi", "")).strip()
                if returned_supi != route.resource.supi:
                    raise RuntimeError("ADRF returned a data-store record for a different SUPI")
                self._append_record(job, route.resource, record, fetch_id)
                return
            elif not retryable:
                break
            if attempt + 1 == self._settings.max_retry_attempts:
                break
            self._wait_for_retry(attempt, honor_shutdown=True)
        if last_error:
            raise RuntimeError(f"ADRF fetch {fetch_id} failed: {last_error}")
        raise RuntimeError(f"ADRF fetch {fetch_id} failed with {last_status}")

    @staticmethod
    def _same_origin(left: str, right: str) -> bool:
        left_url = urlsplit(left)
        right_url = urlsplit(right)
        return (
            left_url.scheme.lower(),
            left_url.hostname,
            left_url.port,
        ) == (
            right_url.scheme.lower(),
            right_url.hostname,
            right_url.port,
        )

    @staticmethod
    def _fetch_url(api_root: str, fetch_id: str) -> str:
        return (
            normalize_api_root(api_root)
            + "/nadrf-datamanagement/v1/data-store-records?"
            + urlencode({"fetch-correlation-ids": fetch_id})
        )

    def _get_with_same_origin_redirects(self, url: str, api_root: str) -> httpx.Response:
        current = url
        for redirect_count in range(self._settings.max_redirects + 1):
            response = self._client.get(current, follow_redirects=False)
            if response.status_code not in {307, 308}:
                return response
            if redirect_count == self._settings.max_redirects:
                raise RuntimeError("ADRF fetch exceeded max_redirects")
            location = response.headers.get("Location", "")
            target = urljoin(current, location)
            if not location or not self._same_origin(target, api_root):
                raise RuntimeError("ADRF fetch redirect is missing or crosses origin")
            current = target
        raise RuntimeError("ADRF fetch redirect handling exhausted")

    @staticmethod
    def _record_in_scope(scope: ScopeReference, record: NadrfDataStoreRecord) -> bool:
        """ADRF indexes by SUPI and time only; the scope's network area is judged here."""
        area = scope.ml_event_filter.get("networkArea")
        if area is None:
            return True
        smf_data_sub = record.data_sub[0].smf_data_sub
        return any(
            event.get("networkArea") == area for event in smf_data_sub.get("eventSubs") or []
        )

    def _append_record(
        self,
        job: DatasetJob,
        resource: ResolvedResource,
        record: NadrfDataStoreRecord,
        native_id: str,
    ) -> None:
        if not record.data_notif.upf_event_notifs:
            return
        scopes = {scope.scope_key: scope for scope in job.intent.active_scopes}
        scope_keys = tuple(
            key for key in resource.scope_keys if self._record_in_scope(scopes[key], record)
        )
        if not scope_keys:
            return
        if any(item.identity == native_id for item in job.records):
            return
        if len(job.records) >= self._settings.max_records_per_job:
            raise RuntimeError("dataset exceeds max_records_per_job")
        job.records.append(
            DatasetRecord(
                native_id,
                scope_keys,
                job.source,
                None,
                record.model_dump(by_alias=True, exclude_none=True, mode="json"),
            )
        )

    def _complete(self, job: DatasetJob) -> None:
        counts = {
            scope: sum(scope in record.scope_keys for record in job.records)
            for scope in job.intent.active_scope_keys
        }
        missing = [scope for scope, count in counts.items() if count == 0]
        if missing:
            raise RuntimeError(f"required scopes have no valid records: {missing}")
        job.snapshot = DatasetSnapshot(
            job.job_id,
            job.intent.family_key,
            job.intent.triggering_scope_key,
            job.intent.active_scope_keys,
            job.time_window,
            job.source,
            tuple(job.records),
        )
        job.state = DatasetJobState.READY
        logger.info(
            "Dataset ready job_id=%s source=%s records=%s scope_counts=%s",
            job.job_id,
            job.source,
            len(job.records),
            counts,
        )
        with self._lock:
            ready_handler = self._ready_handler
        if ready_handler is not None:
            ready_handler(job.job_id)

    def _cleanup(self, job: DatasetJob) -> None:
        try:
            go_base = self._nwdaf_context.get().internal_api_root
        except RuntimeError:
            return
        for route in job.routes.values():
            if route.peer_resource is not None and not route.cleanup_complete:
                self._delete_retrieval_subscription(job, route, go_base)
            with self._lock:
                self._routes.pop(route.correlation_id, None)

    def _delete_retrieval_subscription(
        self,
        job: DatasetJob,
        route: AdrfRoute,
        go_base: str,
    ) -> None:
        assert route.peer_resource is not None
        api_root, path = route.peer_resource
        attempts = self._settings.max_retry_attempts
        last_status = 0
        for attempt in range(attempts):
            try:
                response = self._client.delete(
                    go_base + path,
                    headers={TARGET_API_ROOT_HEADER: api_root},
                )
            except httpx.TransportError:
                pass
            else:
                last_status = response.status_code
                if last_status in {204, 404}:
                    route.cleanup_complete = True
                    if all(
                        item.cleanup_complete or item.peer_resource is None
                        for item in job.routes.values()
                    ):
                        job.cleanup_failure = ""
                    return
                if last_status not in {429, 500, 502, 503, 504}:
                    break
            if attempt + 1 < attempts:
                self._wait_for_retry(attempt, honor_shutdown=False)
        job.cleanup_failure = (
            f"ADRF cleanup did not converge status={last_status} location={api_root}{path}"
        )
        logger.warning("%s", job.cleanup_failure)

    def _wait_for_retry(self, attempt: int, *, honor_shutdown: bool) -> None:
        delay = min(
            self._settings.retry_initial_backoff_seconds * (2**attempt),
            self._settings.retry_max_backoff_seconds,
        )
        if honor_shutdown:
            if self._closing.wait(delay):
                raise RuntimeError("dataset coordinator is shutting down")
        else:
            time.sleep(delay)
