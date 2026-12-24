"""The two FL Client workloads: where the data comes from and which model it trains.

Traffic forecasting (B) downloads the base model at preparation, because the bundle manifest
shapes the dataset, and freezes the ADRF data it retrieves (D20). Image classification (A)
reads a local shard each round and does not download the base model at preparation (D21).
"""

import logging
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from py_mtlf.config import FLClientSettings, LocalImageTrainingDataSettings
from py_mtlf.core.accuracy_policy import RetrainIntent, ScopeReference
from py_mtlf.core.dataset import DatasetCoordinator, DatasetJob, DatasetJobState
from py_mtlf.core.fl.client import ClientJob
from py_mtlf.core.fl.model_fetch import ModelFetcher
from py_mtlf.core.image_classification import ImageClassificationDataset, ImageDatasetLoader
from py_mtlf.core.trainer import (
    LoadedBundle,
    LocalTrainer,
    TrustedBundleLoader,
    resolve_device,
    wape,
)
from py_mtlf.core.training_data import TrainingDataset, TrainingDatasetBuilder, dataset_evidence
from py_mtlf.core.workloads import (
    IMAGE_CLASSIFICATION_EVENT,
    WorkloadContractError,
    WorkloadProfile,
    image_training_contract,
    validate_image_manifest,
)
from py_mtlf.wire.adrf import TimeWindow as AdrfTimeWindow
from py_mtlf.wire.ml_model import MLEventSubscription
from py_mtlf.wire.ml_model_training import NwdafMLModelTrainSubsc
from py_mtlf.wire.training_errors import InvalidParameter

logger = logging.getLogger(__name__)

TRAFFIC_EVENT = "UE_COMMUNICATION"


@dataclass(frozen=True)
class TrainingData:
    dataset: TrainingDataset | ImageClassificationDataset
    sample_count: int
    evidence: dict[str, object]


@dataclass(frozen=True)
class Evaluation:
    """WAPE sums of the base and candidate models over the frozen evaluation data."""

    sample_count: int
    base_error: float
    base_actual: float
    candidate_error: float
    candidate_actual: float


def traffic_violations(
    event: MLEventSubscription, interoperability: frozenset[str]
) -> list[InvalidParameter]:
    """Why a node with these model formats cannot take part in this traffic training."""
    violations = []
    if event.ml_event != TRAFFIC_EVENT:
        violations.append(
            InvalidParameter(
                "mLEventSubscs[0].mLEvent", "only UE_COMMUNICATION training is supported"
            )
        )
    if event.model_interoperability not in interoperability:
        violations.append(
            InvalidParameter(
                "mLEventSubscs[0].modelInterInfo", "is not supported by this FL Client"
            )
        )
    return violations


def check_traffic_base(bundle: LoadedBundle, event: MLEventSubscription) -> None:
    if bundle.manifest.get("model_interoperability") != event.model_interoperability:
        raise RuntimeError("FL preparation base model interoperability is incompatible")
    if bundle.workload_profile is not WorkloadProfile.UE_COMMUNICATION_FORECASTING:
        raise RuntimeError("FL preparation model workload is incompatible")
    if bundle.manifest.get("analytics_event") != event.ml_event:
        raise RuntimeError("FL preparation base model analytics event is incompatible")


class TrafficWorkload:
    """UE_COMMUNICATION forecasting on data retrieved from ADRF for tgtRepUe (D20, D21)."""

    def __init__(
        self,
        settings: FLClientSettings,
        datasets: DatasetCoordinator,
        models: ModelFetcher,
    ) -> None:
        self._interoperability = frozenset(settings.model_interoperability_ids)
        self._datasets = datasets
        self._models = models
        self._builder = TrainingDatasetBuilder(settings.training)
        self._device = resolve_device(settings.training.device)
        self._loader = TrustedBundleLoader()

    def violations(self, event: MLEventSubscription) -> list[InvalidParameter]:
        return traffic_violations(event, self._interoperability)

    def check_base(self, bundle: LoadedBundle, event: MLEventSubscription) -> None:
        check_traffic_base(bundle, event)

    def prepare(self, job: ClientJob) -> None:
        value = job.value
        artifact = self._models.fetch(
            value.ml_model_infos[0], value.ml_correlation_id or "", "preparation-base"
        )
        base = self._loader.load(artifact)
        self.check_base(base, value.ml_event_subscriptions[0])
        job.inputs.base = artifact
        retrieval = self._retrieve(job)
        records = len(retrieval.snapshot.records) if retrieval.snapshot is not None else 0
        try:
            if retrieval.state is not DatasetJobState.READY or retrieval.snapshot is None:
                raise RuntimeError(retrieval.failure or "dataset retrieval did not complete")
            sample_count = _sample_count(self._builder.build(retrieval.snapshot, base.manifest))
            if sample_count < _minimum_samples(value):
                raise RuntimeError("prepared training dataset does not meet minNumSamples")
        except Exception as error:
            _log_preparation(job, "FAILED", records, 0, str(error))
            raise
        job.inputs.snapshot = retrieval.snapshot
        job.inputs.sample_count = sample_count
        _log_preparation(job, "PREPARED", records, sample_count, "none")

    def training_data(self, job: ClientJob, bundle: LoadedBundle) -> TrainingData:
        dataset = self._frozen_dataset(job, bundle)
        return TrainingData(dataset, job.inputs.sample_count, dataset_evidence(dataset).as_dict())

    def validation_metrics(
        self, job: ClientJob, base: LoadedBundle, candidate: LoadedBundle
    ) -> Evaluation:
        dataset = self._frozen_dataset(job, base)
        sums = [0.0, 0.0, 0.0, 0.0]
        sample_count = 0
        for scope in dataset.evaluation_scopes:
            expected = scope.validation_targets
            if expected is None:
                continue
            for offset, bundle in ((0, base), (2, candidate)):
                predicted = LocalTrainer.predict(
                    bundle.model, bundle.scaler, scope, dataset, self._device
                )
                metric = wape(expected, predicted)
                sums[offset] += metric.error_sum
                sums[offset + 1] += metric.actual_sum
            sample_count += scope.validation_sample_count
        if sample_count <= 0 or sums[1] <= 0 or sums[3] <= 0:
            raise RuntimeError("final validation requires non-zero evaluation evidence")
        return Evaluation(sample_count, *sums)

    def _frozen_dataset(self, job: ClientJob, bundle: LoadedBundle) -> TrainingDataset:
        if job.inputs.snapshot is None:
            raise RuntimeError("FL Client has no prepared ADRF dataset")
        dataset = self._builder.build(job.inputs.snapshot, bundle.manifest)
        if _sample_count(dataset) != job.inputs.sample_count:
            raise RuntimeError("FL Client dataset changed after preparation")
        return dataset

    def _retrieve(self, job: ClientJob) -> DatasetJob:
        """Retrieve tgtRepUe data for the requested window; the coordinator always completes."""
        finished = threading.Event()
        completed: list[DatasetJob] = []

        def complete(retrieval: DatasetJob) -> None:
            completed.append(retrieval)
            finished.set()

        self._datasets.submit_external(
            _retrieval_intent(job), _requested_window(job.value), complete
        )
        finished.wait()
        return completed[0]


class ImageWorkload:
    """Image classification on the configured local shard (A)."""

    def __init__(self, settings: FLClientSettings) -> None:
        self._interoperability = frozenset(settings.model_interoperability_ids)
        data = settings.training_data
        self._data = data if isinstance(data, LocalImageTrainingDataSettings) else None
        self._loader = ImageDatasetLoader()

    def violations(self, event: MLEventSubscription) -> list[InvalidParameter]:
        if self._data is None:
            return [InvalidParameter("mLEventSubscs[0]", "no local image data is configured")]
        try:
            contract = image_training_contract(event.ml_event, event.model_interoperability)
        except WorkloadContractError as error:
            return [InvalidParameter("mLEventSubscs[0]", str(error))]
        violations = []
        if contract.name.value != self._data.dataset:
            violations.append(
                InvalidParameter(
                    "mLEventSubscs[0].modelInterInfo", "does not match the local image dataset"
                )
            )
        if event.model_interoperability not in self._interoperability:
            violations.append(
                InvalidParameter(
                    "mLEventSubscs[0].modelInterInfo", "is not supported by this FL Client"
                )
            )
        return violations

    def check_base(self, bundle: LoadedBundle, event: MLEventSubscription) -> None:
        if bundle.manifest.get("model_interoperability") != event.model_interoperability:
            raise RuntimeError("FL preparation base model interoperability is incompatible")
        if bundle.workload_profile is not WorkloadProfile.IMAGE_CLASSIFICATION:
            raise RuntimeError("FL preparation model workload is incompatible")
        if (
            event.ml_event != IMAGE_CLASSIFICATION_EVENT
            or bundle.manifest.get("analytics_event") != event.ml_event
        ):
            raise RuntimeError("FL preparation image analytics event is incompatible")
        if self._data is None or validate_image_manifest(bundle.manifest).name.value != (
            self._data.dataset
        ):
            raise RuntimeError("FL preparation image dataset is incompatible")

    def prepare(self, job: ClientJob) -> None:
        """The shard is read at each round; preparation freezes nothing (D21)."""
        del job

    def training_data(self, job: ClientJob, bundle: LoadedBundle) -> TrainingData:
        del job, bundle
        if self._data is None:
            raise RuntimeError("image classification local training data is not configured")
        dataset = self._loader.load(self._data.shard_path, self._data.dataset)
        evidence: dict[str, object] = {
            "workload_profile": "image_classification",
            "dataset": self._data.dataset,
            "training_sample_count": dataset.sample_count,
        }
        return TrainingData(dataset, dataset.sample_count, evidence)

    def validation_metrics(
        self, job: ClientJob, base: LoadedBundle, candidate: LoadedBundle
    ) -> Evaluation:
        """Never reached: final validation needs a frozen dataset, which images do not have."""
        del job, base, candidate
        raise RuntimeError("final validation is not supported for image classification")


def _retrieval_intent(job: ClientJob) -> RetrainIntent:
    event = job.value.ml_event_subscriptions[0]
    target = job.value.target_reporting_ue
    scope = ScopeReference(
        scope_key=f"fl:{job.subscription_id}:event:0",
        consumer_id="",
        model_ids=(),
        ml_event=event.ml_event,
        ml_event_filter=dict(event.ml_event_filter),
        target_ue=dict(target) if target is not None else None,
    )
    return RetrainIntent(
        family_key=(event.ml_event, event.model_interoperability),
        triggering_scope_key=scope.scope_key,
        active_scope_keys=(scope.scope_key,),
        active_scopes=(scope,),
        created_at=datetime.now(UTC),
    )


def _requested_window(value: NwdafMLModelTrainSubsc) -> AdrfTimeWindow:
    for info in value.ml_model_training_infos or []:
        requirement = info.data_availability_requirement
        if requirement and requirement.time_windows:
            window = requirement.time_windows[0]
            return AdrfTimeWindow(startTime=window.start_time, stopTime=window.stop_time)
    stop = datetime.now(UTC)
    return AdrfTimeWindow(startTime=stop - timedelta(minutes=30), stopTime=stop)


def _minimum_samples(value: NwdafMLModelTrainSubsc) -> int:
    return max(
        (
            info.data_availability_requirement.minimum_sample_count or 0
            for info in value.ml_model_training_infos or []
            if info.data_availability_requirement is not None
        ),
        default=0,
    )


def _sample_count(dataset: TrainingDataset) -> int:
    return sum(scope.training_sample_count for scope in dataset.training_scopes)


def _log_preparation(job: ClientJob, state: str, records: int, samples: int, error: str) -> None:
    logger.info(
        "FL client preparation terminal subscription_id=%s state=%s records=%s samples=%s error=%s",
        job.subscription_id,
        state,
        records,
        samples,
        error,
    )
