import inspect
import math
import tarfile
import tempfile
import types
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.training_data import ScopeTrainingData, TrainingDataError, TrainingDataset
from py_mtlf.core.workloads import (
    WorkloadProfile,
    validate_image_manifest,
    workload_profile,
)


class TrainingError(RuntimeError):
    pass


def resolve_device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type == "cpu":
        return device
    if device.type != "cuda":
        raise ValueError("training.device must select a CPU or CUDA device")
    index = 0 if device.index is None else device.index
    if not torch.cuda.is_available():
        raise RuntimeError(f"configured CUDA device cuda:{index} is unavailable")
    count = torch.cuda.device_count()
    if index >= count:
        raise RuntimeError(
            f"configured CUDA device cuda:{index} is unavailable; {count} device(s) detected"
        )
    return torch.device("cuda", index)


@dataclass
class LoadedBundle:
    manifest: dict[str, object]
    model: torch.nn.Module
    scaler: StandardScaler | None
    model_source: bytes
    scaler_source: bytes = b""

    @property
    def workload_profile(self) -> WorkloadProfile:
        return workload_profile(self.manifest)


@dataclass(frozen=True)
class WapeMetric:
    error_sum: float
    actual_sum: float
    value: float


class TrustedBundleLoader:
    def load(self, artifact: ArtifactMetadata) -> LoadedBundle:
        with tempfile.TemporaryDirectory(prefix="py-mtlf-bundle-") as temporary:
            root = Path(temporary)
            self._extract(artifact.path, root)
            manifest = self._manifest(root / "config.json")
            profile = workload_profile(manifest)
            model_source = (root / "model.py").read_bytes()
            model_class = self._model_class(model_source, root / "model.py")
            model = self._instantiate(model_class, manifest)
            self._load_weights(model, root / "model.npy")
            if profile is WorkloadProfile.UE_COMMUNICATION_FORECASTING:
                scaler_source = (root / "scaler.pkl").read_bytes()
                scaler = joblib.load(root / "scaler.pkl")
            else:
                scaler_source = b""
                scaler = None
        if profile is WorkloadProfile.UE_COMMUNICATION_FORECASTING:
            self._validate_scaler(scaler, manifest)
        else:
            self._validate_image_model(model, manifest)
        model.to("cpu")
        model.eval()
        return LoadedBundle(
            manifest=manifest,
            model=model,
            scaler=scaler,
            model_source=model_source,
            scaler_source=scaler_source,
        )

    @staticmethod
    def _extract(path: Path, destination: Path) -> None:
        try:
            with tarfile.open(path, "r:gz") as archive:
                for member in archive.getmembers():
                    if not member.isreg() or "/" in member.name or member.name.startswith("."):
                        raise TrainingError("trusted bundle contains an unsafe entry")
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise TrainingError("trusted bundle entry cannot be read")
                    (destination / member.name).write_bytes(stream.read())
        except (OSError, tarfile.TarError) as error:
            raise TrainingError("trusted bundle cannot be extracted") from error

    @staticmethod
    def _manifest(path: Path) -> dict[str, object]:
        import json

        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise TrainingError("trusted bundle manifest cannot be read") from error
        if not isinstance(value, dict):
            raise TrainingError("trusted bundle manifest must be an object")
        return value

    @staticmethod
    def _model_class(source: bytes, path: Path):
        module = types.ModuleType(f"trusted_model_{hash(source)}")
        module.__file__ = str(path)
        try:
            exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
            return module.Model
        except Exception as error:
            raise TrainingError("trusted bundle Model entry point cannot be loaded") from error

    @staticmethod
    def _instantiate(model_class, manifest: dict[str, object]) -> torch.nn.Module:
        model_config = manifest.get("model")
        if not isinstance(model_config, dict):
            raise TrainingError("trusted bundle model configuration is missing")
        signature = inspect.signature(model_class)
        kwargs = {
            name: model_config[name]
            for name in (
                "input_size",
                "output_size",
                "num_channels",
                "kernel_size",
                "dropout",
                "input_channels",
                "num_classes",
            )
            if name in signature.parameters and name in model_config
        }
        try:
            return model_class(**kwargs)
        except Exception as error:
            raise TrainingError("trusted model cannot be instantiated") from error

    @staticmethod
    def _load_weights(model: torch.nn.Module, path: Path) -> None:
        try:
            weights = np.load(path, allow_pickle=True)
            parameters = zip(model.state_dict().keys(), weights, strict=True)
            state = OrderedDict(
                (name, torch.as_tensor(np.asarray(value))) for name, value in parameters
            )
            model.load_state_dict(state, strict=True)
        except Exception as error:
            raise TrainingError("trusted model weights cannot be loaded") from error

    @staticmethod
    def _validate_scaler(scaler: object, manifest: dict[str, object]) -> None:
        inference = manifest.get("inference")
        features = inference.get("feature_order") if isinstance(inference, dict) else None
        if not isinstance(scaler, StandardScaler):
            raise TrainingError("trusted bundle scaler is not a StandardScaler")
        if not isinstance(features, list) or scaler.n_features_in_ != len(features):
            raise TrainingError("trusted bundle scaler shape is incompatible")

    @staticmethod
    def _validate_image_model(
        model: torch.nn.Module,
        manifest: dict[str, object],
    ) -> None:
        contract = validate_image_manifest(manifest)
        batch_norm_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
        )
        if any(isinstance(module, batch_norm_types) for module in model.modules()):
            raise TrainingError("image classification model must not use BatchNorm")
        try:
            with torch.no_grad():
                output = model(torch.zeros((2, *contract.input_shape), dtype=torch.float32))
        except Exception as error:
            raise TrainingError(
                "image classification model input contract is incompatible"
            ) from error
        if output.shape != (2, contract.class_count):
            raise TrainingError("image classification model output contract is incompatible")


class LocalTrainer:
    """Shared tensor preparation and prediction for the traffic-forecasting workload."""

    @staticmethod
    def _training_tensors(
        dataset: TrainingDataset,
        scaler: StandardScaler,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = np.concatenate(
            [
                scope.training_inputs
                for scope in dataset.training_scopes
                if scope.training_inputs is not None
            ]
        )
        targets = np.concatenate(
            [
                scope.training_targets
                for scope in dataset.training_scopes
                if scope.training_targets is not None
            ]
        )
        transformed_inputs = scaler.transform(
            np.log1p(inputs.reshape(-1, len(dataset.feature_order)))
        ).reshape(inputs.shape)
        output_indices = np.asarray(dataset.output_indices)
        repeated_mean = np.tile(scaler.mean_[output_indices], dataset.out_seq_len)
        repeated_scale = np.tile(scaler.scale_[output_indices], dataset.out_seq_len)
        transformed_targets = (np.log1p(targets) - repeated_mean) / repeated_scale
        if not (np.isfinite(transformed_inputs).all() and np.isfinite(transformed_targets).all()):
            raise TrainingDataError("training tensors are not finite")
        return (
            torch.as_tensor(
                transformed_inputs.transpose(0, 2, 1),
                dtype=torch.float32,
            ),
            torch.as_tensor(transformed_targets, dtype=torch.float32),
        )

    @staticmethod
    def _predict(
        model: torch.nn.Module,
        scaler: StandardScaler,
        scope: ScopeTrainingData,
        dataset: TrainingDataset,
        device: torch.device,
    ) -> np.ndarray:
        inputs = scope.validation_inputs
        if inputs is None:
            raise TrainingDataError("evaluation scope has no validation inputs")
        transformed = scaler.transform(
            np.log1p(inputs.reshape(-1, len(dataset.feature_order)))
        ).reshape(inputs.shape)
        tensor = torch.as_tensor(
            transformed.transpose(0, 2, 1),
            dtype=torch.float32,
            device=device,
        )
        model.to(device)
        model.eval()
        with torch.no_grad():
            output = model(tensor).detach().cpu().numpy()
        output_indices = np.asarray(dataset.output_indices)
        repeated_mean = np.tile(scaler.mean_[output_indices], dataset.out_seq_len)
        repeated_scale = np.tile(scaler.scale_[output_indices], dataset.out_seq_len)
        prediction = np.expm1(output * repeated_scale + repeated_mean)
        if not np.isfinite(prediction).all():
            raise TrainingError("model evaluation produced non-finite predictions")
        return np.maximum(prediction, 0)


def wape(actual: np.ndarray, predicted: np.ndarray) -> WapeMetric:
    if actual.shape != predicted.shape:
        raise TrainingError("WAPE inputs have different shapes")
    return wape_sums(
        float(np.abs(actual - predicted).sum()),
        float(np.abs(actual).sum()),
    )


def wape_sums(error_sum: float, actual_sum: float) -> WapeMetric:
    if not math.isfinite(error_sum) or not math.isfinite(actual_sum):
        raise TrainingError("WAPE inputs are not finite")
    if actual_sum > 0:
        value = error_sum / actual_sum
    elif error_sum == 0:
        value = 0.0
    else:
        value = 1.0
    return WapeMetric(error_sum=error_sum, actual_sum=actual_sum, value=value)
