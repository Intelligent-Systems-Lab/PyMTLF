import copy
import math
import os
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from py_mtlf.config import FittingRuntimeSettings
from py_mtlf.core.image_classification import ImageClassificationDataset
from py_mtlf.core.trainer import LoadedBundle, LocalTrainer, TrainingError, resolve_device
from py_mtlf.core.training_data import TrainingDataset
from py_mtlf.core.workloads import WorkloadProfile, validate_image_manifest


@dataclass(frozen=True)
class FederatedTrainingResult:
    model: torch.nn.Module
    training_sample_count: int
    final_loss: float


@dataclass(frozen=True)
class _TrainingTask:
    """The tensors, loss and sample count one workload trains on."""

    inputs: torch.Tensor
    targets: torch.Tensor
    loss_function: torch.nn.Module
    sample_count: int
    class_count: int | None


def _training_task(
    base: LoadedBundle, dataset: TrainingDataset | ImageClassificationDataset
) -> _TrainingTask:
    if base.workload_profile is WorkloadProfile.UE_COMMUNICATION_FORECASTING:
        if not isinstance(dataset, TrainingDataset) or base.scaler is None:
            raise TrainingError("traffic workload requires a traffic dataset and scaler")
        inputs, targets = LocalTrainer._training_tensors(dataset, base.scaler)
        return _TrainingTask(
            inputs,
            targets,
            torch.nn.HuberLoss(),
            sum(scope.training_sample_count for scope in dataset.training_scopes),
            None,
        )
    if not isinstance(dataset, ImageClassificationDataset):
        raise TrainingError("image classification requires a local image dataset")
    contract = validate_image_manifest(base.manifest)
    if dataset.dataset is not contract.name:
        raise TrainingError("image dataset does not match the model bundle")
    return _TrainingTask(
        dataset.inputs,
        dataset.targets,
        torch.nn.CrossEntropyLoss(),
        dataset.sample_count,
        contract.class_count,
    )


class FederatedTrainer:
    """Train full local weights while preserving the Server-provided scaler."""

    def __init__(self, settings: FittingRuntimeSettings) -> None:
        self._settings = settings
        self._device = resolve_device(settings.device)

    def train(
        self,
        base: LoadedBundle,
        dataset: TrainingDataset | ImageClassificationDataset,
        *,
        epochs: int,
        proximal_mu: float | None = None,
    ) -> FederatedTrainingResult:
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if proximal_mu is not None and (not math.isfinite(proximal_mu) or proximal_mu < 0):
            raise ValueError("proximal_mu must be finite and non-negative")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        np.random.seed(self._settings.random_seed)
        torch.manual_seed(self._settings.random_seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        task = _training_task(base, dataset)
        model = copy.deepcopy(base.model).to(self._device)
        try:
            final_loss = self._fit(model, task, epochs, proximal_mu)
        finally:
            model.to("cpu")
        model.eval()
        return FederatedTrainingResult(
            model=model,
            training_sample_count=task.sample_count,
            final_loss=final_loss,
        )

    def _fit(
        self,
        model: torch.nn.Module,
        task: _TrainingTask,
        epochs: int,
        proximal_mu: float | None,
    ) -> float:
        """Run the epochs on the device and return the last batch loss."""
        global_reference = {
            name: value.detach().clone().to(self._device)
            for name, value in model.named_parameters()
            if value.requires_grad
        }
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=self._settings.learning_rate)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self._settings.random_seed)
        loader = DataLoader(
            TensorDataset(task.inputs, task.targets),
            batch_size=self._settings.batch_size,
            shuffle=True,
            generator=generator,
        )
        final_loss = math.nan
        for _epoch in range(epochs):
            for features, expected in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = self._batch_loss(
                    model,
                    task,
                    features.to(self._device),
                    expected.to(self._device),
                    proximal_mu,
                    global_reference,
                )
                loss.backward()
                optimizer.step()
                final_loss = float(loss.detach().cpu().item())
        if not math.isfinite(final_loss):
            raise TrainingError("federated training produced no finite loss")
        return final_loss

    @staticmethod
    def _batch_loss(
        model: torch.nn.Module,
        task: _TrainingTask,
        features: torch.Tensor,
        expected: torch.Tensor,
        proximal_mu: float | None,
        global_reference: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        actual = model(features)
        if task.class_count is None:
            shape_matches = actual.shape == expected.shape
        else:
            shape_matches = actual.shape == (expected.shape[0], task.class_count)
        if not shape_matches:
            raise TrainingError("federated model output shape is incompatible")
        loss = task.loss_function(actual, expected)
        if proximal_mu is not None:
            penalty = sum(
                torch.sum((parameter - global_reference[name]) ** 2)
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            )
            loss = loss + (proximal_mu / 2) * penalty
        if not torch.isfinite(loss):
            raise TrainingError("federated training loss is not finite")
        return loss

    @staticmethod
    def aggregate(
        base: LoadedBundle,
        participants: tuple[tuple[LoadedBundle, int], ...],
    ) -> torch.nn.Module:
        if not participants:
            raise TrainingError("FedAvg requires at least one participant")
        total = sum(sample_count for _bundle, sample_count in participants)
        if total <= 0:
            raise TrainingError("FedAvg sample count must be positive")
        base_state = base.model.state_dict()
        aggregate = OrderedDict()
        for name, base_value in base_state.items():
            values = [bundle.model.state_dict()[name] for bundle, _count in participants]
            if any(
                value.shape != base_value.shape or value.dtype != base_value.dtype
                for value in values
            ):
                raise TrainingError("FedAvg tensor contract does not match the global model")
            if base_value.is_floating_point():
                weighted = sum(
                    value.to(torch.float64) * (count / total)
                    for (bundle, count), value in zip(participants, values, strict=True)
                )
                aggregate[name] = weighted.to(base_value.dtype)
            else:
                if any(not torch.equal(value, base_value) for value in values):
                    raise TrainingError("FedAvg non-floating tensors must remain unchanged")
                aggregate[name] = base_value.detach().clone()
        model = copy.deepcopy(base.model)
        model.load_state_dict(aggregate, strict=True)
        model.eval()
        return model
