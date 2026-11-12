import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from py_mtlf.config import FittingSettings
from py_mtlf.core import trainer as trainer_module
from py_mtlf.core.federated_trainer import FederatedTrainer
from py_mtlf.core.trainer import LoadedBundle, resolve_device, wape_sums
from py_mtlf.core.training_data import FEATURE_ORDER, ScopeTrainingData, TrainingDataset


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(10, 2)

    def forward(self, value):
        return self.linear(value[:, :, -1])


def training_dataset() -> TrainingDataset:
    observations = np.asarray(
        [[float(index + feature) for feature in range(10)] for index in range(1, 81)]
    )
    inputs = np.asarray([observations[index : index + 4] for index in range(60)])
    targets = np.asarray([observations[index + 4, [1, 2]] for index in range(60)])
    validation_inputs = inputs[:10]
    validation_targets = targets[:10]
    scope = ScopeTrainingData(
        scope_key="scope-a",
        observation_count=80,
        observation_timestamps=tuple(
            datetime(2026, 8, 26, tzinfo=UTC) + timedelta(seconds=index)
            for index in range(80)
        ),
        observations=observations,
        training_inputs=inputs,
        training_targets=targets,
        validation_inputs=validation_inputs,
        validation_targets=validation_targets,
        training_observations=observations,
        training_eligible=True,
        evaluation_eligible=True,
        exclusion_reason="",
    )
    return TrainingDataset(
        feature_order=FEATURE_ORDER,
        output_fields=("ul_vol", "dl_vol"),
        output_indices=(1, 2),
        seq_length=4,
        out_seq_len=1,
        triggering_scope_key="scope-a",
        scopes=(scope,),
    )


def bundle(model: TinyModel) -> LoadedBundle:
    scaler = StandardScaler().fit(np.log1p(np.arange(800).reshape(80, 10) + 1))
    return LoadedBundle(
        manifest={
            "workload_profile": "ue_communication_forecasting",
            "model": {"input_size": 10, "output_size": 2},
            "inference": {
                "feature_order": list(FEATURE_ORDER),
                "output_fields": ["ul_vol", "dl_vol"],
                "seq_length": 4,
                "out_seq_len": 1,
            },
        },
        model=model,
        scaler=scaler,
        model_source=b"trusted",
    )


def test_cpu_device_is_available_without_cuda():
    assert str(resolve_device("cpu")) == "cpu"


def test_configured_cuda_index_must_exist(monkeypatch):
    monkeypatch.setattr(trainer_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(trainer_module.torch.cuda, "device_count", lambda: 1)

    with pytest.raises(RuntimeError, match=r"cuda:1 is unavailable; 1 device\(s\) detected"):
        FederatedTrainer(FittingSettings(device="cuda:1"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime is unavailable")
def test_federated_trainer_uses_cuda_and_returns_cpu_model():
    result = FederatedTrainer(
        FittingSettings(device="cuda:0", epochs=1, batch_size=8)
    ).train(bundle(TinyModel()), training_dataset(), epochs=1)

    assert math.isfinite(result.final_loss)
    assert next(result.model.parameters()).device.type == "cpu"


def test_federated_trainer_uses_server_supplied_epochs(monkeypatch):
    steps = 0
    original_step = torch.optim.Adam.step

    def counted_step(optimizer, *args, **kwargs):
        nonlocal steps
        steps += 1
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", counted_step)
    FederatedTrainer(FittingSettings(batch_size=8)).train(
        bundle(TinyModel()),
        training_dataset(),
        epochs=3,
    )

    assert steps == 24


def test_fedprox_penalty_uses_immutable_global_reference():
    base = bundle(TinyModel())
    before = {name: value.detach().clone() for name, value in base.model.named_parameters()}

    result = FederatedTrainer(FittingSettings(batch_size=8)).train(
        base,
        training_dataset(),
        epochs=1,
        proximal_mu=0.5,
    )

    assert all(torch.equal(before[name], value) for name, value in base.model.named_parameters())
    assert any(
        not torch.equal(before[name], value)
        for name, value in result.model.named_parameters()
    )


@pytest.mark.parametrize("value", [-0.1, math.nan, math.inf, -math.inf])
def test_federated_trainer_rejects_invalid_fedprox_mu(value):
    with pytest.raises(ValueError, match="proximal_mu"):
        FederatedTrainer(FittingSettings()).train(
            bundle(TinyModel()),
            training_dataset(),
            epochs=1,
            proximal_mu=value,
        )


def test_wape_zero_denominator_matches_accuracy_policy():
    assert wape_sums(0, 0).value == 0
    assert wape_sums(2, 0).value == 1
    assert wape_sums(2, 10).value == 0.2


def test_fedavg_uses_exact_training_sample_counts():
    base = bundle(TinyModel())
    first = bundle(TinyModel())
    second = bundle(TinyModel())
    with torch.no_grad():
        for value in base.model.parameters():
            value.zero_()
        for value in first.model.parameters():
            value.fill_(1.0)
        for value in second.model.parameters():
            value.fill_(3.0)

    aggregate = FederatedTrainer.aggregate(
        base,
        ((first, 1), (second, 3)),
    )

    for value in aggregate.parameters():
        assert torch.allclose(value, torch.full_like(value, 2.5))
