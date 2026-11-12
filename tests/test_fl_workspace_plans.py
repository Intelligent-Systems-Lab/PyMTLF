import io
import os
import time
from unittest.mock import Mock

import httpx
import joblib
import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from py_mtlf.clients.artifacts import ArtifactDownloader
from py_mtlf.config import (
    ArtifactDownloadSettings,
    ArtifactSettings,
    FederatedLearningSettings,
)
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.artifacts import (
    RoundGlobalArtifact,
    RoundInputArtifact,
    RoundLocalArtifact,
    hierarchy_aggregate_metadata,
    round_global_metadata,
)
from py_mtlf.core.fl.workspace import (
    FLWorkspace,
    FLWorkspaceError,
)
from py_mtlf.core.trainer import LoadedBundle
from py_mtlf.core.training_scope import TrainingScopeDescriptor

ROOT = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
BRANCH = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
LEAF_A = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
LEAF_B = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
PLAN = "11111111-1111-4111-8111-111111111111"
PLAN_B = "22222222-2222-4222-8222-222222222222"
BRANCH_B = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"

MODEL_SOURCE = b"""
import torch

class Model(torch.nn.Module):
    def __init__(self, input_size=2, output_size=1):
        super().__init__()
        self.linear = torch.nn.Linear(input_size, output_size)

    def forward(self, value):
        return self.linear(value)
"""


class RuntimeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 1)

    def forward(self, value):
        return self.linear(value)


def base_bundle() -> LoadedBundle:
    torch.manual_seed(7)
    model = RuntimeModel()
    scaler = StandardScaler().fit(np.arange(20).reshape(10, 2))
    scaler_stream = io.BytesIO()
    joblib.dump(scaler, scaler_stream)
    return LoadedBundle(
        manifest={
            "workload_profile": "ue_communication_forecasting",
            "model_identity": {"model_unique_id": 1},
            "analytics_event": "UE_COMMUNICATION",
            "model_interoperability": "001122",
            "runtime_compatibility": {"python": ">=3.12", "framework": "torch"},
            "MODEL_SCRIPT": "model.py",
            "MODEL_PATH": "model.npy",
            "SCALER_PATH": "scaler.pkl",
            "model": {"input_size": 2, "output_size": 1},
            "inference": {
                "feature_order": ["uplink", "downlink"],
                "output_fields": ["prediction"],
            },
        },
        model=model,
        scaler=scaler,
        model_source=MODEL_SOURCE,
        scaler_source=scaler_stream.getvalue(),
    )


def workspace(
    root,
    public_base_url: str,
    *,
    allowed_origins: tuple[str, ...] = (),
) -> FLWorkspace:
    value = FLWorkspace(
        FederatedLearningSettings(
            workspace_root=root,
            artifact_download=ArtifactDownloadSettings(allowed_origins=allowed_origins),
        ),
        ArtifactSettings(),
        public_base_url,
        ArtifactDownloader(httpx.Client(), 30),
    )
    value.open()
    return value


def publish_owned_round_input(root_workspace: FLWorkspace, plan_id: str = PLAN):
    return root_workspace.publish_round_input(
        base=base_bundle(),
        owner_plan_id=plan_id,
        process_id=plan_id,
        server_nf_instance_id=ROOT,
        round_indicator=0,
        epochs=1,
    )


def metadata(artifact) -> ArtifactMetadata:
    return ArtifactMetadata(
        key=artifact.digest,
        size_bytes=artifact.path.stat().st_size,
        path=artifact.path,
        url=artifact.url,
    )


def test_round_input_and_hierarchy_aggregate_preserve_training_contract(tmp_path) -> None:
    branch_workspace = workspace(tmp_path / "branch", "http://branch.example")
    upper = base_bundle()
    lower_input = branch_workspace.publish_round_input(
        process_id="lower-process",
        server_nf_instance_id=BRANCH,
        round_indicator=4,
        base=upper,
        epochs=7,
        owner_plan_id=PLAN,
    )
    assert isinstance(lower_input.contract, RoundInputArtifact)
    assert lower_input.contract.fl_metadata.client_training.epochs == 7

    lower_global = branch_workspace.publish(
        process_id="lower-process",
        participant_id=BRANCH,
        round_indicator=4,
        role="ROUND_GLOBAL",
        base=upper,
        model=upper.model,
        metadata=round_global_metadata("lower-process", 4, {LEAF_A: 12, LEAF_B: 8}),
    )
    assert isinstance(lower_global.contract, RoundGlobalArtifact)
    upper_result = branch_workspace.publish(
        process_id="upper-process",
        participant_id=BRANCH,
        round_indicator=2,
        role="ROUND_LOCAL",
        base=upper,
        model=upper.model,
        owner_plan_id=PLAN,
        metadata=hierarchy_aggregate_metadata(
            ml_correlation_id="upper-process",
            round_indicator=2,
            branch_nf_instance_id=BRANCH,
            training_scope=TrainingScopeDescriptor(
                eventSubscription={"mLEvent": "UE_COMMUNICATION"}
            ),
            lower_global=lower_global.contract.fl_metadata,
        ),
    )
    assert isinstance(upper_result.contract, RoundLocalArtifact)
    assert upper_result.contract.result_type == "HIERARCHY_AGGREGATE"
    assert upper_result.contract.fl_metadata.training_sample_count == 20
    assert tuple(
        item.participant_nf_instance_id
        for item in upper_result.contract.fl_metadata.subordinate_participants
    ) == (LEAF_A, LEAF_B)


def test_release_plan_is_exact_and_idempotent(tmp_path) -> None:
    root_workspace = workspace(tmp_path / "root", "http://root.example")
    first = publish_owned_round_input(root_workspace, PLAN)
    second = publish_owned_round_input(root_workspace, PLAN_B)
    root_workspace.release_plan(PLAN)
    root_workspace.release_plan(PLAN)

    assert not first.path.exists()
    assert second.path.exists()
    with pytest.raises(ValueError, match="UUID"):
        root_workspace.release_plan("not-a-plan")
    assert second.path.exists()


def test_release_plan_removes_all_explicitly_owned_process_directories(tmp_path) -> None:
    root_workspace = workspace(tmp_path / "root", "http://root.example")
    owned = root_workspace.publish(
        process_id="root-process",
        participant_id=ROOT,
        round_indicator=0,
        role="ROUND_INPUT",
        base=base_bundle(),
        model=base_bundle().model,
        metadata={
            "artifact_role": "ROUND_INPUT",
            "fl_metadata": {
                "ml_corre_id": "root-process",
                "round_ind": 0,
                "client_training": {"epochs": 1},
            },
        },
        owner_plan_id=PLAN,
    )
    unowned_flat = root_workspace.publish(
        process_id="flat-process",
        participant_id=ROOT,
        round_indicator=0,
        role="ROUND_INPUT",
        base=base_bundle(),
        model=base_bundle().model,
        metadata={
            "artifact_role": "ROUND_INPUT",
            "fl_metadata": {
                "ml_corre_id": "flat-process",
                "round_ind": 0,
                "client_training": {"epochs": 1},
            },
        },
    )
    sibling = publish_owned_round_input(root_workspace, PLAN_B)

    root_workspace.release_plan(PLAN)

    assert not owned.path.exists()
    assert sibling.path.exists()
    assert unowned_flat.path.exists()


def test_late_worker_cannot_republish_after_plan_release(tmp_path) -> None:
    root_workspace = workspace(tmp_path / "root", "http://root.example")
    root_workspace.release_plan(PLAN)
    with pytest.raises(FLWorkspaceError, match="already released"):
        root_workspace.publish(
            process_id="late-process",
            participant_id=ROOT,
            round_indicator=0,
            role="ROUND_INPUT",
            base=base_bundle(),
            model=base_bundle().model,
            metadata={
                "artifact_role": "ROUND_INPUT",
                "fl_metadata": {
                    "ml_corre_id": "late-process",
                    "round_ind": 0,
                    "client_training": {"epochs": 1},
                },
            },
            owner_plan_id=PLAN,
        )

    assert not (tmp_path / "root" / "late-process").exists()


def test_open_clears_previous_process_workspace_before_admission(tmp_path) -> None:
    root = tmp_path / "root"
    stale = root / "old-process" / "downloads" / "artifact.tar.gz"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale")
    root_workspace = FLWorkspace(
        FederatedLearningSettings(
            workspace_root=root,
        ),
        ArtifactSettings(),
        "http://root.example",
        ArtifactDownloader(httpx.Client(), 30),
    )
    root_workspace.open()

    assert root.exists()
    assert tuple(root.iterdir()) == ()


def test_open_fails_instead_of_admitting_with_partially_cleared_workspace(
    tmp_path,
    monkeypatch,
) -> None:
    root = tmp_path / "root"
    stale = root / "old-process" / "artifact.tar.gz"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale")
    root_workspace = FLWorkspace(
        FederatedLearningSettings(
            workspace_root=root,
        ),
        ArtifactSettings(),
        "http://root.example",
        ArtifactDownloader(httpx.Client(), 30),
    )
    monkeypatch.setattr(
        root_workspace,
        "_delete_direct_child",
        Mock(side_effect=OSError("busy")),
    )

    with pytest.raises(FLWorkspaceError, match="startup cleanup failed"):
        root_workspace.open()

    assert stale.exists()


def test_cleanup_expired_removes_stale_staging_but_keeps_active_plan(tmp_path) -> None:
    root_workspace = workspace(tmp_path / "root", "http://root.example")
    active = publish_owned_round_input(root_workspace, PLAN)
    staging = tmp_path / "root" / ".staging"
    staging.mkdir()
    staged_file = staging / "abandoned.tar.gz"
    staged_file.write_bytes(b"partial")
    old = time.time() - 7200
    os.utime(active.path.parents[3], (old, old))
    os.utime(staged_file, (old, old))

    root_workspace.cleanup_expired()

    assert active.path.exists()
    assert not staged_file.exists()


def test_open_reader_finishes_after_plan_release_and_new_resolve_is_not_found(tmp_path) -> None:
    root_workspace = workspace(tmp_path / "root", "http://root.example")
    artifact = publish_owned_round_input(root_workspace, PLAN)
    reader = root_workspace.open_artifact(
        artifact.process_id,
        artifact.participant_id,
        artifact.round_indicator,
        artifact.role,
        artifact.digest,
    )
    assert reader is not None

    root_workspace.release_plan(PLAN)

    assert artifact.path.exists()
    assert (
        root_workspace.resolve(
            artifact.process_id,
            artifact.participant_id,
            artifact.round_indicator,
            artifact.role,
            artifact.digest,
        )
        is None
    )
    assert b"".join(reader.iter_bytes())
    assert not artifact.path.exists()
