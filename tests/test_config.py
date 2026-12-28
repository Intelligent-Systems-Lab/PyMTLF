from pathlib import Path

import pytest
from pydantic import ValidationError

from py_mtlf.config import (
    AdrfSettings,
    ArtifactSettings,
    ExperimentRecordingSettings,
    ExternalServerSettings,
    FederatedLearningSettings,
    FittingSettings,
    FLClientSettings,
    FLLifecycleSettings,
    FLServerSettings,
    ModelProvisionSettings,
    SeedModelSettings,
    Settings,
    StorageSettings,
    load_settings,
)
from py_mtlf.core.fl.topology import StaticTopology

CLIENT = FLClientSettings(training_data={"collection_trigger": "consumer_subscription"})
DEGRADATION_TRACKING_AREA = {"trigger": "degradation", "topology": "tracking_area"}


def test_defaults_use_confirmed_phase_one_values():
    settings = Settings(federated_learning=FederatedLearningSettings(client=CLIENT))

    assert settings.server.binding_host == "127.0.0.1"
    assert settings.server.port == 9092
    assert settings.storage.artifact_root == Path("data/artifacts")
    assert settings.artifact.max_compressed_bytes == 256 * 1024 * 1024
    assert settings.artifact.max_extracted_bytes == 1024 * 1024 * 1024
    assert settings.artifact.max_single_file_bytes == 512 * 1024 * 1024
    assert settings.artifact.max_entries == 32
    assert FittingSettings().validation_ratio == 0.10
    assert FLServerSettings().preparation_data_window_seconds == 3600
    assert FLServerSettings().preparation_data_delay_seconds == 0
    assert FLServerSettings().client_training.epochs == 18
    assert FLLifecycleSettings().terminal_status_ttl_seconds == 3600
    assert settings.federated_learning.experiment_recording is None


def test_workspace_must_not_overlap_durable_roots(tmp_path):
    workspace_root = tmp_path / "fl-workspaces"

    with pytest.raises(ValidationError, match="must not overlap durable storage"):
        Settings(
            storage=StorageSettings(artifact_root=workspace_root / "artifacts"),
            federated_learning=FederatedLearningSettings(
                workspace_root=workspace_root,
                client=CLIENT,
            ),
        )


def test_workspace_must_not_overlap_experiment_records(tmp_path):
    workspace_root = tmp_path / "fl-workspaces"

    with pytest.raises(ValidationError, match="must not overlap experiment records"):
        Settings(
            federated_learning=FederatedLearningSettings(
                workspace_root=workspace_root,
                client=CLIENT,
                experiment_recording=ExperimentRecordingSettings(
                    directory=workspace_root / "records"
                ),
            ),
        )


def test_load_settings_resolves_experiment_recording_paths(tmp_path):
    config_path = tmp_path / "config" / "pymtlf.yaml"
    config_path.parent.mkdir()
    config_path.write_text(
        """
federated_learning:
  client:
    training_data: {collection_trigger: consumer_subscription}
  experiment_recording:
    directory: ../records
    validation:
      dataset: mnist
      path: ../datasets/validation.npz
""",
        encoding="utf-8",
    )

    settings = load_settings(config_path)

    recording = settings.federated_learning.experiment_recording
    assert recording is not None
    assert recording.directory == (tmp_path / "records").resolve()
    assert recording.validation is not None
    assert recording.validation.path == (tmp_path / "datasets/validation.npz").resolve()


def test_experiment_recording_rejects_incomplete_or_unknown_settings(tmp_path):
    with pytest.raises(ValidationError):
        FederatedLearningSettings.model_validate({"experiment_recording": {}})
    with pytest.raises(ValidationError):
        FederatedLearningSettings.model_validate(
            {
                "experiment_recording": {
                    "directory": str(tmp_path / "records"),
                    "validation": {
                        "dataset": "mnist",
                        "path": str(tmp_path / "validation.npz"),
                        "unknown": True,
                    },
                }
            }
        )


@pytest.mark.parametrize(
    "workspace_root",
    [Path("/"), Path.cwd(), Path(__file__).resolve().parents[2]],
)
def test_workspace_rejects_broad_cleanup_roots(workspace_root):
    with pytest.raises(ValidationError, match="workspace_root is unsafe"):
        Settings(
            federated_learning=FederatedLearningSettings(
                workspace_root=workspace_root,
                client=CLIENT,
            )
        )


def test_federated_epochs_are_server_owned() -> None:
    server = FLServerSettings(client_training={"epochs": 4})
    assert server.client_training.epochs == 4

    with pytest.raises(ValidationError):
        FLClientSettings.model_validate({"training": {"epochs": 4}})

    for epochs in (0, -1, 1.5, "4"):
        with pytest.raises(ValidationError):
            FLServerSettings.model_validate({"client_training": {"epochs": epochs}})


def test_load_settings_rejects_unknown_fields(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("server:\n  port: 9092\n  unknown: true\n", encoding="utf-8")

    with pytest.raises(ValidationError):
        load_settings(path)


@pytest.mark.parametrize(
    "value",
    [
        "file:///tmp/artifacts",
        "http://user@example.com",
        "http://example.com/path",
        "http://example.com?query=yes",
        "http://example.com:invalid",
        "http://example.com:0",
        "http://example.com:65536",
    ],
)
def test_external_server_base_url_requires_origin(value):
    with pytest.raises(ValidationError):
        ExternalServerSettings(base_url=value)


@pytest.mark.parametrize(
    "payload",
    [
        {"artifact": {"public_base_url": "http://127.0.0.1:9092"}},
        {"federated_learning": {"public_base_url": "http://127.0.0.1:9092"}},
        {"federated_learning": {"server": {"callback_uri": "http://127.0.0.1:9092/cb"}}},
        {"model_monitor": {"callback_uri": "http://127.0.0.1:9092/cb"}},
    ],
)
def test_callback_and_public_addresses_are_not_configurable(payload):
    # Contract section 9.6: callbacks come from the Go roles, downloads from external_server.
    with pytest.raises(ValidationError):
        Settings.model_validate(payload)


def test_single_file_limit_must_not_exceed_total_limit():
    with pytest.raises(ValidationError):
        ArtifactSettings(max_single_file_bytes=11, max_extracted_bytes=10)


def test_storage_path_must_not_be_blank():
    with pytest.raises(ValidationError):
        StorageSettings(artifact_root=" ")


def test_seed_model_ids_and_artifact_keys_are_unique():
    seed = SeedModelSettings(
        family_id="ue-communication-default",
        model_id=1,
        artifact_key="a" * 64,
        event="UE_COMMUNICATION",
    )
    with pytest.raises(ValidationError, match="IDs must be unique"):
        ModelProvisionSettings(seed_models=(seed, seed))


@pytest.mark.parametrize(
    "payload",
    [
        {"storage": {"database_path": "data/old.sqlite3"}},
        {"reconciliation": {"retry_interval_seconds": 1}},
    ],
)
def test_removed_state_machine_config_is_rejected(payload):
    with pytest.raises(ValidationError):
        Settings.model_validate(payload)


def test_adrf_retry_backoff_must_not_decrease():
    with pytest.raises(ValidationError):
        AdrfSettings(retry_initial_backoff_seconds=3, retry_max_backoff_seconds=2)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("cpu", "cpu"), ("CUDA", "cuda:0"), ("cuda:0", "cuda:0"), ("cuda:12", "cuda:12")],
)
def test_training_device_is_validated_and_canonicalized(value, expected):
    assert FittingSettings(device=value).device == expected


@pytest.mark.parametrize("value", ["", "auto", "gpu", "cuda:-1", "cuda:01", "mps"])
def test_invalid_training_device_is_rejected(value):
    with pytest.raises(ValidationError, match="training.device"):
        FittingSettings(device=value)


@pytest.mark.parametrize(
    "payload",
    [
        {"workspace_root": ""},
        {"artifact_download": {"timeout_seconds": 0}},
        {"artifact_download": {"allowed_origins": ["http://peer.example", "http://peer.example/"]}},
    ],
)
def test_federated_learning_settings_fail_fast(payload):
    with pytest.raises(ValidationError):
        FederatedLearningSettings.model_validate(payload)


@pytest.mark.parametrize(
    ("server", "client", "valid"),
    [
        (None, None, False),
        (FLServerSettings(), None, False),
        (
            None,
            FLClientSettings(training_data={"collection_trigger": "consumer_subscription"}),
            True,
        ),
        (
            FLServerSettings(),
            FLClientSettings(training_data={"collection_trigger": "consumer_subscription"}),
            True,
        ),
    ],
)
def test_runtime_engine_configuration_matrix(server, client, valid):
    payload = {
        "federated_learning": {"server": server, "client": client},
    }
    if valid:
        settings = Settings.model_validate(payload)
        assert (settings.federated_learning.server is not None) is (server is not None)
        assert (settings.federated_learning.client is not None) is (client is not None)
    else:
        with pytest.raises(ValidationError):
            Settings.model_validate(payload)


def test_fl_client_requires_explicit_training_data_collection_trigger():
    with pytest.raises(ValidationError, match="training_data"):
        FLClientSettings()

    client = FLClientSettings.model_validate(
        {
            "training_data": {"collection_trigger": "consumer_subscription"},
        }
    )

    assert client.training_data.collection_trigger == "consumer_subscription"

    for retired in ("private_api", "local_file"):
        with pytest.raises(ValidationError):
            FLClientSettings.model_validate({"training_data": {"collection_trigger": retired}})


def test_fl_client_accepts_only_matching_local_image_workload(tmp_path):
    client = FLClientSettings.model_validate(
        {
            "workload": {"profile": "image_classification"},
            "training_data": {
                "collection_trigger": "local",
                "dataset": "mnist",
                "shard_path": str((tmp_path / "train.npz").resolve()),
            },
        }
    )

    assert client.workload.profile == "image_classification"
    assert client.training_data.dataset == "mnist"

    aggregation_only = FLClientSettings.model_validate(
        {"workload": {"profile": "image_classification"}}
    )
    assert aggregation_only.training_data is None

    with pytest.raises(ValidationError, match="must use the local source"):
        FLClientSettings.model_validate(
            {
                "workload": {"profile": "image_classification"},
                "training_data": {"collection_trigger": "consumer_subscription"},
            }
        )
    with pytest.raises(ValidationError, match="requires consumer_subscription"):
        FLClientSettings.model_validate(
            {
                "training_data": {
                    "collection_trigger": "local",
                    "dataset": "cifar10",
                    "shard_path": str((tmp_path / "train.npz").resolve()),
                },
            }
        )


def test_load_settings_resolves_local_image_shard_path(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        """
federated_learning:
  client:
    workload:
      profile: image_classification
    training_data:
      collection_trigger: local
      dataset: cifar10
      shard_path: datasets/client-01.npz
""".strip(),
        encoding="utf-8",
    )

    settings = load_settings(config)

    assert settings.federated_learning.client is not None
    assert settings.federated_learning.client.training_data.shard_path == (
        tmp_path / "datasets" / "client-01.npz"
    )


TOPOLOGY = {"config_file": "/topology/hierarchy.yaml"}
CLIENT_PAYLOAD = {"training_data": {"collection_trigger": "consumer_subscription"}}
DEGRADATION_NONE = {"trigger": "degradation", "topology": "none"}
API_FILE = {"trigger": "api", "topology": "file"}


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        pytest.param({"server": {}}, "requires orchestration", id="server-only"),
        pytest.param(
            {"server": {}, "topology": TOPOLOGY},
            "requires orchestration",
            id="topology-without-orchestration",
        ),
        pytest.param(
            {"server": {}, "client": CLIENT_PAYLOAD, "topology": TOPOLOGY},
            "requires federated_learning.orchestration",
            id="branch-with-topology",
        ),
        pytest.param(
            {"client": CLIENT_PAYLOAD, "orchestration": DEGRADATION_NONE},
            "requires server",
            id="orchestration-without-server",
        ),
        pytest.param(
            {
                "server": {},
                "orchestration": {"trigger": "degradation", "topology": "file"},
                "topology": TOPOLOGY,
            },
            "trigger 'degradation' with topology 'file' is not supported",
            id="degradation-with-file",
        ),
        pytest.param(
            {"server": {}, "orchestration": {"trigger": "api", "topology": "none"}},
            "trigger 'api' with topology 'none' is not supported",
            id="api-with-none",
        ),
        pytest.param(
            {"server": {}, "orchestration": DEGRADATION_NONE, "topology": TOPOLOGY},
            "topology 'none' must not configure federated_learning.topology",
            id="none-with-topology-file",
        ),
        pytest.param(
            {"server": {}, "orchestration": DEGRADATION_TRACKING_AREA, "topology": TOPOLOGY},
            "topology 'tracking_area' must not configure federated_learning.topology",
            id="tracking-area-with-topology-file",
        ),
        pytest.param(
            {
                "server": {},
                "orchestration": {"trigger": "api", "topology": "tracking_area"},
            },
            "trigger 'api' with topology 'tracking_area' is not supported",
            id="api-with-tracking-area",
        ),
        pytest.param(
            {
                "server": {"client_training": {"proximal_mu": 0.01}},
                "orchestration": DEGRADATION_NONE,
            },
            "client_training.proximal_mu is not read by orchestration topology 'none'",
            id="none-with-proximal-mu",
        ),
        pytest.param(
            {"server": {}, "orchestration": API_FILE},
            "topology 'file' requires federated_learning.topology",
            id="file-without-topology-file",
        ),
        pytest.param(
            {
                "server": {"client_training": {"epochs": 4}},
                "orchestration": API_FILE,
                "topology": TOPOLOGY,
            },
            "server.client_training is not read by orchestration topology 'file'",
            id="file-with-client-training",
        ),
        pytest.param(
            {
                "server": {"final_validation": {"enforce_performance_gate": True}},
                "orchestration": API_FILE,
                "topology": TOPOLOGY,
            },
            "server.final_validation is not read by orchestration trigger 'api'",
            id="api-with-final-validation",
        ),
        pytest.param(
            {"server": {"client_training": {"epochs": 4}}, "client": CLIENT_PAYLOAD},
            "server.client_training is not read by a Branch",
            id="branch-with-client-training",
        ),
        pytest.param(
            {"server": {"final_validation": {}}, "client": CLIENT_PAYLOAD},
            "server.final_validation is not read by a Branch",
            id="branch-with-final-validation",
        ),
    ],
)
def test_inconsistent_orchestration_fails_to_load(payload, message):
    with pytest.raises(ValidationError, match=message):
        FederatedLearningSettings.model_validate(payload)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            {
                "server": {"client_training": {"epochs": 4}, "final_validation": {}},
                "orchestration": DEGRADATION_NONE,
            },
            id="degradation-reads-epochs-and-final-validation",
        ),
        pytest.param(
            {
                "server": {
                    "client_training": {"epochs": 4, "proximal_mu": 0.01},
                    "final_validation": {},
                },
                "orchestration": DEGRADATION_TRACKING_AREA,
            },
            id="tracking-area-reads-epochs-and-proximal-mu",
        ),
        pytest.param(
            {"server": {}, "orchestration": API_FILE, "topology": TOPOLOGY},
            id="api-with-topology-file",
        ),
        pytest.param({"server": {}, "client": CLIENT_PAYLOAD}, id="branch"),
    ],
)
def test_consistent_orchestration_loads(payload):
    FederatedLearningSettings.model_validate(payload)


DEGRADATION = {"server": {}, "orchestration": DEGRADATION_NONE}


@pytest.mark.parametrize("orchestration", [DEGRADATION_NONE, DEGRADATION_TRACKING_AREA])
def test_a_degradation_waits_only_when_configured(orchestration):
    def delay(values: dict) -> int:
        payload = {"server": {}, "orchestration": values}
        return FederatedLearningSettings.model_validate(payload).orchestration.trigger_delay_seconds

    assert delay(orchestration) == 0
    assert delay({**orchestration, "trigger_delay_seconds": 300}) == 300


@pytest.mark.parametrize(
    ("orchestration", "seconds", "message"),
    [
        pytest.param(API_FILE, 0, "not read by orchestration trigger 'api'", id="api"),
        pytest.param(DEGRADATION_NONE, -1, "greater than or equal to 0", id="negative"),
    ],
)
def test_a_trigger_delay_that_is_not_read_or_negative_is_refused(orchestration, seconds, message):
    payload = {
        "server": {},
        "orchestration": {**orchestration, "trigger_delay_seconds": seconds},
    }
    if orchestration is API_FILE:
        payload["topology"] = TOPOLOGY

    with pytest.raises(ValidationError, match=message):
        FederatedLearningSettings.model_validate(payload)


def test_training_split_settings_default_to_the_oldest_rows_and_all_of_them():
    defaults = FLClientSettings(training_data={"collection_trigger": "consumer_subscription"})

    assert defaults.training.validation_split == "oldest"
    assert defaults.training.training_window_seconds is None
    for values in ({"validation_split": "newest"}, {"training_window_seconds": 0}):
        with pytest.raises(ValidationError):
            FittingSettings(**values)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"server": {}, "orchestration": {"mode": "flat"}}, id="mode"),
        pytest.param(
            {**DEGRADATION, "orchestration": {**DEGRADATION_NONE, "mode": "flat"}},
            id="mode-beside-the-new-keys",
        ),
        pytest.param(
            {
                **DEGRADATION,
                "orchestration": {**DEGRADATION_NONE, "participant_source": "monitor_scopes"},
            },
            id="participant_source",
        ),
        pytest.param({**DEGRADATION, "training_trigger": {}}, id="training_trigger"),
        pytest.param(
            {**DEGRADATION, "lifecycle": {"tombstone_ttl_seconds": 1}}, id="tombstone_ttl"
        ),
        pytest.param(
            {
                "server": {},
                "orchestration": API_FILE,
                "topology": {"strategy": "static", **TOPOLOGY},
            },
            id="topology.strategy",
        ),
        pytest.param(
            {**DEGRADATION, "server": {"max_active_processes": 1}}, id="max_active_processes"
        ),
        pytest.param({**DEGRADATION, "server": {"cleanup": {}}}, id="cleanup"),
    ],
)
def test_keys_derived_from_the_orchestration_are_not_configurable(payload):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        FederatedLearningSettings.model_validate(payload)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"runtime": {"mode": "federated"}}, id="runtime"),
        pytest.param({"adrf": {"mode": "configured"}}, id="adrf.mode"),
        pytest.param(
            {"adrf": {"configured_endpoint": "http://adrf.example:9888"}},
            id="adrf.configured_endpoint",
        ),
        pytest.param(
            {"adrf": {"configured_nf_instance_id": "x"}}, id="adrf.configured_nf_instance_id"
        ),
        pytest.param(
            {"dataset": {"retrieval_window_seconds": 60}}, id="dataset.retrieval_window_seconds"
        ),
        pytest.param({"notification": {"max_attempts": 3}}, id="notification.max_attempts"),
        pytest.param({"cutover": {"timeout_seconds": 60}}, id="cutover"),
        pytest.param({"publication": {"probe_attempts": 3}}, id="publication.probe_attempts"),
    ],
)
def test_unread_settings_are_not_configurable(payload):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Settings.model_validate(payload)


@pytest.mark.parametrize(
    "profile",
    [
        "fl-server.yaml",
        "fl-client.yaml",
        "fl-server-client.yaml",
        "fl-client-image-classification.yaml",
        "fl-server-hierarchy.yaml",
        "fl-server-tracking-area.yaml",
    ],
)
def test_tracked_engine_profiles_are_valid(profile):
    path = Path(__file__).parents[1] / "config" / profile

    assert load_settings(path)


GO_REQUEST_TIMEOUT_SECONDS = 35
TIMEOUTS_VIA_GO = [
    "containing_nwdaf.request_timeout_seconds",
    "notification.request_timeout_seconds",
    "model_monitor.request_timeout_seconds",
    "model_monitor.discovery_timeout_seconds",
    "adrf.discovery_timeout_seconds",
    "adrf.request_timeout_seconds",
    "publication.request_timeout_seconds",
    "dataset.fetch_timeout_seconds",
    "federated_learning.request_timeout_seconds",
]


def _setting(settings: Settings, dotted: str) -> float:
    value = settings
    for name in dotted.split("."):
        value = getattr(value, name)
    return value


@pytest.mark.parametrize("dotted", TIMEOUTS_VIA_GO)
def test_default_timeouts_via_go_exceed_go_request_timeout(dotted):
    defaults = Settings(federated_learning=FederatedLearningSettings(client=CLIENT))

    assert _setting(defaults, dotted) > GO_REQUEST_TIMEOUT_SECONDS


@pytest.mark.parametrize("dotted", TIMEOUTS_VIA_GO)
@pytest.mark.parametrize(
    "profile",
    sorted(path.name for path in (Path(__file__).parents[1] / "config").glob("*.yaml")),
)
def test_tracked_profile_timeouts_via_go_exceed_go_request_timeout(profile, dotted):
    loaded = load_settings(Path(__file__).parents[1] / "config" / profile)

    assert _setting(loaded, dotted) > GO_REQUEST_TIMEOUT_SECONDS


def test_tracked_hierarchy_profile_references_a_valid_topology():
    path = Path(__file__).parents[1] / "config" / "fl-server-hierarchy.yaml"
    loaded = load_settings(path)

    assert loaded.federated_learning.topology is not None
    planner = StaticTopology.load(loaded.federated_learning.topology.config_file)
    assignment = planner.build(root_nf_instance_id="00000000-0000-4000-8000-000000000001")
    assert len(assignment.branch_groups) == 1


def test_tracked_single_layer_topology_has_leaves_directly_under_the_root():
    path = Path(__file__).parents[1] / "config" / "topology" / "single-layer-topology.yaml"
    assignment = StaticTopology.load(path).build(
        root_nf_instance_id="00000000-0000-4000-8000-000000000001"
    )

    assert all(not group.branches for group in assignment.branch_groups)
    assert assignment.on_branch_failure is None
    assert sum(len(group.leaves) for group in assignment.branch_groups) >= 2


def test_removed_flat_training_and_fl_role_keys_are_rejected():
    with pytest.raises(ValidationError):
        Settings.model_validate({"training": {"epochs": 1}})
    with pytest.raises(ValidationError):
        FederatedLearningSettings.model_validate({"round_count": 2})


def test_load_settings_resolves_topology_from_main_config_directory(tmp_path, monkeypatch):
    config_directory = tmp_path / "deployment"
    topology_directory = config_directory / "topology"
    topology_directory.mkdir(parents=True)
    topology_path = topology_directory / "hierarchy.yaml"
    topology_path.write_text(
        "version: 1\nadmission:\n  mode: complete_required\n",
        encoding="utf-8",
    )
    config_path = config_directory / "mtlf.yaml"
    config_path.write_text(
        """
federated_learning:
  server: {}
  orchestration:
    trigger: api
    topology: file
  topology:
    config_file: ./topology/hierarchy.yaml
""".strip(),
        encoding="utf-8",
    )
    unrelated_directory = tmp_path / "unrelated"
    unrelated_directory.mkdir()
    monkeypatch.chdir(unrelated_directory)

    loaded = load_settings(config_path)

    assert loaded.federated_learning.topology is not None
    assert loaded.federated_learning.topology.config_file == topology_path.resolve()
