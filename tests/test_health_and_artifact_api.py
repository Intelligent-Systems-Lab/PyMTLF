import hashlib
from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from nwdaf_context import context_client

from py_mtlf.app import create_app, create_external_app
from py_mtlf.core.fl_workspace import FLWorkspaceError


def test_health_is_ready_after_startup(settings):
    with TestClient(
        create_app(
            settings,
            nwdaf_context_client=context_client(),
        )
    ) as client:
        assert client.get("/health/live").status_code == 404
        assert client.post("/internal/v1/sync", json={}).status_code == 404
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    UUID(response.json()["processInstanceId"])


def test_app_supports_repeated_startup_and_shutdown(settings):
    app = create_app(
        settings,
        nwdaf_context_client=context_client(),
    )

    for _ in range(2):
        with TestClient(app) as client:
            assert client.get("/health/ready").status_code == 200


def test_new_app_lifetime_uses_fresh_backend_process_instance_id(settings):
    first = create_app(
        settings,
        nwdaf_context_client=context_client(),
    )
    with TestClient(first) as client:
        first_id = client.get("/health/ready").json()["processInstanceId"]

    second = create_app(
        settings,
        nwdaf_context_client=context_client(),
    )
    with TestClient(second) as client:
        second_id = client.get("/health/ready").json()["processInstanceId"]

    assert first_id != second_id


def test_workspace_startup_cleanup_failure_prevents_app_startup(settings):
    stale = settings.federated_learning.workspace_root / "stale" / "artifact"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    app = create_app(
        settings,
        nwdaf_context_client=context_client(),
    )
    app.state.fl_workspace._delete_direct_child = Mock(side_effect=OSError("busy"))

    with (
        pytest.raises(FLWorkspaceError, match="startup cleanup failed"),
        TestClient(app),
    ):
        pass


def test_readiness_detects_artifact_storage_failure(settings, monkeypatch):
    app = create_app(
        settings,
        nwdaf_context_client=context_client(),
    )
    with TestClient(app) as client:

        def fail_probe():
            raise OSError("storage unavailable")

        monkeypatch.setattr(app.state.artifacts, "probe", fail_probe)
        response = client.get("/health/ready")

    assert response.status_code == 503
    UUID(response.json()["processInstanceId"])
    assert response.json()["artifacts"] == "unavailable"
    assert "database" not in response.json()
    assert "reconciliation" not in response.json()


def test_readiness_does_not_depend_on_the_containing_go_nwdaf(settings):
    # The harness waits for /health/ready before Go is asked anything (D24).
    with TestClient(create_app(settings)) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_artifact_get_has_immutable_integrity_headers(settings, bundle_path):
    app = create_app(settings)
    with TestClient(app) as internal, TestClient(create_external_app(app)) as external:
        metadata = app.state.artifacts.publish(bundle_path)
        response = external.get(f"/internal/v1/artifacts/{metadata.key}")
        not_internal = internal.get(f"/internal/v1/artifacts/{metadata.key}")

    # Downloads are served only by the external listener, at its base_url.
    assert not_internal.status_code == 404
    assert metadata.url == (
        f"{settings.external_server.base_url}/internal/v1/artifacts/{metadata.key}"
    )
    assert response.status_code == 200
    assert response.content == bundle_path.read_bytes()
    assert response.headers["content-length"] == str(metadata.size_bytes)
    assert response.headers["content-type"] == "application/gzip"
    assert response.headers["etag"] == f'"sha256:{metadata.key}"'
    assert "x-artifact-sha256" not in response.headers
    assert "immutable" in response.headers["cache-control"]


def test_unknown_and_malformed_artifact_keys_are_not_found(settings):
    app = create_app(settings)
    with TestClient(app), TestClient(create_external_app(app)) as client:
        unknown = client.get("/internal/v1/artifacts/" + "a" * 64)
        malformed = client.get("/internal/v1/artifacts/not-a-digest")

    assert unknown.status_code == 404
    assert unknown.json()["code"] == "ARTIFACT_NOT_FOUND"
    assert malformed.status_code == 404
    assert malformed.json()["code"] == "ARTIFACT_NOT_FOUND"


def test_fl_round_artifact_uses_existing_serving_route(settings, bundle_path):
    content = bundle_path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    process_id = "11111111-1111-4111-8111-111111111111"
    participant_id = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    role = "ROUND_INPUT"
    path = (
        settings.federated_learning.workspace_root
        / process_id
        / participant_id
        / "0"
        / role
        / f"{digest}.tar.gz"
    )
    app = create_app(settings)
    with TestClient(app), TestClient(create_external_app(app)) as client:
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
        response = client.get(
            f"/internal/v1/fl-artifacts/{process_id}/{participant_id}/0/{role}/{digest}"
        )

    assert response.status_code == 200
    assert response.content == content
    assert "x-artifact-sha256" not in response.headers
    assert response.headers["etag"] == f'"sha256:{digest}"'


def test_contract_only_routes_are_not_registered(settings):
    with TestClient(create_app(settings)) as client:
        assert client.post("/internal/v1/accuracy-reports", json={}).status_code == 404
        assert client.post("/internal/v1/model-apply-results", json={}).status_code == 404
        assert client.post("/internal/v1/data-source-selection", json={}).status_code == 404
