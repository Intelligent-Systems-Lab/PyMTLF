import gzip
import hashlib
import io
import json
import logging
import os
import shutil
import tarfile
import tempfile
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from urllib.parse import quote

import numpy as np
import torch

from py_mtlf.clients.artifacts import ArtifactDownloader
from py_mtlf.config import ArtifactSettings, FederatedLearningSettings
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.artifacts import (
    FLArtifactContract,
    FLArtifactContractError,
    validate_fl_artifact_manifest,
)
from py_mtlf.core.fl_hierarchy import normalize_plan_id
from py_mtlf.core.trainer import LoadedBundle
from py_mtlf.core.workloads import (
    IMAGE_CLASSIFICATION_EVENT,
    WorkloadProfile,
    required_bundle_files,
    validate_image_manifest,
    workload_profile,
)
from py_mtlf.models import SHA256_PATTERN, ModelIdentity

logger = logging.getLogger(__name__)


class FLWorkspaceError(RuntimeError):
    pass


class FLArtifactIntegrityError(FLWorkspaceError):
    pass


@dataclass(frozen=True)
class FLWorkspaceArtifact:
    process_id: str
    participant_id: str
    round_indicator: int
    role: str
    digest: str
    path: Path
    url: str
    manifest: dict[str, object]
    contract: FLArtifactContract


@dataclass(frozen=True)
class ValidatedArchive:
    manifest: dict[str, object]
    contract: FLArtifactContract | None


@dataclass(frozen=True)
class DownloadedArchive:
    metadata: ArtifactMetadata
    validated: ValidatedArchive


class FLArtifactReader:
    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream

    def iter_bytes(self, chunk_size: int = 64 * 1024) -> Iterator[bytes]:
        try:
            while chunk := self._stream.read(chunk_size):
                yield chunk
        finally:
            self._stream.close()


class FLWorkspace:
    def __init__(
        self,
        settings: FederatedLearningSettings,
        artifact_settings: ArtifactSettings,
        base_url: str,
        downloader: ArtifactDownloader,
    ) -> None:
        self._settings = settings
        self._artifact_settings = artifact_settings
        self._base_url = base_url.rstrip("/")
        self._root = settings.workspace_root
        self._downloader = downloader
        self._lock = threading.RLock()
        self._owned_directories: dict[str, set[Path]] = {}

    def open(self) -> None:
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            for child in tuple(self._root.iterdir()):
                self._delete_direct_child(child)
        except (OSError, FLWorkspaceError) as error:
            raise FLWorkspaceError("FL workspace startup cleanup failed") from error
        with self._lock:
            self._owned_directories.clear()

    def download(
        self,
        url: str,
        process_id: str,
        label: str,
        *,
        owner_plan_id: str | None = None,
    ) -> ArtifactMetadata:
        return self.download_archive(
            url,
            process_id,
            label,
            owner_plan_id=owner_plan_id,
        ).metadata

    def download_archive(
        self,
        url: str,
        process_id: str,
        label: str,
        *,
        owner_plan_id: str | None = None,
    ) -> DownloadedArchive:
        expected_digest = _artifact_url_digest(url)

        def verify(digest: str, size: int) -> None:
            if size == 0:
                raise RuntimeError("FL artifact download is empty")
            if digest != expected_digest:
                raise FLArtifactIntegrityError(
                    "FL artifact downloaded archive digest does not match URL"
                )

        return self._download(url, process_id, label, owner_plan_id, verify)

    def download_adrf_archive(
        self,
        url: str,
        process_id: str,
        label: str,
        *,
        expected_size: int,
        owner_plan_id: str | None = None,
    ) -> DownloadedArchive:
        """Download an ADRF-owned URL whose path does not expose the source digest."""
        if expected_size <= 0 or expected_size > self._artifact_settings.max_compressed_bytes:
            raise RuntimeError("ADRF model size is outside the configured limit")

        def verify(digest: str, size: int) -> None:
            if size != expected_size:
                raise FLArtifactIntegrityError(
                    "ADRF model artifact size does not match the store record"
                )

        return self._download(url, process_id, label, owner_plan_id, verify)

    def _download(
        self,
        url: str,
        process_id: str,
        label: str,
        owner_plan_id: str | None,
        verify: Callable[[str, int], None],
    ) -> DownloadedArchive:
        """Stream url into the workspace, verify its digest and size, and validate the bundle."""
        allowed = set(self._settings.artifact_download.allowed_origins)
        if allowed and _origin(url) not in allowed:
            raise RuntimeError("FL artifact origin is not allowed")
        directory = self._root / _safe(process_id) / "downloads"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{_safe(label)}.tar.gz"
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{_safe(label)}.",
            suffix=".tar.gz",
            dir=directory,
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        digest = hashlib.sha256()
        size = 0
        try:
            with self._downloader.open(url) as (status_code, chunks):
                if status_code != 200:
                    raise RuntimeError(f"FL artifact download failed with {status_code}")
                with temporary.open("wb") as output:
                    for chunk in chunks:
                        size += len(chunk)
                        if size > self._artifact_settings.max_compressed_bytes:
                            raise RuntimeError("FL artifact download exceeds the configured limit")
                        digest.update(chunk)
                        output.write(chunk)
            verify(digest.hexdigest(), size)
            validated = self._validate_archive(temporary)
            os.replace(temporary, path)
        except Exception:
            temporary.unlink(missing_ok=True)
            _remove_empty_download_parent(temporary, self._root)
            raise
        artifact = ArtifactMetadata(
            key=digest.hexdigest(),
            size_bytes=size,
            path=path,
            url=url,
        )
        if owner_plan_id is not None:
            self._register_owned_directory(owner_plan_id, directory.parent)
        return DownloadedArchive(metadata=artifact, validated=validated)

    def release_plan(self, plan_id: str) -> None:
        normalized = normalize_plan_id(plan_id)
        plan_directory = self._direct_child(normalized)
        with self._lock:
            directories = self._owned_directories.pop(normalized, set())
        directories.add(plan_directory)
        failed = False
        for directory in directories:
            try:
                self._delete_direct_child(directory)
            except (OSError, FLWorkspaceError):
                # A local file that cannot be deleted is logged; it is not retried.
                logger.warning("FL workspace cleanup failed path=%s", directory, exc_info=True)
                failed = True
        if failed:
            raise FLWorkspaceError("FL plan workspace release failed")

    def _validate_archive(self, path: Path) -> ValidatedArchive:
        extracted = 0
        names = set()
        manifest_bytes: bytes | None = None
        try:
            with tarfile.open(path, "r:gz") as archive:
                members = archive.getmembers()
                if len(members) > self._artifact_settings.max_entries:
                    raise FLArtifactIntegrityError("FL artifact has too many entries")
                for member in members:
                    if (
                        not member.isreg()
                        or "/" in member.name
                        or member.name.startswith(".")
                        or member.name in names
                    ):
                        raise FLArtifactIntegrityError("FL artifact contains an unsafe entry")
                    names.add(member.name)
                    extracted += member.size
                    if member.size > self._artifact_settings.max_single_file_bytes:
                        raise FLArtifactIntegrityError(
                            "FL artifact entry exceeds the configured limit"
                        )
                    if extracted > self._artifact_settings.max_extracted_bytes:
                        raise FLArtifactIntegrityError(
                            "FL artifact exceeds the extracted size limit"
                        )
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise FLArtifactIntegrityError("FL artifact entry cannot be read")
                    content = stream.read(self._artifact_settings.max_single_file_bytes + 1)
                    if len(content) != member.size:
                        raise FLArtifactIntegrityError(
                            "FL artifact entry size does not match archive metadata"
                        )
                    if member.name == "config.json":
                        manifest_bytes = content
        except (OSError, tarfile.TarError) as error:
            raise FLArtifactIntegrityError(
                "FL artifact is not a valid gzip tar archive"
            ) from error
        manifest = _validated_manifest(manifest_bytes)
        try:
            expected_files = required_bundle_files(manifest)
        except ValueError as error:
            raise FLArtifactContractError(str(error)) from error
        if names != expected_files:
            missing = sorted(expected_files - names)
            unexpected = sorted(names - expected_files)
            raise FLArtifactIntegrityError(
                f"FL artifact file set is invalid; missing={missing}, unexpected={unexpected}"
            )
        role = manifest.get("artifact_role")
        if role is None:
            try:
                ModelIdentity.model_validate(manifest["model_identity"])
            except (KeyError, ValueError) as error:
                raise FLArtifactContractError(
                    "completed FL input model identity is invalid"
                ) from error
            return ValidatedArchive(manifest=manifest, contract=None)
        try:
            contract = validate_fl_artifact_manifest(manifest)
        except ValueError as error:
            raise FLArtifactContractError("FL artifact role contract is invalid") from error
        return ValidatedArchive(manifest=manifest, contract=contract)

    def publish(
        self,
        *,
        process_id: str,
        participant_id: str,
        round_indicator: int,
        role: str,
        base: LoadedBundle,
        model: torch.nn.Module,
        metadata: dict[str, object],
        owner_plan_id: str | None = None,
    ) -> FLWorkspaceArtifact:
        components = _model_components(base, model)
        manifest = _round_manifest(base, metadata)
        contract = validate_fl_artifact_manifest(manifest)
        files = {"config.json": _manifest_bytes(manifest), **components}

        directory = (
            self._root
            / _safe(process_id)
            / _safe(participant_id)
            / str(round_indicator)
            / _safe(role)
        )
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                temp = Path(temporary)
                candidate = temp / "artifact.tar.gz"
                _write_bundle(candidate, files)
                digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
                destination = directory / f"{digest}.tar.gz"
                if destination.exists():
                    if _hash_file(destination) != digest:
                        raise FLArtifactIntegrityError(
                            "existing FL artifact publication conflicts with digest"
                        )
                else:
                    os.replace(candidate, destination)
        except (OSError, tarfile.TarError) as error:
            raise FLWorkspaceError(
                "FL artifact publication workspace operation failed"
            ) from error
        if owner_plan_id is not None:
            self._register_owned_directory(owner_plan_id, directory.parents[2])
        url = (
            f"{self._base_url}/internal/v1/fl-artifacts/{quote(_safe(process_id))}/"
            f"{quote(_safe(participant_id))}/{round_indicator}/{quote(_safe(role))}/{digest}"
        )
        return FLWorkspaceArtifact(
            process_id=process_id,
            participant_id=participant_id,
            round_indicator=round_indicator,
            role=role,
            digest=digest,
            path=destination,
            url=url,
            manifest=manifest,
            contract=contract,
        )

    def publish_round_input(
        self,
        *,
        process_id: str,
        server_nf_instance_id: str,
        round_indicator: int,
        base: LoadedBundle,
        epochs: int,
        owner_plan_id: str | None = None,
    ) -> FLWorkspaceArtifact:
        return self.publish(
            process_id=process_id,
            participant_id=server_nf_instance_id,
            round_indicator=round_indicator,
            role="ROUND_INPUT",
            base=base,
            model=base.model,
            owner_plan_id=owner_plan_id,
            metadata={
                "artifact_role": "ROUND_INPUT",
                "fl_metadata": {
                    "ml_corre_id": process_id,
                    "round_ind": round_indicator,
                    "client_training": {"epochs": epochs},
                },
            },
        )

    def open_artifact(
        self,
        process_id: str,
        participant_id: str,
        round_indicator: int,
        role: str,
        digest: str,
    ) -> FLArtifactReader | None:
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            return None
        path = (
            self._root
            / _safe(process_id)
            / _safe(participant_id)
            / str(round_indicator)
            / _safe(role)
            / f"{digest}.tar.gz"
        )
        try:
            return FLArtifactReader(path.open("rb"))
        except OSError:
            return None

    def _register_owned_directory(self, plan_id: str, directory: Path) -> None:
        normalized = normalize_plan_id(plan_id)
        with self._lock:
            self._owned_directories.setdefault(normalized, set()).add(directory)

    def _direct_child(self, name: str) -> Path:
        child = (self._root / name).resolve()
        root = self._root.resolve()
        if child.parent != root:
            raise FLWorkspaceError("FL workspace path is not a direct child")
        return child

    def _delete_direct_child(self, child: Path) -> None:
        direct_child = self._direct_child(child.name)
        if child.resolve() != direct_child:
            raise FLWorkspaceError("FL workspace cleanup target is not a direct child")
        if direct_child.is_dir():
            shutil.rmtree(direct_child)
        else:
            direct_child.unlink(missing_ok=True)


def _model_components(base: LoadedBundle, model: torch.nn.Module) -> dict[str, bytes]:
    """The model source and the weights of model, plus the scaler the base bundle carries."""
    weights = np.empty(len(model.state_dict()), dtype=object)
    weights[:] = [value.detach().cpu().numpy() for value in model.state_dict().values()]
    weights_stream = io.BytesIO()
    np.save(weights_stream, weights, allow_pickle=True)
    components = {
        "model.py": base.model_source,
        "model.npy": weights_stream.getvalue(),
    }
    if "scaler.pkl" in required_bundle_files(base.manifest):
        if not base.scaler_source:
            raise RuntimeError("FL base bundle has no preserved scaler source")
        components["scaler.pkl"] = base.scaler_source
    return components


def _round_manifest(base: LoadedBundle, metadata: dict[str, object]) -> dict[str, object]:
    """The base manifest with the FL role, metadata and identity replaced by metadata."""
    manifest = dict(base.manifest)
    for key in ("artifact_role", "fl_metadata", "model_identity", "result_type"):
        manifest.pop(key, None)
    manifest.update(metadata)
    return manifest


def _manifest_bytes(manifest: dict[str, object]) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def _write_bundle(path: Path, files: dict[str, bytes]) -> None:
    with (
        path.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive,
    ):
        for name in sorted(files):
            content = files[name]
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mtime = 0
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(content))


def _origin(url: str) -> str:
    from urllib.parse import urlsplit

    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise RuntimeError("FL artifact URL is invalid")
    if parsed.username or parsed.password or parsed.fragment:
        raise RuntimeError("FL artifact URL contains unsupported components")
    try:
        parsed_port = parsed.port
    except ValueError as error:
        raise RuntimeError("FL artifact URL has an invalid port") from error
    port = f":{parsed_port}" if parsed_port else ""
    hostname = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    return f"{parsed.scheme}://{hostname}{port}"


def _artifact_url_digest(url: str) -> str:
    from urllib.parse import urlsplit

    parsed = urlsplit(url)
    if parsed.query or parsed.fragment:
        raise RuntimeError("FL artifact URL contains unsupported components")
    digest = parsed.path.rsplit("/", 1)[-1]
    if not SHA256_PATTERN.fullmatch(digest):
        raise RuntimeError("FL artifact URL has an invalid digest")
    return digest


def _safe(value: str) -> str:
    value = value.strip()
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    if not value or any(char not in allowed for char in value):
        raise RuntimeError("FL workspace identifier is invalid")
    return value


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _remove_empty_download_parent(path: Path, workspace_root: Path) -> None:
    parent = path.parent
    process_directory = parent.parent
    for candidate in (parent, process_directory):
        if candidate == workspace_root:
            break
        try:
            candidate.rmdir()
        except OSError:
            break


def _validated_manifest(manifest_bytes: bytes | None) -> dict[str, object]:
    if manifest_bytes is None:
        raise FLArtifactIntegrityError("FL artifact is missing config.json")
    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FLArtifactContractError("FL artifact config.json is invalid") from error
    if not isinstance(manifest, dict):
        raise FLArtifactContractError("FL artifact config.json must contain an object")
    unsupported = sorted(
        field for field in ("bundle_schema_version", "file_digests") if field in manifest
    )
    if unsupported:
        raise FLArtifactContractError(f"unsupported manifest field: {unsupported[0]}")
    try:
        profile = workload_profile(manifest)
    except ValueError as error:
        raise FLArtifactContractError(str(error)) from error
    _check_common_manifest_fields(manifest)
    if profile is WorkloadProfile.UE_COMMUNICATION_FORECASTING:
        _check_traffic_manifest(manifest)
    else:
        _check_image_manifest(manifest)
    return manifest


def _check_common_manifest_fields(manifest: dict[str, object]) -> None:
    if (
        not isinstance(manifest.get("model_interoperability"), str)
        or not manifest["model_interoperability"].strip()
    ):
        raise FLArtifactContractError("FL artifact model_interoperability is required")
    if not isinstance(manifest.get("runtime_compatibility"), dict):
        raise FLArtifactContractError("FL artifact runtime_compatibility is required")
    if not isinstance(manifest.get("model"), dict):
        raise FLArtifactContractError("FL artifact model contract is required")
    if not isinstance(manifest.get("inference"), dict):
        raise FLArtifactContractError("FL artifact inference contract is required")


def _check_traffic_manifest(manifest: dict[str, object]) -> None:
    if not isinstance(manifest.get("analytics_event"), str) or not manifest["analytics_event"]:
        raise FLArtifactContractError("FL artifact analytics_event is required")
    expected_names = {
        manifest.get("MODEL_SCRIPT"),
        manifest.get("MODEL_PATH"),
        manifest.get("SCALER_PATH"),
    }
    if expected_names != {"model.py", "model.npy", "scaler.pkl"}:
        raise FLArtifactContractError("FL artifact component filenames are invalid")


def _check_image_manifest(manifest: dict[str, object]) -> None:
    if manifest.get("analytics_event") != IMAGE_CLASSIFICATION_EVENT:
        raise FLArtifactContractError(
            f"image classification artifact requires {IMAGE_CLASSIFICATION_EVENT}"
        )
    if (
        manifest.get("MODEL_SCRIPT") != "model.py"
        or manifest.get("MODEL_PATH") != "model.npy"
        or "SCALER_PATH" in manifest
    ):
        raise FLArtifactContractError("FL artifact component filenames are invalid")
    try:
        validate_image_manifest(manifest)
    except ValueError as error:
        raise FLArtifactContractError(str(error)) from error
