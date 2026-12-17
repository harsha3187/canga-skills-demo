"""Register a checked creditcard.csv once, as the Azure ML file asset creditcardfraud version 1.

`register_validated_csv` never trusts the ingest report alone (D-31). It reads the stored CSV
again, checks it fully, and requires its bytes to equal the version 3 digest pinned in code (D-33).
An existing version 1 is reused only if its stored bytes still have that digest. Anything else is
refused, because a new version needs the owner's approval and a reviewed code change (D-32).

Azure is reached only through the injected `DataAssets`. `AzureMLDataAssets` is the real adapter.
It imports the Azure SDK inside its methods, so CI never needs it. Messages name the asset, the
step and checksums only, never a storage account, a URI or an exception's text. An Azure SDK error
inside the adapter becomes `AzureCallFailed`, which names only the step and the error's type, for
example `reading the stored CSV failed (HttpResponseError)`.
"""

import io
import re
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Literal, Protocol

from fraud_detection.ingestion.source import (
    ASSET_NAME,
    ASSET_VERSION,
    ATTRIBUTION,
    KAGGLE_HANDLE,
    KAGGLE_V3,
    KAGGLE_V3_SHA256,
    KAGGLE_VERSION,
    LICENSE,
    SOURCE_URL,
    ExpectedDataset,
)
from fraud_detection.ingestion.validation import ValidationReport, stream_sha256, validate_stream

DATASTORE = "workspaceblobstore"
# Public Azure. A sovereign cloud needs a reviewed change here.
STORAGE_SUFFIX = "core.windows.net"
URI_FORM = f"azureml://datastores/{DATASTORE}/paths/<path>.csv"
_URI = re.compile(rf"azureml://datastores/{DATASTORE}/paths/([A-Za-z0-9._/-]+\.csv)", re.ASCII)
_LONG_URI = re.compile(
    r"azureml://subscriptions/([^/]+)/resourcegroups/([^/]+)/workspaces/([^/]+)/datastores/(.+)",
    re.ASCII | re.IGNORECASE,
)
_READ_BUFFER = 1024 * 1024


class RegistrationRefused(Exception):
    """Registration stopped before anything was created. The message is safe to show."""


class AssetConflict(Exception):
    """Azure ML refused to create the version: it already exists, or its path cannot change."""


class AzureCallFailed(Exception):
    """An Azure SDK call failed. The message names only the step and the error's type."""


_SAFE_ERRORS = (RegistrationRefused, AssetConflict, AzureCallFailed)
_READING = "reading the stored CSV"


@contextmanager
def _azure_step(step: str) -> Iterator[None]:
    """Replace an Azure SDK error with an AzureCallFailed that names only the step and its type.

    Azure's error text often names the subscription, resource group and workspace, for example in
    the scope of a missing role. It is raised `from None`, so a printed traceback leaves it out too.
    This module's own errors already have safe messages and pass through.
    """
    try:
        yield
    except _SAFE_ERRORS:
        raise
    except Exception as error:
        raise AzureCallFailed(f"{step} failed ({type(error).__name__})") from None


@contextmanager
def _entered(client: Any, step: str) -> Iterator[Any]:
    """Use an SDK client as a context manager, with _azure_step around its entry and its exit."""
    with _azure_step(step):
        entered = client.__enter__()
    try:
        yield entered
    finally:
        with _azure_step(step):
            client.__exit__(None, None, None)


@dataclass(frozen=True)
class AssetRecord:
    name: str
    version: str
    path: str
    asset_type: str
    tags: Mapping[str, str] = field(default_factory=dict)
    properties: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Registration:
    action: Literal["created", "reused"]
    asset: AssetRecord


class DataAssets(Protocol):
    def get(self, name: str, version: str) -> AssetRecord | None: ...

    def create(self, record: AssetRecord, description: str) -> AssetRecord: ...

    def open(self, uri: str) -> AbstractContextManager[BinaryIO]: ...


def blob_path(uri: str) -> str:
    """Return the path inside workspaceblobstore, or refuse a URI not in the one accepted form."""
    match = _URI.fullmatch(uri)
    if match is None or any(part in ("", ".", "..") for part in match.group(1).split("/")):
        raise RegistrationRefused(
            f"the CSV must be addressed as {URI_FORM}, with no empty, '.' or '..' path segments"
        )
    return match.group(1)


def _is_accepted_uri(uri: str) -> bool:
    try:
        blob_path(uri)
    except RegistrationRefused:
        return False
    return True


def _refuse_report(report: Mapping[str, Any], pinned: str) -> None:
    try:
        passed = report["passed"] is True
        handle = report["source"]["handle"]
        sha256 = report["file"]["sha256"]
    except (KeyError, TypeError):
        raise RegistrationRefused("the report is not an ingest report") from None
    if not passed:
        raise RegistrationRefused("the ingest report did not pass")
    if handle != KAGGLE_HANDLE:
        raise RegistrationRefused(f"the ingest report is not for {KAGGLE_HANDLE}")
    if not isinstance(sha256, str) or sha256.lower() != pinned:
        raise RegistrationRefused("the ingest report does not match the pinned version 3 digest")


def _check_candidate(
    assets: DataAssets,
    csv_uri: str,
    report: Mapping[str, Any],
    expected: ExpectedDataset,
    pinned: str,
) -> ValidationReport:
    with assets.open(csv_uri) as stream:
        checked = validate_stream(stream, expected)
    if not checked.passed:
        raise RegistrationRefused(
            f"the stored CSV fails validation ({checked.problem_count} problems);"
            " run the ingest again"
        )
    if checked.sha256 != pinned:
        raise RegistrationRefused("the stored CSV does not match the pinned version 3 digest")
    counts = report.get("counts") or {}
    if (checked.rows, checked.fraud_rows) != (counts.get("rows"), counts.get("fraud_rows")):
        raise RegistrationRefused("the stored CSV's row counts differ from the ingest report's")
    return checked


def _reuse(assets: DataAssets, existing: AssetRecord, pinned: str) -> Registration:
    label = f"{ASSET_NAME} version {ASSET_VERSION}"
    stored = existing.properties.get("sha256")
    if (
        existing.asset_type != "uri_file"
        or not _is_accepted_uri(existing.path)
        or not isinstance(stored, str)
    ):
        raise RegistrationRefused(
            f"{label} already exists but is not a checked {DATASTORE} file; a new version needs the"
            " owner's approval and a reviewed code change"
        )
    if stored.lower() != pinned:
        raise RegistrationRefused(
            f"{label} already holds different content; a new version needs the owner's approval"
            " and a reviewed code change"
        )
    with assets.open(existing.path) as stream:
        actual = stream_sha256(stream)
    if actual != pinned:
        raise RegistrationRefused(
            f"{label}: the registered file changed in storage and no longer matches its SHA-256"
        )
    return Registration("reused", existing)


def _new_record(report: Mapping[str, Any], checked: ValidationReport, csv_uri: str) -> AssetRecord:
    return AssetRecord(
        name=ASSET_NAME,
        version=ASSET_VERSION,
        path=csv_uri,
        asset_type="uri_file",
        properties={"sha256": checked.sha256, "size_bytes": str(checked.size_bytes)},
        tags={
            "sha256": checked.sha256,
            "source": KAGGLE_HANDLE,
            "kaggle_version": str(KAGGLE_VERSION),
            "license": LICENSE,
            "source_url": SOURCE_URL,
            "staging": str(report["source"].get("mode", "unknown")),
            "rows": str(checked.rows),
            "fraud_rows": str(checked.fraud_rows),
            "duplicate_rows": str(checked.duplicate_rows),
            "conflicting_label_groups": str(checked.conflicting_label_groups),
        },
    )


def register_validated_csv(
    assets: DataAssets,
    report: Mapping[str, Any],
    csv_uri: str,
    *,
    expected: ExpectedDataset = KAGGLE_V3,
    pinned_sha256: str | None = KAGGLE_V3_SHA256,
) -> Registration:
    """Register the CSV at csv_uri as creditcardfraud version 1, or reuse an identical one.

    Run it from the workflow driver after the ingest job completed, with the job's report.json and
    the URI of its data output's creditcard.csv. Raises RegistrationRefused when anything differs.
    """
    if pinned_sha256 is None:
        raise RegistrationRefused(
            "no version 3 digest is pinned in KAGGLE_V3_SHA256; pin it through a reviewed change"
            " first"
        )
    pinned = pinned_sha256.lower()
    _refuse_report(report, pinned)
    blob_path(csv_uri)
    checked = _check_candidate(assets, csv_uri, report, expected, pinned)

    existing = assets.get(ASSET_NAME, ASSET_VERSION)
    if existing is not None:
        return _reuse(assets, existing, pinned)
    record = _new_record(report, checked, csv_uri)
    try:
        created = assets.create(record, ATTRIBUTION)
    except AssetConflict:
        winner = assets.get(ASSET_NAME, ASSET_VERSION)
        if winner is None:
            raise
        return _reuse(assets, winner, pinned)
    if created.properties.get("sha256") != checked.sha256 or created.path != csv_uri:
        raise RegistrationRefused(
            f"Azure ML returned a different {ASSET_NAME} version {ASSET_VERSION} from the one sent"
        )
    return Registration("created", created)


class _ChunkReader(io.RawIOBase):
    """A read-only stream over an iterator of byte chunks, such as a blob download's chunks().

    Each chunk read is an Azure call, so an error while reading becomes an AzureCallFailed.
    """

    def __init__(self, chunks: Iterator[bytes], step: str) -> None:
        self._chunks = chunks
        self._step = step
        self._chunk = b""
        self._offset = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: memoryview) -> int:
        while self._offset >= len(self._chunk):
            with _azure_step(self._step):
                chunk = next(self._chunks, None)
            if chunk is None:
                return 0
            self._chunk, self._offset = chunk, 0
        size = min(len(buffer), len(self._chunk) - self._offset)
        buffer[:size] = self._chunk[self._offset : self._offset + size]
        self._offset += size
        return size


class AzureMLDataAssets:
    """`DataAssets` over an azure.ai.ml MLClient, and the credential the client was built with.

    An Azure SDK error in any of its calls reaches the caller as an AzureCallFailed, never with the
    SDK's own text.
    """

    def __init__(self, ml_client: Any, credential: Any) -> None:
        self._client = ml_client
        self._credential = credential

    def short_uri(self, uri: str) -> str:
        """Shorten a long-form azureml:// URI that names this client's workspace.

        Azure ML returns asset and job output paths in a long form that names the subscription,
        resource group and workspace. Only one that names this client's own workspace becomes
        `azureml://datastores/...`; any other URI is returned unchanged, and the URI rule refuses
        it.
        """
        match = _LONG_URI.fullmatch(uri)
        if match is None:
            return uri
        scope = (
            self._client.subscription_id,
            self._client.resource_group_name,
            self._client.workspace_name,
        )
        if tuple(part.lower() for part in match.groups()[:3]) != tuple(
            str(part).lower() for part in scope
        ):
            return uri
        return f"azureml://datastores/{match.group(4)}"

    def _record(self, data: Any) -> AssetRecord:
        return AssetRecord(
            name=str(data.name),
            version=str(data.version),
            path=self.short_uri(str(data.path)),
            asset_type=str(data.type),
            tags=dict(data.tags or {}),
            properties=dict(data.properties or {}),
        )

    def get(self, name: str, version: str) -> AssetRecord | None:
        from azure.core.exceptions import ResourceNotFoundError

        with _azure_step(f"looking up {name} version {version}"):
            try:
                data = self._client.data.get(name=name, version=version)
            except ResourceNotFoundError:
                return None
        return self._record(data)

    def create(self, record: AssetRecord, description: str) -> AssetRecord:
        from azure.ai.ml.entities import Data
        from azure.ai.ml.exceptions import AssetPathException
        from azure.core.exceptions import ResourceExistsError

        label = f"{record.name} version {record.version}"
        with _azure_step(f"creating {label}"):
            entity = Data(
                name=record.name,
                version=record.version,
                type=record.asset_type,
                path=record.path,
                description=description,
                tags=dict(record.tags),
                properties=dict(record.properties),
            )
            try:
                created = self._client.data.create_or_update(entity)
            except (ResourceExistsError, AssetPathException):
                raise AssetConflict(f"{label} already exists") from None
        return self._record(created)

    @contextmanager
    def open(self, uri: str) -> Iterator[BinaryIO]:
        path = blob_path(uri)
        from azure.ai.ml.entities import AzureBlobDatastore
        from azure.storage.blob import BlobClient

        with _azure_step(f"looking up {DATASTORE}"):
            datastore = self._client.datastores.get(DATASTORE)
            workspace = self._client.workspaces.get(self._client.workspace_name)
        account = str(workspace.storage_account or "").rsplit("/", 1)[-1].lower()
        if (
            not isinstance(datastore, AzureBlobDatastore)
            or datastore.protocol != "https"
            or datastore.endpoint != STORAGE_SUFFIX
            or not account
            or str(datastore.account_name).lower() != account
        ):
            raise RegistrationRefused(
                f"{DATASTORE} is not an https blob datastore on the workspace's own storage account"
            )
        with _azure_step(_READING):
            blob = BlobClient(
                account_url=f"https://{account}.blob.{STORAGE_SUFFIX}",
                container_name=datastore.container_name,
                blob_name=path,
                credential=self._credential,
            )
        with _entered(blob, _READING) as client:
            with _azure_step(_READING):
                chunks = client.download_blob().chunks()
            with io.BufferedReader(_ChunkReader(chunks, _READING), _READ_BUFFER) as stream:
                yield stream
