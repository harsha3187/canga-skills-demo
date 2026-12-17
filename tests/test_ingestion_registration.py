"""Tests for registering the checked CSV once as creditcardfraud version 1.

A fake DataAssets serves blob bytes from a dict, and fake Azure SDK modules stand in for the real
adapter's imports, so nothing contacts Azure.
"""

import hashlib
import io
import sys
import traceback
import types
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from fraud_detection.ingestion.ingest import ingest
from fraud_detection.ingestion.registration import (
    AssetConflict,
    AssetRecord,
    AzureCallFailed,
    AzureMLDataAssets,
    RegistrationRefused,
    register_validated_csv,
)
from fraud_detection.ingestion.source import ATTRIBUTION, COLUMNS, LICENSE, ExpectedDataset
from fraud_detection.synthetic import make_transactions

ROWS = 30
FRAUD = 3
EXPECTED = ExpectedDataset(rows=ROWS, fraud_rows=FRAUD, columns=COLUMNS)
STORE = "azureml://datastores/workspaceblobstore/paths/"
URI = STORE + "azureml/job-2/data/creditcard.csv"
EARLIER = STORE + "azureml/job-1/data/creditcard.csv"


@pytest.fixture
def data(kaggle_csv):
    return kaggle_csv(make_transactions(ROWS, fraud_count=FRAUD, seed=3))


@pytest.fixture
def other(kaggle_csv):
    # Valid, with the same counts, but different bytes.
    return kaggle_csv(make_transactions(ROWS, fraud_count=FRAUD, seed=4))


@pytest.fixture
def pin(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def report(data, pin, tmp_path):
    def fetch(handle, *, path, output_dir):
        target = tmp_path / "download" / path
        target.parent.mkdir(parents=True)
        target.write_bytes(data)
        return str(target)

    result = ingest(
        "kaggle",
        data_out=tmp_path / "data",
        report_out=tmp_path / "report",
        expected=EXPECTED,
        pinned_sha256=pin,
        fetch=fetch,
    )
    assert result.passed
    return result.report


class FakeAssets:
    """Records every call. A conflict, if set, becomes the stored asset when create is called."""

    def __init__(self, blobs, existing=None, conflict=None, returned=None):
        self.blobs = dict(blobs)
        self.existing = existing
        self.conflict = conflict
        self.returned = returned
        self.calls = []

    def get(self, name, version):
        self.calls.append(("get", name, version))
        return self.existing

    def create(self, record, description):
        self.calls.append(("create", record, description))
        if self.conflict is not None:
            self.existing = self.conflict
            raise AssetConflict("exists")
        self.existing = record
        return self.returned or record

    @contextmanager
    def open(self, uri):
        self.calls.append(("open", uri))
        yield io.BytesIO(self.blobs[uri])

    def names(self):
        return [call[0] for call in self.calls]


def register(assets, report, pin, uri=URI):
    return register_validated_csv(assets, report, uri, expected=EXPECTED, pinned_sha256=pin)


def asset(path, sha256, asset_type="uri_file"):
    return AssetRecord(
        name="creditcardfraud",
        version="1",
        path=path,
        asset_type=asset_type,
        properties={} if sha256 is None else {"sha256": sha256},
    )


def test_a_new_asset_is_created_as_a_checksummed_uri_file(data, pin, report):
    assets = FakeAssets({URI: data})

    result = register(assets, report, pin)

    assert result.action == "created"
    assert assets.names() == ["open", "get", "create"]
    _, record, description = assets.calls[2]
    assert description == ATTRIBUTION
    assert result.asset == record
    assert (record.name, record.version, record.asset_type) == ("creditcardfraud", "1", "uri_file")
    assert record.path == URI
    assert record.properties == {"sha256": pin, "size_bytes": str(len(data))}
    assert record.tags == {
        "sha256": pin,
        "source": "mlg-ulb/creditcardfraud/versions/3",
        "kaggle_version": "3",
        "license": LICENSE,
        "source_url": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
        "staging": "kaggle",
        "rows": str(ROWS),
        "fraud_rows": str(FRAUD),
        "duplicate_rows": "0",
        "conflicting_label_groups": "0",
    }
    assert all(isinstance(value, str) for value in record.tags.values())


def test_the_same_content_is_reused_after_its_stored_bytes_are_hashed_again(data, pin, report):
    assets = FakeAssets({URI: data, EARLIER: data}, existing=asset(EARLIER, pin.upper()))

    result = register(assets, report, pin)

    assert result.action == "reused"
    assert result.asset.path == EARLIER
    assert assets.calls == [("open", URI), ("get", "creditcardfraud", "1"), ("open", EARLIER)]


def test_registration_is_refused_while_no_digest_is_pinned(data, report):
    assets = FakeAssets({URI: data})

    with pytest.raises(RegistrationRefused, match="no version 3 digest is pinned"):
        register(assets, report, None)

    assert assets.calls == []


@pytest.mark.parametrize(
    ("make_existing", "message"),
    [
        (lambda pin: asset(EARLIER, "0" * 64), "already holds different content"),
        (lambda pin: asset(EARLIER, None), "is not a checked workspaceblobstore file"),
        (lambda pin: asset(STORE + "azureml/job-1/data", pin, "uri_folder"), "is not a checked"),
        (lambda pin: asset("azureml://datastores/other/paths/a.csv", pin), "is not a checked"),
        (lambda pin: asset("https://evil.example/creditcard.csv", pin), "is not a checked"),
    ],
    ids=["other-checksum", "no-checksum", "folder", "other-datastore", "https"],
)
def test_an_existing_asset_that_is_not_this_content_is_refused_unopened(
    make_existing, message, data, pin, report
):
    assets = FakeAssets({URI: data}, existing=make_existing(pin))

    with pytest.raises(RegistrationRefused, match=message):
        register(assets, report, pin)

    assert assets.calls == [("open", URI), ("get", "creditcardfraud", "1")]


def test_an_asset_whose_stored_bytes_changed_is_refused(data, other, pin, report):
    assets = FakeAssets({URI: data, EARLIER: other}, existing=asset(EARLIER, pin))

    with pytest.raises(RegistrationRefused, match="changed in storage"):
        register(assets, report, pin)

    assert "create" not in assets.names()


def test_a_candidate_that_does_not_match_the_pin_is_refused_even_with_a_matching_asset(
    data, other, pin, report
):
    # A stale report says the pinned digest, but the blob it points at now holds other bytes.
    assets = FakeAssets({URI: other, EARLIER: data}, existing=asset(EARLIER, pin))

    with pytest.raises(RegistrationRefused, match="does not match the pinned version 3 digest"):
        register(assets, report, pin)

    assert assets.calls == [("open", URI)]


def test_a_candidate_that_fails_validation_is_refused_though_the_report_passed(data, report):
    bad = data.replace(b'"0"\n', b'"2"\n', 1)
    bad_pin = hashlib.sha256(bad).hexdigest()
    stale = {**report, "file": {**report["file"], "sha256": bad_pin}}
    assets = FakeAssets({URI: bad})

    with pytest.raises(RegistrationRefused, match=r"fails validation \(1 problems\)"):
        register(assets, stale, bad_pin)

    assert assets.calls == [("open", URI)]


def test_a_candidate_whose_counts_differ_from_the_report_is_refused(data, pin, report):
    stale = {**report, "counts": {**report["counts"], "fraud_rows": FRAUD + 1}}
    assets = FakeAssets({URI: data})

    with pytest.raises(RegistrationRefused, match="row counts differ"):
        register(assets, stale, pin)

    assert assets.calls == [("open", URI)]


def changed(report, section, key, value):
    return {**report, section: {**report[section], key: value}}


@pytest.mark.parametrize(
    ("make_report", "uri", "message"),
    [
        (lambda r: {}, URI, "not an ingest report"),
        (lambda r: {**r, "source": None}, URI, "not an ingest report"),
        (lambda r: {**r, "passed": False}, URI, "did not pass"),
        (lambda r: {**r, "passed": "true"}, URI, "did not pass"),
        (lambda r: changed(r, "source", "handle", "someone/else"), URI, "is not for"),
        (lambda r: changed(r, "file", "sha256", "0" * 64), URI, "does not match the pinned"),
        (lambda r: changed(r, "file", "sha256", None), URI, "does not match the pinned"),
        (lambda r: r, "/tmp/creditcard.csv", "must be addressed as"),
        (lambda r: r, STORE + "azureml/job-2/data/creditcard.parquet", "must be addressed as"),
        (lambda r: r, STORE + "azureml/job-2/data/", "must be addressed as"),
        (lambda r: r, "azureml://datastores/other/paths/creditcard.csv", "must be addressed as"),
        (lambda r: r, STORE + "azureml/../creditcard.csv", "'..' path segments"),
        (lambda r: r, STORE + "azureml//creditcard.csv", "empty"),
        (lambda r: r, STORE + "azureml/%2e%2e/creditcard.csv", "must be addressed as"),
        (lambda r: r, URI + "?sv=token", "must be addressed as"),
    ],
)
def test_bad_reports_and_uris_are_refused_before_anything_is_read(
    make_report, uri, message, data, pin, report
):
    assets = FakeAssets({URI: data})

    with pytest.raises(RegistrationRefused, match=message):
        register(assets, make_report(report), pin, uri)

    assert assets.calls == []


def test_a_create_race_won_by_the_same_content_is_reused(data, pin, report):
    assets = FakeAssets({URI: data, EARLIER: data}, conflict=asset(EARLIER, pin))

    result = register(assets, report, pin)

    assert result.action == "reused"
    assert assets.names() == ["open", "get", "create", "get", "open"]
    assert assets.calls[-1] == ("open", EARLIER)


def test_a_create_race_won_by_other_content_is_refused(data, pin, report):
    assets = FakeAssets({URI: data}, conflict=asset(EARLIER, "0" * 64))

    with pytest.raises(RegistrationRefused, match="already holds different content"):
        register(assets, report, pin)


def test_a_conflict_with_no_asset_to_reuse_is_raised(data, pin, report):
    class VanishingAssets(FakeAssets):
        def create(self, record, description):
            self.calls.append(("create", record, description))
            raise AssetConflict("exists")

    with pytest.raises(AssetConflict):
        register(VanishingAssets({URI: data}), report, pin)


def test_a_created_asset_that_differs_from_the_request_is_refused(data, pin, report):
    assets = FakeAssets({URI: data}, returned=asset(EARLIER, pin))

    with pytest.raises(RegistrationRefused, match="returned a different"):
        register(assets, report, pin)


# The real adapter, with fake Azure SDK modules in place of azure-ai-ml and azure-storage-blob.

SCOPE = ("sub-1", "rg-1", "ws-1")
ACCOUNT_ID = "/subscriptions/sub-1/resourceGroups/rg-1/providers/Microsoft.Storage/storageAccounts/"


class FakeData:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class FakeBlobDatastore:
    def __init__(self, account_name="acct1", endpoint="core.windows.net", protocol="https"):
        self.account_name = account_name
        self.endpoint = endpoint
        self.protocol = protocol
        self.container_name = "azureml-blobstore-1"


class FakeLakeDatastore:
    """Has every blob datastore field, but is another datastore kind."""

    account_name = "acct1"
    endpoint = "core.windows.net"
    protocol = "https"
    container_name = "azureml-blobstore-1"


class NotFound(Exception):
    pass


class Exists(Exception):
    pass


class PathChanged(Exception):
    pass


# Made up, in the form of Azure's error for a missing role. The GUID is the synthetic one that
# tests/test_repository_hygiene.py allows.
PRIVATE_NAMES = ("11111111-2222-3333-4444-555555555555", "rg-private-7f3a", "ws-private-7f3a")
PRIVATE_TEXT = (
    "The client 'someone' with object id 'someone' does not have authorization to perform action"
    " 'Microsoft.MachineLearningServices/workspaces/data/read' over scope '/subscriptions/{}"
    "/resourceGroups/{}/providers/Microsoft.MachineLearningServices/workspaces/{}'"
).format(*PRIVATE_NAMES)


class HttpResponseError(Exception):
    """Stands in for azure.core's error of the same name."""


def sdk_error(*args, **kwargs):
    raise HttpResponseError(PRIVATE_TEXT)


def assert_hidden(error, message):
    """The error says only message, and nothing printed about it names a private resource."""
    assert type(error) is AzureCallFailed
    assert str(error) == message
    assert error.__cause__ is None
    assert error.__suppress_context__
    printed = "".join(traceback.format_exception(error)) + repr(error)
    assert [name for name in PRIVATE_NAMES if name in printed] == []


@pytest.fixture
def azure(monkeypatch):
    """Place fake Azure SDK modules in sys.modules, and return what they record.

    Set `failing` to a step of the blob client, such as "download", to make that step raise
    `HttpResponseError` with private-looking text.
    """
    state = SimpleNamespace(built=[], closed=0, blobs={}, failing=None)

    def step(name):
        if state.failing == name:
            raise HttpResponseError(PRIVATE_TEXT)

    class FakeBlobClient:
        def __init__(self, *, account_url, container_name, blob_name, credential):
            step("build")
            state.built.append((account_url, container_name, blob_name, credential))
            self.blob_name = blob_name

        def __enter__(self):
            step("enter")
            return self

        def __exit__(self, *exc_info):
            state.closed += 1
            step("exit")

        def download_blob(self):
            step("download")
            content = state.blobs[self.blob_name]
            chunks = [content[i : i + 7] for i in range(0, len(content), 7)]

            def read():
                for index, chunk in enumerate(chunks):
                    if index == 1:
                        step("chunk")
                    yield chunk

            return SimpleNamespace(chunks=read)

    modules = {
        "azure": {},
        "azure.ai": {},
        "azure.ai.ml": {},
        "azure.ai.ml.entities": {"Data": FakeData, "AzureBlobDatastore": FakeBlobDatastore},
        "azure.ai.ml.exceptions": {"AssetPathException": PathChanged},
        "azure.core": {},
        "azure.core.exceptions": {"ResourceNotFoundError": NotFound, "ResourceExistsError": Exists},
        "azure.storage": {},
        "azure.storage.blob": {"BlobClient": FakeBlobClient},
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    return state


class FakeDataOps:
    def __init__(self, stored=None, error=None, long_paths=True):
        self.stored = stored
        self.error = error
        self.long_paths = long_paths
        self.sent = []

    def get(self, *, name, version):
        if self.stored is None:
            raise NotFound("not found")
        return self.stored

    def create_or_update(self, entity):
        self.sent.append(entity)
        if self.error is not None:
            raise self.error
        path = entity.path
        if self.long_paths:
            path = path.replace(
                "azureml://", "azureml://subscriptions/SUB-1/resourcegroups/RG-1/workspaces/WS-1/"
            )
        self.stored = FakeData(**{**vars(entity), "path": path})
        return self.stored


class FakeMLClient:
    subscription_id, resource_group_name, workspace_name = SCOPE

    def __init__(self, datastore=None, storage_account=ACCOUNT_ID + "Acct1", data=None):
        self.datastore = datastore or FakeBlobDatastore()
        self.storage_account = storage_account
        self.data = data or FakeDataOps()
        self.datastores = SimpleNamespace(get=self._datastore)
        self.workspaces = SimpleNamespace(get=self._workspace)

    def _datastore(self, name):
        assert name == "workspaceblobstore"
        return self.datastore

    def _workspace(self, name):
        assert name == "ws-1"
        return SimpleNamespace(storage_account=self.storage_account)


def test_the_adapter_registers_end_to_end_and_sends_the_token_only_to_its_own_account(
    azure, data, pin, report
):
    azure.blobs["azureml/job-2/data/creditcard.csv"] = data
    client = FakeMLClient()
    credential = object()

    result = register(AzureMLDataAssets(client, credential), report, pin)

    assert result.action == "created"
    assert result.asset.path == URI
    assert azure.built == [
        (
            "https://acct1.blob.core.windows.net",
            "azureml-blobstore-1",
            "azureml/job-2/data/creditcard.csv",
            credential,
        )
    ]
    assert azure.closed == 1
    (sent,) = client.data.sent
    assert (sent.name, sent.version, sent.type, sent.path) == (
        "creditcardfraud",
        "1",
        "uri_file",
        URI,
    )
    assert sent.description == ATTRIBUTION
    assert sent.properties["sha256"] == pin
    assert sent.tags["license"] == LICENSE


def test_the_adapter_reads_a_blob_exactly(azure, data):
    azure.blobs["azureml/job-2/data/creditcard.csv"] = data

    with AzureMLDataAssets(FakeMLClient(), None).open(URI) as stream:
        assert stream.read(5) == data[:5]
        assert stream.read() == data[5:]


@pytest.mark.parametrize(
    "client",
    [
        FakeMLClient(FakeBlobDatastore(protocol="http")),
        FakeMLClient(FakeBlobDatastore(endpoint="evil.example")),
        FakeMLClient(FakeBlobDatastore(endpoint="core.windows.net.evil.example")),
        FakeMLClient(FakeBlobDatastore(account_name="other")),
        FakeMLClient(FakeLakeDatastore()),
        FakeMLClient(storage_account=None),
        FakeMLClient(storage_account=ACCOUNT_ID + "other"),
    ],
    ids=[
        "http",
        "endpoint",
        "endpoint-suffix",
        "account",
        "not-blob",
        "no-account",
        "other-account",
    ],
)
def test_the_adapter_builds_no_blob_client_for_a_datastore_off_the_workspace_account(azure, client):
    with (
        pytest.raises(RegistrationRefused, match="workspace's own storage account"),
        AzureMLDataAssets(client, None).open(URI),
    ):
        pass

    assert azure.built == []


def test_the_adapter_refuses_a_uri_before_asking_azure(azure):
    client = FakeMLClient()
    client.datastores = None

    with (
        pytest.raises(RegistrationRefused, match="must be addressed as"),
        AzureMLDataAssets(client, None).open("https://evil.example/creditcard.csv"),
    ):
        pass

    assert azure.built == []


def test_the_adapter_shortens_only_its_own_workspace_paths(azure):
    own = "azureml://subscriptions/SUB-1/resourcegroups/RG-1/workspaces/WS-1/datastores/"
    other = "azureml://subscriptions/sub-2/resourcegroups/rg-1/workspaces/ws-1/datastores/"
    tail = "workspaceblobstore/paths/x/creditcard.csv"
    fields = {"name": "creditcardfraud", "version": "1", "type": "uri_file", "tags": None}

    def stored(path):
        data = FakeDataOps(FakeData(**fields, path=path, properties={"sha256": "a" * 64}))
        return AzureMLDataAssets(FakeMLClient(data=data), None).get("creditcardfraud", "1")

    assert AzureMLDataAssets(FakeMLClient(), None).get("creditcardfraud", "1") is None
    assert stored(own + tail).path == STORE + "x/creditcard.csv"
    assert stored(own + tail).tags == {}
    assert stored(other + tail).path == other + tail
    assets = AzureMLDataAssets(FakeMLClient(), None)
    assert assets.short_uri(own + tail) == STORE + "x/creditcard.csv"
    assert assets.short_uri(other + tail) == other + tail
    assert assets.short_uri(STORE + "x/creditcard.csv") == STORE + "x/creditcard.csv"


@pytest.mark.parametrize("error", [Exists("exists"), PathChanged("path")])
def test_the_adapter_reports_a_create_conflict(azure, error):
    client = FakeMLClient(data=FakeDataOps(error=error))
    record = asset(URI, "a" * 64)

    with pytest.raises(AssetConflict) as raised:
        AzureMLDataAssets(client, None).create(record, "description")

    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__


def test_the_adapter_hides_the_text_of_an_sdk_error_in_a_lookup(azure):
    client = FakeMLClient()
    client.data.get = sdk_error

    with pytest.raises(AzureCallFailed) as raised:
        AzureMLDataAssets(client, None).get("creditcardfraud", "1")

    assert_hidden(raised.value, "looking up creditcardfraud version 1 failed (HttpResponseError)")


def test_the_adapter_hides_the_text_of_an_sdk_error_in_a_create(azure):
    client = FakeMLClient(data=FakeDataOps(error=HttpResponseError(PRIVATE_TEXT)))

    with pytest.raises(AzureCallFailed) as raised:
        AzureMLDataAssets(client, None).create(asset(URI, "a" * 64), "description")

    assert_hidden(raised.value, "creating creditcardfraud version 1 failed (HttpResponseError)")


@pytest.mark.parametrize("operations", ["datastores", "workspaces"])
def test_the_adapter_hides_the_text_of_an_sdk_error_finding_the_datastore(azure, operations):
    client = FakeMLClient()
    setattr(client, operations, SimpleNamespace(get=sdk_error))

    with pytest.raises(AzureCallFailed) as raised, AzureMLDataAssets(client, None).open(URI):
        pass

    assert_hidden(raised.value, "looking up workspaceblobstore failed (HttpResponseError)")
    assert azure.built == []


@pytest.mark.parametrize(
    ("step", "closed"),
    [("build", 0), ("enter", 0), ("download", 1), ("chunk", 1), ("exit", 1)],
)
def test_the_adapter_hides_the_text_of_an_sdk_error_reading_the_blob(azure, data, step, closed):
    azure.blobs["azureml/job-2/data/creditcard.csv"] = data
    azure.failing = step

    with (
        pytest.raises(AzureCallFailed) as raised,
        AzureMLDataAssets(FakeMLClient(), None).open(URI) as stream,
    ):
        stream.read()

    assert_hidden(raised.value, "reading the stored CSV failed (HttpResponseError)")
    assert azure.closed == closed


def test_the_adapter_leaves_an_error_from_the_reader_alone(azure, data):
    azure.blobs["azureml/job-2/data/creditcard.csv"] = data

    with (
        pytest.raises(ValueError, match="the reader's own"),
        AzureMLDataAssets(FakeMLClient(), None).open(URI),
    ):
        raise ValueError("the reader's own")

    assert azure.closed == 1


def test_registration_stops_with_only_the_step_when_a_read_fails(azure, data, pin, report):
    azure.blobs["azureml/job-2/data/creditcard.csv"] = data
    azure.failing = "chunk"
    client = FakeMLClient()

    with pytest.raises(AzureCallFailed) as raised:
        register(AzureMLDataAssets(client, None), report, pin)

    assert_hidden(raised.value, "reading the stored CSV failed (HttpResponseError)")
    assert client.data.sent == []
