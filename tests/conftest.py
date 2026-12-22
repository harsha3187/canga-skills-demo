"""Shared test fixtures. The fake price API answers from a synthetic catalog, so no test needs the
network or real prices."""

import functools
import hashlib
import itertools
import json
import re
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest

from fraud_detection.ingestion.source import ExpectedDataset
from fraud_detection.pipelines import runs
from fraud_detection.pipelines.plan import planned, stage_runs
from fraud_detection.pipelines.runs import Lineage, train_run
from fraud_detection.pipelines.select import STAGE_NEEDS, STEP_STAGE, STEPS, choices_for, run_step
from fraud_detection.pipelines.tracking import job_run
from fraud_detection.splitting.partitions import load_manifest, read_training_partitions
from fraud_detection.splitting.split import MANIFEST_NAME, ROLES, manifest_digest, split_dataset
from fraud_detection.synthetic import COLUMNS, make_transactions
from fraud_detection.workspace.costs import PRICES_URL

_CLAUSE_RE = re.compile(r"(\w+) eq '([^']*)'")
# The live API writes its next-page links with the port, so the fake does too.
NEXT_PAGE_URL = "https://prices.azure.com:443/api/retail/prices"


def _item(service, region, product, sku, meter, unit, price, *, arm_sku="", tier=0.0, kind=None):
    return {
        "currencyCode": "USD",
        "serviceName": service,
        "armRegionName": region,
        "armSkuName": arm_sku,
        "productName": product,
        "skuName": sku,
        "meterName": meter,
        "unitOfMeasure": unit,
        "retailPrice": price,
        "tierMinimumUnits": tier,
        "type": kind or "Consumption",
    }


def _regional_items(region):
    vm = "Virtual Machines"
    d8 = {"arm_sku": "Standard_D8s_v3"}
    ds3 = {"arm_sku": "Standard_DS3_v2"}
    dsv3 = "Virtual Machines DSv3 Series"
    dsv2 = "Virtual Machines DSv2 Series"
    registry = "Container Registry"
    blob = "General Block Blob v2"
    egress = ("Bandwidth", region, "Rtn Preference: MGN", "Standard", "Standard Data Transfer Out")
    ip = ("Virtual Network", region, "IP Addresses")
    return [
        _item(vm, region, dsv3, "D8s v3", "D8s v3", "1 Hour", 1.0, **d8),
        _item(vm, region, f"{dsv3} Windows", "D8s v3", "D8s v3", "1 Hour", 2.0, **d8),
        _item(vm, region, dsv3, "D8s v3 Spot", "D8s v3 Spot", "1 Hour", 0.1, **d8),
        _item(vm, region, dsv3, "D8s v3 Low Priority", "D8s v3 Low Priority", "1 Hour", 0.2, **d8),
        _item(vm, region, dsv3, "D8s v3", "D8s v3", "1 Hour", 5000.0, kind="Reservation", **d8),
        _item(vm, region, dsv2, "DS3 v2", "DS3 v2", "1 Hour", 0.5, **ds3),
        _item(vm, region, f"{dsv2} Windows", "DS3 v2", "DS3 v2", "1 Hour", 0.9, **ds3),
        _item(*ip, "Standard", "Standard IPv4 Static Public IP", "1 Hour", 0.005),
        _item(*ip, "Basic", "Basic IPv4 Dynamic Public IP", "1 Hour", 0.004),
        _item("Storage", region, blob, "Hot LRS", "Hot LRS Data Stored", "1 GB/Month", 0.02),
        _item(
            "Storage", region, blob, "Hot LRS", "Hot LRS Data Stored", "1 GB/Month", 0.019, tier=50
        ),
        _item(registry, region, registry, "Standard", "Standard Registry Unit", "1/Day", 0.1),
        _item(registry, region, registry, "Standard", "Standard Data Stored", "1 GB/Month", 0.7),
        _item(registry, region, registry, "Standard", "Task vCPU Duration", "1 Second", 0.3),
        _item(*egress, "1 GB", 0.0),
        _item(*egress, "1 GB", 0.08, tier=100),
        _item(*egress, "1 GB", 0.06, tier=10240),
    ]


def synthetic_catalog(regions=("eastus2",)):
    lb_meter = "Standard Included LB Rules and Outbound Rules"
    items = [
        _item("Load Balancer", "Global", "Load Balancer", "Standard", lb_meter, "1 Hour", 0.01)
    ]
    for region in regions:
        items.extend(_regional_items(region))
    return items


# With the catalog above, the committed settings cost, in synthetic dollars:
# training 42.8333 h x 1.0 + load balancer 720 h x 0.01 + public IP 720 h x 0.005
# + hosting 2 h x 0.5 + storage 10 GB-months x 0.02 + registry 30 days x 0.1 + egress 5 GB x 0.08.
SYNTHETIC_SUBTOTAL = 42.8333333333 + 7.2 + 3.6 + 1.0 + 0.2 + 3.0 + 0.4


class FakePrices:
    """Answer price API URLs from a list of items, applying $filter and paging like the real API."""

    def __init__(self, items, page_size=100):
        self.items = items
        self.page_size = page_size
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        assert url.startswith((PRICES_URL + "?", NEXT_PAGE_URL + "?"))
        query = {key: values[0] for key, values in parse_qs(urlsplit(url).query).items()}
        assert query["currencyCode"] == "'USD'"
        clauses = _CLAUSE_RE.findall(query["$filter"])
        assert " and ".join(f"{key} eq '{value}'" for key, value in clauses) == query["$filter"]
        keys = {"priceType": "type"}
        matches = [
            item
            for item in self.items
            if all(item.get(keys.get(key, key)) == value for key, value in clauses)
        ]
        skip = int(query.get("$skip", "0"))
        next_link = None
        if skip + self.page_size < len(matches):
            next_link = f"{NEXT_PAGE_URL}?{urlencode({**query, '$skip': skip + self.page_size})}"
        return {"Items": matches[skip : skip + self.page_size], "NextPageLink": next_link}


@pytest.fixture
def prices():
    return FakePrices(synthetic_catalog(("eastus2", "westus3")))


@pytest.fixture
def make_prices():
    return FakePrices


@pytest.fixture
def catalog():
    return synthetic_catalog


@pytest.fixture
def synthetic_subtotal():
    return SYNTHETIC_SUBTOTAL


def kaggle_csv_bytes(rows, columns=COLUMNS, *, newline="\n"):
    """Write synthetic rows the way Kaggle's creditcard.csv is: quoted header and quoted Class."""
    lines = [",".join(f'"{name}"' for name in columns)]
    for row in rows:
        cells = [repr(float(row[name])) for name in columns[:-1]]
        cells.append(f'"{int(row[columns[-1]])}"')
        lines.append(",".join(cells))
    return (newline.join(lines) + newline).encode("utf-8")


@pytest.fixture
def kaggle_csv():
    return kaggle_csv_bytes


ROWS = 2000
FRAUD = 400


class Frozen:
    def __init__(self, tmp_path, kaggle_csv, *, first_time=0, edit=None):
        """Freeze the synthetic rows in tmp_path, after `edit(rows)`, if given, changes them.

        What `edit` returns is kept as `edited`, for example the row IDs it changed.
        """
        self.rows = make_transactions(ROWS, fraud_count=FRAUD, seed=5)
        for time, row in enumerate(self.rows, start=first_time):
            row["Time"] = float(time)
        self.edited = None if edit is None else edit(self.rows)
        data = kaggle_csv(self.rows)
        source = tmp_path / "creditcard.csv"
        source.write_bytes(data)
        self.folders = {name: tmp_path / name for name in (*ROLES, "manifest")}
        result = split_dataset(
            source,
            **{f"{name}_out": folder for name, folder in self.folders.items()},
            expected=ExpectedDataset(rows=ROWS, fraud_rows=FRAUD),
            pinned_sha256=hashlib.sha256(data).hexdigest(),
            frozen_split_id=None,
        )
        assert result.status == "frozen"
        self.split_id = result.manifest["split_id"]

    def path(self, role):
        return self.folders[role] / (MANIFEST_NAME if role == "manifest" else f"{role}.csv")

    def manifest(self, split_id=None):
        return load_manifest(self.folders["manifest"], split_id=split_id or self.split_id)

    def training(self, manifest=None, **folders):
        return read_training_partitions(
            manifest or self.manifest(),
            **{
                "train_folder": self.folders["train"],
                "validation_folder": self.folders["validation"],
                **folders,
            },
        )

    def rewrite_manifest(self, edit, *, new_id=True):
        """Apply edit to the manifest, give it the ID of its new content, and return that ID."""
        manifest = json.loads(self.path("manifest").read_text(encoding="utf-8"))
        edit(manifest)
        if new_id:
            manifest["split_id"] = manifest_digest(manifest)
        self.path("manifest").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest["split_id"]

    def rewrite_partition(self, role, edit):
        """Apply edit to the partition's lines, and pin the new file in a rewritten manifest."""
        lines = self.path(role).read_text(encoding="utf-8").splitlines()
        data = ("\n".join(edit(lines)) + "\n").encode("utf-8")
        self.path(role).write_bytes(data)

        def pin(manifest):
            manifest["partitions"][role]["file_sha256"] = hashlib.sha256(data).hexdigest()
            manifest["partitions"][role]["file_size_bytes"] = len(data)

        return self.rewrite_manifest(pin)


@pytest.fixture
def frozen(request, tmp_path, kaggle_csv):
    """A synthetic split of 2000 rows, 400 fraud, frozen in tmp_path: test is rows 1600 to 1999.

    Row i has Time i, plus the first Time a test can pass through indirect parametrization.
    """
    return Frozen(tmp_path, kaggle_csv, first_time=getattr(request, "param", 0))


@pytest.fixture
def edited_frozen(tmp_path, kaggle_csv):
    """Freeze the synthetic split of `frozen` after `edit(rows)` changes its rows in place."""

    def freeze(edit):
        folder = tmp_path / "edited"
        folder.mkdir()
        return Frozen(folder, kaggle_csv, edit=edit)

    return freeze


def _read_component_yaml(path):
    """Read an Azure ML component definition.

    CI has no PyYAML, so component files keep to a small YAML subset: nested mappings, plain
    scalars, inline lists and `>-` folded blocks.
    """
    root = {}
    stack = [(-1, root)]
    lines = path.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, colon, value = line.strip().partition(":")
        assert colon, f"line {index} is outside the YAML subset"
        value = value.strip()
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        assert key not in parent, f"line {index} repeats a key"
        if value == ">-":
            block = []
            while index < len(lines) and (
                not lines[index].strip() or len(lines[index]) - len(lines[index].lstrip()) > indent
            ):
                block.append(lines[index].strip())
                index += 1
            parent[key] = " ".join(part for part in block if part)
        elif value == "":
            parent[key] = child = {}
            stack.append((indent, child))
        elif value.startswith("[") and value.endswith("]"):
            parent[key] = [item.strip() for item in value[1:-1].split(",")]
        else:
            parent[key] = value.strip('"')
    return root


@pytest.fixture(scope="session")
def read_component_yaml():
    return _read_component_yaml


class _Info:
    def __init__(self, run_id):
        self.run_id = run_id


class _ActiveRun:
    def __init__(self, mlflow, run_id):
        self._mlflow, self.info = mlflow, _Info(run_id)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        self._mlflow.end_run(status="FINISHED" if kind is None else "FAILED")
        return False


class FakeMlflow:
    """The few `mlflow` functions the jobs use, over an in-memory tree of runs.

    Like MLflow, a second run needs `nested=True`, and every call logs into the innermost run.
    """

    def __init__(self):
        self.runs, self.stack = {}, []

    def active_run(self):
        return _ActiveRun(self, self.stack[-1]) if self.stack else None

    def start_run(self, run_name=None, nested=False):
        if self.stack and not nested:
            raise RuntimeError("a run is already active; start a nested one")
        run_id = f"run{len(self.runs):04d}"
        self.runs[run_id] = {
            "name": run_name,
            "parent": self.stack[-1] if self.stack else None,
            "status": "RUNNING",
            "params": {},
            "metrics": {},
            "tags": {},
            "artifacts": {},
        }
        self.stack.append(run_id)
        return _ActiveRun(self, run_id)

    def end_run(self, status="FINISHED"):
        self.runs[self.stack.pop()]["status"] = status

    def _top(self):
        return self.runs[self.stack[-1]]

    def log_params(self, params):
        top = self._top()["params"]
        assert not set(params) & set(top), "MLflow refuses a param logged twice"
        top.update({key: str(value) for key, value in params.items()})

    def log_metrics(self, metrics):
        self._top()["metrics"].update(metrics)

    def set_tags(self, tags):
        self._top()["tags"].update(tags)

    def log_dict(self, dictionary, artifact_file):
        self._top()["artifacts"][artifact_file] = json.loads(json.dumps(dictionary))

    def named(self, name):
        """The one run called name."""
        (run,) = (run for run in self.runs.values() if run["name"] == name)
        return run

    def children(self, run_id):
        return [key for key, run in self.runs.items() if run["parent"] == run_id]


@pytest.fixture
def fake_mlflow():
    return FakeMlflow()


WALK_EPOCHS = 2


class Walk:
    """All 34 planned runs and the four selection steps, on a synthetic frozen split.

    Each run trains for `WALK_EPOCHS` epochs. Tests share one walk, so they must copy a folder
    before changing it.
    """

    def __init__(self, root, frozen):
        self.root, self.frozen = root, frozen
        self.lineage = Lineage("a" * 40, "b" * 64, "c" * 64, frozen.split_id)
        self.mlflow = FakeMlflow()
        self.runs, self.steps = {}, {}

    @property
    def data(self):
        return {
            "manifest_folder": self.frozen.folders["manifest"],
            "train_folder": self.frozen.folders["train"],
            "validation_folder": self.frozen.folders["validation"],
        }

    def train(self, run_id):
        stage = planned(run_id).stage
        selection = self.steps[STAGE_NEEDS[stage]] if stage in STAGE_NEEDS else None
        folder = self.root / "runs" / run_id
        with job_run(self.mlflow, self.lineage.to_json()) as payloads:
            train_run(
                run_id,
                choices=choices_for(run_id, selection, self.lineage),
                lineage=self.lineage,
                **self.data,
                pretrained_folder=self.runs.get("compare-autoencoder"),
                out_folder=folder,
                payloads=payloads,
                started=0.0,
                clock=lambda: 0.0,
            )
        self.runs[run_id] = folder

    def run_folders(self, step):
        return [self.runs[run.run_id] for run in stage_runs(STEP_STAGE[step])]

    def select(self, step, *, out=None, previous=None, run_folders=None, **keywords):
        if previous is None and step != "setup":
            previous = self.steps[STEPS[STEPS.index(step) - 1]]
        # Each timed scoring call takes one tick, so ties between runs break the same way each time.
        keywords.setdefault("clock", functools.partial(next, itertools.count()))
        with job_run(self.mlflow, self.lineage.to_json()) as payloads:
            return run_step(
                step,
                lineage=self.lineage,
                run_folders=self.run_folders(step) if run_folders is None else run_folders,
                previous_folder=previous,
                **self.data,
                out_folder=out or self.root / "select" / step,
                payloads=payloads,
                **keywords,
            )

    def walk(self):
        for step, stage in STEP_STAGE.items():
            for run in stage_runs(stage):
                self.train(run.run_id)
            self.select(step)
            self.steps[step] = self.root / "select" / step


def outside_test_rows(rows):
    """Put five test rows (row IDs 1600 to 1999) outside the train range; name each one's column.

    Two fraud and two legitimate rows get an Amount 3 times the largest, more than the 2 times the
    largest train Amount the contract allows (D-123). A third legitimate row gets a V1 100 times
    the largest, far beyond 5 times its largest train distance from the train mean. Returns
    {row ID: column}, for example {1601: "Amount"}.
    """
    test = range(1600, ROWS)
    fraud = [row_id for row_id in test if rows[row_id]["Class"] == 1][:2]
    legitimate = [row_id for row_id in test if rows[row_id]["Class"] == 0][:3]
    largest = {name: max(abs(row[name]) for row in rows) for name in ("Amount", "V1")}
    outside = {row_id: "Amount" for row_id in (*fraud, *legitimate[:2])} | {legitimate[2]: "V1"}
    for row_id, column in outside.items():
        rows[row_id][column] = (3 if column == "Amount" else 100) * largest[column]
    return outside


@pytest.fixture(scope="session")
def walked(tmp_path_factory):
    """The walk, whose test partition holds the rows `outside_test_rows` changed (#130)."""
    root = tmp_path_factory.mktemp("walk")
    walk = Walk(root, Frozen(root, kaggle_csv_bytes, edit=outside_test_rows))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runs, "EPOCHS", WALK_EPOCHS)
        walk.walk()
    return walk


@pytest.fixture
def walk(walked, monkeypatch):
    """The shared walk, with runs checked against its epochs."""
    monkeypatch.setattr(runs, "EPOCHS", WALK_EPOCHS)
    return walked


def _weights(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


class Diverging:
    """Makes a model's output NaN on one training batch of `epoch`, so its training diverges there.

    In epoch 1 that is the first batch; in a later epoch it is the second, after the first batch
    has moved the weights away from the last finished epoch's. `ended` holds the weights each
    finished epoch ended with, and `dropped` the weights the diverging epoch had reached.
    """

    def __init__(self, epoch):
        self.epoch, self.ended, self.dropped = epoch, [], None
        self._epoch, self._batches = 1, 0

    def wrap(self, train_model):
        def diverging_train_model(model, *arguments, **keywords):
            self._epoch, self._batches = 1, 0
            hook = model.register_forward_hook(self._hook)
            try:
                return train_model(model, *arguments, **keywords)
            finally:
                hook.remove()

        return diverging_train_model

    def _hook(self, model, inputs, output):
        if not model.training:
            # The first validation call after an epoch's batches ends that epoch.
            if self._batches:
                self.ended.append(_weights(model))
                self._epoch, self._batches = self._epoch + 1, 0
            return None
        self._batches += 1
        if self._epoch == self.epoch and self._batches == (1 if self.epoch == 1 else 2):
            self.dropped = _weights(model)
            return output * float("nan")
        return None


@pytest.fixture
def diverge(monkeypatch):
    """Call with an epoch to make every later `runs.train_model` diverge in it; see Diverging."""

    def diverge(epoch):
        diverging = Diverging(epoch)
        monkeypatch.setattr(runs, "train_model", diverging.wrap(runs.train_model))
        return diverging

    return diverge
