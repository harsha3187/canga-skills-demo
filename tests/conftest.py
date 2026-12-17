"""Shared test fixtures. The fake price API answers from a synthetic catalog, so no test needs the
network or real prices."""

import hashlib
import json
import re
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest

from fraud_detection.ingestion.source import ExpectedDataset
from fraud_detection.splitting.partitions import load_manifest, read_training_partitions
from fraud_detection.splitting.split import MANIFEST_NAME, ROLES, manifest_digest, split_dataset
from fraud_detection.synthetic import COLUMNS, make_transactions
from fraud_detection.workspace.costs import PRICES_URL

_CLAUSE_RE = re.compile(r"(\w+) eq '([^']*)'")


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
        assert url.startswith(PRICES_URL + "?")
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
            next_link = f"{PRICES_URL}?{urlencode({**query, '$skip': skip + self.page_size})}"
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
    def __init__(self, tmp_path, kaggle_csv):
        self.rows = make_transactions(ROWS, fraud_count=FRAUD, seed=5)
        for time, row in enumerate(self.rows):
            row["Time"] = float(time)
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
def frozen(tmp_path, kaggle_csv):
    """A synthetic split of 2000 rows, 400 fraud, frozen in tmp_path: test is rows 1600 to 1999."""
    return Frozen(tmp_path, kaggle_csv)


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
