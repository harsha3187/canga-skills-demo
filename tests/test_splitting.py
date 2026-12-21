"""Tests for the split step: the cuts, the guardrail, the manifest, the command and the component.

Every file is synthetic, and its digest is passed in the way the ingest tests pass theirs.
"""

import csv
import hashlib
import io
import json
import random
import re
import shlex
import subprocess
import sys
from itertools import accumulate
from pathlib import Path

import pytest

from fraud_detection.ingestion.source import ExpectedDataset
from fraud_detection.ingestion.validation import validate_csv
from fraud_detection.splitting import __main__ as cli
from fraud_detection.splitting import split as split_module
from fraud_detection.splitting.partitions import SplitRefused, load_manifest
from fraud_detection.splitting.split import (
    MANIFEST_NAME,
    PARTITION_COLUMNS,
    ROLES,
    TARGET_PERCENT,
    Cuts,
    SplitError,
    choose_cuts,
    manifest_digest,
    split_dataset,
)
from fraud_detection.synthetic import make_transactions

ROOT = Path(__file__).resolve().parents[1]
COMPONENT = ROOT / "components" / "split"
INGEST_COMPONENT = ROOT / "components" / "data"


def rows_at(times, labels, *, seed=0):
    """Synthetic rows with the given Time and Class values."""
    rows = make_transactions(len(times), fraud_count=0, seed=seed)
    for row, time, label in zip(rows, times, labels, strict=True):
        row["Time"], row["Class"] = float(time), label
    return rows


def one_per_second(fraud_by_window, *, rows=1000):
    """Rows with Time 0 to rows - 1, so the cuts land at 60% and 80%, with frauds at each start."""
    starts = (0, rows * 60 // 100, rows * 80 // 100)
    labels = [0] * rows
    for start, fraud in zip(starts, fraud_by_window, strict=True):
        for i in range(start, start + fraud):
            labels[i] = 1
    return rows_at(range(rows), labels)


class Split:
    """Runs the split on synthetic rows written to tmp_path, with their own digest pinned."""

    def __init__(self, tmp_path, kaggle_csv, rows, *, data=None, name="run"):
        self.rows = rows
        self.data = kaggle_csv(rows) if data is None else data
        self.source = tmp_path / f"{name}-creditcard.csv"
        self.source.write_bytes(self.data)
        self.expected = ExpectedDataset(rows=len(rows), fraud_rows=sum(r["Class"] for r in rows))
        self.pinned = hashlib.sha256(self.data).hexdigest()
        self.outs = {f"{role}_out": tmp_path / name / role for role in (*ROLES, "manifest")}

    def __call__(self, **overrides):
        options = {"expected": self.expected, "pinned_sha256": self.pinned, **overrides}
        options.setdefault("frozen_split_id", None)
        return split_dataset(self.source, **self.outs, **options)

    def argv(self, *, data=None, **outs):
        args = ["--data", str(self.source if data is None else data)]
        for key, path in {**self.outs, **outs}.items():
            args += [f"--{key.removesuffix('_out').replace('_', '-')}-out", str(path)]
        return args

    def cli(self, argv=None, **options):
        options = {
            "expected": self.expected,
            "pinned_sha256": self.pinned,
            "frozen_split_id": None,
            **options,
        }
        return cli.main(self.argv() if argv is None else argv, **options)

    def partition(self, role):
        path = self.outs[f"{role}_out"] / f"{role}.csv"
        return list(csv.reader(io.StringIO(path.read_text(encoding="ascii"), newline="")))

    def files(self):
        return sorted(
            path.relative_to(path.parents[1]).as_posix()
            for key in self.outs
            for path in self.outs[key].iterdir()
        )

    def manifest(self):
        return json.loads((self.outs["manifest_out"] / MANIFEST_NAME).read_text(encoding="utf-8"))


@pytest.fixture
def make_split(tmp_path, kaggle_csv):
    def make(rows, **kwargs):
        return Split(tmp_path, kaggle_csv, rows, **kwargs)

    return make


def brute_force_cuts(times):
    counts = {time: times.count(time) for time in set(times)}
    distinct = sorted(counts)
    before = list(accumulate(counts[time] for time in distinct))
    total = len(times)

    def worst(i, k):
        shares = (before[i], before[k] - before[i], total - before[k])
        return max(
            abs(100 * n - TARGET_PERCENT[r] * total) for n, r in zip(shares, ROLES, strict=True)
        )

    pairs = [(i, k) for i in range(len(distinct) - 2) for k in range(i + 1, len(distinct) - 1)]
    i, k = min(pairs, key=lambda pair: (worst(*pair), pair))
    return Cuts(validation_start=distinct[i + 1], test_start=distinct[k + 1])


def times_of(group_sizes):
    return [float(group) for group, size in enumerate(group_sizes) for _ in range(size)]


# The cuts.


def test_the_cuts_are_the_best_pair_with_ties_to_the_earliest_on_random_groups():
    rng = random.Random(4)
    for _ in range(300):
        sizes = [rng.choice([1, 2, 3, rng.randint(1, 300)]) for _ in range(rng.randint(3, 15))]
        times = times_of(sizes)
        rng.shuffle(times)
        assert choose_cuts(times) == brute_force_cuts(times), sizes


@pytest.mark.parametrize(
    ("group_sizes", "expected"),
    [
        # Moving each cut on its own gives 59.4/21.2/19.4; together they give 60.8/19.8/19.4.
        ((594, 14, 198, 194), Cuts(validation_start=2.0, test_start=3.0)),
        # Ending validation at 790 or 793 rows is equally good; the earlier wins.
        ((590, 200, 3, 2, 205), Cuts(validation_start=1.0, test_start=2.0)),
    ],
)
def test_both_cuts_are_chosen_together(group_sizes, expected):
    assert choose_cuts(times_of(group_sizes)) == expected


def test_no_cut_exists_with_fewer_than_three_distinct_times():
    with pytest.raises(SplitError, match="fewer than three distinct Time values"):
        choose_cuts([5.0, 5.0, 7.0, 7.0])


# The partitions and the manifest.


@pytest.mark.parametrize("layout", ["lf", "crlf", "no final newline"])
def test_each_source_row_is_in_one_partition_once_with_its_cells_and_every_time_whole(
    make_split, kaggle_csv, layout
):
    rows = make_transactions(3000, fraud_count=600, seed=3)
    rows[11] = dict(rows[10], V1=-0.0)
    rows[10]["V1"] = 0.0
    random.Random(1).shuffle(rows)  # Unsorted times.
    data = kaggle_csv(rows, newline="\r\n" if layout == "crlf" else "\n")
    if layout == "no final newline":
        data = data[:-1]
    split = make_split(rows, data=data)

    result = split()

    assert result.status == "frozen"
    source_lines = data.decode().replace('"', "").splitlines()[1:]
    roles_by_time, seen = {}, []
    for role in ROLES:
        lines = split.partition(role)
        assert lines[0] == list(PARTITION_COLUMNS)
        for row in lines[1:]:
            row_id = int(row[0])
            assert ",".join(row[1:]) == source_lines[row_id]
            roles_by_time.setdefault(float(row[1]), set()).add(role)
            seen.append(row_id)
        assert [int(row[0]) for row in lines[1:]] == sorted(int(row[0]) for row in lines[1:])
        share = (len(lines) - 1) / len(rows)
        assert abs(share - TARGET_PERCENT[role] / 100) <= 0.01
    assert sorted(seen) == list(range(len(rows)))
    assert all(len(roles) == 1 for roles in roles_by_time.values())
    assert len(roles_by_time) < len(rows)  # Some times repeat, and their rows stayed together.
    partitions = result.manifest["partitions"]
    assert partitions["train"]["last_time"] < partitions["validation"]["first_time"]
    assert partitions["validation"]["last_time"] < partitions["test"]["first_time"]
    assert result.manifest["cross_partition"] == {
        "shared_times": 0,
        "duplicate_groups": 0,
        "conflicting_label_groups": 0,
        "same_inputs_other_time_groups": 0,
    }


def test_the_manifest_records_counts_hashes_and_prevalence_and_its_id_is_its_digest(make_split):
    split = make_split(one_per_second((60, 50, 50)))

    manifest = split().manifest

    assert manifest == split.manifest()
    assert manifest["split_id"] == manifest_digest(manifest)
    assert manifest["status"] == "frozen"
    assert manifest["cuts"] == {"validation_start_time": 600.0, "test_start_time": 800.0}
    assert manifest["source"]["sha256"] == split.pinned
    for role, (rows, fraud) in zip(ROLES, [(600, 60), (200, 50), (200, 50)], strict=True):
        partition = manifest["partitions"][role]
        data = (split.outs[f"{role}_out"] / f"{role}.csv").read_bytes()
        assert (partition["rows"], partition["fraud_rows"]) == (rows, fraud)
        assert partition["prevalence"] == fraud / rows
        assert partition["file_sha256"] == hashlib.sha256(data).hexdigest()
        assert partition["file_size_bytes"] == len(data)
    assert manifest["review"] == manifest["problems"] == manifest["warnings"] == []


def test_duplicates_and_conflicting_labels_are_kept_and_counted_and_test_rows_are_not_named(
    make_split,
):
    rows = one_per_second((60, 50, 50))
    for copy in (101, 102):
        rows[copy] = dict(rows[100])
    for row_id in (200, 700, 900):
        rows[row_id + 1] = dict(rows[row_id], Class=1 - rows[row_id]["Class"])
    split = make_split(rows)

    manifest = split().manifest

    assert manifest["status"] == "frozen"
    partitions = manifest["partitions"]
    assert sum(partitions[role]["rows"] for role in ROLES) == len(rows)
    assert (partitions["train"]["duplicate_rows"], partitions["train"]["duplicate_groups"]) == (
        2,
        1,
    )
    assert partitions["train"]["conflicting_row_ids"] == [200, 201]
    assert partitions["validation"]["conflicting_row_ids"] == [700, 701]
    assert partitions["test"]["conflicting_row_ids"] is None
    assert partitions["test"]["conflicting_label_rows"] == 2
    report = validate_csv(split.source, split.expected)
    for key in ("duplicate_rows", "duplicate_groups", "conflicting_label_groups"):
        assert sum(partitions[role][key] for role in ROLES) == getattr(report, key)
    assert manifest["cross_partition"]["conflicting_label_groups"] == 0
    assert len(manifest["warnings"]) == 3
    # The reader takes a frozen split with warnings, as the producer wrote it.
    loaded = load_manifest(split.outs["manifest_out"], split_id=manifest["split_id"])
    assert loaded.split_id == manifest["split_id"]


def test_rows_that_differ_only_in_time_are_counted_and_only_reported(make_split, capsys):
    # Train is Time 0 to 599, validation 600 to 799 and test 800 to 999.
    rows = one_per_second((60, 50, 50))
    # Same V1 to V28 and Amount at other Times. One group is in all three partitions, one is only in
    # train and test, and one is in train and validation with another label: 3 groups, not 5 pairs.
    # Each test row has -0.0 where its train row has 0.0, and still matches.
    rows[100]["V1"] = 0.0
    rows[650] = dict(rows[100], Time=650.0)
    rows[950] = dict(rows[100], Time=950.0, V1=-0.0)
    rows[150]["V1"] = 0.0
    rows[960] = dict(rows[150], Time=960.0, V1=-0.0)
    rows[700] = dict(rows[10], Time=700.0, Class=0)
    # Inside train: a pair at two Times, and an exact copy, Time too, with a third row at another
    # Time. The exact copy is counted the old way as well.
    rows[201] = dict(rows[200], Time=201.0)
    rows[301] = dict(rows[300])
    rows[302] = dict(rows[300], Time=302.0)
    split = make_split(rows)

    assert split.cli() == 0

    manifest = split.manifest()
    assert (manifest["status"], manifest["review"], manifest["problems"]) == ("frozen", [], [])
    assert manifest["cuts"] == {"validation_start_time": 600.0, "test_start_time": 800.0}
    partitions = manifest["partitions"]
    assert [partitions[role]["rows"] for role in ROLES] == [600, 200, 200]
    assert [partitions[role]["same_inputs_other_time_groups"] for role in ROLES] == [2, 0, 0]
    assert [partitions[role]["duplicate_groups"] for role in ROLES] == [1, 0, 0]
    assert manifest["cross_partition"] == {
        "shared_times": 0,
        "duplicate_groups": 0,
        "conflicting_label_groups": 0,
        "same_inputs_other_time_groups": 3,
    }
    warning = (
        "cross_partition: 3 groups of rows with the same V1 to V28 and Amount at different times"
        " are in two or more partitions; kept, reported only"
    )
    assert manifest["warnings"] == [warning]
    assert f"warning: {warning}" in capsys.readouterr().out.splitlines()
    assert split.files() == [
        f"manifest/{MANIFEST_NAME}",
        "test/test.csv",
        "train/train.csv",
        "validation/validation.csv",
    ]
    loaded = load_manifest(split.outs["manifest_out"], split_id=manifest["split_id"])
    assert loaded.split_id == manifest["split_id"]


# A Time group is never split, so a real file can't put a time or an exact copy in two partitions.
@pytest.mark.parametrize(
    "key", ["shared_times", "duplicate_groups", "conflicting_label_groups", "a new count"]
)
def test_any_cross_partition_count_but_the_reported_one_still_fails_the_split(
    make_split, monkeypatch, key
):
    count = split_module._cross_partition
    monkeypatch.setattr(
        split_module, "_cross_partition", lambda role_of, rows: {**count(role_of, rows), key: 1}
    )
    split = make_split(one_per_second((60, 50, 50)))

    manifest = split().manifest

    assert manifest["status"] == "failed"
    assert manifest["problems"] == ["split: a time or an identical input is in two partitions"]
    assert split.files() == [f"manifest/{MANIFEST_NAME}"]


def test_two_runs_on_the_same_file_write_the_same_bytes(make_split):
    rows = make_transactions(2000, fraud_count=400, seed=8)
    first, second = make_split(rows, name="first"), make_split(rows, name="second")

    assert first().manifest == second().manifest
    for key, folder in first.outs.items():
        for path in folder.iterdir():
            assert path.read_bytes() == (second.outs[key] / path.name).read_bytes()


# The guardrail: nothing is published unless the split is frozen.


@pytest.mark.parametrize(
    ("fraud_by_window", "reason"),
    [
        ((60, 49, 50), "validation: 49 fraud rows, fewer than the 50 needed"),
        ((60, 50, 49), "test: 49 fraud rows, fewer than the 50 needed"),
        ((0, 50, 50), "train: no fraud rows"),
        ((60, 200, 50), "validation: no legitimate rows"),
    ],
)
def test_too_few_fraud_or_legitimate_rows_pauses_the_split_and_publishes_no_partition(
    make_split, capsys, fraud_by_window, reason
):
    split = make_split(one_per_second(fraud_by_window))

    assert split.cli() == 1

    out = capsys.readouterr().out
    assert f"review: {reason}" in out
    assert out.endswith("result: needs review\n")
    manifest = split.manifest()
    assert (manifest["status"], manifest["review"]) == ("needs_review", [reason])
    assert manifest["partitions"]["test"]["fraud_rows"] == fraud_by_window[2]
    assert split.files() == [f"manifest/{MANIFEST_NAME}"]


def test_a_split_frozen_under_looser_rules_is_refused_by_the_reader(make_split, monkeypatch):
    split = make_split(one_per_second((10, 2, 2)))
    with monkeypatch.context() as patch:
        patch.setattr(split_module, "MIN_EVALUATION_FRAUD_ROWS", 1)
        result = split()
    folder = split.outs["manifest_out"]

    assert result.status == "frozen"
    with pytest.raises(SplitRefused, match="its method is not the one this code writes"):
        load_manifest(folder, split_id=result.manifest["split_id"])

    manifest = split.manifest()
    manifest["method"]["min_evaluation_fraud_rows"] = 50
    manifest["split_id"] = manifest_digest(manifest)
    (folder / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    reasons = (
        "validation: 2 fraud rows, fewer than the 50 needed;"
        " test: 2 fraud rows, fewer than the 50 needed"
    )
    with pytest.raises(SplitRefused, match=re.escape(f"breaks the split's guardrails: {reasons}")):
        load_manifest(folder, split_id=manifest["split_id"])


@pytest.mark.parametrize(
    ("group_sizes", "status"), [((610, 190, 200), "frozen"), ((611, 189, 200), "needs_review")]
)
def test_a_share_exactly_one_point_off_freezes_and_one_further_off_pauses(
    make_split, group_sizes, status
):
    times = times_of(group_sizes)
    labels = [1 if i % 3 == 0 else 0 for i in range(len(times))]

    manifest = make_split(rows_at(times, labels))().manifest

    assert manifest["status"] == status
    if status == "needs_review":
        assert manifest["review"] == [
            "train: 61.10% of rows, more than 1 point from the 60% target",
            "validation: 18.90% of rows, more than 1 point from the 20% target",
        ]


def test_fewer_than_three_distinct_times_fails(make_split):
    labels = [i % 2 for i in range(100)]

    manifest = make_split(rows_at([1] * 50 + [2] * 50, labels))().manifest

    assert manifest["status"] == "failed"
    assert manifest["problems"] == [
        "split: fewer than three distinct Time values, so no three-way cut exists"
    ]


# The input checks.


def test_the_split_refuses_while_no_digest_is_pinned_and_publishes_only_the_manifest(make_split):
    split = make_split(one_per_second((60, 50, 50)))

    manifest = split(pinned_sha256=None).manifest

    assert manifest["status"] == "failed"
    assert manifest["problems"][0].startswith("data: refused until the version 3 SHA-256 is pinned")
    assert manifest["source"]["sha256"] is None
    assert split.files() == [f"manifest/{MANIFEST_NAME}"]


def test_a_file_that_does_not_match_the_pinned_digest_is_refused(make_split):
    split = make_split(one_per_second((60, 50, 50)))

    manifest = split(pinned_sha256=hashlib.sha256(b"registered").hexdigest()).manifest

    assert manifest["problems"] == ["data: the file does not match the pinned version 3 digest"]
    assert split.files() == [f"manifest/{MANIFEST_NAME}"]


def test_a_folder_in_place_of_the_file_is_refused(make_split):
    split = make_split(one_per_second((60, 50, 50)))
    split.source.unlink()
    split.source.mkdir()

    assert split().manifest["problems"] == ["data: the input is not a regular file"]


def test_a_file_that_fails_the_ingest_checks_is_refused(make_split):
    split = make_split(one_per_second((60, 50, 50)))

    manifest = split(expected=ExpectedDataset(rows=1000, fraud_rows=161)).manifest

    assert manifest["status"] == "failed"
    assert manifest["problems"] == ["fraud rows: expected 161, found 160"]
    assert split.files() == [f"manifest/{MANIFEST_NAME}"]


def test_a_split_with_another_id_than_the_pinned_one_fails_and_publishes_no_partition(make_split):
    split = make_split(one_per_second((60, 50, 50)))
    split_id = split().manifest["split_id"]

    assert split(frozen_split_id=split_id).status == "frozen"

    manifest = split(frozen_split_id="0" * 64).manifest
    assert manifest["status"] == "failed"
    assert manifest["problems"] == [
        f"split: this split's ID {split_id} is not the pinned FROZEN_SPLIT_ID {'0' * 64}"
    ]
    assert split.files() == [f"manifest/{MANIFEST_NAME}"]


# Output folders and errors.


@pytest.mark.parametrize(
    "outs",
    [
        lambda split: {"test_out": split.outs["train_out"]},
        lambda split: {"test_out": split.outs["train_out"] / "test"},
        lambda split: {"manifest_out": split.source.parent},
    ],
    ids=["the same folder", "one inside another", "a folder holding --data"],
)
def test_overlapping_output_folders_are_refused_before_anything_is_touched(
    make_split, capsys, outs
):
    split = make_split(one_per_second((60, 50, 50)))
    assert split.cli() == 0
    before = {path: path.read_bytes() for path in split.source.parent.rglob("*") if path.is_file()}
    capsys.readouterr()

    assert split.cli(split.argv(**outs(split))) == 2

    assert capsys.readouterr().err == f"error: {split_module.OUTPUT_CONFLICT}\n"
    after = {path: path.read_bytes() for path in split.source.parent.rglob("*") if path.is_file()}
    assert after == before


def test_a_link_to_the_input_inside_an_output_folder_is_refused(make_split, capsys):
    split = make_split(one_per_second((60, 50, 50)))
    assert split.cli() == 0
    link = split.outs["train_out"] / "train.csv"
    link.unlink()
    link.symlink_to(split.source)
    capsys.readouterr()

    assert split.cli(split.argv(data=link)) == 2

    assert capsys.readouterr().err == f"error: {split_module.OUTPUT_CONFLICT}\n"
    assert link.is_symlink()
    assert (split.outs["manifest_out"] / MANIFEST_NAME).is_file()


def test_a_cleanup_failure_still_removes_the_old_manifest_and_partitions(make_split, capsys):
    split = make_split(one_per_second((60, 50, 50)))
    assert split.cli() == 0
    (split.outs["train_out"] / ".train.csv.partial").mkdir()

    assert split.cli() == 2

    assert capsys.readouterr().err.endswith("details are hidden\n")
    assert split.files() == ["train/.train.csv.partial"]


def test_an_unexpected_error_removes_every_output_and_hides_its_details(
    make_split, capsys, monkeypatch
):
    split = make_split(one_per_second((60, 50, 50)))
    assert split.cli() == 0

    def fail(local, paths, role_of):
        paths["train"].with_name(".train.csv.partial").write_bytes(b"half")
        raise RuntimeError("secret detail")

    monkeypatch.setattr(split_module, "_write_partitions", fail)

    assert split.cli() == 2
    assert capsys.readouterr().err == "error: unexpected RuntimeError; details are hidden\n"
    assert split.files() == []


# The command and the component.


def test_the_command_prints_counts_only_and_exits_0_when_frozen(make_split, capsys):
    rows = one_per_second((60, 50, 50))
    rows[650]["Amount"] = 4242.17
    split = make_split(rows)

    assert split.cli() == 0

    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert lines[0] == f"source: sha256 {split.pinned} ({len(split.data)} bytes)"
    assert "cuts: validation from Time 600.0, test from Time 800.0" in lines
    assert "validation: 200 rows (20.00%), 50 fraud (25.0000%), Time 600.0 to 799.0" in lines
    assert lines[-3:] == [
        f"split: {split.manifest()['split_id']}",
        f"manifest: {MANIFEST_NAME} in --manifest-out",
        "result: frozen",
    ]
    assert captured.err == ""
    assert "4242.17" not in captured.out


def test_a_bad_command_line_exits_2_without_repeating_it(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--data", "x", "--unknown-MARKER"])

    assert exit_info.value.code == 2
    assert capsys.readouterr().err == cli.USAGE_ERROR


def test_the_command_has_help(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])

    assert exit_info.value.code == 0
    assert "--validation-out" in capsys.readouterr().out


def test_the_command_imports_only_the_standard_library():
    code = (
        "import sys, fraud_detection.splitting.__main__;"
        " print(sorted({'numpy', 'torch'} & set(sys.modules)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        check=True,
        text=True,
        env={"PYTHONPATH": str(ROOT / "src")},
    )

    assert result.stdout == "[]\n"


@pytest.fixture(scope="module")
def component(read_component_yaml):
    return read_component_yaml(COMPONENT / "component.yml")


def test_the_component_never_reuses_a_run_and_publishes_four_separate_folders(
    component, read_component_yaml
):
    assert component["type"] == "command"
    assert component["is_deterministic"] == "false"
    assert "environment_variables" not in component
    assert component["inputs"] == {
        "data": {
            "type": "uri_file",
            "mode": "ro_mount",
            "description": component["inputs"]["data"]["description"],
        }
    }
    assert list(component["outputs"]) == [*ROLES, "manifest"]
    for output in component["outputs"].values():
        assert (output["type"], output["mode"]) == ("uri_folder", "upload")
        assert "path" not in output
    assert (COMPONENT / component["code"]).resolve() == ROOT / "src"
    ingest = read_component_yaml(INGEST_COMPONENT / "component.yml")
    assert component["environment"]["image"] == ingest["environment"]["image"]


def test_the_component_environment_is_python_alone(component):
    text = (COMPONENT / component["environment"]["conda_file"]).read_text(encoding="utf-8")

    assert re.findall(r"^ {2}- (\S+)$", text, re.MULTILINE) == [
        "conda-forge",
        "nodefaults",
        "python=3.12",
    ]


def test_the_component_command_matches_the_command_line(component):
    command = component["command"]
    used = set(re.findall(r"\$\{\{(inputs|outputs)\.(\w+)\}\}", command))
    declared = {("inputs", name) for name in component["inputs"]} | {
        ("outputs", name) for name in component["outputs"]
    }
    assert used == declared

    argv = shlex.split(re.sub(r"\$\{\{(\w+)\.(\w+)\}\}", r"/mnt/\1/\2", command))

    assert argv[:3] == ["python", "-m", "fraud_detection.splitting"]
    args = cli.build_parser().parse_args(argv[3:])
    assert str(args.data) == "/mnt/inputs/data"
    for name in component["outputs"]:
        assert str(getattr(args, f"{name}_out")) == f"/mnt/outputs/{name}"
