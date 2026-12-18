"""Tests for the ingest component: its work, its command line, and its Azure ML YAML.

Kaggle is replaced by a fake fetch that writes a synthetic file, so nothing contacts Kaggle.
"""

import hashlib
import json
import re
import shlex
import shutil
from pathlib import Path

import pytest

from fraud_detection.ingestion import __main__ as cli
from fraud_detection.ingestion import ingest as ingest_module
from fraud_detection.ingestion.ingest import REPORT_NAME, ingest
from fraud_detection.ingestion.source import (
    ATTRIBUTION,
    COLUMNS,
    LICENSE,
    LISTED_SIZE_BYTES,
    ExpectedDataset,
)
from fraud_detection.synthetic import make_transactions

ROWS = 30
FRAUD = 3
EXPECTED = ExpectedDataset(rows=ROWS, fraud_rows=FRAUD, columns=COLUMNS)
MARKER = "MARKER-7f3a9c"
COMPONENT = Path(__file__).resolve().parents[1] / "components" / "data"


@pytest.fixture
def rows():
    return make_transactions(ROWS, fraud_count=FRAUD, seed=11)


@pytest.fixture
def data(rows, kaggle_csv):
    return kaggle_csv(rows)


@pytest.fixture
def workdir(tmp_path):
    path = tmp_path / "work"
    path.mkdir()
    return path


@pytest.fixture
def outs(tmp_path):
    return {"data_out": tmp_path / "data", "report_out": tmp_path / "report"}


class FakeFetch:
    """Stands in for KaggleHub. It insists on the pinned handle and file name."""

    def __init__(self, data=b"", error=None, make=None):
        self.data = data
        self.error = error
        self.make = make
        self.calls = []

    def __call__(self, handle, *, path, output_dir):
        self.calls.append((handle, path, output_dir))
        assert handle == "mlg-ulb/creditcardfraud/versions/3"
        assert path == "creditcard.csv"
        if self.error is not None:
            raise self.error
        target = Path(output_dir) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.make is not None:
            return str(self.make(target))
        target.write_bytes(self.data)
        return str(target)


def run(mode, outs, workdir, *, pinned=None, fetch=None, staged=None):
    return ingest(
        mode,
        staged_csv=staged,
        expected=EXPECTED,
        pinned_sha256=pinned,
        fetch=fetch or FakeFetch(error=AssertionError("fetch must not be called")),
        workdir=workdir,
        **outs,
    )


def saved_report(outs):
    return json.loads((outs["report_out"] / REPORT_NAME).read_text())


def test_kaggle_mode_publishes_the_identical_file_and_a_full_report(data, outs, workdir):
    fetch = FakeFetch(data)

    result = run("kaggle", outs, workdir, fetch=fetch)

    assert result.passed
    assert fetch.calls[0][2].startswith(str(workdir))
    assert result.csv_path == outs["data_out"] / "creditcard.csv"
    assert result.csv_path.read_bytes() == data
    assert sorted(path.name for path in outs["data_out"].iterdir()) == ["creditcard.csv"]
    assert list(workdir.iterdir()) == []
    report = saved_report(outs)
    assert report == result.report
    assert report["source"]["mode"] == "kaggle"
    assert report["source"]["handle"] == "mlg-ulb/creditcardfraud/versions/3"
    assert report["source"]["version"] == 3
    assert report["source"]["license"] == LICENSE
    assert report["source"]["attribution"] == ATTRIBUTION
    assert report["file"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert report["file"]["size_bytes"] == len(data)
    assert report["counts"]["rows"] == ROWS
    assert report["counts"]["fraud_rows"] == FRAUD
    assert report["duplicates"]["duplicate_rows"] == 0
    assert report["problems"] == []


def test_an_unpinned_digest_and_an_unlisted_size_are_warnings(data, outs, workdir):
    result = run("kaggle", outs, workdir, fetch=FakeFetch(data))

    digest = hashlib.sha256(data).hexdigest()
    assert result.passed
    assert result.report["warnings"] == [
        f"sha256: no digest is pinned yet. Compare {digest} with your own download of version 3,"
        " then pin it in KAGGLE_V3_SHA256 through a reviewed change",
        f"size: {len(data)} bytes, but Kaggle lists {LISTED_SIZE_BYTES}",
    ]


def test_kaggle_mode_fails_when_the_pinned_digest_differs(data, outs, workdir):
    result = run("kaggle", outs, workdir, pinned="0" * 64, fetch=FakeFetch(data))

    assert not result.passed
    assert result.csv_path is None
    assert result.report["problems"] == [
        "sha256: the file does not match the pinned version 3 digest"
    ]
    assert list(outs["data_out"].iterdir()) == []


def test_staged_mode_is_refused_while_no_digest_is_pinned(data, outs, workdir, tmp_path):
    staged = tmp_path / "upload.csv"
    staged.write_bytes(data)

    result = run("staged", outs, workdir, staged=staged)

    assert not result.passed
    assert result.report["problems"] == [
        "staged: refused until the version 3 SHA-256 is pinned in KAGGLE_V3_SHA256 through a"
        " reviewed change"
    ]
    assert result.report["file"]["sha256"] is None
    assert list(outs["data_out"].iterdir()) == []
    assert saved_report(outs) == result.report


def test_staged_mode_passes_against_the_pinned_digest(data, outs, workdir, tmp_path):
    staged = tmp_path / "upload.csv"
    staged.write_bytes(data)

    result = run(
        "staged", outs, workdir, pinned=hashlib.sha256(data).hexdigest().upper(), staged=staged
    )

    assert result.passed
    assert result.report["source"]["mode"] == "staged"
    assert result.csv_path.read_bytes() == data
    assert [w for w in result.report["warnings"] if w.startswith("sha256")] == []


def test_staged_mode_fails_when_the_pinned_digest_differs(data, outs, workdir, tmp_path):
    staged = tmp_path / "upload.csv"
    staged.write_bytes(data)

    result = run("staged", outs, workdir, pinned="f" * 64, staged=staged)

    assert not result.passed
    assert (
        "sha256: the file does not match the pinned version 3 digest" in result.report["problems"]
    )
    assert list(outs["data_out"].iterdir()) == []


@pytest.mark.parametrize("kind", ["missing", "directory", "symlink"])
def test_a_staged_input_that_is_not_a_regular_file_is_refused(kind, data, outs, workdir, tmp_path):
    real = tmp_path / "real.csv"
    real.write_bytes(data)
    staged = tmp_path / "upload.csv"
    if kind == "directory":
        staged.mkdir()
    elif kind == "symlink":
        staged.symlink_to(real)

    result = run("staged", outs, workdir, pinned=hashlib.sha256(data).hexdigest(), staged=staged)

    assert result.report["problems"] == ["staged: the staged input is not a regular file"]
    assert list(outs["data_out"].iterdir()) == []


@pytest.mark.parametrize(
    ("mode", "start", "problem"),
    [
        (
            "staged",
            b"PK\x03\x04",
            "staged: the file is a zip archive, not an uncompressed CSV; upload the extracted"
            " creditcard.csv",
        ),
        (
            "staged",
            b"\x1f\x8b\x08\x00",
            "staged: the file is a gzip file, not an uncompressed CSV; upload the extracted"
            " creditcard.csv",
        ),
        ("kaggle", b"PK\x03\x04", "kaggle: the file is a zip archive, not an uncompressed CSV"),
    ],
)
def test_archives_are_refused(mode, start, problem, outs, workdir, tmp_path):
    archive = start + b"rest of an archive"
    staged = None
    if mode == "staged":
        staged = tmp_path / "upload.zip"
        staged.write_bytes(archive)

    result = run(
        mode,
        outs,
        workdir,
        pinned=hashlib.sha256(archive).hexdigest(),
        fetch=FakeFetch(archive),
        staged=staged,
    )

    assert result.report["problems"] == [problem]
    assert list(outs["data_out"].iterdir()) == []


def test_a_download_that_is_not_a_regular_file_fails(outs, workdir):
    def make_directory(target):
        target.mkdir()
        return target

    result = run("kaggle", outs, workdir, fetch=FakeFetch(make=make_directory))

    assert result.report["problems"] == [
        "kaggle: the download did not produce a regular creditcard.csv file"
    ]


def test_a_failed_download_names_only_the_error_type(outs, workdir):
    error = RuntimeError(f"https://{MARKER}.example/creditcard.csv token={MARKER}")

    result = run("kaggle", outs, workdir, fetch=FakeFetch(error=error))

    assert result.report["problems"] == [
        "kaggle: download failed (RuntimeError); if Kaggle now asks for sign-in, use the staged"
        " route"
    ]
    assert MARKER not in (outs["report_out"] / REPORT_NAME).read_text()


def test_a_later_failing_run_removes_every_earlier_output(data, outs, workdir):
    assert run("kaggle", outs, workdir, fetch=FakeFetch(data)).passed
    for folder, name in ((outs["data_out"], "creditcard.csv"), (outs["report_out"], REPORT_NAME)):
        (folder / f".{name}.partial").write_bytes(b"stale")

    result = run("kaggle", outs, workdir, fetch=FakeFetch(error=OSError("offline")))

    assert not result.passed
    assert list(outs["data_out"].iterdir()) == []
    assert [path.name for path in outs["report_out"].iterdir()] == [REPORT_NAME]
    assert not saved_report(outs)["passed"]


def test_a_failure_while_publishing_the_csv_leaves_nothing(data, outs, workdir, monkeypatch):
    def broken_copy(source, destination):
        Path(destination).write_bytes(b"half a file")
        raise OSError("disk full")

    monkeypatch.setattr(ingest_module.shutil, "copyfile", broken_copy)

    with pytest.raises(OSError, match="disk full"):
        run("kaggle", outs, workdir, fetch=FakeFetch(data))

    assert list(outs["data_out"].iterdir()) == []
    assert list(outs["report_out"].iterdir()) == []
    assert list(workdir.iterdir()) == []


def test_a_failure_while_writing_the_report_removes_the_published_csv(
    data, outs, workdir, monkeypatch
):
    def broken_report(report, destination):
        ingest_module._partial(destination).write_text("{")
        raise OSError("disk full")

    monkeypatch.setattr(ingest_module, "_publish_json", broken_report)

    with pytest.raises(OSError, match="disk full"):
        run("kaggle", outs, workdir, fetch=FakeFetch(data))

    assert list(outs["data_out"].iterdir()) == []
    assert list(outs["report_out"].iterdir()) == []


# Command line.


def cli_args(outs, *extra):
    return [
        *extra,
        "--data-out",
        str(outs["data_out"]),
        "--report-out",
        str(outs["report_out"]),
    ]


def run_cli(argv, *, pinned=None, fetch=None):
    return cli.main(argv, expected=EXPECTED, pinned_sha256=pinned, fetch=fetch or FakeFetch())


def test_the_command_line_exits_0_on_a_pass_and_never_prints_a_cell(data, rows, outs, capsys):
    code = run_cli(cli_args(outs, "--source", "kaggle"), fetch=FakeFetch(data))

    out, err = capsys.readouterr()
    digest = hashlib.sha256(data).hexdigest()
    assert code == 0
    assert out.splitlines()[:5] == [
        "source: kaggle (mlg-ulb/creditcardfraud/versions/3)",
        f"license: {LICENSE}",
        f"sha256: {digest} ({len(data)} bytes)",
        f"rows: {ROWS} of {ROWS} expected; fraud rows: {FRAUD} of {FRAUD} expected",
        "duplicate rows: 0; conflicting label groups: 0 (kept, not dropped)",
    ]
    assert out.splitlines()[-2:] == [
        f"report: {REPORT_NAME} in --report-out",
        "result: passed",
    ]
    assert str(outs["report_out"]) not in out
    assert err == ""
    report_text = (outs["report_out"] / REPORT_NAME).read_text()
    cells = {repr(float(row[f"V{i}"])) for row in rows for i in range(1, 29)}
    assert {cell for cell in cells if cell in out + err + report_text} == set()


def test_the_command_line_exits_1_on_a_failed_check_without_echoing_the_file(
    rows, kaggle_csv, outs, capsys
):
    bad = kaggle_csv(rows).replace(repr(float(rows[4]["V3"])).encode(), MARKER.encode(), 1)

    code = run_cli(cli_args(outs, "--source", "kaggle"), fetch=FakeFetch(bad))

    out, err = capsys.readouterr()
    assert code == 1
    assert "error: row 5, column V3: not a number" in err.splitlines()
    assert out.splitlines()[-1] == "result: failed"
    assert MARKER not in out + err + (outs["report_out"] / REPORT_NAME).read_text()
    assert list(outs["data_out"].iterdir()) == []


@pytest.mark.parametrize(
    "argv",
    [
        ["--source", MARKER, "--data-out", "d", "--report-out", "r"],
        ["--source", "kaggle", f"--{MARKER}", "--data-out", "d", "--report-out", "r"],
        ["--source", "kaggle", "--data-out", "d"],
        [MARKER],
    ],
)
def test_usage_errors_exit_2_with_a_fixed_message(argv, capsys):
    with pytest.raises(SystemExit) as raised:
        run_cli(argv)

    out, err = capsys.readouterr()
    assert raised.value.code == 2
    assert (out, err) == ("", cli.USAGE_ERROR)


@pytest.mark.parametrize(
    "extra", [["--source", "staged"], ["--source", "kaggle", "--staged-csv", "x"]]
)
def test_staged_csv_goes_only_with_staged_mode(extra, outs, capsys):
    code = run_cli(cli_args(outs, *extra))

    assert code == 2
    assert capsys.readouterr().err == (
        "error: --staged-csv is required with --source staged, and only there\n"
    )


def test_an_unexpected_error_prints_only_its_type(outs, capsys, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError(f"secret {MARKER}")

    monkeypatch.setattr(cli, "ingest", broken)

    code = run_cli(cli_args(outs, "--source", "kaggle"))

    out, err = capsys.readouterr()
    assert code == 2
    assert err == "error: unexpected ValueError; details are hidden\n"
    assert MARKER not in out


@pytest.mark.parametrize("error", [PermissionError, OSError])
def test_a_staged_file_that_cannot_be_copied_is_reported_and_exits_1(
    error, data, outs, workdir, tmp_path, capsys, monkeypatch
):
    staged = tmp_path / f"{MARKER}.csv"
    staged.write_bytes(data)
    left_when_reporting = []
    publish_json = ingest_module._publish_json

    def broken_copy(source, destination):
        Path(destination).write_bytes(b"half a file")
        raise error(f"cannot copy {source}: {MARKER}")

    def watched_publish_json(report, destination):
        left_when_reporting.extend(path for path in workdir.rglob("*") if path.is_file())
        publish_json(report, destination)

    monkeypatch.setattr(ingest_module.shutil, "copyfile", broken_copy)
    monkeypatch.setattr(ingest_module, "_publish_json", watched_publish_json)
    monkeypatch.setattr(ingest_module.tempfile, "tempdir", str(workdir))

    code = run_cli(
        cli_args(outs, "--source", "staged", "--staged-csv", str(staged)),
        pinned=hashlib.sha256(data).hexdigest(),
    )

    out, err = capsys.readouterr()
    report_text = (outs["report_out"] / REPORT_NAME).read_text()
    report = json.loads(report_text)
    problem = f"staged: could not copy the staged file ({error.__name__})"
    assert code == 1
    assert not report["passed"]
    assert report["problems"] == [problem]
    assert report["file"]["sha256"] is None
    assert f"error: {problem}" in err.splitlines()
    assert out.splitlines()[-1] == "result: failed"
    assert MARKER not in out + err + report_text
    assert list(outs["data_out"].iterdir()) == []
    assert left_when_reporting == []
    assert list(workdir.iterdir()) == []


def test_a_bug_in_the_staged_copy_exits_2_and_leaves_nothing(
    data, outs, workdir, tmp_path, capsys, monkeypatch
):
    # D-85: only an OSError from the copy is a report problem; a bug exits 2, not 1.
    staged = tmp_path / f"{MARKER}.csv"
    staged.write_bytes(data)
    copies = []

    def broken_copy(source, destination):
        copies.append((Path(source), Path(destination)))
        Path(destination).write_bytes(b"half a file")
        raise RuntimeError(f"bug while copying {source}: {MARKER}")

    monkeypatch.setattr(ingest_module.shutil, "copyfile", broken_copy)
    monkeypatch.setattr(ingest_module.tempfile, "tempdir", str(workdir))

    code = run_cli(
        cli_args(outs, "--source", "staged", "--staged-csv", str(staged)),
        pinned=hashlib.sha256(data).hexdigest(),
    )

    out, err = capsys.readouterr()
    [(source, destination)] = copies
    assert source == staged
    assert destination.is_relative_to(workdir)
    assert code == 2
    assert (out, err) == ("", "error: unexpected RuntimeError; details are hidden\n")
    assert list(outs["data_out"].iterdir()) == []
    assert list(outs["report_out"].iterdir()) == []
    assert list(workdir.iterdir()) == []


def test_an_unwritable_report_folder_exits_2_and_leaves_no_csv(data, outs, workdir, capsys):
    assert run("kaggle", outs, workdir, fetch=FakeFetch(data)).passed
    (outs["data_out"] / ".creditcard.csv.partial").write_bytes(b"stale")
    shutil.rmtree(outs["report_out"])
    outs["report_out"].write_text("a file, not a folder")

    code = run_cli(cli_args(outs, "--source", "kaggle"), fetch=FakeFetch(data))

    assert code == 2
    assert capsys.readouterr().err == "error: unexpected FileExistsError; details are hidden\n"
    assert list(outs["data_out"].iterdir()) == []


@pytest.fixture(scope="module")
def component(read_component_yaml):
    return read_component_yaml(COMPONENT / "component.yml")


def test_the_component_reruns_its_checks_and_declares_no_variables_or_secrets(component):
    assert component["type"] == "command"
    assert component["is_deterministic"] == "false"
    assert "environment_variables" not in component
    assert "environment_variables" not in component["environment"]
    assert (COMPONENT / component["code"]).resolve() == COMPONENT.parents[1] / "src"
    assert component["inputs"]["source"]["enum"] == ["kaggle", "staged"]
    assert component["inputs"]["source"]["default"] == "kaggle"
    assert component["inputs"]["staged_csv"]["optional"] == "true"
    for output in component["outputs"].values():
        assert (output["type"], output["mode"]) == ("uri_folder", "upload")


def test_the_component_environment_pins_every_package(component):
    text = (COMPONENT / component["environment"]["conda_file"]).read_text(encoding="utf-8")
    packages = re.findall(r"^ {6}- (\S+)$", text, re.MULTILINE)
    assert "kagglehub==1.0.3" in packages
    assert all(re.fullmatch(r"[a-z0-9-]+==[0-9][0-9a-z.]*", package) for package in packages)
    assert re.search(r":\d{8}\.v\d+$", component["environment"]["image"])


@pytest.mark.parametrize("source", ["kaggle", "staged"])
def test_the_component_command_matches_the_command_line(component, source):
    command = component["command"]
    used = set(re.findall(r"\$\{\{(inputs|outputs)\.(\w+)\}\}", command))
    declared = {("inputs", name) for name in component["inputs"]} | {
        ("outputs", name) for name in component["outputs"]
    }
    assert used == declared

    # Azure ML drops a $[[...]] part when its optional input is not supplied.
    optional = re.compile(r"\$\[\[(.*?)\]\]")
    command = optional.sub(r"\1" if source == "staged" else "", command)
    values = {
        "inputs.source": source,
        "inputs.staged_csv": "/mnt/inputs/creditcard.csv",
        "outputs.data": "/mnt/outputs/data",
        "outputs.report": "/mnt/outputs/report",
    }
    argv = shlex.split(re.sub(r"\$\{\{([\w.]+)\}\}", lambda m: values[m.group(1)], command))

    assert argv[:3] == ["python", "-m", "fraud_detection.ingestion"]
    args = cli.build_parser().parse_args(argv[3:])
    assert args.source == source
    assert (args.staged_csv is not None) == (source == "staged")
    assert str(args.data_out) == "/mnt/outputs/data"
    assert str(args.report_out) == "/mnt/outputs/report"
    choices = next(a.choices for a in cli.build_parser()._actions if a.dest == "source")
    assert list(choices) == component["inputs"]["source"]["enum"]
