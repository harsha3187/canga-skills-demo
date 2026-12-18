"""The Azure ML entry script `src/score.py` and `fraud_detection.serving` (#69).

Each test publishes the shared walk's frozen winner with `evaluate_frozen`, lays its bundle out as
Azure ML mounts a model, at `$AZUREML_MODEL_DIR/bundle`, and takes the 12 registered tags from
`driver.model_tags`. The inference server's two modules are faked, and the script is loaded by its
path, as the server loads it. Nothing calls Azure.
"""

import dataclasses
import importlib.util
import io
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

from fraud_detection import serving
from fraud_detection.pipelines.driver import model_tags
from fraud_detection.pipelines.evaluate import (
    BUNDLE_FILES,
    BUNDLE_FOLDER,
    REPLAY_FOLDER,
    evaluate_frozen,
)
from fraud_detection.pipelines.tracking import job_run
from fraud_detection.scoring import (
    MAX_BODY_BYTES,
    NOT_SCORED,
    PLAN_NAME,
    REPLAY_TOLERANCE,
    IncompleteBody,
    ReplayRefused,
    ScoringModel,
    compare_replay,
)
from fraud_detection.serving import (
    MAX_TAGS_BYTES,
    MODEL_DIR_VARIABLE,
    TAGS_VARIABLE,
    ServingRefused,
    check_replay_plan,
)
from fraud_detection.workspace import render
from fraud_detection.workspace.config import (
    RENDER_DIR,
    PrivateConfig,
    load_settings,
)
from fraud_detection.workspace.render import RegisteredModel

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "azureml" / "workspace.toml"
SCRIPT = ROOT / "src" / "score.py"
SERVER = "azureml_inference_server_http"
# Never a real tag value, so a message that quotes a tag would show it.
SECRET = "s3cr3t-value"


class Response:
    """Records what the script gives the fake `AMLResponse`."""

    def __init__(self, message, status_code, response_headers=None):
        self.message, self.status_code = message, status_code
        self.headers = dict(response_headers or {})


class ShortReads(io.RawIOBase):
    """A request stream that returns at most 1000 bytes per read, and counts what it gave."""

    def __init__(self, data):
        self.data, self.given = data, 0

    def read(self, size=-1):
        size = len(self.data) if size is None or size < 0 else size
        chunk = self.data[self.given : self.given + min(size, 1000)]
        self.given += len(chunk)
        return chunk


class FailingRead(io.RawIOBase):
    """A request stream the server fails to read, as gunicorn fails a chunked body cut off."""

    def read(self, size=-1):
        raise OSError(SECRET)


class Served:
    """The frozen winner published, mounted as Azure ML mounts it, and the entry script to run."""

    def __init__(self, walk, tmp_path, mlflow, monkeypatch):
        self.monkeypatch = monkeypatch
        out = tmp_path / "out"
        with job_run(mlflow, walk.lineage.to_json()) as payloads:
            evaluate_frozen(
                walk.steps["freeze"],
                lineage=walk.lineage,
                **walk.data,
                test_folder=walk.frozen.folders["test"],
                claims_folder=tmp_path / "claims",
                out_folder=out,
                payloads=payloads,
            )
        self.tags = model_tags(out, walk.lineage)
        self.plan_text = (out / REPLAY_FOLDER / PLAN_NAME).read_text(encoding="utf-8")
        self.model_dir = tmp_path / "model"
        (self.model_dir / BUNDLE_FOLDER).mkdir(parents=True)
        for name in BUNDLE_FILES:
            shutil.copy2(out / BUNDLE_FOLDER / name, self.model_dir / BUNDLE_FOLDER / name)
        monkeypatch.setenv(MODEL_DIR_VARIABLE, str(self.model_dir))
        self.set_tags(self.tags)
        self.loads = 0
        load = serving.load_scoring_model

        def counted(*arguments, **keywords):
            self.loads += 1
            return load(*arguments, **keywords)

        monkeypatch.setattr(serving, "load_scoring_model", counted)
        self.wrapped = []
        self._fake_server()
        # The script puts its folder on sys.path; the test gives it a copy to change.
        monkeypatch.setattr(sys, "path", list(sys.path))

    def set_tags(self, tags):
        text = tags if isinstance(tags, str) else json.dumps(tags)
        self.monkeypatch.setenv(TAGS_VARIABLE, text)

    def _fake_server(self):
        def rawhttp(function):
            self.wrapped.append(function)
            return function

        names = [SERVER, f"{SERVER}.api", f"{SERVER}.api.aml_request", f"{SERVER}.api.aml_response"]
        modules = {name: types.ModuleType(name) for name in names}
        modules[f"{SERVER}.api.aml_request"].rawhttp = rawhttp
        modules[f"{SERVER}.api.aml_response"].AMLResponse = Response
        for name, module in modules.items():
            self.monkeypatch.setitem(sys.modules, name, module)

    def script(self):
        spec = importlib.util.spec_from_file_location("entry_module", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def started(self):
        script = self.script()
        script.init()
        return script

    def case_body(self, number=0):
        return json.loads(self.plan_text)["cases"][number]["body"]


@pytest.fixture
def served(walk, tmp_path, fake_mlflow, monkeypatch):
    return Served(walk, tmp_path, fake_mlflow, monkeypatch)


WHOLE = object()


def post(script, body, length=WHOLE):
    """Run the script on body, sent with a `Content-Length` of its size unless length is given."""
    stream = body if isinstance(body, io.RawIOBase) else io.BytesIO(body)
    if length is WHOLE:
        length = len(body.data if isinstance(body, ShortReads) else body)
    return script.run(types.SimpleNamespace(stream=stream, content_length=length))


def test_init_loads_the_model_once_and_every_request_goes_to_handle_request(served, monkeypatch):
    script = served.script()

    assert served.wrapped == [script.run]
    assert (served.loads, script.MODEL) == (0, None)

    script.init()

    assert served.loads == 1
    assert isinstance(script.MODEL, ScoringModel)
    assert script.MODEL.model_version == served.tags["model_version"]
    calls = []

    def answer(model, body):
        calls.append((model, body))
        return 418, '{"x": 1}'

    monkeypatch.setattr(serving, "handle_request", answer)
    responses = [
        post(script, b"first"),
        post(script, b""),
        post(script, b'{"Class": 1}', length=None),
        post(script, b"cut", length=10),
        post(script, FailingRead(), length=None),
    ]

    assert [model for model, _ in calls] == [script.MODEL] * 5
    assert [body for _, body in calls[:3]] == [b"first", b"", b'{"Class": 1}']
    assert [type(body) for _, body in calls[3:]] == [IncompleteBody] * 2
    assert [(r.status_code, r.message, r.headers) for r in responses] == [
        (418, '{"x": 1}', {"Content-Type": "application/json"})
    ] * 5
    assert served.loads == 1


def test_run_gives_the_contracts_answers(served, monkeypatch, caplog):
    script = served.started()
    valid = served.case_body()
    payment = json.loads(valid)

    scored = post(script, valid.encode())
    refused = post(script, json.dumps({**payment, "Class": 0}).encode())
    exact = ShortReads(valid.encode().rjust(MAX_BODY_BYTES))
    at_the_limit = post(script, exact)
    large = ShortReads(valid.encode().rjust(20 * MAX_BODY_BYTES))
    too_large = post(script, large)

    assert scored.status_code == 200
    assert scored.headers == {"Content-Type": "application/json"}
    answer = json.loads(scored.message)
    assert (answer["transaction_id"], answer["model_version"]) == (
        payment["transaction_id"],
        served.tags["model_version"],
    )
    assert (refused.status_code, json.loads(refused.message)) == (
        400,
        {"error": "Class is not accepted"},
    )
    assert at_the_limit.status_code == 200
    assert (too_large.status_code, json.loads(too_large.message)) == (
        400,
        {"error": f"the body is larger than {MAX_BODY_BYTES} bytes"},
    )
    assert large.given == MAX_BODY_BYTES + 1

    def fail(features):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(script, "MODEL", dataclasses.replace(script.MODEL, score_features=fail))
    failed = post(script, valid.encode())

    assert (failed.status_code, json.loads(failed.message)) == (500, {"error": NOT_SCORED})
    assert "was not scored" in caplog.text
    assert SECRET not in caplog.text


@pytest.mark.parametrize(
    ("sent", "length", "logged"),
    [
        ("whole", 32, "ended before its Content-Length"),
        ("whole", MAX_BODY_BYTES, "ended before its Content-Length"),
        ("failing", None, "was not read: OSError"),
    ],
    ids=["32 bytes short", "short of a length over the limit", "the read fails"],
)
def test_a_body_cut_off_in_transit_is_not_scored(served, caplog, sent, length, logged):
    script = served.started()
    valid = served.case_body().encode()
    body = valid if sent == "whole" else FailingRead()

    answer = post(script, body, length=None if length is None else len(valid) + length)

    assert (answer.status_code, json.loads(answer.message)) == (500, {"error": NOT_SCORED})
    assert answer.headers == {"Content-Type": "application/json"}
    assert logged in caplog.text
    assert "was not scored: IncompleteBody" in caplog.text
    assert SECRET not in caplog.text


def other(value):
    """A value of the same form as value, but different."""
    return value[:-1] + ("0" if value[-1] != "0" else "1")


@pytest.mark.parametrize("key", ["model_version", "threshold", "transform_id", "model_sha256"])
def test_init_refuses_a_bundle_that_differs_from_its_tags(served, key):
    changed = "0.25" if key == "threshold" else other(served.tags[key])
    served.set_tags({**served.tags, key: changed})
    script = served.script()

    with pytest.raises(ServingRefused, match="bundle") as refused:
        script.init()

    assert script.MODEL is None
    assert changed not in str(refused.value)


def edited(change):
    def text(tags):
        tags = dict(tags)
        change(tags)
        return json.dumps(tags)

    return text


MALFORMED = {
    "no replay_plan_id": edited(lambda tags: tags.pop("replay_plan_id")),
    "replay_plan_id not hex": edited(lambda tags: tags.update(replay_plan_id=SECRET)),
    "replay_plan_id upper case": edited(
        lambda tags: tags.update(replay_plan_id=tags["replay_plan_id"].upper())
    ),
    "an extra tag": edited(lambda tags: tags.update(extra=SECRET)),
    "a number": edited(lambda tags: tags.update(threshold=-0.05)),
    "no threshold": edited(lambda tags: tags.pop("threshold")),
    "not JSON": lambda tags: "not json " + SECRET,
    "a list": lambda tags: json.dumps([tags]),
    "a repeated key": lambda tags: json.dumps(tags)[:-1] + f', "threshold": "{SECRET}"}}',
}


@pytest.mark.parametrize("text", MALFORMED.values(), ids=list(MALFORMED))
def test_init_refuses_malformed_tags_before_loading(served, text):
    served.set_tags(text(served.tags))
    script = served.script()

    with pytest.raises(ServingRefused, match=TAGS_VARIABLE) as refused:
        script.init()

    assert (served.loads, script.MODEL) == (0, None)
    assert SECRET not in str(refused.value)


def test_init_refuses_tags_longer_than_8_kib(served):
    # Valid JSON, padded with spaces, so only the size check can refuse it.
    served.set_tags(json.dumps(served.tags).ljust(MAX_TAGS_BYTES + 1))
    script = served.script()

    with pytest.raises(ServingRefused, match=f"is larger than {MAX_TAGS_BYTES} bytes"):
        script.init()

    assert (served.loads, script.MODEL) == (0, None)


@pytest.mark.parametrize("missing", ["model dir", "tags", "bundle folder"])
def test_init_refuses_without_its_model_or_tags(served, monkeypatch, missing):
    if missing == "model dir":
        monkeypatch.delenv(MODEL_DIR_VARIABLE)
    elif missing == "tags":
        monkeypatch.setenv(TAGS_VARIABLE, "")
    else:
        shutil.rmtree(served.model_dir / BUNDLE_FOLDER)
    script = served.script()

    with pytest.raises(ServingRefused):
        script.init()

    assert (served.loads, script.MODEL) == (0, None)


def test_the_replay_through_the_entry_script_passes(served):
    plan = check_replay_plan(served.plan_text, served.tags)
    script = served.started()

    responses = [post(script, case.body.encode()) for case in plan.cases]
    report = compare_replay(plan, [(r.status_code, r.message) for r in responses])

    assert report.passed, report.mismatches
    assert report.cases == len(plan.cases) == 100
    assert report.max_score_difference <= REPLAY_TOLERANCE


def _rendered_tags(tags):
    """FRAUD_MODEL_TAGS as the deployment spec for a version with these tags sets it (#81)."""
    settings = load_settings(SETTINGS)
    private = PrivateConfig("0" * 8 + "-0000-4000-8000-" + "0" * 12, "rg", "ws", (), {}, "fraud")
    model = RegisteredModel(render.model_version_id(private, "3"), "fraud-detection", "3", tags)
    files = render.render_deployment(settings, private, model, ROOT / RENDER_DIR, "a" * 40)
    spec = json.loads(files["deployment.yml"].partition("\n")[2])
    return spec["environment_variables"][TAGS_VARIABLE]


def test_a_rendered_deployment_starts_and_a_wrong_threshold_tag_stops_it(served):
    served.set_tags(_rendered_tags(served.tags))

    assert isinstance(served.started().MODEL, ScoringModel)

    # The wrong-tag check #28 runs on Azure first (see the README): this one start must fail.
    served.set_tags(_rendered_tags({**served.tags, "threshold": "0.25"}))
    script = served.script()

    with pytest.raises(ServingRefused, match="the bundle differs from its tags: threshold"):
        script.init()

    assert script.MODEL is None


@pytest.mark.parametrize(
    ("key", "error"),
    [
        ("replay_plan_id", "not the expected plan"),
        ("model_version", "differs from the served tags: model_version"),
        ("threshold", "differs from the served tags: threshold"),
        ("split_id", "differs from the served tags: split_id"),
    ],
)
def test_a_replay_plan_that_is_not_the_tags_plan_is_refused(served, key, error):
    tags = {**served.tags, key: "0.25" if key == "threshold" else other(served.tags[key])}

    with pytest.raises(ReplayRefused, match=error):
        check_replay_plan(served.plan_text, tags)


def test_a_wrong_plan_id_tag_still_serves_but_its_replay_is_refused(served):
    # The bundle doesn't name its replay plan, so the endpoint can't check the plan ID itself
    # (decision D-73, approved by the owner as option A, D-94). The replay refuses the plan instead.
    tags = {**served.tags, "replay_plan_id": other(served.tags["replay_plan_id"])}
    served.set_tags(tags)

    script = served.started()

    assert isinstance(script.MODEL, ScoringModel)
    with pytest.raises(ReplayRefused, match="not the expected plan"):
        check_replay_plan(served.plan_text, tags)
