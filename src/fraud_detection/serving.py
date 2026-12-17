"""Serve the scoring contract from an Azure ML online deployment (#69).

The entry script, `src/score.py`, runs under the Azure ML inference server. Its `init()` calls
`model_from_environment` once, and its `run()` answers every request with `answer_request`, which
gives every body to `handle_request`.

The deployment gives the registered model's 12 tags in the environment variable `FRAUD_MODEL_TAGS`,
as one JSON object of strings, and the server mounts the model at `$AZUREML_MODEL_DIR/bundle`.
The tags name every file of the bundle, so `init()` refuses a bundle that differs from them, and
the server stops before it answers a payment. For example, a `threshold` tag of `"0.25"` on a
bundle frozen at `-0.0527...` gives `the bundle differs from its tags: threshold`.

The bundle doesn't name its replay plan, so the endpoint only needs a well-formed `replay_plan_id`
tag. #28 checks the plan with `check_replay_plan` and the registry's tags before it replays.

A refusal names a variable or tag keys, never a value: the server logs it.
"""

import logging
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import BinaryIO

from fraud_detection.pipelines.evaluate import (
    BUNDLE_FOLDER,
    MODEL_TAGS,
    EvaluationRefused,
    load_scoring_model,
)
from fraud_detection.scoring import (
    MAX_BODY_BYTES,
    IncompleteBody,
    ReplayPlan,
    ReplayRefused,
    ScoringModel,
    _loads,
    _Unreadable,
    handle_request,
)

MODEL_DIR_VARIABLE = "AZUREML_MODEL_DIR"
TAGS_VARIABLE = "FRAUD_MODEL_TAGS"
# The registered model's tags (see `driver.model_tags`): `MODEL_TAGS` and the replay plan's ID.
SERVED_TAGS: tuple[str, ...] = (*MODEL_TAGS, "replay_plan_id")
MAX_TAGS_BYTES = 8192
_HEX64 = re.compile(r"[0-9a-f]{64}")
_LOG = logging.getLogger(__name__)


class ServingRefused(Exception):
    """The endpoint can't serve this model. The message never quotes a tag, so it is safe to log."""


def served_tags(value: str | bytes | Mapping[str, object]) -> dict[str, str]:
    """The 12 served tags, from the text of `FRAUD_MODEL_TAGS` or a registered model's tags.

    Exactly the keys of `SERVED_TAGS`, each with a string value, and `replay_plan_id` 64 lowercase
    hexadecimal characters. For example `{"threshold": "0.8125", ...}`, not `{"threshold": 0.8125}`.
    """
    what = TAGS_VARIABLE if isinstance(value, str | bytes | bytearray) else "the tags"
    if isinstance(value, str | bytes | bytearray):
        try:
            value = _loads(value, MAX_TAGS_BYTES, what, parse_float=float, parse_int=int)
        except _Unreadable as error:
            raise ServingRefused(str(error)) from None
    if not isinstance(value, Mapping):
        raise ServingRefused(f"{what} must be an object of tags")
    missing = [key for key in SERVED_TAGS if key not in value]
    if missing:
        raise ServingRefused(f"{what} lacks the tags: {', '.join(missing)}")
    if len(value) != len(SERVED_TAGS):
        raise ServingRefused(f"{what} holds tags other than the {len(SERVED_TAGS)} served ones")
    not_text = [key for key in SERVED_TAGS if not isinstance(value[key], str)]
    if not_text:
        raise ServingRefused(f"{what} must hold text values: {', '.join(not_text)}")
    if not _HEX64.fullmatch(value["replay_plan_id"]):
        raise ServingRefused(f"{what}: replay_plan_id is not 64 lowercase hexadecimal characters")
    return {key: value[key] for key in SERVED_TAGS}


def read_body(stream: BinaryIO, limit: int = MAX_BODY_BYTES) -> bytes:
    """At most limit + 1 bytes of a request body, so `handle_request` refuses a larger one.

    A stream may return fewer bytes than asked, so it reads until it has limit + 1 or the body
    ends. For example, a 1 MB body costs the script 16,385 bytes and gets the contract's 400. The
    limit bounds what the script holds, not what the server reads: gunicorn may read up to 1 MiB of
    a larger body ahead of the script, in one read.
    """
    chunks: list[bytes] = []
    size = 0
    while size <= limit:
        chunk = stream.read(limit + 1 - size)
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks)[: limit + 1]


def answer_request(
    model: ScoringModel, stream: BinaryIO, length: int | None = None
) -> tuple[int, str]:
    """`handle_request`'s answer to one request, given its body stream.

    length is the request's `Content-Length`, or None when it has none, as with a chunked body.
    A body that ends before its `Content-Length`, or that the server fails to read, goes to
    `handle_request` as an `IncompleteBody`, which gets the fixed 500 "the payment was not scored",
    so a payment cut off in transit is never scored. For example, a valid payment sent with a
    `Content-Length` 32 bytes larger than it gets 500, not 200. The log names the error's type only.
    """
    body: bytes | IncompleteBody
    try:
        body = read_body(stream)
    except Exception as error:
        _LOG.error("a request body was not read: %s", type(error).__name__)
        body = IncompleteBody("the server failed to read the body")
    else:
        if length is not None and len(body) < min(length, MAX_BODY_BYTES + 1):
            _LOG.error("a request body ended before its Content-Length")
            body = IncompleteBody("the body ended before its Content-Length")
    return handle_request(model, body)


def load_served_model(bundle_folder: Path, tags: Mapping[str, object]) -> ScoringModel:
    """The frozen winner in bundle_folder, or `ServingRefused` if it differs from its tags."""
    checked = served_tags(tags)
    try:
        return load_scoring_model(Path(bundle_folder), {key: checked[key] for key in MODEL_TAGS})
    except EvaluationRefused as error:
        raise ServingRefused(str(error)) from None


def model_from_environment(environ: Mapping[str, str] | None = None) -> ScoringModel:
    """The deployed model, from `$AZUREML_MODEL_DIR/bundle` and the tags in `FRAUD_MODEL_TAGS`."""
    environ = os.environ if environ is None else environ
    unset = [name for name in (MODEL_DIR_VARIABLE, TAGS_VARIABLE) if not environ.get(name)]
    if unset:
        raise ServingRefused(f"the deployment must set {', '.join(unset)}")
    tags = served_tags(environ[TAGS_VARIABLE])
    bundle_folder = Path(environ[MODEL_DIR_VARIABLE]) / BUNDLE_FOLDER
    if not bundle_folder.is_dir():
        raise ServingRefused(f"{MODEL_DIR_VARIABLE} holds no {BUNDLE_FOLDER} folder")
    return load_served_model(bundle_folder, tags)


def check_replay_plan(text: str | bytes, tags: str | bytes | Mapping[str, object]) -> ReplayPlan:
    """The replay plan, if it is the one the served tags name, for their model and threshold.

    #28 calls it with the registered model's tags before it sends any case. It raises
    `ServingRefused` for malformed tags, and `ReplayRefused` for a plan that isn't theirs: another
    `replay_plan_id`, or another split, model version or threshold.
    """
    checked = served_tags(tags)
    plan = ReplayPlan.from_json(text, expected_id=checked["replay_plan_id"])
    found = {
        "split_id": plan.split_id,
        "model_version": plan.model_version,
        "threshold": repr(plan.threshold),
    }
    differ = sorted(key for key, value in found.items() if value != checked[key])
    if differ:
        raise ReplayRefused(f"the replay plan differs from the served tags: {', '.join(differ)}")
    return plan
