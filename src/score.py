"""The Azure ML entry script of the fraud scoring endpoint (#69).

An online deployment runs it with `code` set to this `src` folder and `scoring_script: score.py`.
The Azure ML inference server calls `init()` once per worker, then `run()` for each request.

`init()` loads the registered model from `$AZUREML_MODEL_DIR/bundle` and checks it against the
tags in `FRAUD_MODEL_TAGS`; if it differs, `init()` fails and the server stops before it answers a
payment. `run()` answers every request with `answer_request`, so the endpoint gives exactly the
contract's answers: 200 with the score, 400 with the reason, or 500 "the payment was not scored",
which a body cut off in transit gets too.
See `fraud_detection.serving`, and "Serve it from Azure ML" in the README.
"""

import sys
from pathlib import Path

from azureml_inference_server_http.api.aml_request import rawhttp
from azureml_inference_server_http.api.aml_response import AMLResponse

# The server loads this file by its path and adds only the app root to sys.path, so the package
# next to it is found through this folder.
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from fraud_detection.serving import answer_request, model_from_environment  # noqa: E402

MODEL = None


def init():
    """Load the deployed model once, or refuse to start."""
    global MODEL
    MODEL = model_from_environment()


@rawhttp
def run(request):
    """Answer one payment with the contract's status and JSON."""
    status, text = answer_request(MODEL, request.stream, request.content_length)
    return AMLResponse(text, status, {"Content-Type": "application/json"})
