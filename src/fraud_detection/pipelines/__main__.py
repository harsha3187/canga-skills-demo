"""Command line: `python -m fraud_detection.pipelines <command>`.

The commands are `train`, `select`, `evaluate`, `publish`, `render` and `run`. `train`, `select`,
`evaluate` and `publish` are what the Azure ML jobs run; their component files pass every option.
`render` writes the five pipeline documents, and `run` submits them, for the owner. For example,
`run publish --attempt 2` submits the second publication of a stored test result, after the first
one failed (#78).

Exit codes: 0 on success; 1 when a check refused, with a message that quotes no file value; 2 for a
bad command line or an unexpected error, whose details are hidden.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NoReturn

from fraud_detection.evaluation import FALSE_ALARM_TARGET_PER_10K
from fraud_detection.features import TransformRefused
from fraud_detection.ingestion.registration import AzureCallFailed, RegistrationRefused
from fraud_detection.pipelines import driver
from fraud_detection.pipelines.evaluate import EvaluationRefused, evaluate_frozen, publish_stored
from fraud_detection.pipelines.graph import GraphRefused
from fraud_detection.pipelines.plan import RUN_IDS, PlanRefused
from fraud_detection.pipelines.runs import RunRefused, job_lineage, train_run, use_job_threads
from fraud_detection.pipelines.select import STEPS, SelectionRefused, choices_for, run_step
from fraud_detection.pipelines.tracking import TrackingRefused, job_run, load_mlflow
from fraud_detection.scoring import ReplayRefused
from fraud_detection.splitting.partitions import SplitRefused
from fraud_detection.training import TimeBudgetExhausted, TrainingDiverged
from fraud_detection.workspace.config import (
    DEFAULT_PRIVATE_PATH,
    DEFAULT_SETTINGS_PATH,
    ConfigError,
)

USAGE_ERROR = "error: invalid command line; run with --help\n"
WORKFLOWS = ("prepare", "train", "evaluate", "publish")
# Refusals whose messages are written to be shown: they name files, steps and runs, never values.
REFUSALS = (
    RunRefused,
    SelectionRefused,
    EvaluationRefused,
    PlanRefused,
    TrackingRefused,
    SplitRefused,
    TransformRefused,
    ReplayRefused,
    TimeBudgetExhausted,
    TrainingDiverged,
    GraphRefused,
    RegistrationRefused,
    driver.DriverRefused,
)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse's own message repeats the rejected value, which could be anything a caller sent.
        self.exit(2, USAGE_ERROR)


def _lineage_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--code-commit", required=True, help="the commit the driver submitted")
    parser.add_argument("--environment-sha256", required=True, help="the job environment's digest")
    for role in ("manifest", "train", "validation"):
        parser.add_argument(
            f"--{role}", type=Path, required=True, help=f"the split's {role} folder"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="python -m fraud_detection.pipelines",
        description="Train, choose and test the fraud model in Azure ML, within the run limits"
        " (#25). The split ID and data digest are the ones pinned in code.",
    )
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    train = commands.add_parser("train", help="job: train one planned run into a run folder")
    train.add_argument("--run-id", required=True, choices=RUN_IDS, metavar="RUN_ID")
    _lineage_options(train)
    train.add_argument("--selection", type=Path, help="the earlier step's selection folder")
    train.add_argument("--pretrained", type=Path, help="compare-autoencoder's run folder")
    train.add_argument("--run-out", type=Path, required=True, help="the output run folder")

    select = commands.add_parser("select", help="job: run one selection step")
    select.add_argument("--step", required=True, choices=STEPS)
    _lineage_options(select)
    select.add_argument("--previous", type=Path, help="the earlier step's output")
    select.add_argument(
        "--run", type=Path, action="append", default=[], help="a run folder, in plan order"
    )
    select.add_argument("--out", type=Path, required=True, help="the output folder")

    evaluate = commands.add_parser("evaluate", help="job: test the frozen winner once")
    _lineage_options(evaluate)
    evaluate.add_argument("--frozen", type=Path, required=True, help="the freeze step's output")
    evaluate.add_argument("--test", type=Path, required=True, help="the split's test folder")
    evaluate.add_argument("--claims", type=Path, required=True, help="the claim ledger folder")
    evaluate.add_argument("--out", type=Path, required=True, help="the evaluation output")

    publish = commands.add_parser(
        "publish", help="job: publish the stored test result, with no test folder (#78)"
    )
    _lineage_options(publish)
    publish.add_argument("--frozen", type=Path, required=True, help="the freeze step's output")
    publish.add_argument("--claims", type=Path, required=True, help="the claim ledger, read-only")
    publish.add_argument("--out", type=Path, required=True, help="the evaluation output")

    for name, text in (
        ("render", "write the five pipeline documents under .azureml/rendered/pipelines/"),
        ("run", "render, then submit one workflow and wait for it"),
    ):
        command = commands.add_parser(name, help=text)
        if name == "run":
            command.add_argument("workflow", choices=WORKFLOWS)
            command.add_argument(
                "--attempt",
                type=int,
                help="publish only: the publication attempt, 1 unless the one before it failed",
            )
        command.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS_PATH)
        command.add_argument("--private", type=Path, default=DEFAULT_PRIVATE_PATH)
    return parser


def _train(args: argparse.Namespace, load: Callable[[], Any], started: float, clock: Any) -> int:
    use_job_threads()
    lineage = job_lineage(args.code_commit, args.environment_sha256)
    choices = choices_for(args.run_id, args.selection, lineage)
    with job_run(load(), lineage.to_json()) as payloads:
        record = train_run(
            args.run_id,
            choices=choices,
            lineage=lineage,
            manifest_folder=args.manifest,
            train_folder=args.train,
            validation_folder=args.validation,
            pretrained_folder=args.pretrained,
            out_folder=args.run_out,
            payloads=payloads,
            started=started,
            clock=clock,
        )
    training = record["training"]
    print(f"run: {record['run_id']}; model {record['model']['version']}")
    print(
        f"epochs: best {training['best_epoch']}; stopped early: {training['stopped_early']};"
        f" stopped for time: {training['stopped_for_time']}; diverged: {training['diverged']}"
    )
    if training["diverged"]:
        print(
            f"warning: training diverged in epoch {training['epochs'] + 1}; the run keeps its best"
            f" finite epoch, {training['best_epoch']}, and selection ranks it with a warning"
        )
    print(f"validation average precision: {record['validation']['average_precision']:.6f}")
    return 0


def _select(args: argparse.Namespace, load: Callable[[], Any]) -> int:
    use_job_threads()
    lineage = job_lineage(args.code_commit, args.environment_sha256)
    options = {
        "lineage": lineage,
        "run_folders": args.run,
        "previous_folder": args.previous,
        "manifest_folder": args.manifest,
        "train_folder": args.train,
        "validation_folder": args.validation,
        "out_folder": args.out,
    }
    if args.step == "freeze":
        with job_run(load(), lineage.to_json()) as payloads:
            record = run_step(args.step, payloads=payloads, **options)
        winner = record["winner"]
        print(f"winner: {winner['run_id']}; model {winner['model_version']}")
        row = next(row for row in record["reports"]["freeze"] if row["run_id"] == winner["run_id"])
        if not row["target_met"]:
            print(
                f"warning: no finalist met the validation target of {FALSE_ALARM_TARGET_PER_10K}"
                " false alarms per 10,000 payments; the winner is the best of the misses"
            )
    else:
        record = run_step(args.step, **options)
        print(f"step: {args.step}; choices {json.dumps(record['choices'], sort_keys=True)}")
    diverged = [row["run_id"] for row in record["reports"][args.step] if row["diverged"]]
    if diverged:
        print(
            "warning: these runs diverged, so each is ranked on its best finite epoch:"
            f" {', '.join(diverged)}"
        )
    return 0


def _evaluate(args: argparse.Namespace, load: Callable[[], Any]) -> int:
    use_job_threads()
    lineage = job_lineage(args.code_commit, args.environment_sha256)
    with job_run(load(), lineage.to_json()) as payloads:
        evaluated = evaluate_frozen(
            args.frozen,
            lineage=lineage,
            manifest_folder=args.manifest,
            train_folder=args.train,
            validation_folder=args.validation,
            test_folder=args.test,
            claims_folder=args.claims,
            out_folder=args.out,
            payloads=payloads,
        )
    source = "the stored result; test was not read again" if evaluated.reused else "test, once"
    print(f"tested: model {evaluated.model_version}, from {source}")
    print(f"replay plan: {evaluated.replay_plan_id}")
    return 0


def _publish(args: argparse.Namespace, load: Callable[[], Any]) -> int:
    use_job_threads()
    lineage = job_lineage(args.code_commit, args.environment_sha256)
    with job_run(load(), lineage.to_json()) as payloads:
        evaluated = publish_stored(
            args.frozen,
            lineage=lineage,
            manifest_folder=args.manifest,
            train_folder=args.train,
            validation_folder=args.validation,
            claims_folder=args.claims,
            out_folder=args.out,
            payloads=payloads,
        )
    print(f"published: model {evaluated.model_version}, from the stored result; test was not read")
    print(f"replay plan: {evaluated.replay_plan_id}")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    load: Callable[[], Any] = load_mlflow,
    clock: Callable[[], float] = time.monotonic,
    owner: driver.Owner | None = None,
) -> int:
    started = clock()
    args = build_parser().parse_args(argv)
    try:
        if args.command == "train":
            return _train(args, load, started, clock)
        if args.command == "select":
            return _select(args, load)
        if args.command == "evaluate":
            return _evaluate(args, load)
        if args.command == "publish":
            return _publish(args, load)
        owner = owner or driver.Owner()
        if args.command == "render":
            return driver.render_command(args.settings, owner)
        return driver.run_command(
            args.workflow, args.settings, args.private, owner, attempt=args.attempt
        )
    except ConfigError as error:
        for problem in error.problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1
    except REFUSALS as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except AzureCallFailed as error:
        # Its message names only the step and the SDK error's type, for example
        # "reading the stored CSV failed (HttpResponseError)".
        print(f"error: {error}; details are hidden", file=sys.stderr)
        return 2
    except Exception as error:
        print(f"error: unexpected {type(error).__name__}; details are hidden", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
