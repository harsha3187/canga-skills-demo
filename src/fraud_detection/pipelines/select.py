"""The four selection steps between the training stages, and the frozen winner (#25).

Each step checks the runs of one stage, scores them again on validation, and chooses:

1. `setup`: the best of the 12 screens gives the feature set and imbalance option.
2. `finalists`: the chosen screen (as `mlp`) and the 4 compared models; the best 2 are finalists.
3. `configs`: the best of each finalist's 6 search trials gives its learning rate and dropout.
4. `freeze`: each finalist's 3 repeats give its median seed; the better median is the winner.

For example, if `screen-log_amount-weighted` catches the most fraud on validation, every later
run uses the `log_amount` features and the `weighted` loss.

A step trusts a run only after `runs.load_run` has checked it against the plan, the lineage and a
feature transform refitted here from the verified train partition. Its scores come from this
step, never from the run's own record. Any run that stopped for time stops the workflow with
`LimitsExhausted`, because a short run would be compared unfairly and decision #9 allows no
increase. A run that diverged is ranked like any other, on the best finished epoch it kept; its
rows in the step reports say `diverged: true`, and `select` prints a warning that names it.

A step writes `selection.json` last. The next step and the next stage's training jobs read their
choices from it. `freeze` writes `frozen.json` instead, with copies of the six repeat runs, and
logs one MLflow run per finalist with a child run per seed (#46).

`check_frozen` lets evaluation trust `frozen.json`: it checks the six copied runs again, scores
them again, and replays the recorded scoring times, so the ranking it rebuilds must be the frozen
one. For example, a `frozen.json` that names `repeat-2-seed1` as the winner when the runs rank
`repeat-1-seed3` first is refused.
"""

import itertools
import math
import numbers
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from fraud_detection.features import FeatureTransform, fit_feature_transform
from fraud_detection.pipelines.plan import (
    FINALISTS,
    Choices,
    Config,
    PlanRefused,
    RunSpec,
    planned,
    resolve,
    stage_runs,
)
from fraud_detection.pipelines.runs import (
    COMPONENTS,
    RUN_FILES,
    Lineage,
    LoadedRun,
    RunRefused,
    copy_files,
    json_bytes,
    load_run,
    read_json,
    read_partitions,
    write_atomic,
)
from fraud_detection.pipelines.tracking import Payloads
from fraud_detection.reporting import log_finalist, log_validation_run
from fraud_detection.selection import (
    FinalistRanking,
    RunResult,
    rank_finalists,
    rank_runs,
    score_validation,
    summarize_finalist,
)
from fraud_detection.splitting.partitions import TrainingPartitions
from fraud_detection.splitting.split import folders_overlap

SELECTION_FORMAT = "fraud-selection/1"
SELECTION_NAME = "selection.json"
FROZEN_FORMAT = "fraud-frozen/1"
FROZEN_NAME = "frozen.json"
# The chosen screen's run, copied by `setup` so `finalists` can score it.
SCREEN_FOLDER = "screen"
# The six repeats, copied by `freeze` so the evaluation job can rebuild the ranking.
RUNS_FOLDER = "runs"
STEPS = ("setup", "finalists", "configs", "freeze")
# The stage whose runs each step checks.
STEP_STAGE = {"setup": "screen", "finalists": "compare", "configs": "search", "freeze": "repeat"}
# The selection step each training stage reads its choices from.
STAGE_NEEDS = {"compare": "setup", "search": "finalists", "repeat": "configs"}
MAX_STEP_RUNS = max(len(stage_runs(stage)) for stage in STEP_STAGE.values())
_FROZEN_FIELDS = {"winner", "finalists", "scoring_seconds"}
_WINNER_FIELDS = {"run_id", "approach", "seed", "model_version", "score_kind", "threshold"}
_FINALIST_FIELDS = {"approach", "mlflow_run_id", "runs_best_first"}


class SelectionRefused(Exception):
    """A selection step could not choose as asked. The message is safe to show."""


class LimitsExhausted(SelectionRefused):
    """A run stopped for time, so the workflow stops; only the owner can raise a limit."""


def choices_to_json(choices: Choices | None) -> dict[str, Any]:
    choices = choices or Choices()
    return {
        "feature_set": choices.feature_set,
        "imbalance": choices.imbalance,
        "finalists": list(choices.finalists),
        "configs": [
            {"run_id": c.run_id, "learning_rate": c.learning_rate, "dropout": c.dropout}
            for c in choices.configs
        ],
    }


def _choices_from_json(value: object) -> Choices:
    keys = {"feature_set", "imbalance", "finalists", "configs"}
    if not isinstance(value, dict) or set(value) != keys:
        raise SelectionRefused(f"{SELECTION_NAME}: the choices need exactly {sorted(keys)}")
    finalists, configs = value["finalists"], value["configs"]
    try:
        if not isinstance(finalists, list) or not isinstance(configs, list):
            raise PlanRefused("finalists and configs must be lists")
        if not all(
            isinstance(c, dict) and set(c) == {"run_id", "learning_rate", "dropout"}
            for c in configs
        ):
            raise PlanRefused("each config needs exactly run_id, learning_rate and dropout")
        return Choices(
            feature_set=value["feature_set"],
            imbalance=value["imbalance"],
            finalists=tuple(finalists),
            configs=tuple(Config(**config) for config in configs),
        )
    except (PlanRefused, TypeError) as error:
        raise SelectionRefused(f"{SELECTION_NAME}: the choices are not valid: {error}") from None


def _after(step: str, choices: Choices) -> bool:
    """Whether choices hold exactly what step has chosen, and nothing later."""
    made = {
        "setup": choices.feature_set is not None,
        "finalists": bool(choices.finalists),
        "configs": bool(choices.configs),
    }
    done = STEPS[: STEPS.index(step) + 1]
    return all(made[name] == (name in done) for name in made)


@dataclass(frozen=True)
class Selection:
    """A checked `selection.json`: the step that wrote it and everything chosen so far."""

    step: str
    choices: Choices
    screen_run: str
    reports: Mapping[str, Any]


def read_selection(folder: Path, lineage: Lineage) -> Selection:
    """Read and check the selection record in folder, written for lineage."""
    return _check_selection(_read(Path(folder) / SELECTION_NAME), lineage, frozen=False)


def _check_selection(record: Any, lineage: Lineage, *, frozen: bool) -> Selection:
    name, form = (FROZEN_NAME, FROZEN_FORMAT) if frozen else (SELECTION_NAME, SELECTION_FORMAT)
    component, version = COMPONENTS["select"]
    keys = {"format", "step", "component", "lineage", "choices", "screen_run", "reports"}
    if not isinstance(record, dict) or set(record) != keys | (_FROZEN_FIELDS if frozen else set()):
        raise SelectionRefused(f"{name}: needs exactly the fields of {form}")
    if record["format"] != form or record["step"] not in (STEPS[-1:] if frozen else STEPS[:-1]):
        raise SelectionRefused(f"{name}: not a selection record of {form}")
    if record["component"] != {"name": component, "version": version}:
        raise SelectionRefused(f"{name}: not written by {component} version {version}")
    if record["lineage"] != lineage.to_json():
        raise SelectionRefused(f"{name}: its lineage (commit, environment, data or split) differs")
    choices = _choices_from_json(record["choices"])
    if not _after(record["step"], choices):
        raise SelectionRefused(f"{name}: its choices do not match its step")
    try:
        screen = planned(record["screen_run"])
    except PlanRefused:
        raise SelectionRefused(f"{name}: the screen run is not a planned run") from None
    if (screen.stage, screen.feature_set, screen.imbalance) != (
        "screen",
        choices.feature_set,
        choices.imbalance,
    ):
        raise SelectionRefused(f"{name}: the screen run does not match the choices")
    if not isinstance(record["reports"], dict) or set(record["reports"]) != set(
        STEPS[: STEPS.index(record["step"]) + 1]
    ):
        raise SelectionRefused(f"{name}: it needs one report for each step so far")
    return Selection(record["step"], choices, record["screen_run"], record["reports"])


@dataclass(frozen=True)
class FrozenWinner:
    """A checked `frozen.json`, and the ranking rebuilt from its six repeat runs on validation."""

    record: Mapping[str, Any]
    choices: Choices
    ranking: FinalistRanking
    # The winner's median run, loaded from its copy under `runs/`, and that copy's folder.
    run: LoadedRun
    folder: Path


def read_frozen(folder: Path, lineage: Lineage) -> tuple[Selection, dict[str, Any]]:
    """Read and check `frozen.json` in folder, written for lineage; return it with its choices."""
    record = _read(Path(folder) / FROZEN_NAME)
    selection = _check_selection(record, lineage, frozen=True)
    winner, finalists, seconds = record["winner"], record["finalists"], record["scoring_seconds"]
    if not isinstance(winner, dict) or set(winner) != _WINNER_FIELDS:
        raise SelectionRefused(f"{FROZEN_NAME}: the winner needs exactly {sorted(_WINNER_FIELDS)}")
    if not isinstance(finalists, list) or not all(
        isinstance(finalist, dict) and set(finalist) == _FINALIST_FIELDS for finalist in finalists
    ):
        raise SelectionRefused(
            f"{FROZEN_NAME}: each finalist needs exactly {sorted(_FINALIST_FIELDS)}"
        )
    repeats = {run.run_id for run in stage_runs("repeat")}
    if (
        not isinstance(seconds, dict)
        or set(seconds) != repeats
        or not all(_is_seconds(value) for value in seconds.values())
    ):
        raise SelectionRefused(f"{FROZEN_NAME}: it needs the scoring time of each repeat run")
    return selection, record


def check_frozen(folder: Path, lineage: Lineage, data: TrainingPartitions) -> FrozenWinner:
    """Rebuild the ranking from the repeat runs in folder, and refuse unless it is `frozen.json`'s.

    The runs are scored again on validation, but each scoring time is the one in `frozen.json`,
    so a tie broken by time is broken as it was when frozen. For example, if a run's checkpoint
    was swapped after the freeze step, its model version differs and the check refuses.
    """
    selection, record = read_frozen(folder, lineage)
    folders = {run.run_id: Path(folder) / RUNS_FOLDER / run.run_id for run in stage_runs("repeat")}
    clocks = {run_id: _replayed(seconds) for run_id, seconds in record["scoring_seconds"].items()}
    ranking, scored = _rank_repeats(
        _Scoring(lineage, data, time.perf_counter), folders, selection.choices, clocks
    )
    finalists = [
        {"approach": finalist["approach"], "runs_best_first": finalist["runs_best_first"]}
        for finalist in record["finalists"]
    ]
    if _winner(ranking, scored.run_ids) != record["winner"] or finalists != _finalists_best_first(
        ranking, scored.run_ids
    ):
        raise SelectionRefused(
            f"{FROZEN_NAME}: the ranking rebuilt from its repeat runs is not the frozen one"
        )
    run_id = record["winner"]["run_id"]
    return FrozenWinner(record, selection.choices, ranking, scored.loaded[run_id], folders[run_id])


def _is_seconds(value: object) -> bool:
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _replayed(seconds: float) -> Callable[[], float]:
    """A clock under which each timed scoring call takes exactly seconds."""
    ticks = itertools.cycle((0.0, float(seconds)))
    return lambda: next(ticks)


def choices_for(run_id: str, selection_folder: Path | None, lineage: Lineage) -> Choices | None:
    """The choices a training job of run_id uses: none for a screen, else its stage's selection."""
    stage = planned(run_id).stage
    if stage == "screen":
        if selection_folder is not None:
            raise SelectionRefused("a screen run takes no selection")
        return None
    if selection_folder is None:
        raise SelectionRefused(f"{run_id} needs the selection of step {STAGE_NEEDS[stage]}")
    selection = read_selection(selection_folder, lineage)
    if selection.step != STAGE_NEEDS[stage]:
        raise SelectionRefused(
            f"{run_id} needs the selection of step {STAGE_NEEDS[stage]}, not {selection.step}"
        )
    return selection.choices


def _read(path: Path) -> Any:
    try:
        return read_json(path)
    except RunRefused as error:
        raise SelectionRefused(str(error)) from None


class _Scoring:
    """Loads runs with transforms refitted here, and scores them on validation."""

    def __init__(
        self, lineage: Lineage, data: TrainingPartitions, clock: Callable[[], float]
    ) -> None:
        self.lineage, self.data, self.clock = lineage, data, clock
        self._transforms: dict[str, FeatureTransform] = {}

    def transform(self, feature_set: str) -> FeatureTransform:
        if feature_set not in self._transforms:
            self._transforms[feature_set] = fit_feature_transform(feature_set, self.data.train)
        return self._transforms[feature_set]

    def load(self, folder: Path, spec: RunSpec) -> LoadedRun:
        transform_id = self.transform(spec.feature_set).transform_id
        try:
            return load_run(folder, spec, self.lineage, transform_id=transform_id)
        except RunRefused as error:
            raise SelectionRefused(str(error)) from None

    def score(
        self, run: LoadedRun, label: str, clock: Callable[[], float] | None = None
    ) -> RunResult:
        validation = self.data.validation
        return score_validation(
            approach=label,
            seed=run.spec.seed,
            scorer=run.scoring_model().scorer(),
            features=validation.features,
            feature_row_ids=validation.row_ids,
            rows=validation.rows_record(),
            params=run.spec.params(),
            versions=self.lineage.versions(run.transform.transform_id),
            clock=clock or self.clock,
        )


def _check_time(runs: Sequence[LoadedRun]) -> None:
    stopped = [run.spec.run_id for run in runs if run.stopped_for_time]
    if stopped:
        raise LimitsExhausted(
            f"these runs stopped for time: {', '.join(stopped)}. The limits are exhausted, so the"
            " workflow stops here; only the owner can raise a limit"
        )


@dataclass(frozen=True)
class _Scored:
    results: tuple[RunResult, ...]
    run_ids: Mapping[str, str]
    loaded: Mapping[str, LoadedRun]


def _report(results: Sequence[RunResult], scored: _Scored) -> list[dict[str, Any]]:
    """The ranked results, best first, with the run each came from and whether it diverged."""
    rows = []
    for rank, result in enumerate(results, start=1):
        run_id = scored.run_ids[f"{result.approach}/{result.seed}"]
        rows.append(
            {
                "rank": rank,
                "run_id": run_id,
                "approach": result.approach,
                "seed": result.seed,
                "model_version": result.model_version,
                "true_positives": result.evaluation.true_positives,
                "false_positives": result.evaluation.false_positives,
                "recall": result.evaluation.recall,
                "target_met": result.evaluation.target_met,
                "diverged": scored.loaded[run_id].diverged,
                "average_precision": result.evaluation.average_precision,
                "threshold": result.threshold_choice.threshold,
                "refused_rows": result.refusals.rows,
                "scoring_seconds": result.scoring_seconds,
            }
        )
    return rows


def _score_all(
    scoring: _Scoring,
    folders: Mapping[str, Path],
    choices: Choices | None,
    label: Callable[[RunSpec], str],
    clocks: Mapping[str, Callable[[], float]] | None = None,
) -> _Scored:
    loaded = {
        run_id: scoring.load(folder, resolve(run_id, choices)) for run_id, folder in folders.items()
    }
    _check_time(list(loaded.values()))
    results, run_ids = [], {}
    for run_id, run in loaded.items():
        result = scoring.score(run, label(run.spec), (clocks or {}).get(run_id))
        results.append(result)
        run_ids[f"{result.approach}/{result.seed}"] = run_id
    return _Scored(tuple(results), run_ids, loaded)


def _by_model(spec: RunSpec) -> str:
    return spec.model


def _by_run(spec: RunSpec) -> str:
    return spec.run_id


@dataclass(frozen=True)
class _StepResult:
    choices: Choices
    screen_run: str
    report: list[dict[str, Any]]
    # Only freeze has these: the winner, the finalists and each repeat's scoring time.
    frozen: dict[str, Any] | None = None


def run_step(
    step: str,
    *,
    lineage: Lineage,
    run_folders: Sequence[Path],
    previous_folder: Path | None,
    manifest_folder: Path,
    train_folder: Path,
    validation_folder: Path,
    out_folder: Path,
    payloads: Payloads | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Run one selection step and write its record to out_folder; return the record."""
    if step not in STEPS:
        raise SelectionRefused(f"the step must be one of {', '.join(STEPS)}")
    expected = [run.run_id for run in stage_runs(STEP_STAGE[step])]
    run_folders = [Path(folder) for folder in run_folders]
    if len(run_folders) != len(expected):
        raise SelectionRefused(
            f"step {step} takes the {len(expected)} runs of stage {STEP_STAGE[step]}, in plan"
            f" order; got {len(run_folders)}"
        )
    out_folder = Path(out_folder)
    inputs = [Path(manifest_folder), Path(train_folder), Path(validation_folder), *run_folders]
    if previous_folder is not None:
        inputs.append(Path(previous_folder))
    if folders_overlap([*inputs, out_folder]):
        raise SelectionRefused("every input and the output folder must be apart")
    if any((out_folder / name).exists() for name in (SELECTION_NAME, FROZEN_NAME)):
        raise SelectionRefused("the output folder already holds a selection")
    if step == "setup":
        if previous_folder is not None:
            raise SelectionRefused("setup is the first step, so it takes no previous selection")
        previous = None
    else:
        if previous_folder is None:
            raise SelectionRefused(f"step {step} needs the selection of the step before it")
        previous = read_selection(previous_folder, lineage)
        if previous.step != STEPS[STEPS.index(step) - 1]:
            raise SelectionRefused(
                f"step {step} follows {STEPS[STEPS.index(step) - 1]}, not {previous.step}"
            )
    if step == "freeze" and payloads is None:
        raise SelectionRefused("freeze logs its finalists, so it needs MLflow")
    data = read_partitions(
        lineage,
        manifest_folder=manifest_folder,
        train_folder=train_folder,
        validation_folder=validation_folder,
    )
    scoring = _Scoring(lineage, data, clock)
    folders = dict(zip(expected, run_folders, strict=True))
    out_folder.mkdir(parents=True, exist_ok=True)
    if step == "setup":
        result = _setup(scoring, folders, out_folder)
    else:
        assert previous is not None
        assert previous_folder is not None
        if step == "finalists":
            result = _finalists(scoring, folders, previous, Path(previous_folder))
        elif step == "configs":
            result = _configs(scoring, folders, previous)
        else:
            assert payloads is not None
            result = _freeze(scoring, folders, previous, out_folder, payloads)
    reports = {**(previous.reports if previous else {}), step: result.report}
    name, version = COMPONENTS["select"]
    record: dict[str, Any] = {
        "format": SELECTION_FORMAT,
        "step": step,
        "component": {"name": name, "version": version},
        "lineage": lineage.to_json(),
        "choices": choices_to_json(result.choices),
        "screen_run": result.screen_run,
        "reports": reports,
    }
    if step == "freeze":
        assert result.frozen is not None
        record = {**record, "format": FROZEN_FORMAT, **result.frozen}
        write_atomic(out_folder, FROZEN_NAME, json_bytes(record))
    else:
        write_atomic(out_folder, SELECTION_NAME, json_bytes(record))
    return record


def _setup(scoring: _Scoring, folders: Mapping[str, Path], out_folder: Path) -> _StepResult:
    scored = _score_all(scoring, folders, None, _by_run)
    ranked = rank_runs(scored.results)
    screen = planned(ranked[0].approach)
    copy_files(folders[screen.run_id], out_folder / SCREEN_FOLDER, RUN_FILES)
    choices = Choices(feature_set=screen.feature_set, imbalance=screen.imbalance)
    return _StepResult(choices, screen.run_id, _report(ranked, scored))


def _finalists(
    scoring: _Scoring, folders: Mapping[str, Path], previous: Selection, previous_folder: Path
) -> _StepResult:
    folders = {previous.screen_run: previous_folder / SCREEN_FOLDER, **folders}
    scored = _score_all(scoring, folders, previous.choices, _by_model)
    ranked = rank_runs(scored.results)
    finalists = tuple(result.approach for result in ranked[:FINALISTS])
    choices = replace(previous.choices, finalists=finalists)
    return _StepResult(choices, previous.screen_run, _report(ranked, scored))


def _configs(scoring: _Scoring, folders: Mapping[str, Path], previous: Selection) -> _StepResult:
    scored = _score_all(scoring, folders, previous.choices, _by_run)
    configs, report = [], []
    for slot in range(1, FINALISTS + 1):
        ranked = rank_runs(
            result for result in scored.results if planned(result.approach).slot == slot
        )
        best = scored.loaded[ranked[0].approach].spec
        configs.append(Config(best.run_id, best.learning_rate, best.dropout))
        report += [dict(row, slot=slot) for row in _report(ranked, scored)]
    choices = replace(previous.choices, configs=tuple(configs))
    return _StepResult(choices, previous.screen_run, report)


def _freeze(
    scoring: _Scoring,
    folders: Mapping[str, Path],
    previous: Selection,
    out_folder: Path,
    payloads: Payloads,
) -> _StepResult:
    ranking, scored = _rank_repeats(scoring, folders, previous.choices)
    for run_id, folder in folders.items():
        copy_files(folder, out_folder / RUNS_FOLDER / run_id, RUN_FILES)
    parents, seeds = _log_finalists(ranking, payloads, scored.run_ids)
    report = []
    for summary in ranking.finalists:
        rows = _report(summary.runs, scored)
        report += [dict(row, mlflow_run_id=seeds[row["run_id"]]) for row in rows]
    frozen = {
        "winner": _winner(ranking, scored.run_ids),
        "finalists": [
            dict(finalist, mlflow_run_id=parents[finalist["approach"]])
            for finalist in _finalists_best_first(ranking, scored.run_ids)
        ],
        "scoring_seconds": {row["run_id"]: row["scoring_seconds"] for row in report},
    }
    return _StepResult(previous.choices, previous.screen_run, report, frozen)


def _rank_repeats(
    scoring: _Scoring,
    folders: Mapping[str, Path],
    choices: Choices,
    clocks: Mapping[str, Callable[[], float]] | None = None,
) -> tuple[FinalistRanking, _Scored]:
    scored = _score_all(scoring, folders, choices, _by_model, clocks)
    ranking = rank_finalists(
        summarize_finalist(result for result in scored.results if result.approach == finalist)
        for finalist in choices.finalists
    )
    return ranking, scored


def _winner(ranking: FinalistRanking, run_ids: Mapping[str, str]) -> dict[str, Any]:
    median = ranking.winner.median_run
    return {
        "run_id": run_ids[f"{median.approach}/{median.seed}"],
        "approach": median.approach,
        "seed": median.seed,
        "model_version": median.model_version,
        "score_kind": median.score_kind,
        "threshold": median.threshold_choice.threshold,
    }


def _finalists_best_first(
    ranking: FinalistRanking, run_ids: Mapping[str, str]
) -> list[dict[str, Any]]:
    return [
        {
            "approach": summary.approach,
            "runs_best_first": [run_ids[f"{run.approach}/{run.seed}"] for run in summary.runs],
        }
        for summary in ranking.finalists
    ]


def _log_finalists(
    ranking: FinalistRanking, payloads: Payloads, run_ids: Mapping[str, str]
) -> tuple[dict[str, str], dict[str, str]]:
    """One MLflow run per finalist, with a child run per seed.

    Returns the finalists' run IDs by approach, and the seeds' run IDs by repeat run.
    """
    parents: dict[str, str] = {}
    seeds: dict[str, str] = {}
    for summary in ranking.finalists:
        with payloads.open(f"finalist-{summary.approach}") as parent:
            for run in summary.runs:
                with payloads.open(f"finalist-{summary.approach}-seed{run.seed}") as child:
                    log_validation_run(child, run)
                    seeds[run_ids[f"{run.approach}/{run.seed}"]] = child.run_id
            log_finalist(parent, summary)
            parents[summary.approach] = parent.run_id
    return parents, seeds
