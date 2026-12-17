"""The 34 training runs that decision #9 budgets, and the choices that complete them.

The stages run in this order (decisions #8, #9 and #10):

1. screen: the MLP on each of the 3 feature sets with each of the 4 imbalance options, 12 runs.
2. compare: the residual MLP, the Transformer, the autoencoder and the encoder classifier on the
   preferred feature set and imbalance option, 4 runs. With the best screen run, 5 approaches.
3. search: 6 random (learning rate, dropout) trials for each of the 2 finalists, 12 runs.
4. repeat: each finalist's best trial again with seeds 1, 2 and 3, 6 runs.

Stages 1 to 3 use seed 0. A run's settings that depend on an earlier stage, such as the preferred
feature set or a finalist's model, come from `Choices`, which the selection steps write. For
example, `search-2-04` is the fourth trial of the second finalist: its learning rate and dropout are
fixed here, and its model is whichever approach came second.
"""

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from fraud_detection.features import FEATURE_SETS
from fraud_detection.imbalance import IMBALANCE_OPTIONS
from fraud_detection.models import MAX_DROPOUT
from fraud_detection.training import MAX_LEARNING_RATE, MIN_LEARNING_RATE

MAX_RUN_MINUTES = 60
CLUSTER_SIZE = "Standard_D8s_v3"
# A job stops training 10 minutes before the 60-minute cap, to load, score, save and log in time.
RESERVE_MINUTES = 10
THREADS = 8
TUNING_SEED = 0
REPEAT_SEEDS = (1, 2, 3)
SEARCH_SEED = 25
TRIALS = 6
FINALISTS = 2
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_DROPOUT = 0.1
SCREEN_MODEL = "mlp"
COMPARED_MODELS = ("residual_mlp", "transformer", "autoencoder", "encoder_classifier")
APPROACHES = (SCREEN_MODEL, *COMPARED_MODELS)
# Trained on legitimate rows only, so it has no imbalance option.
UNSUPERVISED_MODEL = "autoencoder"
# Every encoder classifier starts from this run's autoencoder.
PRETRAINED_RUN = "compare-autoencoder"
PRETRAINED_MODEL = "encoder_classifier"

Stage = Literal["screen", "compare", "search", "repeat"]
STAGES: tuple[Stage, ...] = ("screen", "compare", "search", "repeat")


class PlanRefused(ValueError):
    """A run ID, a choice or a setting is not the plan's. The message is safe to show."""


@dataclass(frozen=True)
class PlannedRun:
    """One of the 34 runs. Values that an earlier stage decides are None."""

    run_id: str
    stage: Stage
    seed: int
    model: str | None = None
    feature_set: str | None = None
    imbalance: str | None = None
    slot: int | None = None
    learning_rate: float | None = None
    dropout: float | None = None


def _round(value: float) -> float:
    return float(f"{value:.4g}")


def search_draws(slot: int) -> tuple[tuple[float, float], ...]:
    """The 6 (learning rate, dropout) trials of finalist slot 1 or 2, the same on every call.

    The learning rate is log-uniform from 0.0001 to 0.003 and the dropout uniform from 0 to 0.4,
    both rounded to 4 significant digits.
    """
    if slot not in range(1, FINALISTS + 1):
        raise PlanRefused(f"a finalist slot is from 1 to {FINALISTS}")
    rng = np.random.default_rng((SEARCH_SEED, slot))
    low, high = math.log(MIN_LEARNING_RATE), math.log(MAX_LEARNING_RATE)
    draws = []
    for _ in range(TRIALS):
        learning_rate = _round(math.exp(rng.uniform(low, high)))
        dropout = _round(rng.uniform(0.0, MAX_DROPOUT))
        learning_rate = min(max(learning_rate, MIN_LEARNING_RATE), MAX_LEARNING_RATE)
        draws.append((learning_rate, min(dropout, MAX_DROPOUT)))
    return tuple(draws)


def _make_plan() -> tuple[PlannedRun, ...]:
    defaults = {"learning_rate": DEFAULT_LEARNING_RATE, "dropout": DEFAULT_DROPOUT}
    runs = [
        PlannedRun(
            f"screen-{feature_set}-{imbalance}",
            "screen",
            TUNING_SEED,
            model=SCREEN_MODEL,
            feature_set=feature_set,
            imbalance=imbalance,
            **defaults,
        )
        for feature_set in FEATURE_SETS
        for imbalance in IMBALANCE_OPTIONS
    ]
    runs += [
        PlannedRun(f"compare-{model}", "compare", TUNING_SEED, model=model, **defaults)
        for model in COMPARED_MODELS
    ]
    for slot in range(1, FINALISTS + 1):
        for trial, (learning_rate, dropout) in enumerate(search_draws(slot), start=1):
            runs.append(
                PlannedRun(
                    f"search-{slot}-{trial:02d}",
                    "search",
                    TUNING_SEED,
                    slot=slot,
                    learning_rate=learning_rate,
                    dropout=dropout,
                )
            )
    for slot in range(1, FINALISTS + 1):
        runs += [
            PlannedRun(f"repeat-{slot}-seed{seed}", "repeat", seed, slot=slot)
            for seed in REPEAT_SEEDS
        ]
    return tuple(runs)


RUN_PLAN = _make_plan()
PLANNED_RUNS = len(RUN_PLAN)
RUN_IDS = tuple(run.run_id for run in RUN_PLAN)
_BY_ID = {run.run_id: run for run in RUN_PLAN}


def stage_runs(stage: Stage) -> tuple[PlannedRun, ...]:
    """The stage's runs in plan order."""
    if stage not in STAGES:
        raise PlanRefused(f"unknown stage; expected one of {STAGES}")
    return tuple(run for run in RUN_PLAN if run.stage == stage)


def planned(run_id: object) -> PlannedRun:
    if not isinstance(run_id, str) or run_id not in _BY_ID:
        raise PlanRefused("the run ID is not one of the 34 planned runs")
    return _BY_ID[run_id]


@dataclass(frozen=True)
class Config:
    """A finalist's chosen trial: the search run, and its learning rate and dropout."""

    run_id: str
    learning_rate: float
    dropout: float

    def __post_init__(self) -> None:
        run = planned(self.run_id)
        if run.stage != "search":
            raise PlanRefused("a config must come from a search run")
        if (self.learning_rate, self.dropout) != (run.learning_rate, run.dropout):
            raise PlanRefused(f"{self.run_id}: the config is not that trial's draw")


@dataclass(frozen=True)
class Choices:
    """What the selection steps chose so far. Each later field needs the earlier ones."""

    feature_set: str | None = None
    imbalance: str | None = None
    finalists: tuple[str, ...] = ()
    configs: tuple[Config, ...] = ()

    def __post_init__(self) -> None:
        if (self.feature_set is None) != (self.imbalance is None):
            raise PlanRefused("the feature set and imbalance option are chosen together")
        if self.feature_set is not None and self.feature_set not in FEATURE_SETS:
            raise PlanRefused(f"the feature set must be one of {FEATURE_SETS}")
        if self.imbalance is not None and self.imbalance not in IMBALANCE_OPTIONS:
            raise PlanRefused(f"the imbalance option must be one of {IMBALANCE_OPTIONS}")
        finalists = tuple(self.finalists)
        if finalists:
            if self.feature_set is None:
                raise PlanRefused("finalists need the preferred feature set first")
            if (
                len(finalists) != FINALISTS
                or len(set(finalists)) != FINALISTS
                or not set(finalists) <= set(APPROACHES)
            ):
                raise PlanRefused(f"the finalists must be {FINALISTS} different approaches")
        configs = tuple(self.configs)
        if configs:
            if not finalists:
                raise PlanRefused("configs need the finalists first")
            if len(configs) != FINALISTS or not all(isinstance(c, Config) for c in configs):
                raise PlanRefused(f"there must be one config for each of the {FINALISTS} slots")
            for slot, config in enumerate(configs, start=1):
                if planned(config.run_id).slot != slot:
                    raise PlanRefused(f"slot {slot}'s config must come from its own search")
        object.__setattr__(self, "finalists", finalists)
        object.__setattr__(self, "configs", configs)


@dataclass(frozen=True)
class RunSpec:
    """Everything one run trains with."""

    run_id: str
    stage: Stage
    model: str
    feature_set: str
    imbalance: str | None
    learning_rate: float
    dropout: float
    seed: int

    @property
    def needs_pretrained(self) -> bool:
        return self.model == PRETRAINED_MODEL

    def params(self) -> dict[str, str | float]:
        """The run's settings as MLflow params. The seed is logged separately."""
        params: dict[str, str | float] = {"model": self.model, "feature_set": self.feature_set}
        if self.imbalance is not None:
            params["imbalance"] = self.imbalance
        params["learning_rate"] = self.learning_rate
        params["dropout"] = self.dropout
        return params

    def to_json(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "stage": self.stage,
            "model": self.model,
            "feature_set": self.feature_set,
            "imbalance": self.imbalance,
            "learning_rate": self.learning_rate,
            "dropout": self.dropout,
            "seed": self.seed,
        }


def _need(choices: Choices | None, what: str, have: bool, run_id: str) -> Choices:
    if choices is None or not have:
        raise PlanRefused(f"{run_id} needs the {what} chosen first")
    return choices


def resolve(run_id: str, choices: Choices | None = None) -> RunSpec:
    """Complete a planned run with the earlier stages' choices, or refuse."""
    run = planned(run_id)
    if run.stage == "screen":
        assert run.model
        assert run.feature_set
        assert run.imbalance
        model, feature_set, imbalance = run.model, run.feature_set, run.imbalance
        learning_rate, dropout = run.learning_rate, run.dropout
    else:
        if run.stage == "compare":
            choices = _need(choices, "feature set", choices is not None, run_id)
            assert run.model is not None
            model = run.model
            learning_rate, dropout = run.learning_rate, run.dropout
        elif run.stage == "search":
            choices = _need(choices, "finalists", bool(choices and choices.finalists), run_id)
            assert run.slot is not None
            model = choices.finalists[run.slot - 1]
            learning_rate, dropout = run.learning_rate, run.dropout
        else:
            choices = _need(choices, "configs", bool(choices and choices.configs), run_id)
            assert run.slot is not None
            model = choices.finalists[run.slot - 1]
            config = choices.configs[run.slot - 1]
            learning_rate, dropout = config.learning_rate, config.dropout
        if choices.feature_set is None or choices.imbalance is None:
            raise PlanRefused(f"{run_id} needs the feature set chosen first")
        feature_set = choices.feature_set
        imbalance = None if model == UNSUPERVISED_MODEL else choices.imbalance
    assert learning_rate is not None
    assert dropout is not None
    return RunSpec(
        run_id=run.run_id,
        stage=run.stage,
        model=model,
        feature_set=feature_set,
        imbalance=imbalance,
        learning_rate=learning_rate,
        dropout=dropout,
        seed=run.seed,
    )


def check_limits(settings: Any) -> None:
    """Refuse settings from `workspace.config.load_settings` that differ from this plan.

    Decision #9 allows no automatic increase, so a setting that would let the runs go further, for
    example `planned_runs = 40`, is refused rather than followed.

    A setting the training job can't enforce is refused too. The job runs as many runs at once as
    the cluster's `max_instances` allows, so `max_concurrent_jobs` must be `max_instances /
    nodes_per_job`. For example, `max_concurrent_jobs = 2` with `max_instances = 4` is refused:
    to run 2 at once, set `max_instances = 2` as well.
    """
    jobs, compute = settings.jobs, settings.compute
    problems = []
    if jobs.planned_runs != PLANNED_RUNS:
        problems.append(f"planned_runs is {jobs.planned_runs}, but the plan has {PLANNED_RUNS}")
    if jobs.max_run_minutes != MAX_RUN_MINUTES:
        problems.append(f"max_run_minutes is {jobs.max_run_minutes}, not {MAX_RUN_MINUTES}")
    if jobs.nodes_per_job != 1:
        problems.append(f"nodes_per_job is {jobs.nodes_per_job}, not 1")
    if jobs.nodes_per_job * jobs.max_concurrent_jobs != compute.max_instances:
        problems.append(
            f"max_concurrent_jobs is {jobs.max_concurrent_jobs}, not max_instances / nodes_per_job"
            f" ({compute.max_instances} / {jobs.nodes_per_job}): only the cluster's node count"
            " limits how many runs go at once; to run fewer, lower max_instances as well"
        )
    if compute.size != CLUSTER_SIZE:
        problems.append(f"the cluster's size is {compute.size}, not {CLUSTER_SIZE}")
    needed = PLANNED_RUNS * MAX_RUN_MINUTES / 60
    if jobs.training_node_hours < needed:
        problems.append(f"training_node_hours is {jobs.training_node_hours}, below {needed:g}")
    if problems:
        raise PlanRefused("the settings differ from the run plan: " + "; ".join(problems))
