import dataclasses
import math
from pathlib import Path

import pytest

from fraud_detection.features import FEATURE_SETS
from fraud_detection.imbalance import IMBALANCE_OPTIONS
from fraud_detection.pipelines import plan
from fraud_detection.pipelines.plan import Choices, Config, PlanRefused, resolve
from fraud_detection.workspace.config import load_settings

SETTINGS = Path(__file__).resolve().parents[1] / "azureml" / "workspace.toml"


def _config(slot, trial):
    learning_rate, dropout = plan.search_draws(slot)[trial - 1]
    return Config(f"search-{slot}-{trial:02d}", learning_rate, dropout)


CHOSEN = Choices(
    feature_set="log_amount",
    imbalance="focal",
    finalists=("transformer", "autoencoder"),
    configs=(_config(1, 3), _config(2, 6)),
)


def test_the_plan_has_the_34_runs_decision_9_budgets():
    counts = {stage: len(plan.stage_runs(stage)) for stage in plan.STAGES}

    assert counts == {"screen": 12, "compare": 4, "search": 12, "repeat": 6}
    assert plan.PLANNED_RUNS == 34
    assert len(set(plan.RUN_IDS)) == 34
    assert plan.RUN_IDS[0] == "screen-raw_amount-standard"
    assert plan.RUN_IDS[12:16] == (
        "compare-residual_mlp",
        "compare-transformer",
        "compare-autoencoder",
        "compare-encoder_classifier",
    )
    assert plan.RUN_IDS[16] == "search-1-01"
    assert plan.RUN_IDS[-1] == "repeat-2-seed3"
    screens = {(run.feature_set, run.imbalance) for run in plan.stage_runs("screen")}
    assert screens == {(f, i) for f in FEATURE_SETS for i in IMBALANCE_OPTIONS}
    tuning = [run.seed for run in plan.RUN_PLAN if run.stage != "repeat"]
    assert set(tuning) == {0}
    assert [run.seed for run in plan.stage_runs("repeat")] == [1, 2, 3, 1, 2, 3]


def test_search_draws_are_fixed_and_in_the_approved_ranges():
    first, second = plan.search_draws(1), plan.search_draws(2)

    assert first == plan.search_draws(1)
    assert first != second
    for learning_rate, dropout in first + second:
        assert 1e-4 <= learning_rate <= 3e-3
        assert 0 <= dropout <= 0.4
        assert float(f"{learning_rate:.4g}") == learning_rate
        assert float(f"{dropout:.4g}") == dropout
    # Log-uniform: the draws spread across the range rather than bunching near 0.003.
    logs = [math.log10(learning_rate) for learning_rate, _ in first + second]
    assert min(logs) < -3.2 < max(logs)


def test_resolve_completes_each_stage_from_the_choices():
    screen = resolve("screen-log_amount_daily_cycle-oversample")
    compare = resolve("compare-autoencoder", CHOSEN)
    search = resolve("search-1-03", CHOSEN)
    repeat = resolve("repeat-2-seed3", CHOSEN)

    assert (screen.model, screen.feature_set, screen.imbalance) == (
        "mlp",
        "log_amount_daily_cycle",
        "oversample",
    )
    assert (screen.learning_rate, screen.dropout, screen.seed) == (1e-3, 0.1, 0)
    assert (compare.model, compare.feature_set, compare.imbalance) == (
        "autoencoder",
        "log_amount",
        None,
    )
    assert (search.model, search.imbalance, search.seed) == ("transformer", "focal", 0)
    assert (search.learning_rate, search.dropout) == plan.search_draws(1)[2]
    assert (repeat.model, repeat.imbalance, repeat.seed) == ("autoencoder", None, 3)
    assert (repeat.learning_rate, repeat.dropout) == plan.search_draws(2)[5]
    assert repeat.params() == {
        "model": "autoencoder",
        "feature_set": "log_amount",
        "learning_rate": repeat.learning_rate,
        "dropout": repeat.dropout,
    }
    assert resolve("compare-encoder_classifier", CHOSEN).needs_pretrained


@pytest.mark.parametrize(
    ("run_id", "choices"),
    [
        ("screen-raw_amount-smote", None),
        ("search-3-01", CHOSEN),
        ("compare-transformer", None),
        ("search-1-01", Choices("log_amount", "focal")),
        ("repeat-1-seed1", dataclasses.replace(CHOSEN, configs=())),
    ],
)
def test_resolve_refuses_unknown_runs_and_missing_choices(run_id, choices):
    with pytest.raises(PlanRefused):
        resolve(run_id, choices)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Choices("log_amount", None),
        lambda: Choices("all_features", "focal"),
        lambda: Choices("log_amount", "smote"),
        lambda: Choices(finalists=("mlp", "transformer")),
        lambda: Choices("log_amount", "focal", finalists=("mlp", "mlp")),
        lambda: Choices("log_amount", "focal", finalists=("mlp", "xgboost")),
        lambda: Choices("log_amount", "focal", finalists=("mlp",)),
        lambda: dataclasses.replace(CHOSEN, configs=(_config(2, 1), _config(1, 1))),
        lambda: Config("search-1-01", 2e-3, 0.2),
        lambda: Config("repeat-1-seed1", 1e-3, 0.1),
    ],
)
def test_choices_refuse_values_the_plan_does_not_allow(make):
    with pytest.raises(PlanRefused):
        make()


def test_check_limits_accepts_the_committed_settings():
    plan.check_limits(load_settings(SETTINGS))


def test_check_limits_accepts_a_smaller_cluster_with_a_matching_job_count(tmp_path):
    # The refusal message and the [jobs] comment say to run fewer at once this way (#79).
    text = SETTINGS.read_text(encoding="utf-8")
    for old, new in [
        ("max_instances = 4", "max_instances = 2"),
        ("max_concurrent_jobs = 4", "max_concurrent_jobs = 2"),
    ]:
        assert old in text
        text = text.replace(old, new, 1)
    smaller = tmp_path / "workspace.toml"
    smaller.write_text(text, encoding="utf-8")
    settings = load_settings(smaller)

    assert (settings.compute.max_instances, settings.jobs.max_concurrent_jobs) == (2, 2)
    plan.check_limits(settings)


@pytest.mark.parametrize(
    ("jobs", "compute", "message"),
    [
        ({"planned_runs": 40}, {}, "planned_runs is 40"),
        ({"max_run_minutes": 90}, {}, "max_run_minutes is 90"),
        ({"nodes_per_job": 2}, {}, "nodes_per_job is 2"),
        ({"max_concurrent_jobs": 5}, {}, "max_concurrent_jobs is 5, not .* \\(4 / 1\\)"),
        ({"max_concurrent_jobs": 2}, {}, "max_concurrent_jobs is 2, not .* \\(4 / 1\\)"),
        ({"training_node_hours": 30}, {}, "training_node_hours is 30"),
        ({}, {"size": "Standard_D16s_v3"}, "size is Standard_D16s_v3"),
    ],
)
def test_check_limits_refuses_settings_that_differ_from_the_plan(jobs, compute, message):
    settings = load_settings(SETTINGS)
    changed = dataclasses.replace(
        settings,
        jobs=dataclasses.replace(settings.jobs, **jobs),
        compute=dataclasses.replace(settings.compute, **compute),
    )

    with pytest.raises(PlanRefused, match=message):
        plan.check_limits(changed)
