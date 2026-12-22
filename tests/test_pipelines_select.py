import json
import shutil

import pytest

from fraud_detection.pipelines import __main__ as cli
from fraud_detection.pipelines import select
from fraud_detection.pipelines.plan import APPROACHES, Config, planned, resolve, stage_runs
from fraud_detection.pipelines.runs import RUN_FILES, RUN_NAME, Lineage, train_run
from fraud_detection.pipelines.select import (
    FROZEN_NAME,
    RUNS_FOLDER,
    SCREEN_FOLDER,
    SELECTION_NAME,
    LimitsExhausted,
    SelectionRefused,
    choices_for,
    read_selection,
    run_step,
)
from fraud_detection.pipelines.tracking import TrackingRefused, job_run


def record(folder, name=SELECTION_NAME):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def copy_runs(walk, tmp_path, step):
    """Copies of the step's run folders, safe to change."""
    folders = []
    for folder in walk.run_folders(step):
        folders.append(tmp_path / "runs" / folder.name)
        shutil.copytree(folder, folders[-1])
    return folders


def test_setup_chooses_the_features_and_imbalance_of_the_best_screen(walk):
    setup = record(walk.steps["setup"])
    report = setup["reports"]["setup"]
    assert sorted(row["run_id"] for row in report) == sorted(
        run.run_id for run in stage_runs("screen")
    )
    best = planned(report[0]["run_id"])
    assert setup["screen_run"] == best.run_id
    assert setup["choices"] == {
        "feature_set": best.feature_set,
        "imbalance": best.imbalance,
        "finalists": [],
        "configs": [],
    }
    for name in RUN_FILES:
        assert (walk.steps["setup"] / SCREEN_FOLDER / name).read_bytes() == (
            walk.runs[best.run_id] / name
        ).read_bytes()


def test_finalists_are_the_best_two_of_the_screen_and_the_compared_models(walk):
    finalists = record(walk.steps["finalists"])
    report = finalists["reports"]["finalists"]
    assert sorted(row["approach"] for row in report) == sorted(APPROACHES)
    assert {row["run_id"] for row in report} == {
        finalists["screen_run"],
        *(run.run_id for run in stage_runs("compare")),
    }
    assert finalists["choices"]["finalists"] == [row["approach"] for row in report[:2]]
    assert finalists["reports"]["setup"] == record(walk.steps["setup"])["reports"]["setup"]


def test_configs_take_each_finalists_best_search_trial(walk):
    configs = record(walk.steps["configs"])
    report = configs["reports"]["configs"]
    assert len(report) == 12
    for slot, config in enumerate(configs["choices"]["configs"], start=1):
        best = next(row for row in report if row["slot"] == slot)
        trial = planned(best["run_id"])
        assert (trial.slot, best["rank"]) == (slot, 1)
        assert Config(**config) == Config(trial.run_id, trial.learning_rate, trial.dropout)


def test_freeze_writes_the_winner_and_copies_the_six_repeats(walk):
    folder = walk.steps["freeze"]
    frozen = record(folder, FROZEN_NAME)
    assert not (folder / SELECTION_NAME).exists()
    assert frozen["format"] == "fraud-frozen/1"
    assert frozen["step"] == "freeze"
    assert set(frozen["reports"]) == {"setup", "finalists", "configs", "freeze"}
    winner, loser = frozen["finalists"]
    assert {winner["approach"], loser["approach"]} == set(frozen["choices"]["finalists"])
    median = winner["runs_best_first"][1]
    row = next(row for row in frozen["reports"]["freeze"] if row["run_id"] == median)
    assert frozen["winner"] == {
        "run_id": median,
        "approach": winner["approach"],
        "seed": planned(median).seed,
        "model_version": row["model_version"],
        "score_kind": frozen["winner"]["score_kind"],
        "threshold": row["threshold"],
    }
    assert frozen["winner"]["score_kind"] in ("logit", "reconstruction_error")
    assert set(frozen["scoring_seconds"].values()) == {1.0}
    assert {row["refused_rows"] for row in frozen["reports"]["freeze"]} == {0}
    # The synthetic runs all meet the validation target, so none ranks lower for missing it.
    assert {row["target_met"] for row in frozen["reports"]["freeze"]} == {True}
    assert {row["diverged"] for row in frozen["reports"]["freeze"]} == {False}
    repeats = [run.run_id for run in stage_runs("repeat")]
    assert sorted(frozen["scoring_seconds"]) == sorted(repeats)
    for run_id in repeats:
        for name in RUN_FILES:
            assert (folder / RUNS_FOLDER / run_id / name).read_bytes() == (
                walk.runs[run_id] / name
            ).read_bytes()


def test_freeze_logs_each_finalist_with_a_child_run_per_seed(walk):
    mlflow = walk.mlflow
    frozen = record(walk.steps["freeze"], FROZEN_NAME)
    seeds = {row["run_id"]: row["mlflow_run_id"] for row in frozen["reports"]["freeze"]}
    for finalist in frozen["finalists"]:
        approach = finalist["approach"]
        parent = mlflow.runs[finalist["mlflow_run_id"]]
        assert parent["name"] == f"finalist-{approach}"
        assert parent["status"] == "FINISHED"
        assert parent["tags"]["report_complete"] == "true"
        children = mlflow.children(finalist["mlflow_run_id"])
        assert sorted(children) == sorted(seeds[run_id] for run_id in finalist["runs_best_first"])
        for run_id in finalist["runs_best_first"]:
            child = mlflow.runs[seeds[run_id]]
            assert child["name"] == f"finalist-{approach}-seed{planned(run_id).seed}"
            assert (child["status"], child["tags"]["report_complete"]) == ("FINISHED", "true")


@pytest.mark.parametrize("met", [True, False])
def test_the_freeze_command_warns_when_no_finalist_met_the_validation_target(
    walk, tmp_path, monkeypatch, capsys, fake_mlflow, met
):
    frozen = record(walk.steps["freeze"], FROZEN_NAME)
    winner = frozen["winner"]
    # Every other seed differs from the winner's median run, so only the winner's row decides.
    for row in frozen["reports"]["freeze"]:
        row["target_met"] = met if row["run_id"] == winner["run_id"] else not met
    monkeypatch.setattr(cli, "use_job_threads", lambda: None)
    monkeypatch.setattr(cli, "job_lineage", lambda *_: walk.lineage)
    monkeypatch.setattr(cli, "run_step", lambda *_, **__: frozen)
    folders = [f"--{role}={tmp_path / role}" for role in ("manifest", "train", "validation", "out")]
    lineage = [f"--code-commit={'a' * 40}", f"--environment-sha256={'b' * 64}"]

    assert cli.main(["select", "--step=freeze", *lineage, *folders], load=lambda: fake_mlflow) == 0

    warning = (
        "warning: no finalist met the validation target of 10 false alarms per 10,000 payments;"
        " the winner is the best of the misses"
    )
    assert capsys.readouterr().out.splitlines() == [
        f"winner: {winner['run_id']}; model {winner['model_version']}",
        *([] if met else [warning]),
    ]


@pytest.mark.parametrize("step", ["setup", "freeze"])
@pytest.mark.parametrize("diverged", [0, 2])
def test_the_select_command_warns_of_each_diverged_run(
    walk, tmp_path, monkeypatch, capsys, fake_mlflow, step, diverged
):
    chosen = record(walk.steps[step], FROZEN_NAME if step == "freeze" else SELECTION_NAME)
    rows = chosen["reports"][step]
    for row in rows[:diverged]:
        row["diverged"] = True
    monkeypatch.setattr(cli, "use_job_threads", lambda: None)
    monkeypatch.setattr(cli, "job_lineage", lambda *_: walk.lineage)
    monkeypatch.setattr(cli, "run_step", lambda *_, **__: chosen)
    folders = [f"--{role}={tmp_path / role}" for role in ("manifest", "train", "validation", "out")]
    lineage = [f"--code-commit={'a' * 40}", f"--environment-sha256={'b' * 64}"]

    argv = ["select", f"--step={step}", *lineage, *folders]
    assert cli.main(argv, load=lambda: fake_mlflow) == 0

    if step == "freeze":
        winner = chosen["winner"]
        first = f"winner: {winner['run_id']}; model {winner['model_version']}"
    else:
        first = f"step: setup; choices {json.dumps(chosen['choices'], sort_keys=True)}"
    warning = (
        "warning: these runs diverged, so each is ranked on its best finite epoch:"
        f" {rows[0]['run_id']}, {rows[1]['run_id']}"
    )
    assert capsys.readouterr().out.splitlines() == [first, *([warning] if diverged else [])]


def test_each_training_stage_reads_the_selection_of_the_step_before_it(walk):
    lineage, steps = walk.lineage, walk.steps
    assert choices_for("screen-raw_amount-standard", None, lineage) is None
    with pytest.raises(SelectionRefused, match="takes no selection"):
        choices_for("screen-raw_amount-standard", steps["setup"], lineage)
    with pytest.raises(SelectionRefused, match="needs the selection of step setup"):
        choices_for("compare-transformer", None, lineage)
    with pytest.raises(SelectionRefused, match="finalists, not configs"):
        choices_for("search-1-01", steps["configs"], lineage)
    with pytest.raises(SelectionRefused, match="needs the selection of step finalists, not setup"):
        choices_for("search-1-01", steps["setup"], lineage)
    choices = choices_for("repeat-2-seed3", steps["configs"], lineage)
    assert resolve("repeat-2-seed3", choices).learning_rate == choices.configs[1].learning_rate


def test_a_selection_is_read_only_for_its_own_lineage(walk):
    other = Lineage("d" * 40, *list(walk.lineage.to_json().values())[1:])
    with pytest.raises(SelectionRefused, match="lineage"):
        read_selection(walk.steps["setup"], other)


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda r: r.update(extra=1), "exactly the fields"),
        (lambda r: r.update(step="freeze"), "not a selection record"),
        (lambda r: r["component"].update(version="2"), "not written by"),
        (lambda r: r["choices"].update(imbalance="focal", feature_set="nope"), "not valid"),
        (lambda r: r["choices"].update(finalists=["mlp", "transformer"]), "do not match its step"),
        (lambda r: r.update(screen_run="compare-transformer"), "does not match the choices"),
        (lambda r: r.update(screen_run="screen-x"), "not a planned run"),
        (lambda r: r.update(reports={}), "one report for each step"),
    ],
)
def test_a_changed_selection_is_refused(walk, tmp_path, edit, match):
    shutil.copytree(walk.steps["setup"], tmp_path / "setup")
    changed = record(tmp_path / "setup")
    edit(changed)
    (tmp_path / "setup" / SELECTION_NAME).write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(SelectionRefused, match=match):
        read_selection(tmp_path / "setup", walk.lineage)


def test_repeated_keys_in_a_selection_are_refused(walk, tmp_path):
    shutil.copytree(walk.steps["setup"], tmp_path / "setup")
    text = (tmp_path / "setup" / SELECTION_NAME).read_text(encoding="utf-8")
    (tmp_path / "setup" / SELECTION_NAME).write_text(
        text.replace('"step":', '"step": "setup", "step":', 1), encoding="utf-8"
    )
    with pytest.raises(SelectionRefused):
        read_selection(tmp_path / "setup", walk.lineage)


def test_the_steps_run_only_in_order(walk, tmp_path):
    with pytest.raises(SelectionRefused, match="takes no previous"):
        walk.select("setup", out=tmp_path / "a", previous=walk.steps["setup"])
    with pytest.raises(SelectionRefused, match="needs the selection of the step before"):
        run_step(
            "finalists",
            lineage=walk.lineage,
            run_folders=walk.run_folders("finalists"),
            previous_folder=None,
            **walk.data,
            out_folder=tmp_path / "b",
        )
    with pytest.raises(SelectionRefused, match="configs follows finalists, not setup"):
        walk.select("configs", out=tmp_path / "c", previous=walk.steps["setup"])
    with pytest.raises(SelectionRefused, match="one of"):
        walk.select("evaluate", out=tmp_path / "d", previous=walk.steps["configs"], run_folders=[])
    assert not any(tmp_path.iterdir())


def test_a_step_takes_exactly_its_stages_runs_in_plan_order(walk, tmp_path):
    folders = walk.run_folders("setup")
    with pytest.raises(SelectionRefused, match="takes the 12 runs of stage screen"):
        walk.select("setup", out=tmp_path / "a", run_folders=folders[:-1])
    folders[0], folders[1] = folders[1], folders[0]
    with pytest.raises(SelectionRefused, match="plan"):
        walk.select("setup", out=tmp_path / "b", run_folders=folders)
    assert not (tmp_path / "b" / SELECTION_NAME).exists()


def test_the_output_folder_must_be_new_and_apart_from_the_inputs(walk, tmp_path):
    with pytest.raises(SelectionRefused, match="already holds"):
        walk.select("setup", out=walk.steps["setup"])
    with pytest.raises(SelectionRefused, match="apart"):
        walk.select("setup", out=walk.runs["screen-raw_amount-standard"] / "out")
    with pytest.raises(SelectionRefused, match="apart"):
        walk.select("finalists", out=walk.steps["setup"] / "out")


def test_freeze_needs_mlflow(walk, tmp_path):
    with pytest.raises(SelectionRefused, match="needs MLflow"):
        run_step(
            "freeze",
            lineage=walk.lineage,
            run_folders=walk.run_folders("freeze"),
            previous_folder=walk.steps["configs"],
            **walk.data,
            out_folder=tmp_path / "freeze",
        )


def test_a_run_that_stopped_for_time_stops_the_workflow(walk, tmp_path):
    folders = copy_runs(walk, tmp_path, "setup")
    for folder in folders[3], folders[7]:
        run = record(folder, RUN_NAME)
        run["training"]["stopped_for_time"] = True
        (folder / RUN_NAME).write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(LimitsExhausted, match="limits are exhausted") as refused:
        walk.select("setup", out=tmp_path / "setup", run_folders=folders)
    assert f"{folders[3].name}, {folders[7].name}" in str(refused.value)
    assert not (tmp_path / "setup" / SELECTION_NAME).exists()


def test_a_diverged_run_is_ranked_as_any_other_and_marked_in_the_report(walk, tmp_path):
    before = record(walk.steps["setup"])
    rows = before["reports"]["setup"]
    folders = copy_runs(walk, tmp_path, "setup")
    # The best screen run is one of them, so it still wins after diverging.
    diverged = {rows[0]["run_id"], rows[-1]["run_id"]}
    for folder in folders:
        if folder.name in diverged:
            run = record(folder, RUN_NAME)
            run["training"].update(epochs=1, best_epoch=1, stopped_early=False, diverged=True)
            (folder / RUN_NAME).write_text(json.dumps(run), encoding="utf-8")
    again = walk.select("setup", out=tmp_path / "setup", run_folders=folders)
    assert (again["screen_run"], again["choices"]) == (before["screen_run"], before["choices"])
    assert again["reports"]["setup"] == [
        {**row, "diverged": row["run_id"] in diverged} for row in rows
    ]


def test_a_run_that_diverged_is_scored_on_the_epoch_it_kept(walk, tmp_path, diverge, fake_mlflow):
    screen = "screen-raw_amount-standard"
    folders = copy_runs(walk, tmp_path, "setup")
    (folder,) = (folder for folder in folders if folder.name == screen)
    shutil.rmtree(folder)
    diverge(2)
    with job_run(fake_mlflow, walk.lineage.to_json()) as payloads:
        trained = train_run(
            screen,
            choices=None,
            lineage=walk.lineage,
            **walk.data,
            pretrained_folder=None,
            out_folder=folder,
            payloads=payloads,
            started=0.0,
            clock=lambda: 0.0,
        )
    assert trained["training"]["diverged"] is True

    again = walk.select("setup", out=tmp_path / "setup", run_folders=folders)
    report = again["reports"]["setup"]
    (row,) = (row for row in report if row["run_id"] == screen)
    assert row["diverged"] is True
    keys = ("true_positives", "false_positives", "average_precision", "threshold")
    assert [row[key] for key in keys] == [trained["validation"][key] for key in keys]
    others = [row for row in report if row["run_id"] != screen]
    assert {row["diverged"] for row in others} == {False}
    before = record(walk.steps["setup"])["reports"]["setup"]
    assert [row["run_id"] for row in others] == [
        row["run_id"] for row in before if row["run_id"] != screen
    ]


def test_a_step_scores_runs_itself_and_ignores_their_records(walk, tmp_path):
    folders = copy_runs(walk, tmp_path, "setup")
    best = record(walk.steps["setup"])["reports"]["setup"]
    worst = next(folder for folder in folders if folder.name == best[-1]["run_id"])
    run = record(worst, RUN_NAME)
    run["validation"] = {**run["validation"], "true_positives": 10**6}
    (worst / RUN_NAME).write_text(json.dumps(run), encoding="utf-8")
    again = walk.select("setup", out=tmp_path / "setup", run_folders=folders)
    assert again["reports"]["setup"] == best


def test_a_cut_short_finalist_report_leaves_no_frozen_record(
    walk, tmp_path, monkeypatch, fake_mlflow
):
    def cut_short(tracker, summary):
        tracker.log_params({"approach": summary.approach})

    monkeypatch.setattr(select, "log_finalist", cut_short)
    with (
        pytest.raises(TrackingRefused, match="did not complete"),
        job_run(fake_mlflow, walk.lineage.to_json()) as payloads,
    ):
        run_step(
            "freeze",
            lineage=walk.lineage,
            run_folders=walk.run_folders("freeze"),
            previous_folder=walk.steps["configs"],
            **walk.data,
            out_folder=tmp_path / "freeze",
            payloads=payloads,
            clock=lambda: 0.0,
        )
    assert not (tmp_path / "freeze" / FROZEN_NAME).exists()
    # The first finalist's report was cut short, so its run failed and the step stopped there.
    names = {run["name"]: run["status"] for run in fake_mlflow.runs.values() if run["name"]}
    finalists = {name: status for name, status in names.items() if "-seed" not in name}
    assert list(finalists.values()) == ["FAILED"]
