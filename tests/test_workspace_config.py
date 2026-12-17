"""Tests for the workspace configuration: validation, region choice, the Git guard, render and CLI.

The private values are synthetic. Every failure message and CLI output is checked for them, so a
change that prints a private value fails here.
"""

import dataclasses
import datetime as dt
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from fraud_detection.workspace import config, costs, render
from fraud_detection.workspace.__main__ import main
from fraud_detection.workspace.config import (
    ConfigError,
    choose_region,
    ensure_git_ignored,
    hosting_cores_needed,
    load_private,
    load_settings,
    training_cores_needed,
)
from fraud_detection.workspace.render import render_specs, write_specs

REPO_ROOT = Path(__file__).resolve().parents[1]
SETTINGS = REPO_ROOT / "azureml" / "workspace.toml"
TEMPLATE = REPO_ROOT / "azureml" / "private.example.toml"

SUB = "11111111-2222-3333-4444-555555555555"
OTHER_SUB = SUB.replace("1", "2")
RG = "rg-synthetic-fraud-demo"
WS = "mlw-synthetic-fraud-demo"
PRIVATE_VALUES = (SUB, RG, WS)
HEAD = f'subscription_id = "{SUB}"\nresource_group = "{RG}"\nworkspace_name = "{WS}"\n'

PASSING = {
    "checked_on": config.today().isoformat(),
    "policy_permitted": True,
    "size_supported": True,
    "family_cores_free": 32,
    "regional_cores_free": 40,
    "hosting_family_cores_free": 8,
}


def _target(region):
    private = config.PrivateConfig(SUB, RG, WS, (), {})
    return config.check_target(load_settings(SETTINGS), private, region)


def _check(region, **changes):
    lines = [f"[checks.{region}]"]
    for key, value in {"target": f'"{_target(region)}"', **PASSING, **changes}.items():
        text = str(value).lower() if isinstance(value, bool) else str(value)
        lines.append(f"{key} = {text}")
    return "\n".join(lines) + "\n"


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _private(tmp_path, *checks, fallbacks=(), head=HEAD):
    text = head
    if fallbacks:
        text += "fallback_regions = [" + ", ".join(f'"{region}"' for region in fallbacks) + "]\n"
    return _write(tmp_path / "private.toml", text + "\n" + "".join(checks))


def _settings_with(tmp_path, old, new):
    text = SETTINGS.read_text(encoding="utf-8")
    assert old in text
    return _write(tmp_path / "workspace.toml", text.replace(old, new, 1))


def _smaller_cluster(tmp_path):
    """The committed settings on a 3-node cluster, which runs 3 jobs at once."""
    text = SETTINGS.read_text(encoding="utf-8")
    for old, new in [
        ("max_instances = 4", "max_instances = 3"),
        ("max_concurrent_jobs = 4", "max_concurrent_jobs = 3"),
    ]:
        assert old in text
        text = text.replace(old, new, 1)
    return load_settings(_write(tmp_path / "workspace.toml", text))


def _assert_private_values_hidden(text):
    for value in PRIVATE_VALUES:
        assert value not in text


@pytest.fixture
def settings():
    return load_settings(SETTINGS)


def test_committed_settings_load_with_the_quota_they_need(settings):
    assert training_cores_needed(settings) == 32
    assert hosting_cores_needed(settings) == 8


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('preference = ["eastus2"]', 'preference = ["westus3", "eastus2"]', "start with eastus2"),
        ('size = "Standard_D8s_v3"', 'size = "Standard_NC6s_v3"', "GPU sizes need separate"),
        ('size = "Standard_D8s_v3"', 'size = "Standard_D16s_v3"', "approved eight-core CPU"),
        ('tier = "dedicated"', 'tier = "low_priority"', "tier must be"),
        ("min_instances = 0", "min_instances = 1", "min_instances must be 0"),
        ("max_instances = 4", "max_instances = 5", "max_instances must be from 1 to 4"),
        ("max_instances = 4", "max_instances = 2", "max_concurrent_jobs is 4, .* \\(2 / 1\\)"),
        ("max_concurrent_jobs = 4", "max_concurrent_jobs = 2", "is 2, .* \\(4 / 1\\)"),
        ("idle_time_before_scale_down = 300", "idle_time_before_scale_down = 1800", "idle_time"),
        ("ssh_public_access_enabled = false", "ssh_public_access_enabled = true", "no public SSH"),
        ("max_run_minutes = 60", "max_run_minutes = 90", "max_run_minutes must be from 1 to 60"),
        ("planned_runs = 34", "planned_runs = 35", "from 1 to 34 \\(Decision #9 caps the plan"),
        ("training_node_hours = 34", "training_node_hours = 35", "at most 34 \\(Decision #9 caps"),
        ("max_run_minutes = 60", "max_run_minutes = 30", "more than planned_runs"),
        ("training_node_hours = 34", "training_node_hours = nan", "finite number"),
        ("instance_count = 1", "instance_count = 2", "instance_count must be 1"),
        ("max_hours = 2", "max_hours = 3", "max_hours must be above 0 and at most 2"),
        ('auth_mode = "aad_token"', 'auth_mode = "key"', 'auth_mode must be "aad_token"'),
        ('auth_mode = "aad_token"', 'auth_mode = "aml_token"', 'auth_mode must be "aad_token"'),
        ('auth_mode = "aad_token"', "", "auth_mode is missing"),
        ('role = "AcrPull"', 'role = "Owner"', "only data-plane roles"),
        ('when = "after_registry_created"', 'when = "after_workspace_created"', "for AcrPull"),
        ("days = 30", "days = true", "days must be a whole number"),
        ('currency = "USD"', 'currency = "EUR"', "currency must be"),
        ("egress_gb = 5", "egress_gb = 5\negress_tb = 1", "unknown key egress_tb"),
    ],
)
def test_settings_outside_the_approved_limits_are_rejected(tmp_path, old, new, message):
    with pytest.raises(ConfigError, match=message):
        load_settings(_settings_with(tmp_path, old, new))


def test_node_hours_below_what_the_runs_can_use_are_rejected(tmp_path):
    path = _settings_with(tmp_path, "training_node_hours = 34", "training_node_hours = 1")

    with pytest.raises(ConfigError) as info:
        load_settings(path)

    assert info.value.problems == [
        "settings.jobs.training_node_hours is less than planned_runs x max_run_minutes / 60 (34.0),"
        " so the estimate would price less training than the runs can use"
    ]


def test_template_must_be_filled_in(tmp_path, settings):
    path = _write(tmp_path / "private.toml", TEMPLATE.read_text(encoding="utf-8"))

    with pytest.raises(ConfigError) as info:
        load_private(path, settings)

    assert len(info.value.problems) == 3
    assert all("template placeholder" in problem for problem in info.value.problems)


@pytest.mark.parametrize(
    ("head", "extra", "message"),
    [
        (HEAD.replace(SUB, "not-a-guid"), "", "subscription_id must be a subscription GUID"),
        (HEAD.replace(SUB, "00000000-0000-0000-0000-000000000000"), "", "all-zero GUID"),
        (HEAD.replace(RG, f"{RG}."), "", "resource_group must be"),
        (HEAD.replace(WS, "ws"), "", "workspace_name must be"),
        (HEAD, 'fallback_regions = ["eastus2"]\n', "repeats a region"),
        (HEAD, 'fallback_regions = ["East US"]\n', "Azure region names"),
        (HEAD, _check("westus3"), r"not a candidate \(name not shown\)"),
        (HEAD, _check("eastus2", target='"not-a-target"'), "target must be the 12-character"),
        (HEAD, _check("eastus2", checked_on="2026-01-31T10:00:00"), "must be a date"),
        (HEAD, _check("eastus2", family_cores_free=-1), "family_cores_free must be from 0"),
        (HEAD, _check("eastus2", policy_permitted='"yes"'), "must be true or false"),
        (HEAD, f'note = "{SUB}"\n', r"unknown key \(name not shown\)"),
        (HEAD, f"{WS.replace('-', '_')} = 1\n", r"unknown key \(name not shown\)"),
        (HEAD, f'"{SUB}" = 1\n', r"unknown key \(name not shown\)"),
        (HEAD, f'broken = "{SUB}\n', "not valid TOML near line 4"),
    ],
)
def test_private_problems_name_the_field_never_the_value(tmp_path, settings, head, extra, message):
    path = _write(tmp_path / "private.toml", head + extra)

    with pytest.raises(ConfigError, match=message) as info:
        load_private(path, settings)

    _assert_private_values_hidden(str(info.value))
    for value in ("not-a-guid", "westus3", WS.replace("-", "_")):
        assert value not in str(info.value)
    assert info.value.__cause__ is None


@pytest.mark.parametrize(
    ("fallbacks", "checks", "status", "region"),
    [
        ((), (), "pending", None),
        ((), (_check("eastus2"),), "chosen", "eastus2"),
        (("westus3",), (_check("eastus2"), _check("westus3")), "chosen", "eastus2"),
        (
            ("westus3",),
            (_check("eastus2", family_cores_free=31), _check("westus3")),
            "chosen",
            "westus3",
        ),
        (
            ("westus3",),
            (_check("eastus2", policy_permitted=False), _check("westus3")),
            "chosen",
            "westus3",
        ),
        (("westus3",), (_check("eastus2", size_supported=False),), "pending", None),
        (
            ("westus3", "centralus"),
            (_check("eastus2", regional_cores_free=31), _check("centralus")),
            "pending",
            None,
        ),
        (
            ("westus3",),
            (_check("eastus2", size_supported=False), _check("westus3", policy_permitted=False)),
            "stop",
            None,
        ),
        ((), (_check("eastus2", family_cores_free=0),), "stop", None),
    ],
)
def test_region_rule_walks_candidates_in_order(
    tmp_path, settings, fallbacks, checks, status, region
):
    private = load_private(_private(tmp_path, *checks, fallbacks=fallbacks), settings)

    choice = choose_region(settings, private)

    assert (choice.status, choice.region) == (status, region)


def test_rejected_region_is_explained_and_hosting_gaps_are_open_items(tmp_path, settings):
    checks = (
        _check("eastus2", family_cores_free=24),
        _check("westus3", regional_cores_free=39, hosting_family_cores_free=4),
    )
    private = load_private(_private(tmp_path, *checks, fallbacks=("westus3",)), settings)

    choice = choose_region(settings, private)

    assert choice.region == "westus3"
    assert choice.notes == ("eastus2: skipped, standardDSv3Family has 24 free cores, 32 needed",)
    assert len(choice.open_items) == 2
    assert "standardDSv2Family has 4 free cores in westus3, 8 needed" in choice.open_items[0]
    assert choice.open_items[1] == (
        "hosting: 40 regional vCPUs are needed for the cluster and the endpoint together, 39 are"
        " free. The cluster's 32 cores count against quota even at zero nodes, so scaling it down"
        " frees nothing; request quota, or delete the cluster after training if that is approved,"
        " then check the usages again (#28)"
    )


CHECKED = dt.date(2026, 1, 31)


@pytest.mark.parametrize(
    ("checks", "on", "status", "note"),
    [
        ((_check("eastus2", checked_on=CHECKED),), CHECKED + dt.timedelta(days=7), "chosen", ""),
        (
            (_check("eastus2", checked_on=CHECKED),),
            CHECKED + dt.timedelta(days=8),
            "pending",
            "eastus2: checked 8 days ago, more than 7",
        ),
        (
            (_check("eastus2", checked_on=CHECKED),),
            CHECKED - dt.timedelta(days=1),
            "pending",
            "eastus2: checked_on is in the future",
        ),
        (
            (
                _check("eastus2", checked_on=CHECKED - dt.timedelta(days=30), size_supported=False),
                _check("westus3", checked_on=CHECKED),
            ),
            CHECKED,
            "pending",
            "eastus2: checked 30 days ago",
        ),
    ],
)
def test_old_or_future_checks_count_as_not_checked(tmp_path, settings, checks, on, status, note):
    private = load_private(_private(tmp_path, *checks, fallbacks=("westus3",)), settings)

    choice = choose_region(settings, private, on)

    assert choice.status == status
    assert note in " ".join(choice.notes)


def test_checks_for_another_target_count_as_not_checked(tmp_path, settings):
    recorded = _check("eastus2")
    smaller = _smaller_cluster(tmp_path)
    cases = [
        (settings, _private(tmp_path / "rg", recorded, head=HEAD.replace(RG, f"{RG}-2"))),
        (settings, _private(tmp_path / "sub", recorded, head=HEAD.replace(SUB, OTHER_SUB))),
        (smaller, _private(tmp_path / "same", recorded)),
    ]

    for plan, path in cases:
        private = load_private(path, plan)
        choice = choose_region(plan, private)

        assert choice.status == "pending"
        assert "recorded for another target" in choice.notes[0]
        assert f'target = "{config.check_target(plan, private, "eastus2")}"' in choice.notes[0]
        _assert_private_values_hidden(choice.notes[0])


def _git(cwd, *args):
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "--quiet")
    _write(root / ".gitignore", ".azureml/\nsecret-*.toml\n!secret-kept.toml\n")
    return root


@pytest.mark.parametrize("relative", [".azureml/private.toml", ".azureml/new/deep/target.json"])
def test_git_guard_accepts_paths_that_gitignore_ignores(repo, relative):
    ensure_git_ignored(repo / relative, "private file")


def test_git_guard_accepts_paths_outside_any_work_tree(tmp_path):
    ensure_git_ignored(tmp_path / "elsewhere" / "private.toml", "private file")


def test_git_guard_ignores_inherited_git_variables(repo, tmp_path, monkeypatch):
    # If GIT_DIR leaked through, Git would report "not a git repository" and the path would pass.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path))

    with pytest.raises(ConfigError, match="Git could commit"):
        ensure_git_ignored(repo / "private.toml", "private file")


def test_git_guard_refuses_paths_git_could_commit(repo):
    tracked = _write(repo / ".azureml" / "tracked.toml", "")
    _git(repo, "add", "--force", ".azureml/tracked.toml")
    _write(repo / ".git" / "info" / "exclude", "local.toml\n")
    visible = _write(repo / "visible.toml", "")
    link = repo / ".azureml" / "link.toml"
    link.symlink_to(visible)

    cases = {
        repo / "private.toml": "Git could commit",
        tracked: "Git could commit",
        repo / "secret-kept.toml": "not ignored by a .gitignore rule",
        repo / "local.toml": "not ignored by a .gitignore rule",
        link: "Git could commit",
    }
    for path, message in cases.items():
        with pytest.raises(ConfigError, match=message):
            ensure_git_ignored(path, "private file")


def test_git_guard_refuses_when_git_cannot_run(repo, monkeypatch):
    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(config.subprocess, "run", missing_git)

    with pytest.raises(ConfigError, match="Git could not check"):
        ensure_git_ignored(repo / ".azureml" / "private.toml", "private file")


def test_load_private_refuses_a_file_git_could_commit(repo, settings):
    path = _write(repo / "private.toml", HEAD)

    with pytest.raises(ConfigError, match="Git could commit"):
        load_private(path, settings)


def _chosen(tmp_path, settings):
    private = load_private(_private(tmp_path, _check("eastus2")), settings)
    return private, choose_region(settings, private)


def test_render_is_deterministic_and_matches_the_approved_cluster(tmp_path, settings):
    private, choice = _chosen(tmp_path, settings)

    specs = render_specs(settings, private, choice)

    assert specs == render_specs(settings, private, choice)
    header, _, body = specs["workspace.yml"].partition("\n")
    assert header.startswith(
        "# Generated by python -m fraud_detection.workspace render for eastus2"
    )
    workspace = json.loads(body)
    assert (workspace["name"], workspace["resource_group"], workspace["location"]) == (
        WS,
        RG,
        "eastus2",
    )
    assert workspace["allow_roleassignment_on_rg"] is True
    compute = json.loads(specs["compute.yml"].partition("\n")[2])
    assert {key: compute[key] for key in ("size", "tier", "min_instances", "max_instances")} == {
        "size": "Standard_D8s_v3",
        "tier": "dedicated",
        "min_instances": 0,
        "max_instances": 4,
    }
    assert compute["identity"] == {"type": "system_assigned"}
    target = json.loads(specs["target.json"])
    assert (target["subscription_id"], target["location"]) == (SUB, "eastus2")
    assert target["fingerprint"] in header


def test_fingerprint_changes_with_the_plan(tmp_path, settings, monkeypatch):
    private, _ = _chosen(tmp_path, settings)
    # Another candidate region changes the settings but not the specs or meters for eastus2.
    more_regions = load_settings(
        _settings_with(tmp_path, 'preference = ["eastus2"]', 'preference = ["eastus2", "westus3"]')
    )
    stamp = render.fingerprint(settings, private, "eastus2")

    assert stamp == render.fingerprint(load_settings(SETTINGS), private, "eastus2")
    assert stamp != render.fingerprint(more_regions, private, "eastus2")
    assert stamp != render.fingerprint(settings, private, "westus3")
    with monkeypatch.context() as patch:
        patch.setattr(render, "plan_lines", lambda plan, region: costs.plan_lines(plan, region)[1:])
        assert stamp != render.fingerprint(settings, private, "eastus2")
    with monkeypatch.context() as patch:
        patch.setattr(render, "COMPUTE_SCHEMA", "https://example.invalid/compute.schema.json")
        assert stamp != render.fingerprint(settings, private, "eastus2")


def test_render_refuses_without_a_chosen_region(tmp_path, settings):
    private = load_private(_private(tmp_path), settings)

    with pytest.raises(ConfigError, match="needs a chosen region"):
        render_specs(settings, private, choose_region(settings, private))


def test_write_specs_writes_owner_only_files_to_ignored_paths(repo, tmp_path, settings):
    private, choice = _chosen(tmp_path, settings)
    specs = render_specs(settings, private, choice)

    paths = write_specs(specs, repo / ".azureml" / "rendered")

    assert sorted(path.name for path in paths) == ["compute.yml", "target.json", "workspace.yml"]
    for path in paths:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert path.read_text(encoding="utf-8") == specs[path.name]
    with pytest.raises(ConfigError, match="Git could commit"):
        write_specs(specs, repo / "rendered")
    assert not (repo / "rendered").exists()


def test_failed_rewrite_keeps_the_previous_files(repo, tmp_path, settings, monkeypatch):
    private, choice = _chosen(tmp_path, settings)
    specs = render_specs(settings, private, choice)
    out_dir = repo / ".azureml" / "rendered"
    write_specs(specs, out_dir)
    newer = {name: text.replace("eastus2", "westus3") for name, text in specs.items()}
    real_open = os.open
    staged = []

    def open_failing_on_the_third_file(path, *args):
        if str(path).endswith(".partial"):
            staged.append(path)
            if len(staged) == 3:
                raise OSError("disk full")
        return real_open(path, *args)

    monkeypatch.setattr(os, "open", open_failing_on_the_third_file)
    with pytest.raises(OSError, match="disk full"):
        write_specs(newer, out_dir)

    assert {path.name: path.read_text(encoding="utf-8") for path in out_dir.iterdir()} == specs


def test_failed_move_leaves_no_mixed_set(repo, tmp_path, settings, monkeypatch):
    private, choice = _chosen(tmp_path, settings)
    specs = render_specs(settings, private, choice)
    out_dir = repo / ".azureml" / "rendered"
    write_specs(specs, out_dir)
    newer = {name: text.replace("eastus2", "westus3") for name, text in specs.items()}
    real_replace = os.replace
    moved = []

    def replace_failing_on_the_second_file(source, destination):
        moved.append(destination)
        if len(moved) == 2:
            raise OSError("device busy")
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", replace_failing_on_the_second_file)
    with pytest.raises(OSError, match="device busy"):
        write_specs(newer, out_dir)

    assert list(out_dir.iterdir()) == []


def test_failed_clean_up_keeps_the_move_error(repo, tmp_path, settings, monkeypatch):
    private, choice = _chosen(tmp_path, settings)
    specs = render_specs(settings, private, choice)
    out_dir = repo / ".azureml" / "rendered"
    real_replace = os.replace
    real_unlink = Path.unlink
    moved = []

    def replace_failing_on_the_second_file(source, destination):
        moved.append(destination)
        if len(moved) == 2:
            raise OSError("device busy")
        return real_replace(source, destination)

    def unlink_failing_after_the_move(self, missing_ok=False):
        if len(moved) >= 2:
            raise PermissionError("read-only folder")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(os, "replace", replace_failing_on_the_second_file)
    monkeypatch.setattr(Path, "unlink", unlink_failing_after_the_move)
    with pytest.raises(OSError, match="device busy"):
        write_specs(specs, out_dir)


def test_write_specs_does_not_write_through_a_hard_link(repo, tmp_path, settings):
    private, choice = _chosen(tmp_path, settings)
    specs = render_specs(settings, private, choice)
    out_dir = repo / ".azureml" / "rendered"
    out_dir.mkdir(parents=True)
    elsewhere = _write(tmp_path / "elsewhere.txt", "keep\n")
    os.link(elsewhere, out_dir / ".target.json.partial")

    write_specs(specs, out_dir)

    assert elsewhere.read_text(encoding="utf-8") == "keep\n"
    assert (out_dir / "target.json").read_text(encoding="utf-8") == specs["target.json"]


def test_write_specs_refuses_a_link_where_a_file_goes(repo, tmp_path, settings):
    private, choice = _chosen(tmp_path, settings)
    specs = render_specs(settings, private, choice)
    out_dir = repo / ".azureml" / "rendered"
    out_dir.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere.json"
    (out_dir / "target.json").symlink_to(elsewhere)

    with pytest.raises(ConfigError, match="not a regular file"):
        write_specs(specs, out_dir)

    assert (out_dir / "target.json").is_symlink()
    assert sorted(path.name for path in out_dir.iterdir()) == ["target.json"]
    assert not elsewhere.exists()


def _run(capsys, *argv, fetch=None):
    code = main(list(argv), fetch_json=fetch)
    out, err = capsys.readouterr()
    return code, out, err


def _cli_paths(private):
    return ["--settings", str(SETTINGS), "--private", str(private)]


@pytest.mark.parametrize("command", ["validate", "render", "estimate"])
def test_cli_never_prints_private_values(tmp_path, capsys, prices, command):
    good = _cli_paths(_private(tmp_path / "good", _check("eastus2")))
    bad_head = HEAD.replace(WS, "x")
    bad = _cli_paths(_private(tmp_path / "bad", _check("eastus2"), head=bad_head))
    extra = ["--out", str(tmp_path / "rendered")] if command == "render" else []

    ok_code, ok_out, ok_err = _run(capsys, command, *good, *extra, fetch=prices)
    bad_code, bad_out, bad_err = _run(capsys, command, *bad, *extra, fetch=prices)

    assert (ok_code, ok_err) == (0, "")
    assert bad_code == 1
    assert "workspace_name must be" in bad_err
    for text in (ok_out, ok_err, bad_out, bad_err):
        _assert_private_values_hidden(text)


def test_cli_validate_reports_pending_and_stop(tmp_path, capsys):
    pending = _cli_paths(_private(tmp_path / "pending"))
    stop = _cli_paths(_private(tmp_path / "stop", _check("eastus2", size_supported=False)))

    pending_code, pending_out, _ = _run(capsys, "validate", *pending)
    stop_code, stop_out, _ = _run(capsys, "validate", *stop)

    assert pending_code == 0
    assert "region: pending" in pending_out
    assert stop_code == 1
    assert "Nothing was substituted" in stop_out


def test_cli_render_writes_the_files(tmp_path, capsys):
    paths = _cli_paths(_private(tmp_path, _check("eastus2")))
    out_dir = tmp_path / "rendered"

    code, out, _ = _run(capsys, "render", *paths, "--out", str(out_dir))

    assert code == 0
    assert "rendered compute.yml, target.json, workspace.yml for eastus2" in out
    assert sorted(path.name for path in out_dir.iterdir()) == [
        "compute.yml",
        "target.json",
        "workspace.yml",
    ]


@pytest.mark.parametrize(
    ("checks", "flags", "code", "expected"),
    [
        ((_check("eastus2"),), [], 0, "Cost estimate for eastus2"),
        ((_check("eastus2"),), ["--what-if"], 1, "--what-if needs --region"),
        ((_check("eastus2"),), ["--region", "westus3"], 1, "add --what-if"),
        ((_check("eastus2"),), ["--region", "westus3", "--what-if"], 0, "WHAT-IF: westus3"),
        ((_check("eastus2"),), ["--region", "West US", "--what-if"], 1, "Azure region name"),
        ((), [], 1, "estimate needs a chosen region"),
        ((), ["--region", "eastus2", "--what-if"], 0, "WHAT-IF: eastus2"),
    ],
)
def test_cli_estimate_needs_the_chosen_region_or_a_what_if(
    tmp_path, capsys, prices, checks, flags, code, expected
):
    paths = _cli_paths(_private(tmp_path, *checks))

    result, out, err = _run(capsys, "estimate", *paths, *flags, fetch=prices)

    assert result == code
    assert expected in out + err


def test_cli_hides_unexpected_error_details(tmp_path, capsys):
    paths = _cli_paths(_private(tmp_path, _check("eastus2")))

    def failing_fetch(url):
        raise RuntimeError(f"boom {SUB}")

    code, out, err = _run(capsys, "estimate", *paths, fetch=failing_fetch)

    assert code == 2
    assert err == "error: unexpected RuntimeError; details are hidden\n"
    _assert_private_values_hidden(out + err)


def _guid(number):
    return f"{number:08x}-aaaa-4bbb-8ccc-{number:012x}"


ID_A = _guid(1)
ID_B = _guid(2)
ENDPOINT = "fraud-score-synthetic"
ENDPOINT_VALUES = (ID_A, ID_B, ENDPOINT)


def _caller(object_id, kind="User", extra=""):
    return f'[[approved_callers]]\nobject_id = "{object_id}"\nprincipal_type = "{kind}"\n{extra}'


def _with_endpoint(tmp_path, *callers, name=ENDPOINT):
    head = HEAD + (f'endpoint_name = "{name}"\n' if name else "")
    return _private(tmp_path, *(_caller(*caller) for caller in callers), head=head)


def test_private_endpoint_settings_load_with_object_ids_in_lower_case(tmp_path, settings):
    private = load_private(
        _with_endpoint(tmp_path, (ID_A.upper(), "User"), (ID_B, "ServicePrincipal")), settings
    )

    assert private.endpoint_name == ENDPOINT
    assert private.approved_callers == (
        config.ApprovedCaller(ID_A, "User"),
        config.ApprovedCaller(ID_B, "ServicePrincipal"),
    )
    for value in ENDPOINT_VALUES:
        assert value not in repr(private) + repr(private.approved_callers)


@pytest.mark.parametrize(
    ("name_line", "tables", "message"),
    [
        ("", _caller(ID_A[:-1]), r"approved_callers\[0\]\.object_id must be an Entra object ID"),
        ("", _caller("00000000-0000-0000-0000-000000000000"), "not the all-zero GUID"),
        ("", _caller(ID_A) + _caller(ID_A.upper(), "ServicePrincipal"), "more than once"),
        ("", _caller(ID_A, "Group"), "can't be Group: anyone added to the group later"),
        ("", _caller(ID_A, "group"), "can't be Group"),
        ("", _caller(ID_A, "ManagedIdentity"), "must be one of 'User', 'ServicePrincipal'"),
        ("", _caller(ID_A, extra=f'note = "{ID_B}"\n'), r"unknown key \(name not shown\)"),
        ("", "".join(_caller(_guid(n)) for n in range(1, 22)), "must be 1 to 20"),
        ("approved_callers = []\n", "", "must be 1 to 20"),
        ('endpoint_name = "-fraud-score"\n', "", "endpoint_name must be 3 to 32"),
        ('endpoint_name = "fraud-score-"\n', "", "endpoint_name must be 3 to 32"),
        (f'endpoint_name = "{"f" * 33}"\n', "", "endpoint_name must be 3 to 32"),
        ('endpoint_name = "<endpoint name>"\n', "", "template placeholder"),
    ],
)
def test_private_endpoint_problems_never_show_ids_or_names(
    tmp_path, settings, name_line, tables, message
):
    path = _private(tmp_path, tables, head=HEAD + name_line)

    with pytest.raises(ConfigError, match=message) as info:
        load_private(path, settings)

    _assert_private_values_hidden(str(info.value))
    for value in (ID_A[:-1], ID_B, "-fraud-score", "fraud-score-", "f" * 33):
        assert value not in str(info.value)


@pytest.mark.parametrize(
    ("name", "callers", "message"),
    [
        (None, (config.ApprovedCaller(ID_A, "User"),), "needs endpoint_name"),
        (ENDPOINT, (), r"needs at least one \[\[approved_callers\]\]"),
    ],
)
def test_render_endpoint_needs_a_name_and_callers(settings, name, callers, message):
    private = config.PrivateConfig(SUB, RG, WS, (), {}, name, callers)

    with pytest.raises(ConfigError, match=message):
        render.render_endpoint(settings, private)


def test_render_endpoint_refuses_settings_built_without_entra_tokens(settings):
    keys = dataclasses.replace(
        settings, hosting=dataclasses.replace(settings.hosting, auth_mode="key")
    )
    private = config.PrivateConfig(
        SUB, RG, WS, (), {}, ENDPOINT, (config.ApprovedCaller(ID_A, "User"),)
    )

    with pytest.raises(ConfigError, match="endpoint needs auth_mode aad_token"):
        render.render_endpoint(keys, private)


def test_endpoint_files_grant_only_the_score_action_to_each_caller(tmp_path, settings):
    path = _with_endpoint(tmp_path, (ID_A, "User"), (ID_B, "ServicePrincipal"))
    private = load_private(path, settings)

    files = render.render_endpoint(settings, private)

    assert files == render.render_endpoint(settings, private)
    header, _, body = files["endpoint.yml"].partition("\n")
    endpoint = json.loads(body)
    assert (endpoint["$schema"], endpoint["name"]) == (render.ENDPOINT_SCHEMA, ENDPOINT)
    assert endpoint["auth_mode"] == "aad_token"
    role = json.loads(files["scorer_role.json"])
    assert role["Actions"] == [config.SCORE_ACTION]
    assert role["NotActions"] == role["DataActions"] == role["NotDataActions"] == []
    assert role["AssignableScopes"] == [f"/subscriptions/{SUB}/resourceGroups/{RG}"]
    allowed = [
        action
        for action in config.AUDITED_ACTIONS
        if config.role_allows(role["Actions"], role["NotActions"], action)
    ]
    assert allowed == [config.SCORE_ACTION]
    grants = json.loads(files["caller_grants.json"])
    assert grants["role"] == role["Name"]
    assert grants["scope"] == (
        f"/subscriptions/{SUB}/resourceGroups/{RG}/providers/Microsoft.MachineLearningServices"
        f"/workspaces/{WS}/onlineEndpoints/{ENDPOINT}"
    )
    assert grants["grants"] == [
        {"object_id": ID_A, "principal_type": "User"},
        {"object_id": ID_B, "principal_type": "ServicePrincipal"},
    ]
    check = grants["access_check"]
    assert check["auth_mode"] == "aad_token"
    assert check["approved_object_ids"] == [ID_A, ID_B]
    assert check["actions"] == list(config.AUDITED_ACTIONS)
    assert check["assignments"] == list(config.AUDITED_ASSIGNMENTS)
    assert getattr(config, check["match"].rpartition(".")[2]) is config.role_allows
    assert grants["fingerprint"] in header


def test_endpoint_settings_leave_the_workspace_fingerprint_alone(tmp_path, settings):
    plain = load_private(_private(tmp_path / "plain"), settings)
    first = load_private(_with_endpoint(tmp_path / "first", (ID_A, "User")), settings)
    second = load_private(_with_endpoint(tmp_path / "second", (ID_B, "User")), settings)

    stamps = {
        render.fingerprint(settings, private, "eastus2") for private in (plain, first, second)
    }

    assert len(stamps) == 1
    grants = [
        json.loads(render.render_endpoint(settings, private)["caller_grants.json"])
        for private in (first, second)
    ]
    assert grants[0]["fingerprint"] != grants[1]["fingerprint"]


def test_cli_validate_reports_the_endpoint_without_its_values(tmp_path, capsys):
    named = _cli_paths(_with_endpoint(tmp_path / "named", (ID_A, "User"), (ID_B, "User")))
    unnamed = _cli_paths(_private(tmp_path / "unnamed"))

    named_code, named_out, _ = _run(capsys, "validate", *named)
    unnamed_code, unnamed_out, _ = _run(capsys, "validate", *unnamed)

    assert (named_code, unnamed_code) == (0, 0)
    assert "endpoint: auth_mode aad_token; endpoint_name is set; 2 approved caller(s)" in named_out
    assert "endpoint_name is not set; 0 approved caller(s)" in unnamed_out
    assert "the endpoint command needs endpoint_name" in unnamed_out
    assert "the endpoint command needs" not in named_out
    for out in (named_out, unnamed_out):
        assert "open item: endpoint access beyond the approved callers is unchecked" in out
        _assert_private_values_hidden(out)
        for value in ENDPOINT_VALUES:
            assert value not in out


def test_cli_endpoint_writes_owner_only_files(tmp_path, capsys):
    paths = _cli_paths(_with_endpoint(tmp_path, (ID_A, "User"), (ID_B, "ServicePrincipal")))
    out_dir = tmp_path / "rendered"

    code, out, err = _run(capsys, "endpoint", *paths, "--out", str(out_dir))

    assert (code, err) == (0, "")
    assert (
        "rendered caller_grants.json, endpoint.yml, scorer_role.json for 2 approved caller(s)"
    ) in out
    assert "#28 only after its access audit" in out
    assert "open item: endpoint access beyond the approved callers is unchecked" in out
    for path in out_dir.iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    _assert_private_values_hidden(out)
    for value in ENDPOINT_VALUES:
        assert value not in out


def test_cli_endpoint_refuses_without_a_name_or_callers(tmp_path, capsys):
    paths = _cli_paths(_private(tmp_path))
    out_dir = tmp_path / "rendered"

    code, out, err = _run(capsys, "endpoint", *paths, "--out", str(out_dir))

    assert (code, out) == (1, "")
    assert "endpoint needs endpoint_name" in err
    assert "endpoint needs at least one [[approved_callers]]" in err
    assert not out_dir.exists()


_ML = "Microsoft.MachineLearningServices/workspaces"
_ENDPOINTS = f"{_ML}/onlineEndpoints"
# Published built-in roles, trimmed to the entries for Azure ML and Microsoft.Authorization.
PUBLISHED_ROLES = {
    "Owner": (["*"], []),
    "Contributor": (
        ["*"],
        [
            "Microsoft.Authorization/*/Delete",
            "Microsoft.Authorization/*/Write",
            "Microsoft.Authorization/elevateAccess/Action",
        ],
    ),
    "User Access Administrator": (
        ["*/read", "Microsoft.Authorization/*", "Microsoft.Support/*"],
        [],
    ),
    "Role Based Access Control Administrator": (
        [
            "Microsoft.Authorization/roleAssignments/write",
            "Microsoft.Authorization/roleAssignments/delete",
            "*/read",
            "Microsoft.Support/*",
        ],
        [],
    ),
    "AzureML Data Scientist": (
        [f"{_ML}/*/read", f"{_ML}/*/action", f"{_ML}/*/delete", f"{_ML}/*/write"],
        [
            f"{_ML}/delete",
            f"{_ML}/write",
            f"{_ML}/computes/*/write",
            f"{_ML}/computes/*/delete",
            f"{_ML}/computes/listKeys/action",
            f"{_ML}/listKeys/action",
        ],
    ),
    "Azure AI Developer": (
        [
            f"{_ML}/*/read",
            f"{_ML}/*/action",
            f"{_ML}/*/delete",
            f"{_ML}/*/write",
            "Microsoft.Authorization/*/read",
        ],
        [f"{_ML}/delete", f"{_ML}/write", f"{_ML}/listKeys/action"],
    ),
    "Azure AI Administrator": ([f"{_ML}/*", "Microsoft.Authorization/*/read"], []),
}
ENDPOINT_ACTIONS = set(config.ENDPOINT_ACTIONS)
ASSIGN_ACTION = "Microsoft.Authorization/roleAssignments/write"
DEFINE_ACTION = "Microsoft.Authorization/roleDefinitions/write"


@pytest.mark.parametrize(
    ("role", "expected"),
    [
        ("Owner", {*ENDPOINT_ACTIONS, ASSIGN_ACTION, DEFINE_ACTION}),
        ("Contributor", ENDPOINT_ACTIONS),
        ("User Access Administrator", {ASSIGN_ACTION, DEFINE_ACTION}),
        ("Role Based Access Control Administrator", {ASSIGN_ACTION}),
        ("AzureML Data Scientist", ENDPOINT_ACTIONS),
        ("Azure AI Developer", ENDPOINT_ACTIONS),
        ("Azure AI Administrator", ENDPOINT_ACTIONS),
    ],
)
def test_role_allows_finds_every_broad_role_the_audit_must_catch(role, expected):
    actions, not_actions = PUBLISHED_ROLES[role]

    allowed = {
        action
        for action in config.AUDITED_ACTIONS
        if config.role_allows(actions, not_actions, action)
    }

    assert allowed == expected


@pytest.mark.parametrize(
    ("actions", "not_actions", "action", "expected"),
    [
        ([f"{_ENDPOINTS}/score/action"], [], f"{_ENDPOINTS}/score/action", True),
        ([f"{_ENDPOINTS.upper()}/SCORE/ACTION"], [], f"{_ENDPOINTS}/score/action", True),
        ([f"{_ENDPOINTS}/*"], [f"{_ENDPOINTS}/score/*"], f"{_ENDPOINTS}/score/action", False),
        ([f"{_ENDPOINTS}/*/action"], [], f"{_ENDPOINTS}/write", False),
        ([f"{_ML}/listKeys/action"], [], f"{_ENDPOINTS}/listKeys/action", False),
        (["*a" * 500 + "b"], [], "a" * 5000, False),
    ],
)
def test_role_allows_matches_patterns_as_azure_does(actions, not_actions, action, expected):
    assert config.role_allows(actions, not_actions, action) is expected


@pytest.mark.parametrize(
    ("actions", "not_actions", "action", "error"),
    [
        ("*", [], config.SCORE_ACTION, TypeError),
        (["*"], "*/write", config.SCORE_ACTION, TypeError),
        ([None], [], config.SCORE_ACTION, TypeError),
        (["*"], [], f"{_ENDPOINTS}/*", ValueError),
        (["*"], [], "", ValueError),
    ],
)
def test_role_allows_refuses_malformed_input(actions, not_actions, action, error):
    with pytest.raises(error):
        config.role_allows(actions, not_actions, action)


def test_module_runs_with_the_readme_command():
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}

    result = subprocess.run(
        [sys.executable, "-m", "fraud_detection.workspace", "--help"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "{validate,render,estimate,endpoint}" in result.stdout
