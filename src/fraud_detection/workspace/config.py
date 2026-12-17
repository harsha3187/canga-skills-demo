"""Load and check the Azure ML workspace configuration, and choose its region.

The shared settings in `azureml/workspace.toml` are committed. The private file (by default
`.azureml/private.toml`) names the subscription, resource group and workspace, records the
read-only quota and policy checks, and can name the scoring endpoint and its approved callers. It
must stay out of Git, so it is refused unless a `.gitignore` rule ignores it. Messages about the
private file name the field, never its value.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_SETTINGS_PATH = Path("azureml/workspace.toml")
DEFAULT_PRIVATE_PATH = Path(".azureml/private.toml")
RENDER_DIR = Path(".azureml/rendered")

FIRST_REGION = "eastus2"

# Approved sizes: cores per node and the Azure ML quota family they count against. Anything else,
# GPU sizes included, needs a new decision (Decision #9); nothing is ever substituted.
APPROVED_CPU_SIZES = {"Standard_D8s_v3": (8, "standardDSv3Family")}
APPROVED_HOSTING_SIZES = {"Standard_DS3_v2": (4, "standardDSv2Family")}

MAX_NODES = 4
IDLE_SECONDS = 300
MAX_RUN_MINUTES = 60
MAX_HOSTING_HOURS = 2
# Decision #9 approves 34 planned training runs and up to 34 training node-hours.
MAX_PLANNED_RUNS = 34
MAX_TRAINING_NODE_HOURS = 34
# Quota and policy change, so recorded checks older than this count as not checked.
MAX_CHECK_AGE_DAYS = 7

ALLOWED_GRANTS = (
    ("Storage Blob Data Reader", "workspace_storage_account"),
    ("Storage Blob Data Contributor", "workspace_storage_account"),
    ("AcrPull", "workspace_container_registry"),
)
GRANT_TIMES = ("after_workspace_created", "after_registry_created")
REGISTRY_SKUS = ("Basic", "Standard", "Premium")

# The scoring endpoint takes Entra tokens only (D-47): keys and Azure ML tokens go to anyone who
# can list or fetch them, so they can't be limited to the approved callers.
ENDPOINT_AUTH_MODE = "aad_token"
_ENDPOINTS = "Microsoft.MachineLearningServices/workspaces/onlineEndpoints"
SCORE_ACTION = f"{_ENDPOINTS}/score/action"
# Each of these lets its holder call the endpoint, or turn on a way to call it.
ENDPOINT_ACTIONS = (
    SCORE_ACTION,
    f"{_ENDPOINTS}/token/action",
    f"{_ENDPOINTS}/listKeys/action",
    f"{_ENDPOINTS}/regenerateKeys/action",
    f"{_ENDPOINTS}/write",
    f"{_ENDPOINTS}/deployments/write",
)
# A holder of either can turn on the score action for themselves after the audit: by assigning a
# role, or by editing a custom role they already hold.
AUDITED_ACTIONS = (
    *ENDPOINT_ACTIONS,
    "Microsoft.Authorization/roleAssignments/write",
    "Microsoft.Authorization/roleDefinitions/write",
)
# Eligible (PIM) holders can switch their role on after the audit, so they count as holders.
AUDITED_ASSIGNMENTS = (
    "active",
    "inherited",
    "group membership",
    "eligible (PIM)",
    "eligible group membership (PIM for Groups)",
)
PRINCIPAL_TYPES = ("User", "ServicePrincipal")
MAX_APPROVED_CALLERS = 20

REGION_RE = re.compile(r"[a-z][a-z0-9]{2,30}")
GUID_RE = re.compile(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}")
TARGET_RE = re.compile(r"[0-9a-f]{12}")
RESOURCE_GROUP_RE = re.compile(r"[A-Za-z0-9_.()\-]{0,89}[A-Za-z0-9_()\-]")
WORKSPACE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{2,32}")
COMPUTE_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{0,14}[A-Za-z0-9]")
ENDPOINT_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]{1,30}[A-Za-z0-9]")
TAG_KEY_RE = re.compile(r"[A-Za-z0-9_.\-]{1,512}")
_SHOWN_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,39}")
_MISSING = object()


class ConfigError(ValueError):
    """The configuration has problems; each one is a line that a person can act on."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = list(problems)


@dataclass(frozen=True)
class Workspace:
    display_name: str
    description: str
    hbi_workspace: bool
    tags: dict[str, str]


@dataclass(frozen=True)
class Compute:
    name: str
    size: str
    tier: str
    min_instances: int
    max_instances: int
    idle_time_before_scale_down: int
    ssh_public_access_enabled: bool
    identity: str

    @property
    def cores_per_node(self) -> int:
        return APPROVED_CPU_SIZES[self.size][0]

    @property
    def quota_family(self) -> str:
        return APPROVED_CPU_SIZES[self.size][1]


@dataclass(frozen=True)
class Jobs:
    nodes_per_job: int
    max_concurrent_jobs: int
    max_run_minutes: int
    planned_runs: int
    training_node_hours: float


@dataclass(frozen=True)
class Hosting:
    instance_type: str
    instance_count: int
    max_hours: float
    auth_mode: str

    @property
    def cores_per_instance(self) -> int:
        return APPROVED_HOSTING_SIZES[self.instance_type][0]

    @property
    def quota_family(self) -> str:
        return APPROVED_HOSTING_SIZES[self.instance_type][1]


@dataclass(frozen=True)
class RoleGrant:
    principal: str
    role: str
    scope: str
    when: str


@dataclass(frozen=True)
class EstimateInputs:
    currency: str
    overhead_node_hours: float
    days: int
    storage_gb: float
    egress_gb: float
    registry_sku: str


@dataclass(frozen=True)
class Settings:
    region_preference: tuple[str, ...]
    workspace: Workspace
    compute: Compute
    jobs: Jobs
    hosting: Hosting
    roles: tuple[RoleGrant, ...]
    estimate: EstimateInputs


@dataclass(frozen=True)
class RegionCheck:
    """Results of the read-only Azure ML checks for one region, recorded by hand in #18."""

    target: str
    checked_on: dt.date
    policy_permitted: bool
    size_supported: bool
    family_cores_free: int
    regional_cores_free: int
    hosting_family_cores_free: int


@dataclass(frozen=True, repr=False)
class ApprovedCaller:
    """An Entra user or service principal allowed to call the scoring endpoint (D-47)."""

    object_id: str
    principal_type: str

    def __repr__(self) -> str:
        return "ApprovedCaller(<values hidden>)"


@dataclass(frozen=True, repr=False)
class PrivateConfig:
    subscription_id: str
    resource_group: str
    workspace_name: str
    fallback_regions: tuple[str, ...]
    checks: dict[str, RegionCheck]
    endpoint_name: str | None = None
    approved_callers: tuple[ApprovedCaller, ...] = ()

    def __repr__(self) -> str:
        return "PrivateConfig(<values hidden>)"


@dataclass(frozen=True)
class RegionChoice:
    """The outcome of the region rule: "chosen", "pending" (a check is missing) or "stop"."""

    region: str | None
    status: str
    notes: tuple[str, ...]
    open_items: tuple[str, ...]


class _Table:
    """Read typed values from one TOML table, collecting problems instead of stopping at the first.

    Messages never include a value, so the same reader is safe for the private file. With
    `hide_keys`, unknown key names aren't shown either, because a mistyped line in the private file
    can put a private value where a key belongs.
    """

    def __init__(
        self, data: Any, where: str, problems: list[str], *, hide_keys: bool = False
    ) -> None:
        self.where = where
        self.problems = problems
        self.hide_keys = hide_keys
        self.data: dict[str, Any] = data if isinstance(data, dict) else {}
        self.used: set[str] = set()
        if not isinstance(data, dict):
            self.problems.append(f"{where} must be a table")

    def fail(self, key: str, message: str) -> None:
        self.problems.append(f"{self.where}.{key} {message}")

    def _value(self, key: str, optional: bool = False) -> Any:
        self.used.add(key)
        if key not in self.data:
            if not optional:
                self.fail(key, "is missing")
            return _MISSING
        return self.data[key]

    def text(
        self,
        key: str,
        rule: str,
        pattern: re.Pattern[str] | None = None,
        *,
        optional: bool = False,
    ) -> str | None:
        value = self._value(key, optional)
        if value is _MISSING:
            return None
        if not isinstance(value, str) or not value.strip():
            self.fail(key, "must be a non-empty string")
            return None
        if "<" in value or ">" in value:
            self.fail(key, "still holds a template placeholder")
            return None
        if pattern is not None and not pattern.fullmatch(value):
            self.fail(key, f"must be {rule}")
            return None
        if pattern is None and len(value) > 1024:
            self.fail(key, f"must be {rule}")
            return None
        return value

    def choice(self, key: str, options: tuple[str, ...]) -> str | None:
        value = self._value(key)
        if value is _MISSING:
            return None
        if value not in options:
            self.fail(key, "must be one of " + ", ".join(repr(option) for option in options))
            return None
        return value

    def exact(self, key: str, expected: object, why: str) -> Any:
        value = self._value(key)
        if value is _MISSING:
            return None
        if type(value) is not type(expected) or value != expected:
            self.fail(key, f"must be {json.dumps(expected)} ({why})")
            return None
        return value

    def flag(self, key: str) -> bool | None:
        value = self._value(key)
        if value is _MISSING:
            return None
        if not isinstance(value, bool):
            self.fail(key, "must be true or false")
            return None
        return value

    def integer(self, key: str, low: int, high: int, *, why: str | None = None) -> int | None:
        value = self._value(key)
        if value is _MISSING:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            self.fail(key, "must be a whole number")
            return None
        if not low <= value <= high:
            self.fail(key, f"must be from {low} to {high}" + (f" ({why})" if why else ""))
            return None
        return value

    def number(
        self,
        key: str,
        low: float,
        high: float,
        *,
        above_low: bool = False,
        why: str | None = None,
    ) -> float | None:
        value = self._value(key)
        if value is _MISSING:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            self.fail(key, "must be a finite number")
            return None
        too_low = value <= low if above_low else value < low
        if too_low or value > high:
            lower = "above" if above_low else "at least"
            self.fail(
                key, f"must be {lower} {low:g} and at most {high:g}" + (f" ({why})" if why else "")
            )
            return None
        return float(value)

    def regions(self, key: str, *, optional: bool = False) -> tuple[str, ...] | None:
        value = self._value(key, optional)
        if value is _MISSING:
            return () if optional else None
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            self.fail(key, "must be a list of region names")
            return None
        if not all(REGION_RE.fullmatch(item) for item in value):
            self.fail(key, "must hold Azure region names such as eastus2")
            return None
        if len(set(value)) != len(value):
            self.fail(key, "lists a region more than once")
            return None
        return tuple(value)

    def table(self, key: str, *, optional: bool = False) -> _Table | None:
        value = self._value(key, optional)
        if value is _MISSING:
            return None
        return _Table(value, f"{self.where}.{key}", self.problems, hide_keys=self.hide_keys)

    def finish(self) -> None:
        for key in self.data:
            if key not in self.used:
                shown = (
                    key
                    if not self.hide_keys and _SHOWN_KEY_RE.fullmatch(key)
                    else "(name not shown)"
                )
                self.problems.append(f"{self.where} has an unknown key {shown}")


def _read_toml(path: Path, label: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise ConfigError([f"{label}: {path} does not exist"]) from None
    except OSError as error:
        raise ConfigError([f"{label}: {path} could not be read ({error.strerror})"]) from None
    try:
        return tomllib.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        raise ConfigError([f"{label}: {path} is not UTF-8 text"]) from None
    except tomllib.TOMLDecodeError as error:
        # The parser's message can quote the text it choked on, so only the line number is kept.
        line = re.search(r"line (\d+)", str(error))
        where = f" near line {line.group(1)}" if line else ""
        raise ConfigError([f"{label}: {path} is not valid TOML{where}"]) from None


def load_settings(path: Path = DEFAULT_SETTINGS_PATH) -> Settings:
    """Load the committed settings and enforce the approved limits."""
    problems: list[str] = []
    root = _Table(_read_toml(path, "settings"), "settings", problems)

    regions = root.table("regions")
    preference = regions.regions("preference") if regions else None
    if regions:
        regions.finish()
    if preference is not None and (not preference or preference[0] != FIRST_REGION):
        problems.append(
            f"settings.regions.preference must start with {FIRST_REGION} (Decision #14)"
        )

    workspace = _read_workspace(root.table("workspace"), problems)
    compute = _read_compute(root.table("compute"), problems)
    jobs = _read_jobs(root.table("jobs"), compute, problems)
    hosting = _read_hosting(root.table("hosting"), problems)
    roles = _read_roles(root._value("roles"), problems)
    estimate = _read_estimate(root.table("estimate"), problems)
    root.finish()

    if problems:
        raise ConfigError(problems)
    return Settings(preference, workspace, compute, jobs, hosting, roles, estimate)


def _read_workspace(table: _Table | None, problems: list[str]) -> Workspace | None:
    if table is None:
        return None
    display_name = table.text("display_name", "at most 1024 characters")
    description = table.text("description", "at most 1024 characters")
    hbi_workspace = table.flag("hbi_workspace")
    tags = _read_tags(table, problems)
    table.finish()
    if None in (display_name, description, hbi_workspace, tags):
        return None
    return Workspace(display_name, description, hbi_workspace, tags)


def _read_tags(table: _Table, problems: list[str]) -> dict[str, str] | None:
    value = table._value("tags")
    if value is _MISSING:
        return None
    valid = (
        isinstance(value, dict)
        and len(value) <= 50
        and all(
            TAG_KEY_RE.fullmatch(key)
            and isinstance(item, str)
            and len(item) <= 256
            and "<" not in item
            and ">" not in item
            for key, item in value.items()
        )
    )
    if not valid:
        problems.append(
            f"{table.where}.tags must be at most 50 string tags with simple names and values"
            " of at most 256 characters"
        )
        return None
    return dict(value)


def _read_compute(table: _Table | None, problems: list[str]) -> Compute | None:
    if table is None:
        return None
    name = table.text(
        "name", "2 to 16 letters, digits or '-', starting with a letter", COMPUTE_NAME_RE
    )
    size = table.text("size", "an Azure VM size such as Standard_D8s_v3")
    if size is not None and size not in APPROVED_CPU_SIZES:
        if size.startswith("Standard_N"):
            table.fail("size", "is a GPU size; GPU sizes need separate approval (Decision #9)")
        else:
            approved = ", ".join(APPROVED_CPU_SIZES)
            table.fail("size", f"must be an approved eight-core CPU size: {approved}")
        size = None
    tier = table.exact("tier", "dedicated", "Decision #9")
    min_instances = table.exact("min_instances", 0, "the cluster scales to zero")
    max_instances = table.integer("max_instances", 1, MAX_NODES)
    idle = table.exact("idle_time_before_scale_down", IDLE_SECONDS, "five idle minutes")
    ssh = table.exact("ssh_public_access_enabled", False, "no public SSH")
    identity = table.exact("identity", "system_assigned", "jobs run as the cluster identity")
    table.finish()
    values = (name, size, tier, min_instances, max_instances, idle, ssh, identity)
    if any(value is None for value in values):
        return None
    return Compute(*values)


def _read_jobs(table: _Table | None, compute: Compute | None, problems: list[str]) -> Jobs | None:
    if table is None:
        return None
    nodes_per_job = table.exact("nodes_per_job", 1, "Decision #9")
    concurrent = table.integer("max_concurrent_jobs", 1, MAX_NODES)
    run_minutes = table.integer("max_run_minutes", 1, MAX_RUN_MINUTES)
    planned_runs = table.integer(
        "planned_runs", 1, MAX_PLANNED_RUNS, why="Decision #9 caps the plan at 34 training runs"
    )
    node_hours = table.number(
        "training_node_hours",
        0,
        MAX_TRAINING_NODE_HOURS,
        above_low=True,
        why="Decision #9 caps the plan at 34 training node-hours",
    )
    table.finish()
    values = (nodes_per_job, concurrent, run_minutes, planned_runs, node_hours)
    if any(value is None for value in values):
        return None
    jobs = Jobs(*values)
    # The training job runs as many runs at once as the cluster has nodes, so a smaller
    # max_concurrent_jobs would look like a limit but change nothing (#79).
    if (
        compute is not None
        and jobs.nodes_per_job * jobs.max_concurrent_jobs != compute.max_instances
    ):
        problems.append(
            f"settings.jobs.max_concurrent_jobs is {jobs.max_concurrent_jobs}, but must equal"
            f" compute.max_instances / nodes_per_job ({compute.max_instances} /"
            f" {jobs.nodes_per_job}): only the cluster's node count limits how many jobs run at"
            " once; to run fewer, lower max_instances as well"
        )
    run_hours = jobs.planned_runs * jobs.max_run_minutes / 60
    if jobs.training_node_hours > run_hours:
        problems.append(
            "settings.jobs.training_node_hours is more than planned_runs x max_run_minutes allows"
        )
    # The value is printed with repr, so copying it into the TOML file gives exactly run_hours.
    if jobs.training_node_hours < run_hours:
        problems.append(
            "settings.jobs.training_node_hours is less than planned_runs x max_run_minutes / 60"
            f" ({run_hours!r}), so the estimate would price less training than the runs can use"
        )
    return jobs


def _read_hosting(table: _Table | None, problems: list[str]) -> Hosting | None:
    if table is None:
        return None
    instance_type = table.text("instance_type", "an Azure VM size")
    if instance_type is not None and instance_type not in APPROVED_HOSTING_SIZES:
        approved = ", ".join(APPROVED_HOSTING_SIZES)
        table.fail("instance_type", f"must be an approved hosting size: {approved}")
        instance_type = None
    count = table.exact("instance_count", 1, "one demo replica, Decision #9")
    hours = table.number("max_hours", 0, MAX_HOSTING_HOURS, above_low=True)
    auth_mode = table.exact(
        "auth_mode", ENDPOINT_AUTH_MODE, "Entra tokens only, so only approved callers get in, D-47"
    )
    table.finish()
    if None in (instance_type, count, hours, auth_mode):
        return None
    return Hosting(instance_type, count, hours, auth_mode)


def _read_roles(value: Any, problems: list[str]) -> tuple[RoleGrant, ...] | None:
    if value is _MISSING:
        return None
    if not isinstance(value, list) or not value:
        problems.append("settings.roles must be one or more [[roles]] tables")
        return None
    grants: list[RoleGrant] = []
    for index, item in enumerate(value):
        table = _Table(item, f"settings.roles[{index}]", problems)
        principal = table.exact("principal", "compute_identity", "only the cluster identity")
        role = table.text("role", "an Azure role name")
        scope = table.text("scope", "a workspace resource")
        when = table.choice("when", GRANT_TIMES)
        table.finish()
        if role is not None and scope is not None and (role, scope) not in ALLOWED_GRANTS:
            allowed = "; ".join(f"{name} on {target}" for name, target in ALLOWED_GRANTS)
            table.fail("role", f"and scope are not allowed; only data-plane roles are: {allowed}")
            role = None
        if role == "AcrPull" and when is not None and when != "after_registry_created":
            table.fail("when", 'must be "after_registry_created" for AcrPull')
            when = None
        if None not in (principal, role, scope, when):
            grants.append(RoleGrant(principal, role, scope, when))
    return tuple(grants)


def _read_estimate(table: _Table | None, problems: list[str]) -> EstimateInputs | None:
    if table is None:
        return None
    currency = table.exact("currency", "USD", "list prices are fetched in USD")
    overhead = table.number("overhead_node_hours", 0, 10_000)
    days = table.integer("days", 1, 31)
    storage_gb = table.number("storage_gb", 0, 10_000)
    egress_gb = table.number("egress_gb", 0, 10_000)
    registry_sku = table.choice("registry_sku", REGISTRY_SKUS)
    table.finish()
    values = (currency, overhead, days, storage_gb, egress_gb, registry_sku)
    if any(value is None for value in values):
        return None
    return EstimateInputs(*values)


def load_private(path: Path, settings: Settings) -> PrivateConfig:
    """Load the private file after checking that Git ignores it."""
    ensure_git_ignored(path, "private file")
    problems: list[str] = []
    root = _Table(_read_toml(path, "private"), "private", problems, hide_keys=True)

    subscription_id = root.text("subscription_id", "a subscription GUID", GUID_RE)
    if subscription_id is not None and not subscription_id.strip("0-"):
        root.fail("subscription_id", "must be a real subscription, not the all-zero GUID")
        subscription_id = None
    resource_group = root.text(
        "resource_group",
        "1 to 90 letters, digits, '_', '-', '.', '(' or ')', not ending in '.'",
        RESOURCE_GROUP_RE,
    )
    workspace_name = root.text(
        "workspace_name",
        "3 to 33 letters, digits, '-' or '_', starting with a letter or digit",
        WORKSPACE_NAME_RE,
    )
    fallbacks = root.regions("fallback_regions", optional=True)
    if fallbacks and set(fallbacks) & set(settings.region_preference):
        root.fail("fallback_regions", "repeats a region from the committed preference")
        fallbacks = None
    candidates = settings.region_preference + (fallbacks or ())
    checks = _read_checks(root.table("checks", optional=True), candidates, problems)
    endpoint_name = root.text(
        "endpoint_name",
        "3 to 32 letters, digits or '-', starting with a letter and not ending in '-'",
        ENDPOINT_NAME_RE,
        optional=True,
    )
    callers = _read_callers(root, problems)
    root.finish()

    if problems:
        raise ConfigError(problems)
    return PrivateConfig(
        subscription_id,
        resource_group,
        workspace_name,
        fallbacks,
        checks,
        endpoint_name,
        callers,
    )


def _read_callers(root: _Table, problems: list[str]) -> tuple[ApprovedCaller, ...]:
    """Read the `[[approved_callers]]` tables: Entra object IDs, never shown in a message."""
    value = root._value("approved_callers", optional=True)
    if value is _MISSING:
        return ()
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_APPROVED_CALLERS:
        root.fail(
            "approved_callers", f"must be 1 to {MAX_APPROVED_CALLERS} [[approved_callers]] tables"
        )
        return ()
    callers: list[ApprovedCaller] = []
    for index, item in enumerate(value):
        table = _Table(item, f"{root.where}.approved_callers[{index}]", problems, hide_keys=True)
        object_id = table.text("object_id", "an Entra object ID (a GUID)", GUID_RE)
        if object_id is not None and not object_id.strip("0-"):
            table.fail("object_id", "must be a real object ID, not the all-zero GUID")
            object_id = None
        kind = table.data.get("principal_type")
        if isinstance(kind, str) and kind.lower() == "group":
            table.used.add("principal_type")
            table.fail(
                "principal_type",
                "can't be Group: anyone added to the group later could call the endpoint, so"
                " approve each User or ServicePrincipal instead",
            )
            principal_type = None
        else:
            principal_type = table.choice("principal_type", PRINCIPAL_TYPES)
        table.finish()
        if object_id is not None and principal_type is not None:
            callers.append(ApprovedCaller(object_id.lower(), principal_type))
    if len({caller.object_id for caller in callers}) != len(callers):
        root.fail("approved_callers", "lists an object ID more than once")
    return tuple(callers)


def role_allows(actions: Sequence[str], not_actions: Sequence[str], action: str) -> bool:
    """Whether a role with these Actions and NotActions allows `action`, as Azure RBAC decides.

    Some pattern in `actions` must match and none in `not_actions`. A pattern matches when it
    equals the action ignoring case, each `*` standing for any text, `/` included, so `*/read`
    matches every read. #28 calls it with a role's Actions and NotActions, and again with its
    DataActions and NotDataActions.
    """
    for name, patterns in (("actions", actions), ("not_actions", not_actions)):
        if isinstance(patterns, str) or not isinstance(patterns, Sequence):
            raise TypeError(f"{name} must be a list of action patterns, not one string")
        if not all(isinstance(pattern, str) for pattern in patterns):
            raise TypeError(f"{name} must hold only strings")
    if not isinstance(action, str) or not action or "*" in action:
        raise ValueError("action must be one action name, without '*'")
    return any(_matches(pattern, action) for pattern in actions) and not any(
        _matches(pattern, action) for pattern in not_actions
    )


def _matches(pattern: str, action: str) -> bool:
    # Greedy wildcard matching with one remembered star: time grows with the product of the two
    # lengths at worst, where a regular expression of many stars could take exponential time.
    pattern, action = pattern.lower(), action.lower()
    p = a = 0
    star, resume = -1, 0
    while a < len(action):
        if p < len(pattern) and pattern[p] == "*":
            star, resume = p, a
            p += 1
        elif p < len(pattern) and pattern[p] == action[a]:
            p += 1
            a += 1
        elif star >= 0:
            p = star + 1
            resume += 1
            a = resume
        else:
            return False
    return all(character == "*" for character in pattern[p:])


def _read_checks(
    table: _Table | None, candidates: tuple[str, ...], problems: list[str]
) -> dict[str, RegionCheck]:
    """Read one table per region; choose_region decides whether each still fits the plan."""
    checks: dict[str, RegionCheck] = {}
    if table is None:
        return checks
    for region in list(table.data):
        if region not in candidates:
            problems.append(
                f"{table.where} has a table for a region that is not a candidate (name not"
                " shown); candidates are the committed preference and fallback_regions"
            )
            table.used.add(region)
            continue
        entry = table.table(region)
        if entry is None:
            continue
        target = entry.text("target", "the 12-character target that validate prints", TARGET_RE)
        checked_on = _read_date(entry, "checked_on")
        policy = entry.flag("policy_permitted")
        supported = entry.flag("size_supported")
        family = entry.integer("family_cores_free", 0, 1_000_000)
        regional = entry.integer("regional_cores_free", 0, 1_000_000)
        hosting = entry.integer("hosting_family_cores_free", 0, 1_000_000)
        entry.finish()
        values = (target, checked_on, policy, supported, family, regional, hosting)
        if all(value is not None for value in values):
            checks[region] = RegionCheck(*values)
    table.finish()
    return checks


def _read_date(table: _Table, key: str) -> dt.date | None:
    value = table._value(key)
    if value is _MISSING:
        return None
    if isinstance(value, str):
        try:
            value = dt.date.fromisoformat(value)
        except ValueError:
            value = None
    if not isinstance(value, dt.date) or isinstance(value, dt.datetime):
        table.fail(key, "must be a date such as 2026-01-31")
        return None
    return value


def _git_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["LC_ALL"] = "C"
    return env


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", f"core.excludesFile={os.devnull}", *args],
        cwd=cwd,
        env=_git_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def ensure_git_ignored(path: Path, what: str) -> None:
    """Refuse a path that Git could commit.

    The check runs on the real path, after symlinks, in whichever Git work tree holds it. A path in
    a work tree must match a `.gitignore` rule and must not be tracked; a local exclude file
    doesn't count, because it isn't shared. A path outside every work tree is accepted. Any other
    Git failure is a refusal.
    """
    real = Path(os.path.realpath(path))
    anchor = real.parent
    while not anchor.is_dir():
        anchor = anchor.parent
    refused = ConfigError([f"{what}: Git could not check {path}, so it is refused"])
    try:
        top = _git(["rev-parse", "--show-toplevel"], anchor)
    except (OSError, subprocess.TimeoutExpired):
        raise refused from None
    if top.returncode != 0:
        if "not a git repository" in top.stderr:
            return
        raise refused
    root = Path(os.path.realpath(top.stdout.strip()))
    try:
        relative = real.relative_to(root).as_posix()
    except ValueError:
        raise refused from None
    try:
        result = _git(["check-ignore", "--verbose", "--", relative], root)
    except (OSError, subprocess.TimeoutExpired):
        raise refused from None
    if result.returncode == 1:
        raise ConfigError(
            [f"{what}: Git could commit {path}; keep it under .azureml/, which Git ignores"]
        )
    if result.returncode != 0:
        raise refused
    rule = result.stdout.partition("\t")[0]
    source, _, rest = rule.partition(":")
    pattern = rest.partition(":")[2]
    if Path(source).name != ".gitignore" or pattern.startswith("!"):
        raise ConfigError(
            [f"{what}: {path} is not ignored by a .gitignore rule; keep it under .azureml/"]
        )


def candidate_regions(settings: Settings, private: PrivateConfig) -> tuple[str, ...]:
    return settings.region_preference + private.fallback_regions


def training_cores_needed(settings: Settings) -> int:
    return settings.compute.max_instances * settings.compute.cores_per_node


def hosting_cores_needed(settings: Settings) -> int:
    """Quota for the endpoint: Azure ML holds back 20% more instances, rounded up, for upgrades."""
    instances = -(-settings.hosting.instance_count * 6 // 5)
    return instances * settings.hosting.cores_per_instance


def today() -> dt.date:
    """Today's local date, the calendar people use when they record `checked_on`."""
    return dt.date.today()


def short_hash(payload: object) -> str:
    """The first 12 hex digits of a SHA-256 of `payload` as canonical JSON."""
    text = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def check_target(settings: Settings, private: PrivateConfig, region: str) -> str:
    """What a region's read-only checks are for: the subscription, names, region and settings.

    Policy and quota can depend on any of them, so a check recorded for another target counts as
    not checked. Fallback regions and the recorded checks themselves are left out.
    """
    return short_hash(
        {
            "checks_for": region,
            "settings": asdict(settings),
            "subscription_id": private.subscription_id.lower(),
            "resource_group": private.resource_group,
            "workspace_name": private.workspace_name,
        }
    )


def choose_region(
    settings: Settings, private: PrivateConfig, on: dt.date | None = None
) -> RegionChoice:
    """Pick the first candidate with permitted capacity, in order, East US 2 first.

    A candidate with no recorded check, a check for another target (see check_target), or a check
    more than MAX_CHECK_AGE_DAYS old on `on` (default today) stops the walk as "pending", so a
    later region is chosen only when every earlier one was checked recently and rejected. Training
    capacity decides; hosting gaps become open items. When nothing qualifies the answer is "stop",
    never another size.
    """
    on = on or today()
    compute = settings.compute
    hosting = settings.hosting
    need = training_cores_needed(settings)
    hosting_need = hosting_cores_needed(settings)
    notes: list[str] = []
    for region in candidate_regions(settings, private):
        check = private.checks.get(region)
        target = check_target(settings, private, region)
        if check is None:
            notes.append(
                f"{region}: not checked yet; record the read-only checks in [checks.{region}]"
                f' with target = "{target}"'
            )
            return RegionChoice(None, "pending", tuple(notes), ())
        if check.target != target:
            notes.append(
                f"{region}: the checks were recorded for another target; the subscription,"
                " resource group, workspace name or committed settings changed since. Run them"
                f' again and record target = "{target}"'
            )
            return RegionChoice(None, "pending", tuple(notes), ())
        age = (on - check.checked_on).days
        if age < 0:
            notes.append(f"{region}: checked_on is in the future; fix the date")
            return RegionChoice(None, "pending", tuple(notes), ())
        if age > MAX_CHECK_AGE_DAYS:
            notes.append(
                f"{region}: checked {age} days ago, more than {MAX_CHECK_AGE_DAYS}; run the"
                " read-only checks again"
            )
            return RegionChoice(None, "pending", tuple(notes), ())
        reasons = []
        if not check.policy_permitted:
            reasons.append("policy does not permit it")
        if not check.size_supported:
            reasons.append(f"Azure ML does not offer {compute.size} there")
        if check.family_cores_free < need:
            reasons.append(
                f"{compute.quota_family} has {check.family_cores_free} free cores, {need} needed"
            )
        if check.regional_cores_free < need:
            reasons.append(f"{check.regional_cores_free} regional vCPUs are free, {need} needed")
        if reasons:
            notes.append(f"{region}: skipped, " + "; ".join(reasons))
            continue
        open_items = []
        if check.hosting_family_cores_free < hosting_need:
            open_items.append(
                f"hosting: {hosting.quota_family} has {check.hosting_family_cores_free} free cores"
                f" in {region}, {hosting_need} needed for {hosting.instance_count}"
                f" {hosting.instance_type} replica with the upgrade reserve;"
                " request quota before #28"
            )
        if check.regional_cores_free < need + hosting_need:
            open_items.append(
                f"hosting: {need + hosting_need} regional vCPUs are needed for the cluster and the"
                f" endpoint together, {check.regional_cores_free} are free. The cluster's {need}"
                " cores count against quota even at zero nodes, so scaling it down frees nothing;"
                " request quota, or delete the cluster after training if that is approved, then"
                " check the usages again (#28)"
            )
        return RegionChoice(region, "chosen", tuple(notes), tuple(open_items))
    return RegionChoice(None, "stop", tuple(notes), ())
