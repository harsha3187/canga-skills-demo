# Learn loop engineering with canga-skills

This repository is a companion for learning loop engineering with
[cng-orchestrate](https://github.com/macromania/canga-skills). Loop engineering is the practice of designing the
work around coding agents so that they can take a feature from an idea to merged pull requests, while you step
in only where a decision needs you.

This fork plans a credit card fraud detector using deep learning in Azure ML.
[wayfinder](https://github.com/mattpocock/skills) plans the app with you, and cng-orchestrate runs the agents
that build it.

## What you'll learn

- How to turn a loose idea into decisions and a plan that agents can build from.
- How an orchestrator runs one agent per issue, each in its own terminal tab and git worktree.
- How agent reviews and CI decide what merges, and where follow-up work goes.
- Where you give input after the loop starts, and how to follow its progress.
- How to tune a loop: concurrency, progress reports, and the model for each role.

## How it works

The work has two parts. First, you design the loop together with one agent session. Then the loop runs: agents
build the app, and you give input when it's needed.

### Loop design

| Step | What happens |
|---|---|
| 1. Context extraction | wayfinder reads the idea in `instructions/context.md` and asks you what the finished result looks like. |
| 2. Design | It asks how the app should look and behave, sometimes with a rough prototype for you to react to. |
| 3. De-risking | Research tickets check the facts that your decisions depend on, such as the stack, storage, and CI. |
| 4. Decisions | Each ticket closes with your decision, recorded on a map issue in your fork. |
| 5. Plans | The session writes a build epic: one issue per piece of work, each with acceptance criteria and an order. |

### The loop

```mermaid
flowchart TB
    you([You]) -->|"/cng-orchestrate"| orch[Orchestrator]
    orch -->|reads status| epic[(Build epic)]
    orch --> w1[Worker] & w2[Worker] & w3[Worker]
    w1 & w2 & w3 --> prs[Pull requests]
    prs --> review[Review and CI]
    review --> merged[Merged]
    review -.-> followups[Follow-up issues]
```

| Step | What happens |
|---|---|
| 6. Iteration | cng-orchestrate starts a worker agent for each ready issue. The worker plans the change, implements it, and runs a rubber-duck review and a security review of its own work before it opens a pull request. |
| 7. Feedback | A separate agent reviews each pull request, and CI runs `make check`. The worker fixes the problems they report. Findings that can wait become follow-up issues. |
| 8. Completion | The pull request merges, and the orchestrator starts the next issue until the epic is done. |

During the loop, you answer the orchestrator's start-up question, work through its checklist of anything only a
person can do, and read its progress reports. You can steer it at any time by typing into its session.

## Get started

1. Fork and clone the repository, and then set up your fork:

   ```sh
   gh repo fork macromania/canga-skills-demo --clone
   cd canga-skills-demo
   make setup
   ```

   `make setup` points `gh` at your fork, turns on issues, restores the skills listed in `skills-lock.json`, and
   creates the labels that wayfinder uses. `make skills` reapplies the repository's
   planning and branch policies. For already restored skills, run
   `make wayfinder-policy canga-policy`. If the patch no longer matches upstream,
   stop and review it before orchestrating.

1. On GitHub, open your fork's **Actions** tab and turn on workflows. Forks start with workflows turned off.

1. Open a tab in a terminal multiplexer (cmux, tmux, herdr, or Rex), go to your clone, and start GitHub Copilot
   CLI or Claude Code. You use this one session for the rest of the steps.

1. Describe a new feature with `/wayfinder <your idea>` or resume Phase 1:

   ```text
   /wayfinder https://github.com/harsha3187/canga-skills-demo/issues/1
   ```

   [Continuous planning](instructions/planning.md) runs until a decision, blocker or
   approval needs you. See **Planning status** on the map for progress and the resume
   command. Review the linked implementation epic before approving it.

1. After approval, run the loop from the target branch named in the GitHub epic:

   ```text
   /cng-orchestrate follow instructions/build.md
   ```

   The orchestrator checks your machine, asks its start-up question, and starts each worker in a new tab. Pull
   requests appear in your fork as the workers finish.

When the epic is closed, pull the approved target branch and follow the run instructions.

## Develop

`make check` runs the same lint and tests as CI. It needs only `python3` with the `venv` module, `make`, `git`,
and network access to PyPI, GitHub and `download.pytorch.org`. You don't install uv, Python 3.12 or any tools
yourself:

```sh
make check
```

The first run creates two folders that Git ignores, and later runs reuse them. To start again, delete both.

- `.tools/` holds uv 0.13.16, installed from `tools/uv-requirements.txt`, which pins the hash of every uv file.
- `.venv/` holds Python 3.12.16, which uv downloads, and the tools locked in `uv.lock`, such as ruff and pytest.
  `make check` runs ruff and pytest only from here, so it fails with `No module named ruff` when they are
  missing, for example when `UV_NO_DEV` is set, even if another copy is on your `PATH` or `PYTHONPATH`.

| Task | Command |
|---|---|
| Fix lint and formatting | `make format`. Ruff also formats Python code blocks in Markdown files. |
| Add a package | `.tools/bin/uv add pandas`, or `.tools/bin/uv add --dev mypy` for a tool |
| Change a pin | Edit the version in `pyproject.toml`, then run `.tools/bin/uv lock` |
| Update uv | Change the version in `tools/uv-requirements.in` and `required-version` in `pyproject.toml`. Run `.tools/bin/uv pip compile --no-config tools/uv-requirements.in --generate-hashes --universal -o tools/uv-requirements.txt`, then `make check`. |

Commit `uv.lock` together with `pyproject.toml`. `make check` installs with `--locked`, so it fails when the two
differ. Packages install only from prebuilt wheels, never from source.

The code depends on numpy and PyTorch. On Linux and Windows, uv takes the CPU-only PyTorch build from PyTorch's
own index, set in `[tool.uv.sources]` in `pyproject.toml`, so CI doesn't download gigabytes of CUDA libraries.
Keep that source when you change the torch pin. The three networks are in `src/fraud_detection/models.py`, the
four imbalance options in `imbalance.py`, and the training loop with early stopping in `training.py`. The
autoencoder trained only on legitimate rows, its anomaly score, and the encoder classifier fine-tuned from it are
in `autoencoder.py`. The three feature sets and their train-only standardization are in `features.py`.

Four numpy-only modules judge the models:
- `metrics.py` computes average precision, ROC-AUC, the precision-recall curve and Wilson intervals.
- `evaluation.py` picks the review threshold and computes every count and rate at that threshold.
- `selection.py` ranks the seeds and approaches and evaluates the winner once on test.
- `reporting.py` writes the results to MLflow.

The review threshold is the one that catches the most fraud on validation while keeping false alarms at 10 or
fewer per 10,000 transactions. On 2,000 rows that allows 2 false alarms, so a third is too many. When two
thresholds catch the same fraud, the higher one wins, so no false alarm is spent for nothing. Rows that score
the largest float64, such as an autoencoder row whose reconstruction error is NaN or infinite, are always
flagged; if they alone break the target, the report says the target was missed. Runs and finalists that meet
the target rank ahead of every one that misses it; within each group, more fraud caught wins, then fewer false
alarms, higher average precision and faster scoring. If no finalist meets it, the best of the misses still wins,
and `select freeze` prints a warning. Each step report and `finalist_summary.json` mark every run's
`target_met`. The test partition reuses that threshold without changing it. A classifier's run whose training
diverged keeps its best finite epoch and is ranked like any other: its `run.json` and each step report mark it
`diverged`, and `select` prints a warning naming it. One that diverged before its first epoch finished fails its
job with a plain error, `training diverged in the first epoch`, and leaves no `run.json`, so no step ranks it.
A row outside the train range (see [Score a payment](#score-a-payment)) never
reaches the model: it scores the largest float64 too, so it's flagged, and each report counts it apart, in a
`refusals` section and as `validation_refused_rows` or `test_refused_rows` in MLflow. Training screens its
validation rows the same way, so in every epoch such a row stays away from the model and counts in that epoch's
average precision at the largest float64 (#128). A scorer that gives a refused row any other score, for example
2.0, is refused before a threshold or metric is worked out (#129). Each `log_*` function in
`reporting.py` takes the tracker as an argument, so the job passes in the `mlflow` module and the tests pass in
a fake. The package doesn't depend on MLflow.

Tests use synthetic rows from `fraud_detection.synthetic.make_transactions`, which have the same columns as the
Kaggle dataset. Git ignores the real dataset, MLflow runs, trained models and Azure or Kaggle credentials, and
`tests/test_repository_hygiene.py` fails if one of them would be committed.

Data, model and credential files are ignored by type at any depth, for example `*.csv`, `*.tsv`, `*.jsonl`,
`*.feather`, `*.zip`, `*.gz`, `*.pt` and `config.json`. So are the folders that tools write wherever they run,
such as `outputs/`, `artifacts/`, `checkpoints/`, `mlruns/` and `mlartifacts/`, and a `raw/` folder inside any
`data/` folder. The folders `data/`, `build/` and `dist/` are ignored only at the top of the repo. So
`components/data/component.yml` can be committed, but `components/data/creditcard.csv.gz` and
`components/data/raw/transactions.json` can't.

Ruff lints and format-checks every Python file that Git doesn't ignore, except in folders that tools make, such
as `venv/` and `node_modules/`. Ruff's default `exclude` list also skips every folder named `dist/`, so
`[tool.ruff]` in `pyproject.toml` repeats that list without `dist`. Ruff still skips the top-level `dist/`,
because it skips what `.gitignore` ignores. `tests/test_repository_hygiene.py` runs ruff on a scratch copy of
the repo and checks that it reports a badly written file at each Python path in `MUST_BE_COMMITTABLE` and none in
the top-level `dist/`.

To commit a file that a rule ignores, add `!` rules below that rule in `.gitignore`, and add the path to
`MUST_BE_COMMITTABLE` in `tests/test_repository_hygiene.py`. When a folder rule ignores the file, a `!` rule for
the file alone does nothing, because Git never looks inside an ignored folder. So the `!` rule must name the
folder, then ignore the folder's contents again, then allow only the file you need. For example, to commit
`components/train/outputs/schema.yaml` while the rest of that folder stays ignored:

```gitignore
!components/train/outputs/
components/train/outputs/*
!components/train/outputs/schema.yaml
```

## Prepare the Azure ML workspace configuration

Phase 1 runs in its own Azure ML workspace. This repo holds the plan for it. Nothing here signs in to Azure or
creates anything; #18 does that after approval.

- `azureml/workspace.toml` is committed. It sets the region order, the CPU cluster (0 to 4 `Standard_D8s_v3`
  nodes), the job limits, the demo endpoint, the role grants and the cost allowances. The tool rejects values
  outside the approved limits. For example, a GPU size fails, because a GPU needs separate approval, and so do
  more than 34 planned runs or 34 training node-hours (Decision #9). `training_node_hours` must also equal
  `planned_runs` × `max_run_minutes` / 60, so the estimate prices all the training the runs can use.
- `.azureml/private.toml` is ignored by Git. It names the subscription, resource group and workspace, and holds
  the results of the read-only checks. For the scoring endpoint, it also names the endpoint and the people and
  apps approved to call it. Start from the template, then replace every `<...>` value:

```sh
mkdir -p .azureml && cp azureml/private.example.toml .azureml/private.toml
```

The project isn't installed as a package, so the commands add `src` to `PYTHONPATH`:

```sh
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.workspace validate
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.workspace render
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.workspace estimate
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.workspace endpoint
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.workspace deployment
```

| Command | What it does |
|---|---|
| `validate` | Checks both files and picks the region. Output says private values are set, never what they are. |
| `render` | Writes `workspace.yml`, `compute.yml` and `target.json` to `.azureml/rendered/`, for the chosen region only. |
| `estimate` | Prices the plan with public list prices. `--region westus3 --what-if` prices another region as a what-if. |
| `endpoint` | Writes `endpoint.yml`, `scorer_role.json` and `caller_grants.json` to `.azureml/rendered/`, for #28. See below. |
| `deployment` | Writes `deployment.yml` to `.azureml/rendered/`: the deployment that serves one registered model version, for #28. See [Render the deployment](#render-the-deployment). |

The tool refuses a private file or an output folder that Git could commit, such as a copy at the repo root.

### How the region is chosen

East US 2 is tried first, then any `fallback_regions` in order. The first region whose checks pass is chosen. A
region is skipped when policy blocks it, when Azure ML doesn't offer `Standard_D8s_v3` there, or when fewer than 32
cores are free (4 nodes × 8 cores) in the DSv3 family or the regional total. For example, if East US 2 has 24 free
DSv3 cores, it is skipped and the next region is tried.

- A region with no `[checks.<region>]` table stops the walk as **pending**, so a later region never wins by
  accident.
- Checks more than 7 days old count as not checked, because quota and policy change. For example, checks
  recorded on 1 March still count on 8 March, and the region is pending again on 9 March. A `checked_on` date in
  the future is also pending.
- When every region is skipped, the answer is **stop**. Nothing else is tried instead, such as a GPU or a smaller
  size.
- Gaps for the endpoint (8 DSv2 cores with Azure ML's upgrade reserve, and 40 regional cores for the cluster and
  the endpoint together) don't block the choice. They are printed as open items for #28. The cluster's 32 cores
  count against quota even when it has scaled to zero nodes, so scaling down frees nothing. To close a regional
  gap, request quota, or delete the cluster after training if that is approved, then check the usages again.

### The read-only checks, for #18

Run these for each candidate region, from the repo root, and record the results in `[checks.<region>]`. Before
you paste the block, set `REGION` to the region whose table you are filling in, such as `REGION=eastus2`, or
`REGION=westus3` for a fallback; both URLs use it. The block never sets `REGION` itself, so it can't swap your
region for another. If `REGION` is unset or empty, the block prints what to set, and no command with a region
runs. `SUBSCRIPTION_ID` comes from `.azureml/private.toml`, so the checks run in the subscription that
`validate` hashed. If it comes out empty, for example because the file is missing, `${SUBSCRIPTION_ID:?}` stops
each command instead of letting the Azure CLI use its default subscription.

Free cores are the limit minus the current value in the usages output. Each table also records `target`, which
`validate` prints for each candidate region, such as `checks target for eastus2: 3f2a…`. It changes when the
subscription, resource group, workspace name or committed settings change. For example, if you rename the
resource group after recording the checks, the region is pending again until you run the checks again and record
the new target.

```sh
private_value() { .tools/bin/uv run --no-sync python -I -c 'import sys, tomllib; print(tomllib.load(open(".azureml/private.toml", "rb"))[sys.argv[1]])' "$1"; }
SUBSCRIPTION_ID="$(private_value subscription_id)"
: "${REGION:?set REGION to the region whose [checks.<region>] table you are filling in, such as eastus2}"
az account show --subscription "${SUBSCRIPTION_ID:?}" --query "{name:name, state:state}"
az rest --method get --url "https://management.azure.com/subscriptions/${SUBSCRIPTION_ID:?}/providers/Microsoft.MachineLearningServices/locations/${REGION:?}/usages?api-version=2025-04-01"
az rest --method get --url "https://management.azure.com/subscriptions/${SUBSCRIPTION_ID:?}/providers/Microsoft.MachineLearningServices/locations/${REGION:?}/vmSizes?api-version=2025-04-01"
az policy assignment list --subscription "${SUBSCRIPTION_ID:?}" --disable-scope-strict-match --query "[].{id:id, name:displayName, scope:scope, definition:policyDefinitionId, enforcement:enforcementMode, parameters:parameters, overrides:overrides, selectors:resourceSelectors, notScopes:notScopes}"
az policy exemption list --subscription "${SUBSCRIPTION_ID:?}" --disable-scope-strict-match --query "[].{id:id, assignment:policyAssignmentId, policies:policyDefinitionReferenceIds, category:exemptionCategory, expires:expiresOn, selectors:resourceSelectors}"
az rest --method get --url "https://management.azure.com${DEFINITION_ID:?}?api-version=2023-04-01" --query "properties.{name:displayName, rule:policyRule, policies:policyDefinitions, parameters:parameters}"
```

| Field | Where it comes from |
|---|---|
| `target` | The line `validate` prints for the region |
| `checked_on` | The date you ran them, such as `2026-03-01` |
| `family_cores_free` | "Standard DSv3 Family Cluster Dedicated vCPUs" in the usages output |
| `regional_cores_free` | "Total Cluster Dedicated Regional vCPUs" in the usages output |
| `hosting_family_cores_free` | "Standard DSv2 Family Cluster Dedicated vCPUs" in the usages output |
| `size_supported` | `Standard_D8s_v3` is listed in the vmSizes output |
| `policy_permitted` | No enforced assignment denies the region, the tags the plan sets, or a resource the plan creates, the resource group included. See below. |

To set `policy_permitted`, read each assignment's definition with the last command, setting `DEFINITION_ID` to
its `definition`. `az rest` has no `--subscription`: it signs in for the subscription in the URL, or for the CLI's
current subscription when the definition sits in a management group. If that lookup fails, run
`az account set --subscription "${SUBSCRIPTION_ID:?}"` and try again. An initiative lists its policies under
`policies`; read each of those too. The effect is often a parameter, so read the assignment's `parameters` as
well, and its `overrides`, which can turn any effect into deny. Look for deny effects on:

- locations. For example, an "Allowed locations" assignment whose list doesn't include `eastus2` blocks East US 2.
  "Allowed locations for resource groups" blocks the group itself the same way.
- tags, such as a required tag the plan doesn't set. The plan sets no tags on the resource group, so a policy that
  requires a tag on resource groups blocks it.
- the resources the plan creates: the resource group itself, the workspace, its storage account, key vault,
  container registry, Application Insights and Log Analytics workspace, and the compute cluster.
- the container registry's admin user, which Azure ML may turn on.

A `policy_permitted` recorded before the resource group was on this list doesn't cover the group; check again.

An assignment applies only when its `scope` is the subscription (`/subscriptions/<the subscription>`) or a
management group above it; `--disable-scope-strict-match` also lists assignments on other resource groups, which
don't touch the new one. One whose `selectors` plainly leave out the region, or every resource the plan creates,
doesn't apply there either. For example, a deny whose location selector is `in` only `westus3` doesn't block East
US 2. Don't count on `notScopes` to leave out the new resource group; treat the assignment as applying. An
assignment with `enforcement` set to `DoNotEnforce` doesn't block. An exemption clears a deny only when all of
these hold:

- its `assignment` is the denying assignment's `id`, exactly;
- its `id` starts with `/subscriptions/<the subscription>/providers/` or names a management group above the
  subscription. `--disable-scope-strict-match` also lists exemptions on other resource groups, which don't cover
  the new one;
- `policies` is empty or names the denying policy inside an initiative;
- `expires` is empty or later than the day #18 creates the workspace;
- `selectors` is empty. Selectors limit an exemption to some locations or resource types, so treat one with
  selectors as not clearing the deny.

For example, an exemption for "Allowed locations" on another team's resource group doesn't let East US 2 through,
and neither does a subscription exemption whose selectors name only `westus3`. `--disable-scope-strict-match`
includes assignments and exemptions inherited from management groups. If you can't tell, leave the region's table
out, so the region stays pending.

Azure ML quota is separate from VM quota, so check the Azure ML usages, not `az vm list-usage`. Quota is a limit,
not a promise: a region can still run out of nodes, so #18 checks again just before it creates anything.

### Applying the files, for #18

After approval, #18 creates the resource group, then applies the rendered files, all with the values from
`target.json`, so everything goes to the subscription that was checked. The resource group must be new: the block
stops, creating nothing, unless `az group exists` works and prints `false`. Right after creating the group, it
stops again unless the group holds no resources (D-82). Each step runs only if the one before it worked. The group
gets no tags. The names go in as `--name=...` so a group name that starts with `-` isn't read as an option.

When the block stops, it says why on stderr, and what this run may have left behind: nothing, the resource group, or
the group with part of the workspace in it (D-108). It then runs `false`, so the block ends with a non-zero status
and a script that reads only the status sees the failure. It uses `false`, not `exit`, so pasting the block doesn't
close your shell, unless you turned on `set -e` in it. When every step works, the block ends with status 0.

The two checks lower the risk of using someone else's group but can't remove it. `az group create` also succeeds
on a group that already exists, so the block can't tell its own new group from an empty one someone else made a
moment earlier. So only one person runs the block for a given name, once, and nobody else provisions that name
meanwhile (D-83). Anyone who can write to the subscription could also add to the group later.

```sh
target_value() { .tools/bin/uv run --no-sync python -I -c 'import json, sys; print(json.load(open(".azureml/rendered/target.json", "rb"))[sys.argv[1]])' "$1"; }
if SUBSCRIPTION_ID="$(target_value subscription_id)" && RESOURCE_GROUP="$(target_value resource_group)" &&
  WORKSPACE_NAME="$(target_value workspace_name)" && LOCATION="$(target_value location)" &&
  GROUP_EXISTS="$(az group exists --name="$RESOURCE_GROUP" --subscription "$SUBSCRIPTION_ID" --output json)" &&
  [ "$GROUP_EXISTS" = false ]; then
  if ! az group create --name="$RESOURCE_GROUP" --subscription "$SUBSCRIPTION_ID" --location "$LOCATION"; then
    echo "stop: az group create failed. The workspace wasn't created. The group may exist anyway, for example if Azure made it before the error; check with az group exists." >&2
    false
  elif ! GROUP_RESOURCES="$(az resource list --resource-group="$RESOURCE_GROUP" --subscription "$SUBSCRIPTION_ID" --query "length(@)" --output tsv)"; then
    echo "stop: az group create worked, but az resource list failed, so the block couldn't check that the group is empty. The workspace wasn't created, and the group may still be there." >&2
    false
  elif [ "$GROUP_RESOURCES" != 0 ]; then
    echo "stop: az resource list didn't show the group empty, so it may hold resources this run didn't create. The workspace wasn't created, and the group may still be there; ask the group's owner." >&2
    false
  else
    if ! az ml workspace create --file .azureml/rendered/workspace.yml --subscription "$SUBSCRIPTION_ID" --resource-group="$RESOURCE_GROUP"; then
      echo "stop: az ml workspace create failed. The group may still be there, with part of the workspace in it." >&2
      false
    elif ! az ml compute create --file .azureml/rendered/compute.yml --subscription "$SUBSCRIPTION_ID" --resource-group="$RESOURCE_GROUP" --workspace-name "$WORKSPACE_NAME"; then
      echo "stop: az ml compute create failed. The group and the workspace may still be there, and the cluster may be too." >&2
      false
    fi
  fi
else
  echo "stop: target.json couldn't be read, or the block couldn't confirm that the resource group doesn't exist yet. Nothing was created." >&2
  false
fi
```

Before that, #18 checks that `workspace.yml`, `compute.yml` and `target.json` show the same fingerprint as the
approved estimate. The fingerprint covers the settings, the private values and the region, and also the files
`render` writes and the meters `estimate` prices. So a different fingerprint means the files and the estimate came
from different plans or different code, for example a new meter added after the estimate. Render and estimate
again.

`workspace.yml` sets `allow_roleassignment_on_rg: true`. It's Azure ML's default, written out so it's approved on
purpose (D-17): the workspace's managed identity gets the Azure AI Administrator role on its own resource group.
That's one reason the resource group holds this workspace only, and why #18 stops if the group already exists
(D-79): the role would reach whatever else is in it. Choose an unused name in the private file. A new name changes
the checks' target and the fingerprint, so run the read-only checks, `validate`, `render`, `estimate` and the
approval again. If the group was left by an earlier attempt that failed, ask its owner before reusing or deleting
it.

### Job identities and storage access, for #18

Today every job runs as the cluster's one identity, and that identity can read and write the whole storage
account. So a training job's code could open `test.csv` or the raw `creditcard.csv`, even though its job file
mounts neither. `validate` prints this open item whenever the settings and the private file load, whatever the
region, and `render` prints it when it writes the files:

```text
open item: every job runs as one identity that can read all of storage, test and the raw file included; no job runs on real data until #18 builds and checks #99's job identities
```

No job runs on real data in Azure, ingest included, until the layout below is built and passes every check in
this section (D-121). The checks' own jobs use synthetic files only (D-125).

**What the owner decided (#99).** The decision is design only. In the owner's words: "Use one Azure ML workspace
with separate job identities and restricted storage permissions. Only preparation reads the raw file. Training and
selection read train and validation, never raw or test. Use a separate evaluation identity for test access.
Restrict writes to required outputs and protect final records per #73. Before training, verify effective
permissions including inherited grants. Review compute, cost and permissions under #18. No provisioning or
spending authorized."

Everything else in this section is a proposal for that review, not an approval (D-122). The owner's review is
pending under #18 (#56 item 11). The number of identities, the layout, the quota, publication's access and the
cost can all change.

**Identities and clusters.** A job can get a token for any identity attached to the cluster it runs on. For
example, a training job on a cluster that also carries the evaluation identity can ask for that identity's token
and read `test` with it. So each identity gets its own cluster. When storage takes identities only, Azure ML
needs a user-assigned identity on the cluster for MLflow and model registration. So each cluster carries exactly
one identity: its own kind's user-assigned identity, and no system-assigned one. A job file can also name an
identity. For example, `identity: {type: user_identity}` runs the job as the person who submitted it, and that
person can read everything. So no job file or step names an identity, and each job runs as its cluster's.

| Identity | Jobs | Cluster | Nodes |
|---|---|---|---|
| preparation | ingest, split | a new preparation cluster | 0 to 1 `Standard_D8s_v3` |
| training | the 34 runs and the 4 selection steps | `cpu-d8s-v3`, as today | 0 to 4 `Standard_D8s_v3` |
| evaluation | evaluation, publication | a new evaluation cluster | 0 to 1 `Standard_D8s_v3` |

All three use the one size Decision #9 approves. One node is enough for preparation and evaluation, because their
jobs run one at a time, on one node each.

**Containers and grants.** A storage role on a container reaches every file in it. A role assignment condition
(Azure ABAC) can narrow it to a blob path, such as `LocalUpload/*`. But separate containers keep the checks
simpler, and #73's write-once locks work per container. So the project's folders move into containers grouped by
who reads them. Path conditions stay an option for #18's review, for example to narrow the roles in Azure ML's own
containers. Each container is an Azure ML datastore that uses the job's identity, never a stored credential. The
names are examples.

| Container | Holds | preparation | training | evaluation |
|---|---|---|---|---|
| `fraud-raw` | `ingest/<digest>/`: the checked `creditcard.csv` and its report | Contributor | none | none |
| `fraud-split` | `manifest`, `train` and `validation` of each split | Contributor | Reader | Reader |
| `fraud-test` | `test` of each split | Contributor | none | Reader |
| `fraud-training` | each run's and selection step's outputs, and `frozen/<split ID>/` | none | Contributor | Reader |
| `fraud-records` | `test-claims/`, `evaluation/` and `publication/` | none | none | Contributor |

Contributor is `Storage Blob Data Contributor` and Reader is `Storage Blob Data Reader`, each on that one
container. Today the 34 runs' outputs and the first three selection steps' outputs have no path, so they land in
the default datastore, and the freeze step writes to `frozen/<split ID>/` there. The build gives each of them a
path in `fraud-training`.

**Azure ML's own containers.** The default datastore, `workspaceblobstore`, also holds every job's code, under
`LocalUpload/`. All jobs run the same `src/` from the same commit, so the evaluation job reuses the copy that
training's submission uploaded. So no job identity may write there. If training could, its code could change
`evaluate.py` in that copy, and the evaluation job would then run it as the evaluation identity, with `test` in
reach. MLflow is different: every job logs to it, so every job identity writes to its storage, and every job can
read what is there. So from test, MLflow gets totals only, nothing that shows a test row or one score per row.
Today the evaluation job, or publication when it recovers one, logs the test report and its precision-recall
curve there. The report is totals, such as the confusion matrix. The curve isn't: it has one point for each
distinct test score, so it shows each test row's score and whether it was fraud. So before any job runs on real
data, the full curve goes only to the evaluation's own output in `fraud-records`, and MLflow gets the report only
(D-126). A coarser curve in MLflow needs the owner's review. Any job can also overwrite what is in MLflow, such as
the evaluation run's `test_report.json`, so MLflow's copy is never the record: the copy in `fraud-records` is. #18
finds the exact containers and the smallest roles each identity needs in them with the probes below, and stops if
a job identity needs write access where job code is kept.

**Keys off.** A datastore that holds the account key, a SAS token, or a service principal's secret or certificate
signs in with it instead of the job's identity, so roles would change nothing. So:

- the workspace's `system_datastores_auth_mode` is `identity`, set when it is created or later with
  `az ml workspace update --system-datastores-auth-mode identity`;
- shared key access and anonymous blob access are turned off on the storage account;
- no datastore holds a stored credential of any kind, Azure ML's own datastores included;
- the container registry's admin user is turned off.

**No other roles.** No job identity gets a role on the whole storage account, the workspace, a cluster, the
resource group or anything above it. None may submit jobs, change a cluster or a datastore, grant roles, or push
to the container registry. For example, an identity that could submit a job to the evaluation cluster could read
`test` through that job. And evaluation and publication build from `components/train/environment.yml`, so they run
the same image as training. An identity that could push that image could change the code evaluation runs.

**The driver's sign-in and #75's trigger.** Two principals that aren't job identities reach storage too. Whoever
runs the driver reads the stored CSV in `fraud-raw` to check it, downloads the evaluation output from
`fraud-records`, and submits jobs to every cluster. The driver also uploads the model's files from a local folder
to register it, and with shared key access off, Microsoft Learn says that needs the signed-in user's own storage
role. #75's trigger submits evaluation jobs, so it reaches whatever the evaluation identity reaches. Checks 3 and 4
cover both.

**Publication's exception.** Publication runs as the evaluation identity. So it could read `test` and write claims,
even though its job file doesn't mount `test` and mounts the claims folder read-only. The other choices are worse
or cost more: the training identity can't read the claims, the preparation identity reads the raw file, and a
fourth identity needs a fourth cluster. #18's review accepts this or asks for a fourth identity.

**Training can rewrite `frozen/`.** The training identity is Contributor on all of `fraud-training`. So any run or
selection step could overwrite another run's outputs, or `frozen/<split ID>/` after the freeze. For example, a
later run's code could replace the frozen winner's files, and evaluation would then test files the selection never
picked. Check 4 still passes, because the table allows it. #18's review accepts this, or asks #73 to protect
`frozen/` once the freeze writes it.

**Where test data lives.** The split's `test.csv` lives in `fraud-test` only. The raw `creditcard.csv` holds the
same rows, so it lives in `fraud-raw`, which only preparation reads. The staged route's upload is a raw copy too,
so it goes to `fraud-raw` as well, never to `workspaceblobstore`, which job identities may read (see
[The two routes](#the-two-routes)). The replay plan the evaluation job writes holds the features of held-out rows,
so it lives in `fraud-records` only: in the claims folder, and in the evaluation and publication outputs. The test
report and the full curve stay there too. The registered model holds only the winner's run files and
`frozen.json`, so no test report and no test row.

**#73's part.** #73 protects final records with a write-once policy that lasts 30 days. Keeping final records in
their own container lets it lock them without locking training's working files. #73 also covers three things this
layout leaves open:

- The evaluation job creates the claim with an exclusive create on a mounted folder, not in the storage service
  itself. #73 makes it a create-if-absent in storage.
- The registered model is a new copy that the driver uploads to Azure ML's own storage, so a lock on
  `fraud-records` doesn't cover it. #73 names where those files live and protects them there.
- A storage account can't be deleted while a write-once policy still holds a file in it, nor while any container
  in it has a locked policy, even an expired one. So deleting the workspace after the demo waits up to 30 days
  after the last write. Then it deletes every file in the locked container, then the container itself through
  Azure Resource Manager (`az storage container-rm delete`), and only then the account. #54 decides the same for
  the raw file.

**The checks before any job runs on real data.** After the layout is built, and before any job runs on real data,
#18 checks all of these. The checks' own jobs use synthetic files only (D-125). #18 records pass or fail only,
never an ID.

1. Settings: shared key access and anonymous blob access are off on the storage account, the workspace's
   `system_datastores_auth_mode` is `identity`, the container registry's admin user is off, and
   `az ml datastore list` shows every datastore with no stored credential: no key, no SAS token, and no service
   principal secret or certificate.
2. Clusters: `az ml compute show` shows each cluster with exactly one identity, its own kind's user-assigned one,
   and no system-assigned identity.
3. Roles: for each identity, list every role assignment at the container, the storage account, the workspace, the
   cluster, the resource group, the subscription, the management groups and the root (`/`). Then list them by
   principal too, with `az role assignment list --assignee <principal ID> --all --include-inherited
   --include-groups`, so a role given straight on another resource, such as `AcrPush` on the container registry
   or a Key Vault role, shows as well. Include inherited ones, ones held through a group, and eligible (PIM) ones
   that someone could turn on later. The list must match the approved list exactly. That list is the table above,
   plus the roles Azure ML itself needs, each named and approved in #18's review first: `AcrPull` on the container
   registry, which today's settings already grant, and the smallest roles in Azure ML's own containers that the
   probes find. Do the same for the driver's sign-in and #75's trigger, against the roles #18's review approves
   for them.
4. Probes: one short job on each cluster tries every read and write in the table, both through the datastore's
   `azureml://` path and with its identity's own token. Every one the table allows must work, and every other must
   be refused. For example, training reading `fraud-test`, a Reader writing, any identity writing under
   `LocalUpload/`, any identity pushing to the container registry, and any identity submitting a job must all be
   refused. Each probe also asks for a token as each of the other two identities, and each request must fail. The
   driver's sign-in and #75's trigger are probed the same way, from outside a job, against their approved roles.
5. Job files: each one names its own kind's cluster, and no job file or step names an identity. A training job
   file that names the evaluation cluster, or any job file with an `identity` field, is refused, the way `render`
   refuses one that binds `test` today.
6. One synthetic run of each job path works: its mounts and uploads, MLflow logging, the driver's registration of
   the checked CSV from `fraud-raw`, its model registration, and #75's evaluation trigger once it exists. Today
   ingest fetches the Kaggle file and registration checks the pinned digest, so the build adds a path for
   synthetic files only, with its own split ID, asset name and digest. It never registers `creditcardfraud`
   version 1 or claims the pinned split, and the real checks stay as they are. In the evaluation and publication
   runs, MLflow holds only the approved files and fields, such as the test report's totals, and no curve. The
   full curve is only in `fraud-records`.
7. Stray copies: for each job identity, list every container it can read, `workspaceblobstore` and MLflow's
   artifact store included, with soft-deleted blobs and older versions. Outside `fraud-raw` and `fraud-test`, none
   may hold a raw or test copy: no `creditcard.csv` or `test.csv`, and no CSV, under any name, whose SHA-256 is
   the pinned `KAGGLE_V3_SHA256` or a split manifest's `partitions.test.file_sha256`. For example, a staged upload
   left in `workspaceblobstore` fails this check. #18 runs it again after preparation's jobs on real data and
   before training's, and before any job identity gets a new role (D-127).

If any check fails, no job runs on real data.

**Cost.** This is the proposal's arithmetic for #18's review, not an estimate. `estimate` still prices one
cluster.

- Identities and containers cost nothing. Stored data doesn't grow, but write-once files stay up to 30 days.
- Node-hours barely change: ingest, split, evaluation and publication already run in the 6 overhead hours. Each
  new cluster idles 5 minutes after its jobs, and the probe jobs take a few minutes.
- Quota: each cluster's maximum nodes count, even at zero nodes. So the three clusters need 48
  `standardDSv3Family` cores instead of 32, and 56 regional cores with the endpoint instead of 40.
- Each cluster has its own load balancer, so three instead of one, for 30 days, each with a public IP address
  counted as an allowance, the way [The estimate](#the-estimate) counts one today.

Before the layout is built, #18 checks again that the region offers the size and has the quota free, and runs
`estimate` once it prices three clusters.

**Not built yet.** `azureml/workspace.toml` still has one cluster and the account-wide grant, and every job file
names that one cluster and `workspaceblobstore`. Building the layout changes:

- `azureml/workspace.toml` and its validator, `render` and `estimate`;
- the job graph in `fraud_detection.pipelines.graph` and its isolation check, which also refuses a job file or step
  that names an identity;
- `fraud_detection.reporting`, so the full test curve stays out of MLflow (D-126);
- the driver's registration of `creditcardfraud`, which accepts `workspaceblobstore` paths only. It reads the
  stored CSV with your own sign-in to check it, so whoever runs `prepare` needs read access to `fraud-raw`;
- the staged route: whoever uploads `creditcard.csv` by hand puts it in `fraud-raw`, with a role there that #18's
  review approves, and the ingest job takes `staged_csv` only as an `azureml://` path in `fraud-raw`. Today the
  job graph's ingest always takes the Kaggle route;
- a preparation path for synthetic files only, with its own split ID, asset name and digest, for check 6.

It waits for the owner's review under #18, and it removes the open item.

### Who can call the scoring endpoint, for #28

The endpoint takes Microsoft Entra tokens only: `auth_mode = "aad_token"` in `[hosting]`, and the tool refuses
`key` and `aml_token` (D-47). A key works for anyone who can read it, so it can't be limited to named callers. A
caller signs in, and Azure checks that it holds the score action,
`Microsoft.MachineLearningServices/workspaces/onlineEndpoints/score/action`.

Name the endpoint and its callers in the private file. Each caller is an Entra object ID of a `User` or a
`ServicePrincipal`, at most 20. A `Group` is refused: anyone added to the group later could call the endpoint.
`endpoint_name` goes with the other top-level keys, above every `[table]`:

```toml
endpoint_name = "fraud-score-demo"

[[approved_callers]]
object_id = "<Entra object ID>"
principal_type = "User"
```

`endpoint` then writes three files, readable only by you:

| File | What it holds |
|---|---|
| `endpoint.yml` | The `az ml online-endpoint create --file` spec, with `auth_mode: aad_token`. |
| `scorer_role.json` | A custom role, "Fraud scoring caller", whose only action is the score action. |
| `caller_grants.json` | One grant of that role per approved caller at the endpoint, and the `access_check` #28 must pass first. |

Entra tokens alone don't keep others out. Anyone who holds a broad role at the endpoint or above can also call it.
For example, Contributor on the subscription allows the score action, and User Access Administrator can't call
but can grant itself the role. Someone who can write role definitions can add the score action to a custom role
they already hold. So before #28 grants the role or sends a payment, it lists every role assignment from the
endpoint up through the workspace, resource group, subscription and management groups:

- active, inherited and group assignments, with each group expanded to all its members;
- eligible (PIM) assignments, and eligible group memberships (PIM for Groups), since their holders can turn
  them on later.

For each assignment, #28 reads the role's `Actions` and `NotActions` and checks every action in
`access_check.actions` with `role_allows(actions, not_actions, action)` from
`fraud_detection.workspace.config`. It matches the way Azure does: case doesn't matter, and `*` stands for any
text, `/` included. So `Microsoft.MachineLearningServices/workspaces/*/action` matches the score action. Then
#28 checks `DataActions` and `NotDataActions` the same way. Every holder must be an approved caller, or the owner
accepts it in writing. That includes the workspace's own identity (D-17), which holds Azure AI Administrator on
the resource group. Whoever controls an approved service principal can call as it too: its app owners, the
Application Administrator and Cloud Application Administrator roles, and anyone who can attach a managed identity.

`validate` always prints the open item "endpoint access beyond the approved callers is unchecked until #28
audits it", and the number of approved callers, never their IDs.

### The estimate

`estimate` prints a subtotal for the usage it models: 34 one-hour training runs plus 5 idle minutes after each and
6 hours of overhead, the cluster's load balancer and a public IP address for 30 days, 2 hours of one
`Standard_DS3_v2` endpoint, 10 GB of blob storage, the container registry for 30 days, and 5 GB of data out. The
public IP is an allowance: Learn's cost page names the load balancer but not the IP, so the estimate leans high. It
lists what it leaves out, such as Key Vault operations and log ingestion. It uses public list prices, so an MCAPS
subscription may be billed differently. The output names the region and a fingerprint of the plan, so keep it
private and don't paste it into GitHub.

## Ingest the Kaggle dataset

The data component, `components/data/component.yml` (#19), gets `creditcard.csv` from Kaggle dataset
`mlg-ulb/creditcardfraud`, version 3. It checks the file and writes two outputs:

- `data` holds the checked `creditcard.csv`, only when every check passed;
- `report` holds `report.json` on a pass and on every failed check, so a failed run still says why. A failed
  download, or a staged file the system can't copy (an `OSError`, such as a permission error), is a problem in
  the report like any failed check. The one exception is an unexpected error in the job's own work, such as an
  output or work folder it can't write, a full disk while it writes the outputs, or a bug. Then the job exits 2
  and writes no fresh report. It tries to remove both outputs, but it stops at the first one it can't delete.
  For example, if the data folder is read-only, the old CSV can't be deleted, so the old CSV and the old report
  both stay, and that report may say `"passed": true`. So after exit 2, don't read any `report.json` as this
  run's result. In Azure ML each job starts with empty output folders, so the job itself finds nothing old to
  delete. But #25's pipeline uploads them to a datastore folder named by the file's digest, and that folder may
  still hold a report from an earlier attempt. A CSV appears under its final name only once it is complete, so
  a half-written one is never published.

Nothing here submits a job. #25's workflow runs the component, and nothing runs in Azure before #18 is approved.
CI tests use synthetic files only, and the real data never goes in Git.

The checks:

- The header is exactly the 31 columns `Time`, `V1` to `V28`, `Amount`, `Class`, in that order.
- There are 284,807 rows, and 492 of them are fraud.
- Every feature cell is a finite number, and every label is 0 or 1. For example, `nan`, `inf`, an empty cell or
  a label of `2` fails.
- Duplicate rows are counted, not dropped. Groups of identical rows with different labels are counted too.
- The file's SHA-256 matches the digest pinned in `src/fraud_detection/ingestion/source.py`.

Messages name the row and the column, never the cell's value, for example `row 5, column V3: not a number`. The
report also holds the source, version, license and attribution, the file's SHA-256 and size, the row, fraud and
duplicate counts, and every problem and warning.

### Pin the digest first

`KAGGLE_V3_SHA256` in `source.py` starts as `None`. While it is `None`, a Kaggle run can pass, with a warning that
prints the digest it saw. The staged route and registration are refused. To pin it:

1. On an approved machine, download version 3 yourself and run `sha256sum creditcard.csv`. A digest taken only
   from a job's report or log is not enough, because job outputs sit in storage that any job can write.
2. If a Kaggle-route job already ran, check that its report shows the same digest.
3. Set `KAGGLE_V3_SHA256` to that digest in a reviewed pull request.

### The two routes

- `source=kaggle`, the default, downloads the file anonymously with KaggleHub. No Kaggle credential goes in the
  job's inputs, command or environment variables.
- `source=staged` is the fallback for when Kaggle starts asking for sign-in. Upload the uncompressed
  `creditcard.csv` to #99's `fraud-raw` container and pass its `azureml://` path as the `staged_csv` input. Never
  upload it to the workspace's default datastore, `workspaceblobstore`: job identities may read that one, and the
  file holds every row that later becomes `test.csv`. No job runs on real data, by either route, until #99's layout
  is built and checked; see
  [Job identities and storage access, for #18](#job-identities-and-storage-access-for-18). A zip or gzip file is
  refused, so extract it first.

The component runs `python -m fraud_detection.ingestion`. To see its options:

```sh
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.ingestion --help
```

It exits with 0 when every check passed, 1 when a check failed (the report says which), and 2 for a bad command
line or an unexpected error. Exit 2 writes no fresh report. A passing run prints lines like these:

```text
source: kaggle (mlg-ulb/creditcardfraud/versions/3)
license: Database: Open Database License (ODbL) 1.0, <link>; contents: Database Contents License (DbCL) 1.0, <link>
sha256: <64 hex characters> (<size> bytes)
rows: 284807 of 284807 expected; fraud rows: 492 of 492 expected
duplicate rows: <n>; conflicting label groups: <n> (kept, not dropped)
report: report.json in --report-out
result: passed
```

### Registration, for #25

After the ingest job completes, the workflow driver calls `register_validated_csv` from
`fraud_detection.ingestion.registration`, with the job's report and the URI of its `creditcard.csv`. It doesn't
trust the report alone. It reads the stored CSV again, checks it fully, and requires the pinned digest. Then:

- If `creditcardfraud` version 1 doesn't exist, it's created as a `uri_file` asset. The SHA-256 goes in its
  properties and tags, and the source and license go in its tags.
- If version 1 exists with the same SHA-256, and its stored bytes still hash to it, it's reused.
- Anything else is refused: another checksum, no checksum, a folder, a path outside `workspaceblobstore`, or a
  file that changed in storage. For example, uploading a different file never replaces version 1. A new version
  needs the owner's approval and a reviewed code change.

Only URIs of the form `azureml://datastores/workspaceblobstore/paths/<path>.csv` are accepted. The driver's
token is sent only to the workspace's own storage account.

If an Azure call fails, registration stops with `AzureCallFailed`. Its message names only the step and the type
of Azure's error, for example `reading the stored CSV failed (HttpResponseError)`. Azure's own text often names
the subscription, resource group and workspace, so it's dropped, from a printed traceback too. The driver prints
`error: reading the stored CSV failed (HttpResponseError); details are hidden` and exits 2.

Azure ML can give a job output's URI in a long form that names the workspace, such as
`azureml://subscriptions/<id>/resourcegroups/<group>/workspaces/<name>/datastores/workspaceblobstore/paths/<path>`.
Pass it through `AzureMLDataAssets.short_uri` first. It shortens a URI only when it names the client's own
workspace, and returns any other URI unchanged, so registration refuses it.

### Reading the asset, for #20 and later

A stored file can change after it's registered, so don't read the asset in place. Call
`verified_copy(source, destination)` from `fraud_detection.ingestion.validation`. It copies the file to local
disk while hashing it, and keeps the copy only if the hash matches `KAGGLE_V3_SHA256`. Then read only that copy.
The split component reads it this way, and later steps read the frozen split instead of the asset. See
[Freeze the chronological split](#freeze-the-chronological-split).

It checks against the digest pinned in code, never the SHA-256 in the asset's properties. Whoever creates a
version sets those properties. For example, someone who uploads their own file and creates `creditcardfraud`
version 1 before the driver does can put their file's hash there, so a check against it would pass. While no
digest is pinned, `verified_copy` refuses.

### Dataset license

The dataset is by Worldline and the Machine Learning Group of Université Libre de Bruxelles (ULB). The database is
under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/), and its contents
under the [Database Contents License (DbCL) 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). Cite the papers
listed on the [Kaggle page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

## Freeze the chronological split

The split component, `components/split/component.yml` (#20), cuts the registered `creditcard.csv` by `Time` into
train, validation and test, about 60/20/20 by rows. It writes four outputs:

- `train`, `validation` and `test` hold `train.csv`, `validation.csv` and `test.csv`, only when the split is
  frozen;
- `manifest` holds `manifest.json` after every run that exits with 0 or 1, so a paused or failed run still says
  why.

Nothing here submits a job. #25's workflow runs the component. CI tests use synthetic files only.

How it cuts:

- It copies the input to local disk with `verified_copy`, checks the copy against `KAGGLE_V3_SHA256`, and runs
  the ingest checks on it again. Only that copy is split.
- All rows with the same `Time` go to one partition. For example, if three transactions share `Time` 406, all
  three are in train, or all three in validation.
- Both cuts are chosen together, so the worst share is as near its target as the `Time` groups allow. A tie goes
  to the earlier cuts. For example, `Time` groups of 594, 14, 198 and 194 rows split 60.8/19.8/19.4, not
  59.4/21.2/19.4.
- Each partition file starts with a `row_id` column, the row's 0-based position in the source file, followed by
  the 31 source columns with their text unchanged.
- Duplicate rows are kept and counted. Identical inputs with different labels are kept too, counted for each
  partition, and listed as warnings. The manifest names their row IDs for train and validation, never for test.
- Rows with the same V1 to V28 and `Amount` at different `Time` values are kept and only counted, whatever their
  labels (#62). The `raw_amount` and `log_amount` feature sets use no `Time` at all, so for them such rows are the
  same input. For example, if row 1,204 in train and row 281,377 in test differ only in `Time`, the split still
  freezes, and the manifest counts one such group across partitions and adds a warning. These counts never pause
  or fail the split, and never name a row.

The split pauses for review when any of these is true. Its status is then `needs_review`, it exits with 1, and no
partition is published:

- a partition is more than 1 point from its target share, for example train at 61.1%;
- train has no fraud rows;
- validation or test has fewer than 50 fraud rows;
- a partition has no legitimate rows.

It fails, with status `failed` and exit code 1, when:

- the input doesn't match the pinned digest, or fails an ingest check;
- there are fewer than three distinct `Time` values;
- a split ID is pinned and this split has another one.

Output folders that are the same, nested, or that hold `--data` or the link it names exit with 2 before anything
is touched. Any other unexpected error also exits with 2. It removes every output it can, the old manifest
first, so an old manifest never outlives the run.

`manifest.json` holds:

- `status`, with the `review`, `warnings` and `problems` lists;
- `source`: the asset name and version, and the source file's SHA-256, size and counts;
- `cuts`: the first `Time` of validation and the first `Time` of test;
- `partitions`: for each partition, its rows, fraud and legitimate rows, prevalence, share, first and last
  `Time`, duplicate and conflicting-label counts, `same_inputs_other_time_groups` (groups with the same V1 to V28
  and `Amount` at more than one `Time`), `records_sha256` over its row IDs and labels, and its file's SHA-256 and
  size;
- `cross_partition`: `Time` values, duplicates and conflicting inputs found in two partitions, which are all 0,
  and `same_inputs_other_time_groups`: groups with the same V1 to V28 and `Amount` found in two or more
  partitions, at different times. That last count is only reported, and a non-zero value adds a warning;
- `split_id`: the SHA-256 of the rest of the manifest.

Two runs on the same file write the same bytes, so they give the same `split_id`. To see the command's options:

```sh
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.splitting --help
```

A frozen run prints lines like these:

```text
source: sha256 <64 hex characters> (<size> bytes)
rows: 284807; fraud rows: 492; duplicate rows: <n>; conflicting label groups: <n> (kept, not dropped)
cuts: validation from Time <t>, test from Time <t>
train: <n> rows (<p>%), <n> fraud (<p>%), Time <t> to <t>
validation: <n> rows (<p>%), <n> fraud (<p>%), Time <t> to <t>
test: <n> rows (<p>%), <n> fraud (<p>%), Time <t> to <t>
split: <64 hex characters>
manifest: manifest.json in --manifest-out
result: frozen
```

### Pin the split ID second

`FROZEN_SPLIT_ID` in `src/fraud_detection/splitting/split.py` starts as `None`. While it's `None`, `load_manifest`
refuses every split, so no model trains on a split nobody has checked. Pin it after `KAGGLE_V3_SHA256`:

1. On an approved machine, run the split on the verified file, and check that the result is `frozen`.
2. Check the counts, cuts and prevalence in `manifest.json`.
3. Set `FROZEN_SPLIT_ID` to the printed `split:` value in a reviewed pull request.

After that, a split run with any other ID fails and publishes no partition. The ID hashes every key of
`manifest.json` but `split_id`, including the `method` text and the wording of warnings, so it depends on this
code as well as on the file. A change to what the manifest holds, such as a new count, gives a new ID, which
must be pinned again.

The steps above assume `FROZEN_SPLIT_ID` is still `None`. While an old ID is pinned, they don't work: a split
that would freeze under a new ID is marked `failed` instead, and no partition is published. The command prints
`result: failed`, and its `split:` line is the ID of that failed manifest, so don't pin it. The new ID appears
only inside the error line, `split: this split's ID <new> is not the pinned FROZEN_SPLIT_ID <old>`. To re-pin:

1. In a local checkout of the code that gives the new ID, set `FROZEN_SPLIT_ID` back to `None` for this run
   only. Leave `KAGGLE_V3_SHA256` pinned.
2. On an approved machine, run the split on the verified file into fresh output folders, and check that the
   result is `frozen`. A run first removes the outputs in the folders it's given, so fresh folders keep the old
   split as it was. For example, in a new folder under `outputs/`, which Git ignores:

   ```sh
   mkdir -p outputs && OUT=$(mktemp -d outputs/repin-XXXXXX)
   PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.splitting \
     --data creditcard.csv --train-out "$OUT/train" --validation-out "$OUT/validation" \
     --test-out "$OUT/test" --manifest-out "$OUT/manifest"
   ```

3. Check the counts, cuts and prevalence in `$OUT/manifest/manifest.json`.
4. Check that the reader takes the new split under its ID. This prints the ID back, or stops with
   `SplitRefused` and the reason:

   ```sh
   SPLIT_ID=<the printed split: value>
   PYTHONPATH=src .tools/bin/uv run --no-sync python -c 'import sys
   from fraud_detection.splitting.partitions import load_manifest
   print(load_manifest(sys.argv[1], split_id=sys.argv[2]).split_id)' "$OUT/manifest" "$SPLIT_ID"
   ```

5. Set `FROZEN_SPLIT_ID` to that value in a reviewed pull request. Put it in the same pull request as the code
   change if you can: until the new ID is pinned, every split run fails, and the changed reader may refuse the
   old split too.

If the change adds a `cross_partition` count, add it in the same change to one of two lists in
`src/fraud_detection/splitting/split.py`: `CROSS_PARTITION_CHECKS` when the split must fail unless it's 0, or
`CROSS_PARTITION_REPORTS` when it's only reported. The split fails on any non-zero count that isn't in
`CROSS_PARTITION_REPORTS`, and `load_manifest` accepts exactly the counts in the two lists. So a count left out of
both stops a re-pinned split from loading: step 4 stops with
`cross_partition must hold its four counts, its three checked counts 0`.

### Reading the split, for training and evaluation

Read the split through `fraud_detection.splitting.partitions`, never by opening its files directly:

- `load_manifest(folder)` trusts `manifest.json` only if its recomputed ID is `FROZEN_SPLIT_ID`. It then checks
  the split's guardrails again, so a manifest with the right ID is still refused if its `method` is not the one
  this code writes, it lists review reasons or problems, a `cross_partition` count is missing, a checked one is
  not 0, a partition's counts don't add up, a share is more than 1 point from its target, train has no fraud,
  validation or test has fewer than 50 fraud rows, or a partition has no legitimate rows. For example, a split
  frozen by code that needed only 1 fraud row is refused under its own ID for its `method`. Set the method back
  to 50 and load it under the new ID that gives, and it is refused for its 2 fraud rows in validation. Warnings
  are allowed. This catches a split made under other rules or by other code, not a forged one, so callers still
  pass the pinned ID. Every partition file is then checked against the SHA-256 and size in that manifest before
  any row is returned.
- `read_training_partitions(manifest, train_folder=..., validation_folder=...)` returns train and validation as
  read-only arrays: row IDs, the 30 features in `FEATURE_COLUMNS` order, and labels. It refuses a folder that
  holds `test.csv`, and folders that are the same or nested. `validation.rows_record()` is the `PartitionRows`
  record that `selection.score_validation` takes.
- `evaluate_held_out_test(manifest, test_folder, ranking=..., scorer=...)` is the only function that reads
  `test.csv`. It first checks that the ranking's validation record, its row IDs and labels, is this split's, and
  that the scorer has the model version and score kind of the winner's median checkpoint. Only then does it open
  `test.csv`, and it scores it once through `selection.evaluate_winner_on_test`. It can't check which features
  the ranking was scored on, or which checkpoint the scorer really loaded. For example, a scorer named
  `mlp-seed-1` that loads another file still passes, so the job must build it from the winner's checkpoint.
- `replay_sample(evaluation, size=...)` in `fraud_detection.splitting.replay` picks test rows to replay against
  the deployed endpoint: half fraud where there are enough, and the same rows for every model of the split. A
  sample holds no labels, so its `payloads()` never send `Class`. `replay_labels(evaluation, sample)` gives the
  labels, for checking the replies offline.

These functions stop mistakes, not people: any job that can read the test folder can read `test.csv`. So, for
#25, which folders each job mounts is what keeps honest jobs away from `test`:

- Training and selection jobs mount `train`, `validation` and `manifest` only, never `test`, and never the
  `creditcardfraud` asset.
- Only the final evaluation job mounts `test`.
- Files must appear as regular files. `load_manifest` and the partition readers refuse a symlink, a FIFO or a
  folder in place of `manifest.json` or a partition file. `--data` may be a link, because its copy must match
  the pinned digest whatever it points at.

Mounts too stop mistakes, not reads or writes. Today every job runs as the cluster's one managed identity, which
has `Storage Blob Data Contributor` on the whole workspace storage account (`azureml/workspace.toml`), and job
outputs land in that account. So a training job's own code can read the `test` output or the raw
`creditcardfraud` asset without mounting either, and can overwrite or delete other jobs' outputs, such as the
`test-claims` ledger. #99 decided who may read what: one workspace, separate job identities, and restricted
storage permissions. Only preparation reads the raw file, training and selection read `train` and `validation` but
never the raw file or `test`, and a separate evaluation identity reads `test`. The proposed layout is in
[Job identities and storage access, for #18](#job-identities-and-storage-access-for-18). Protecting final records
from writes is #73's. No job runs on real data in Azure until #99's layout is built and checked.

## Build the feature sets

`fraud_detection.features` turns the 30 raw columns into one of three feature sets (decision #7). Every set
starts with `V1` to `V28`. None holds `Class`, a row or transaction ID, or raw `Time`.

| Feature set | Columns after `V1` to `V28` | Size |
|---|---|---|
| `raw_amount` | `Amount` | 29 |
| `log_amount` | `log1p_Amount`, the natural log of 1 + `Amount`, so an amount of 0 gives 0 | 29 |
| `log_amount_daily_cycle` | `log1p_Amount`, `Time_day_sin`, `Time_day_cos` | 31 |

The daily cycle places `Time` on a 24-hour clock: `Time_day_sin` is sin(2π × `Time` / 86400) and
`Time_day_cos` the cosine. For example, `Time` 0, 86400 and 172800 give the same pair, (0, 1), and `Time` 43200
gives (0, −1). `Time` counts seconds from the dataset's first transaction, so the cycle starts there, not at
midnight. It doesn't know the weekday or the time zone.

Each output column is standardized with the mean and population standard deviation of the train partition only,
fraud and legitimate rows together. Validation, test and endpoint payloads all use those train numbers, so
nothing learns from rows the model is judged on. `fit_feature_transform` refuses validation, test and plain
arrays, and a column that is constant on train. Only the split reader (`read_training_partitions` and
`evaluate_held_out_test`) makes a partition, so validation rows relabelled as train, for example with
`dataclasses.replace(validation, role="train")`, and partitions built by hand are refused too.

A training run uses it like this:

```python
from fraud_detection.features import fit_feature_transform, save_transform
from fraud_detection.models import build_model
from fraud_detection.training import TrainingConfig, train_model

transform = fit_feature_transform("log_amount", training.train)
save_transform(transform, model_folder)
model = build_model("mlp", transform.n_features, dropout=0.1, seed=0)
train_model(
    model,
    TrainingConfig(seed=0),
    transform.apply(training.train.features),
    training.train.labels,
    transform.apply(training.validation.features),
    training.validation.labels,
)
```

`save_transform` writes `feature_transform.json`, which holds the feature set, its columns, the means and
scales, the train range, and the split ID and row count of the train rows it was fitted on. Two fits on the same
rows write the same bytes, whatever the memory layout of the rows' array (C or Fortran order). `.gitignore` keeps
the file out of Git, because its numbers come from the data.

The train range is the largest train `Amount`, and for each of `V1` to `V28` the largest distance of a train
value from the train mean (D-123). `transform.outside_train_range(raw)` gives, for each raw row, the index in
`RAW_COLUMNS` of the first value outside, `Amount` first and then `V1` to `V28`, or -1 when the row is inside.
For example, if the largest train `Amount` is 25,000, an `Amount` of 50,000 is inside and 50,000.01 is outside.
If `V1`'s train mean is 0 and its train values reach 40 from it, a `V1` between -200 and 200 is inside. `Time`
has no bound. The file's format is 2; a format 1 file, saved before the train range existed, is refused, so fit
the transform again.

Its `transform_id` is a SHA-256 of all the other fields, written as compact JSON with sorted keys. It names the
transform and catches accidental damage. It doesn't prove who made the file: anyone who edits the file can
recompute it. So `load_transform(folder, expected_id=...)` needs the ID from somewhere you trust, for example the
registered model version (#26). It refuses a file whose ID isn't that one, and a file that isn't small, plain
JSON of finite numbers.

A scorer gets the 30 raw columns, `Time` first, and applies the transform itself. The scoring contract does the
same: it passes the one payment to `transform.apply_payloads`. One payload gets exactly the features its row got
in a batch, bit for bit. A negative `Time` or `Amount`, a missing or extra field, and a result too large for
float32 are refused. No error repeats a value the caller sent. A missing, extra or non-number field gives only the
payload's position, for example `payload 3`. A negative or non-finite value gives only its raw column, for
example `raw column Amount`. A result too large for float32 gives neither.

## Train, tune and test in Azure ML

`python -m fraud_detection.pipelines` (#25) turns the plan into Azure ML jobs and runs them in three steps:
prepare the data, train and choose a model, then test it once. If the test stores its result and then fails, a
fourth step publishes that result without reading the test rows again (#78). Nothing runs in Azure until #18 is
approved. #26 does the first real run. CI runs the same jobs on this machine, on synthetic data, and never calls
Azure.

### Before you start

- The workspace and the CPU cluster exist (#18), `.azureml/private.toml` names them, and you have signed in with
  `az login`.
- #99's job identities and storage layout are built and pass every check in
  [Job identities and storage access, for #18](#job-identities-and-storage-access-for-18). Until then, no job runs
  on real data (D-121), and `validate` prints an open item that says so.
- `KAGGLE_V3_SHA256` and `FROZEN_SPLIT_ID` are both pinned. See [Pin the digest first](#pin-the-digest-first)
  and [Pin the split ID second](#pin-the-split-id-second). Until then, every command refuses.
- `src/` and `components/` are committed. The jobs upload those folders from your checkout and record the commit,
  so the driver refuses to start while they have changes. Other files, such as this README, don't matter.
- `src/` holds no files that Git ignores, other than `__pycache__` folders. They aren't changes, but the upload
  could still take them, so the driver refuses those too. For example, `src/out/creditcard.csv` or
  `src/.kaggle.json.swp`, a Vim swap file holding a copy of your Kaggle token. A link in a `__pycache__` folder
  is refused too, because the SDK an `az ml` extension holds may follow it and upload what it leads to, even
  outside `src/` (D-107). So is a file there whose path holds a line break (see the next item). Run
  `git status --ignored src` to list them, then move them out of `src/`.
- Upload `src/` only with the commands that run the driver's Git check: the `run` commands below, and, for the
  online deployment, `python -m fraud_detection.workspace deployment` joined by `&&` to
  `az ml online-deployment create`, as in [Create it, for #28](#create-it-for-28). Both check right before the
  upload. Never upload `src/` another way, for example with
  `az ml job create --file .azureml/rendered/pipelines/training.yml` or `az ml component create`. Only the check
  keeps out two kinds of file that `src/.amlignore` misses, because the Azure ML SDK, which `az ml` uses too,
  matches its rules differently from Git:
  - It matches case-sensitively. `*.csv` doesn't leave out `src/out/CREDITCARD.CSV`, and `kaggle.json` doesn't
    leave out `src/KAGGLE.JSON` (#82). A checkout that ignores case, the default on macOS and Windows, ignores
    these files, so `git status` doesn't show them. The driver refuses them on any checkout.
  - None of its rules matches a file below a folder whose name holds a line break. For example,
    `src/odd<line break>dir/.env` goes up, and so does a `__pycache__` folder in it (#85). An SDK that checks each
    file rather than skipping a left-out folder, such as the 1.35.2 an `az ml` extension may hold, also takes
    `src/__pycache__/odd<line break>dir/x.csv`.

  The rules stay as they are (D-105): rules such as `*.[Cc][Ss][Vv]` would be hard to read and to keep in step
  with `.gitignore`, and reaching below a line break would take one rule for each folder depth.
- `src/.amlignore` also leaves local secrets, data and models out of the upload, at any depth, as a backstop. The
  Azure ML SDK reads only that file, not the repository's `.gitignore`. When you add a rule to `.gitignore` that
  applies at any depth, such as `*.parquet` or `**/secrets/token.json`, copy it to `src/.amlignore` too. A rule
  there may use only letters, digits, `_ . - /`, a `*` on its own or a `**` that is a whole part of the path, and
  `[ ]` sets of letters and digits, so the SDK and Git match it alike, apart from the two cases above; in
  particular, never start one with `!`. `tests/test_repository_hygiene.py` checks both.
- The checkout stays at that commit until the command ends. Each job uploads the checkout when it is submitted,
  and `run train` submits the test only after training, hours later. So the driver checks again before each
  submission. If you checked out another branch meanwhile, it submits nothing and asks you to check the commit
  out again. Use a second worktree to look at other branches while a command runs.

### The commands

`render` writes the five job files and submits nothing. It needs no Azure packages:

```sh
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.pipelines render
```

The `run` commands talk to the workspace, so they add the Azure ML packages:

```sh
AZURE="--with azure-ai-ml==1.36.0 --with azure-identity==1.27.1"
PYTHONPATH=src .tools/bin/uv run --no-sync $AZURE python -m fraud_detection.pipelines run prepare
PYTHONPATH=src .tools/bin/uv run --no-sync $AZURE python -m fraud_detection.pipelines run train
```

| Command | What it does |
|---|---|
| `render` | Writes `ingest.yml`, `split.yml`, `training.yml`, `evaluation.yml` and `publication.yml` to `.azureml/rendered/pipelines/`, and prints each job's name. |
| `run prepare` | Runs the ingest job, registers its checked file as `creditcardfraud` version 1, then runs the split job. |
| `run train` | Checks the live cluster against `azureml/workspace.toml`, runs the training job, then does `run evaluate`. |
| `run evaluate` | Runs the one test of the chosen model, then registers it as model `fraud-detection`. |
| `run publish [--attempt N]` | Only after the test job failed or was cancelled: publishes the result it stored, without reading the test rows, then registers the model the same way. See [When the test fails](#when-the-test-fails). |

Each `run` command writes the job files again first, so you never submit stale ones. Each one takes `--settings`
and `--private` if your files aren't in the usual places, and only `run publish` takes `--attempt`. `--help`
lists every option.

### Job names, and running a command again

Every job has a fixed name made from the pins. For example, if the data digest starts `3f2a91c07b4e` and the split
ID starts `9c1e5d27a8b0`:

| Job | Name |
|---|---|
| ingest | `fraud-ingest-3f2a91c07b4e` |
| split | `fraud-split-9c1e5d27a8b0` |
| training | `fraud-train-9c1e5d27a8b0` |
| evaluation | `fraud-test-9c1e5d27a8b0` |
| publication | `fraud-publish-9c1e5d27a8b0-1`, then `-2`, `-3` and so on for each later attempt |

So running a command again never starts a second copy. The driver looks the job up by its name first:

- If the job doesn't exist yet, it submits it.
- If it's still running, it waits for it.
- If it completed, it goes on to the next step.
- If it failed or was cancelled, it stops and doesn't submit it again. Ask the owner. A failed or cancelled test
  is the one exception: see [When the test fails](#when-the-test-fails).

For example, if your laptop sleeps during `run train`, run it again. It prints
`fraud-train-9c1e5d27a8b0: already submitted, so it is not submitted again` and carries on waiting. The driver
checks once a minute and prints only job names, step names and statuses, never logs, links or resource IDs. It
also hides the Azure SDK's own log lines and notices while it runs, because some of them hold links.

If the training job was submitted from another commit, the driver names that commit and asks you to check it out,
because one split gets one training job. The ingest and split jobs give the same result from any commit, so a
finished one is reused.

### The training job

`fraud-train-…` is one pipeline of 38 steps: the 34 planned runs, and 4 selection steps that read their results.

| Stage | Runs | Then |
|---|---|---|
| screen | 12: the MLP on each of the 3 feature sets with each of the 4 imbalance options | `select_setup` picks the feature set and imbalance option. |
| compare | 4: the residual MLP, the Transformer, the autoencoder and the encoder classifier | `select_finalists` picks the 2 best approaches. |
| search | 12: 6 learning rate and dropout trials for each finalist | `select_configs` picks each finalist's best trial. |
| repeat | 6: each best trial again with seeds 1, 2 and 3 | `select_freeze` freezes the winner and its threshold. |

Each stage waits for the selection step before it. Every encoder classifier starts from the compare stage's
autoencoder. Each run logs its settings and scores to MLflow under its run ID, for example
`screen-raw_amount-weighted`. The model files stay in the job's output folder.

Every job, step and MLflow run is tagged with what it was built from: `code_commit`, `environment_sha256`,
`data_sha256` and `split_id`. So an MLflow run such as `screen-raw_amount-weighted` names its commit and split,
even when you find it on its own. A run's own code can't change those tags; a run that tries fails.

### The limits

These limits come from decision #9. The driver and the job files enforce them; nothing raises them automatically.

| Limit | Value |
|---|---|
| Runs | 34 in all, fixed in `fraud_detection.pipelines.plan`. Settings that ask for more are refused. |
| Runs at once | At most 4, because the cluster has at most 4 nodes. The driver checks the live cluster's size, node counts and idle time against `azureml/workspace.toml` before training. |
| Time per job | 60 minutes. Training stops 10 minutes early, so the run can still save and log. |
| Epochs | At most 50, and a run stops after 5 epochs without a better validation score. A classifier's run also stops when its training loss, weights or validation scores stop being finite, keeps its best earlier epoch and records `diverged` in its `run.json`; with no earlier epoch, its job fails. |
| Machine | One `Standard_D8s_v3` CPU node per job. |

When the 34 runs are used, the training job is done. If it fails, the driver stops with `limits are exhausted;
ask the owner (decision #9)`, and lists the steps that didn't complete, for example `select_setup: Failed`.

### What each job can read

| Job | Reads | Writes |
|---|---|---|
| training | `manifest`, `train` and `validation` of the pinned split | the frozen winner |
| evaluation | the frozen winner, the split, and `test` (read-only) | a claim, the test report, the model bundle |
| publication | the frozen winner, the split without `test`, and the claims folder (read-only) | the test report, the model bundle |

The training job never gets `test` or the raw `creditcardfraud` file. The publication job never gets `test`
either, and it mounts the claims folder read-only, so it reads the stored result but never writes a claim. `render`
checks every job file before it writes it, and refuses one that binds anything else. For example, a training file
that names the test folder is never written, and neither is a publication file that names it.

These are the folders each job mounts. Which storage each job's identity can reach is #99's; see
[Job identities and storage access, for #18](#job-identities-and-storage-access-for-18).

### Testing once

The evaluation job writes a claim to `test-claims/<split ID>/` before it opens `test.csv`. If the job is retried:

- and the first try finished testing, the retry reuses the stored result and never opens `test.csv` again. It
  prints `tested: model …, from the stored result; test was not read again`.
- and the first try stopped part way, the retry refuses, because the test rows may have been read. Ask the owner.

`evaluation.json`, the record beside the bundle, names the MLflow run that holds the finished test report in
`mlflow_run_id`, for example `3b9f0c1d2e4a4f6b8c7d9e0a1b2c3d4e`. It is written last, only after that run ended
`FINISHED`, so it never names a run that failed part way. It isn't a tag on the registered model.

### When the test fails

The test job runs once, ever. If it fails or is cancelled, `run evaluate` doesn't submit it again, because the
test rows may have been read:

```text
fraud-test-9c1e5d27a8b0 ended Failed: the test rows may have been read, so it is never run again; run publish, which publishes its result if it stored one
```

If the test job ended some other way, for example `NotResponding`, the message ends `ask the owner` instead.

Often the test itself finished and stored its result, and only a later step failed. For example, MLflow was
unavailable for a minute while the job logged the report. Then run:

```sh
PYTHONPATH=src .tools/bin/uv run --no-sync $AZURE python -m fraud_detection.pipelines run publish
```

It runs the publication job, `fraud-publish-9c1e5d27a8b0-1`. That job has no `test` input. It reads the claim
and the result in `test-claims/<split ID>/`, checks them, and publishes the same report and bundle the test
would have, under a new MLflow run. It prints `published: model …, from the stored result; test was not read`.
Then the driver registers the model, as in [The registered model](#the-registered-model).

Run it from the commit the test ran from. If you check out another one, the driver names the test's commit and
asks you to check it out.

`run publish` submits nothing, and says why, when:

- the test job is still running: wait for it with `run evaluate`;
- the test job completed: `run evaluate` registers its own output;
- the test job ended any other way than `Failed` or `Canceled`: ask the owner.

The publication job refuses, and its log says why, when no job claimed the test partition, or a job claimed it
but wrote no result. In both cases nothing can be published, so the owner decides.

If the publication job fails or is cancelled too, it read no test rows, so it is safe to run again under a new
name. Fix the cause its log names, then run `run publish --attempt 2`, which runs `fraud-publish-9c1e5d27a8b0-2`.
Attempt `N` runs only after attempt `N-1` failed or was cancelled, so no two attempts ever run at once. If an
attempt ends some other way, for example `NotResponding`, the driver doesn't name a next attempt; ask the owner.

A test whose result has no replay plan for the endpoint still publishes its report to MLflow, but the job fails,
its log names the MLflow run, and no model is registered. Publishing it again fails the same way. Ask the owner.

### The registered model

After the test, or after a publication, the driver downloads the evaluation and checks it, then loads the
downloaded bundle as the endpoint will. Then it uploads that checked copy as a new version of model
`fraud-detection`. It never registers the folder in the store, because that folder could change after the check.
The copy holds only the bundle's four files: `model.pt`, `feature_transform.json`, `run.json` and `frozen.json`.
Anything else in the output, such as a `.amlignore` file that would make the upload skip `model.pt`, is left
behind. The version's tags say exactly what it is:

- the commit, environment, data digest and split ID it was built from;
- `run_id` and `model_version` of the winner, for example `repeat-1-seed2` and `repeat-1-seed2-1a8a7239c23b`;
- `model_sha256`, the checkpoint's digest, and `transform_id`, `score_kind` and `threshold`;
- `fingerprint`, which names the frozen winner, and `replay_plan_id`, for checking the endpoint's answers.

To load it, pass in the version's tags: `load_scoring_model(bundle, tags)` from
`fraud_detection.pipelines.evaluate`. It checks every tag against the bundle's files and refuses a bundle that
differs. For example, a bundle whose threshold was edited after the test is refused with
`the bundle differs from its tags: fingerprint, threshold`. It checks the checkpoint's digest before PyTorch loads
the file, so a swapped `model.pt` is refused before any of it is unpickled. The endpoint's entry script does this
when it starts; see [Serve it from Azure ML, for #28](#serve-it-from-azure-ml-for-28).

Running `run evaluate` or `run publish` again reuses that version. A version for the same winner with other tags
is refused.

Listing the versions and creating one are two steps, so two commands at once can each find no version and each
create one. For example, the owner starts `run publish`, then starts it again in a second terminal before the
first one finishes. So after it creates a version, or fails part way through creating one, the driver lists the
versions again. If this winner now has more than one, it stops and names them all, for example:

```text
model fraud-detection version 2: created
error: fraud-detection has more than one version for this winner: 1 and 2; ask the owner which one to keep, archive the others, then run again
```

Every later `run evaluate` and `run publish` stops the same way until the owner chooses, so no command picks a
version for them. The owner keeps one and archives the others. This example archives version 2, with
`SUBSCRIPTION_ID`, `RESOURCE_GROUP` and `WORKSPACE_NAME` set from `target.json` as in
[Applying the files](#applying-the-files-for-18):

```sh
az ml model archive --name fraud-detection --version 2 --subscription "$SUBSCRIPTION_ID" --resource-group="$RESOURCE_GROUP" --workspace-name "$WORKSPACE_NAME"
```

The driver leaves out archived versions when it looks for this winner's, so running the command again reuses the
one that's left. It leaves out a version only once Azure ML lists it as archived. Azure ML can show a new version
in the list of every version before it shows it as active, so if the driver finds one for this winner in that list
but not yet as active or archived, it stops rather than guess:

```text
error: fraud-detection lists version 2 for this winner, but not as active or archived yet; wait a minute, then run again
```

Azure ML numbers versions in order, so the driver also notices a version it can't see yet. Say the other command
got version 1 and this one got version 2, but Azure ML doesn't list version 1 yet. This command can't tell whose
version 1 is, so it stops:

```text
model fraud-detection version 2: created
error: fraud-detection version 2 was created, but version 1 is not listed yet; another command made it, maybe for this winner too, so wait a minute, then run again
```

Running it again stops and names both versions if version 1 is this winner's too, or reuses version 2 if it isn't.
That needs Azure ML to list version 1 by then. If it still doesn't, the command reuses version 2 without checking
version 1.

This check looks only at numbers above the highest one in the first list, so it assumes Azure ML lists versions in
number order. Say another command made version 1 for this winner, then a third command made version 2 for
another winner. If Azure ML lists version 2 but not yet version 1, this command creates version 3 and doesn't
notice version 1. The first later command that sees version 1 stops and names both.

A failed create doesn't say which version number it got, so the driver can't look for a missing number below it.
If listing the versions again shows more than one for this winner, it names them as above. Otherwise it stops,
because Azure ML may have stored a version anyway, or may list another command's version late:

```text
error: registering fraud-detection failed (HttpResponseError), but it may have stored a version anyway, and Azure ML can list a version late, so wait a minute, then run again to check that this winner has one version; details are hidden
```

If listing the versions again fails, after a failed create or a successful one, the driver can't check, so it
stops and says so. For example: `fraud-detection version 2 was created, but listing its versions again failed
(HttpResponseError), so run again to check that this winner has one version`. These messages name only an error's
type, here `HttpResponseError`. As above, the run after any of these stops checks only what Azure ML lists by
then.

### When the ingest job fails

The ingest job uses KaggleHub without a sign-in. If Kaggle starts asking for one, the job fails and its report
says why. The driver stops with `its report says why; a job name is used once, so ask the owner`. The staged
route in [The two routes](#the-two-routes) needs the owner to upload the file, so it isn't automatic.

### The job environment

The train, select and evaluate components share `components/train/environment.yml`. It pins every package to
one version and its SHA-256, and allows wheels only, so a job can't install anything else. Every run records
`environment_sha256`, a digest of the image name and that file, beside the commit. The ingest and split jobs run in
their own environments, `components/data/environment.yml` and `components/split/environment.yml`, so their
`environment_sha256` tag is the digest of their own file. To change a pin, edit
`components/train/requirements.in`, run the command at the top of `environment.yml`, and change both files in one
reviewed pull request. The endpoint has its own file too, `components/serve/environment.yml`, pinned the same way;
see [The serving environment](#the-serving-environment).

## Score a payment

`fraud_detection.scoring` is the contract the scoring endpoint keeps (decision #12). It needs only NumPy and the
standard library. #26 registers the model, and #28 deploys the endpoint, checks it and deletes it.

A request is one JSON object of at most 16 KiB with exactly these fields: `transaction_id`, any nonempty string,
and the 30 raw columns `Time`, `V1` to `V28` and `Amount`, as numbers. For example,
`{"transaction_id": "tx-1001", "Time": 406, "V1": -2.31, …, "V28": 0.03, "Amount": 0}`, with all 28 `V` columns.
`handle_request(model, body)` answers with an HTTP status and JSON text:

| Status | Example answer | Meaning |
|---|---|---|
| 200 | `{"transaction_id": "tx-1001", "model_version": "…", "score": 0.93, "review_flag": true}` | Scored. `review_flag` is true when the score is at or above the frozen threshold. |
| 400 | `{"error": "Amount must be 0 or more"}` | Refused. The reason names a field, never a value. |
| 500 | `{"error": "the payment was not scored"}` | The model failed. The details aren't sent or logged. |

A payment is refused when it holds `Class`, an unknown, missing or repeated field, a value that isn't a finite
number, or a `Time` or `Amount` below 0. It is also refused when it lies outside the train range, because the
model never saw anything like it (D-123, #71, #109):

- `Amount` above 2 times the largest train `Amount`, with the answer
  `Amount is more than 2 times the largest train Amount`;
- any of `V1` to `V28` more than 5 times its largest train distance from the train mean, on either side, for
  example `V3 is more than 5 times its largest train distance from the train mean`.

`Amount` is checked first, then `V1` to `V28`, so a payment with both a huge `Amount` and a huge `V3` names
`Amount`. As a backstop, a payment inside that range is still refused when a standardized feature lands more
than 1000 train standard deviations from the train mean (D-45). Any answer other than 200 means the payment was
not scored, so the caller sends it to review (D-44). A score that isn't a number counts as the largest score, so
it's flagged. A flag only asks for review; nothing here approves or blocks a payment.

A batch is screened row by row (D-124). `model.score_raw(raw)` gives each refused row the largest float64, so
it's flagged, and sends the other rows to the model together. Each gets the score it would get alone, up to the
float rounding a batched model call can change, which the replay plan below allows for. Whether a row is
refused never depends on the batch. `model.refused_rows(raw)` gives each row's reason, or None. One refused row
never stops the rest of the batch; only a table that isn't raw rows, or features too large for float32, refuse
the whole call.

For the final evaluation, call `evaluate_with_reference(manifest, test_folder, ranking=..., model=...)` in
place of `evaluate_held_out_test`. It runs the one held-out test evaluation and records the score it gave each
test row, and which rows it refused. Before it reads `test.csv`, it checks that the model holds the winner's
frozen threshold and a transform fitted on this split. A refused test row counts as flagged, at the same frozen
threshold, and the report counts it apart: `test_report.json` gets a `refusals` section with the rows, how many
were fraud or legitimate and each reason, and MLflow gets `test_refused_rows`, `test_refused_fraud_rows` and
`test_refused_legitimate_rows`. Validation does the same with `validation_`. Nothing is tuned on test: the
bounds come from train only. Then `replay_plan(reference)` picks 100 of the test rows the model scored to send
to the endpoint (D-46); a refused row is never picked:

- both classes, about half fraud;
- 20 near cases: the 10 rows just below the threshold and the 10 just above it, where there are enough. Rows
  within 0.00001 of the threshold are left out unless they're needed, because a tiny change could flip their flag.

It scores each row again, alone, through the same code the endpoint runs, and refuses the plan if any answer
differs. `plan.to_json()` is the text of `replay_plan.json`. `.gitignore` keeps it out of Git, because it holds
test rows. Keep its `plan_id` somewhere you trust, for example with the registered model version (#26).

#28 reads the plan with `check_replay_plan(text, tags)` from `fraud_detection.serving`, passing the registered
version's tags. It reads the plan with `ReplayPlan.from_json(text, expected_id=tags["replay_plan_id"])`, and
refuses a plan made for another split, model version or threshold. #28 sends each case's `body` to the
endpoint, and passes the `(status, text)` answers, in order, to `compare_replay(plan, answers)`. The report
passes only when every answer is 200 with the case's ID, model version and flag, and a score within 0.00001 of
the recorded one. Each answer's flag must also match its own score at the plan's threshold. For example, with
threshold 0.0, a case recorded as score 0.0, flag true fails when the answer is score -0.000005, flag true: the
score is close enough, but it's below the threshold, so a correct endpoint wouldn't flag it. A mismatch names
the case and the field, never what came back. For example,
`case 7 (replay-007): score differs by more than 0.00001` or
`case 0 (replay-000): review_flag does not match the score`.

The endpoint's sign-in and who may call it are set up in the workspace section, under "Who can call the scoring
endpoint, for #28".

### Serve it from Azure ML, for #28

`src/score.py` is the endpoint's entry script. The Azure ML inference server runs it: `init()` once per worker,
then `run()` for each request. The deployment sets `code` to the repository's `src` folder, the same folder the
components upload, and `scoring_script: score.py`, so the script and the `fraud_detection` package go up
together.

The deployment also sets the environment variable `FRAUD_MODEL_TAGS` to the registered version's 12 tags, as one
JSON object of strings, for example `{"model_version": "repeat-1-seed2-1a8a7239c23b", "threshold": "-0.05", …}`.
Azure ML mounts the model at `$AZUREML_MODEL_DIR`, and `init()` loads `$AZUREML_MODEL_DIR/bundle` with
`load_scoring_model` (D-72). It refuses to start, and the server stops before it answers a payment, when:

- a bundle file differs from its tag. For example, a `threshold` tag of `"0.25"` on a bundle frozen at `-0.05`
  gives `the bundle differs from its tags: threshold`;
- `FRAUD_MODEL_TAGS` is missing, isn't JSON, lacks a tag or has an extra one, repeats a tag, holds a value that
  isn't text, or is longer than 8 KiB, or its `replay_plan_id` isn't 64 lowercase hexadecimal characters;
- `$AZUREML_MODEL_DIR` is missing or holds no `bundle` folder.

The reason names the variable or the tags, never a value, because the server writes it to the deployment's log.

`run()` reads at most 16,385 bytes of the request, so a larger one gets the contract's 400 without the script
holding it. (The server itself may read up to 1 MiB of a larger body ahead of the script.) It gives
`handle_request`'s status and JSON as the answer, with `Content-Type: application/json`. A body that ends before
its `Content-Length`, or that the server fails to read, reaches `handle_request` as an `IncompleteBody` (D-77) and
gets the contract's 500 "the payment was not scored", so a payment cut off in transit is never scored (D-76).
For example, a valid payment sent with a `Content-Length` 32 bytes larger than it gets 500, not 200.

On a managed online endpoint, Azure ML turns every answer other than 200 into 424, and puts the script's status
in the `ms-azureml-model-error-statuscode` header (D-74). For example, a payment with `Class` gets 424, with
`ms-azureml-model-error-statuscode: 400`. The owner approved this (D-94, #56 item 8): callers accept the 424,
read the script's status from that header, and send every payment that didn't get 200 to review, as before. #28
checks this on the live endpoint, including whether the JSON reason reaches the caller.

The bundle doesn't name its replay plan, so `init()` only checks that `replay_plan_id` is well formed (D-73). The
owner approved this too (D-94, #56 item 7): the endpoint checks the tags' format when it starts, and #28 calls
`check_replay_plan` with the registered tags before it sends any case, so a wrong plan ID stops the replay.

### The serving environment

The endpoint can't use `components/train/environment.yml`, because `azureml-inference-server-http` 1.6.1 pins
`pydantic~=2.12.0` and the training environment pins 2.14.4. So it has its own file,
`components/serve/environment.yml` (D-97). It holds the inference server, NumPy 2.5.5 and the same CPU PyTorch
2.15.0 wheel as training, plus every package they need. Each one is pinned to one version and its SHA-256, and
only wheels are allowed, as in training. It runs on the jobs' image, `graph.JOB_IMAGE`. A test checks that its
NumPy and PyTorch lines are the same as training's, so the endpoint gives the same scores the test evaluation
recorded. To change a pin, edit `components/serve/requirements.in`, run the command at the top of
`environment.yml`, and change both files in one reviewed pull request.

#81 installed these pins and served a synthetic bundle with them on a local machine. That shows the packages work
together. Building the image in Azure ML and starting the deployment are checked by #28.

### Render the deployment

`deployment` writes `.azureml/rendered/deployment.yml`, the spec for `az ml online-deployment create`. It reads two
Git-ignored files: the private file, which must name the endpoint, and `.azureml/model.json`, the registered
version as `az ml model show` reports it (D-96). Save the model file first. This example saves version 3, with
`SUBSCRIPTION_ID`, `RESOURCE_GROUP` and `WORKSPACE_NAME` set from `target.json` as in
[Applying the files](#applying-the-files-for-18):

```sh
(umask 077; az ml model show --name fraud-detection --version 3 --subscription "$SUBSCRIPTION_ID" --resource-group="$RESOURCE_GROUP" --workspace-name "$WORKSPACE_NAME" --query "{id: id, name: name, version: version, tags: tags}" --output json > .azureml/model.json)
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.workspace deployment
```

For version 3 the deployment is called `fraud-v3`. It runs `src/score.py` on the approved hosting, one
`Standard_DS3_v2`, and sets `FRAUD_MODEL_TAGS` to the version's 12 tags. `deployment` writes nothing and stops
with an `error:` line when:

- the model file isn't Git-ignored, is larger than 64 KiB, repeats a key, or isn't a version of `fraud-detection`
  in the private file's workspace. For example, a file saved from another workspace gives
  `model file: id is not version 3 of fraud-detection in this workspace`;
- its tags would stop `init()`, by the same checks listed above for `FRAUD_MODEL_TAGS`. So a spec that renders is
  one the endpoint can start with, unless a tag differs from the bundle, which only the bundle can tell;
- `src/` or `components/` differ from the last commit, or `src/` holds a file that Git ignores, apart from the
  `__pycache__` files [Before you start](#before-you-start) allows (D-99, D-107). `create` uploads `src/` from your
  checkout, so this keeps uncommitted code and local files such as keys from going up, including the ones
  `src/.amlignore` misses. The commit goes in the deployment's `code_commit` tag;
- `--out` is outside this checkout, or inside a Git repository nested in it (D-100). The spec names `src/` and
  the conda file by paths relative to itself, and Azure ML reads them only inside the spec's own Git repository.

Render right before you create, from the reviewed checkout, and don't change `src/` until `create` ends. The
commands below join each render and its `create` with `&&`, so a refused render never creates from an older
spec left in the folder.

The endpoint reads the bundle's `run.json` with the `src/` it was created from, so that code must know the
record's format. #94 changed it from `fraud-run/1` to `fraud-run/2`. A version published before then stops
`init()` with `the bundle is not a valid frozen winner` when created from a later checkout. Render and create it
from the commit in the version's `code_commit` tag.

### Create it, for #28

Run these steps only after the owner approves hosting in #28: each `create` starts a deployment that Azure bills.

#28 creates the deployment in two steps, with one replica and no traffic until the checks pass (D-98). The
examples use version 3, the variables from above, and `ENDPOINT_NAME` set to the private file's `endpoint_name`.

1. The wrong-tag check, alone. Copy the model file with a wrong threshold, render it into its own folder, and
   create it under a new name for each try, such as `tagcheck-1797541000`. It must fail to start, with the
   refusal in its log. Then delete it:

   ```sh
   PROBE_NAME="tagcheck-$(date +%s)"
   probe_ok=0
   (umask 077; .tools/bin/uv run --no-sync python -I -c 'import json; m = json.load(open(".azureml/model.json")); t = m["tags"]; t["threshold"] = "0.5" if t["threshold"] == "0.25" else "0.25"; json.dump(m, open(".azureml/wrong-tag-model.json", "w"))') &&
     PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.workspace deployment --model .azureml/wrong-tag-model.json --out .azureml/rendered/wrong-tag &&
     { az ml online-deployment create --file .azureml/rendered/wrong-tag/deployment.yml --name "$PROBE_NAME" --subscription "$SUBSCRIPTION_ID" --resource-group="$RESOURCE_GROUP" --workspace-name "$WORKSPACE_NAME" --output none; true; } &&
     test "$(az ml online-deployment show --name "$PROBE_NAME" --endpoint-name "$ENDPOINT_NAME" --subscription "$SUBSCRIPTION_ID" --resource-group="$RESOURCE_GROUP" --workspace-name "$WORKSPACE_NAME" --query provisioning_state --output tsv)" = Failed &&
     az ml online-deployment get-logs --name "$PROBE_NAME" --endpoint-name "$ENDPOINT_NAME" --subscription "$SUBSCRIPTION_ID" --resource-group="$RESOURCE_GROUP" --workspace-name "$WORKSPACE_NAME" --lines 200 | grep -F "the bundle differs from its tags: threshold" &&
     probe_ok=1
   az ml online-deployment delete --name "$PROBE_NAME" --endpoint-name "$ENDPOINT_NAME" --subscription "$SUBSCRIPTION_ID" --resource-group="$RESOURCE_GROUP" --workspace-name "$WORKSPACE_NAME" --yes
   test "$probe_ok" = 1
   ```

   `create` must end with the deployment `Failed`; the `true` lets the check go on, and the first `test` makes
   sure it was this try's deployment that failed. `grep` must print the refusal line, and `delete` must succeed.
   `delete` runs whether the check passed or not, even in a script under `bash -e`, so the probe never stays up,
   and the last line fails unless the check passed. The new name means a retry never reads an older try's log,
   and `delete` can only remove this try's deployment, never `fraud-v3`. If `deployment` refuses, nothing is
   created, so `delete` reports it isn't found: fix what `deployment` names and run the block again. If the first
   `test` or `grep` fails, the last line fails too: stop and find out why before step 2, because a deployment that
   started means the endpoint isn't checking its tags. If `delete` fails, run it again with the same
   `PROBE_NAME`. Go on to step 2 only after `grep` printed the line, `delete` succeeded and the last line passed.
2. The real deployment, still with no traffic. Render it and create it:

   ```sh
   PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.workspace deployment &&
     az ml online-deployment create --file .azureml/rendered/deployment.yml --subscription "$SUBSCRIPTION_ID" --resource-group="$RESOURCE_GROUP" --workspace-name "$WORKSPACE_NAME" --output none
   ```

   Then send it one synthetic payment, with every field 0. The `azureml-model-deployment` header sends it to
   `fraud-v3` even though it has no traffic. The token goes to curl on standard input, so it never appears in a
   command line or the shell history. Never run curl with `-v`, which prints it:

   ```sh
   SCORING_URI="$(az ml online-endpoint show --name "$ENDPOINT_NAME" --subscription "$SUBSCRIPTION_ID" --resource-group="$RESOURCE_GROUP" --workspace-name "$WORKSPACE_NAME" --query scoring_uri --output tsv)"
   .tools/bin/uv run --no-sync python -I -c 'import json; print(json.dumps({"transaction_id": "synthetic-1", "Time": 0, **{f"V{i}": 0 for i in range(1, 29)}, "Amount": 0}))' > .azureml/payment.json
   { printf 'Authorization: Bearer '; az account get-access-token --resource https://ml.azure.com --subscription "$SUBSCRIPTION_ID" --query accessToken --output tsv; } |
     curl -sS -D - -H @- -H "Content-Type: application/json" -H "azureml-model-deployment: fraud-v3" --data-binary @.azureml/payment.json "$SCORING_URI"
   ```

   It must answer 200, with the registered `model_version`. This 200 is also the bundle-location check: `init()`
   refuses to start when `$AZUREML_MODEL_DIR` holds no `bundle` folder, so it shows the model arrived at
   `$AZUREML_MODEL_DIR/bundle`. Record it in #28 as that check. Then send the same payment with `"Class": 0` added.
   It must answer 424 with `ms-azureml-model-error-statuscode: 400`. Note whether the body still holds
   `{"error": "Class is not accepted"}`. In #28, record only the statuses, those header values and the refusal
   lines, never the token, the scoring URI or an ID.
3. Only then give it the traffic, and run the replay:

   ```sh
   az ml online-endpoint update --name "$ENDPOINT_NAME" --traffic "fraud-v3=100" --subscription "$SUBSCRIPTION_ID" --resource-group="$RESOURCE_GROUP" --workspace-name "$WORKSPACE_NAME" --output none
   ```

### Try it on your machine

`pytest tests/test_serving.py` runs `src/score.py` on a synthetic bundle, with the inference server faked. It needs
no server and no network.

To run the real inference server, install `azureml-inference-server-http==1.6.1`, `numpy==2.5.5` and the CPU
build of `torch==2.15.0` in a separate virtual environment. Be careful where it listens: `azmlinfsrv` 1.6.1
listens on every network interface (`0.0.0.0`), even though its start-up message says `127.0.0.1` (#86). So other
machines on your network can send it payments. Serve only a synthetic bundle, never a downloaded registered model,
and keep the port on your own machine.

The server needs a synthetic bundle that `init()` accepts, and no command makes one yet: the tests train for 2
epochs to stay fast, and `init()` refuses their bundle with `the bundle is not a valid frozen winner`, because a
real winner trains for 50. Once you have one, set `MODEL_DIR` to the folder that holds its `bundle/`, and `TAGS`
to its 12 tags as one JSON object. Then start the same app with gunicorn on `127.0.0.1`:

```sh
AZUREML_ENTRY_SCRIPT="$PWD/src/score.py" AZUREML_MODEL_DIR="$MODEL_DIR" FRAUD_MODEL_TAGS="$TAGS" \
  gunicorn -b 127.0.0.1:5001 azureml_inference_server_http.server.entry:app
```

Or run the server in a container that publishes the port to your machine only, with `-p 127.0.0.1:5001:5001`.
Then `POST` a payment to `http://127.0.0.1:5001/score`.

## Tune the loop

The loop's settings are in `instructions/build.md`. Change them between runs and compare the results.

| Part of the loop | What to try |
|---|---|
| Terminal multiplexer | Each worker runs in its own tab. Switch to a tab to watch an agent work, or type into it. |
| `max_active` | The number of workers that run at once. Each worker is a separate CLI process in its own git worktree. |
| Progress reports | Ask the orchestrator for a report, or open its dashboard. Run `/cng-report` in another tab for plain-language reports on a schedule. |
| `worker_model`, `role_model` | Add these settings to choose the model for workers, and the model for reviewers and mergers. Try a fast model for one role and a slower, stronger model for the other. |

## Credits and license

The wayfinder, grilling, domain-modeling, prototype, and research skills come from
[mattpocock/skills](https://github.com/mattpocock/skills). The cng-orchestrate, cng-plan, cng-implement,
cng-review-pr, cng-merge, and cng-report skills come from [macromania/canga-skills](https://github.com/macromania/canga-skills).

This repository is MIT licensed. For details, see [LICENSE](LICENSE).
