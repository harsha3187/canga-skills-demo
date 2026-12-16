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
in `autoencoder.py`.

Four numpy-only modules judge the models:
- `metrics.py` computes average precision, ROC-AUC, the precision-recall curve and Wilson intervals.
- `evaluation.py` picks the review threshold and computes every count and rate at that threshold.
- `selection.py` ranks the seeds and approaches and evaluates the winner once on test.
- `reporting.py` writes the results to MLflow.

The review threshold is the one that catches the most fraud on validation while keeping false alarms at 10 or
fewer per 10,000 transactions. On 2,000 rows that allows 2 false alarms, so a third is too many. When two
thresholds catch the same fraud, the higher one wins, so no false alarm is spent for nothing. Rows that score
the largest float64, such as an autoencoder overflow, are always flagged; if they alone break the target, the
report says the target was missed. The test partition reuses that threshold without changing it. Each `log_*`
function in `reporting.py` takes the tracker as an argument, so the job passes in the `mlflow` module and the
tests pass in a fake. The package doesn't depend on MLflow.

Tests use synthetic rows from `fraud_detection.synthetic.make_transactions`, which have the same columns as the
Kaggle dataset. Git ignores the real dataset, MLflow runs, trained models and Azure or Kaggle credentials, and
`tests/test_repository_hygiene.py` fails if one of them would be committed.

Data, model and credential files are ignored by type at any depth, for example `*.csv`, `*.zip`, `*.pt` and
`config.json`. So are the folders that tools write wherever they run, such as `outputs/`, `artifacts/`,
`checkpoints/` and `mlruns/`. The folders `data/`, `build/` and `dist/` are ignored only at the top of the repo.
So `components/data/component.yml` can be committed, but `components/data/creditcard.csv` can't.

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
  outside the approved limits. For example, a GPU size fails, because a GPU needs separate approval.
- `.azureml/private.toml` is ignored by Git. It names the subscription, resource group and workspace, and holds
  the results of the read-only checks. Start from the template, then replace every `<...>` value:

```sh
mkdir -p .azureml && cp azureml/private.example.toml .azureml/private.toml
```

The project isn't installed as a package, so the commands add `src` to `PYTHONPATH`:

```sh
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.workspace validate
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.workspace render
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.workspace estimate
```

| Command | What it does |
|---|---|
| `validate` | Checks both files and picks the region. Output says private values are set, never what they are. |
| `render` | Writes `workspace.yml`, `compute.yml` and `target.json` to `.azureml/rendered/`, for the chosen region only. |
| `estimate` | Prices the plan with public list prices. `--region westus3 --what-if` prices another region as a what-if. |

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
- Gaps for the endpoint (8 DSv2 cores with Azure ML's upgrade reserve, and 40 regional cores while the cluster is
  full) don't block the choice. They are printed as open items for #28.

### The read-only checks, for #18

Run these for each candidate region and record the results in `[checks.<region>]`. Free cores are the limit
minus the current value in the usages output. Each table also records `target`, which `validate` prints for each
candidate region, such as `checks target for eastus2: 3f2a…`. It changes when the subscription, resource group,
workspace name or committed settings change. For example, if you rename the resource group after recording the
checks, the region is pending again until you run the checks again and record the new target.

```sh
az account show --subscription "$SUBSCRIPTION_ID" --query "{name:name, state:state}"
az rest --method get --url "https://management.azure.com/subscriptions/$SUBSCRIPTION_ID/providers/Microsoft.MachineLearningServices/locations/eastus2/usages?api-version=2025-04-01"
az rest --method get --url "https://management.azure.com/subscriptions/$SUBSCRIPTION_ID/providers/Microsoft.MachineLearningServices/locations/eastus2/vmSizes?api-version=2025-04-01"
az policy assignment list --subscription "$SUBSCRIPTION_ID" --disable-scope-strict-match --query "[].{id:id, name:displayName, scope:scope, definition:policyDefinitionId, enforcement:enforcementMode, parameters:parameters, overrides:overrides, selectors:resourceSelectors, notScopes:notScopes}"
az policy exemption list --subscription "$SUBSCRIPTION_ID" --disable-scope-strict-match --query "[].{id:id, assignment:policyAssignmentId, policies:policyDefinitionReferenceIds, category:exemptionCategory, expires:expiresOn, selectors:resourceSelectors}"
az rest --method get --url "https://management.azure.com$DEFINITION_ID?api-version=2023-04-01" --query "properties.{name:displayName, rule:policyRule, policies:policyDefinitions, parameters:parameters}"
```

| Field | Where it comes from |
|---|---|
| `target` | The line `validate` prints for the region |
| `checked_on` | The date you ran them, such as `2026-03-01` |
| `family_cores_free` | "Standard DSv3 Family Cluster Dedicated vCPUs" in the usages output |
| `regional_cores_free` | "Total Cluster Dedicated Regional vCPUs" in the usages output |
| `hosting_family_cores_free` | "Standard DSv2 Family Cluster Dedicated vCPUs" in the usages output |
| `size_supported` | `Standard_D8s_v3` is listed in the vmSizes output |
| `policy_permitted` | No enforced assignment denies the region, the tags the plan sets, or a resource the plan creates. See below. |

To set `policy_permitted`, read each assignment's definition with the last command, setting `DEFINITION_ID` to
its `definition`. An initiative lists its policies under `policies`; read each of those too. The effect is often a
parameter, so read the assignment's `parameters` as well, and its `overrides`, which can turn any effect into
deny. Look for deny effects on:

- locations. For example, an "Allowed locations" assignment whose list doesn't include `eastus2` blocks East US 2.
- tags, such as a required tag the plan doesn't set.
- the resources the workspace creates: the workspace, its storage account, key vault, container registry,
  Application Insights and Log Analytics workspace, and the compute cluster.
- the container registry's admin user, which Azure ML may turn on.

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

After approval, #18 applies the rendered files with the values from `target.json`, so they go to the subscription
that was checked. The workspace name comes from `workspace.yml`:

```sh
az ml workspace create --file .azureml/rendered/workspace.yml --subscription "$SUBSCRIPTION_ID" --resource-group "$RESOURCE_GROUP"
az ml compute create --file .azureml/rendered/compute.yml --subscription "$SUBSCRIPTION_ID" --resource-group "$RESOURCE_GROUP" --workspace-name "$WORKSPACE_NAME"
```

Before that, #18 checks that `workspace.yml`, `compute.yml` and `target.json` show the same fingerprint as the
approved estimate. The fingerprint covers the settings, the private values and the region, and also the files
`render` writes and the meters `estimate` prices. So a different fingerprint means the files and the estimate came
from different plans or different code, for example a new meter added after the estimate. Render and estimate
again.

`workspace.yml` sets `allow_roleassignment_on_rg: true`. It's Azure ML's default, written out so it's approved on
purpose (D-17): the workspace's managed identity gets the Azure AI Administrator role on its own resource group.
That's one reason the resource group holds this workspace only.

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
- `report` holds `report.json`, always, so a failed run still says why.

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
  `creditcard.csv` to the workspace's datastore and pass it as the `staged_csv` input. A zip or gzip file is
  refused, so extract it first.

The component runs `python -m fraud_detection.ingestion`. To see its options:

```sh
PYTHONPATH=src .tools/bin/uv run --no-sync python -m fraud_detection.ingestion --help
```

It exits with 0 when every check passed, 1 when a check failed (the report says which), and 2 for a bad command
line or an unexpected error. A passing run prints lines like these:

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

Azure ML can give a job output's URI in a long form that names the workspace, such as
`azureml://subscriptions/<id>/resourcegroups/<group>/workspaces/<name>/datastores/workspaceblobstore/paths/<path>`.
Pass it through `AzureMLDataAssets.short_uri` first. It shortens a URI only when it names the client's own
workspace, and returns any other URI unchanged, so registration refuses it.

### Reading the asset, for #20 and later

A stored file can change after it's registered, so don't read the asset in place. Call
`verified_copy(source, destination)` from `fraud_detection.ingestion.validation`. It copies the file to local
disk while hashing it, and keeps the copy only if the hash matches `KAGGLE_V3_SHA256`. Then read only that copy.

It checks against the digest pinned in code, never the SHA-256 in the asset's properties. Whoever creates a
version sets those properties. For example, someone who uploads their own file and creates `creditcardfraud`
version 1 before the driver does can put their file's hash there, so a check against it would pass. While no
digest is pinned, `verified_copy` refuses.

### Dataset license

The dataset is by Worldline and the Machine Learning Group of Université Libre de Bruxelles (ULB). The database is
under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/), and its contents
under the [Database Contents License (DbCL) 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). Cite the papers
listed on the [Kaggle page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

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
