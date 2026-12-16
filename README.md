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
four imbalance options in `imbalance.py`, and the training loop with early stopping in `training.py`.

Tests use synthetic rows from `fraud_detection.synthetic.make_transactions`, which have the same columns as the
Kaggle dataset. Git ignores the real dataset, MLflow runs, trained models and Azure or Kaggle credentials, and
`tests/test_repository_hygiene.py` fails if one of them would be committed.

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
