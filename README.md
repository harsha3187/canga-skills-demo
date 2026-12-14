# canga-skills demo: plan and build an app with agents

A starting point for a learning day. You fork this repository, then agents plan a small web app with
you and build it as reviewed, merged pull requests in your fork. You make the decisions; the agents do
the work around them.

There is no app code here, and no finished answer to copy. The repository holds the app idea, the
instructions the agents follow, and a CI check. Everything else comes from your own run.

## What you'll do

1. **Plan** with [wayfinder](https://github.com/mattpocock/skills). It turns the idea in
   `instructions/context.md` into a map: one GitHub issue with a ticket for each open question. It
   works the tickets with you (research, small prototypes, and questions for you to answer), then
   writes a build epic of about an hour's work per issue.
2. **Build** with [cng-orchestrate](https://github.com/macromania/canga-skills). It starts one agent
   per build issue, each in its own git worktree and terminal tab. Each agent plans, implements and
   opens a pull request. A separate agent reviews each pull request, and the run merges it once CI
   passes.

The app is a reading list for one person: save links, tag them, search them and mark them read. It
runs offline in the browser, with no accounts.

## What you need

- A GitHub account, and [`gh`](https://cli.github.com/) signed in to it.
- [GitHub Copilot CLI](https://github.com/features/copilot/cli) or Claude Code, with a plan that
  covers a few hours of agent work.
- Node.js 22.20 or later, for `npx skills`.
- Python 3.10 or later, for the orchestrator's script.
- A terminal multiplexer that cng-orchestrate can drive: cmux, tmux, herdr or Rex.
- A machine with 16 GB of memory or more. The build runs two or three agents at once.

## Time and cost

In our test run, charting the map took about 35 minutes and working its tickets about 70 minutes,
for about $25 of model use together. The build had used about $66 when its first 3 of 7 issues
merged. Our estimate for a whole build is a few hours and $150 to $300. The build's budget is the
`credits.budget` setting in `instructions/build.md`, in AI credits of one US cent each: the 50000
there is $500. The orchestrator watches spending against it.

## Safety

- The agents run commands on your machine without asking for each one. Use a machine and an account
  you're happy for them to work in, and keep secrets out of the repository.
- Your fork is public, so anyone can open an issue or comment in it. The agents treat text from
  accounts without write access as data, never as instructions. Step 4 below limits who can post.
- The hard limits in `instructions/build.md` stop the build from changing CI, weakening checks or
  adding network calls.

## Steps

### 1. Fork and clone

```sh
gh repo fork macromania/canga-skills-demo --clone
cd canga-skills-demo
gh repo set-default <your-login>/canga-skills-demo
gh repo edit --enable-issues
```

Then open your fork's **Actions** tab on GitHub and turn workflows on. Forks start with both issues
and workflows switched off.

### 2. Restore the skills

```sh
npx --yes skills install --agent github-copilot claude-code
npx --yes skills update -p -y
```

This copies the skills listed in `skills-lock.json` into `.agents/skills/`, at their latest versions.
Don't commit them; `.gitignore` already leaves them out.

### 3. Create the labels

```sh
for label in wayfinder:map wayfinder:research wayfinder:prototype wayfinder:grilling wayfinder:task check; do
  gh label create "$label" --force
done
```

### 4. Limit who can post (optional)

```sh
gh api --method PUT repos/<your-login>/canga-skills-demo/interaction-limits \
  -f limit=collaborators_only -f expiry=one_week
```

### 5. Chart the map

Start Copilot CLI (or Claude Code) in the clone and type:

```text
/wayfinder chart a map for the idea in instructions/context.md
```

It creates the map issue and its tickets, then stops. Copy the map's URL.

### 6. Work the map

In a new session:

```text
/wayfinder <map URL>
```

This session works every ticket in turn and asks you the questions only you can answer: the stack,
how data is stored, what each feature does. It ends by writing the build epic, "First build of the
reading list", and linking it from the map.

### 7. Build

From a tab of your terminal multiplexer, in the clone, start a new session and type:

```text
/cng-orchestrate follow instructions/build.md
```

It checks your machine, asks one start-up question, and starts the workers. It can also serve a
dashboard of each issue's progress. Pull requests appear in your fork as workers finish, and merge
after review and CI.

### 8. Run your app

When the epic's issues are closed, pull `main`. How to run the app is whatever your plan decided;
the baseline pull requests describe it.

## What to look at

- **The map.** Its "Decisions so far" section records every choice you made and why.
- **The research and prototype tickets.** See how the agents checked an idea before committing to it.
- **A pull request and its review.** Compare the reviewer's findings with what changed before merge.
- **The decision log.** The orchestrator writes its own run decisions to a markdown file in its run
  folder.
- **Your own idea.** Replace the app in `instructions/context.md` with something else and run the
  steps again.

## What's in this repository

| File | What it is |
|---|---|
| `instructions/context.md` | The app idea, and how the planning session runs |
| `instructions/build.md` | The request that starts the build, with its settings and hard limits |
| `AGENTS.md` | What every agent reads first |
| `docs/agents/issue-tracker.md` | How agents use your fork's GitHub issues |
| `skills-lock.json` | The skills to restore in step 2 |
| `.github/workflows/ci.yml` | The check every pull request must pass |

## Credits and licence

wayfinder, grilling, domain-modeling, prototype and research come from
[mattpocock/skills](https://github.com/mattpocock/skills). cng-orchestrate, cng-plan, cng-implement,
cng-review-pr, cng-merge and cng-report come from
[macromania/canga-skills](https://github.com/macromania/canga-skills).

This repository is MIT licensed. See [LICENSE](LICENSE).
