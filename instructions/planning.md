# Continuous Wayfinder planning

For an idea, a feature or a map URL, keep working in the same session from context
through implementation planning. Respect a narrower user request or an explicit stop.
Planning never starts workers, provisions resources, trains models or deploys.

## Start or resume

1. Read the [tracker guide](../docs/agents/issue-tracker.md). Inspect the relevant
   code, project brief, domain docs and existing maps before asking questions.
   Use the supplied map or resume the unique matching map. If ambiguous, ask which
   one. For a new effort, summarize who the feature serves, the problem, the
   outcome, how the user will judge success, constraints and exclusions. Ask
   the user to correct or confirm this before charting. Record the confirmed
   intent in the map. On resume, revisit only gaps or changes.
2. Put `Follow instructions/planning.md through implementation handoff` in the
   map's Notes. Read live children, dependencies, prior resolutions and the latest
   progress comment. Reconcile partial work before creating any missing tickets.
   Never duplicate a map, ticket, resolution or implementation epic on resume.
3. Report the destination, closed/total count, current action and next decision.
   Use linked issue titles. If the user only wants status, report without writing.

## Work the map

- Claim one available decision at a time. Respect concurrent claims. Resume a
  previously claimed ticket only when the prior session has handed it off.
- Investigate facts independently. Research can establish what is possible;
  the user decides what is wanted. For example, measure how many false alarms
  a model produces, but ask the user how many are acceptable.
- For each decision, explain which confirmed goal it serves. Show realistic
  options, a recommendation and a concrete trade-off. Wait for the user's choice
  before closing the decision or relying on it. Record their choice and its
  connection to the goal in the resolution. Reuse explicit prior answers when
  they still apply. Neither silence nor an agent recommendation is consent.
- If a proposal conflicts with the goal or expands scope, flag the conflict
  and ask whether to change the brief or drop the proposal. Revisit affected
  decisions and dependent work before continuing down that path.
- After each resolution, record the answer, close the ticket, update the map index,
  turn newly clear questions into linked tickets and refresh the live queue.
  Continue immediately; do not ask whether to proceed between tickets.
- If blocked, continue independent work. If the queue is empty, inspect open
  claims, blockers, pending research and **Not yet specified**. Turn remaining
  uncertainty into questions, not assumptions. If nothing can advance, pause.

## Make progress visible

After each ticket and before each pause, update one `Planning status` comment
authored by the current account on the map. Report the same summary to the user:

- **State:** Planning / Waiting for input / Blocked / Awaiting approval / Approved
- **Progress:** closed/total, last outcome and current ticket
- **Next:** exact next action, who owns it, and any blocker or question
- **Resume:** `/wayfinder <full map URL>`

When waiting for an answer, continue on reply. Before ending a session, record
unfinished work and release only your own unfinished claims. If GitHub is
unavailable, give the checkpoint and failed operation in chat. Never report
completion based on an empty queue alone.

## Verify and hand off

1. Verify all planning children are closed, every decision has a resolution and
   index entry, exclusions are explained, and **Not yet specified** is empty.
   Check each material choice against the user's recorded input. Return missing
   or conflicting choices to the user rather than filling them in at handoff.
   Verify project prerequisites from the brief. Record the evidence and any
   checks deferred to implementation in the relevant GitHub tickets.
2. Create or finish one separate implementation epic in this fork. Make stories
   and executable tasks direct children. Give each scope, testable acceptance
   criteria and links to relevant decisions. Wire native dependencies after
   creation and verify the order has no cycles or missing prerequisites.
   Record limits, exclusions, approval gates and cleanup requirements in GitHub.
   Include exactly one branch declaration in the epic body, replacing the
   placeholder in ``Use `<branch>` for all PR bases.`` with the approved branch.
   Link the epic by title at the end of **Decisions so far**.
3. Walk the user through the linked epic in terms of their original goal:
   what the feature will do, what it will not do, the key trade-offs and how
   acceptance criteria demonstrate success. Show the proposed order and costs.
   If they request changes, update the affected tickets and repeat the review. Ask
   the project owner to comment `Approved for implementation` on the epic.
   Keep status **Awaiting approval** until verified. Never post approval for them.
4. Approval requires an explicit comment from the repository owner on the linked
   epic covering the current plan. If scope, decisions, acceptance criteria or
   dependencies change, require renewed approval. On resume verify the comment,
   report **Approved** and give `/cng-orchestrate follow instructions/build.md`
   with the approved implementation epic URL appended.
   Stop before execution. Approval does not authorize cloud spending.
