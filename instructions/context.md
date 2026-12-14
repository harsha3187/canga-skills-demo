# Reading list: context for the planning session

This file is for the wayfinder session that plans this app.

## The app

A reading list for one person: they save links, tag them, search them, and mark them read. It must:

- run on the person's own machine, with no accounts or sign-in;
- keep its data in a local file or database;
- work offline, with no network calls;
- be a web page in the browser.

The first build is exactly these four features:

1. Save and list links.
2. Mark read and archive.
3. Tags with filtering.
4. Search.

Maybe later, never in the first build: import and export, a stats page, fetching page titles, a browser extension, sharing a list.

## How to run this map

Copy this section into the map's Notes.

- Chart the map, then keep going in the same session: work every ticket, one after another, until none is left. This overrides wayfinder's rules to stop after charting and to resolve one ticket per session.
- Decide the baseline before any feature: the stack, storage, how to build and run the app, linting, tests, `make check`, and any repo-local skills (under `.agents/skills`). Feature tickets wait on the stack decision.
- `make check` runs in CI on a stock `ubuntu-latest` runner with no other setup steps, so it must install its own dependencies with tools that runner already has.
- The `Makefile` already has the `setup`, `repo`, `skills` and `labels` targets. Keep them, and add `check` and the app's targets beside them.
- Keep tests light: no Docker, few browser tests. The build runs on 16 GB machines with three agents at once.
- Rule the "maybe" extras out of scope.
- Plan only: write no app code.
- When no ticket is left, write the build epic: one issue, "First build of the reading list", with every build issue as a direct sub-issue.
  - Each build issue has "What to build" and acceptance criteria, and is about an hour of agent work.
  - Add blocked-by links in this order: the baseline issues first (about two; the first creates `make check` with real linting and tests), then "Save and list links", then the other three features. The other three don't block each other, and touch separate files where they can.
  - End with a line in the map's "Decisions so far" that links to the epic.
