# Set up your fork with `make setup`. Run lint and tests with `make check`, as CI does.
# `make check` needs only python3 with venv: it puts a hash-pinned uv in .tools/, which installs
# the pinned Python and the locked tools in .venv/.

REPO := $(shell git remote get-url origin 2>/dev/null | sed -E 's|\.git$$||; s|^.*github\.com[:/]||')
LABELS := wayfinder:map wayfinder:research wayfinder:prototype wayfinder:grilling wayfinder:task check

PYTHON ?= python3
TOOLS := .tools
UV := $(TOOLS)/bin/uv
UV_READY := $(TOOLS)/ready

.PHONY: setup repo skills labels wayfinder-policy canga-policy check install lint format test

setup: repo skills labels

repo:
	@test -n "$(REPO)" || { echo "No GitHub origin remote found. Run this from your clone." >&2; exit 1; }
	gh repo set-default $(REPO)
	gh repo edit $(REPO) --enable-issues

skills:
	npx --yes skills install --agent github-copilot claude-code
	npx --yes skills update -p -y
	$(MAKE) wayfinder-policy canga-policy

# Apply the repository's session policy after every upstream skill refresh.
wayfinder-policy:
	@python3 scripts/wayfinder_policy.py

# Reapply only to compatible upstream versions. Never start with a partial patch.
canga-policy:
	@if ! git apply --reverse --check --quiet scripts/canga-base.patch; then \
		git apply --check scripts/canga-base.patch && git apply scripts/canga-base.patch; \
	fi

labels:
	@test -n "$(REPO)" || { echo "No GitHub origin remote found. Run this from your clone." >&2; exit 1; }
	@for label in $(LABELS); do gh label create "$$label" -R $(REPO) --force; done

check: lint test

install: $(UV_READY)
	$(UV) sync --locked

# Run the tools as modules of the project's Python. `uv run ruff` would fall back to any ruff on PATH
# when the dev group isn't installed (for example with UV_NO_DEV=1); this fails with
# "No module named ruff" instead. -I ignores PYTHONPATH and keeps the repo root and user site-packages
# off sys.path. UV_NO_PROJECT and UV_ISOLATED would make `uv run` use another Python, so only the
# copies in the environment that `install` synced can run.
unexport UV_NO_PROJECT UV_ISOLATED
lint: install
	$(UV) run --no-sync python -I -m ruff check .
	$(UV) run --no-sync python -I -m ruff format --check .

format: install
	$(UV) run --no-sync python -I -m ruff check --fix .
	$(UV) run --no-sync python -I -m ruff format .

test: install
	$(UV) run --no-sync python -I -m pytest

# Bootstrap again only when the uv pin changes. The stamp is written last, so a failed install is retried.
$(UV_READY): tools/uv-requirements.txt
	@rm -f $@
	$(PYTHON) -m venv --clear $(TOOLS)
	$(TOOLS)/bin/python -m pip install --quiet --disable-pip-version-check --no-deps \
		--only-binary=:all: --require-hashes -r tools/uv-requirements.txt
	$(UV) --version
	@touch $@
