# Set up your fork with `make setup`. The first build issue adds `check` and the app's targets here.

REPO := $(shell git remote get-url origin 2>/dev/null | sed -E 's|\.git$$||; s|^.*github\.com[:/]||')
LABELS := wayfinder:map wayfinder:research wayfinder:prototype wayfinder:grilling wayfinder:task check

.PHONY: setup repo skills labels wayfinder-policy canga-policy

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
