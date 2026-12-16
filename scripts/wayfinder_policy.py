"""Keep the restored Wayfinder entry point aligned with the repo's planning loop."""

from pathlib import Path

skill = Path(".agents/skills/wayfinder/SKILL.md")
text = skill.read_text()
rules = {
    (
        "Two modes. Either way, **never resolve more than one ticket per session**, "
        "with the exception of research tickets."
    ): (
        "For every invocation, read `instructions/planning.md` before starting. "
        "Follow its continuous planning loop across both modes until handoff or a documented pause."
    ),
    "6. Stop: charting is one session's work; it hand-resolves nothing.": (
        "6. Continue immediately to Work through the map. Repeat after each resolution."
    ),
}
updated = text
for original, replacement in rules.items():
    if updated.count(original) == 1 and replacement not in updated:
        updated = updated.replace(original, replacement)
    elif original in updated or updated.count(replacement) != 1:
        raise SystemExit(
            "Wayfinder session rules changed upstream. Review scripts/wayfinder_policy.py."
        )
if updated != text:
    skill.write_text(updated)
