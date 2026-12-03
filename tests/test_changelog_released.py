"""tools/changelog_released.py, the release tooling's check that a released version keeps the notes it
shipped and `## Unreleased` comes first, on fixture changelogs."""


from tool_support import load

released = load("changelog_released")

CHANGELOG = """# Changelog

## Unreleased

- a new entry

## 0.2.0

- shipped in 0.2.0

## 0.1.0

- shipped in 0.1.0
"""


def releases(text: str) -> dict[str, str]:
    """Every version of `text` recorded as `text` holds its notes."""
    recorded: dict[str, str] = {}
    for version in released.sections(text):
        if version != "Unreleased":
            recorded = released.recorded(text, recorded, version)
    return recorded


def test_an_entry_merged_under_a_released_header_changes_its_notes():
    """Row 3050: a head queued before a release lands its entry under the new version's header."""
    merged = CHANGELOG.replace("- shipped in 0.2.0", "- a late entry\n- shipped in 0.2.0")
    assert released.findings(merged, releases(CHANGELOG)) == [
        released.Finding(released.Fault.CHANGED, "0.2.0")]


