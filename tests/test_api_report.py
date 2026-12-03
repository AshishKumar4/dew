"""Dew's public surface as committed (docs/api/report.txtar, tools/api_report.py; ledger 3037)."""

from tool_support import load


def listed_fields(lines, cls) -> tuple[list[str], list[str]]:
    """What the config section lists under `cls` and what its fields are, as the section writes them."""
    start = lines.index(f"{cls.__module__}.{cls.__qualname__}")
    expected = [f"  {line}" for line in load("api_report").fields(cls)]
    return lines[start + 1:start + 1 + len(expected)], expected


def test_the_dataclasses_a_run_field_names_through_a_type_alias_are_listed_with_their_fields():
    """`DecisionRunConfig.segments` names a row's parts by the PEP 695 alias `RowSegment`, which `get_args`
    sees nothing through: every part of its union is listed with its fields."""
    import typing

    from dew.decision.layout import RowSegment

    lines = load("api_report").config()
    parts = typing.get_args(RowSegment.__value__)
    assert len(parts) > 1
    for part in parts:
        listed, expected = listed_fields(lines, part)
        assert listed == expected
