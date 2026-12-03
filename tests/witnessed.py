"""A sweep's cases that went red in CI, by their test ids (the owner's rule, 2026-12-03: a test that never
helped find anything is cut; a sweep's cases that went red in one run are one event, kept as one case of each
dimension its cause touched, and a case that went red on its own is kept as it is)."""

from collections.abc import Iterable


def witnessed(cases: Iterable, ids: Iterable[str]) -> list:
    """The cases of `cases` (pytest params) that `ids` names, in their order. An id no case holds is refused,
    so a change to the sweep never drops a witness unseen."""
    cases, ids = list(cases), set(ids)
    if missing := ids - {case.id for case in cases}:
        raise ValueError(f"no case of the sweep is named {sorted(missing)}")
    return [case for case in cases if case.id in ids]
