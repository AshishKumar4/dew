"""The most memory a device's client held at once, from the figures it states. It imports nothing of Dew's
or JAX's, so a tool that measures another tree's program judges its figures by its own tree's rule
(tools/peak_memory.py)."""

from collections.abc import Iterable, Mapping


def whole_peak(said: Mapping[str, int]) -> int | None:
    """The most bytes a client held at once for its arrays and its programs' temporaries, of `said`, its
    device's figures (`Device.memory_stats`, one it leaves unstated absent or -1); None where they do not
    say it (a CPU). Where it held nothing beside its pool (`peak_bytes_reserved` 0, XLA's on a GPU) the
    pool's high-water is all of it. Rime's PJRT plugin holds its programs' workspace there: its pool's is
    its arrays' alone, and the two high-waters, of different moments, sum to no peak, so it states the
    whole one itself (`peak_allocated_bytes`), or it is unknown."""
    alone = said.get('peak_bytes_reserved') == 0
    peak = said.get('peak_bytes_in_use' if alone else 'peak_allocated_bytes', -1)
    return peak if peak >= 0 else None


def most(peaks: Iterable[int | None]) -> int | None:
    """The largest of a run's devices' peaks; None where one is unknown, which may be the largest, or there
    is none."""
    each = list(peaks)
    return max((peak for peak in each if peak is not None), default=None) if None not in each else None
