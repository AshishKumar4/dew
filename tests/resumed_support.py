"""A saved position resumed as the read that saved it would have read on: the one check of a position some
other Dew saved (tests/fixtures/positions)."""

import contextlib
import itertools
from collections.abc import Callable

from dew.data.dataset import DataPartition

Batches = list[list[int]]


def resumed_pass(loader, steps, stops, batch_value):
    """Capture each stop on one uninterrupted pass. Every restored reader must yield the entire suffix."""
    all_steps, states = [], {}
    with contextlib.closing(loader.train(DataPartition())) as stream:
        for at in (*stops, steps):
            all_steps.extend(batch_value(batch) for batch in itertools.islice(stream, at - len(all_steps)))
            if at < steps:
                states[at] = stream.get_state()
    for at, state in states.items():
        with contextlib.closing(loader.train(DataPartition())) as resumed:
            resumed.set_state(state)
            suffix = [batch_value(batch) for batch in itertools.islice(resumed, steps - at)]
            assert suffix == all_steps[at:], at
    return all_steps


def resumed_as_read(open_loader: Callable[[], object], steps: int, saved: bytes,
                    ids: Callable[[dict], list[int]], batches: int) -> tuple[Batches, Batches]:
    """The `batches` (each its `ids`) a read of `open_loader`'s loader stopped after `steps` reads next, and
    those a read of it restored to the position `saved` reads next."""
    streams = [open_loader().train(DataPartition()) for _ in range(2)]
    try:
        list(itertools.islice(streams[0], steps))
        streams[1].set_state(saved)
        stopped, restored = ([ids(batch) for batch in itertools.islice(stream, batches)]
                             for stream in streams)
    finally:
        for stream in streams:
            stream.close()
    return stopped, restored
