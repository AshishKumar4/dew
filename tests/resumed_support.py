"""A saved position resumed as the read that saved it would have read on: the one check of a position some
other Dew saved (tests/fixtures/positions)."""

import contextlib
import itertools

from dew.data.dataset import DataPartition


@contextlib.contextmanager
def positioned(build, partition=None, *, state=None):
    """Own one share's read, optionally restoring its position before yielding it."""
    with contextlib.closing(build(DataPartition() if partition is None else partition)) as stream:
        if state is not None:
            stream.set_state(state)
        yield stream


def resumed_pass(loader, steps, stops, batch_value):
    """Capture each stop on one uninterrupted pass. Every restored reader must yield the entire suffix."""
    all_steps, states = [], {}
    with positioned(loader.train) as stream:
        for at in (*stops, steps):
            all_steps.extend(batch_value(batch) for batch in itertools.islice(stream, at - len(all_steps)))
            if at < steps:
                states[at] = stream.get_state()
    for at, state in states.items():
        with positioned(loader.train, state=state) as resumed:
            suffix = [batch_value(batch) for batch in itertools.islice(resumed, steps - at)]
            assert suffix == all_steps[at:], at
    return all_steps
