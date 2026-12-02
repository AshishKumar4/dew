"""A rank of a pool reading phases each on its own stream (`dew.data.dataset.StepPhases`): a first phase
read per share and a third that continues the corpus it shares with it from each share's own draws, around
a second read in one global order. Each rank reads the schedule through, and again to a step inside the
second phase, its position saved and read back as a checkpoint saves and reads one (`gather_positions`,
`read_position`), on the rank's own share and on a share of one process; the steps each read reports by
their ids, to be compared with the read nobody stopped.
"""

from __future__ import annotations

import functools

import jax
from process_support import serve_mode, worker_parser
from test_data_mixtures import READ, Indexed
from test_step_phases import SHARED, committed_phases, member, own_streams, read

from dew import _position
from dew.data import Memory, Phase, Steps, mix, phases
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.pipeline import Pipeline

STEPS = 12
STOP = 4
"""The step the read is stopped at, inside its second phase, which steps 3 and 4 read."""


def schedule():
    """A first phase mixing `SHARED` read per share (batched by its tokens after steps that drop rows), to
    step 3; a second read in one global order, to step 5; a third mixing `SHARED` again, continuing it."""
    first = mix([SHARED, member(2, endless=True)], weights=(0.5, 0.5)).batch(tokens=128)
    middle = Pipeline(Memory(Indexed(7, 64)), name="middle").repeat().batch(8)
    last = mix([SHARED, member(3, endless=True)], weights=(0.25, 0.75)).batch(tokens=128)
    return phases(Phase(first, Steps(3)), Phase(middle, Steps(STOP + 1)), Phase(last))


def mixed_order_positions(args) -> dict:
    """The rank's read of `schedule` through `STEPS` steps; its read to `STOP` and on from its saved position
    as this share reads it back, or what refused it; and what a share of one process reading it back meets."""
    from dew.checkpoints._step_records import gather_positions, read_position

    share = DataPartition(jax.process_index(), jax.process_count())
    loader = compile(schedule(), read="indexed", loading=READ)

    def steps(batches) -> list:
        return [[ids, phase.index] for ids, phase in batches]

    with own_streams(loader, share) as stream:
        whole, _ = read(loader, STEPS, stream)
    with own_streams(loader, share) as stopped:
        head, _ = read(loader, STOP, stopped)
        table = gather_positions(stopped.get_state(), share)
    report: dict = {"whole": steps(whole), "head": steps(head)}
    try:
        report["one process"] = len(read_position(table, f"step {STOP}", DataPartition(0, 1)))
    except ValueError as refused:
        report["one process"] = (list(refused.differs) if isinstance(refused, _position.PlanChanged)
                                 else str(refused))
    try:
        saved = read_position(table, f"step {STOP}", share)
    except ValueError as refused:
        report["refused"] = str(refused)
        return report
    with own_streams(loader, share) as resumed:
        resumed.set_state(saved)
        rest, _ = read(loader, STEPS - STOP, resumed)
    report["rest"] = steps(rest)
    return report


def boundary_positions(args, *, elastic: bool) -> dict:
    """The rank's read of `committed_phases`, `elastic` where asked, ended where a commit reaches its first
    and second phases' tokens at its fourth step, its position saved and read back as a checkpoint reads one:
    whether its own share reads back its own, and the phases of the first two steps a share of one process
    reads from it, or what refused it."""
    from dew.checkpoints._step_records import gather_positions, read_position

    share = DataPartition(jax.process_index(), jax.process_count())
    loader = compile(committed_phases(elastic=elastic), read="indexed", loading=READ)
    with own_streams(loader, share) as stream:
        read(loader, STOP, stream)
        place = stream.get_state()
    with own_streams(loader, share) as ending:
        boundary = ending.ending(ending.ending(place))
    table = gather_positions(boundary, share)
    report: dict = {"own": read_position(table, f"step {STOP}", share) == boundary}
    one = DataPartition(0, 1)
    try:
        saved = read_position(table, f"step {STOP}", one)
    except _position.PlanChanged as changed:
        report["one process"] = list(changed.differs)
        return report
    with own_streams(loader, one) as resumed:
        resumed.set_state(saved)
        report["one process"] = [phase.index for _, phase in read(loader, 2, resumed)[0]]
    return report


MODES = {"mixed_order_positions": mixed_order_positions,
         "boundary_positions": functools.partial(boundary_positions, elastic=False),
         "elastic_boundary_positions": functools.partial(boundary_positions, elastic=True)}


def main(argv=None) -> None:
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args(argv))


if __name__ == "__main__":
    main()
