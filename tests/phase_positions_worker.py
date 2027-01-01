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
from test_data_mixtures import READ
from test_step_phases import committed_phases, own_streams, read

from dew import _position
from dew.data.compile import compile
from dew.data.dataset import DataPartition

STOP = 4
"""The step the read is stopped at, inside its second phase, which steps 3 and 4 read."""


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


MODES = {
         "boundary_positions": functools.partial(boundary_positions, elastic=False),
         "elastic_boundary_positions": functools.partial(boundary_positions, elastic=True)}


def main(argv=None) -> None:
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args(argv))


if __name__ == "__main__":
    main()
