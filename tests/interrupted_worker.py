"""One process of a real pool, an interrupt landing on rank 1 at each point of a call the pool makes together
(`interrupt_sweep`): each mode's call, and how each landing ended on every rank.

Driven by tests/test_multiprocess.py. dew is imported inside the modes, as `multiprocess_worker`'s are, so the
pool joins before any JAX backend opens.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import multihost_utils
from process_support import an_interrupt_at, serve_mode, worker_parser


def interrupt_sweep(args, call: Callable[[int], str], *functions: Callable[..., object]) -> list[str]:
    """What `call`, given the landing, ends with on this rank for an interrupt landing on rank 1 at each point
    of `functions`' own frames in turn (`an_interrupt_at`), every rank making every call, its last one a
    landing past rank 1's last point, told the others by rank 1."""
    swept: list[str] = []
    while True:
        landing, landed = len(swept), False
        if args.process_id == 1:
            with an_interrupt_at(landing, *functions) as calls:
                swept.append(call(landing))
            landed = calls[0] > landing
        else:
            swept.append(call(landing))
        multihost_utils.sync_global_devices(f"swept {landing}")
        if not multihost_utils.broadcast_one_to_all(np.int32(landed), is_source=args.process_id == 1):
            return swept


def mode_admitted_read(args) -> dict:
    """A read two ranks make together past each one's own part (`_coordination.admitting`), which agrees with
    the other as a restore's search for its local step does; the read a collective neither ends without the
    other, begun past a call that lets interrupts in as a compile does. An interrupt lands on rank 1 at each
    point of the call, its own part, either agreement and the read: each landing's outcome on this rank, and
    whether it `joined` the read. Then the same where rank 0's own part fails, at the agreement the interrupt
    lands around (`failed`)."""
    from dew import _coordination
    from dew.training import MeshSpec

    everywhere = jax.sharding.NamedSharding(MeshSpec().build(), jax.sharding.PartitionSpec())
    template, joined = jax.ShapeDtypeStruct((), jnp.float32, sharding=everywhere), []
    failing: list[str] = []

    def part() -> int:
        # A new error each landing, as each call's own is: one an agreement heard says so (`HEARD`).
        if failing and args.process_id == 0:
            raise OSError(failing[0])
        return args.process_id

    def work(admitted: Callable[[], None]) -> str:
        _coordination.agreed_values("each rank's own part", part, lambda rank: rank)
        admitted()
        with _coordination.interrupts_held():
            _coordination.interrupts_let(lambda: None)
        multihost_utils.sync_global_devices("the read")
        joined[-1] = True
        return "read"

    def call(_landing: int) -> str:
        joined.append(False)
        try:
            return _coordination.admitting("a read", template, work)
        except BaseException as raised:
            return type(raised).__name__

    # What `work` is handed to agree by, whose own frames the sweep lands in too.
    agrees: list[Callable[[], None]] = []
    _coordination.admitting("a read", template, agrees.append)
    frames = (inspect.unwrap(_coordination.admitting), _coordination.interrupts_let, work, agrees[0],
              _coordination.agreed_values, _coordination._agree, _coordination._round)
    swept, reads = interrupt_sweep(args, call, *frames), list(joined)
    failing.append("the rank's disk is gone")
    return {"swept": swept, "joined": reads, "failed": interrupt_sweep(args, call, *frames),
            "failed_joined": any(joined[len(reads):])}


def mode_lowering_export(args) -> dict:
    """A run's lowering published by a pool (`_lowering.published_lowering`), four ways in turn: a path
    named on rank 0 alone, refused on both before either lowers; rank 1's lowering interrupted, which no
    rank then publishes, each raising; both lowering to one path, published once; and an interrupt landing
    on rank 1 at each point of its call, its agreements and the handoffs between them among them, each
    landing's outcome on each rank and whether its path then holds the programs (`swept`), the sweep's end,
    a landing past rank 1's last point, told rank 0 by rank 1 (row 20867's review)."""
    from dew.training._lowering import Lowered, published_lowering

    root, x = Path(args.out).parent, jnp.ones(4)

    def lowering(*, interrupted: bool):
        def lower() -> None:
            if interrupted:
                raise KeyboardInterrupt
            raise Lowered("sm90", [("step", jax.jit(lambda v: v * 2).lower(x))])
        return lower

    def outcome(lower, path: Path | None) -> str:
        try:
            published_lowering(lower, None if path is None else str(path))
        except Lowered:
            return "published"
        except BaseException as raised:
            return type(raised).__name__
        return "returned"

    stated = outcome(lowering(interrupted=False), root / "stated" if args.process_id == 0 else None)
    interrupted = outcome(lowering(interrupted=args.process_id == 1), root / "interrupted")
    agreed = outcome(lowering(interrupted=False), root / "agreed")
    written = sorted(path.name for path in root.iterdir() if path.is_dir())
    ended = interrupt_sweep(args, lambda landing: outcome(
        lowering(interrupted=False), root / "swept" / str(landing)), inspect.unwrap(published_lowering))
    swept = [(each, (root / "swept" / str(landing)).is_dir()) for landing, each in enumerate(ended)]
    return {"stated": stated, "interrupted": interrupted, "agreed": agreed, "written": written,
            "programs": sorted(path.name for path in (root / "agreed").iterdir()), "swept": swept}


def mode_swept_release(args) -> dict:
    """A release two ranks publish together (`releases.published_release` inside `reading_home`, the first
    publishing it), its write reading home an array spanning both ranks' devices (`collective.read_home`:
    the gather's plan agreed past each rank's preflight, its gathers and their votes), an interrupt landing
    on rank 1 at each point of the call: each landing's outcome on this rank, and whether its release then
    holds what the write read (the review of row 20985's head: a landing inside the read's preflight vote
    or past it left the other rank in the vote or the gather)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew import _coordination, _files, collective
    from dew.interop import releases

    root = Path(args.out).parent / "swept"
    root.mkdir(parents=True, exist_ok=True)
    mesh = Mesh(np.array(jax.devices()), ("ranks",))
    spread = jax.make_array_from_process_local_data(NamedSharding(mesh, PartitionSpec("ranks")),
                                                    np.full((1,), args.process_id + 1, np.float32))

    def write(target: Path) -> None:
        home = collective.read_home(spread)
        if collective.writes_weights():
            (target / "weights.npy").write_bytes(np.asarray(home, np.float32).tobytes())

    def call(landing: int) -> str:
        try:
            with collective.reading_home("a release", writes=args.process_id == 0):
                releases.published_release(root / str(landing), write)
        except BaseException as raised:  # each landing's outcome is the report
            return type(raised).__name__
        return "published"

    frames = (inspect.unwrap(releases.published_release), _files.swapped, _files._Swap.written,
              inspect.unwrap(collective.collective_host), _coordination.agreed_same, _coordination._agree,
              _coordination.agree_process_phase)
    swept = interrupt_sweep(args, call, *frames)
    return {"swept": swept, "held": [(root / str(landing) / "weights.npy").is_file()
                                     for landing in range(len(swept))]}


MODES = {"admitted_read": mode_admitted_read, "lowering_export": mode_lowering_export,
         "swept_release": mode_swept_release}


def main(argv=None) -> None:
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args(argv))


if __name__ == "__main__":
    main()
