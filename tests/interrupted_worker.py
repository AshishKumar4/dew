"""One process of a real pool, an interrupt landing on rank 1 at each point of a call the pool makes together
(`interrupt_sweep`): each mode's call, and how each landing ended on every rank.

Driven by tests/test_multiprocess.py. dew is imported inside the modes, as `multiprocess_worker`'s are, so the
pool joins before any JAX backend opens.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import inspect
import shutil
import signal
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NoReturn

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import multihost_utils
from process_support import an_interrupt_at, serve_mode, worker_parser


def interrupt_sweep(args, call: Callable[[int], str], *functions: Callable[..., object],
                    once: bool = False) -> list[str]:
    """What `call`, given the landing, ends with on this rank for an interrupt landing on rank 1 at each point
    of `functions`' own frames in turn, or `once` at each place in their code (`an_interrupt_at`), from its
    first hold on, before which the call has told the others nothing: every rank making every call, its last
    one a landing past rank 1's last point, told the others by rank 1."""
    swept: list[str] = []
    while True:
        landing, landed = len(swept), False
        if args.process_id == 1:
            with an_interrupt_at(landing, *functions, from_held=True, once=once) as calls:
                swept.append(call(landing))
            landed = calls[0] > landing
        else:
            swept.append(call(landing))
        multihost_utils.sync_global_devices(f"swept {landing}")
        if not multihost_utils.broadcast_one_to_all(np.int32(landed), is_source=args.process_id == 1):
            return swept


def raised_by(args, raised: BaseException) -> str:
    """How a call the pool ended alike ended on this rank, by what it `raised`: `standing` where rank 1 left a
    failure of it published, which would end the pool later (`_coordination.publish_failure`)."""
    from dew import _coordination

    standing = args.process_id == 1 and not _coordination.publish_failure(raised, "the sweep's own question")
    if args.process_id == 1:
        _coordination.withdraw_failure()
    return "standing" if standing else type(raised).__name__


def outcome_of(args, work: Callable[[int], object]) -> Callable[[int], str]:
    """`work`, given the landing, as a call whose outcome on this rank is the report: `done`, or what it
    raised (`raised_by`)."""
    def call(landing: int) -> str:
        try:
            work(landing)
        except BaseException as raised:  # each landing's outcome is the report
            return raised_by(args, raised)
        return "done"
    return call


@contextlib.contextmanager
def noting_owed(owed: list[bool]) -> Iterator[None]:
    """Within the block, whether an interrupt this rank holds stands as it comes to the last agreement of an
    admitted call (`_coordination.admitting`), past its last collective, kept as `owed`'s last: one the call
    has to land with every rank before any goes on."""
    from dew import _coordination, _interrupts

    entering = _coordination._entering

    def noting(phase: str, error: BaseException | None, goes: str) -> None:
        if goes == "its end" and error is None and owed:
            owed[-1] = _interrupts.interrupts_kept()
        entering(phase, error, goes)

    _coordination._entering = noting
    try:
        yield
    finally:
        _coordination._entering = entering


def mode_admitted_read(args) -> dict:
    """A read two ranks make together past each one's own part (`_coordination.admitting`), which agrees with
    the other as a restore's search for its local step does; the read a collective neither ends without the
    other, begun past a call that lets interrupts in as a compile does. An interrupt lands on rank 1 at each
    point of the call, its own part, either agreement and the read: each landing's outcome on this rank,
    whether it `joined` the read, and whether it came past it `owed` an interrupt (`noting_owed`). Then the
    same where rank 0's own part fails, at the agreement the interrupt
    lands around (`failed`)."""
    from dew import _coordination, _interrupts
    from dew.training import MeshSpec

    everywhere = jax.sharding.NamedSharding(MeshSpec().build(), jax.sharding.PartitionSpec())
    template, joined = jax.ShapeDtypeStruct((), jnp.float32, sharding=everywhere), []
    failing: list[str] = []
    owed: list[bool] = []

    def part() -> int:
        # A new error each landing, as each call's own is: one an agreement heard says so (`HEARD`).
        if failing and args.process_id == 0:
            raise OSError(failing[0])
        return args.process_id

    def work(admitted: Callable[[str], None]) -> str:
        _coordination.agreed_values("each rank's own part", part, lambda rank: rank)
        admitted("the read")
        with _interrupts.interrupts_held():
            _interrupts.interrupts_let(lambda: None)
        multihost_utils.sync_global_devices("the read")
        joined[-1] = True
        return "read"

    def call(_landing: int) -> str:
        joined.append(False), owed.append(False)
        try:
            return _coordination.admitting("a read", template, work)
        except BaseException as raised:
            return type(raised).__name__

    # What `work` is handed to agree by, whose own frames the sweep lands in too.
    agrees: list[Callable[[str], None]] = []
    _coordination.admitting("a read", template, agrees.append)
    frames = (_coordination.admitting, _interrupts.interrupts_let, work, agrees[0],
              _coordination.agreed_values, _coordination._agree, _coordination._round)
    with noting_owed(owed):
        swept, reads = interrupt_sweep(args, call, *frames), list(joined)
        failing.append("the rank's disk is gone")
        return {"swept": swept, "joined": reads, "owed": owed[:len(reads)],
                "failed": interrupt_sweep(args, call, *frames), "failed_joined": any(joined[len(reads):])}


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
    publishing it, all of it one operation of theirs as an export's is), its write reading home an array
    spanning both ranks' devices (`collective.read_home`:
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
        def released() -> None:
            with collective.reading_home("a release", writes=args.process_id == 0):
                releases.published_release(root / str(landing), write)

        try:
            _coordination.together("a release", released)
        except BaseException as raised:  # each landing's outcome is the report
            return raised_by(args, raised)
        return "published"

    frames = (releases.published_release, _files.swapped, _files._Swap.written,
              inspect.unwrap(collective.collective_host), _coordination.agreed_same, _coordination._agree,
              _coordination.agree_process_phase, _coordination.together)
    swept = interrupt_sweep(args, call, *frames)
    return {"swept": swept, "held": [(root / str(landing) / "weights.npy").is_file()
                                     for landing in range(len(swept))]}


def mode_swept_operations(args) -> dict:
    """What two ranks do together in several rounds, an interrupt landing on rank 1 at each point of the
    call's own frames in turn: each landing's outcome on this rank, by operation:
    - `push`, a rollout's weights pushed through a shared directory (`SafetensorsReload`), and whether this
      rank then asked an engine to load them (`loaded`);
    - `written`, them written there alone (`SafetensorsReload.write`);
    - `sent`, them sent over an emulated NCCL (`NCCLPush`), two tensors spanning both ranks' devices read
      home in turn as rank 0 sends them and rank 1 reads along;
    - `staged`, a release staged into a shared directory by rank 1, rank 0 writing a scratch one
      (`releases.pooled_destination`)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew import _coordination, _files, collective
    from dew.inference import nccl, rollouts
    from dew.interop import releases
    from dew.interop.safetensors_io import LazyTensors

    root, loaded = Path(args.out).parent, []
    ended = functools.partial(outcome_of, args)

    def write(target: str | Path) -> None:
        (Path(target) / "weights.npy").write_bytes(b"weights")

    class Release:
        def save(self, target: str | Path) -> None:
            releases.published_release(target, write)

        def export(self) -> LazyTensors:
            return LazyTensors(dict.fromkeys(("first", "second"), jax.ShapeDtypeStruct((2,), jnp.float32)),
                               lambda _: collective.read_home(spread))

    class Quiet:
        """An engine's collectives, each taken as done."""

        def broadcast(self, *_) -> None: ...

        ready = settled = abort = broadcast

    def reload(directory: str) -> rollouts.SafetensorsReload:
        return rollouts.SafetensorsReload(Release(), root / directory, ("engine",), "sglang")

    def push(landing: int) -> None:
        loaded.append(False)
        reload(f"push{landing}")({}, landing)

    def send(landing: int) -> None:
        sending = nccl.NCCLPush(Release(), ("engine",), lambda _: Quiet(), chunk=1)
        sending._groups["engine"] = ctypes.c_void_p()
        sending({}, landing)

    def stage(landing: int) -> None:
        # As an export stages its own (`saved_sources.export_run`).
        def staged() -> None:
            with collective.reading_home("a staged release", writes=args.process_id == 1):
                releases.pooled_destination(root / "staged" / str(landing), write,
                                            publishes=args.process_id == 1, stage=_files.staged)

        _coordination.together("a staged release", staged)

    spread = jax.make_array_from_process_local_data(
        NamedSharding(Mesh(np.array(jax.devices()), ("ranks",)), PartitionSpec("ranks")),
        np.full((1,), args.process_id + 1, np.float32))
    published, posted, asked = rollouts._published, rollouts._post, rollouts.SafetensorsReload._publish
    rollouts._published = nccl._published = lambda source, variables, dtype: source
    rollouts._post = nccl._post = lambda *asked, **kwargs: None
    rollouts.SafetensorsReload._publish = lambda self, version: loaded.append(loaded.pop() is False)
    rounds = (_coordination.together, _coordination.landed_together, _coordination._agree)
    pooled, reloading = releases.pooled_destination, rollouts.SafetensorsReload
    try:
        report = {"push": interrupt_sweep(args, ended(push), reloading.__call__, reloading.write, pooled,
                                          *rounds),
                  "written": interrupt_sweep(args, ended(lambda landing: reload(f"alone{landing}").write({})),
                                             reloading.write, pooled, *rounds),
                  "sent": interrupt_sweep(args, ended(send), nccl.NCCLPush.__call__, nccl.NCCLPush._part,
                                          nccl._read_along, rollouts._own_part, *rounds)}
    finally:
        rollouts._published = nccl._published = published
        rollouts._post = nccl._post = posted
        rollouts.SafetensorsReload._publish = asked
    report["loaded"] = loaded
    report["staged"] = interrupt_sweep(args, ended(stage), pooled, _files.staged, *rounds)
    return report


def mode_swept_reads(args) -> dict:
    """The run at `--run-dir`, a frozen collection beside its weights, read by two ranks as host arrays, each
    time through a store neither has opened, an interrupt landing on rank 1 at each point of the call's own
    frames in turn: each landing's outcome on this rank, restored whole (`restored`, `Checkpoints.restore`),
    so by a run that keeps local steps too, none yet (`tiered`), and by its variables (`hosted`,
    `Checkpoints.variables`), and by each whether this rank came past its last collective `owed` an interrupt
    (`noting_owed`). Then the reads, uninterrupted, where rank 1 finds the collection's copy gone, once the
    two have read the step's own arrays (`failed`)."""
    from dew import _coordination
    from dew.checkpoints import Checkpoints, _host

    owing: list[bool] = []

    def ended(work: Callable[[int], object]) -> Callable[[int], str]:
        outcome = outcome_of(args, work)

        def call(landing: int) -> str:
            owing.append(False)
            return outcome(landing)
        return call

    def swept(call: Callable[[int], str], *frames: Callable[..., object]) -> list[str]:
        owing.clear()
        with noting_owed(owing):
            outcomes = interrupt_sweep(args, call, *frames)
        owed.append(list(owing))
        return outcomes

    owed: list[list[bool]] = []
    reads = (Checkpoints._read_step, Checkpoints._open, Checkpoints._restored, Checkpoints._with_frozen,
             Checkpoints._frozen_values, _coordination.admitting, _coordination._entering,
             _coordination.together, _coordination.landed_together, _coordination._agree)
    whole = ended(lambda _: Checkpoints(args.run_dir).restore())
    tiered = ended(lambda _: Checkpoints(args.run_dir, local_directory=str(Path(args.out).parent / "local"),
                                         local_every=1).restore())
    hosted = ended(lambda _: Checkpoints(args.run_dir).variables(ema=False, on_host=True))
    report = {"restored": swept(whole, Checkpoints.restore, Checkpoints._onto, *reads),
              "tiered": swept(tiered, Checkpoints.restore, Checkpoints._onto, *reads),
              "hosted": swept(hosted, Checkpoints.variables, Checkpoints._variables, _host.host_variables,
                              *reads)}

    def gone(*_, **__) -> NoReturn:
        raise OSError("this rank's copy of the frozen store is gone")

    held = Checkpoints._frozen_values
    if args.process_id == 1:
        Checkpoints._frozen_values = gone
    try:
        return {**report, "owed": dict(zip(report, owed, strict=True)),
                "failed": [whole(0), tiered(0), hosted(0)]}
    finally:
        Checkpoints._frozen_values = held


def mode_apart_local(args) -> dict:
    """Ranks 1 and 2 of three keep a local step of a state laid over their devices alone, which they agree on
    between themselves; each in turn loses its copy, and both restore the step: what each then holds, and
    where it read it from. Rank 0 takes part in none of it."""
    from jax.sharding import NamedSharding, PartitionSpec
    from stage_save_worker import held_state

    from dew import _coordination
    from dew.checkpoints import Checkpoints

    ranks, root = (1, 2), Path(args.out).parent
    on = NamedSharding(jax.sharding.Mesh(np.asarray(
        [device for device in jax.devices() if device.process_index in ranks]), ("data",)), PartitionSpec())

    def laid(leaf: jax.Array) -> jax.Array:
        if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            return jax.random.wrap_key_data(laid(jax.random.key_data(leaf)))
        held = np.asarray(leaf)
        return jax.make_array_from_callback(held.shape, on, lambda index: held[index])

    def restored(lost: int) -> dict:
        run, local = root / f"run{lost}", str(root / f"local{lost}")
        run.mkdir(exist_ok=True)
        kept = functools.partial(Checkpoints, str(run), local_directory=local, local_every=1)
        state = jax.tree.map(laid, held_state({"params": {"head": jnp.arange(1.0, 5.0)}}))
        with kept() as written:
            written.save_local(1, state, None)
        _coordination.agreed("a copy's loss", lambda: shutil.rmtree(written.local_path)
                             if args.process_id == lost else None)
        with kept() as reading:
            again, _ = reading.restore(jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(
                leaf.shape, leaf.dtype, sharding=leaf.sharding), state))
            return {"head": np.asarray(again.variables["params"]["head"].addressable_data(0)).tolist(),
                    "from": reading.source(1).removeprefix(local)}

    report = {}
    if args.process_id in ranks:
        with _coordination.within(ranks):
            report = {str(lost): restored(lost) for lost in ranks}
    multihost_utils.sync_global_devices("the ranks apart are done")
    return report


def scoring_servers(args, weight) -> dict:
    """A lazy scoring server over `weight` runs two requests of a pass each, an interrupt landing at each
    point of the call in turn, the wait for its programs behind among them (`interrupt_sweep`): how each
    landing ended on this rank (`scored`), how many requests it left unsettled (`left`), and whether what
    compiled behind ran on with the server naming it no more (`lost`). One whose second request rank 1 alone
    withdrew runs what each has left (`uneven`)."""
    from test_serving_engine import Named

    from dew import _coordination
    from dew.inference import ScoringServer

    left, lost = [], []

    def scored(landing: int, *, withdrawn: bool = False) -> None:
        server = ScoringServer.from_task(Named("scores", width=1), weight)
        asked = [server.submit(row) for row in "ab"]
        if withdrawn and args.process_id == 1:
            asked[1].cancel()
        try:
            server.run()
        finally:
            left.append(sum(not each.done() for each in asked))
            lost.append(server._behind is None and any(
                thread.name == "scoring-compiles-behind" for thread in threading.enumerate()))
            if server._behind is not None:
                server._behind[0].join()

    swept = interrupt_sweep(args, outcome_of(args, scored), ScoringServer.run, ScoringServer._passed,
                            ScoringServer._joined, _coordination._End.waited, _coordination.together,
                            _coordination.landed_together, _coordination._agree)
    return {"scored": swept, "uneven": outcome_of(args, functools.partial(scored, withdrawn=True))(0),
            "left": left, "lost": lost}


def generation_servers(args, task) -> dict:
    """A server of `task`'s generations interrupted in what its run settles last, once no request waits on any
    rank (`run`), and a rollout server between two of its rounds (`rounds`), its draw counted unsettled
    before it is closed (`undrawn`)."""
    from dew import _waits
    from dew.inference import Server
    from dew.inference.rollouts import NativeRolloutServer

    class Late(Server):
        """A server whose run rank 1 is interrupted in as it settles the last call, no request left."""

        over = False

        def _busy(self) -> bool:
            busy = super()._busy()
            self.over = not busy
            return busy

        def _settle(self, *, landing: bool = True) -> None:
            super()._settle(landing=landing)
            if self.over and args.process_id == 1:
                signal.raise_signal(signal.SIGINT)

    def drawn(_: int) -> None:
        server = Late.from_task(task, slots=2, capacity=8)
        server.submit([1, 3], 2, key=0)
        server.run()

    undrawn = []

    def rounds(_: int) -> None:
        server = NativeRolloutServer(Server.from_task(task, slots=2, capacity=8))
        draw = server.submit([1, 3], 2, key=0)
        try:
            # Its first round's clearing of what the last one was told, before any word of it is.
            with (an_interrupt_at(0, _waits.Notice.clear) if args.process_id == 1
                  else contextlib.nullcontext()):
                server.waited(lambda: [] if draw.done() else [draw])
        finally:
            undrawn.append(int(not draw.done()))
            server.close()

    return {"run": outcome_of(args, drawn)(0), "rounds": outcome_of(args, rounds)(0), "undrawn": undrawn}


def server_loads(args, task, weight) -> dict:
    """A scoring server over `weight` and a rollout server of `task` load the next version over and over, an
    interrupt landing at each point in turn (`reloaded`, `loaded`), each landing's version then served here
    beside how it ended (`serving`). The rollout server's first load fails on rank 1 alone, once its server
    is built, and the next one builds it (`built`); one whose cache rank 1 alone fails to keep under the new
    weights (`broken`) serves no more (`stopped`)."""
    from test_serving_engine import Named

    from dew import _coordination
    from dew.inference import ScoringServer, Server
    from dew.inference.rollouts import NativeRolloutServer

    class Broken(Server):
        """A server whose reload fails on rank 1 past the change of its weights, as it keeps its cache."""

        loading = False

        def _use_store(self, opening) -> None:
            if self.loading and args.process_id == 1:
                raise OSError("the store's directory is gone")
            super()._use_store(opening)

    scoring, builds = ScoringServer(Named("scores", width=1), weight), []

    def build(variables, version: int) -> Server:
        server = Server.from_task(task.bind(variables), slots=2, capacity=8)
        builds.append(version)
        if builds == [0] and args.process_id == 1:
            raise OSError("no room for the build's report")
        return server

    rollout = NativeRolloutServer.deferred(build, task.sampling)
    built = [outcome_of(args, lambda version: rollout.load(task.variables, version))(version)
             for version in (0, 1)]
    serving, stopped = {"reloaded": [], "loaded": []}, []

    def broken(_: int) -> None:
        served = NativeRolloutServer(Broken.from_task(task, slots=2, capacity=8))
        Broken.loading = True
        try:
            served.load(task.variables, 1)
        finally:
            try:
                served.submit([1, 3], 2, key=0)
            except RuntimeError:
                stopped.append(True)

    def reloaded(_: int) -> None:
        try:
            scoring.reload(Named("scores", width=1), weight)
        finally:
            serving["reloaded"].append(scoring._served.version)

    def loaded(landing: int) -> None:
        try:
            rollout.load(task.variables, landing)
        finally:
            serving["loaded"].append(rollout.version)

    agreeing = (_coordination.together, _coordination.landed_together, _coordination._agree)
    return {"reloaded": interrupt_sweep(args, outcome_of(args, reloaded), ScoringServer.reload, *agreeing),
            "loaded": interrupt_sweep(args, outcome_of(args, loaded), NativeRolloutServer.load, Server.reload,
                                      Server.prepared, Server._reloaded, *agreeing, once=True),
            "serving": serving, "built": [*built, *builds], "broken": outcome_of(args, broken)(0),
            "stopped": stopped}


def lone_failure(args) -> str:
    """How an agreement of ranks 0 and 1 that rank 0 alone fails at ends on this rank (`raised_by`), rank 0
    slow to withdraw the failure it published for the wait: rank 1, which goes on first, finds none standing
    (row 21382: it came past the agreement before rank 0 withdrew it, and read it published)."""
    from dew import _coordination

    withdraw = _coordination.withdraw_failure

    def slowly() -> bool:
        time.sleep(2.0)
        return withdraw()

    def failing() -> None:
        if args.process_id == 0:
            raise OSError("rank 0's own part")

    if args.process_id == 0:
        _coordination.withdraw_failure = slowly
    try:
        with _coordination.within((0, 1)):
            _coordination.agreed("a lone failure", failing)
    except Exception as raised:  # the agreement's outcome on this rank is the report
        return raised_by(args, raised)
    finally:
        _coordination.withdraw_failure = withdraw
    return "done"


def mode_swept_servers(args) -> dict:
    """Servers over weights the first two ranks of three hold, stepped by those two, the third taking no part,
    rank 1 interrupted or failing: `scoring_servers`, `generation_servers` and `server_loads`, after an
    agreement rank 0 alone fails at (`lone_failure`)."""
    from rl_support import pooled_rollout

    from dew.inference import TextGeneration
    from dew.sampling import Sampling
    from dew.training import MeshSpec

    signal.signal(signal.SIGINT, signal.default_int_handler)
    if args.process_id == 2:
        return {name: interrupt_sweep(args, lambda _: "apart") for name in ("scored", "reloaded", "loaded")}
    held = [device for device in jax.devices() if device.process_index != 2]
    placement = jax.sharding.NamedSharding(MeshSpec(fsdp=len(held)).build(held), jax.sharding.PartitionSpec())

    def placed(tree):
        return jax.tree.map(lambda leaf: jax.make_array_from_callback(
            np.shape(leaf), placement, lambda part: np.asarray(leaf)[part]), tree)

    weight = placed({"w": np.ones((), np.float32)})
    model, params, _, _ = pooled_rollout()
    task = TextGeneration(model, placed(params), sampling=Sampling(temperature=0.0))
    return {"lone": lone_failure(args), **scoring_servers(args, weight), **generation_servers(args, task),
            **server_loads(args, task, weight)}


MODES = {"apart_local": mode_apart_local, "admitted_read": mode_admitted_read,
         "lowering_export": mode_lowering_export, "swept_release": mode_swept_release,
         "swept_operations": mode_swept_operations, "swept_reads": mode_swept_reads,
         "swept_servers": mode_swept_servers}


def main(argv=None) -> None:
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--run-dir", help="the run `swept_reads` reads")
    serve_mode(MODES, parser.parse_args(argv))


if __name__ == "__main__":
    main()
