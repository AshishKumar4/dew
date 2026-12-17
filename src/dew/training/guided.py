"""AutoPGLE's trials and the compile they guide: trial runs of an admitted plan's steps on a copy of the state
as it stood (`Trials`), XLA's profile of them (`profile_of`), and the step compiled again guided by it
(`guided_compile`), a device plan's (`dew.training.planning.Planned.guided`) and each program of a host step
(`dew.training.compiler.StepCompiler._guided_host`) alike."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import tempfile
from collections.abc import Callable
from typing import TYPE_CHECKING

import jax
from jax.experimental.profiler import get_profiled_instructions_proto
from jax.sharding import Mesh

from dew.batch import Batch
from dew.distributed.host import released, snapshot
from dew.distributed.placement import placed_bytes
from dew.nn.kernels.options import OuterProgram, running, shapes_of
from dew.nn.kernels.templates import compiling
from dew.state import TrainState, WindowCount, apart, local_count, together
from dew.telemetry.profile import Profiler, active_profile
from dew.training.profiling import PGLE_CAPTURE

if TYPE_CHECKING:
    from dew.training.planning import Planned


@dataclasses.dataclass
class Trials:
    """Trial runs of a plan's steps on `batch` from `state`, each on a copy of the state as it stood (`run`),
    used to profile the admitted plan under AutoPGLE (`profiled`). A state the trials own (`owned`, `fit`'s)
    is stepped by the first trial and deleted, each later trial stepping a fresh copy from the host, so the
    devices hold one state at a time, and `state` is then a copy as it stood, for the run to go on from. One
    they borrow (a compile given none, `Trainer.compile`) is never stepped and stays `state`: each trial steps
    a copy beside it, freed as the trial ends, for which the devices must hold room (`profiled`)."""
    state: TrainState
    batch: Batch
    owned: bool = True
    restored: Callable[[], TrainState] | None = None
    """The moving state as it stood, copied to the host at the first trial (`snapshot`)."""

    def run[R](self, trial: Callable[[TrainState], R]) -> R:
        """`trial` on a copy of the state as it stood, which it may step and donate."""
        # The frozen tree is no step's to change or donate, and the objective's held tree shares it: it is
        # kept as it is, and the moving state alone is copied, freed and restored.
        moving, frozen = apart(self.state)
        if self.restored is None:
            self.restored = snapshot(moving)
        stepped = moving if self.owned else self.restored()
        outcome = trial(together(stepped, frozen))
        # What the trial did not donate of the state it stepped is freed too, so nothing holds a reference to
        # a state handed to a trial, on any backend.
        released(stepped)
        if self.owned:
            self.state = together(self.restored(), frozen)
        return outcome

    def profiled(self, step: Callable, planned: Planned, mesh: Mesh, runs: int) -> bytes:
        """Profile the admitted step after its first call builds the window and compute copies.
        A borrowed trial must fit both the moving copy and the programs that run on it. The trial
        never samples. An empty backend profile leaves the executable alone."""
        if active_profile() is not None:
            raise RuntimeError(PGLE_CAPTURE)
        if not self.owned:
            # The copy a borrowed trial steps sits beside the caller's state, which the plan admitted alone.
            copy = placed_bytes(apart(self.state)[0])
            room = planned.fits(mesh, planned.candidate.held + copy, sampled=False)
            if not room.fit:
                raise RuntimeError(
                    "AutoPGLE (jax_enable_pgle) profiles a step compiled with no trials on a copy of the "
                    f"state beside the caller's, which needs {-(room.tightest or 0)} bytes more than "
                    "its tightest device has; compile it with Trials(state, batch), which steps the state "
                    "itself as fit does, and step on from trials.state")

        def profile(state: TrainState) -> bytes:
            stepped, *_ = step(state, self.batch)
            current, held = apart(stepped)
            parts = planned.parts(mesh)
            count = None if planned.commit is None else WindowCount(local_count(stepped.window_size))

            def once() -> None:
                nonlocal current
                current = planned.dispatch(current, held, self.batch, parts, count)
                jax.block_until_ready(current)

            return profile_of(once, runs)

        return self.run(profile)

    def profiled_programs(self, step: Callable, runs: int, platform: Callable[[jax.stages.Compiled], bool]
                          ) -> tuple[bytes, list[Ran]]:
        """XLA's profile of `runs` steps of `step` (a host step, whose programs are each an executable of its
        own run through Dew's compile point) on a trial (`profile_of`), after one untraced, as `profiled`'s;
        with each executable those steps ran that `platform` takes (an accelerator's), its program and its
        lowering, traced as the call traced it (`options.running`), which a guided compile reads
        (`guided_compile`). One profile serves every program: XLA keys each instruction's cost by its module's
        fingerprint. A trial borrowed on the host holds its copy in host memory, no device's."""
        if active_profile() is not None:
            raise RuntimeError(PGLE_CAPTURE)
        ran: dict[int, Ran] = {}

        @contextlib.contextmanager
        def recorded(program: OuterProgram, executable: jax.stages.Compiled, args: tuple, kwargs: dict):
            if id(executable) not in ran and platform(executable):
                # Over its arguments' shapes, which a later lowering (a spill's) reads after the trial donated
                # them; lowered here, under the contexts the call traced in.
                shaped, named = jax.tree.map(
                    lambda leaf: shapes_of(leaf) if isinstance(leaf, jax.Array) else leaf, (args, kwargs))
                lower = functools.partial(program.lower, *shaped, **named)
                ran[id(executable)] = (program, executable, lower(), lower)
            yield

        def profile(state: TrainState) -> bytes:
            current, *_ = step(state, self.batch)

            def once() -> None:
                nonlocal current
                current, *_ = step(current, self.batch)
                jax.block_until_ready(current)

            with running(recorded):
                return profile_of(once, runs)

        return self.run(profile), list(ran.values())


type Ran = tuple[OuterProgram, jax.stages.Compiled, jax.stages.Lowered, Callable[[], jax.stages.Lowered]]
"""An executable a profiled trial ran (`Trials.profiled_programs`): its program, it, its lowering and what
lowers it again (a spill's relowering, `compiling.compiled`)."""


def profile_of(run: Callable[[], None], runs: int) -> bytes:
    """XLA's profile of `runs` calls of `run`, each waiting on what it ran, as JAX's AutoPGLE waits on the
    runs it profiles, in one profiling session of its own (`jax.experimental.profiler
    .get_profiled_instructions_proto`): empty on a backend XLA profiles none of. The one place Dew reads JAX's
    profile of a trial (`Trials`)."""
    with tempfile.TemporaryDirectory() as directory:
        # XLA reads the trace alone, so the capture writes no XProf reports.
        with Profiler(directory, reports=False) as profiler:
            for _ in range(runs):
                run()
        (capture,) = profiler.captures
        (session,) = capture.glob("plugins/profile/*")
        return get_profiled_instructions_proto(str(session))


def guided_compile(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None, profile: bytes,
                   relower: Callable[[], jax.stages.Lowered]) -> jax.stages.Compiled:
    """`lowered` compiled again under `options` guided by `profile` (`profile_of`), as JAX's jit guides
    AutoPGLE's (XLA's feedback-directed `fdo_profile`), through the kernel templates' reports
    (`compiling.compiled`, `relower` lowering afresh where a kernel spills): a device plan's step
    (`Planned.guided`) and each program of a host step (`StepCompiler._guided_host`) alike."""
    from jax._src.interpreters import pxla

    # The lowering may outlive both plans in JAX's trace cache. Its StableHLO module keys the
    # executable cache in pxla. Retire that entry before building the replacement, leaving other
    # programs and all live callers' references alone.
    pxla._cached_compilation.evict_weakref(lowered.compiler_ir("stablehlo"))
    return compiling.compiled(lowered, {**(options or {}), "fdo_profile": profile}, relower=relower)
