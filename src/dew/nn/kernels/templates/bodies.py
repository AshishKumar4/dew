"""A launch's body as every Mosaic GPU family's kernel builds it (`mosaic.kernel`, `Family.kernel`): run in
Pallas's interpreter or natively (`interpreted`; `launches.interpreting` while its body traces, which every
family's products read), a dependent launch waiting for the one before it where the GPU has grid dependency
control (`waits`, `dependent`), with its L2 prefetches issued before that wait (`prefetched`), and the
operands an engine states no launch writes (`settled`), which a launch's producer may read before it."""

from __future__ import annotations

import contextlib
import contextvars
import functools
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew import _cache
from dew._records import scoped
from dew.nn.kernels import generation, launches
from dew.nn.kernels.templates import rings


def interpreted(interpret) -> plgpu.InterpretGPUParams | None:
    """A launch's interpreter: `interpret`'s own parameters where it gives them (a read past an operand
    poisoned, `grouped_launch.INTERPRETED`), the default where it is True, none where False."""
    if isinstance(interpret, plgpu.InterpretGPUParams):
        return interpret
    return plgpu.InterpretGPUParams() if interpret else None


def waits(interpret) -> bool:
    """Whether a launch runs as a dependent launch, waiting for the one before it (`dependent`): natively, on
    a GPU with grid dependency control (`targets.Architecture.dependent_launch`, sm_90 on)."""
    return not interpreted(interpret) and generation.gpu_target().architecture.dependent_launch


_SETTLED: contextvars.ContextVar[tuple] = _cache.untraced(
    contextvars.ContextVar("settled", default=()))
"""The values stated settled (`settled`), by identity; no trace's key reads them (a launch's own static
does, `is_settled`)."""


@contextlib.contextmanager
def settled(*values) -> Iterator[None]:
    """Within it, `values` (the arrays an engine's step trace holds) are settled (`is_settled`): no launch of
    the program they are traced into, nor of the executable before it, writes them, so a dependent launch may
    read them before its wait (`dependent`'s `roles`). An engine states its own weight allocations alone,
    unchanged and ready: a reload's upload finished before it states the new ones, none donated, written in
    place or aliased by an output. A value derived in the program (a cast, a reshape, a dequantization, a
    shard_map's local view) is another object, never settled, but for a launch's reading of a settled matrix
    as it lies, its same bytes (`settled_view`: a dense matrix as its one group, which
    `compiling.settled_reads` holds to the entry parameter, a copy refused), and a retrace's fresh tracers of
    settled values (`settled_through`). A frozen page is not settled for being an entry operand."""
    with scoped(_SETTLED, (*_SETTLED.get(), *values)):
        yield


def is_settled(value) -> bool:
    """Whether `value` is one an enclosing `settled` states, by identity: what a launch reads of its operand
    as it traces, its own static (a held launch keyed by it, `tuning.lowered_once`)."""
    return any(value is held for held in _SETTLED.get())


def settled_through(function: Callable, operands) -> Callable:
    """`function` as a trace of `operands` calls it with fresh tracers of them (a platform's branch, a
    batching rule's body, a launch's capture or lowering), those at the places of `operands`' settled leaves
    (`derivatives.settled_places`) settled again within it (`derivatives.settled_again`): a retraced value is
    another object, which no enclosing `settled` names (row 17550: a step's settled weights reached their
    launches unsettled through such traces)."""
    from dew.nn import derivatives

    places = derivatives.settled_places(jax.tree.leaves(operands))
    if not places:
        return function

    @functools.wraps(function)
    def again(*args, **kwargs):
        with derivatives.settled_again(jax.tree.leaves((args, kwargs)), places):
            return function(*args, **kwargs)

    return again


def settled_view(view, source):
    """`view`, a launch's reading of `source` as it lies (a dense matrix as its one group, `gemm.as_groups`),
    settled within the enclosing `settled` where `source` is (`is_settled`): the same bytes, whose compiled
    step's check holds them to the entry parameter they read (`compiling.settled_reads`, a copy writing them
    refused)."""
    if is_settled(source) and not is_settled(view):
        _SETTLED.set((*_SETTLED.get(), view))
    return view


_ROLES: contextvars.ContextVar[bool] = _cache.untraced(
    contextvars.ContextVar("roles_wait", default=False))
"""Whether the launch body tracing has each of its roles wait for itself (`dependent`'s `roles`)."""


def wait(interpret) -> None:
    """This thread's wait for the launch before it in its stream (`griddepcontrol.wait`, `dependent`): it
    waits for that whole grid to finish and its writes to land, so every thread that reads an operand a
    launch before it may write, or writes any output, waits first."""
    if waits(interpret):
        plgpu.griddepcontrol_wait()


def role_waited(body: Callable) -> Callable:
    """A role's `body` waiting first (`wait`) where its launch's roles wait for themselves (`dependent`'s
    `roles`), every role of `mosaic.Family.scheduled` but a producer that waits after its settled reads."""
    if not _ROLES.get():
        return body

    def waited(*args):
        plgpu.griddepcontrol_wait()
        return body(*args)

    return waited


def dependent(entry: Callable, interpret, *, prefetched: Callable | None = None,
              roles: bool = False) -> Callable:
    """`entry` as a dependent launch (programmatic dependent launch, PTX's `griddepcontrol`): it waits for the
    launch before it in its stream to finish and its writes to land (`wait`) before consuming its data.
    Address arithmetic, launch-private setup and the optional L2 hints need no predecessor value. Once
    this program's work is done it lets the next dependent launch start (`launch_dependents`); setup of
    the next launch can overlap the tail of this one. Triggered at the work's end, not its start: a trigger
    at entry let a dependent's programs take the
    multiprocessors this launch's later waves needed, each waiting there on this launch to finish (an H100
    SXM's recurrence launches, wall time per call: Qwen3.5-27B's GDN forward and Nemotron-H 30B's SSD
    training 1.0 and 1.1% above no dependent launch at entry, within 0.5% of it at the end, pdl-sxm at
    b2b872c91; CUTLASS triggers after its mainloop for the same reason). Mosaic marks the launch
    (`mosaic_gpu.uses_pdl`) and the runtime launches it with programmatic stream serialization. Interpreted,
    or on a GPU without grid dependency control (`targets.Architecture.dependent_launch`, sm_90 on),
    `entry` as it is.

    With `prefetched`, `prefetched(*refs)`'s views of any operands each prefetched into L2 before the wait
    (`rings.prefetch`): a prefetch reads nothing into the program, and L2 is where every write
    lands, so a view the launch before it still writes is correct to prefetch, at worst early.

    With `roles`, the entry waits in its roles, not at its start: each role of `mosaic.Family.scheduled`
    waits first (`role_waited`), its producer after the copies of settled operands it issues ahead
    (`rings.loads`' `settled`), and the entry reads and writes nothing outside its roles."""
    if not waits(interpret):
        return entry

    def body(*refs):
        for view in () if prefetched is None else prefetched(*refs):
            rings.prefetch(view)
        if not roles:
            plgpu.griddepcontrol_wait()
        with scoped(_ROLES, roles):
            entry(*refs)
        plgpu.griddepcontrol_launch_dependents()

    return body


def released(interpret) -> None:
    """Let the launch after this one start (`dependent`) once this program has issued every read of its
    operands: a persistent launch's producer past its last tile's loads, so the next launch's start overlaps
    this one's last products and stores, where CUTLASS's and XLA's Triton GEMMs trigger, after their
    mainloop. A persistent launch takes its multiprocessors in one wave, so no program of the next launch
    takes one a later program of this one needs (an entry trigger's cost, `dependent`); where the trigger
    stands is the schedule's alone, the next launch's wait (`dependent`'s) awaiting this one's end and
    writes whatever it is. A later trigger of the program (`dependent`'s, at its body's end) adds nothing:
    "Repeated invocations of this instruction by threads in the current CTA will have no additional side
    effects past that of the first invocation" (PTX ISA 9.4, `griddepcontrol`)."""
    if waits(interpret):
        plgpu.griddepcontrol_launch_dependents()


def subnormals[T](compute: Callable[..., T], dtype) -> T:
    """`compute(flushing=)`, `flushing` whether the arithmetic it traces in `dtype` flushes a subnormal
    operand and result, so it keeps them itself: fp32's on XLA's CPU (per primitive, row 4023), within a
    launch's body whether the launch runs in Pallas's interpreter (`launches.interpreting`), outside any
    XLA's CPU's program (`jax.lax.platform_dependent`); a wider dtype's never (a float64 truth's). The one
    owner of the choice (row 6302's finish)."""
    if jnp.dtype(dtype) != jnp.dtype(jnp.float32):
        return compute(flushing=False)
    within = launches.interpreting()
    if within is not None:
        return compute(flushing=within)
    return jax.lax.platform_dependent(cpu=lambda: compute(flushing=True),
                                      default=lambda: compute(flushing=False))


RESIDENT: contextvars.ContextVar[int] = _cache.outside_pricing(contextvars.ContextVar("resident", default=1))
"""The programs a multiprocessor holds at once of the launch being traced (`kernel`'s `resident`): its roles
raise their registers to that residency's share (`roles`)."""

MOVES: contextvars.ContextVar[bool] = _cache.outside_pricing(contextvars.ContextVar("moves", default=True))
"""Whether the launch being traced moves registers between its roles (`resources.RegisterModel.moves`): its
schedule raises and lowers them (`handoffs.Schedule.run`) where its consumers' need passes the program's
entry share, and leaves every warpgroup at that share otherwise."""

MOVED: contextvars.ContextVar[dict[int, set[str]] | None] = _cache.untraced(
    contextvars.ContextVar("moved", default=None))
"""The roles the launch being traced moves its warps' registers for, by the count each moves to, as its
schedule moves them (`handoffs.Schedule.run`), which its kernel's machine code names its roles by
(`sass.moved_roles`); None outside a launch's trace. Read by no trace (`dew._cache.untraced`)."""
