"""Mamba's selective scan's route (`selective_scan`): its selector (`SELECTIVE`) between Rime's selective walk
(`rime.selective_scan` and `_bwd`) and the portable math, each product on the kernel the selector gives it
(`recurrence_chunk._per_product`).

Rime's walk is a channel walk of each channel's `N` states (mamba_ssm's `selective_scan_fn`): its forward
walks each span of a row's tokens from the states its summaries join to, a thread a channel and its states
fp32 in registers, forming each token's step as it reads it (`softplus(dt + bias)` where the call gives the
bias, so no fp32 step reaches memory), and writes each token's output once in `x`'s dtype and each span's
entering states; its backward walks back from the final states' cotangent, recomputing each span's states
from them, and writes `dx` and the step's gradient once each, B's and C's summed over the channels in a fixed
order, and each span's share of the rates', the skip's and the bias's gradients, which the route sums
(`_rime_scan`). A forked call's walk (Rime's `WalkSlots`) runs each row in one span, its documents in place:
a document's first token takes its states up from the call's table, a given state or one an earlier
document left, and a storing document's last token leaves its own in its held slot; walked back, each
document's entering states' cotangent goes to the slot it took them from."""

import dataclasses
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from dew._rime import rows_dispatch as _rime_rows
from dew.layout import document_firsts
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.precision import at_least_fp32, exact_products
from dew.nn.sharding import shard_shapes, varying, varying_like

from . import generation, recurrence_algebra as algebra
from .diagonal import channel_plan, channel_spec, channel_walk, on_operands_mesh
from .forked_documents import Forked
from .generation import INHERENT, Choice
from .recurrence_chunk import _per_product, _varying
from .selection import Kernel, Op, Requirement, select

DTYPES = (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
"""The dtypes Rime's walk reads: its operands', its step's and B's and C's."""


@dataclasses.dataclass(frozen=True)
class SelectiveCase:
    """A selective scan (`dew.nn.mixers.mamba.selective_scan`'s) as its selector reads it (`SELECTIVE`):
    whether its operands vary over a mesh's manual axes, `x`'s shape `[B, T, C]` and dtype, its step's and its
    rows' (B's and C's, read in one dtype, their promotion), its states, whether its step is biased
    (`dt_bias`), whether its walk reads packed documents' starts, a forked call's table (`slots`: its given
    and held states, its documents' states a table's), and whether the run's forms are the fast ones."""

    varying: bool
    shape: tuple[int, ...]
    dtype: np.dtype
    step_dtype: np.dtype
    rows_dtype: np.dtype
    states: int
    biased: bool
    starts: bool
    slots: tuple[int, int] | None
    fast: bool

    def walk(self, sm: str) -> _rime_rows.ChannelWalk | None:
        """The channel walk for this shard on the target device."""
        io = _rime_rows.io_dtype_tag(self.dtype)
        step = _rime_rows.io_dtype_tag(self.step_dtype)
        rows = _rime_rows.io_dtype_tag(self.rows_dtype)
        if io is None or step is None or rows is None or len(self.shape) != 3 or 0 in self.shape:
            return None
        return _rime_rows.ChannelWalk(sm=sm, shape=self.shape,
                                      io_dtype=io, gate_dtype=step, rows_dtype=rows, states=self.states,
                                      biased=self.biased, starts=self.starts, slots=self.slots)


SELECTIVE_SUPPORTS: tuple[Requirement[SelectiveCase], ...] = (
    _varying(),
    Requirement('dtype', lambda case: all(dtype in DTYPES for dtype in (case.dtype, case.step_dtype,
                                                                         case.rows_dtype)),
                lambda case: f"{case.dtype} operands, a {case.step_dtype} step and {case.rows_dtype} rows; "
                             "the walk takes 16-bit and fp32 ones", row=INHERENT),
    # The walk forms its states and products in fp32 whatever its operands' storage.
    Requirement('precision', lambda case: exact_products(None, at_least_fp32(case.dtype)),
                "a dot algorithm the run declares that narrows the scan's products, which the walk takes "
                "whole in fp32", row=INHERENT, kind='handoff'),
    # The accurate forms' compensated sums are the portable math's by design, the opt-in branch beside the
    # default's (the walk's, at the reference's rounding): a call under them is the portable math's, a walk
    # named for it too, as the chunked launches hand theirs on (`recurrence_chunk._rime_forms`).
    Requirement('forms', lambda case: case.fast,
                "the run's accurate forms, whose sums the portable math compensates (row 1698); the walk "
                "sums at mamba_ssm's rounding, the fast forms' bar", row=INHERENT, kind='handoff'),
)
"""What Rime's walk needs of a call: operands in dtypes it reads, walked a shard of rows at a time on a mesh
(`manual_map`), the run's declared products and its fast forms; its planner admits the rest on the device's
target (`RIME_SELECTIVE`), a forked call's table included."""


def _rime_selective_declined(case: SelectiveCase, sm: str) -> str | None:
    """Why Rime's selective walk does not take `case` on `sm`; None where its planner takes the walk."""
    walk = case.walk(sm)
    if walk is None:
        return "no walk of Rime's lays the call's channels and states on this target"
    return walk.declined()


RIME_SELECTIVE = _rime_rows.rime_kernel(SELECTIVE_SUPPORTS, _rime_selective_declined, "selective walk")

PORTABLE: Kernel[SelectiveCase] = Kernel('xla', (), generic=True, portable=True)
"""The portable math's selective scan (`dew.nn.mixers.mamba.selective_scan`), the selector's fallback."""

SELECTIVE: Op[SelectiveCase] = Op(Choice.SELECTIVE_SCAN, (RIME_SELECTIVE, PORTABLE))
"""The selective scan's selector: Rime's walk where it takes the call, else the portable math."""


def state_spec(tokens: P) -> P:
    """A channel's states stay together, in the order [row, channel, state]."""
    return P(tokens[0], tokens[2], None)


def _rows_dtype(B, C, channels, axes: frozenset[str]) -> np.dtype:
    """A shared row needs a wide sum before the transpose narrows its gradient.
    An enclosing checked map has already taken its channel axes out of the
    logical rules. There, a row is shared on each axis the walk varies over
    and the row does not.
    """
    dtype = jnp.dtype(jnp.result_type(B, C))
    shared = channels is not None or (axes and axes != varying(B) & varying(C))
    return at_least_fp32(dtype) if shared else dtype


def _case(x, dt, A, B, C, *operands, biased: bool, starts, slots: tuple[int, int] | None,
          spec: P | None = None) -> SelectiveCase:
    # A forked call's walk reads its table's loads, never its documents' starts. Split as the walk's plan
    # splits it (`channel_plan` of `_named`), or as the rule table does inside an enclosing map.
    tokens = channel_spec(x, dt) if spec is None else spec
    local, = shard_shapes((x,), (tokens,))
    axes = varying(x, dt, A, B, C, starts, *operands)
    return SelectiveCase(bool(axes), local.shape, jnp.dtype(x.dtype),
                         jnp.dtype(dt.dtype), _rows_dtype(B, C, tokens[2], axes),
                         A.shape[-1], biased, starts is not None and slots is None, slots,
                         not generation.numerics().accurate)


def selective_scan(x, dt, A, B, C, D, state, starts, *, portable: Callable, loads=None, stores=None,
                   held: int = 0, dt_bias=None):
    """Mamba's selective scan (`dew.nn.mixers.mamba.selective_scan`'s operands, `state` `[B, D, N]` or None)
    on the kernel its selector gives each product (`SELECTIVE`, `_per_product`): Rime's walk (`_rime_scan`)
    or `portable(x, dt, A, B, C, D, state, starts)`, the portable math, either over each shard of the walk's
    rows and channels (`_named`, `channel_walk`: B and C serve every channel). A forked call (`loads`,
    `stores`, `held`, as `Chunk.loads` takes them, `state` `[B, S', D, N]` its table's given states) walks
    each document in place, taking its state up at its first token (Rime's forked walk through its tokens'
    slots, `Forked.tokens`, or the portable math's, `portable`'s `forked`); its final state is the row's
    last. With `dt_bias` `[D]`, `dt` is the step's pre-activation and the step `algebra.selective_step(dt,
    dt_bias)` (mamba_ssm's `delta_bias` with `delta_softplus`), which Rime's walk forms as it reads it and the
    portable math before its scan."""
    forked = None
    if loads is not None:
        loads = jnp.asarray(loads, jnp.int32)
        forked = Forked(document_firsts(starts, loads.shape[1]), loads, jnp.asarray(stores, jnp.int32), None,
                        held)
    biased = dt_bias is not None
    slots = None if forked is None else (state.shape[1], held)

    def walked(x, dt, A, B, C, D, state, *rest):
        # A shard's rows whole, its walk's span planned at their shape (`rows_dispatch.ChannelWalk.span`).
        bias, rest = (rest[0], rest[1:]) if biased else (None, rest)
        table = None if forked is None else forked.carrying(*rest)
        starts = None if table is not None or not rest else jnp.asarray(rest[0], jnp.int32)
        sm = _rime_rows.target_sm()
        case = _case(x, dt, A, B, C, biased=biased, starts=starts, slots=slots)
        walk = None if sm is None else case.walk(sm)
        assert walk is not None, "Rime's walk runs where its planner admitted the call (`RIME_SELECTIVE`)"
        return _rime_scan(x, dt, A, B, C, D, state, bias, starts, table, walk, portable=portable)

    def portably(x, dt, A, B, C, D, state, *rest):
        # A shard's rows and channels on the portable math, as Rime's walk takes them.
        bias, rest = (rest[0], rest[1:]) if biased else (None, rest)
        table = None if forked is None else forked.carrying(*rest)
        starts = None if table is not None or not rest else rest[0]
        step = dt if bias is None else algebra.selective_step(dt, bias)
        return portable(x, step, A, B, C, D, state, starts, **({} if table is None else {'forked': table}))

    table = () if forked is None else forked.walked
    named = _named(x, dt, A, B, C, D, dt_bias, state, starts, table, forked=forked is not None)

    def chosen_walk():
        plan = channel_plan(x, dt, *named)
        rows, _, channels = plan

        def run(kernel, x, dt, A, B, C, D, *rest):
            bias, (state, starts, *tables) = (rest[0], rest[1:]) if biased else (None, rest)
            carried = None if forked is None else forked.carrying(*tables)
            native = kernel == 'rime'

            def wide(value):
                # Rime's walk reads fp32 parameters and states; the portable math takes them as given.
                return value.astype(jnp.float32) if native else value

            shared, memory = P(rows, None, None), state_spec(plan)
            if carried is None:
                # A zero state enters, where none is given, as the call's operands vary (`varying_like`), a
                # checked map's rows.
                entering = wide(state) if state is not None else varying_like(
                    jnp.zeros((x.shape[0], x.shape[-1], A.shape[-1]),
                              jnp.float32 if native else at_least_fp32(x.dtype)), x, dt)
                laid, placed, entered = (() if starts is None else (starts,)), (P(rows, None),), memory
            else:
                # A forked call's given states the walk's table, its documents' slots their rows'.
                laid, placed = carried.walked, carried.specs(rows, None)
                entering, entered = wide(state), P(rows, None, channels, None)
            operands = (x, dt, wide(A), B, C, wide(D), entering, *(() if bias is None else (wide(bias),)),
                        *laid)
            specs = (plan, plan, P(channels, None), shared, shared, P(channels), entered,
                     *(() if bias is None else (P(channels),)), *placed[:len(laid)])
            # Either route walks a shard of the plan's rows and channels (row 21144: the rule table's map
            # alone gathered rows the documents split and walked every row on every device).
            return channel_walk(walked if native else portably, operands, specs, (plan, memory),
                                state if carried is None else None, portable=not native)

        # Cast before _per_product varies the operands alike. Its transpose
        # then reduces every share in the walk's row dtype before narrowing.
        case = _case(x, dt, A, B, C, D, state, dt_bias, *table, biased=biased, starts=starts, slots=slots,
                     spec=plan)
        rated = jnp.asarray(B, case.rows_dtype), jnp.asarray(C, case.rows_dtype)

        def kernel_of(product: str) -> str:
            return select(SELECTIVE, case).kernel

        # A, D and the step's bias (operands 2, 5 and 6) are the call's parameters, the starts an operand.
        return _per_product(SELECTIVE, SELECTIVE.bound(kernel_of), run, x, dt, A, *rated, D,
                            *((dt_bias,) if biased else ()), state, starts, *table,
                            parameters=(2, 5, 6) if biased else (2, 5))

    # On the mesh of whichever operand the plan reads an Explicit split of.
    return on_operands_mesh(chosen_walk, *(operand for operand, _ in named))


def _named(x, dt, A, B, C, D, bias, state, starts, table, *, forked: bool) -> list:
    """Each of the selective walk's operands beside its axes' walk dimensions (`channel_plan`): the inputs
    and steps by row, token and channel, the rates `[D, N]`, skip and step bias by channel, B and C (every
    channel's) by row and token, the state entering by row and channel (a forked call's table of given states
    `[B, S', D, N]` by row and channel too), the documents by row and token, and a forked call's walk tables
    by row: what its plan, its choice and either route read, and whose mesh they run on."""
    along = ("rows", "time", "channels")
    carried = ("rows", None, "channels", None) if forked else ("rows", "channels", None)
    return [(x, along), (dt, along), (A, ("channels", None)), (B, (*along[:2], None)),
            (C, (*along[:2], None)), (D, ("channels",)),
            *(() if bias is None else ((bias, ("channels",)),)),
            *(() if state is None else ((state, carried),)),
            *(() if starts is None else ((starts, along[:2]),)),
            *((each, ("rows",) + (None,) * (each.ndim - 1)) for each in table)]


def _forks(forked: Forked, length: int) -> jax.Array:
    """A forked call's forks table as Rime's walk reads it (`WalkSlots`), `[B, S, 2]` int32: each token's
    table slot loaded and held slot stored (`Forked.tokens`)."""
    loads, stores, _ = forked.tokens(length)
    return jnp.stack([loads, stores], axis=-1).astype(jnp.int32)


def _rime_scan(x, dt, A, B, C, D, state, bias, starts, forked, walk: _rime_rows.ChannelWalk, *,
               portable: Callable):
    """`selective_scan` on Rime's walk, its reverse Rime's backward walk (`rime.selective_scan_bwd`) from the
    forward's spans' entering states, which the binder keeps between them (`Realization.forward`): `A` `[D,
    N]`, `D` and `bias` `[D]` fp32 (`bias` None, an unbiased step), `state` `[B, D, N]` fp32, `starts` `[B,
    S]` int32 or None. Training uses the reverse group's span to save entering states, while inference
    plans the whole shard. Rates, skip and bias gradients sum every row's and span's contribution.
    A forked call's (`forked`, `Forked`) `state` is
    its given states `[B, S', D, N]`, its walk one span a row through its forks table (`_forks`), whose slots
    hold their states a row of channels each (`[B, S', N, D]`): the binder keeps the forward's held states,
    and the backward returns the given states' gradient in the state's."""
    from dew._rime.composites import walks as rime_walks

    group = walk.reverse_group(x.nbytes + dt.nbytes)
    rows, span_tokens = group.shape[0], group.span()

    def tabled(state, forked):
        return state if forked is None else jnp.swapaxes(state, -1, -2)

    def launched(x, dt, A, B, C, D, state, bias, starts, forked, *, stride=span_tokens):
        forks = None if forked is None else _forks(forked, x.shape[1])
        out, final, *kept = rime_walks.selective_scan(x, dt, A, B, C, D, tabled(state, forked), bias,
                                                      starts, forks, span_tokens=stride,
                                                      held=0 if forked is None else forked.held)
        return (out, final), (kept[0] if kept else None)

    def value(*operands):
        return launched(*operands, stride=walk.span())[0]

    def pulled(kept, operands, cotangents, live):
        # The walk's cotangents of the live leaves (`live`, of the operands' leaves: the starts and the forks,
        # integers, never are; an unbiased call has no bias leaf). The held states' gradient, the walk's own
        # sums, is no operand's.
        x, dt, A, B, C, D, state, bias, starts, forked = operands
        dy, dfinal = cotangents
        forks = None if forked is None else _forks(forked, x.shape[1])
        entering, held = (kept, None) if forked is None else (tabled(state, forked), kept)

        def reverse(group):
            x, dt, B, C, entering, dy, dfinal, starts, forks, held = group
            return rime_walks.selective_scan_bwd(
                x, dt, A, B, C, D, entering, dy, dfinal, bias, starts, forks, held, span_tokens=span_tokens)

        inputs = (x, dt, B, C, entering, jnp.asarray(dy, x.dtype), jnp.asarray(dfinal, jnp.float32),
                  starts, forks, held)
        if rows == x.shape[0]:
            gradients = reverse(inputs)
        else:
            grouped = jax.tree.map(lambda a: a.reshape(-1, rows, *a.shape[1:]), inputs)
            gradients = jax.tree.map(lambda a: a.reshape(-1, *a.shape[2:]), jax.lax.map(reverse, grouped))
        dx, ddt, dA, dB, dC, dD, dstate, *rest = gradients
        dstate = tabled(dstate, forked)
        shares = [jnp.sum(share, axis=(0, 1)) for share in (dA, dD, *rest[:int(bias is not None)])]
        formed = (dx, ddt, shares[0], dB, dC, shares[1], dstate, *shares[2:])
        return tuple(formed[index] for index in live)

    def meaning(x, dt, A, B, C, D, state, bias, starts, forked):
        step = dt if bias is None else algebra.selective_step(dt, bias)
        return portable(x, step, A, B, C, D, state, starts, **({} if forked is None else {'forked': forked}))

    scanned = bind(Statement("test_the_selective_scan_holds_its_orders", meaning=meaning),
                   Realization(value, launch=True, forward=launched, pulled=pulled, primal=value))
    return scanned(x, dt, A, B, C, D, state, bias, starts, forked)
