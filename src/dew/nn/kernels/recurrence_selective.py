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
(`_rime_scan`)."""

import dataclasses
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from dew._rime import composites as _rime_composites, rows_dispatch as _rime_rows
from dew.layout import document_firsts
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.precision import at_least_fp32, exact_products
from dew.nn.sharding import grouped_heads, manual_map, varying, varying_like

from . import generation, recurrence_algebra as algebra
from .chunked_launch import Forked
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
    (`dt_bias`), whether it packs documents, whether it is forked (its documents' states a table's), and
    whether the run's forms are the fast ones."""

    varying: bool
    shape: tuple[int, ...]
    dtype: np.dtype
    step_dtype: np.dtype
    rows_dtype: np.dtype
    states: int
    biased: bool
    starts: bool
    forked: bool
    fast: bool

    def walk(self, sm: str) -> _rime_rows.ChannelWalk | None:
        """The channel walk for this shard on the target device."""
        io = _rime_rows.io_dtype_tag(self.dtype)
        step = _rime_rows.io_dtype_tag(self.step_dtype)
        rows = _rime_rows.io_dtype_tag(self.rows_dtype)
        if io is None or step is None or rows is None or len(self.shape) != 3 or 0 in self.shape:
            return None
        return _rime_rows.ChannelWalk(sm=sm, multiprocessors=_rime_rows.target_facts()[0], shape=self.shape,
                                      io_dtype=io, gate_dtype=step, rows_dtype=rows, states=self.states,
                                      biased=self.biased, starts=self.starts)


SELECTIVE_SUPPORTS: tuple[Requirement[SelectiveCase], ...] = (
    _varying(),
    Requirement('dtype', lambda case: all(dtype in DTYPES for dtype in (case.dtype, case.step_dtype,
                                                                         case.rows_dtype)),
                lambda case: f"{case.dtype} operands, a {case.step_dtype} step and {case.rows_dtype} rows; "
                             "the walk takes 16-bit and fp32 ones", row=INHERENT),
    Requirement('forked', lambda case: not case.forked,
                "a forked call, whose documents take their states up from a table, which the walk reads "
                "none of", row='ledger 20013', kind='handoff'),
    # The walk forms its states and products in fp32 whatever its operands' storage.
    Requirement('precision', lambda case: exact_products(None, at_least_fp32(case.dtype)),
                "a dot algorithm the run declares that narrows the scan's products, which the walk takes "
                "whole in fp32", row=INHERENT, kind='handoff'),
    # The accurate forms' compensated sums are the portable math's by design, the opt-in branch beside the
    # default's (the walk's, at the reference's rounding).
    Requirement('forms', lambda case: case.fast,
                "the run's accurate forms, whose sums the portable math compensates (row 1698); the walk "
                "sums at mamba_ssm's rounding, the fast forms' bar", row=INHERENT, kind='measured'),
)
"""What Rime's walk needs of a call: no forked documents, operands in dtypes it reads, walked a shard of rows
at a time on a mesh (`manual_map`), the run's declared products and its fast forms; its planner admits the
rest on the device's target (`RIME_SELECTIVE`)."""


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


def _rows_dtype(B, C) -> np.dtype:
    """The one dtype the walk reads B and C in: their promotion, which widens neither's values."""
    return jnp.dtype(jnp.result_type(B, C))


def _case(x, dt, A, B, C, *operands, biased: bool, starts, forked: bool) -> SelectiveCase:
    return SelectiveCase(bool(varying(x, dt, B, C, *operands)), x.shape, jnp.dtype(x.dtype),
                         jnp.dtype(dt.dtype), _rows_dtype(B, C), A.shape[-1], biased, starts is not None,
                         forked, generation.numerics().forms == 'fast')


def selective_kernel(x, dt, A, B, C, *operands, biased: bool = False, starts=None,
                     forked: bool = False) -> str:
    """The kernel `SELECTIVE` gives a scan over `x` `[B, S, D]` with rates `A` `[D, N]` and states' rows `B`,
    `C` `[B, S, N]` (`operands` the rest it reads), reported as its route."""
    case = _case(x, dt, A, B, C, *operands, biased=biased, starts=starts, forked=forked)
    return select(SELECTIVE, case).kernel


def selective_scan(x, dt, A, B, C, D, state, starts, *, portable: Callable, loads=None, stores=None,
                   held: int = 0, dt_bias=None):
    """Mamba's selective scan (`dew.nn.mixers.mamba.selective_scan`'s operands, `state` `[B, D, N]` or None)
    on the kernel its selector gives each product (`SELECTIVE`, `_per_product`): Rime's walk (`_rime_scan`),
    per shard of rows on a mesh (`manual_map`: B and C serve every channel, so the channels stay whole); or
    `portable(x, dt, A, B, C, D, state, starts)`, the portable math. A forked call (`loads`, `stores`, `held`,
    as `Chunk.loads` takes them, `state` `[B, S', D, N]` its table's given states) walks each document in
    place on the portable math's walk (`portable`'s `forked`), taking its state up at its first token; its
    final state is the row's last. With `dt_bias` `[D]`, `dt` is the step's pre-activation and the step
    `algebra.selective_step(dt, dt_bias)` (mamba_ssm's `delta_bias` with `delta_softplus`), which Rime's walk
    forms as it reads it and the portable math before its scan."""
    forked = None
    if loads is not None:
        loads = jnp.asarray(loads, jnp.int32)
        forked = Forked(document_firsts(starts, loads.shape[1]), loads, jnp.asarray(stores, jnp.int32), None,
                        held)
    biased = dt_bias is not None

    def walked(x, dt, A, B, C, D, state, *rest):
        # A shard's rows whole, its walk's span planned at their shape (`rows_dispatch.ChannelWalk.span`).
        bias, rest = (rest[0], rest[1:]) if biased else (None, rest)
        starts = jnp.asarray(rest[0], jnp.int32) if rest else None
        sm = _rime_rows.target_sm()
        case = _case(x, dt, A, B, C, biased=biased, starts=starts, forked=False)
        walk = None if sm is None else case.walk(sm)
        assert walk is not None, "Rime's walk runs where its planner admitted the call (`RIME_SELECTIVE`)"
        return _rime_scan(x, dt, A, B, C, D, state, bias, starts, walk, portable=portable)

    def run(kernel, x, dt, A, B, C, D, *rest):
        bias, (state, starts, *table) = (rest[0], rest[1:]) if biased else (None, rest)
        if kernel != 'rime':
            laid = {} if forked is None else {'forked': forked.carrying(*table)}
            step = dt if bias is None else algebra.selective_step(dt, bias)
            return portable(x, step, A, B, C, D, state, starts, **laid)
        rows, _ = grouped_heads((*x.shape[:2], 1, x.shape[-1]), 1)
        three = P(rows, None, None)
        rowed = _rows_dtype(B, C)
        # A zero state enters as the call's operands vary (`varying_like`), a checked map's rows.
        entering = (state.astype(jnp.float32) if state is not None
                    else varying_like(jnp.zeros((x.shape[0], x.shape[-1], A.shape[-1]), jnp.float32), x, dt))
        operands = (x, dt, A.astype(jnp.float32), B.astype(rowed), C.astype(rowed), D.astype(jnp.float32),
                    entering, *(() if bias is None else (bias.astype(jnp.float32),)),
                    *(() if starts is None else (starts,)))
        specs = (three, three, P(None, None), three, three, P(None), three,
                 *(() if bias is None else (P(None),)), *(() if starts is None else (P(rows, None),)))
        return manual_map(walked, specs, (three, three))(*operands)

    table = () if forked is None else forked.walked

    def kernel_of(product: str) -> str:
        return selective_kernel(x, dt, A, B, C, *table, biased=biased, starts=starts,
                                forked=forked is not None)

    # A, D and the step's bias (operands 2, 5 and 6) are the call's parameters, the starts an operand.
    return _per_product(SELECTIVE.bound(kernel_of), run, x, dt, A, B, C, D, *((dt_bias,) if biased else ()),
                        state, starts, *table, parameters=(2, 5, 6) if biased else (2, 5))


def _rime_scan(x, dt, A, B, C, D, state, bias, starts, walk: _rime_rows.ChannelWalk, *, portable: Callable):
    """`selective_scan` on Rime's walk, its reverse Rime's backward walk (`rime.selective_scan_bwd`) from the
    forward's spans' entering states, which the binder keeps between them (`Realization.forward`): `A` `[D,
    N]`, `D` and `bias` `[D]` fp32 (`bias` None, an unbiased step), `state` `[B, D, N]` fp32, `starts` `[B,
    S]` int32 or None. Training uses the reverse group's span to save entering states, while inference
    plans the whole shard. Rates, skip and bias gradients sum every row's and span's contribution."""
    group = walk.reverse_group(x.nbytes + dt.nbytes)
    rows, span_tokens = group.shape[0], group.span()

    def value(x, dt, A, B, C, D, state, bias, starts):
        return tuple(_rime_composites.selective_scan(x, dt, A, B, C, D, state, bias, starts,
                                                     span_tokens=walk.span())[:2])

    def forward(x, dt, A, B, C, D, state, bias, starts):
        out, final, entering = _rime_composites.selective_scan(x, dt, A, B, C, D, state, bias, starts,
                                                               span_tokens=span_tokens)
        return (out, final), entering

    def pulled(entering, operands, cotangents, live):
        # The walk's cotangents of the live leaves (`live`, of the operands' leaves: the starts, integers,
        # never are; an unbiased call has no bias leaf).
        x, dt, A, B, C, D, _, bias, starts = operands
        dy, dfinal = cotangents

        def reverse(group):
            x, dt, B, C, entering, dy, dfinal, starts = group
            return _rime_composites.selective_scan_bwd(
                x, dt, A, B, C, D, entering, dy, dfinal, bias, starts, span_tokens=span_tokens)

        inputs = (x, dt, B, C, entering, jnp.asarray(dy, x.dtype), jnp.asarray(dfinal, jnp.float32), starts)
        if rows == x.shape[0]:
            gradients = reverse(inputs)
        else:
            grouped = jax.tree.map(lambda a: a.reshape(-1, rows, *a.shape[1:]), inputs)
            gradients = jax.tree.map(lambda a: a.reshape(-1, *a.shape[2:]), jax.lax.map(reverse, grouped))
        dx, ddt, dA, dB, dC, dD, dstate, *dbias = gradients
        shares = [jnp.sum(share, axis=(0, 1)) for share in (dA, dD, *dbias)]
        formed = (dx, ddt, shares[0], dB, dC, shares[1], dstate, *shares[2:])
        return tuple(formed[index] for index in live)

    def meaning(x, dt, A, B, C, D, state, bias, starts):
        step = dt if bias is None else algebra.selective_step(dt, bias)
        return portable(x, step, A, B, C, D, state, starts)

    scanned = bind(Statement("test_the_selective_scan_holds_its_orders", meaning=meaning),
                   Realization(value, launch=True, forward=forward, pulled=pulled, primal=value))
    return scanned(x, dt, A, B, C, D, state, bias, starts)
