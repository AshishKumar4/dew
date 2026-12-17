"""Mamba's selective scan's route (`selective_scan`): its selector (`SELECTIVE`) between the recurrence
template's scan (`templates.recurrence.selective`) and the portable math, each product on the kernel the
selector gives it (`recurrence_chunk._per_product`)."""

import dataclasses
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from dew.layout import document_firsts
from dew.nn.precision import at_least_fp32, exact_products
from dew.nn.sharding import grouped_heads, manual_map, shard_shapes

from . import generation, recurrence_algebra as algebra, targets
from .chunked_launch import Forked
from .generation import INHERENT, Choice
from .recurrence_chunk import _per_product
from .selection import Kernel, Op, Requirement, select
from .templates import base, copies, report as launch_report, scan as block_scan


@dataclasses.dataclass(frozen=True)
class SelectiveCase:
    """A selective scan (Mamba's, `dew.nn.mixers.mamba.selective_scan`) as its selector reads it
    (`SELECTIVE`): whether a shard_map that checks varying axes holds its operands, its operands' dtype and
    its states' rows' (B's and C's, which the forward stages in `selective.STAGED`), its tokens, channels and
    states, whether the run's forms are the fast ones (its template forms its products whole in fp32
    whatever the run's precision), its device's instruction family (None off a GPU) and generation
    (`device`), the template bound to the call as each shard launches it (`call`), a shard's rows and
    whether the product is the training step's (`training`, `recurrence_chunk._per_product`'s): the cell a
    receipt declares (`cell`, `PORTABLE_CELLS`)."""

    varying: bool
    dtype: np.dtype
    state_dtypes: tuple[np.dtype, np.dtype]
    length: int
    channels: int
    states: int
    fast: bool
    family: str | None = None
    call: base.Call | None = None
    training: bool = False
    device: str | None = None
    rows: int = 1

    @property
    def cell(self) -> tuple[str | None, "SelectiveCell"]:
        """The call's cell (`selection.Celled`, `PORTABLE_CELLS`): its device's generation and what a
        launch's shard computes (`SelectiveCell`): a receipt routes the shapes it timed on the generation it
        timed them on, never another's."""
        return self.device, SelectiveCell(self.dtype.name, 'training' if self.training else 'forward',
                                          self.rows, self.length, self.channels, self.states)


class SelectiveCell(NamedTuple):
    """A selective scan's cell a receipt declares (`SelectiveCase.cell`): its operands' dtype, its product,
    and its rows, tokens, channels and states on a launch's shard."""

    dtype: str
    product: str
    rows: int
    length: int
    channels: int
    states: int


def _selective():
    """The template's selective scan (`templates.recurrence.selective`), its staging dtype (`STAGED`) read
    where a requirement asks."""
    from .templates.recurrence import selective

    return selective

TEMPLATE_DTYPES = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32))
"""The operand dtypes the selective template takes: its operands' and B's and C's alike."""

SELECTIVE_SUPPORTS: tuple[Requirement[SelectiveCase], ...] = (
    Requirement('varying', lambda case: not case.varying, "a checked shard_map's varying operands: the "
                "backward adds into refs, which no Mosaic GPU launch takes varying", row=INHERENT),
    Requirement('gpu', lambda case: case.family is not None,
                "no GPU of an instruction family the template's bundles cover: off one the template "
                "interprets, as the CPU suite runs it where a call names it", row=INHERENT, kind='measured'),
    Requirement('dtype', lambda case: case.dtype in TEMPLATE_DTYPES,
                lambda case: f"{case.dtype} operands; the template takes 16-bit and fp32 ones", row=INHERENT),
    Requirement('channels', lambda case: case.channels % block_scan.THREADS == 0,
                lambda case: f"{case.channels} channels, no whole number of the template's blocks of "
                             f"{block_scan.THREADS}", row='ledger 1300'),
    Requirement('state dtypes', lambda case: all(dtype in TEMPLATE_DTYPES for dtype in case.state_dtypes),
                lambda case: f"B's and C's {case.state_dtypes}, not {TEMPLATE_DTYPES}", row=INHERENT),
    Requirement('state rows',
                lambda case: copies.whole_rows(case.states, _selective().STAGED),
                lambda case: f"{case.states} states, B's and C's rows as the forward stages them "
                             f"({_selective().STAGED}) no whole number of a bulk copy's {copies.ROW_BYTES} "
                             "bytes, which its streams copy unpadded",
                row='ledger 1300'),
    Requirement('tokens', lambda case: case.length > 0, "a scan of no tokens", row=INHERENT, kind='handoff'),
    # The template forms its state and products in fp32 whatever its operands' storage.
    Requirement('precision', lambda case: exact_products(None, at_least_fp32(case.dtype)),
                "a dot algorithm the run declares that narrows the scan's products, which the template takes "
                "whole in fp32", row=INHERENT, kind='handoff'),
    # The accurate forms' compensated sums are the portable math's by design, the opt-in branch beside the
    # default's (the template's, at the reference's rounding): no template lifts it.
    Requirement('forms', lambda case: case.fast,
                "the run's accurate forms, whose sums the portable math compensates (row 1698); the template "
                "sums at mamba_ssm's rounding, the fast forms' bar", row=INHERENT, kind='measured'),
    # Last, its derivation the dearest: a config of the template holds the call's states and chunk.
    Requirement('launch', lambda case: case.call is not None and case.call.eligible('mosaic_gpu'),
                "no config of the template holds the call: its channel walk's states past a thread's "
                "registers, or its programs' shared memory past a block (`Selective.derived`)",
                row='ledger 1300'),
)
"""What the template's selective scan (`templates.recurrence.selective`) needs of a call: no caller's
`shard_map` that checks varying axes, a GPU of a family its bundles cover, 16-bit or fp32 operands, whole
blocks of channels, a token at least (a call shorter than a chunk, a decode step's, walks its own tokens
alone, `selective.Scan.tokens`), the run's fast forms, and a config its launches hold: its states as
many as its derivation fits a thread's registers and a block's shared memory. Off Hopper too, where it
outruns the portable scan in every cell, forward and training, but a B200's short calls a receipt timed
(`PORTABLE_CELLS`)."""

PORTABLE: Kernel[SelectiveCase] = Kernel('xla', (), generic=True)
"""The portable math's selective scan (`dew.nn.mixers.mamba.selective_scan`), the selector's fallback."""

DECODE_RECEIPT = "on a B200, by device time (REC-selective-decode-b200-r2), Mamba-1 2.8B's scan"
"""Where `PORTABLE_CELLS`' receipts measured."""

PORTABLE_CELLS: dict[tuple[str | None, SelectiveCell], tuple[Kernel[SelectiveCase], str]] = {
    ('sm100', SelectiveCell('bfloat16', 'forward', 8, 1, 5120, 16)): (
        PORTABLE, f"{DECODE_RECEIPT}: a decode step's one token 10 us against the template's 21, the kernel "
                  "6 of them, its padding to a chunk, its resets' broadcast and its output's slice XLA "
                  "launches of their own"),
    **{('sm100', SelectiveCell('bfloat16', 'training', 8, length, 5120, 16)): (
        PORTABLE, f"{DECODE_RECEIPT}: a training step of {length} tokens {portable} us against the "
                  "template's 0.9 ms, whose backward walks a whole block of its threads' tokens whatever the "
                  "call's length")
       for length, portable in ((1, 29), (8, 128), (16, 259), (32, 520))},
}
"""The cells, each a device generation and what a launch's shard computes (`SelectiveCase.cell`: a receipt
routes the shapes it timed on the generation it timed them on), where a receipt shows the portable math
faster than the template; every other call keeps the selector's order. From 8 tokens a B200's template
forward outran it (24 us against 34, 24 against 145 at 32)."""

SELECTIVE: Op[SelectiveCase] = Op(Choice.SELECTIVE_SCAN, (Kernel('mosaic_gpu', SELECTIVE_SUPPORTS), PORTABLE),
                                  declared=PORTABLE_CELLS)
"""The selective scan's selector: the recurrence template's scan (`templates.recurrence.selective`) where
it takes the call, else the portable math, and the portable math on the cells a receipt measured faster
(`PORTABLE_CELLS`)."""


def selective_kernel(x, A, B, C, call: base.Call | None = None, *, training: bool = False,
                     rows: int | None = None) -> str:
    """The kernel the selective scan's selector (`SELECTIVE`) gives a scan over `x` `[B, S, D]` with rates
    `A` `[D, N]` and states' rows `B`, `C` `[B, S, N]` on the target, the template bound to it as `call`
    (`selective_scan`'s), its training step's where `training`, a launch's shard `rows` of `x`'s (all where
    None), reported as its route."""
    from .templates import bundles

    # A GPU's family where a bundle claims it (consumer Blackwell's, mma.sync fed by TMA, has one; tcgen05
    # has none in a route yet).
    on_gpu = generation.backend() == 'gpu'
    bundled = on_gpu and bundles.of(generation.device_generation(), x.dtype) is not None
    family = targets.family(generation.device_generation()) if bundled else None
    case = SelectiveCase(varying=bool(jax.typeof(x).mat.varying), dtype=jnp.dtype(x.dtype),
                         state_dtypes=(jnp.dtype(jnp.result_type(B)), jnp.dtype(jnp.result_type(C))),
                         length=x.shape[1], channels=x.shape[-1], states=A.shape[-1],
                         fast=generation.numerics().forms == 'fast', family=family, call=call,
                         training=training, device=generation.device_generation() if on_gpu else None,
                         rows=x.shape[0] if rows is None else rows)
    return select(SELECTIVE, case).kernel


def selective_scan(x, dt, A, B, C, D, state, starts, *, portable: Callable, loads=None, stores=None,
                   held: int = 0, dt_bias=None):
    """Mamba's selective scan (`dew.nn.mixers.mamba.selective_scan`'s operands, `state` `[B, D, N]` or None)
    on the kernel its selector gives each product (`SELECTIVE`, `_per_product`): the recurrence template's
    scan, interpreted off a GPU (where a call names it), per shard of rows on a mesh (`manual_map`: B and C
    serve every channel, so the channels stay whole); or `portable(x, dt, A, B, C, D, state, starts)`,
    the portable math. A forked call (`loads`, `stores`, `held`, as `Chunk.loads` takes them, `state` `[B,
    S', D, N]` its table's given states) walks each document in place, taking its state up at its first
    token, on either: the template's walk over its table (`selective.Documents`) or the portable math's
    (`portable`'s `forked`); its final state is the row's last. With `dt_bias` `[D]`, `dt` is the step's
    pre-activation and the step `algebra.selective_step(dt, dt_bias)` (mamba_ssm's `delta_bias` with
    `delta_softplus`), which the template's walks form as they read it (`selective.Scan.stepped`: no fp32
    step in memory, row 15339) and the portable math and a forked walk before their scan.
    """
    forked = None
    if dt_bias is not None and loads is not None:
        # A forked walk takes its step formed.
        dt, dt_bias = algebra.selective_step(dt, dt_bias), None
    biased = dt_bias is not None
    if loads is not None:
        loads = jnp.asarray(loads, jnp.int32)
        forked = Forked(document_firsts(starts, loads.shape[1]), loads, jnp.asarray(stores, jnp.int32), None,
                        held)
    from .templates.recurrence import selective

    def launched(x, dt, A, B, C, D, bias, memory, starts, walked):
        # The template's launch on each shard of rows, from the state it enters (`memory`, None from a zero
        # state, which its launches lay none of: `selective.Scan.entering`): its operands, their placements
        # and `bound(*local)`, the template's arguments from a shard's own; a forked call's slots a row's
        # (`Forked.walked`).
        rows, _ = grouped_heads((*x.shape[:2], 1, x.shape[-1]), 1)
        three = P(rows, None, None)
        # A gradient's call as reverse mode runs it (`launch_report.pulling`), which its derivation reads.
        keywords = {'interpret': generation.backend() != 'gpu', 'training': launch_report.pulling()}
        if forked is not None:
            table = forked

            def opened(x, dt, A, B, C, D, state, *given):
                return (x, dt, A, B, C, D, state), {'forked': table.carrying(*given), **keywords}

            return ((x, dt, A, B, C, D, memory, *walked), (three, three, P(None, None), three, three, P(None),
                    P(rows, None, None, None), *table.specs(rows, None)), opened)
        # The step's bias, the state and the starts each an operand where the call gives it.
        given = {'bias': (bias, P(None)), 'state': (memory, three), 'starts': (starts, P(rows, None))}
        taken = {name: laid for name, laid in given.items() if laid[0] is not None}
        operands = (x, dt, A, B, C, D, *(value for value, _ in taken.values()))
        specs = (three, three, P(None, None), three, three, P(None), *(spec for _, spec in taken.values()))

        def bound(x, dt, A, B, C, D, *rest):
            local = dict.fromkeys(given) | dict(zip(taken, rest, strict=True))
            return ((x, dt, A, B, C, D, local['state'], local['starts']),
                    {'dt_bias': local['bias'], **keywords})

        return operands, specs, bound

    def run(kernel, x, dt, A, B, C, D, *rest):
        bias, (state, starts, *walked) = (rest[0], rest[1:]) if biased else (None, rest)
        if kernel != 'mosaic_gpu':
            laid = {} if forked is None else {'forked': forked.carrying(*walked)}
            step = dt if bias is None else algebra.selective_step(dt, bias)
            return portable(x, step, A, B, C, D, state, starts, **laid)
        operands, specs, bound = launched(x, dt, A, B, C, D, bias, state, starts, walked)

        def template(*local):
            arguments, keywords = bound(*local)
            return selective.SELECTIVE(*arguments, **keywords)

        return manual_map(template, specs, (specs[0], specs[0]))(*operands)

    walked = () if forked is None else forked.walked

    def kernel_of(product: str) -> str:
        # The template bound as each shard launches it, so the config its eligibility fits is the call's.
        operands, specs, bound = launched(x, dt, A, B, C, D, dt_bias, state, starts, walked)
        local = shard_shapes(operands, specs)
        arguments, keywords = bound(*local)
        return selective_kernel(x, A, B, C, base.call((selective.SELECTIVE,), *arguments, **keywords),
                                training=product == 'training', rows=local[0].shape[0])

    # A, D and the step's bias (operands 2, 5 and 6) are the call's parameters, the starts an operand.
    return _per_product(SELECTIVE.bound(kernel_of), run, x, dt, A, B, C, D, *((dt_bias,) if biased else ()),
                        state, starts, *walked, parameters=(2, 5, 6) if biased else (2, 5))
