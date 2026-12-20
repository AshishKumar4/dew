"""Mamba's selective scan on the recurrence template's Mosaic GPU machinery (ledger 1300): a decay each
channel and state, `h_t = exp(dt_t A) h_{t-1} + dt_t x_t B_t`, `y_t = C_t . h_t + D x_t`
(`dew.nn.mixers.mamba`'s `selective_scan`), which no chunk product computes: the decay between two tokens
depends on the channel and the state together, so a chunk's pairs cost `C` times the scan's work.

The forward's program holds a row's block of `block` channels, one a thread of its consumer warpgroup, each
thread its channel's `N` states in registers, and walks the row's chunks in turn on its family's streams
(`Family.walk`: TMA rings on sm90, `emit_pipeline` on sm80), a chunk's tokens one by one, B and C staged in
fp32 (`STAGED`), its decays the hardware's `ex2.approx` as mamba_ssm's are, a forked call's libdevice's expf
(`Scan.approx_math`, row 14282). Its output is staged a token at a time and stored a chunk at a time; with
`entered`, each chunk's entering state too, which the backward starts its blocks from. The backward's program
takes a row's channel, a warpgroup's threads over a block of its tokens, each state scanned across them
(`templates.scan`), as mamba_ssm's backward does; or, at a call whose tokens a thread's registers hold and
where it prices below, a row's block of channels, a channel a thread, walking the call's tokens as the
forward does (`walked_backward`)."""

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import tokamax
from jax import lax
from jax._src.pallas.mosaic_gpu import core as plgpu_core
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew._devices import deterministic_ops_requested
from dew._rime import facts as cost
from dew._rime.facts import Stated
from dew.nn import derivative_kinds, derivatives, precision
from dew.nn.kernels import generation, launches, recurrence_algebra as algebra, targets, tuning
from dew.nn.kernels.chunked_launch import Forked, zero_padded
from dew.nn.kernels.templates import (
    base,
    emission,
    mosaic,
    refusals,
    resources,
    scan as block_scan,
    swizzling,
)
from dew.nn.kernels.templates.axes import whole
from dew.nn.kernels.templates.recurrence import mainloop

RESET_WIDTH = 32
"""The columns a row's resets take in their stream, every column the token's flag: the narrowest an int8 tile
both families stage (an sm80 stage swizzles 32 bytes at least, a TMA box takes 16)."""


@dataclasses.dataclass(frozen=True)
class Scan:
    """A selective scan's geometry: `rows` sequences of `length` tokens (a whole number of `chunk`s) of
    `channels` channels and `states` states each, `block` channels a program, on `family`'s Mosaic GPU
    mainloop (interpreted where `interpret`); `packed` where tokens reset their state (a document's first),
    `entered` where the entering state of each chunk opening a backward block (`block_positions`) is kept
    for the backward, which starts its blocks from them; the backward's tokens a thread and programs a
    multiprocessor (`backward_plan`); the launch tracing the forward (`launch_names.launch_digest`), whose
    name the backward's kernel carries too (`launch_names.relaunched`)."""

    rows: int
    length: int
    channels: int
    states: int
    chunk: int
    block: int
    family: mosaic.Family
    positions: int
    resident: int
    interpret: bool = False
    packed: bool = False
    entered: bool = False
    launch: str | None = None
    owned: bool = False
    """Whether the backward's programs own their partial sums, the run asking its reductions ordered
    (`backward`)."""
    count: int = 0
    """A forked call's given states a row (`Forked`; zero for none): its documents walked in place, each
    taking its state up from a slot of its table at its first token."""
    held: int = 0
    """A forked call's stored slots a row, each a document's final a later one takes up."""

    blocked: bool = False
    affine: bool = False
    native_io: bool = False
    stepped: bool = False
    """Whether the walks take the step's pre-activation and form the step as they read it, its bias the
    parameter tile's row past the skip (`algebra.selective_step_value`, `PARAMETER_ROWS`), as mamba_ssm's
    kernels take `delta_bias` with `delta_softplus`: no fp32 step in memory, its residual the pre-activation
    (row 15339)."""
    forward_resident: int = 1
    tokens: int | None = None
    """A call's own tokens where fewer than its chunk (a decode step's): the channel walk's forward walks them
    alone, the chunk's padding past them unwalked; None for a longer call, whose last chunk walks its
    padding's zero steps."""
    priced: bool = False
    """Whether a launch is traced to be priced (`Selective._forward_seconds`, `_backward_seconds`): the split
    forward's launch alone, its repair, which walks again the rare channels the ordinary flags and reads its
    flags alone where none is, left out (a count takes a branch its data decides at its most,
    `emitted.Choice`); the blocked backward's launch at the trace's top level."""
    entering: bool = True
    """Whether the call enters a given state, an operand of the forward's: without one every walk starts
    from zero in its registers, no zeros laid in memory for it."""
    walks_back: bool = False
    """Whether the backward walks a block of channels a program, a channel a thread, through the call's
    tokens (`walked_backward`), rather than a block of tokens a channel (`backward`)."""

    @property
    def reset(self) -> bool:
        """Whether the call's tokens carry resets, an operand of the launches that read them: a packed call's
        documents' first tokens, or a forked one's (`DocumentsBack`)."""
        return self.packed or self.forked

    @property
    def forked(self) -> bool:
        return self.count > 0

    @property
    def approx_math(self) -> bool:
        """Whether its launches compile with approx_math (`mosaic.compiler_params`), each decay's `exp`
        (`algebra.selective_decay`) the hardware's `ex2.approx` of `x log2(e)` whole, as mamba_ssm's `exp2f`
        under `--use_fast_math` is, the upstream an unforked call ports and is held to, run live (testing.md:
        a port held to its upstream, never asked for a precision its upstream lacks). A forked call has no
        upstream form and is held to the portable scan, whose decay is XLA's expf: its launches compile
        without, so Mosaic GPU lowers each decay to libdevice's expf (`ex2.approx` of a reduced argument, its
        integer part an exact power of two), where the whole argument's loses the portable scan's precision.
        Taken at every call, libdevice's decays would cost a step's time for precision mamba_ssm does not have
        (kernel-templates.md's Mamba1 precision, row 14282)."""
        return not self.forked

    @property
    def chunks(self) -> int:
        return self.length // self.chunk

    @property
    def opening(self) -> int:
        """The chunks a backward block takes, its first's entering state the forward keeps (`entered`)."""
        return block_positions(self.length, self.positions) // self.chunk

    @property
    def blocks(self) -> int:
        return self.channels // self.block


def _down(i):
    """A stream's step `i`: its view's `i`-th block of rows, the whole width."""
    return i, 0


UNROLLED = 8
"""The tokens a chunk's loop takes a turn: each token's step has too little independent work to hide its
latencies alone, and fewer or more a turn, or the whole chunk, lose more to their loop or registers than
they hide."""


PARAMETER_ROWS = 8
"""The rows a program's parameter tile takes past its rates: the skip's, then the step's bias
(`Scan.stepped`), padded to the 8-row tiles a stream's rows come in."""

STAGED = jnp.dtype(jnp.float32)
"""The dtype the forward stages `B` and `C` in, whatever the call's, XLA widening them once before the
launch: every thread reads each token's states of both, which in bf16 each of a program's threads would
widen alike, a share of its instructions a token and state, where fp32 doubles bytes small beside `x`'s and
`dt`'s (row 14282)."""


def forward_scratch(states: int, *, rates: bool = False) -> tuple:
    """The unforked blocked forward's shared memory (`blocked_forward`): its log block scan's warp scratch,
    one fp32 carried state per state dimension and, under the fast forms (`rates`), each state's rate in
    base 2, read once a channel."""
    values = plgpu.SMEM((states,), jnp.float32)
    return (block_scan.log_scratch(), values, *((plgpu.SMEM((states,), jnp.float32),) if rates else ()))


def forward_scope(family: mosaic.Family, chunk: int, states: int, dtypes: tuple,
                  packed: bool, *, blocked: bool = False, rates: bool = False,
                  entering: bool = True) -> resources.Scope:
    """`forward`'s shared memory by lifetime at `chunk` tokens (`forward_allocations`), its streams where the
    family states they live (`mainloop.allocation_scope`, `Family.lifetimes`), no reduction across warps."""
    if blocked:
        return resources.Scope(program=forward_scratch(states, rates=rates), reduces=False)
    streams, allocations = forward_allocations(family, chunk, block_scan.THREADS, states, dtypes, packed,
                                               entering=entering)
    return mainloop.allocation_scope(family, streams, allocations, reduces=False)


def forward_allocations(family: mosaic.Family, chunk: int, block: int, states: int, dtypes: tuple,
                        packed: bool, *, entering: bool = True) -> tuple[dict, tuple]:
    """`forward`'s shared memory at `chunk` tokens and `block` channels a program: its streams (a ring of two
    chunks of `x` and `dt` in `dtypes`' x and dt dtypes, `B` and `C` in fp32 (`STAGED`) and, `packed`, the
    resets; the parameters and, `entering`, the entering state once) and its output chunk and state row,
    which `Selective` sizes its chunk by (`resources.shared_bytes`)."""
    x_dtype, dt_dtype = dtypes
    blocks = {"x": ((chunk, block), x_dtype), "dt": ((chunk, block), dt_dtype),
              "b": ((chunk, states), STAGED), "c": ((chunk, states), STAGED)}
    if packed:
        blocks["resets"] = ((chunk, RESET_WIDTH), jnp.int8)
    once = {"parameters": ((states + PARAMETER_ROWS, block), jnp.float32)}
    if entering:
        once["entering"] = ((states, block), jnp.float32)
    # Each tile read a row at a time, at a traced row: staged plain (`swizzling.UNSWIZZLED`).
    streams = {"walked": family.streams(blocks, 2, 1, swizzles=dict.fromkeys(blocks, swizzling.UNSWIZZLED)),
               "once": family.streams(once, 1, 1, swizzles=dict.fromkeys(once, swizzling.UNSWIZZLED))}
    return streams, (plgpu.SMEM((chunk, block), x_dtype), plgpu.SMEM((block,), jnp.float32))


def _optional(refs, *present: bool) -> tuple:
    """A launch's leading optional refs in `refs`, in order, each None where its operand is absent
    (`present`), then the refs after them: an entry's view of the operands its launch passes
    (`_present`)."""
    taken = []
    for here in present:
        taken.append(refs[0] if here else None)
        refs = refs[1:] if here else refs
    return (*taken, refs)


def _present(*operands) -> tuple:
    """The operands of `operands` a launch takes, those not None (`_optional` its entry's view)."""
    return tuple(operand for operand in operands if operand is not None)


def _slot_at(row, slot, slots: int):
    """Row `row`'s slot `slot` of its `slots`, in range: one-based, a given slot's a chunk's load
    (`Chunk.loads`, `slots` `Scan.count`), a stored slot's a store or a load past the given slots
    less their count (`slots` `Scan.held`)."""
    return row * slots + jnp.clip(slot - 1, 0, slots - 1)


def _entered(scan: Scan, row, load, given, stored):
    """The state a document taking slot `load` up enters, every leaf of it (`given(at)`, `stored(at)` its
    given and stored slots' at a slot's index): a given slot's, past the given slots a stored one's, and a
    zero state where `load` is zero. The forward's and the backward's one reading of a chunk's table, each
    leaf selected on the scalar `load` as a splat (`mosaic.selected`)."""
    state = given(_slot_at(row, load, scan.count))
    if scan.held:
        state = mosaic.selected(load > scan.count, stored(_slot_at(row, load - scan.count, scan.held)), state)
    return mosaic.selected(load > 0, state, jax.tree.map(jnp.zeros_like, state))


@dataclasses.dataclass(frozen=True)
class Documents:
    """A forked call's documents as a forward program walks its row (`Scan.forked`; kernel-templates.md
    section 3): before a document's first token (`Forked.tokens`' loads: one-based, zero a zero state, -1
    none, the token continuing the state before it), its state the table's slot's, given or stored by an
    earlier document of the row; after a storing document's last token (its stores), its state written to
    the row's stored slot, which a later token of the same program reads back (`Family.kept`). The program's
    columns of each slot's `[N, D]` state, a vector a state."""

    scan: Scan
    given: Any
    loads: Any
    stores: Any
    stored: Any
    """The row's stored slots (None where its documents store none, `Scan.held`)."""
    row: jax.Array
    columns: object
    family: mosaic.Family

    def _slot(self, ref, base) -> list:
        return [ref[base, n, self.columns] for n in range(self.scan.states)]

    def taken(self, position, h) -> list:
        """The state token `position` enters: `h`, or where it begins a document, its slot's (`_entered`)."""
        load = self.loads[self.row, position]
        def take():
            return _entered(self.scan, self.row, load, functools.partial(self._slot, self.given),
                            functools.partial(self._slot, self.stored))

        return lax.cond(load >= 0, take, lambda: list(h))

    def kept(self, position, h, *, smem) -> None:
        """Token `position`'s state `h` written to its stored slot where it ends a storing document."""
        stored = self.stored
        if stored is None:
            return
        slot = self.stores[self.row, position]

        @pl.when(slot > 0)
        def _():
            base = _slot_at(self.row, slot, self.scan.held)
            self.family.kept(list(h), [stored.at[base, n, self.columns] for n in range(self.scan.states)],
                             self.scan.interpret, smem=smem)


def token_stage(h: list, rates: list, b_of: Callable[[int], jax.Array], step, value, kept) -> list:
    """Each state's update by a token of the selective scan (`algebra.selective_token`) after its decay
    (`algebra.selective_decay`): `h` and `rates` a list a state, `b_of(n)` state `n`'s B at the token (a
    scalar), `kept` the token's document mask or None."""
    decays = [algebra.selective_decay(step, rate, kept) for rate in rates]
    return algebra.selective_token(h, decays, step * value, [b_of(n) for n in range(len(h))])


@tuning.lowered_once(("scan",))
def forward(x, dt, b, c, parameters, state, resets, scan: Scan, table: tuple = ()):
    """The scan's outputs from padded operands: `x`, `dt` `[R, T, D]`, `b`, `c` `[R, T, N]`, `parameters`
    `[N + PARAMETER_ROWS, D]` fp32 (the rates `A` transposed, then the skip `D`), `state` `[R, N, D]`
    fp32 (None from a zero state, `Scan.entering`) and `resets` `[R, T, RESET_WIDTH]` int8 (a token's flag
    in every column; None unless `scan.packed`). Returns `y` `[R, T, D]` in `x`'s dtype, the final state
    `[R, N, D]` fp32, with `scan.entered` the entering state of each chunk opening a backward block
    `[R, chunks / opening, N, D]` fp32 (`Scan.opening`; None without): every chunk's kept 64 times what
    2048-token blocks of 32-token chunks read (4.3 GB at Falcon 7B's step, 2970); and a forked call's
    stored slots `[R * held, N, D]` fp32 (None without). A forked call's `table` (`scan.forked`) is its given
    states `[R * count, N, D]` fp32 and the slot each token takes up and stores (`Forked.tokens`' loads and
    stores `[R, T]`), the walk from a zero state."""
    family, chunk, block, states = scan.family, scan.chunk, scan.block, scan.states
    # B and C staged as every thread reads them (`STAGED`), each thread a token's every state of both.
    b, c = b.astype(STAGED), c.astype(STAGED)
    streams, allocations = forward_allocations(family, chunk, block, states, (x.dtype, dt.dtype), scan.packed,
                                               entering=scan.entering)
    out_type = [jax.ShapeDtypeStruct(x.shape, x.dtype),
                jax.ShapeDtypeStruct((scan.rows, states, scan.channels), jnp.float32)]
    if scan.entered:
        kept = -(-scan.chunks // scan.opening)
        out_type.append(jax.ShapeDtypeStruct((scan.rows, kept, states, scan.channels), jnp.float32))
    if scan.held:
        out_type.append(jax.ShapeDtypeStruct((scan.rows * scan.held, states, scan.channels), jnp.float32))

    def entry(x_ref, dt_ref, b_ref, c_ref, parameters_ref, *refs):
        state_ref, resets_ref, refs = _optional(refs, scan.entering, scan.packed)
        table_refs, (y_ref, final_ref, *outputs) = ((refs[:3], refs[3:]) if scan.forked else ((), refs))
        entered_ref = outputs[:1] if scan.entered else []
        stored_ref = outputs[-1] if scan.held else None
        row, part = lax.axis_index("rows"), lax.axis_index("blocks")
        columns = pl.ds(part * block, block)
        documents = (Documents(scan, *table_refs, stored=stored_ref, row=row, columns=columns, family=family)
                     if scan.forked else None)
        # Each view the program's own columns, its steps down its rows (an sm80 pipeline's index map takes
        # no traced block index).
        views = {"x": (x_ref.at[row, :, columns], _down), "dt": (dt_ref.at[row, :, columns], _down),
                 "b": (b_ref.at[row], _down), "c": (c_ref.at[row], _down)}
        if scan.packed:
            views["resets"] = (resets_ref.at[row], _down)
        once_views = {"parameters": (parameters_ref.at[:, columns], _down),
                      **({"entering": (state_ref.at[row, :, columns], _down)} if scan.entering else {})}

        def body(staged, *, streams):
            out_smem, state_smem = staged
            walked = family.opened(streams["walked"], views)
            given = family.opened(streams["once"], once_views)

            def consumer(wg):
                def taken(_index, slots, carry, accumulators):
                    # The state entered, else the carry's zeros the walk starts from.
                    parameters = slots["parameters"]
                    entered = [slots["entering"][n, :] for n in range(states)] if scan.entering else carry[3]
                    return ([parameters[n, :] for n in range(states)], parameters[states, :],
                            parameters[states + 1, :], entered), accumulators

                vector = jnp.zeros((block,), jnp.float32)
                (rates, skip, bias, h0), _ = family.walk(
                    family.fed(given, once_views, 0, 1, wg), ((taken, 0, 1),),
                    ([vector] * states, vector, vector, [vector] * states), (), scan.interpret)

                def step(index, slots, h, accumulators):
                    if documents is not None:
                        # A document beginning at the chunk's first token, its state the one the backward's
                        # block opening here keeps.
                        h = documents.taken(index * chunk, h)
                    if scan.entered:
                        @pl.when(index % scan.opening == 0)
                        def _():
                            kept = index // scan.opening
                            family.stored(list(h), [entered_ref[0].at[row, kept, n, columns]
                                                    for n in range(states)], smem=state_smem)
                    xs, dts, bs, cs = (slots[name] for name in ("x", "dt", "b", "c"))
                    resets = slots["resets"] if scan.packed else None

                    def token(t, h):
                        if documents is not None:
                            h = documents.taken(index * chunk + t, h)
                        step_ = (algebra.selective_step_value(dts[t, :], bias) if scan.stepped
                                 else dts[t, :].astype(jnp.float32))
                        value = xs[t, :].astype(jnp.float32)
                        kept = None if resets is None else 1.0 - resets[t, 0].astype(jnp.float32)
                        h = token_stage(h, rates, lambda n: bs[t, n], step_, value, kept)
                        c = [cs[t, n] for n in range(states)]
                        read = algebra.selective_read(h, c, skip, value)
                        out_smem[t, :] = read.astype(out_smem.dtype)
                        if documents is not None:
                            documents.kept(index * chunk + t, h, smem=state_smem)
                        return h

                    h = lax.fori_loop(0, chunk if scan.tokens is None else scan.tokens, token, h,
                                      unroll=UNROLLED)
                    family.stored([out_smem[...]], [y_ref.at[row, pl.ds(index * chunk, chunk), columns]],
                                  smem=out_smem)
                    return h, accumulators

                h, _ = family.walk(family.fed(walked, views, 0, scan.chunks, wg), ((step, 0, scan.chunks),),
                                   h0, (), scan.interpret)
                family.stored(list(h), [final_ref.at[row, n, columns] for n in range(states)],
                              smem=state_smem)
                family.store_wait(0)

            def producer():
                family.stream(given, once_views, 0, 1)
                family.stream(walked, views, 0, scan.chunks)

            family.scheduled(1, consumer, producer)

        family.scoped(body, allocations, streams=streams)

    entry.__name__ = "selective_scan"
    # Priced, its work counted from its emission over the chunks each program walks (`Selective._split`).
    priced = Stated(scan.rows * scan.blocks * scan.chunks) if scan.priced else None
    launched = family.kernel(entry, out_type=tuple(out_type), grid=(scan.rows, scan.blocks),
                             grid_names=("rows", "blocks"), consumers=1, interpret=scan.interpret,
                             approx_math=scan.approx_math, name="selective_scan", cost=priced)
    assert (state is not None) == scan.entering and (resets is not None) == scan.packed, scan
    outs = launched(x, dt, b, c, parameters, *_present(state, resets), *table)
    if not scan.entered:
        outs = (*outs[:2], None, *outs[2:])
    return tuple(outs) if scan.held else (*outs, None)


FORWARD_CARRIED = ("x", "dt", "small_hi", "small_lo", "big_hi", "big_lo")
"""Token vectors a blocked forward thread carries across its rolled state loop (`blocked_forward`), plus one
for document resets (`packed`)."""

FORWARD_STATE = ("B", "decay", "write", "state")
"""Token vectors held inside one state turn of `blocked_forward` beside `FORWARD_CARRIED` (`C` loads after
the scan, never overlapping `B`)."""

FORWARD_SCALARS = {"addresses": 16, "block scan": 8, "state loop": 8}
"""Scalar registers `blocked_forward` holds beside its token vectors."""


def forward_registers(positions: int, *, packed: bool = False) -> int:
    """Registers a `blocked_forward` thread holds at `positions` tokens a thread."""
    vectors = len(FORWARD_CARRIED) + len(FORWARD_STATE) + int(packed)
    return vectors * positions + sum(FORWARD_SCALARS.values()) + resources.CONTROL_REGISTERS


WALK_STATE = ("state", "rate", "decay")
"""The fp32 words a thread of the channel walk's forward holds a state (`forward`): the state it carries and
its rate, read once a program, and a token's decay, formed for every state before the token's update
(`token_stage`); its C each state's in turn as its read sums them (`algebra.selective_read`)."""

WALK_SCALARS = {"addresses": 16, "token": 16, "loops": 8}
"""The registers a thread of the channel walk's forward holds beside its states' words: its refs' addresses,
a token's step, value, read and kept mask with the skip and bias, and its loops' indices. With the states'
words they bound ptxas's need from above where it was compiled: 107 to 212 registers at 16 to 64 states on
an A100 (2.2 a state), 64 states spill-free on an H100 and a B200, which spilled at 96."""


def walk_registers(states: int) -> int:
    """The registers a thread of the channel walk's forward holds at `states` states (`WALK_STATE` a state,
    `WALK_SCALARS` and a thread's control): past a thread's registers it spills, so `Selective.derived` takes
    no config that walks them."""
    return len(WALK_STATE) * states + sum(WALK_SCALARS.values()) + resources.CONTROL_REGISTERS


def forward_programs(positions: int, target: targets.GpuTarget, *, packed: bool = False) -> int:
    """Resident programs per multiprocessor for `blocked_forward` at `positions` tokens a thread."""
    return max(1, backward_programs(forward_registers(positions, packed=packed), target))

REPAIRED = 64
"""The channels a repair program of the split forward checks the flags of (`blocked_forward`): a flagged
channel walked again whole, the rest its byte flags read alone, so an ordinary call's repair launch is a
grid this many times smaller than the forward's, not a program a channel."""


def _odd_sum(a, b):
    """`a + b` rounded to odd (its error's sign stepping an even result's last bit), so a later addition of a
    smaller term rounds once without a tie drifting."""
    total, error = precision.two_sum(a, b)
    bits, error_bits = (lax.bitcast_convert_type(v, jnp.int32) for v in (total, error))
    finite = (bits & jnp.int32(0x7F800000)) != jnp.int32(0x7F800000)
    even = ((bits & 1) == 0) & (error != 0.) & (total != 0.) & finite
    step = jnp.where((bits >= 0) == (error_bits >= 0), jnp.int32(1), jnp.int32(-1))
    return lax.bitcast_convert_type(jnp.where(even, bits + step, bits), jnp.float32)


def _compensated(pair, addend):
    """`pair` `(sum, compensation)` with `addend` added (Knuth's TwoSum, `precision.two_sum`)."""
    total, error = precision.two_sum(pair[0], addend)
    return total, pair[1] + error


@dataclasses.dataclass(frozen=True)
class _BlockedChannel:
    """One channel's walk of a `blocked_forward` program, as its blocks read it: the scan, the row and
    channel, the forward block's and the backward's opening tokens (`positions`, `opening`, `opens` of the
    one a block), the threads' layout and the program's refs (`entered` None where no state is kept, `rates`
    the native rates' scratch under `Scan.native_io`)."""

    scan: Scan
    row: Any
    channel: Any
    positions: int
    opening: int
    opens: int
    layout: Any
    refs: dict

    def load(self, ref):
        return plgpu.load(ref, layout=self.layout, optimized=False).astype(jnp.float32)

    def entered(self, k, n, value, at=None) -> None:
        """The state each backward block opens with (`Scan.opening`), the forward block's first where `at` is
        None, else its states' at the end of each opening before the next."""
        entered_ref = self.refs["entered"]
        if entered_ref is None:
            return
        if at is None:
            entered_ref[self.row, k * self.opens, n, self.channel] = value
            return
        for offset in range(1, self.opens):
            dest = entered_ref.at[self.row, k * self.opens + offset, n, self.channel]
            block_scan.checkpoint(at, offset * self.opening - 1, dest, interpret=self.scan.interpret)


def _blocked_ordinary(walk: _BlockedChannel, k, span, xs, dts, kept, skip):
    """A block's outputs in mamba_ssm's order: delta u once, then each state's B times it and exp2 of the
    step times the rate in base 2; SSMScanOp's float2 pairs scanned, the readout D x then h_n C_n in ascending
    state order."""
    scan, refs, row, channel = walk.scan, walk.refs, walk.row, walk.channel
    carried, exchanged, interpret = refs["carried"], refs["exchanged"], scan.interpret
    written = dts * xs

    def token_state(n, y):
        entering = carried[n]
        walk.entered(k, n, entering)
        if scan.native_io:
            a = jnp.exp2(dts * refs["rates"][0][n])
            a = a if kept is None else jnp.where(kept, a, 0.)
        else:
            a = _release_decay(dts, refs["parameters"][n, channel], kept)
        write = written * walk.load(refs["b"].at[row, n, span])
        if scan.native_io:
            values = block_scan.release_states(a, write, entering, exchanged, interpret=interpret)
            block_scan.checkpoint(values, walk.positions - 1, carried.at[n], interpret=interpret)
        else:
            values, carried[n] = block_scan.linear_scan(a, write, entering, exchanged, interpret=interpret)
        walk.entered(k, n, None, values)
        return y + values * walk.load(refs["c"].at[row, n, span])

    return lax.fori_loop(0, scan.states, token_state, skip * xs)


def _bucketed(sums, term):
    """`sums`' two compensated buckets with `term` added: |term| past 2^110 into a 2^-16-scaled bucket, each
    bucket compensated, so cancelling +-2^127 and bf16's [2^25, 1, -2^25, -1] sums stay exact."""
    big = jnp.abs(term) > jnp.float32(2.0 ** 110)
    return (_compensated(sums[0], jnp.where(big, 0., term)),
            _compensated(sums[1], jnp.where(big, term * jnp.float32(2.0 ** -16), 0.)))


def _bucket_total(sums):
    """The readout's sum of `_bucketed`'s two buckets, the small one scaled down into the big's frame where
    the big one holds a term past 2^110."""
    (small_hi, small_lo), (big_hi, big_lo) = sums
    down, up = jnp.float32(2.0 ** -16), jnp.float32(2.0 ** 16)
    tiny = jnp.float32(jnp.finfo(jnp.float32).smallest_subnormal)
    scaled = small_hi * down
    vanished = (small_hi != 0.) & (scaled == 0.)
    scaled = jnp.where(vanished, jnp.where(small_hi > 0., tiny, -tiny), scaled)
    low_hi, low_error = precision.two_sum(big_lo, scaled)
    low = _odd_sum(low_hi, _odd_sum(low_error, small_lo * down))
    high, high_error = precision.two_sum(big_hi * up, small_hi)
    high_low = _odd_sum(_odd_sum(big_lo * up, small_lo), high_error)
    return jnp.where(jnp.abs(big_hi) > jnp.float32(2.0 ** 110), (big_hi + low) * up, high + high_low)


def _blocked_exceptional(walk: _BlockedChannel, k, span, xs, dts, kept, skip):
    """A block's outputs in the exceptional log form (`block_scan.log_states`), each state's readout term
    summed into compensated buckets (`_bucketed`, `_bucket_total`)."""
    scan, refs, row, channel = walk.scan, walk.refs, walk.row, walk.channel
    carried, exchanged, interpret = refs["carried"], refs["exchanged"], scan.interpret

    def state_step(n, sums):
        log_d = dts * refs["parameters"][n, channel]
        if kept is not None:
            log_d = jnp.where(kept, log_d, jnp.float32(-1e9))
        written = dts * xs * walk.load(refs["b"].at[row, n, span])
        entering = carried[n]
        walk.entered(k, n, entering)
        h = block_scan.log_states(log_d, written, entering, exchanged, final_ref=carried.at[n],
                                  interpret=interpret)
        walk.entered(k, n, None, h)
        return _bucketed(sums, h * walk.load(refs["c"].at[row, n, span]))

    zeros = jnp.zeros((walk.positions,), jnp.float32)
    sums = lax.fori_loop(0, scan.states, state_step, ((zeros, zeros), (zeros, zeros)))
    mosaic.synced(interpret)
    return _bucket_total(sums) + skip * xs


def _blocked_walk(walk: _BlockedChannel, blocks: int, *, repair: bool) -> None:
    """`walk`'s channel through its row's blocks: each block's outputs ordinary, exceptional where its range
    flags it or a repair walks it, flagged where the native ordinary's are not finite."""
    scan, refs, row, channel = walk.scan, walk.refs, walk.row, walk.channel
    states, parameters, carried, interpret = scan.states, refs["parameters"], refs["carried"], scan.interpret
    skip = parameters[states, channel]
    bias = parameters[states + 1, channel] if scan.stepped else None
    y_ref, range_ref, flags_ref = refs["y"], refs["range"], refs["flags"]

    def block(k, carry):
        span = pl.ds(k * walk.positions, walk.positions)
        xs, dts = walk.load(refs["x"].at[row, channel, span]), walk.load(refs["dt"].at[row, channel, span])
        if scan.stepped:
            dts = algebra.selective_step_value(dts, bias)
        kept = walk.load(refs["resets"].at[row, span]) == 0 if scan.packed else None
        arguments = (walk, k, span, xs, dts, kept, skip)
        if repair:
            y = _blocked_exceptional(*arguments)
        elif scan.native_io:
            y = _blocked_ordinary(*arguments)
            finite = jnp.all(jnp.isfinite(y.astype(y_ref.dtype)))
            flags_ref[row, channel, k] = (~finite).astype(jnp.int8)
        else:
            y = (_blocked_exceptional(*arguments) if range_ref is None else
                 lax.cond(range_ref[row, channel, k] != 0, lambda: _blocked_exceptional(*arguments),
                          lambda: _blocked_ordinary(*arguments)))
        block_scan.owned_store(y_ref.at[row, channel, span], y.astype(y_ref.dtype))
        return carry

    for n in range(states):
        carried[n] = jnp.float32(0.0) if refs["state"] is None else refs["state"][row, n, channel]
        if scan.native_io and not repair:
            refs["rates"][0][n] = parameters[n, channel] * jnp.float32(math.log2(math.e))
    if scan.native_io:
        mosaic.synced(interpret)
    lax.fori_loop(0, blocks, block, None)
    for n in range(states):
        refs["final"][row, n, channel] = carried[n]


@tuning.lowered_once(("scan",))
def blocked_forward(x, dt, b, c, parameters, state, resets, scan: Scan, ranges=None):
    """Unforked selective scan forward over channels-leading operands, as mamba_ssm's selective_scan_fwd
    takes them (`x`, `dt` `[R, D, T]`, `b`, `c` `[R, N, T]`, `parameters` `[N + PARAMETER_ROWS, D]` fp32,
    `state` `[R, N, D]` fp32 or None from a zero state, `resets` `[R, T]` int8 or None unpacked), `T`
    padded to its blocks (`split_blocks`):
    one warpgroup per `(row, channel)`, its threads each a run of consecutive tokens, to match `backward`'s
    layout and fill every SM (row 7878). Under the fast forms (`scan.native_io`) the ordinary program holds
    the float2 scan alone and flags each block whose output is not finite; a repair program
    (`REPAIRED`) walks the flagged channels again in the exceptional log form, in place. Returns `(y [R, D,
    T], final [R, N, D] fp32, entered [R, blocks, N, D] fp32 or None, flags [R, D, blocks] int8 or None)`."""
    rows, channels, length, states = scan.rows, scan.channels, scan.length, scan.states
    split = split_blocks(length, scan.positions, affine=scan.affine)
    assert split.padded == length, (split, length)
    assert (state is not None) == scan.entering and (resets is not None) == scan.packed, scan
    operands = _present(state, resets, ranges)
    positions, opening, opens = split.forward, split.opening, split.opens
    blocks = length // positions
    repaired = math.gcd(channels, REPAIRED)
    interpret = scan.interpret
    layout = block_scan.blocked(positions)
    out_type = [jax.ShapeDtypeStruct(x.shape, x.dtype),
                jax.ShapeDtypeStruct((rows, states, channels), jnp.float32)]
    if scan.entered:
        out_type.append(jax.ShapeDtypeStruct((rows, blocks * opens, states, channels), jnp.float32))
    if scan.native_io:
        out_type.append(jax.ShapeDtypeStruct((rows, channels, blocks), jnp.int8))

    def entry(x_ref, dt_ref, b_ref, c_ref, parameters_ref, *refs, repair=False):
        state_ref, resets_ref, range_ref, refs = _optional(refs, scan.entering, scan.packed,
                                                           ranges is not None)
        y_ref, final_ref, *refs = refs
        entered_ref, refs = (refs[0], refs[1:]) if scan.entered else (None, refs)
        flags_ref, refs = (refs[0], refs[1:]) if scan.native_io else (None, refs)
        exchanged, carried, *rates = refs
        row = lax.axis_index("rows")
        named = {"x": x_ref, "dt": dt_ref, "b": b_ref, "c": c_ref, "parameters": parameters_ref,
                 "state": state_ref, "resets": resets_ref, "range": range_ref, "y": y_ref, "final": final_ref,
                 "entered": entered_ref, "flags": flags_ref, "exchanged": exchanged, "carried": carried,
                 "rates": rates}

        def walk(channel):
            _blocked_walk(_BlockedChannel(scan, row, channel, positions, opening, opens, layout, named),
                          blocks, repair=repair)

        if not repair:
            walk(lax.axis_index("channels"))
            return
        assert flags_ref is not None, "a repair reads the ordinary program's flags (`Scan.native_io`)"
        first = lax.axis_index("channels") * repaired

        def checked(i, carry):
            channel = first + i
            flagged = functools.reduce(jnp.logical_or,
                                       [flags_ref[row, channel, k] != 0 for k in range(blocks)])
            # Priced, the flag reads alone: a walk again only for a flagged channel, none at a well-scaled
            # call, which the price leaves uncounted.
            if not scan.priced:
                pl.when(flagged)(functools.partial(walk, channel))
            return carry

        lax.fori_loop(0, repaired, checked, None)

    # Priced, its work counted from its emission, each program its channel's blocks (`Selective._split`).
    priced = Stated(rows * channels * blocks) if scan.priced else None
    outs = mosaic.kernel(
        entry, out_type=out_type, grid=(rows, channels), grid_names=("rows", "channels"), warpgroups=1,
        interpret=interpret, family=scan.family.name,
        compiled=mosaic.compiler_params(approx_math=scan.approx_math, resident=scan.forward_resident),
        name="selective_scan", scratch=forward_scratch(states, rates=scan.native_io), cost=priced)(
            x, dt, b, c, parameters, *operands)
    if not scan.native_io:
        return (*outs, None) if scan.entered else (*outs, None, None)
    # The flagged channels walked again in place; an ordinary call's repair reads its flags alone, a launch
    # every native call issues, so the split's price (`Selective._split`) counts it, a step a channel checked.
    refs = tuple(jax.new_ref(v) for v in outs)
    mosaic.kernel(functools.partial(entry, repair=True), out_type=(), grid=(rows, channels // repaired),
                  grid_names=("rows", "channels"), warpgroups=1, interpret=interpret, family=scan.family.name,
                  compiled=mosaic.compiler_params(approx_math=scan.approx_math, resident=1),
                  name="selective_repair", scratch=forward_scratch(states),
                  cost=Stated(rows * channels) if scan.priced else None)(
                      x, dt, b, c, parameters, *_present(state, resets), *refs)
    outs = tuple(jax.freeze(v) for v in refs)
    return outs if scan.entered else (outs[0], outs[1], None, None)


PARTIALS = 32
"""The buffers B's and C's gradients are added into across the channels, a channel's its index modulo
them, then summed (XLA's reduction): each buffer adds a 32nd of the channels in turn, where one buffer's
sequential adds lose B's gradient the portable scan's precision; the adds a buffer takes fewer, as
contended."""


BACKWARD_CARRIED = ("dx", "ddt", "x", "dt", "dy")
"""The token vectors a backward thread carries across its state loop, each its tokens' fp32 values: the
channel's sums over the states and the block's operands."""

BACKWARD_STATE = ("B", "C", "decay", "write", "states before", "C dy", "cotangent after")
"""The token vectors a state's turn of the backward's state loop holds beside `BACKWARD_CARRIED` at its peak:
the state's operands, its decay and write, the states before each token, C dy and the cotangent after each
token, counted from `backward`."""

BACKWARD_FORKED = ("firsts", "cut", "entered", "lasts", "isolated", "products", "injected")
"""The token vectors a forked call's state turn reads beside `BACKWARD_STATE` (`DocumentsBack.scans`), each
counted for the whole turn: calibrated headroom, not seven live together (`entered` dies at the forward
selection, `lasts` at the suffix scan, `isolated` and `products` at their stores before `injected` is
read). Uncounted, the forked backward spills at its plan (row 12905: its scan phases apart, or a device's
measured need)."""

BACKWARD_SCALARS = {"addresses": 20, "block scan": 8, "state loop": 12}
"""The registers a backward thread holds apart from its token vectors and a thread's control
(`resources.CONTROL_REGISTERS`): its refs' 64-bit addresses, the block scan's running pair, lane and warp
terms, the state loop's scalars (its rate, entering state, carried cotangent, rate gradient so far and
indices). With the vectors they state ptxas's least spill-free cap on an H100 at 4, 8 and 16 tokens a
thread to within a register file's allocation step."""

SCAN_STEPS = 16
"""The dependent steps of one block scan past its tokens' own (`templates.scan.linear_scan`): six shuffles
across the warp, three warpgroup barriers, a shared store and load of the warps' aggregates and four joins of
them, and the apply to the thread's tokens. The backward runs two a state, forward and reverse."""


STATE_SCALE = 2.0 ** -32
"""The power of two the backward walks its states at (`backward`): each block's entering states, its writes
and the states its documents enter, scaled as they enter its scans, so a state's step and rate terms
`g h' A` and `g h' dt`, formed through `g h'` (`algebra.selective_adjoint`'s `through`), are finite where
the term is and `|A|`, `|dt| >= 2^-16`, and their sums, the step's over its states' terms and the rate's
over the tokens', of up to `2^16` finite terms, in range in any order they cancel; undone as each gradient
leaves, the step's and the rate's in the launch, C's in XLA (row 15880: a state of `2^127` under a
cotangent of 128 overflowed `g h'` before its rate of `2^-7`, and four such terms before four of the
opposite sign cancelled them, to NaN where the gradient is 0). The cotangents walk unscaled, so dx's, B's,
the final state's and the given slots' gradients are the unscaled walk's (carried at the scale instead, a
cotangent decaying back from the last token falls to the subnormals 32 binades early). A state below
`2^-94` is subnormal at the scale, and
a term whose scaled product falls below fp32's least normal rounds as one, the fast form's least-normal
edge."""


def dx_sum_scale(states: int) -> float:
    """The power of two the backward sums dx's `states + 1` terms at (the skip's and each state's), each
    finite: one over the least power of two at or past their count, so no partial sum in any order leaves
    fp32's range, and every term's significand kept where it stays normal (a power of two scales it exactly
    there). Summed from the skip's term, each state's added in turn, the skip cancels a state's term before a
    smaller one is added: summed apart and the skip added past them, an A100's `-2^127` skip against two
    `2^127` terms overflowed to `inf` and a `2^-24` term past a cancelling pair rounded away (row 15850);
    summed from the skip at no headroom, a `2^127` skip and a `2^127` term reached `inf` before a `-2^127`
    one cancelled them (row 15860). A state's term takes the headroom on the larger of its factors
    (`algebra.selective_adjoint`'s `dx_scale`), so the walk holds no step vector of its own (a lifted step
    and its inverse held across the loop spill, row 15543). A term within the headroom's binades of fp32's
    least normal rounds as a subnormal, the fast form's finite imprecision at that edge, which the accurate
    forms' sums hold (kernel-templates.md §0)."""
    return 2.0 ** -states.bit_length()


def backward_registers(positions: int, *, forked: bool = False) -> int:
    """The registers a backward thread holds at `positions` tokens: its token vectors (`BACKWARD_CARRIED`,
    `BACKWARD_STATE`, and a `forked` call's `BACKWARD_FORKED`), each `positions` fp32 words, its scalars
    (`BACKWARD_SCALARS`) and a thread's control (`resources.CONTROL_REGISTERS`)."""
    vectors = len(BACKWARD_CARRIED) + len(BACKWARD_STATE) + len(BACKWARD_FORKED) * forked
    return vectors * positions + sum(BACKWARD_SCALARS.values()) + resources.CONTROL_REGISTERS


def backward_programs(registers: int, target: targets.GpuTarget) -> int:
    """The backward's resident programs at one warpgroup, with no producer."""
    return resources.thread_programs(target, block_scan.THREADS, registers)


def backward_plan(target: targets.GpuTarget, *, forked: bool = False) -> tuple[int, int]:
    """The backward's tokens a thread and the programs a multiprocessor holds of it at their registers
    (`backward_registers`, `backward_programs`), which its compile caps a thread's registers at
    (`mosaic.compiler_params`' `resident`): the first of `backward_plans`."""
    return backward_plans(target, forked=forked)[0]


def backward_plans(target: targets.GpuTarget, *, forked: bool = False) -> list[tuple[int, int]]:
    """The backward's plans (`backward_fits`), fastest first: of the token counts whose registers a thread
    holds, the dependent steps a token, its own two and its block's scans' `2 * SCAN_STEPS` shared by the
    thread's tokens, across the programs a multiprocessor holds at once, ties to more programs (a family
    whose threads issue their own steps hides their latency by resident warps first, `resources.hidden`),
    not fewer programs than the registers hold, whose cap ptxas fills to no gain."""
    def steps(fit):
        positions, programs = fit
        return (2 * positions + 2 * SCAN_STEPS) / (positions * programs), -programs

    return sorted(backward_fits(target, forked=forked), key=steps)


def backward_fits(target: targets.GpuTarget, *, forked: bool = False) -> list[tuple[int, int]]:
    """Each backward token count a thread of `target` holds the registers of, from one doubling
    (`backward_registers`), with the programs a multiprocessor holds of it (`backward_programs`), those
    holding one at least: the plans `backward_plans` ranks and the tuner times (`Selective.neighbours`)."""
    fits = []
    positions = 1
    while backward_registers(positions, forked=forked) <= target.multiprocessor.thread_registers:
        if programs := backward_programs(backward_registers(positions, forked=forked), target):
            fits.append((positions, programs))
        positions *= 2
    return fits


def backward_scratch(states: int, positions: int, *, forked: bool, blocked: bool = False) -> tuple:
    """The backward's shared memory at a block of `positions` tokens and `states`, which it allocates and
    `Selective.staged_bytes` prices (row 6131): its block scans' warps' aggregates, its block's exchange
    (`block_scan.exchange_scratch`), its states' two rows and, `forked`, its documents' token rows
    (`DocumentsBack`: the states entered, the lasts, the two parts of `dm` and the `G` each first token
    takes)."""
    scan_smem = block_scan.log_scratch() if blocked else block_scan.scratch()
    scratch = (scan_smem, block_scan.exchange_scratch(positions),
               plgpu.SMEM((2, states), jnp.float32))
    return (*scratch, plgpu.SMEM((5, positions), jnp.float32)) if forked else scratch


def block_positions(length: int, positions: int) -> int:
    """The tokens a backward block of a scan `length` tokens long takes: its threads' `positions` each where
    the length is long enough, else the fewest whole tokens a thread covering it."""
    threads = block_scan.THREADS
    return min(threads * positions, whole(length, threads))


class SplitBlocks(NamedTuple):
    """The token blocks of a split selective scan, one geometry the padding, the forward, its repair, its
    flags and the backward all read (`split_blocks`)."""

    opening: int
    """A backward block's tokens (`block_positions`), which a kept entering state opens."""
    forward: int
    """A forward block's tokens, a whole number of openings; at most a thread's 16 tokens a block."""
    padded: int
    """The scan's length padded to whole openings, a whole number of forward blocks."""

    @property
    def opens(self) -> int:
        """The openings a forward block holds, each one's entering state kept."""
        return self.forward // self.opening

    @property
    def lowers(self) -> bool:
        """Whether a thread's tokens in both blocks are a power of two, as Mosaic GPU's vectors of them
        must be (a thread's nine fp32 tokens, 288 bits, did not lower)."""
        return all(not (n & (n - 1)) for n in (self.opening // block_scan.THREADS,
                                                self.forward // block_scan.THREADS))


def split_blocks(length: int, positions: int, *, affine: bool) -> SplitBlocks:
    """A split scan's blocks over `length` tokens at the backward's `positions` a thread: its openings
    (`block_positions`), the length padded to whole ones, and its forward block, the affine forward's the
    most openings, a power of two of them, that divide the padded length within a thread's 16 tokens (else
    one opening). The same at the padded length, so a launch reads it again from its scan. Derived apart, the
    padding rounded a forward block past 16 tokens a thread the forward then capped: at 2,049 tokens and
    three tokens a thread it padded to 2,304 and walked 2,048, the last token lost and the backward's sixth
    block reading a fifth forward checkpoint that was never written (row 15817)."""
    opening = block_positions(length, positions)
    padded = whole(length, opening)
    units, most = padded // opening, max(1, 16 * block_scan.THREADS // opening)
    joined = 1
    while affine and 2 * joined <= min(units, most) and units % (2 * joined) == 0:
        joined *= 2
    return SplitBlocks(opening, opening * joined, padded)


@dataclasses.dataclass(frozen=True)
class DocumentsBack:
    """A forked call's documents as a backward program walks a row's channel (`Scan.forked`; the design of
    row 5288, kernel-templates.md section 3). Documents start at any token, where the forward took each one's
    state `L` up from its table; a block walks the documents starting inside it alone (`ranges`), each
    document's first token, slot and stored slot its own (`firsts`, `loads`, `stores` `[R, D]`, the call's
    `Chunk.loads`). A block's states are
    scanned from its kept entering state, each document starting inside it from its `L` (`before`). Its
    cotangents are the token recurrence's `q_t = a_t (C_t dy_t + q_{t+1})` with each document isolated at its
    first token, where `q_{t0}`, the true decay's, is the gradient of `L` (`dm`), and the cotangent a
    document's last token takes from past its end is its final's, `G`: the sum of the `dm` of the documents
    that take its stored slot up, each later in the row, so resolved in reverse. A block resolves its
    documents in reverse from an isolated scan `q0` (no `G` inside the block) and the suffix products `P` of
    each document's decays to its end, `dm = a_{t0} (C dy + q0_{t0+1}) + a_{t0} P_{t0+1} G`, then scans the
    cotangents once more with each `G` written at the next document's first token. `P` is a product of
    decays in the scan's own order, never a ratio of prefix products, so no decay is divided by and none
    underflowing loses another; a document's `G` ending past the block flows through the carried cotangent,
    as one does without documents.
    A program owns its channel of the given slots' gradients and the stored slots' sums, one buffer
    (`dslots`: the given slots', then the stored ones' past them, so the launch holds no two mutable operands
    of one shape, `mosaic.checked`), every thread reading a sum before any writes it (`mosaic.synced`)."""

    scan: Scan
    given: Any
    stored: Any
    firsts: Any
    loads: Any
    stores: Any
    ranges: Any
    """Each block's documents, those whose first tokens fall in it, `[R, blocks + 1]`: block `k`'s are the
    row's `ranges[k]` to `ranges[k + 1]`."""
    dslots: Any
    exchanged: Any
    """The block scan's exchange (`block_scan.exchange_scratch`)."""
    tokens: Any
    """The documents' token rows: the states entered, the lasts, the two parts of `dm` and the `G` each first
    token takes."""
    layout: plgpu_core.SomeLayout
    rows: int
    """The call's rows, whose given slots lead the slots' gradients (`dslots`)."""
    row: jax.Array
    channel: jax.Array

    def _slot(self, ref, base, n):
        return ref[base, n, self.channel]

    def _taken(self, load, n):
        """The state a document taking slot `load` up enters, at state `n` of the program's channel."""
        return _entered(self.scan, self.row, load, lambda at: self._slot(self.given, at, n),
                        lambda at: self._slot(self.stored, at, n))

    def _summed(self, slot):
        """Stored slot `slot`'s index (one-based, `_slot_at`'s) in the slots' gradients (`dslots`), past the
        given slots'."""
        return self.scan.count * self.rows + _slot_at(self.row, slot, self.scan.held)

    def _vector(self, index: int):
        return plgpu.load(self.tokens.at[index], layout=self.layout, optimized=False)

    def _cleared(self, *indices: int) -> None:
        zeros = plgpu.layout_cast(jnp.zeros(self.tokens.shape[1:], jnp.float32), self.layout)
        for index in indices:
            plgpu.store(self.tokens.at[index], zeros, optimized=False)

    def scans(self, k, n, firsts, a, written, read, entering, carried):
        """Block `k`'s states before each token, the cotangents each takes from past it, and the cotangent
        it passes the block before, at state `n`, from its documents' first tokens `firsts` (1 or 0)."""
        interpret = self.scan.interpret
        size = self.tokens.shape[1]
        # The states documents starting inside the block enter, at their first tokens, and the block's tokens
        # each ending one (the token before such a first).
        self._cleared(0, 1)
        mosaic.synced(interpret)

        def opened(d, carry):
            at = self.firsts[self.row, d] - k * size

            @pl.when(at > 0)
            def _():
                self.tokens[0, at] = self._taken(self.loads[self.row, d], n)
                self.tokens[1, at - 1] = jnp.float32(1.0)
            return carry

        lax.fori_loop(self.ranges[self.row, k], self.ranges[self.row, k + 1], opened, None)
        mosaic.synced(interpret)
        # The states its documents enter at `STATE_SCALE`, as the block's own.
        entered, lasts = self._vector(0) * jnp.float32(STATE_SCALE), self._vector(1)
        index = plgpu.layout_cast(lax.broadcasted_iota(jnp.int32, (size,), 0), self.layout)
        inside = jnp.where(index > 0, firsts, 0.0)
        before = block_scan.linear_scan(a * (1.0 - inside), written + a * entered, entering, self.exchanged,
                                        exclusive=True, interpret=interpret)[0]
        before = jnp.where(inside > 0, entered, before)
        cut = 1.0 - firsts
        isolated = block_scan.linear_scan(a * cut, a * read * cut, carried, self.exchanged, reverse=True,
                                          exclusive=True, interpret=interpret)[0]
        # Each token's suffix product of its document's decays to the document's last token, inclusive: a
        # product of decays in the scan's order, one at the last token, a one-token document's its own decay.
        products = block_scan.linear_scan(a * (1.0 - lasts), a * lasts, jnp.zeros((), jnp.float32),
                                          self.exchanged, reverse=True, interpret=interpret)[0]
        # Each first token's parts of its document's `dm`, the isolated cotangent's and `G`'s factor.
        mosaic.synced(interpret)
        plgpu.store(self.tokens.at[2], a * (read + isolated) * firsts, optimized=False)
        plgpu.store(self.tokens.at[3], products * firsts, optimized=False)
        self._cleared(4)
        mosaic.synced(interpret)
        self._resolved(k, n, size)
        injected = self._vector(4)
        after, passed = block_scan.linear_scan(a * cut, a * read * cut + injected, carried, self.exchanged,
                                               reverse=True, exclusive=True, interpret=interpret)
        return before, after, passed

    def _resolved(self, k, n, size: int) -> None:
        """Block `k`'s documents resolved from its last at state `n`: each one's `dm` sent to the slot it took
        up (a given slot's gradient, or summed into a stored one's `G`), and the `G` of the document before
        each written at its first token (`tokens[4]`) for the cotangents' last scan."""
        scan, interpret = self.scan, self.scan.interpret
        loads, stores, dslots = self.loads, self.stores, self.dslots
        lo, hi = self.ranges[self.row, k], self.ranges[self.row, k + 1]

        def resolved(i, carry):
            d = hi - 1 - i
            at = self.firsts[self.row, d] - k * size
            load = loads[self.row, d]
            # The document starting here ends inside the block where one starts after it: its `G` the stored
            # sum of its slot.
            ends = d + 1 < hi
            store = stores[self.row, d]
            final = 0.0
            if scan.held:
                final = jnp.where(ends & (store > 0), self._slot(dslots, self._summed(store), n), 0.0)
            dm = self.tokens[2, at] + jnp.where(ends, self.tokens[3, at] * final, 0.0)
            # The slot `dm` is sent to: a given one's gradient, or a stored one's sum past the given slots.
            sent = [((load > 0) & (load <= scan.count), _slot_at(self.row, load, scan.count))]
            if scan.held:
                sent.append((load > scan.count, self._summed(load - scan.count)))
            sums = [(when, at, self._slot(dslots, at, n)) for when, at in sent]
            mosaic.synced(interpret)
            for when, slot, summed in sums:
                @pl.when(when)
                def _(slot=slot, summed=summed, dm=dm):
                    dslots[slot, n, self.channel] = summed + dm
            mosaic.synced(interpret)
            # The document before this one ends at its first token: its `G`, every later document's `dm`
            # summed into its stored slot by now.
            if scan.held:
                before = stores[self.row, jnp.maximum(d - 1, 0)]
                self.tokens[4, at] = jnp.where((d > 0) & (before > 0),
                                               self._slot(dslots, self._summed(before), n), 0.0)
            return carry

        lax.fori_loop(0, hi - lo, resolved, None)
        mosaic.synced(interpret)


def _forked_refs(scan: Scan, refs, layout, rows: int, row) -> tuple:
    """A forked backward's channel walk of the row's documents (`DocumentsBack`) and its refs as
    an unforked one's are given, no split's flags among them."""
    (given_ref, stored_ref, firsts_ref, loads_ref, stores_ref, ranges_ref, dbc_ref, dslots_ref, dx_ref,
     ddt_ref, da_ref, dd_ref, dstate_ref, exchanged, staged, carried, tokens) = refs
    walked = functools.partial(DocumentsBack, scan, given_ref, stored_ref, firsts_ref, loads_ref, stores_ref,
                               ranges_ref, dslots_ref, exchanged, tokens, layout, rows, row)
    return walked, (None, dbc_ref, dx_ref, ddt_ref, da_ref, dd_ref, dstate_ref, exchanged, staged, carried)


def _added(ref, value, *, layout, staged, plain: bool) -> None:
    """`value` added to `ref`: plainly where `plain` (the program owns it, or interpreted, whose programs run
    one at a time), else atomically (mamba_ssm's atomicAdd), a block's tokens across the threads so a warp's
    adds are adjacent (`block_scan.to_striped`, cub's BlockedToStriped). The atomic adds land in whatever
    order the programs run, so a step repeated on the same schedule differs in B's and C's gradients' last
    bits (row 4392), each run within check 1 of float64: the faster unordered sum is the default, as
    mamba_ssm's, and a declared contract (row 4448). A run asking its reductions ordered
    (`--xla_gpu_deterministic_ops`, `deterministic_ops_requested`) takes the fixed order instead: a program
    owns a buffer and walks the channels it holds in their order, adding plainly, every run's bits the same,
    at a slower step (summed in shared memory instead, slower still). Either add orders against no other
    thread's access: a plain one reads and writes the thread's own positions (`block_scan.owned_store`), an
    atomic one adds into global memory past `to_striped`'s exchange, whose own barriers order its shared
    memory, so neither waits on Pallas's warpgroup barriers (`unsafe_no_auto_barrier`), two a state a
    block."""
    if plain:
        held = plgpu.load(ref, layout=layout, optimized=False).astype(jnp.float32)
        block_scan.owned_store(ref, held + value)
        return
    plgpu.atomic_add(ref, block_scan.to_striped(value, staged), optimized=False,
                     unsafe_no_auto_barrier=True)


@tuning.lowered_once(("scan",))
def backward(x, dt, b, c, parameters, entered, resets, dy, dfinal, scan: Scan, table: tuple = ()):
    """The scan's gradients from `forward`'s operands, channels leading: `x`, `dt`, `dy` `[R, D, T]`, `b`,
    `c` `[R, N, T]`, `parameters` (`forward`'s), its blocks' entering states `entered` `[R, blocks, N, D]`
    fp32, `resets` `[R, T]` int8 (None where no token resets, `Scan.reset`) and the final state's
    cotangent `dfinal` `[R, N, D]` fp32, `T` a whole
    number of blocks (`block_positions`). Returns `(dx, ddt [R, D, T], db, dc [R, N, T], dA [R, N, D],
    dD [R, D], dstate [R, N, D], dgiven)`, fp32 but `dx`, `ddt` in `x`'s and `dt`'s dtypes, rounded once
    as stored.

    A program takes a row and a channel, a warpgroup's threads its block's tokens (`block_scan.blocked`), and
    walks the row's blocks from the last, each state in turn: its states through the block from the
    block's entering state by a scan (`block_scan.linear_scan`, each token's state before it, `h_{t-1}`), then
    its cotangents back by a reverse one from the state's carried from the block after (`dfinal` past the
    last): `q_t = a_t (C_t dy_t + q_{t+1})`, the cotangent a token passes the state before it, so
    `g_t = C_t dy_t + q_{t+1}` the state's own, its decay `a_t = exp(dt_t A)` (zero at a document's
    first token). The channel's gradients sum over its states in registers; the states' B and C gradients
    sum over the channels in global memory, each program's added into one of `PARTIALS` buffers, which XLA
    sums (`_added`)."""
    _, channels, length = x.shape
    split = split_blocks(length, scan.positions, affine=scan.affine)
    states, positions = b.shape[1], split.opening
    blocks = length // positions
    interpret = scan.interpret
    layout = block_scan.blocked(positions)
    owned = scan.owned
    partials = math.gcd(PARTIALS, channels) if owned else min(PARTIALS, channels)
    # A program's channels: its own where the adds are atomic, else every `partials`-th from its buffer's.
    turns = channels // partials if owned else 1

    def entry(x_ref, dt_ref, b_ref, c_ref, parameters_ref, entered_ref, *refs):
        resets_ref, (dy_ref, dfinal_ref, *refs) = _optional(refs, scan.reset)
        row = lax.axis_index("rows")
        walked, (flags_ref, dbc_ref, dx_ref, ddt_ref, da_ref, dd_ref, dstate_ref, exchanged, staged,
                 carried) = (_forked_refs(scan, refs, layout, x.shape[0], row) if scan.forked
                             # An unforked one's refs: the split's flags (`Scan.affine`; None where absent),
                             # B's and C's sums, its outputs and its scratch.
                             else (None, refs if scan.affine else (None, *refs)))

        def load(ref):
            return plgpu.load(ref, layout=layout, optimized=False).astype(jnp.float32)

        added = functools.partial(_added, layout=layout, staged=staged, plain=interpret or owned)

        def block(i, d_skip, *, channel):
            k = blocks - 1 - i
            span = pl.ds(k * positions, positions)
            xs, dts, dys = (load(ref.at[row, channel, span]) for ref in (x_ref, dt_ref, dy_ref))
            if scan.stepped:
                # The step formed as the forward formed it (`Scan.stepped`); its gradient the step's, which
                # the scan's rule pulls back through the step's own derivatives (`_scan_backward`).
                dts = algebra.selective_step_value(dts, parameters_ref[states + 1, channel])
            kept = 1.0 - load(resets_ref.at[row, span]) if scan.packed else None
            documents, firsts = ((None, None) if walked is None else
                                 (walked(channel), load(resets_ref.at[row, span])))

            skip = parameters_ref[states, channel]
            # dx summed from the skip's term, each state's added in turn, at its headroom (`dx_sum_scale`).
            room = jnp.float32(dx_sum_scale(states))
            dx_init = skip * dys * room
            # The states walked at `STATE_SCALE`, as each enters a scan.
            scaled = jnp.float32(STATE_SCALE)
            ranged = None if flags_ref is None else flags_ref[row, channel, k // split.opens]

            def state(n, sums):
                # Rolled: unrolled, every state's token vectors are live at once, past a thread's registers.
                dx, ddt = sums
                rate = parameters_ref[n, channel]
                bs, cs = load(b_ref.at[row, n, span]), load(c_ref.at[row, n, span])
                a = (algebra.selective_decay(dts, rate, kept) if ranged is None else
                     lax.cond(ranged != 0, lambda: algebra.selective_decay(dts, rate, kept),
                              lambda: _release_decay(dts, rate, kept)))
                # `dt x` formed again each state: held across the loop, it is one more live token vector.
                written = dts * xs * bs * scaled
                entering = entered_ref[row, k, n, channel] * scaled
                read = cs * dys
                before, after, carried[0, n] = (
                    _block_scans(dts, rate, kept, a, written, read, entering, carried[0, n], exchanged, scan,
                                 ranged)
                    if documents is None else
                    documents.scans(k, n, firsts, a, written, read, entering, carried[0, n]))
                d_value, d_step, d_b, d_c, d_rate = algebra.selective_adjoint(
                    read + after, before, a, written, dts, xs, bs, dys, rate, dx_scale=room,
                    state_scale=STATE_SCALE)
                # The rate's gradient so far read before the sum's barriers, so no thread reads another's
                # write of it: read after them, a thread could read it already updated by another and add
                # the block's sum twice.
                so_far = carried[1, n]
                carried[1, n] = so_far + block_scan.summed(d_rate, exchanged, interpret=interpret)
                partial = channel % partials
                # B's and C's gradients one ref, each its place along its leading axis, indexed once.
                added(dbc_ref.at[0, partial, row, n, span], d_b)
                added(dbc_ref.at[1, partial, row, n, span], d_c)
                return dx + d_value, ddt + d_step
            dx, ddt = lax.fori_loop(0, states, state, (dx_init, jnp.zeros((positions,), jnp.float32)))
            dx = dx * (1 / room)
            ddt = ddt * jnp.float32(1 / STATE_SCALE)
            block_scan.owned_store(dx_ref.at[row, channel, span], dx.astype(dx_ref.dtype))
            block_scan.owned_store(ddt_ref.at[row, channel, span], ddt.astype(ddt_ref.dtype))
            return d_skip + block_scan.summed(dys * xs, exchanged, interpret=interpret)

        def turned(turn, carry):
            channel = lax.axis_index("channels") + turn * partials
            # Each state's cotangent carried from block to block and its rate's gradient summed, in shared
            # memory, a state's a turn of the rolled loop.
            zero = jnp.zeros((), jnp.float32)
            for n in range(states):
                carried[0, n], carried[1, n] = dfinal_ref[row, n, channel], zero
            dd_ref[row, channel] = lax.fori_loop(0, blocks, functools.partial(block, channel=channel), zero)
            # The rate's gradient summed at `STATE_SCALE`, undone as it leaves.
            unscaled = jnp.float32(1 / STATE_SCALE)
            for n in range(states):
                dstate_ref[row, n, channel], da_ref[row, n, channel] = carried[0, n], carried[1, n] * unscaled
            return carry

        lax.fori_loop(0, turns, turned, None)

    return _backward_launched(entry, x, dt, b, c, parameters, entered, resets, dy, dfinal, scan, table,
                              programs=channels // turns, partials=partials)


def _block_scans(dts, rate, kept, a, written, read, entering, carried, exchanged, scan: Scan, ranged=None):
    """A state's two scans through a backward block without documents (`DocumentsBack.scans` a forked
    call's): its states before each token from the block's `entering` one via range-safe `log_states`,
    and its cotangents after each from `carried`, the block after's; returns both and the cotangent passed."""
    if scan.blocked:
        log_d = jnp.multiply(dts, rate)
        if kept is not None:
            log_d = jnp.where(kept == 0.0, jnp.float32(-1e9), log_d)
        def exact():
            return block_scan.log_states(log_d, written, entering, exchanged, exclusive=True,
                                         interpret=scan.interpret)

        def affine():
            return block_scan.linear_scan(a, written, entering, exchanged, exclusive=True,
                                          interpret=scan.interpret)[0]

        before = exact() if ranged is None else lax.cond(ranged != 0, exact, affine)
    else:
        before, _ = block_scan.linear_scan(a, written, entering, exchanged, exclusive=True,
                                           interpret=scan.interpret)
    after, passed = block_scan.linear_scan(a, a * read, carried, exchanged, reverse=True, exclusive=True,
                                           interpret=scan.interpret)
    return before, after, passed


def _backward_launched(entry, x, dt, b, c, parameters, entered, resets, dy, dfinal, scan: Scan, table: tuple,
                       *, programs: int, partials: int):
    """`backward`'s launch of its program `entry`, a row's `programs` a program each, and its outputs:
    `(dx, ddt, db, dc, dA, dD, dstate, dgiven)` (`dx` and `ddt` in `x`'s and `dt`'s dtypes), B's and C's
    gradients summed over their `partials` buffers; a forked call's (`table`: its given states, its stored
    slots, its documents' firsts, slots and stored slots, and each block's documents, `DocumentsBack`) the
    given states' gradient `[R * count, N, D]` after them, its stored slots' sums a scratch of the
    launch's."""
    rows, channels, _ = x.shape
    states, positions = b.shape[1], block_positions(x.shape[2], scan.positions)
    if scan.forked and positions % scan.chunk:
        raise ValueError(f"a backward block of {positions} tokens holds no whole chunks of {scan.chunk}")
    interpret = scan.interpret
    sized = jax.ShapeDtypeStruct
    # The step's gradient in the step's dtype: a stepped call's (`Scan.stepped`) its fp32 step's, which the
    # scan's rule pulls back to the pre-activation's (`_pre_activation_back`).
    out_type = (sized(x.shape, x.dtype), sized(x.shape, jnp.float32 if scan.stepped else dt.dtype),
                sized((rows, states, channels), jnp.float32), sized((rows, channels), jnp.float32),
                sized((rows, states, channels), jnp.float32))
    scratch = backward_scratch(states, positions, forked=scan.forked, blocked=scan.blocked)
    launched = mosaic.kernel(entry, out_type=out_type, grid=(rows, programs),
                             grid_names=("rows", "channels"),
                             warpgroups=1, interpret=interpret, family=scan.family.name,
                             # The forward's decays (`Scan.approx_math`): ex2.approx.ftz's, without exact
                             # math's range checks and selects (FSETP, FSEL: instructions a token and state
                             # mamba_ssm's has none of), but at a forked call.
                             compiled=mosaic.compiler_params(approx_math=scan.approx_math,
                                                             resident=scan.resident),
                             name="selective_scan_backward", scratch=scratch,
                             cost=Stated(rows * programs) if scan.priced else None)
    assert (resets is not None) == scan.reset, scan
    operands = (x, dt, b, c, parameters, entered, *_present(resets), dy, dfinal, *table)

    def accumulated(refs):
        """The launch's outputs written to `refs`, B's and C's gradients added to theirs from zero, one ref
        of both (a leading axis of them: two refs of equal zeros are one value to XLA, which a fusion
        wrapping the launch may pass once for both, row 3180, `mosaic.checked`): state the run discharges
        (`pl.run_state`), as a kernel's derivative inside a custom JVP (`derivatives.linear_tangent`) can
        create no Ref of its own. A whole-array write of a launch's output XLA folds to the output itself."""
        summed, outputs = refs[:1 + scan.forked], refs[1 + scan.forked:]
        found = launched(*operands, *summed)
        for ref, value in zip(outputs, found, strict=True):
            ref[...] = value

    # The sums this launch adds into, its own (`launches.filled`): unbound, every layer's were one buffer.
    sums = [launches.filled((2, partials, *b.shape), jnp.float32, x, b)]
    if scan.forked:
        # The given slots' gradients and the stored slots' sums one buffer (`DocumentsBack`).
        given = table[0]
        sums.append(launches.filled((rows * (scan.count + scan.held), *given.shape[1:]), jnp.float32, x, b))
    if scan.priced:
        # Priced, the launch at its trace's top level, as a split forward's repair is: no launch under a
        # state's discharge is priced (`emission.launched_kernels`).
        refs = [jax.new_ref(t) for t in sums]
        outputs = launched(*operands, *refs)
        dbc, *found = (*(jax.freeze(ref) for ref in refs), *outputs)
    else:
        dbc, *found = pl.run_state(accumulated)((*sums, *(jnp.zeros(t.shape, t.dtype) for t in out_type)))
    dgiven = found[0][:rows * scan.count] if scan.forked else None
    dx, ddt, da, dd, dstate = found[scan.forked:]
    return dx, ddt, *_summed_bc(dbc), da, dd, dstate, dgiven


def _summed_bc(partials) -> tuple:
    """B's and C's gradients from a backward's partial sums `[2, P, ...]` (B's, then C's), each summed over
    its `P` partials, C's from the states its launch walks at `STATE_SCALE`."""
    return partials[0].sum(0), partials[1].sum(0) * jnp.float32(1 / STATE_SCALE)


WALKED_BACK = ("dx", "ddt", "states before", "x", "step", "B", "C")
"""The fp32 values a channel walk's backward thread holds a token of its call (`walked_backward`): its
channel's sums over the states, carried across its state loop, and in a state's turn the state before each
token and the token's value, step, B and C, which its walk forward and its walk back both read (counted
from five, a thread of Mamba-1 2.8B's 32-token call spilled 96 bytes past its 255 registers on an H100)."""

WALKED_BACK_SCALARS = {"addresses": 20, "state loop": 12, "token": 8}
"""The registers a channel walk's backward thread holds apart from its tokens' values and a thread's control:
its refs' 64-bit addresses, its state loop's (the rate, the skip, the cotangent passed, the rate's gradient's
pairwise partials and the indices) and a token's own in flight (its cotangent, decay, write and state)."""


def walked_back_registers(tokens: int) -> int:
    """The registers a channel walk's backward thread holds over a call of `tokens` (`WALKED_BACK`,
    `WALKED_BACK_SCALARS`, `resources.CONTROL_REGISTERS`), which a thread's must hold for it to take the
    call (`Selective._walked_back`)."""
    return len(WALKED_BACK) * tokens + sum(WALKED_BACK_SCALARS.values()) + resources.CONTROL_REGISTERS


def walked_back_scratch(tokens: int) -> tuple:
    """The channel walk's backward's shared memory (`walked_backward`): each warp's sum of B's and of C's
    gradient terms, a token's every thread's place its warp's."""
    return (plgpu.SMEM((2, tokens, block_scan.THREADS), jnp.float32),)


@tuning.lowered_once(("scan",))
def walked_backward(x, dt, b, c, parameters, entered, resets, dy, dfinal, scan: Scan):
    """The scan's gradients walked as the forward walks: a program a row's block of channels, a channel a
    thread, through the call's tokens, from operands tokens leading as the forward takes them (`x`, `dt`,
    `dy` `[R, T, D]`, `b`, `c` `[R, T, N]`, `parameters` `forward`'s, the call's entering state
    `entered[:, 0]` `[R, N, D]` fp32 (the forward's, `Scan.entered`), `resets` `[R, T, RESET_WIDTH]` int8
    or None (`Scan.packed`) and the final state's cotangent `dfinal` `[R, N, D]` fp32): no block of tokens
    a channel padded, no pass laying them. Each state in turn: its states walked from the entering one, the
    state before each token held, then its cotangents back from `dfinal`, each token's gradients
    `backward`'s (`algebra.selective_adjoint` at `STATE_SCALE` and `dx_sum_scale`), the channel's sums over
    the states in registers. B's and C's gradients sum over the program's channels, a warp's by its lanes'
    butterfly (`block_scan.grouped_summed`) and the warps' in their order through shared memory, each
    program's into a partial of its own XLA sums (`_summed_bc`): the same bits every run. Returns `(dx, ddt
    [R, T, D], db, dc [R, T, N], dA [R, N, D], dD [R, D], dstate [R, N, D], None)`, `dx` and `ddt` in `x`'s
    and `dt`'s dtypes (a stepped call's `ddt` its fp32 step's, `Scan.stepped`), the rest fp32."""
    rows, tokens, channels = x.shape
    states, threads, warp = b.shape[-1], block_scan.THREADS, block_scan.WARP
    programs = channels // threads
    layout = block_scan.striped(threads)
    interpret = scan.interpret
    assert (resets is not None) == scan.packed and not scan.forked, scan

    def entry(x_ref, dt_ref, b_ref, c_ref, parameters_ref, entered_ref, *refs):
        resets_ref, (dy_ref, dfinal_ref, dx_ref, ddt_ref, dbc_ref, da_ref, dd_ref, dstate_ref,
                     warps) = _optional(refs, scan.packed)
        row, program = lax.axis_index("rows"), lax.axis_index("channels")
        columns = pl.ds(program * threads, threads)
        # Formed in the body, whose closure holds no array a launch would take as an operand of its own.
        room, scaled = jnp.float32(dx_sum_scale(states)), jnp.float32(STATE_SCALE)

        def load(ref):
            return plgpu.load(ref, layout=layout, optimized=False).astype(jnp.float32)

        bias = load(parameters_ref.at[states + 1, columns]) if scan.stepped else None

        def token(t):
            # A token's value and step, formed as the forward formed it, and its document's mask.
            xs, dts = load(x_ref.at[row, t, columns]), load(dt_ref.at[row, t, columns])
            if bias is not None:
                dts = algebra.selective_step_value(dts, bias)
            kept = None if resets_ref is None else 1.0 - resets_ref[row, t, 0].astype(jnp.float32)
            return xs, dts, kept

        # dx summed from the skip's term, each state's added in turn, at its headroom (`dx_sum_scale`); the
        # skip's and the rate's gradients over the tokens in pairs (`algebra.Pairwise`; a channel's skip
        # gradient over 96 tokens summed in turn, 1.80 times the portable scan's distance from float64).
        skip = load(parameters_ref.at[states, columns])
        dxs, ddts, d_skip = [], [], algebra.Pairwise()
        for t in range(tokens):
            dys = load(dy_ref.at[row, t, columns])
            dxs.append(skip * dys * room)
            ddts.append(jnp.zeros((threads,), jnp.float32))
            d_skip.add(dys * load(x_ref.at[row, t, columns]))
        block_scan.owned_store(dd_ref.at[row, columns], d_skip.total())

        def state(n, sums):
            dxs, ddts = list(sums[0]), list(sums[1])
            rate = load(parameters_ref.at[n, columns])
            # The states walked at `STATE_SCALE`, from the call's entering one.
            h, before = load(entered_ref.at[row, 0, n, columns]) * scaled, []
            for t in range(tokens):
                xs, dts, kept = token(t)
                before.append(h)
                h = (algebra.selective_decay(dts, rate, kept) * h
                     + dts * xs * b_ref[row, t, n].astype(jnp.float32) * scaled)
            carried, d_rate = load(dfinal_ref.at[row, n, columns]), algebra.Pairwise()
            for t in reversed(range(tokens)):
                xs, dts, kept = token(t)
                bs, cs = (ref[row, t, n].astype(jnp.float32) for ref in (b_ref, c_ref))
                dys, a = load(dy_ref.at[row, t, columns]), algebra.selective_decay(dts, rate, kept)
                cotangent = cs * dys + carried
                d_value, d_step, d_b, d_c, d_r = algebra.selective_adjoint(
                    cotangent, before[t], a, dts * xs * bs * scaled, dts, xs, bs, dys, rate, dx_scale=room,
                    state_scale=STATE_SCALE)
                dxs[t], ddts[t] = dxs[t] + d_value, ddts[t] + d_step
                d_rate.add(d_r)
                for half, term in enumerate((d_b, d_c)):
                    summed = block_scan.grouped_summed(term, warp, interpret=interpret)
                    block_scan.owned_store(warps.at[half, t], summed)
                carried = a * cotangent
            block_scan.owned_store(dstate_ref.at[row, n, columns], carried)
            block_scan.owned_store(da_ref.at[row, n, columns], d_rate.total() * jnp.float32(1 / STATE_SCALE))
            # Each token's warps' sums read once every warp wrote them, and written again only once read.
            mosaic.synced(interpret)
            for half in (0, 1):
                for t in range(tokens):
                    lanes = [warps[half, t, w * warp] for w in range(threads // warp)]
                    dbc_ref[half, program, row, t, n] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
            mosaic.synced(interpret)
            return dxs, ddts

        dxs, ddts = lax.fori_loop(0, states, state, (dxs, ddts))
        for t in range(tokens):
            block_scan.owned_store(dx_ref.at[row, t, columns], (dxs[t] * (1 / room)).astype(dx_ref.dtype))
            block_scan.owned_store(ddt_ref.at[row, t, columns],
                                   (ddts[t] * jnp.float32(1 / STATE_SCALE)).astype(ddt_ref.dtype))

    sized = jax.ShapeDtypeStruct
    out_type = (sized(x.shape, x.dtype), sized(x.shape, jnp.float32 if scan.stepped else dt.dtype),
                sized((2, programs, rows, tokens, states), jnp.float32),
                sized((rows, states, channels), jnp.float32), sized((rows, channels), jnp.float32),
                sized((rows, states, channels), jnp.float32))
    launched = mosaic.kernel(entry, out_type=out_type, grid=(rows, programs), grid_names=("rows", "channels"),
                             warpgroups=1, interpret=interpret, family=scan.family.name,
                             compiled=mosaic.compiler_params(approx_math=scan.approx_math,
                                                             resident=scan.resident),
                             name="selective_scan_backward_walked", scratch=walked_back_scratch(tokens),
                             cost=Stated(rows * programs) if scan.priced else None)
    dx, ddt, partials, da, dd, dstate = launched(x, dt, b, c, parameters, entered, *_present(resets), dy,
                                                 dfinal)
    return dx, ddt, *_summed_bc(partials), da, dd, dstate, None


CHUNK = 32
"""The fewest tokens a forward chunk takes, a ring stage of its operands whose entering state the forward
keeps for each backward block it opens (`Scan.opening`); a shorter call's chunk walks its own tokens alone
(`Scan.tokens`)."""


def _release_decay(dts, rate, kept):
    """The upstream's fp32 order: rate in base 2, then the timestep, then exp2f."""
    a = jnp.exp2(dts * (rate * jnp.float32(math.log2(math.e))))
    return a if kept is None else jnp.where(kept, a, 0.)


def _exceptional_blocks(x, dt, a, b, c, skip, entering, positions):
    """Classify each token block just once. The float2 scan is the upstream precision contract
    on ordinary writes; retain the log/bucket replay for outlying magnitudes or expanding decays.
    Shared B/C and channel parameters are checked separately, never materializing [R,D,T,N].
    """
    def extreme(v):
        mag = jnp.abs(v.astype(jnp.float32))
        return ~(mag <= 256.) | ((mag != 0.) & (mag < 2. ** -28))

    def chunked(v):
        return v.reshape(*v.shape[:-1], -1, positions)

    xdt = jnp.any(chunked(extreme(x) | extreme(dt) | (dt < 0)), axis=-1)
    shared = jnp.any(chunked(extreme(b) | extreme(c)), axis=(1, 3))
    fixed = jnp.any(extreme(a) | (a > 0), axis=1) | extreme(skip)
    # An outlying input can enter subsequent chunks as carried state, even when their local
    # writes are small. Its envelope propagates forward.
    exceptional = xdt | shared[:, None, :] | fixed[None, :, None]
    if entering is not None:
        exceptional = exceptional | jnp.any(extreme(entering), axis=1)[:, :, None]
    return lax.cummax(exceptional.astype(jnp.int32), axis=2).astype(jnp.int8)


def selective_scan(x, dt, A, B, C, D, state=None, starts=None, *, family: mosaic.Family, chunk: int = CHUNK,
                   block: int = block_scan.THREADS, interpret: bool = False,
                   plan: tuple[int, int] | None = None, forked: Forked | None = None, blocked: bool = False,
                   affine: bool = False, priced: bool = False, dt_bias=None, walks_back: bool = False):
    """`dew.nn.mixers.mamba.selective_scan` on the template: `x`, `dt` `[B, S, D]` (after the softplus, or
    its pre-activation where `dt_bias` `[D]` is given, the walks forming `algebra.selective_step(dt,
    dt_bias)` as they read it, `Scan.stepped`; an unforked call's alone),
    `A` `[D, N]`, `B`, `C` `[B, S, N]`, `D` `[D]`, `state` `[B, D, N]` or None, `starts` `[B, S]` or None.
    Returns `(y [B, S, D], final state [B, D, N])`, `y` in `x`'s dtype, the state in fp32 as it is held (a
    decode cache takes it unrounded). The sequence is padded to whole chunks with a zero step, which neither
    decays nor writes, a call of one chunk (a decode step's, `Selective._chunk`) not at all. Of more chunks,
    `chunk` divides the backward's block (`block_positions`), which starts from a chunk's entering state the
    forward keeps. `walks_back` walks the backward as the forward walks (`walked_backward`). A forked call
    (`forked`, `recurrence_chunk.Chunk.loads`; `state` `[B, S', D, N]` its table's given states) walks its
    documents in place, each taking its state up at its first token from its table and a storing one leaving
    its final in its slot at its last (`Documents`), the portable scan's arithmetic; its final state is the
    row's last. The split forward and the blocked backward read the channels leading, `[B, D, S]` as
    mamba_ssm's selective_scan_fn takes them, which the call lays them in (each transpose XLA fuses into the
    pass producing or consuming it). `priced` traces the forward a derivation prices (`Scan.priced`), its
    primal alone (`_scan_primal`, the program its declared derivative's forward runs)."""
    from dew.nn.kernels.templates import launch_names

    # The backward's plan its caller derived (`Selective.derived`), else this device's, interpreted the
    # interpreted target's (`generation.interpreted_target`).
    target = generation.interpreted_target() if interpret else generation.gpu_target()
    scanned = _scan_primal if priced else _scan
    positions, resident = plan or backward_plan(target, forked=forked is not None)
    rows, length, channels = x.shape
    states = A.shape[-1]
    stepped = dt_bias is not None
    if stepped and forked is not None:
        raise ValueError("a forked call's walk takes its step formed (`algebra.selective_step`)")
    if blocked and forked is not None:
        raise ValueError('a token-blocked selective scan cannot walk a fork table')
    if walks_back and (blocked or forked is not None):
        raise ValueError("the channel walk's backward takes an unforked channel walk's forward")

    split = split_blocks(length, positions, affine=affine) if blocked else None
    padded = split.padded if split is not None else whole(length, chunk)
    if not blocked and padded > chunk and block_scan.THREADS * positions % chunk:
        raise ValueError(f"a chunk of {chunk} tokens divides no backward block of "
                         f"{block_scan.THREADS * positions}: its blocks start at no kept state")
    extra, count, held = (), 0, 0
    if forked is not None:
        # The forward takes slots per token. The reverse asks for whole documents per block.
        given = jnp.swapaxes(jnp.asarray(state, jnp.float32), 2, 3)
        count, held, state = given.shape[1], forked.held, None
        loads, stores = (jnp.pad(t, ((0, 0), (0, padded - length)), constant_values=fill)
                         for t, fill in zip(forked.tokens(length)[:2], (-1, 0), strict=True))
        extra = (given.reshape(rows * count, states, channels), loads, stores,
                 jnp.where(forked.firsts < length, forked.firsts, padded).astype(jnp.int32),
                 jnp.asarray(forked.loads, jnp.int32), jnp.asarray(forked.stores, jnp.int32))
        starts = loads[:, :length] >= 0

    # A zero state and unreset tokens no operand: the launches start from zero and read no resets.
    entering = None if state is None else jnp.swapaxes(jnp.asarray(state, jnp.float32), 1, 2)
    resets = None if starts is None else zero_padded(jnp.asarray(starts, jnp.int8), axis=1, size=padded)
    rates, skip = jnp.asarray(A, jnp.float32), jnp.asarray(D, jnp.float32)
    native_io = blocked and affine and generation.numerics().forms != 'accurate'
    if split is None:
        if resets is not None:
            resets = jnp.broadcast_to(resets[..., None], (rows, padded, RESET_WIDTH))
        x, b, c = (zero_padded(t, axis=1, size=padded) for t in (x, B, C))
        dt = _step_padded(dt, 1, padded, stepped=stepped)
        fwd_res = 1
    else:
        x, dt, b, c = _channels_first(x, dt, B, C, padded, stepped)
        fwd_res = (backward_programs(128, target) if native_io else
                   forward_programs(split.forward // block_scan.THREADS, target, packed=starts is not None))
        if affine and not native_io:
            steps = (algebra.selective_step_value(dt, jnp.asarray(dt_bias, jnp.float32)[:, None])
                     if stepped else dt)
            extra = (_exceptional_blocks(x, steps, rates, b, c, skip, entering, split.forward),)

    scan = Scan(rows, padded, channels, states, CHUNK if blocked else chunk, block, family, positions,
                resident, interpret, packed=starts is not None and forked is None, count=count, held=held,
                launch=launch_names.launch_digest(), owned=deterministic_ops_requested(),
                forward_resident=fwd_res,
                blocked=blocked, affine=blocked and affine, native_io=native_io, stepped=stepped,
                tokens=length if split is None and length < chunk else None, priced=priced,
                entering=entering is not None, walks_back=walks_back)
    y, final = scanned(x, dt, rates, b, c, skip, dt_bias, entering, resets, scan, *extra)
    return _tokens_first(y, length) if blocked else y[:, :length], jnp.swapaxes(final, 1, 2)


def _moved(t, written=None) -> int:
    """The bytes a pass moves reading `t` once and writing it in `written`'s dtype (its own where None)."""
    return math.prod(t.shape) * (jnp.dtype(t.dtype).itemsize + jnp.dtype(written or t.dtype).itemsize)


def _backward_operands(scan: Scan, x_dtype, dt_dtype, b_dtype, c_dtype) -> tuple:
    """The operands a backward launch of `scan` takes, as shapes, what a derivation prices it at
    (`Selective._backward_seconds`): `backward`'s channels leading over its blocks' tokens, the channel
    walk's tokens leading over the call's (`walked_backward`), beside the parameter tile, the forward's kept
    entering states and the final state's cotangent."""
    sized = jax.ShapeDtypeStruct
    rows, channels, states = scan.rows, scan.channels, scan.states
    kept = -(-scan.chunks // scan.opening)
    shared = (sized((states + PARAMETER_ROWS, channels), jnp.float32),
              sized((rows, kept, states, channels), jnp.float32))
    dfinal = sized((rows, states, channels), jnp.float32)
    if scan.walks_back:
        tokens = scan.length
        resets = sized((rows, tokens, RESET_WIDTH), jnp.int8) if scan.packed else None
        laid = (sized((rows, tokens, channels), x_dtype), sized((rows, tokens, channels), dt_dtype),
                *(sized((rows, tokens, states), dtype) for dtype in (b_dtype, c_dtype)))
        return (*laid, *shared, resets, sized((rows, tokens, channels), x_dtype), dfinal)
    tokens = whole(scan.length, block_positions(scan.length, scan.positions))
    resets = sized((rows, tokens), jnp.int8) if scan.packed else None
    laid = (sized((rows, channels, tokens), x_dtype), sized((rows, channels, tokens), dt_dtype),
            *(sized((rows, states, tokens), dtype) for dtype in (b_dtype, c_dtype)))
    return (*laid, *shared, resets, sized((rows, channels, tokens), x_dtype), dfinal)


def _channels_first(x, dt, b, c, padded, stepped):
    """The split forward and both reverse walks take whole blocks with time last."""
    return (_leading(x, padded), _step_padded(jnp.moveaxis(dt, 1, -1), 2, padded, stepped=stepped),
            _leading(b, padded), _leading(c, padded))


def _leading(x, padded):
    return zero_padded(jnp.moveaxis(x, 1, -1), axis=x.ndim - 1, size=padded)


def _tokens_first(x, length):
    return jnp.moveaxis(x[..., :length], -1, 1)


def _step_padded(dt, axis: int, size: int, *, stepped: bool):
    """The step `dt` padded on the end of `axis` to `size` tokens, each a token that neither decays nor
    writes: a zero step, or under `Scan.stepped` a pre-activation of `-inf`, whose step `softplus(-inf + b)`
    is zero exactly and its slope zero (`algebra.selective_step`)."""
    if not stepped or dt.shape[axis] == size:
        return zero_padded(dt, axis=axis, size=size)
    return jnp.pad(dt, [(0, size - dt.shape[axis]) if i == axis else (0, 0) for i in range(dt.ndim)],
                   constant_values=-jnp.inf)


def _parameters(A, D, bias, channels: int):
    """`forward`'s parameter tile: the rates `A` transposed (`algebra.selective_decay` takes each times the
    step to its exponential), then the skip and the step's bias (`Scan.stepped`; zeros where the step is
    formed), padded to the stream's rows."""
    bias = jnp.zeros((channels,), jnp.float32) if bias is None else jnp.asarray(bias, jnp.float32)
    padding = jnp.zeros((PARAMETER_ROWS - 2, channels), jnp.float32)
    return jnp.concatenate([A.T, D[None], bias[None], padding])


def _outputs(x, dt, A, B, C, D, bias, entering, resets, scan: Scan, table):
    params = _parameters(A, D, bias, scan.channels)
    if scan.blocked:
        return blocked_forward(x, dt, B, C, params, entering, resets, scan, *table)
    # A forked call's resets are its documents' firsts, which its backward alone reads (`Scan.reset`).
    return forward(x, dt, B, C, params, entering, resets if scan.packed else None, scan, table[:3])


def _scan_primal(x, dt, A, B, C, D, bias, entering, resets, scan: Scan, *table):
    return _outputs(x, dt, A, B, C, D, bias, entering, resets, scan, table)[:2]


def _scan_forward(x, dt, A, B, C, D, bias, entering, resets, scan: Scan, *table):
    kept = dataclasses.replace(scan, entered=True)
    y, final, entered, stored = _outputs(x, dt, A, B, C, D, bias, entering, resets, kept, table)
    return (y, final), (x, dt, A, B, C, D, bias, entered, resets, table, stored)


def _pre_activation_back(dt, bias, ddt, channel_axis: int):
    """A stepped call's pre-activation's and bias's gradients (`Scan.stepped`) from its step's `ddt`, both
    laid with the channels at `channel_axis`: pulled back through `algebra.selective_step`'s own
    derivatives, the binder's (the softplus's derived tangent, `precision.biased`'s fp32 sum of the bias's
    gradient over every token, row 14320), the step formed again in XLA beside them, fused with them; the
    pre-activation's in its own dtype."""
    def step(pre, given):
        return jnp.moveaxis(algebra.selective_step(jnp.moveaxis(pre, channel_axis, -1), given), -1,
                            channel_axis)

    _, pulled = jax.vjp(step, dt, bias)
    return pulled(ddt)


def _scan_backward(scan: Scan, residuals, grads):
    """The scan's gradients from either forward's residuals: the blocked backward's (`_blocked_back`) or the
    channel walk's (`walked_backward`, `Scan.walks_back`), the parameters' summed over the rows, and none for
    a zero state the call entered (`Scan.entering`)."""
    from dew.nn.kernels.templates import launch_names

    x, dt, A, B, C, D, bias, entered, resets, table, stored = residuals
    dy, dfinal = grads
    dy, dfinal = dy.astype(x.dtype), dfinal.astype(jnp.float32)
    parameters = _parameters(A, D, bias, scan.channels)
    if scan.walks_back:
        with launch_names.relaunched(scan.launch):
            dx, ddt, db, dc, da, dd, dstate, dgiven = walked_backward(
                x, dt, B, C, parameters, entered, resets, dy, dfinal, scan)
        # Its gradients laid as the call's operands, tokens leading.
        ddt, dbias = _pre_activation_back(dt, bias, ddt, 2) if scan.stepped else (ddt, None)
    else:
        dx, ddt, db, dc, da, dd, dstate, dgiven, dbias = _blocked_back(
            scan, x, dt, B, C, bias, parameters, entered, resets, table, stored, dy, dfinal)
    inputs = (dx, ddt, db.astype(B.dtype), dc.astype(C.dtype), dstate if scan.entering else None, dgiven)
    (dx, ddt, db, dc, dstate, dgiven), (da, dd, dbias) = derivatives.with_gradients_formed(
        inputs, (da.sum(0).T.astype(A.dtype), dd.sum(0).astype(D.dtype), dbias))
    sides = (dgiven, *(None,) * (len(table) - 1)) if scan.forked else (None,) * len(table)
    return dx, ddt, da, db, dc, dd, dbias, dstate, None, *sides


def _blocked_back(scan: Scan, x, dt, B, C, bias, parameters, entered, resets, table, stored, dy, dfinal):
    """The blocked backward's gradients (`backward`), laid tokens leading as the call lays its operands, the
    step's pulled back to its pre-activation's (`Scan.stepped`): the two forwards supply the same block
    adjoint with different layouts and checkpoints, a split forward's operands channels leading already, a
    channel walk's laid so and padded to whole blocks here. Returns `backward`'s gradients and the step's
    bias's."""
    from dew.nn.kernels.templates import launch_names

    if scan.blocked:
        # Native IO takes the repair flags from the forward, other scans pass them as operands.
        tabled = (stored,) if scan.native_io else table
    else:
        positions = block_positions(scan.length, scan.positions)
        padded = whole(scan.length, positions)
        x, dt, B, C = _channels_first(x, dt, B, C, padded, scan.stepped)
        resets = None if resets is None else _leading(resets[..., 0], padded)
        dy = _leading(dy, padded)
        tabled = ()
        if table:
            given, _, _, firsts, loads, stores = table
            edges = jnp.arange(padded // positions + 1, dtype=jnp.int32) * positions
            ranges = jax.vmap(lambda row: jnp.searchsorted(row, edges, side='left'))(firsts).astype(jnp.int32)
            slots = stored if stored is not None else jnp.zeros((1, *given.shape[1:]), jnp.float32)
            tabled = (given, slots, firsts, loads, stores, ranges)

    with launch_names.relaunched(scan.launch):
        dx, ddt, db, dc, da, dd, dstate, dgiven = backward(x, dt, B, C, parameters, entered, resets, dy,
                                                           dfinal, scan, tabled)
    # Form the pre-activation gradient before restoring the layout so the fp32 step never
    # needs a transpose of its own. The parameter gradients finish before the inputs leave.
    ddt, dbias = _pre_activation_back(dt, bias, ddt, 1) if scan.stepped else (ddt, None)
    if not scan.blocked:
        dx, ddt, db, dc = (_tokens_first(t, scan.length) for t in (dx, ddt, db, dc))
    return dx, ddt, db, dc, da, dd, dstate, dgiven, dbias


_scan = derivatives.bind(
    derivatives.Statement("test_the_selective_scan_holds_its_orders",
                          law=derivatives.Reverse(_scan_forward, _scan_backward), nondiff_argnums=(9,)),
    derivatives.Realization(_scan_primal, kind=derivative_kinds.KernelGlue()))


def splits(dtype, target: targets.GpuTarget, *, forked: bool, training: bool) -> bool:
    """Whether the call may take the split float2 forward over token blocks (`blocked_forward` under the fast
    forms) and its blocked backward, which it takes where it prices below the channel walk
    (`Selective._split`): an unforked bf16 forward on the GPUs whose timing against mamba_ssm qualified it
    (Mamba-2.8B at T2048 on a GH200 and an A100, its compiled temporaries the smaller). Training keeps the
    channel walk, whose split form trailed mamba_ssm past 5% on some cells and lacked a matched peak on
    others: a form becomes a call's default only within 5% of its reference, a gap past that qualified by a
    whole step's A/B of its time and peak first."""
    if forked or training or generation.numerics().forms != 'fast' or jnp.dtype(dtype) != jnp.bfloat16:
        return False
    return target.generation in ('sm80', 'sm90')


@dataclasses.dataclass(frozen=True)
class Tiles:
    """The selective scan's launches' config: the forward's chunk of tokens, the backward's tokens a thread
    and the programs a multiprocessor holds of it (`backward_plan`), or of the channel walk's backward where
    it `walks_back` (`walked_backward`)."""

    chunk: int
    positions: int
    resident: int
    blocked: bool = False
    affine: bool = False
    walks_back: bool = False


@dataclasses.dataclass(frozen=True)
class Selective(base.Template[Tiles]):
    """Mamba's selective scan on the recurrence template (`selective_scan`), its config derived from the
    device's facts (`derived`), its launches named for the compile's reports (`launch_names.launching`), so a
    launch whose kernels spilled steps its backward's tokens down (`refusals.refused_at`). Its operands are
    `dew.nn.mixers.mamba.selective_scan`'s: `x`, `dt` `[B, S, D]`, `A` `[D, N]`, `B`, `C` `[B, S, N]`, `D`
    `[D]`, the entering state `[B, D, N]` or None and documents' first tokens `[B, S]` or None; with `dt_bias`
    `[D]`, `dt` the step's pre-activation (`selective_scan`'s, `Scan.stepped`); `training` where reverse mode
    runs the call, which its derivation reads (`_split`) and its key with it: read from the op's `pulled`,
    which no derivation's key holds, a forward's config answered a gradient's call of the same shapes."""

    name: ClassVar[str] = "mosaic_gpu"
    calibration_family: ClassVar[str | None] = "recurrence"
    config_cls: ClassVar[type[Tiles]] = Tiles
    # Its call carries its derivative, the backward's launch its config's tokens a thread and residency set:
    # a gradient's call is tuned and certified as reverse mode runs it (`tuning.KernelOp.moded`, row 12340).
    CARRIES_DERIVATIVE: ClassVar[bool] = True
    # 3: a forked call's decays libdevice's expf (`Scan.approx_math`) and the forward's B and C staged in fp32
    # (`STAGED`, row 14282), as 2 the backward's exp2, its token-only products and its scans' fused joins (row
    # 1300), change its speed, so a pick measured before them stops matching (`tuning.KernelOp.revision`): a
    # field, as the op's identity reads its fields (`tuning._identity`); a class attribute alone, the instance
    # kept KernelOp's 1 (row 12421).
    # A token-blocked forward is available to opt-in tuning; the default remains the channel walk.
    # 5: a call shorter than a chunk walks its own tokens unpadded, no zero state or resets laid, and a
    # training step's backward may walk its channels (`walked_backward`).
    revision: int = 5

    def _fwd(self, x, dt, A, B, C, D, state=None, starts=None, *, forked: Forked | None = None,
             dt_bias=None, training: bool = False, interpret: bool = False, config: Tiles,
             return_residuals: bool = False):
        from dew.nn.kernels.templates import bundles

        # Whether reverse mode runs the call (`training`) its derivation reads alone (`derived`), keyed with
        # the call's arguments: the launch computes the same either way.
        del return_residuals, training
        family = bundles.of((generation.interpreted_target().generation if interpret
                             else generation.device_generation()), jnp.result_type(x))
        assert family is not None, ("a bundle claims the device's family "
                                    "(`recurrence_selective.selective_kernel`)")
        return selective_scan(x, dt, A, B, C, D, state, starts, family=family, chunk=config.chunk,
                              interpret=interpret, plan=(config.positions, config.resident),
                              forked=forked, blocked=config.blocked, affine=config.affine,
                              dt_bias=dt_bias, walks_back=config.walks_back), None

    def derived(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> Tiles | None:
        """The call's config on `target`: the backward's tokens a thread and residency, its register model's
        fastest plan a compile has not found spilling (`backward_plans`, `refusals.refused_at`; None where
        none holds), stepped down by its plans' order, not halved, or a training step's channel walk's
        backward where it prices below that plan's (`_walked_back`); and the forward's chunk (`_chunk`)."""
        facts, forked = self._facts(ba, target), ba.arguments.get("forked") is not None
        plans = backward_plans(facts, forked=forked)
        chunk = self._chunk(ba, facts, plans[0])
        # A launch whose compile found a kernel spilling steps the plan that sets that kernel's registers: the
        # backward's. The forward's registers no tile sets (its chunk's loop is rolled, `UNROLLED`), so a
        # forward spill leaves no config.
        walks = walk_registers(ba.arguments["A"].shape[-1]) <= facts.multiprocessor.thread_registers
        training = ba.arguments.get("training", False)
        split = self._split(ba, facts, Tiles(chunk, *plans[0]), training=training, walks=walks)
        if training and walks and not (split or forked):
            walked = self._walked_back(ba, facts, Tiles(chunk, *plans[0]))
            if walked is not None and not refusals.refused_at(self, ba, walked, target):
                return walked
        for positions, resident in plans:
            # A plan whose split blocks lower nowhere walks its channels (`SplitBlocks.lowers`, which `legal`
            # refuses), not a refused sole config no kernel runs; a channel walk whose states pass a thread's
            # registers none (`walk_registers`), the split forward's states in shared memory.
            blocked = split and split_blocks(self._length(ba), positions, affine=True).lowers
            if not (blocked or walks):
                continue
            tiles = Tiles(chunk, positions, resident, blocked=blocked, affine=blocked)
            spilled = refusals.refused_at(self, ba, tiles, target)
            if not spilled:
                return tiles
            if not all(name.startswith("selective_scan_backward") for name in spilled):
                return None
        return None

    def _chunk(self, ba: tokamax.BoundArguments, target: targets.GpuTarget, plan: tuple[int, int]) -> int:
        """The forward's chunk on `target` at the backward's `plan`: an unforked call shorter than `CHUNK`
        its own tokens (a decode step's: one chunk, no padding laid or output sliced, no backward block it
        must divide; a forked one's documents walk whole chunks, `DocumentsBack`); else from `CHUNK` the
        longest whose ring a block's shared memory holds (`staged_bytes`), up to a warpgroup's tokens (a
        chunk dividing every backward block), dividing the call's tokens padded to `CHUNK`'s (a longer chunk
        walks no more padding), on a family that hides latency by its resident warps as many of the
        forward's programs a multiprocessor as the chunk before it (`_held_enough`)."""
        length = self._length(ba)
        if length < CHUNK and ba.arguments.get("forked") is None:
            return length
        chunk, padded = CHUNK, whole(length, CHUNK)
        while (2 * chunk <= block_scan.THREADS and padded % (2 * chunk) == 0 and self.staged_bytes(
                ba, Tiles(2 * chunk, *plan), target) <= targets.shared_budget(target)
               and self._held_enough(ba, chunk, target)):
            chunk *= 2
        return chunk

    def _walked_back(self, ba: tokamax.BoundArguments, target: targets.GpuTarget,
                     blocked: Tiles) -> Tiles | None:
        """The channel walk's backward's config (`walked_backward`) where a thread of `target` holds its
        call's tokens (`walked_back_registers`) and it prices below the blocked backward at `blocked`
        (`_backward_seconds`), at the programs a multiprocessor holds at its registers; else None."""
        registers = walked_back_registers(whole(self._length(ba), blocked.chunk))
        programs = backward_programs(registers, target)
        if registers > target.multiprocessor.thread_registers or not programs:
            return None
        walked = dataclasses.replace(blocked, resident=programs, walks_back=True)
        walk, block = (self._backward_seconds(ba, target, tiles) for tiles in (walked, blocked))
        assert walk is not None and block is not None, (
            f"the selective backward's forms priced {walk} walked and {block} blocked on "
            f"{target.generation}: each launch states its walk (`Scan.priced`), so its emission counts it")
        return walked if walk < block else None

    def neighbours(self, ba: tokamax.BoundArguments, config: Tiles) -> list[Tiles]:
        """The configs the opt-in tuner times beside the derived `config` (`variants`, which keeps the legal
        ones): the backward at every other token count a thread's registers hold, each at its own residency
        (`backward_programs`), the other of the blocked backward and the channel walk's at the derived
        tokens, and the derived tokens at one program a multiprocessor fewer; and the forward's chunk halved
        and doubled."""
        facts = self._facts(ba, self.launch_target())
        forked = ba.arguments.get("forked") is not None
        stepped = [Tiles(config.chunk, positions, programs)
                   for positions, programs in backward_fits(facts, forked=forked)
                   if positions != config.positions or config.walks_back]
        walked = walked_back_registers(whole(self._length(ba), config.chunk))
        if not (config.walks_back or forked):
            stepped.append(dataclasses.replace(config, resident=backward_programs(walked, facts),
                                               walks_back=True))
        fewer = [dataclasses.replace(config, resident=config.resident - 1)] if config.resident > 1 else []
        chunks = [dataclasses.replace(config, chunk=chunk) for chunk in (config.chunk // 2, 2 * config.chunk)
                  if CHUNK <= chunk <= block_scan.THREADS]
        # A split forward's backward the blocked one at the derived tokens (`legal`), its residency its own.
        blocking = dataclasses.replace(config, walks_back=False, resident=backward_programs(
            backward_registers(config.positions, forked=forked), facts))
        blocked = [] if forked else [dataclasses.replace(blocking, blocked=True, affine=affine)
                                     for affine in (False, True)]
        return [tiles for tiles in (*stepped, *fewer, *chunks, *blocked) if tiles.resident >= 1]

    def _split(self, ba: tokamax.BoundArguments, target: targets.GpuTarget, walked: Tiles, *,
               training: bool, walks: bool = True) -> bool:
        """Whether the call takes the split float2 forward: where `splits` admits it and it prices below the
        channel walk on `target` (`_forward_seconds`, the walk at its derived tiles `walked`), or the walk
        holds none of its configs (`walks` false: its states past a thread's registers, `walk_registers`),
        the split's states in shared memory. The walk's programs are a row's blocks of channels, a token at a
        time, which underfill a GPU at few rows; the split's are a row's every channel, its float2 work the
        larger, which outweighs a walk that fills the GPU (row 15760)."""
        if not splits(ba.arguments["x"].dtype, target, forked=ba.arguments.get("forked") is not None,
                      training=training):
            return False
        # Neither form traced where the split's blocks lower nowhere (`SplitBlocks.lowers`).
        if not split_blocks(self._length(ba), walked.positions, affine=True).lowers:
            return False
        if not walks:
            return True
        walk, split = (self._forward_seconds(ba, target, dataclasses.replace(walked, blocked=form,
                                                                              affine=form))
                       for form in (False, True))
        assert walk is not None and split is not None, (
            f"the selective forward's forms priced {walk} walked and {split} split on {target.generation}: "
            "each launch states its walk (`Scan.priced`), so its emission counts it")
        return split < walk

    def _forward_seconds(self, ba: tokamax.BoundArguments, target: targets.GpuTarget,
                         tiles: Tiles) -> float | None:
        """The call's forward at `tiles` (the channel walk's, or the split's, `Tiles.blocked`) priced on
        `target`: each launch by the work its emission counts at its residency (`cost.launch_seconds` over
        `emission.launched_kernels`, traced for `target` as attention's `price_config` traces its launch), the
        walk's the programs its shared memory holds (`_forward_held`), the split's its compile's
        (`emission.resident_of`), and the passes XLA lays its operands and output by at the device's rates
        (`_laid`). None where its emission counts a launch's work in none."""
        from dew.nn.kernels.templates import bundles, launch_names

        arguments = ba.arguments
        names = ("x", "dt", "A", "B", "C", "D", "state", "starts")
        operands = [tuning.shapes(arguments.get(name)) for name in names]
        family = bundles.of(target.generation, arguments["x"].dtype)
        assert family is not None, f"no bundle of the template claims {target.generation} (`eligible`)"

        # A stepped call priced as it runs, its walks forming its step (`Scan.stepped`).
        bias = tuning.shapes(arguments.get("dt_bias"))

        def forward(*given, dt_bias=None):
            return selective_scan(*given, family=family, chunk=tiles.chunk,
                                  plan=(tiles.positions, tiles.resident), blocked=tiles.blocked,
                                  affine=tiles.affine, priced=True, dt_bias=dt_bias)

        with generation.assumed(target), launch_names.launching(self, ba, tiles):
            traced = launches.priced_trace(forward, *operands, **({} if bias is None else {"dt_bias": bias}))
        if not (found := emission.launched_kernels(traced.jaxpr)):
            return None
        held = self._forward_held(ba, tiles.chunk, target)

        def resident(kernel) -> int:
            planned = emission.resident_of(kernel) if tiles.blocked else held
            return emission.resident_at(kernel, planned, target)

        launched = self._price_found(found, target, resident)
        return launched + cost.seconds(self._laid(ba, blocked=tiles.blocked, chunk=tiles.chunk), target)

    def _price_found(self, found, target: targets.GpuTarget, resident: Callable) -> float:
        """Price emitted scan launches, skipping residual feature construction on inactive cells."""
        family_name = self.resolved_calibration_family
        if cost.calibration_active(target, family_name):
            return emission.quote_launches(found, target, resident=resident).calibrated(target, family_name)
        return sum(
            cost.launch_seconds(launch.work, emission.launch_programs(kernel), target,
                                warps=launch.warps, resident=resident(kernel))
            for kernel, launch in found
        )

    @staticmethod
    def _laid(ba: tokamax.BoundArguments, *, blocked: bool, chunk: int) -> cost.Work:
        """The passes XLA runs about the forward's launch (`selective_scan`), each a fusion writing an operand
        the launch reads, or the call's output from the launch's, and reading its source once: the split's
        `x`, `dt`, `B` and `C` laid channels leading and its output laid back; the walk's `B` and `C` widened
        to fp32 (`STAGED`) as every thread reads them, padded with them, and `x` and `dt` padded where the
        call's tokens fill no whole `chunk`s. A zero state and unreset tokens lay none (`Scan.entering`,
        `Scan.packed`)."""
        x, dt, b, c = (ba.arguments[name] for name in ("x", "dt", "B", "C"))
        if blocked:
            return cost.Work(device_bytes=2 * _moved(x) + _moved(dt) + _moved(b) + _moved(c), kernels=5)
        padded = x.shape[1] % chunk != 0
        return cost.Work(device_bytes=(_moved(b, STAGED) + _moved(c, STAGED)
                                       + padded * (_moved(x) + _moved(dt))), kernels=2 + 2 * padded)

    def _backward_seconds(self, ba: tokamax.BoundArguments, target: targets.GpuTarget,
                          tiles: Tiles) -> float | None:
        """The call's backward at `tiles` priced on `target`, as `_forward_seconds` prices its forward: its
        launch, the blocked one's or the channel walk's (`Tiles.walks_back`), by the work its emission counts
        at its residency, traced at the operands the training forward leaves it (`_backward_operands`), and
        the passes XLA lays them and its gradients by (`_laid_back`). None where its emission counts none."""
        from dew.nn.kernels.templates import bundles, launch_names

        arguments = ba.arguments
        x, dt, b, c = (arguments[name] for name in ("x", "dt", "B", "C"))
        family = bundles.of(target.generation, x.dtype)
        assert family is not None, f"no bundle of the template claims {target.generation} (`eligible`)"
        rows, length, channels = x.shape
        scan = Scan(rows, whole(length, tiles.chunk), channels, arguments["A"].shape[-1], tiles.chunk,
                    block_scan.THREADS, family, tiles.positions, tiles.resident,
                    packed=arguments.get("starts") is not None, entered=True,
                    owned=deterministic_ops_requested(), stepped=arguments.get("dt_bias") is not None,
                    priced=True, walks_back=tiles.walks_back)
        launch = walked_backward if tiles.walks_back else backward
        with generation.assumed(target), launch_names.launching(self, ba, tiles):
            traced = launches.priced_trace(lambda *given: launch(*given, scan),
                                           *_backward_operands(scan, x.dtype, dt.dtype, b.dtype, c.dtype))
        if not (found := emission.launched_kernels(traced.jaxpr)):
            return None
        launched = self._price_found(
            found, target, lambda kernel: emission.resident_at(kernel, tiles.resident, target))
        return launched + cost.seconds(self._laid_back(ba, tiles), target)

    @staticmethod
    def _laid_back(ba: tokamax.BoundArguments, tiles: Tiles) -> cost.Work:
        """The passes XLA runs about the backward's launch (`_scan_backward`), each reading its source once
        and writing what the launch reads or the call takes: the blocked backward's `x`, `dt`, `B`, `C` and
        the output's cotangent laid channels leading, its `dx`, `ddt`, B's and C's gradients laid back, and
        its `PARTIALS` buffers of B's and C's zeroed and summed; the channel walk's its programs' partials
        summed alone, the call's operands taken as they lie."""
        x, dt, b, c = (ba.arguments[name] for name in ("x", "dt", "B", "C"))
        rows, length, channels = x.shape
        terms = 2 * rows * whole(length, tiles.chunk) * b.shape[-1] * 4
        if tiles.walks_back:
            return cost.Work(device_bytes=(channels // block_scan.THREADS + 1) * terms, kernels=1)
        laid = 2 * _moved(x) + _moved(dt) + _moved(b) + _moved(c)
        return cost.Work(device_bytes=2 * laid + 2 * PARTIALS * terms, kernels=11)

    @staticmethod
    def _length(ba: tokamax.BoundArguments) -> int:
        """The call's tokens, `x`'s second axis."""
        return ba.arguments["x"].shape[1]

    @staticmethod
    def _facts(ba: tokamax.BoundArguments, target: targets.GpuTarget) -> targets.GpuTarget:
        """The facts a call's launches run by: `target`'s, interpreted the interpreted target's
        (`generation.interpreted_target`)."""
        interpreted = ba.arguments.get("interpret", False)
        return generation.interpreted_target() if interpreted else target

    def legal(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget) -> bool:
        forked = ba.arguments.get('forked') is not None
        if (config.affine and not config.blocked) or (config.blocked and forked):
            return False
        # The channel walk's backward takes an unforked channel walk's forward (`walked_backward`).
        if config.walks_back and (config.blocked or forked):
            return False
        # A split scan whose blocks hold no power of two of tokens a thread lowers nowhere
        # (`SplitBlocks.lowers`): refused before any launch, where it was taken and its blocks derived
        # apart (row 15817).
        split = split_blocks(self._length(ba), config.positions, affine=config.affine)
        if config.blocked and not split.lowers:
            return False
        return super().legal(ba, config, self._facts(ba, target))

    def proposes(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget, *,
                 held: Callable[[], bool] | None = None) -> bool:
        """`Template.proposes` under the facts the call's launches run by (`_facts`), as `legal` reads
        them: an interpreted call's register model under the interpreted target's, where the device's ran it
        under a TPU's, which has no multiprocessor (rows 12453, 12467)."""
        return super().proposes(ba, config, self._facts(ba, target), held=held)

    def registers(self, ba: tokamax.BoundArguments, config: Tiles) -> int | None:
        """The backward thread's registers at the config's tokens (`backward_registers`), or the channel
        walk's at the call's (`walked_back_registers`)."""
        if config.walks_back:
            return walked_back_registers(whole(self._length(ba), config.chunk))
        return backward_registers(config.positions, forked=ba.arguments.get("forked") is not None)

    def register_budget(self, config: Tiles) -> int:
        """A thread's share of a multiprocessor's registers at the config's residency."""
        return resources.entry_registers(1, config.resident)

    def staged_bytes(self, ba: tokamax.BoundArguments, config: Tiles, target: targets.GpuTarget) -> int:
        """The shared memory of the config's launches, as the toolkit counts a program's
        (`resources.shared_bytes`), the larger of them: the forward's at its chunk (`forward_allocations`)
        and the backward's at its block (`backward_scratch`, no reduction across warps), or the channel
        walk's at the call's tokens (`walked_back_scratch`), each what its kernel allocates (row 6131)."""
        from dew.nn.kernels.templates import bundles

        arguments = ba.arguments
        x, b = arguments["x"], arguments["B"]
        family = bundles.of(self._facts(ba, target).generation, x.dtype)
        assert family is not None, f"no bundle of the template claims {target.generation} (`eligible`)"
        rates = config.affine and generation.numerics().forms != 'accurate'
        forward = self._forward_bytes(ba, config.chunk, target, blocked=config.blocked, rates=rates)
        scratch = (walked_back_scratch(whole(self._length(ba), config.chunk)) if config.walks_back else
                   backward_scratch(b.shape[-1], block_positions(self._length(ba), config.positions),
                                    forked=arguments.get("forked") is not None, blocked=config.blocked))
        return max(forward, resources.shared_bytes(family, resources.Scope(program=scratch, reduces=False)))

    def _forward_bytes(self, ba: tokamax.BoundArguments, chunk: int, target: targets.GpuTarget, *,
                       blocked: bool = False, rates: bool = False) -> int:
        """The forward's shared memory at `chunk` tokens, as the toolkit counts a program's
        (`forward_allocations`, `resources.shared_bytes`; `rates` the split forward's, `forward_scope`'s)."""
        from dew.nn.kernels.templates import bundles

        arguments = ba.arguments
        x, dt, b = (arguments[name] for name in ("x", "dt", "B"))
        family = bundles.of(self._facts(ba, target).generation, x.dtype)
        assert family is not None, f"no bundle of the template claims {target.generation} (`eligible`)"
        packed, entering = arguments.get("starts") is not None, arguments.get("state") is not None
        return resources.shared_bytes(family, forward_scope(family, chunk, b.shape[-1], (x.dtype, dt.dtype),
                                                            packed, blocked=blocked, rates=rates,
                                                            entering=entering))

    def _held_enough(self, ba: tokamax.BoundArguments, chunk: int, target: targets.GpuTarget) -> bool:
        """Whether the forward's chunk may double past `chunk`: on a family whose consumers issue their own
        loads and synchronous products (mma.sync, no producer warpgroup), which hide their latency by resident
        warps (`resources.hidden`), only where a multiprocessor holds as many of its programs at twice the
        chunk; a family with a producer holds its loads in flight in its ring, where a longer chunk is the
        gain."""
        from dew.nn.kernels.templates import bundles

        family = bundles.of(self._facts(ba, target).generation, ba.arguments["x"].dtype)
        assert family is not None, f"no bundle of the template claims {target.generation} (`eligible`)"
        if family.warpgroups(1) > 1:
            return True
        return self._forward_held(ba, 2 * chunk, target) >= self._forward_held(ba, chunk, target)

    def _forward_held(self, ba: tokamax.BoundArguments, chunk: int, target: targets.GpuTarget) -> int:
        """The channel walk forward's programs, a warpgroup each, a multiprocessor holds at once at `chunk`
        tokens by their shared memory in `target`'s blocks (`resources.shared_programs`, the derivation's
        multiprocessor's reservations and resident warpgroups)."""
        shared, block = self._forward_bytes(ba, chunk, target), targets.shared_budget(target)
        return resources.shared_programs(resources.resident_warpgroups(), shared, block)

    def eligible(self, ba: tokamax.BoundArguments, target: targets.GpuTarget) -> bool:
        """Whether a bundle of the template claims the call's GPU (interpreted, the interpreted bundle) and a
        config of its launches holds the call there (`fits`: its channel walk's states within a thread's
        registers, `walk_registers`, and its programs' shared memory within a block, `staged_bytes`), which
        the route reads (`recurrence_selective.SELECTIVE`'s 'launch')."""
        from dew.nn.kernels.templates import bundles

        claimed = (ba.arguments.get("interpret", False)
                   or bundles.of(target.generation, ba.arguments["x"].dtype) is not None)
        return claimed and bool(self.fits(ba, target))


SELECTIVE = Selective()
"""The selective scan's template launch (`Selective`)."""
