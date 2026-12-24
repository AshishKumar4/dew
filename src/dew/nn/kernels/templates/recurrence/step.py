"""The recurrence template's decode step on Mosaic GPU: a token, or a staged call's few in turn, over a row's
state, a program a row and a block of its value heads' columns, each thread one column of the state
(kernel-templates.md §5).

A decode token reads its whole state once and writes it once; nothing in it is a product worth an MMA. A
thread holds a value column's `Dk` entries in registers, so every sum over the key dimension is its own
(`recurrence.update`'s `k^T S` and `q^T S'`, no exchange), and the key dimension's vectors (the queries and
keys normed and scaled, the decay) are staged once in shared memory, each read there as a scalar by every
thread. A program's warpgroup takes `scan.THREADS` columns: a head's block of them, or where a head is
narrower (Mamba2's 64-wide), as many heads as fill it (`_Block`), each head's scalars laid over its own
columns. The arithmetic is `recurrence.step_reference`'s, fp32 throughout, the held state rounded as it does
(`recurrence._held`): one hook path, the portable math's, which a call's gradient takes too
(`recurrence.step`'s `linear_tangent`).

A staged call's tokens (`steps`) run the same token in a loop: the program's block of the state is read once
into shared memory, each thread's column its own, where every token reads and writes it in the dtype the cache
holds, storing its state after it, so each token's bits are the step's, whatever their count, and the state
is read from the device's memory once rather than at every token.
"""

import contextlib
import dataclasses
import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import fragmented_array as fa
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir.dialects import vector as vector_dialect

from dew import _cache
from dew._rime import facts as cost
from dew.nn import norms, sharding
from dew.nn.kernels import generation, recurrence, recurrence_algebra, short_conv, targets, tuning
from dew.nn.kernels.templates import mosaic, resources, scan
from dew.nn.precision import (
    L2NORM_EPS,
    accurate_exp,
    activation_and_slope,
    logistic_value,
    rms_of_total,
    softplus_series,
)


def read_taps(ref, columns, count: int, lanes_: int, *, interpret: bool) -> tuple:
    """The taps `[lanes, count]` of `columns` (`ref` `[C, K]`, the checkpoint's order, `DepthwiseConv1d`'s), a
    vector `[lanes]` a tap in the scan's layout (`scan.blocked`), the short conv's and the fused decode step's
    (`step._Conv`) alike: each lane's taps read whole once, a thread `width` lanes' `count` taps side by side,
    and split in its registers (`_split_taps`, a shuffle a tap). Read a tap at a time down `[K, C]`, the call
    transposed its weight first, a launch a layer a decode step (row 14174: 12 of an LM_HYBRID B8 step's,
    weight-only work)."""
    width = lanes_ // scan.THREADS
    side_by_side = plgpu.Layout.WG_STRIDED((lanes_, count), vec_size=width * count)
    weights = plgpu.load(ref.at[columns, :], layout=side_by_side, optimized=False).astype(jnp.float32)
    if interpret:
        return tuple(weights[:, tap] for tap in range(count))
    tap_vector = plgpu.ShapeDtypeStruct((lanes_,), jnp.dtype(jnp.float32), layout=scan.blocked(lanes_))
    inline = plgpu.inline_mgpu(arg_types=(side_by_side,), return_type=(tap_vector,) * count)
    return inline(SplitTaps(lanes_, count))(weights)


@dataclasses.dataclass(frozen=True)
class SplitTaps:
    """`read_taps`' body (`plgpu.inline_mgpu`'s): a thread's register of its lanes' `count` taps side by side,
    a vector of its lanes a tap (`vector.shuffle` of every `count`-th element from the tap's). A form of its
    own type, so a launch holding it is keyed by its fields (`kept_lowerings`), not its identity."""

    lanes: int
    count: int

    def __call__(self, ctx, held) -> tuple:
        del ctx
        width, count = self.lanes // scan.THREADS, self.count
        (register,) = held.registers.flat
        lane = fa.WGStridedFragLayout((self.lanes,), vec_size=width)
        return tuple(fa.FragmentedArray(_registers=np.array([vector_dialect.shuffle(
            register, register, list(range(tap, width * count, count)))], dtype=object), _layout=lane,
            _is_signed=None) for tap in range(count))


@dataclasses.dataclass(frozen=True)
class _Block:
    """A program's block of a row's state: `heads` value heads side by side, `columns` columns of each, a
    thread an entry (`heads * columns` is a warpgroup's threads)."""

    heads: int
    columns: int

    @property
    def layout(self):
        return plgpu.Layout.WG_STRIDED((self.heads, self.columns), vec_size=1)


def _block(value_width: int) -> _Block:
    """A program's block at `value_width` columns a head: a warpgroup's columns of one head, or of as many
    narrower heads as fill it."""
    columns = min(value_width, scan.THREADS)
    return _Block(scan.THREADS // columns, columns)


def fits(shape: tuple[int, ...], whole: bool) -> bool:
    """Whether a state of `shape` `[rows, Hv, Dk, Dv]` steps here: its key dimension the key vectors' (a
    whole number of a warpgroup's), its value heads a whole number of programs' blocks (`_block`: a power of
    two narrower than a warpgroup, as many heads as fill one dividing the heads, or a whole number of
    warpgroups); a head a warpgroup wide where a hook reads it `whole` (a gated norm over a head)."""
    _, value_heads, key_width, value_width = shape
    block = _block(value_width)
    tiles = (value_width % block.columns == 0 and value_heads % block.heads == 0
             and scan.THREADS % block.columns == 0)
    return key_width % scan.THREADS == 0 and tiles and (not whole or value_width == scan.THREADS)


STEP_SCALARS = 16
"""The registers a step's thread holds at its key loop's peak beside a turn's `UNROLLED` state rows and
their keys' three staged entries (query, key, decay): each sum's pairwise partials, the token's value,
write and correction, and its addresses, which bound ptxas's least spill-free cap at one and two
warpgroups over every step's hooks."""


STATE_ONLY_SCALARS = 2
"""The registers a state-only step's thread (`readout=False`, a fold's) holds beside a step's: ptxas's least
spill-free cap for a one-token fold over 128-wide heads on an sm103 is two past the step's own, which
spilled 8 bytes at it (its key loop's loads, no readout's sums and norm between them, scheduled deeper)."""


def step_registers(history: int = 0, readout: bool = True) -> int:
    """The registers a step's thread holds (`STEP_SCALARS`), at one warpgroup or two, beside the `history`
    entries it carries from token to token (`_Conv.moved_past`); a state-only step's more
    (`STATE_ONLY_SCALARS`)."""
    return UNROLLED * (1 + 3) + STEP_SCALARS + history + (0 if readout else STATE_ONLY_SCALARS)


def _scratch(hooks: recurrence.Hooks, shape: tuple[int, ...], halves: int, tokens: jnp.dtype | None
             ) -> tuple:
    """A program's scratch over a state of `shape`: each warpgroup's key vectors and its reductions'
    exchange, two warpgroups' joins (`_joining`), and over several tokens its block of the state, in the
    dtype the cache holds (`tokens`, None for one token's)."""
    block, key_width = _block(shape[3]), shape[2]
    held = () if tokens is None else (plgpu.SMEM((block.heads, key_width, block.columns), tokens),)
    return (plgpu.SMEM((halves, block.heads, 3 + hooks.own_weight, key_width), jnp.float32),
            plgpu.SMEM((halves, 2, scan.THREADS // scan.WARP), jnp.float32),
            *_joining(halves, block, tokens is not None), *held)


def _shared(scratch: tuple) -> int:
    """The shared memory `scratch` (`_scratch`) takes a program, in bytes."""
    return sum(math.prod(each.shape) * jnp.dtype(each.dtype).itemsize for each in scratch
               if not isinstance(each, plgpu.Barrier))


def holds(hooks: recurrence.Hooks, shape: tuple[int, ...], dtype: jnp.dtype, *, interpret: bool) -> bool:
    """Whether `steps` runs over a state of `shape` in `dtype`: a program's shared memory holds its block of
    it (`_scratch`)."""
    return _shared(_scratch(hooks, shape, 1, jnp.dtype(dtype))) <= targets.shared_budget(_target(interpret))


def _target(interpret: bool) -> targets.GpuTarget:
    """The GPU a step's launch runs on, or is interpreted as."""
    return generation.interpreted_target() if interpret else generation.gpu_target()


def _resident(halves: int, target: targets.GpuTarget, history: int = 0, shared: int = 0, *,
              readout: bool = True) -> int:
    """The step's resident programs at one or two warpgroups, with no producer: those whose threads'
    registers a multiprocessor holds (a state-only step's, without its `readout`), and whose `shared`
    memory it does."""
    programs = resources.thread_programs(target, halves * scan.THREADS, step_registers(history, readout))
    return min(programs, targets.shared_budget(target) // shared) if shared else programs


def _plan(key_width: int, programs: int, target: targets.GpuTarget, history: int = 0,
          shared: Callable[[int], int] = lambda halves: 0, *, readout: bool = True) -> tuple[int, int]:
    """The warpgroups a program's keys split between and the programs a multiprocessor holds of it, for a
    grid of `programs` on `target`. Two halves where the keys are a power of two of whole turns
    (`UNROLLED`) each and the grid of two-warpgroup programs is one wave of the device (`_resident` at two
    on each multiprocessor): each half walks half the keys, its sums a subtree of XLA's pairwise order, the
    two joined at its top (`_Halves.joined_sums`), so the sums are the one warpgroup's bit for bit. Past a
    wave the multiprocessors are full at one warpgroup a program and a split only adds its join; within
    one, a warpgroup walking a head's keys alone leaves the device underfilled. `history` and `shared` (a
    count of halves' bytes) are the registers and shared memory several tokens' programs hold besides."""
    whole = key_width & (key_width - 1) == 0 and key_width >= 2 * UNROLLED
    # A GPU whose multiprocessors no fact states is held one wave of its residency.
    wave = cost.wave(target.multiprocessors, _resident(2, target, history, shared(2), readout=readout))
    halves = 2 if whole and programs <= wave else 1
    return halves, _resident(halves, target, history, shared(halves), readout=readout)


def _joining(halves: int, block: "_Block", several: bool) -> tuple:
    """The shared memory and barriers two halves join their sums through (`_Halves.joined_sums`) and, over
    `several` tokens, meet at after each (`_Halves.met`); none for one."""
    if halves == 1:
        return ()
    return (plgpu.SMEM((JOINS, halves, block.heads, block.columns), jnp.float32),
            plgpu.Barrier(num_arrivals=halves, num_barriers=JOINS + several))


@contextlib.contextmanager
def donated_state():
    """Within it the program being traced owns the recurrent states it steps and donates them (a serving
    step's cache, `dew.inference.serving_kernel`): each step updates its state in place, one operand its
    launch reads and writes (`jax.new_ref`), so the donated buffer is the next state's. Returned as an output
    of its own, the launch wrote the next state apart, which the donated cache then copied back, 4 MiB a
    layer a step (row 14174: an LM_HYBRID B8 decode's 12). Outside it, a caller that keeps its state (a
    state not donated, which an in-place update would have XLA copy first) takes the state's own output.
    JAX keys its trace and compile caches on it (`dew._cache.DONATED_STATE`): a jitted function traced on
    one side of it traces again on the other."""
    with _cache.DONATED_STATE(1):
        yield


def step(hooks: recurrence.Hooks, operands: recurrence.Step, *, dtype, family: mosaic.Family,
         interpret: bool = False, outputs: bool = True):
    """`recurrence.step`'s launch on Mosaic GPU: `(output [rows, Hv, Dv], the moved history or None,
    state')`, the state as it is held, an idle row's (`Step.active`) as it came and its output zeros, its
    program's warpgroups and residency planned for its grid on the target (`_plan`); the state updated in
    place where the tracing program donates it (`donated_state`) outside a checked map (`sharding.checked`:
    a ref takes no manual axes' type, and its frozen state keeps its own where the launch's output varies
    with its other operands)."""
    rows, value_heads, key_width, value_width = operands.state.shape
    block = _block(value_width)
    programs = rows * (value_heads // block.heads) * (value_width // block.columns)
    target = _target(interpret)
    # Not inside a checked map: there a launch types its next state as varying where its operands do
    # (`launches`), which a ref frozen from the state's own type does not (a replicated initial state beside
    # a split `active` came back replicated, and a `psum` of it then refused under `jax_auto_pcast=False`).
    in_place = _cache.DONATED_STATE.value > 0 and not sharding.checked()
    return _launched(hooks, operands, dtype=dtype, family=family,
                     plan=_plan(key_width, programs, target, readout=outputs), interpret=interpret,
                     in_place=in_place, tokens=False, outputs=outputs)


def steps(hooks: recurrence.Hooks, operands: recurrence.Step, *, dtype, family: mosaic.Family,
          interpret: bool = False, last: bool = False, outputs: bool = True):
    """`recurrence.steps`' launch on Mosaic GPU, over a state its shared memory holds a block of (`holds`):
    `(output [rows, S, Hv, Dv], the history after each token or None, the state after each token)`, each
    token `step`'s over the history and state the one before it left; with `last`, the history and the
    state after the last token alone, an idle token's leaving them as they were, written once; without
    `outputs` (a fold of a row's accepted tokens, `last`), no output, its tokens' norms and stores none."""
    rows, value_heads, key_width, value_width = shape = operands.state.shape
    block = _block(value_width)
    held = operands.state.dtype
    history = 0 if operands.held is None else operands.held.shape[1] * (1 + 2 * block.heads)
    plan = _plan(key_width, rows * (value_heads // block.heads) * (value_width // block.columns),
                 _target(interpret), history, lambda halves: _shared(_scratch(hooks, shape, halves, held)),
                 readout=outputs)
    return _launched(hooks, operands, dtype=dtype, family=family, plan=plan, interpret=interpret,
                     in_place=False, tokens=True, last=last, outputs=outputs)


@tuning.lowered_once(("hooks", "dtype", "family", "plan", "interpret", "in_place", "tokens", "last",
                      "outputs"))
def _launched(hooks: recurrence.Hooks, operands: recurrence.Step, *, dtype, family: mosaic.Family,
              plan: tuple[int, int], interpret: bool, in_place: bool, tokens: bool, last: bool = False,
              outputs: bool = True):
    """`step`'s launch at `plan`, its warpgroups and residency (`_plan`), its state an operand it reads and
    writes where `in_place`, else an output of its own; or, over `tokens`, `steps`'. Lowered once a
    configuration (`tuning.lowered_once`), as a model's layers' identical steps share it."""
    given = recurrence.read(hooks, operands)
    state = given['state']
    rows, value_heads, key_width, value_width = state.shape
    # The rows an operand of a token's own leads with, then the tokens where the launch takes several.
    count = given['token' if hooks.conv is not None else 'value'].shape[1] if tokens else None
    lead = (rows,) if count is None else (rows, count)
    # A row's entry a head, `[rows, Hv]`, as the token's step takes its write gate and scalar decay (a key
    # dimension's gates and decay a row's vector a head, `[rows, Hv, Dk]`, as they come).
    for name in ('beta',) + (('gate', 'log_decay') if hooks.decay == 'scalar' else ()):
        if name in given:
            given[name] = given[name].reshape(*lead, -1)
    key_heads = (recurrence._pieces(value_heads, key_width, value_width, given['token'].shape[-1])
                 if hooks.conv is not None else given['query'].shape[-2])
    if 'weight' in given:
        # The norm's weight a row, as a program's block reads its columns.
        given['weight'] = given['weight'][None]
    operand = given['token' if hooks.conv is not None else 'value'].dtype
    out_dtype = jnp.dtype(operand if dtype is None else dtype)
    active = (jnp.ones(lead, jnp.int32) if operands.active is None
              else jnp.asarray(operands.active).astype(jnp.int32))
    names = tuple(given)
    block, (halves, resident) = _block(value_width), plan

    def entry(active_ref, *refs):
        inputs = dict(zip(names, refs[:len(names)], strict=True))
        moving = 1 if hooks.conv is not None else 0
        rest = list(refs[len(names):])
        # In place, the state's ref the launch reads; else its own output.
        state_out = inputs['state'] if in_place else rest.pop(0)
        moved, rest = rest[:moving], rest[moving:]
        out_ref = rest.pop(0) if outputs else None
        (vectors, exchanged), joining = rest[:2], rest[2:]
        shared = joining.pop() if tokens else None
        partials, joined = joining if joining else (None, None)
        half = lax.axis_index("wg") if halves > 1 else 0
        _program(hooks, inputs, active_ref, (state_out, moved[0] if moved else None, out_ref),
                 (vectors.at[half], exchanged.at[half], _Halves(halves, half, partials, joined), shared),
                 block=block, group=value_heads // key_heads, key_heads=key_heads,
                 count=count, last=last, interpret=interpret)

    # What each token leaves, a leading axis of the tokens where the launch takes several and keeps each's.
    left = () if last else lead[1:]
    history = ((jax.ShapeDtypeStruct((*left, *given['held'].shape), given['held'].dtype),)
               if hooks.conv is not None else ())
    out_type = (*(() if in_place else (jax.ShapeDtypeStruct((*left, *state.shape), state.dtype),)), *history,
                *((jax.ShapeDtypeStruct((*lead, value_heads, value_width), out_dtype),) if outputs else ()))
    launched = mosaic.kernel(entry, out_type=out_type,
                             grid=(rows, value_heads // block.heads, value_width // block.columns),
                             grid_names=("rows", "heads", "columns"), warpgroups=halves,
                             compiled=mosaic.compiler_params(resident=resident),
                             interpret=interpret, family=family.name,
                             # A state-only launch (a fold's) is a program of its own, named so.
                             name=f"recurrence_step{'s' if tokens else ''}{'' if outputs else '_state'}",
                             scratch=_scratch(hooks, state.shape, halves, state.dtype if tokens else None))
    if not in_place:
        state_out, *moved = launched(active, *given.values())
    else:
        given['state'] = jax.new_ref(state)
        moved = list(launched(active, *given.values()))
        state_out = jax.freeze(given['state'])
    out = moved.pop() if outputs else None
    return out, moved[0] if moved else None, state_out


JOINS = 3
"""The sums a token's halves join, each through a slot and a barrier of its own (`_stepped`'s: the query's and
key's reads before the update, the query's read of the write in it)."""


@dataclasses.dataclass(frozen=True)
class _Halves:
    """A program's warpgroups each walking `count`'s share of the keys, this one the `index`-th
    (`_plan`): the sums over its keys joined through `partials` `[JOINS, halves, heads, columns]`, each a
    slot and a barrier of `joined` of its own (`JOINS`)."""

    count: int
    index: jax.Array | int
    partials: jax.Ref | None
    """None for one warpgroup (`_joining`'s none), as `joined`."""
    joined: jax.Ref | None

    def first(self, effect) -> None:
        """`effect()` by the first half alone (a store both halves would make alike)."""
        if self.count == 1:
            effect()
        else:
            pl.when(self.index == 0)(effect)

    def keys(self, key_width: int) -> tuple:
        """This half's first key and its keys' count."""
        span = key_width // self.count
        return self.index * span, span

    def joined_sums(self, part: jax.Array, slot: int, layout, interpret: bool) -> jax.Array:
        """`part`, this half's sum over its keys `[heads, columns]`, joined with the other half's: their sum
        the earlier half's on the left, XLA's pairwise order's top (each half a subtree of it)."""
        if self.partials is None or self.joined is None:
            return part
        plgpu.store(self.partials.at[slot, self.index], part, optimized=False)
        self._met(slot, interpret)
        halves = [plgpu.load(self.partials.at[slot, h], layout=layout, optimized=False)
                  for h in range(self.count)]
        total = halves[0]
        for other in halves[1:]:
            total = total + other
        return total

    def met(self, interpret: bool) -> None:
        """Every thread of the program past a token's reads of shared memory, which the next token writes
        again: its key vectors, and the other half's sums."""
        if self.joined is None:
            mosaic.synced(interpret)
        else:
            self._met(JOINS, interpret)

    def _met(self, barrier: int, interpret: bool) -> None:
        mosaic.synced(interpret)
        assert self.joined is not None, "one warpgroup meets no other"
        plgpu.barrier_arrive(self.joined.at[barrier])
        plgpu.barrier_wait(self.joined.at[barrier])


@dataclasses.dataclass(frozen=True)
class _Token:
    """A program's token: its row, its block's value heads (`heads`, `block.heads` of them from `first`),
    their key heads and its value columns; and its `index` among a launch's several, None for the one."""

    row: jax.Array
    first: jax.Array
    heads: tuple
    keyed: tuple
    columns: pl.Slice
    block: _Block
    index: jax.Array | int | None = None
    final: int | None = None
    """The last token's index where a launch keeps what the last alone leaves (`steps`' `last`), None where
    it keeps each's."""

    @property
    def at(self) -> tuple:
        """The leading index of its own operands and its output: its row, then itself among several."""
        return (self.row,) if self.index is None else (self.row, self.index)

    @property
    def left(self) -> tuple:
        """The leading index of the history and the state it leaves: itself among several, then its row;
        its row alone where the launch keeps the last token's (`final`)."""
        return (self.row,) if self.index is None or self.final is not None else (self.index, self.row)

    def leaving(self, store) -> None:
        """`store()`, the history or state it leaves written out, by every token, or by the last alone where
        the launch keeps its alone (`final`): each before it leaves what it held to the next."""
        if self.final is None:
            store()
        else:
            pl.when(self.index == self.final)(store)

    @property
    def head(self):
        """Its first value head (the one a conv or a gated norm reads, a block of one head)."""
        return self.heads[0]

    def tile(self, ref):
        """`ref`'s block of the token's own operand at its heads and columns, fp32 `[heads, columns]`."""
        return self.loaded(ref.at[(*self.at, pl.ds(self.first, self.block.heads), self.columns)])

    def loaded(self, ref):
        """The block `ref` names, a thread an entry, in fp32."""
        return plgpu.load(ref, layout=self.block.layout, optimized=False).astype(jnp.float32)

    def per_head(self, scalars):
        """`scalars`, one a head of the block, laid over each head's columns `[heads, columns]` (a block
        of one head's scalar as it is)."""
        if self.block.heads == 1:
            return scalars[0]
        shape = (self.block.heads, self.block.columns)
        rows = plgpu.layout_cast(lax.broadcasted_iota(jnp.int32, shape, 0), self.block.layout)
        laid = scalars[-1]
        for index in range(self.block.heads - 2, -1, -1):
            laid = jnp.where(rows == index, scalars[index], laid)
        return laid


@dataclasses.dataclass(frozen=True)
class _Memory:
    """A program's block of its row's state, a key's row at a time (`tile`, `stored`): read from `entering`
    and written to `leaving`, the same ref where the state steps in place; and over several tokens, held in
    `shared`, which the first is read into (`opened`) and every token reads and writes, storing what it
    leaves besides. Each thread's positions its own (`scan.owned_store`), read before by the thread that
    writes them: a store a key, the step's state walk waited on two warpgroup barriers a key."""

    token: _Token
    entering: jax.Ref
    leaving: jax.Ref
    shared: jax.Ref | None

    @property
    def dtype(self) -> jnp.dtype:
        return self.leaving.dtype

    @property
    def in_place(self) -> bool:
        return self.leaving is self.entering

    def _block(self, ref, lead: tuple, k):
        token = self.token
        return ref.at[(*lead, pl.ds(token.first, token.block.heads), k, token.columns)]

    def _held(self, k):
        block = self.token.block
        assert self.shared is not None, "one token's step holds no block of its state"
        return self.shared.at[pl.ds(0, block.heads), k, pl.ds(0, block.columns)]

    def opened(self, first, span: int) -> None:
        """The entering state's `span` keys from `first` read into the shared block."""
        def held(k, tile):
            scan.owned_store(self._held(first + k), tile.astype(self.dtype))
        _walked_keys(span, lambda k: self._entering(first + k), held)

    def _entering(self, k):
        return self.token.loaded(self._block(self.entering, (self.token.row,), k))

    def tile(self, k):
        """Key `k`'s row of the block as the token enters with it, fp32 `[heads, columns]`."""
        return self._entering(k) if self.shared is None else self.token.loaded(self._held(k))

    def stored(self, k, value) -> None:
        """`value` key `k`'s row of the block as the token leaves it."""
        kept = value.astype(self.dtype)
        if self.shared is not None:
            scan.owned_store(self._held(k), kept)
        self.token.leaving(lambda: scan.owned_store(self._block(self.leaving, self.token.left, k), kept))


def _program(hooks, inputs, active_ref, outputs, scratch, *, block: _Block, group: int, key_heads: int,
             count: int | None, interpret: bool, last: bool = False):
    """A program's tokens in turn, `count` of them (`steps`) or the one (`step`, None): each's queries, keys
    and values (the conv's, `_Conv`, where the prologue takes one), each head's key vectors staged, its block
    of the state stepped, its output (where an `out_ref` takes one) and state stored, and the conv's history
    moved; an idle token's state and history kept and its output zeros."""
    vectors, exchanged, halves, shared = scratch
    state_out, moved, out_ref = outputs
    first = lax.axis_index("heads") * block.heads
    heads = tuple(first + index for index in range(block.heads))
    row = _Token(lax.axis_index("rows"), first, heads, tuple(head // group for head in heads),
                 pl.ds(lax.axis_index("columns") * block.columns, block.columns), block,
                 final=count - 1 if last and count is not None else None)
    state_ref = inputs['state']
    key_width = state_ref.shape[2]
    start, span = halves.keys(key_width)
    conv = (_Conv(inputs, moved, row, hooks.conv, key_heads, key_width, state_ref.shape[3], group,
                  interpret) if hooks.conv is not None else None)

    def stepped(index, history):
        token = dataclasses.replace(row, index=index)
        memory = _Memory(token, state_ref, state_out, shared)
        active = active_ref[token.at] != 0
        convolving = None
        if conv is not None:
            windows = conv.windows(token, history)
            history = conv.moved_past(windows, history, active)
            halves.first(functools.partial(conv.write, token, history))
            convolving = functools.partial(conv.convolved, windows)

        @pl.when(active)
        def _():
            if convolving is None:
                keyed = [(_keyed(inputs['query'], token, p), _keyed(inputs['key'], token, p))
                         for p in range(block.heads)]
                value = token.tile(inputs['value'])
            else:
                convolved = convolving()
                keyed = [convolved[1 + 2 * p:3 + 2 * p] for p in range(block.heads)]
                # The block's heads' values, a thread a channel as the block lays them (`_Block.layout`).
                value = convolved[0].reshape(block.heads, block.columns)
            writes = [_staged(hooks, inputs, token, p, keyed[p][0], keyed[p][1], vectors, exchanged,
                              interpret=interpret, readout=out_ref is not None) for p in range(block.heads)]
            mosaic.synced(interpret)
            out = _stepped(hooks, memory, value, vectors, token.per_head(writes), halves, interpret=interpret,
                           readout=out_ref is not None)
            if out_ref is not None:
                out = _epilogue(hooks, inputs, token, out, value, exchanged, dtype=out_ref.dtype,
                                interpret=interpret)
                halves.first(lambda: _put(out_ref, token, out))
            if count is not None:
                halves.met(interpret)

        @pl.when(active_ref[token.at] == 0)
        def _():
            if not memory.in_place:
                # An idle token's state as it came, where the next is an output of its own.
                _walked_keys(span, lambda k: memory.tile(start + k),
                             lambda k, tile: memory.stored(start + k, tile))
            if out_ref is not None:
                halves.first(lambda: _put(out_ref, token,
                                          jnp.zeros((block.heads, block.columns), jnp.float32)))
        return history

    history = None if conv is None else conv.held()
    if count is None:
        stepped(None, history)
        return
    _Memory(row, state_ref, state_out, shared).opened(start, span)
    lax.fori_loop(0, count, stepped, history)


def _put(ref, token: _Token, value) -> None:
    """`value` `[heads, columns]` the token's block of the output `ref`, each thread's positions its own."""
    scan.owned_store(ref.at[(*token.at, pl.ds(token.first, token.block.heads), token.columns)],
                     value.astype(ref.dtype))


def _keyed(ref, token: _Token, index: int):
    """The token's queries or keys for its block's `index`-th head, its key head's `[Dk]`, fp32."""
    at = ref.at[(*token.at, token.keyed[index])]
    return plgpu.load(at, layout=scan.blocked(ref.shape[-1]), optimized=False).astype(jnp.float32)


def _key_entry(vectors, token: _Token, which: int, k: int):
    """Key dimension `k`'s entry of each head's staged vector `which` (0 queries, 1 keys, 2 decay), laid over
    its head's columns."""
    return token.per_head([vectors[p, which, k] for p in range(token.block.heads)])


@dataclasses.dataclass(frozen=True)
class _Conv:
    """A program's view of the prologue's conv (`recurrence.Conv`): a token's channels `[C]`, its row's
    history `[rows, K - 1, C]`, taps `[C, K]` (the checkpoint's order, `read_taps`) and bias `[C]`, in
    the conv's order of queries, keys and values
    (`recurrence.conv_pieces`); its streams the block's heads' values, contiguous, then each block head's key
    head's queries and keys; the moved history it writes, the queries' and keys' by their key head's first
    value head."""

    inputs: dict
    moved: jax.Ref
    token: _Token
    conv: recurrence.Conv
    key_heads: int
    key_width: int
    value_width: int
    group: int
    interpret: bool

    @property
    def pieces(self):
        """Each stream's first channel and width: the block's values, then each head's queries and keys."""
        block = self.token.block
        whole = recurrence.conv_pieces(self.conv, self.key_heads, self.value_heads, self.key_width,
                                       self.value_width)
        # The token's columns of its heads: a block of narrower heads takes each whole.
        values = (whole['v'][0] + self.token.first * self.value_width + self.token.columns.start,
                  block.heads * block.columns)
        return (values, *((whole[name][0] + keyed * self.key_width, self.key_width)
                          for keyed in self.token.keyed for name in 'qk'))

    @property
    def value_heads(self) -> int:
        return self.group * self.key_heads

    def _load(self, ref, first, width):
        return plgpu.load(ref.at[pl.ds(first, width)], layout=scan.blocked(width), optimized=False)

    def held(self):
        """Each stream's history entering the launch, `K - 1` vectors fp32 oldest first."""
        held = self.inputs['held']
        return [[self._load(held.at[self.token.row, j], first, width).astype(jnp.float32)
                 for j in range(held.shape[1])] for first, width in self.pieces]

    def windows(self, token: _Token, history):
        """Each stream's conv window at `token`, `K` vectors fp32 oldest first: its `history` rounded to the
        token's dtype, as the layer's conv reads it, then the token."""
        given = self.inputs['token']
        return [[*(row.astype(given.dtype).astype(jnp.float32) for row in rows),
                 self._load(given.at[token.at], first, width).astype(jnp.float32)]
                for rows, (first, width) in zip(history, self.pieces, strict=True)]

    def moved_past(self, windows, history, active):
        """Each stream's history past a token of `windows`: all but its oldest vector, as the cache holds
        them (`moved`'s dtype), or an idle token's (`active`) as it was."""
        def kept(new, old):
            return jnp.where(mosaic.laid(active, old), new.astype(self.moved.dtype).astype(jnp.float32), old)
        return [[kept(new, old) for new, old in zip(window[1:], rows, strict=True)]
                for window, rows in zip(windows, history, strict=True)]

    def convolved(self, windows):
        """Each stream's taps over its window, oldest first (`short_conv.preactivation`'s order), then its
        bias, then the activation: the block's values, then each head's queries and keys."""
        taps = self.inputs['taps']
        streams = []
        for window, (first, width) in zip(windows, self.pieces, strict=True):
            weights = list(read_taps(taps, pl.ds(first, width), len(window), width, interpret=self.interpret))
            bias = (self._load(self.inputs['conv_bias'], first, width).astype(jnp.float32) if self.conv.bias
                    else None)
            pre = short_conv.preactivation(window, weights, bias)
            # SiLU as the reference's, the input times its sigmoid.
            streams.append(pre if self.conv.activation is None else pre * logistic_value(pre))
        return tuple(streams)

    def write(self, token: _Token, rows):
        """Each stream's history past `token`: the block's values', and each head's queries' and keys' where
        the head is its key head's first."""
        def store(piece, history):
            # Each thread's channels its own, as `_load` read them (`scan.owned_store`).
            def written():
                for j, row in enumerate(history):
                    scan.owned_store(self.moved.at[(*token.left, j, pl.ds(*piece))],
                                     row.astype(self.moved.dtype))
            token.leaving(written)

        pieces = self.pieces
        store(pieces[0], rows[0])
        for p, head in enumerate(self.token.heads):
            @pl.when(head % self.group == 0)
            def _(p=p):
                store(pieces[1 + 2 * p], rows[1 + 2 * p])
                store(pieces[2 + 2 * p], rows[2 + 2 * p])


def _staged(hooks, inputs, token: _Token, index: int, query, key, vectors, exchanged, *, interpret: bool,
            readout: bool = True):
    """The block's `index`-th head's key vectors in `vectors[index]`, fp32: its queries normed and scaled,
    its keys normed (rows 0 and 1), its decay a key dimension (row 2) and the readout's weight of its own
    write where the hooks read one (row 3, `Hooks.own_weight`), as `recurrence.step_reference`'s prologue
    and gates form them; its write gate returned, a scalar. Without a `readout` (a state-only step), the
    query's and the readout weight's none."""
    key_width = vectors.shape[2]
    layout = scan.blocked(key_width)
    if hooks.l2norm:
        normed = [x * scan.inverse_norm(x, L2NORM_EPS, exchanged, interpret=interpret)
                  for x in ((query, key) if readout else (key,))]
        query, key = normed if readout else (query, normed[0])
        query = query * (key_width ** -0.5 if hooks.scale is None else hooks.scale)
    elif hooks.scale is not None:
        query = query * hooks.scale
    decay, write = _gates(hooks, inputs, token.at, token.heads[index], layout)
    own = ((plgpu.load(inputs['own'].at[token.heads[index]], layout=layout, optimized=False)
            .astype(jnp.float32),) if hooks.own_weight and readout else ())
    rows = ((0, query),) if readout else ()
    for row, value in (*rows, (1, key), (2, jnp.broadcast_to(decay, (key_width,))), *((3, x) for x in own)):
        plgpu.store(vectors.at[index, row], value, optimized=False)
    return write


def _gates(hooks, inputs, at, head, layout):
    """Value head `head`'s decay (a scalar, or a key dimension's vector in `layout`) and write gate (a
    scalar) at the token's leading index `at` (`_Token.at`), as `recurrence.step_reference`'s `_gates` form
    them."""
    def scalar(name):
        """A row's entry a head (`[rows, Hv]`), fp32."""
        return inputs[name][(*at, head)].astype(jnp.float32)

    def headed(name):
        """A head's entry (`[Hv]`), fp32."""
        return inputs[name][head].astype(jnp.float32)

    def keyed(ref):
        """A key dimension's vector of `ref` in `layout`, fp32."""
        return plgpu.load(ref, layout=layout, optimized=False).astype(jnp.float32)

    one = jnp.float32(1.0)
    if hooks.gates is not None:
        # The gates' one law (`recurrence.gate_law`) in registers: a head's gate, or each key dimension's
        # over the head's rate.
        if hooks.decay == 'vector':
            gate, bias = keyed(inputs['gate'].at[(*at, head)]), keyed(inputs['bias'].at[head])
        else:
            gate, bias = scalar('gate'), headed('bias')
        beta = scalar('beta') if hooks.gates.write == 'sigmoid' else None
        log_decay, write = recurrence.gate_law(hooks.gates, gate, headed('log_a'), bias, beta,
                                               exp=accurate_exp, softplus_of=softplus_series,
                                               logistic_of=logistic_value)
        return accurate_exp(log_decay), write
    if hooks.rated:
        write = scalar('beta')
        return jnp.exp(headed('rate') * write), write
    write = scalar('beta') if hooks.gated_write else one
    if hooks.decay == 'none':
        return one, write
    if hooks.decay == 'vector':
        return jnp.exp(keyed(inputs['log_decay'].at[(*at, head)])), write
    return jnp.exp(scalar('log_decay')), write


def _stepped(hooks, memory: _Memory, value, vectors, write, halves: _Halves, *, interpret: bool,
             readout: bool = True):
    """`recurrence.update` over the block's column of the state, read from `memory` and written there as it
    is held (`recurrence._held`), the output `(g q)^T S + q^T ((beta k) c^T)`: under the
    delta rule its sums over the keys before the update (the decayed query's and key's reads of the state)
    one pass over the state and its update another, which sums the query's read of the write; without it,
    nothing corrected, both reads summed in the update's one pass (two would read the state twice). Each
    key dimension's vectors are read from `vectors` as each head's
    scalars (`_key_entry`) and each sum over the keys a pairwise tree (`_summed_keys`), the program's
    warpgroups each walking a share of the keys, their sums joined (`_Halves`), not every key's entry held
    at once, which spills a wide column. Without a `readout` (a state-only step, a fold's), the update alone:
    under the delta rule the key's read of the state, which corrects the value it writes, and no query's
    read or its join; None returned."""
    token = memory.token
    start, span = halves.keys(memory.entering.shape[2])
    layout = token.block.layout

    def entry(which, k):
        return _key_entry(vectors, token, which, start + k)

    def row(k):
        return memory.tile(start + k)

    def read(k, tile):
        """The query's read of the state: decayed where it reads the state after the update (apart from its
        own write too, `recurrence.Hooks.reads` 'apart')."""
        return (entry(0, k) if hooks.reads == 'before' else entry(0, k) * entry(2, k)) * tile

    # The query's read of the write: whole where it reads the state after the update, and its own weight's
    # added where given (row 3, `recurrence.update`), none where it reads the state entering the token or
    # apart from its own write alone.
    reads_write = hooks.reads == 'after' or hooks.own_weight

    def read_write(k, written):
        whole = entry(0, k) if hooks.reads == 'after' else 0.0
        return (whole + (entry(0, k) * entry(3, k) if hooks.own_weight else 0.0)) * written

    corrected = value

    def stored(k, tile):
        written = (entry(1, k) * write) * corrected
        entry_k = tile * entry(2, k) + written
        # Held as `recurrence._held` holds it: bf16 rounded stochastically, salted by its key and value, the
        # key's entry laid over the block as the entry is (a scalar's bit cast lowers to no vector).
        keyed_k = jnp.zeros_like(entry_k) + entry(1, k)
        kept = (recurrence.salted_bf16(entry_k, keyed_k, value) if memory.dtype == jnp.bfloat16
                else entry_k)
        memory.stored(start + k, kept)
        return written

    if not readout:
        if hooks.delta:
            (keyed,) = _summed_keys(span, row, lambda k, tile: ((entry(1, k) * entry(2, k)) * tile,), value)
            corrected = value - halves.joined_sums(keyed, 1, layout, interpret)
        _walked_keys(span, row, stored)
        return None

    def updated(k, tile):
        written = stored(k, tile)
        if hooks.delta:
            return (read_write(k, written) if reads_write else jnp.zeros_like(written),)
        # Two terms summed apart where the query reads the write, else the one.
        return (read(k, tile), read_write(k, written)) if reads_write else (read(k, tile),)

    if hooks.delta:
        sums = _summed_keys(span, row, lambda k, tile: (read(k, tile), (entry(1, k) * entry(2, k)) * tile),
                            value, count=2)
        before, keyed = (halves.joined_sums(part, slot, layout, interpret) for slot, part in enumerate(sums))
        # The update's writes take the corrected value (`updated` reads it when the walk below calls it).
        corrected = value - keyed
        (written,) = _summed_keys(span, row, updated, value)
        return before + halves.joined_sums(written, 2, layout, interpret) if reads_write else before
    after = _summed_keys(span, row, updated, value, count=1 + reads_write)
    return functools.reduce(jnp.add, (halves.joined_sums(part, slot, layout, interpret)
                                      for slot, part in enumerate(after)))

UNROLLED = 16
"""The keys a turn of the step's loops reads at once, each turn's state rows loaded before any is used so
their loads overlap, not a key a turn, whose each row's load latency would be the step's. A turn holds a
register a key's row."""


def _summed_keys(key_width: int, read, term, like: jax.Array, count: int = 1):
    """`sum_k term(k, read(k))` over the keys, each `like`'s shape, a tuple of `count` (each of the tuple of
    `count` terms `term` returns summed apart), in XLA's pairwise
    order, `UNROLLED` keys a turn of a rolled loop, each turn's reads issued before its first use: a turn's
    terms by a pairwise tree of its own (each an aligned subtree of the whole), the turns' sums added into the
    tree above them by the turn's index (`_tree_added`), the index's choices a turn's rather than a key's; the
    subtrees a count of turns not a power of two leaves held (each set bit's level) summed last, the earlier
    on the left. The top subtree alone dropped the last 128 of 384 keys (audit 2026-11-07, A18)."""
    def turn(i, partials):
        base = i * UNROLLED
        tiles = [read(base + u) for u in range(UNROLLED)]
        terms = [term(base + u, tile) for u, tile in enumerate(tiles)]
        reduced = recurrence_algebra.pairwise_sum(
            terms, combine=lambda a, b: tuple(x + y for x, y in zip(a, b, strict=True)))
        return tuple(_tree_added(held, i, found) for held, found in zip(partials, reduced, strict=True))

    turns = key_width // UNROLLED
    empty = tuple(tuple(jnp.zeros_like(like) for _ in range(turns.bit_length())) for _ in range(count))
    held = lax.fori_loop(0, turns, turn, empty)
    levels = [level for level in reversed(range(turns.bit_length())) if (turns >> level) & 1]
    totals = []
    for sums in held:
        total = sums[levels[0]]
        for level in levels[1:]:
            total = total + sums[level]
        totals.append(total)
    return tuple(totals)


def _walked_keys(key_width: int, read, body) -> None:
    """`body(k, read(k))` over the keys, `UNROLLED` keys a turn of a rolled loop, each turn's reads issued
    before its first use (`_summed_keys`' walk, summing nothing)."""
    def turn(i, carry):
        base = i * UNROLLED
        tiles = [read(base + u) for u in range(UNROLLED)]
        for u, tile in enumerate(tiles):
            body(base + u, tile)
        return carry

    lax.fori_loop(0, key_width // UNROLLED, turn, None)


def _tree_added(partials: tuple, index, term) -> tuple:
    """The `index`-th term added into the pairwise tree of the ones before (`partials`, a complete subtree's
    sum a level, `index`'s set bits the levels held): the term carried up the held levels, each the earlier
    sum on the left, and left at the first free one; after a power of two's terms the total is the top
    level's, else each set bit's level holds a subtree (`_summed_keys` sums them). XLA's reduction sums
    pairwise, and a thread's running sum of 128 keys' terms took on the serial sum's error that pairwise
    sums avoid. Each level's choice is the loop index's, laid over the
    vectors (`mosaic.laid`)."""
    carry, active, found = term, jnp.ones((), bool), []
    for level, partial in enumerate(partials):
        held = ((index >> level) & 1) == 1
        added = mosaic.laid(active & held, carry)
        left = jnp.where(added, jnp.zeros_like(partial), partial)
        found.append(jnp.where(mosaic.laid(active & ~held, carry), carry, left))
        carry = jnp.where(added, partial + carry, carry)
        active = active & held
    return tuple(found)


def _epilogue(hooks, inputs, token: _Token, out, value, exchanged, *, dtype, interpret: bool):
    """The token's output past the update: its skip and its gated norm over the head's columns (a block of
    one head a warpgroup wide, `fits`), read back first in the norm's `read_in`, as
    `recurrence.step_reference`'s epilogue (`recurrence.skipped`, `recurrence.normed`), a form rounding its
    normalized rows rounding them to the output's `dtype`."""
    if hooks.skip:
        out = out + token.per_head([inputs['skip'][head].astype(jnp.float32) for head in token.heads]) * value
    if hooks.output is None:
        return out
    norm = hooks.output
    if norm.read_in is not None:
        out = out.astype(norm.read_in).astype(jnp.float32)
    gate = token.tile(inputs['z'])
    weight = plgpu.load(inputs['weight'].at[pl.ds(0, 1), token.columns], layout=token.block.layout,
                        optimized=False).astype(jnp.float32)

    def activate(gate):
        return activation_and_slope(gate, norm.activation)[0]

    # Each form as the layers' gated norms compute it (`norms.gated_norm_rows`), its statistics as
    # `precision.rms_statistics` takes them, over a head's columns (`rms_of_total`), its rows rounded to the
    # token's output dtype where the form rounds them.
    rows = norms.gated_rows(norm, out, gate, activate=activate)
    total = scan.summed((rows * rows).reshape(-1), exchanged, interpret=interpret)
    _, inverse = rms_of_total(total, token.block.columns, norm.epsilon)
    rounded_in = dtype if norm.rounded else jnp.float32
    return norms.gated_norm_rows(norm, rows, inverse, gate, weight, rounded_in,
                                      activate=activate).astype(jnp.float32)
