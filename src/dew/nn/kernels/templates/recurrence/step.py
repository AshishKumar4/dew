"""The recurrence template's decode step on Mosaic GPU: one token over a row's state, a program a row and a
block of its value heads' columns, each thread one column of the state (kernel-templates.md §5).

A decode token reads its whole state once and writes it once; nothing in it is a product worth an MMA. A
thread holds a value column's `Dk` entries in registers, so every sum over the key dimension is its own
(`recurrence.update`'s `k^T S` and `q^T S'`, no exchange), and the key dimension's vectors (the queries and
keys normed and scaled, the decay) are staged once in shared memory, each read there as a scalar by every
thread. A program's warpgroup takes `scan.THREADS` columns: a head's block of them, or where a head is
narrower (Mamba2's 64-wide), as many heads as fill it (`_Block`), each head's scalars laid over its own
columns. The arithmetic is `recurrence.step_reference`'s, fp32 throughout, the held state rounded as it does
(`recurrence._held`): one hook path, the portable math's, which a call's gradient takes too
(`recurrence.step`'s `linear_tangent`).
"""

import contextlib
import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew import _cache
from dew.nn import norms, sharding
from dew.nn.kernels import generation, recurrence, recurrence_algebra, short_conv, targets, tuning
from dew.nn.kernels.templates import cost, mosaic, resources, scan
from dew.nn.kernels.templates.recurrence.conv import read_taps
from dew.nn.precision import (
    L2NORM_EPS,
    accurate_exp,
    activation_and_slope,
    logistic_value,
    rms_of_total,
    softplus_series,
)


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
write and correction, and its addresses. With them a thread's 80 bound ptxas's least spill-free cap at one
and two warpgroups over the gated delta net's, Kimi delta attention's, Mamba-2's and the fused step's hooks
on sm80, sm90 and sm100 (48 to 72 at one, 48 to 80 at two; jsf-stepcaps at base 59b96a9b4c2); uncapped,
an A100's one-warpgroup step took all 255, two programs a multiprocessor."""


def step_registers() -> int:
    """The registers a step's thread holds (`STEP_SCALARS`), at one warpgroup or two."""
    return UNROLLED * (1 + 3) + STEP_SCALARS


def _resident(halves: int, target: targets.GpuTarget) -> int:
    """The programs of `halves` warpgroups a multiprocessor of `target` holds at once at the step's
    registers (`step_registers`, the shared planner's `resources.RegisterModel`), which its compile caps a
    thread's registers at (`mosaic.compiler_params`' `resident`)."""
    held, registers = target.multiprocessor, step_registers()
    most = min(held.resident_blocks, held.resident_threads // (halves * scan.THREADS))
    model = resources.RegisterModel(registers, held.thread_registers, halves, most, held.register_step, 0,
                                    target=target)
    return model.resident(registers)


def _plan(key_width: int, programs: int, target: targets.GpuTarget) -> tuple[int, int]:
    """The warpgroups a program's keys split between and the programs a multiprocessor holds of it, for a
    grid of `programs` on `target`. Two halves where the keys are a power of two of whole turns
    (`UNROLLED`) each and the grid of two-warpgroup programs is one wave of the device (`_resident` at two
    on each multiprocessor): each half walks half the keys, its sums a subtree of XLA's pairwise order, the
    two joined at its top (`_Halves.joined_sums`), so the sums are the one warpgroup's bit for bit. Past a
    wave the multiprocessors are full at one warpgroup a program and a split only adds its join: at 128
    rows, Mamba-2's step took 365 us split against 325 whole on an H100 (M-JS-25, row 4864). One
    warpgroup walking a head's 128 keys alone, a gated delta net's step took an A100's 28 us against the
    Triton step's 17 at one row (M-JS-20)."""
    whole = key_width & (key_width - 1) == 0 and key_width >= 2 * UNROLLED
    # A GPU whose multiprocessors no fact states is held one wave of its residency.
    wave = cost.wave(target.multiprocessors, _resident(2, target))
    halves = 2 if whole and programs <= wave else 1
    return halves, _resident(halves, target)


def _joining(halves: int, block: "_Block") -> tuple:
    """The shared memory and barriers two halves join their sums through (`_Halves.joined_sums`); none for
    one."""
    if halves == 1:
        return ()
    return (plgpu.SMEM((3, halves, block.heads, block.columns), jnp.float32),
            plgpu.Barrier(num_arrivals=halves, num_barriers=3))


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
         interpret: bool = False):
    """`recurrence.step`'s launch on Mosaic GPU: `(output [rows, Hv, Dv], the moved history or None,
    state')`, the state as it is held, an idle row's (`Step.active`) as it came and its output zeros, its
    program's warpgroups and residency planned for its grid on the target (`_plan`); the state updated in
    place where the tracing program donates it (`donated_state`) outside a checked map (`sharding.checked`:
    a ref takes no manual axes' type, and its frozen state keeps its own where the launch's output varies
    with its other operands)."""
    rows, value_heads, key_width, value_width = operands.state.shape
    block = _block(value_width)
    programs = rows * (value_heads // block.heads) * (value_width // block.columns)
    target = generation.interpreted_target() if interpret else generation.gpu_target()
    # Not inside a checked map: there a launch types its next state as varying where its operands do
    # (`launches`), which a ref frozen from the state's own type does not (a replicated initial state beside
    # a split `active` came back replicated, and a `psum` of it then refused under `jax_auto_pcast=False`).
    in_place = _cache.DONATED_STATE.value > 0 and not sharding.checked()
    return _launched(hooks, operands, dtype=dtype, family=family, plan=_plan(key_width, programs, target),
                     interpret=interpret, in_place=in_place)


@tuning.lowered_once(("hooks", "dtype", "family", "plan", "interpret", "in_place"))
def _launched(hooks: recurrence.Hooks, operands: recurrence.Step, *, dtype, family: mosaic.Family,
              plan: tuple[int, int], interpret: bool, in_place: bool):
    """`step`'s launch at `plan`, its warpgroups and residency (`_plan`), its state an operand it reads and
    writes where `in_place`, else an output of its own. Lowered once a configuration (`tuning.lowered_once`),
    as a model's layers' identical steps share it."""
    given = recurrence.read(hooks, operands)
    state = given['state']
    # A row's entry a head, `[rows, Hv]`, as the token's step takes its write gate and scalar decay (a key
    # dimension's gates and decay a row's vector a head, `[rows, Hv, Dk]`, as they come).
    for name in ('beta',) + (('gate', 'log_decay') if hooks.decay == 'scalar' else ()):
        if name in given:
            given[name] = given[name].reshape(state.shape[0], -1)
    rows, value_heads, key_width, value_width = state.shape
    key_heads = (recurrence._pieces(hooks, value_heads, key_width, value_width, given['token'].shape[-1])
                 if hooks.conv is not None else given['query'].shape[1])
    if 'weight' in given:
        # The norm's weight a row, as a program's block reads its columns.
        given['weight'] = given['weight'][None]
    operand = given['token' if hooks.conv is not None else 'value'].dtype
    out_dtype = jnp.dtype(operand if dtype is None else dtype)
    active = (jnp.ones((rows,), jnp.int32) if operands.active is None
              else jnp.asarray(operands.active).astype(jnp.int32))
    names = tuple(given)
    block, (halves, resident) = _block(value_width), plan

    def entry(active_ref, *refs):
        inputs = dict(zip(names, refs[:len(names)], strict=True))
        moving = 1 if hooks.conv is not None else 0
        rest = list(refs[len(names):])
        # In place, the state's ref the launch reads; else its own output.
        state_out = inputs['state'] if in_place else rest.pop(0)
        moved, (out_ref, vectors, exchanged) = rest[:moving], rest[moving:moving + 3]
        joining = rest[moving + 3:]
        partials, joined = joining if joining else (None, None)
        half = lax.axis_index("wg") if halves > 1 else 0
        _program(hooks, inputs, active_ref, state_out, moved[0] if moved else None, out_ref,
                 (vectors, exchanged.at[half], _Halves(halves, half, partials, joined)), block=block,
                 group=value_heads // key_heads, key_heads=key_heads, interpret=interpret)

    history = ((jax.ShapeDtypeStruct(given['held'].shape, given['held'].dtype),) if hooks.conv is not None
               else ())
    out_type = (*(() if in_place else (jax.ShapeDtypeStruct(state.shape, state.dtype),)), *history,
                jax.ShapeDtypeStruct((rows, value_heads, value_width), out_dtype))
    launched = mosaic.kernel(entry, out_type=out_type,
                             grid=(rows, value_heads // block.heads, value_width // block.columns),
                             grid_names=("rows", "heads", "columns"), warpgroups=halves,
                             compiled=mosaic.compiler_params(resident=resident),
                             interpret=interpret, family=family.name, name="recurrence_step",
                             scratch=(plgpu.SMEM((block.heads, 3 + hooks.own_weight, key_width), jnp.float32),
                                      plgpu.SMEM((halves, 2, scan.THREADS // scan.WARP), jnp.float32),
                                      *_joining(halves, block)))
    if not in_place:
        state_out, *moved, out = launched(active, *given.values())
        return out, moved[0] if moved else None, state_out
    given['state'] = jax.new_ref(state)
    *moved, out = launched(active, *given.values())
    return out, moved[0] if moved else None, jax.freeze(given['state'])


@dataclasses.dataclass(frozen=True)
class _Halves:
    """A program's warpgroups each walking `count`'s share of the keys, this one the `index`-th
    (`_plan`): the sums over its keys joined through `partials` `[3, halves, heads, columns]`, each a slot
    and a barrier of `joined` of its own (`_stepped`'s three: the query's and key's reads before the update,
    the query's read of the write in it)."""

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
        mosaic.synced(interpret)
        plgpu.barrier_arrive(self.joined.at[slot])
        plgpu.barrier_wait(self.joined.at[slot])
        halves = [plgpu.load(self.partials.at[slot, h], layout=layout, optimized=False)
                  for h in range(self.count)]
        total = halves[0]
        for other in halves[1:]:
            total = total + other
        return total


@dataclasses.dataclass(frozen=True)
class _Token:
    """A program's token: its row, its block's value heads (`heads`, `block.heads` of them from `first`),
    their key heads and its value columns."""

    row: jax.Array
    first: jax.Array
    heads: tuple
    keyed: tuple
    columns: pl.Slice
    block: _Block

    @property
    def head(self):
        """Its first value head (the one a conv or a gated norm reads, a block of one head)."""
        return self.heads[0]

    def tile(self, ref, *index):
        """`ref`'s block at the token's row, heads and `index` then its columns, fp32 `[heads, columns]`."""
        at = ref.at[(self.row, pl.ds(self.first, self.block.heads), *index, self.columns)]
        return plgpu.load(at, layout=self.block.layout, optimized=False).astype(jnp.float32)

    def stored(self, ref, value, *index):
        """`value` `[heads, columns]` stored at `ref`'s block, as `tile` reads it."""
        plgpu.store(ref.at[(self.row, pl.ds(self.first, self.block.heads), *index, self.columns)],
                    value.astype(ref.dtype), optimized=False)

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


def _program(hooks, inputs, active_ref, state_out, moved, out_ref, scratch, *, block: _Block, group: int,
             key_heads: int, interpret: bool):
    """A program's token (`step`): its queries, keys and values (the conv's, `_Conv`, where the prologue
    takes one), each head's key vectors staged, its block of the state stepped, its output and state stored,
    and the conv's history moved; an idle row's state and history copied and its output zeros."""
    vectors, exchanged, halves = scratch
    first = lax.axis_index("heads") * block.heads
    heads = tuple(first + index for index in range(block.heads))
    token = _Token(lax.axis_index("rows"), first, heads, tuple(head // group for head in heads),
                   pl.ds(lax.axis_index("columns") * block.columns, block.columns), block)
    state_ref = inputs['state']
    key_width = state_ref.shape[2]
    conv = (_Conv(inputs, moved, token, hooks.conv, key_heads, key_width, state_ref.shape[3], group,
                  interpret) if hooks.conv is not None else None)

    @pl.when(active_ref[token.row] != 0)
    def _():
        if conv is None:
            keyed = [(_keyed(inputs['query'], token, p), _keyed(inputs['key'], token, p))
                     for p in range(block.heads)]
            value = token.tile(inputs['value'])
        else:
            windows = conv.windows()
            convolved = conv.convolved(windows)
            write_history = conv.write
            halves.first(lambda: write_history([window[1:] for window in windows]))
            keyed = [convolved[1 + 2 * p:3 + 2 * p] for p in range(block.heads)]
            # The block's heads' values, a thread a channel as the block lays them (`_Block.layout`).
            value = convolved[0].reshape(block.heads, block.columns)
        writes = [_staged(hooks, inputs, token, p, keyed[p][0], keyed[p][1], vectors, exchanged,
                          interpret=interpret) for p in range(block.heads)]
        mosaic.synced(interpret)
        out = _stepped(hooks, state_ref, state_out, value, vectors, token.per_head(writes), token, halves,
                       interpret=interpret)
        out = _epilogue(hooks, inputs, token, out, value, exchanged, dtype=out_ref.dtype, interpret=interpret)
        halves.first(lambda: token.stored(out_ref, out))

    @pl.when(active_ref[token.row] == 0)
    def _():
        if state_out is not state_ref:
            # An idle row's state as it came, where the next is an output of its own (in place, untouched).
            start, span = halves.keys(key_width)
            _walked_keys(span, lambda k: token.tile(state_ref, start + k),
                         lambda k, tile: token.stored(state_out, tile, start + k))
        zeros = jnp.zeros((block.heads, block.columns), jnp.float32)
        halves.first(lambda: token.stored(out_ref, zeros))
        if conv is not None:
            conv.write(conv.held())


def _keyed(ref, token: _Token, index: int):
    """The token's queries or keys for its block's `index`-th head, its key head's `[Dk]`, fp32."""
    at = ref.at[token.row, token.keyed[index]]
    return plgpu.load(at, layout=scan.blocked(ref.shape[-1]), optimized=False).astype(jnp.float32)


def _key_entry(vectors, token: _Token, which: int, k: int):
    """Key dimension `k`'s entry of each head's staged vector `which` (0 queries, 1 keys, 2 decay), laid over
    its head's columns."""
    return token.per_head([vectors[p, which, k] for p in range(token.block.heads)])


@dataclasses.dataclass(frozen=True)
class _Conv:
    """A program's view of the prologue's conv (`recurrence.Conv`): the row's token `[C]`, history
    `[rows, K - 1, C]`, taps `[C, K]` (the checkpoint's order, `conv.read_taps`) and bias `[C]`, in the conv's
    order of queries, keys and values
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

    def windows(self):
        """Each stream's conv window, `K` vectors fp32 oldest first: the held history rounded to the token's
        dtype, as the layer's conv reads it, then the token."""
        token, held = self.inputs['token'], self.inputs['held']
        count = held.shape[1] + 1
        return [[*(self._load(held.at[self.token.row, j], first, width).astype(token.dtype)
                   .astype(jnp.float32) for j in range(count - 1)),
                 self._load(token.at[self.token.row], first, width).astype(jnp.float32)]
                for first, width in self.pieces]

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

    def held(self):
        """Each stream's history as it was, for an idle row."""
        held = self.inputs['held']
        return [[self._load(held.at[self.token.row, j], first, width) for j in range(held.shape[1])]
                for first, width in self.pieces]

    def write(self, rows):
        """Each stream's moved history: the block's values', and each head's queries' and keys' where the
        head is its key head's first."""
        def store(piece, history):
            for j, row in enumerate(history):
                plgpu.store(self.moved.at[self.token.row, j, pl.ds(*piece)], row.astype(self.moved.dtype),
                            optimized=False)

        pieces = self.pieces
        store(pieces[0], rows[0])
        for p, head in enumerate(self.token.heads):
            @pl.when(head % self.group == 0)
            def _(p=p):
                store(pieces[1 + 2 * p], rows[1 + 2 * p])
                store(pieces[2 + 2 * p], rows[2 + 2 * p])


def _staged(hooks, inputs, token: _Token, index: int, query, key, vectors, exchanged, *, interpret: bool):
    """The block's `index`-th head's key vectors in `vectors[index]`, fp32: its queries normed and scaled,
    its keys normed (rows 0 and 1), its decay a key dimension (row 2) and the readout's weight of its own
    write where the hooks read one (row 3, `Hooks.own_weight`), as `recurrence.step_reference`'s prologue
    and gates form them; its write gate returned, a scalar."""
    key_width = vectors.shape[2]
    layout = scan.blocked(key_width)
    if hooks.l2norm:
        query, key = (x * scan.inverse_norm(x, L2NORM_EPS, exchanged, interpret=interpret)
                      for x in (query, key))
        query = query * (key_width ** -0.5 if hooks.scale is None else hooks.scale)
    elif hooks.scale is not None:
        query = query * hooks.scale
    decay, write = _gates(hooks, inputs, token.row, token.heads[index], layout)
    own = ((plgpu.load(inputs['own'].at[token.heads[index]], layout=layout, optimized=False)
            .astype(jnp.float32),) if hooks.own_weight else ())
    for row, value in enumerate((query, key, jnp.broadcast_to(decay, (key_width,)), *own)):
        plgpu.store(vectors.at[index, row], value, optimized=False)
    return write


def _gates(hooks, inputs, row, head, layout):
    """Value head `head`'s decay (a scalar, or a key dimension's vector in `layout`) and write gate (a
    scalar) at `row`, as `recurrence.step_reference`'s `_gates` form them."""
    def scalar(name):
        """A row's entry a head (`[rows, Hv]`), fp32."""
        return inputs[name][row, head].astype(jnp.float32)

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
            gate, bias = keyed(inputs['gate'].at[row, head]), keyed(inputs['bias'].at[head])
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
        return jnp.exp(keyed(inputs['log_decay'].at[row, head])), write
    return jnp.exp(scalar('log_decay')), write


def _stepped(hooks, state_ref, state_out, value, vectors, write, token: _Token, halves: _Halves, *,
             interpret: bool):
    """`recurrence.update` over the block's column of the state, read from `state_ref` and written to
    `state_out` as it is held (`recurrence._held`), the output `(g q)^T S + q^T ((beta k) c^T)`: under the
    delta rule its sums over the keys before the update (the decayed query's and key's reads of the state)
    one pass over the state and its update another, which sums the query's read of the write; without it,
    nothing corrected, both reads summed in the update's one pass (two passes put an interpreted step test
    at 2.2 times its time, jsf-rt3). Each key dimension's vectors are read from `vectors` as each head's
    scalars (`_key_entry`) and each sum over the keys a pairwise tree (`_summed_keys`), the program's
    warpgroups each walking a share of the keys, their sums joined (`_Halves`). Every key's entry held at
    once, a 128-key column spilled 1260 to 1276 bytes a thread (sm80, sm90; the fused step's compile,
    jsf-r06j)."""
    start, span = halves.keys(state_ref.shape[2])
    layout = token.block.layout

    def entry(which, k):
        return _key_entry(vectors, token, which, start + k)

    def row(k):
        return token.tile(state_ref, start + k)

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

    def updated(k, tile):
        written = (entry(1, k) * write) * corrected
        entry_k = tile * entry(2, k) + written
        # Held as `recurrence._held` holds it: bf16 rounded stochastically, salted by its key and value, the
        # key's entry laid over the block as the entry is (a scalar's bit cast lowers to no vector).
        keyed_k = jnp.zeros_like(entry_k) + entry(1, k)
        kept = (recurrence.salted_bf16(entry_k, keyed_k, value) if state_out.dtype == jnp.bfloat16
                else entry_k)
        token.stored(state_out, kept, start + k)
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
their loads overlap: a key a turn, each row's load latency was the step's, one row's gated delta net token
0.038 ms on an A100 against the Triton step's 0.016 (M-JS-18). A turn holds a register a key's row."""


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
    pairwise: a thread's running sum of 128 keys' terms put the fused step's output at 1.55 to 1.61 times the
    XLA form's distance from float64 (jsf-r06h). Each level's choice is the loop index's, laid over the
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
