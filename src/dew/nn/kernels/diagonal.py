"""A diagonal linear recurrence, `h_t = exp(g_t) h_{t-1} + x_t` a channel, each token's output its state:
HGRN's (fla's `chunk_hgrn`) and the carry of every recurrence whose state is a vector of channels each
decaying alone (RG-LRU's, MinGRU's), routed by its selector (`DIAGONAL_SCAN`) to Rime's channel walk
(`rime.diagonal_scan` and `_bwd`) or the chunked op's portable math (`recurrence_chunk.chunk`, row 1453).

Rime's forward walks each span of a row's tokens from the state its summaries join to, a thread a channel, its
states fp32 in registers, and writes each token's output once in `x`'s dtype and each span's entering state;
its backward walks back from the final state's cotangent, recomputing each span's states from that entering
state, and writes `dx` and `dg` once each. Neither keeps anything `[B, T, C]` but the operands (fla keeps each
token's state in fp32). A log decay may serve a group of adjacent channels (`g [B, S, D / G]`, a head's), read
as it is.
"""

import dataclasses
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from dew._coordination import interrupts_let_within
from dew._rime import composites as _rime_composites, rows_dispatch as _rime_rows
from dew.mesh import MeshAxes, kept_axes, mesh_axes, named_partitions
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.precision import at_least_fp32
from dew.nn.sharding import (
    grouped_heads,
    manual_map,
    placed_like,
    shard_shapes,
    typed_mesh,
    varying,
    varying_like,
)

from . import recurrence
from .generation import INHERENT, Choice
from .recurrence import CHUNK_SIZE
from .recurrence_chunk import Chunk, _per_product, _varying, chunk
from .row_maps import mesh_anchor
from .selection import Kernel, Op, Requirement, select

DIAGONAL = recurrence.Hooks(decay='none', delta=False, value_decay=True, scale=1.0)
"""A diagonal recurrence's form (`diagonal_scan`): a key width of one, its decay along the values, no delta
rule."""

DIAGONAL_WIDTH = 64
"""The channels `diagonal_scan` lays a head: any grouping is the same recurrence, a channel its own state."""

DTYPES = (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))


@dataclasses.dataclass(frozen=True)
class ChannelCase:
    """A diagonal recurrence or normalized walk. The two token tensors are the writes and log decays
    (a decay per `group` channels), or WKV4's keys and values, one of each per channel."""

    varying: bool
    shape: tuple[int, ...]
    dtype: np.dtype
    gate_dtype: np.dtype
    group: int
    starts: bool
    wkv4: bool = False

    def walk(self, sm: str) -> _rime_rows.ChannelWalk | None:
        """The channel walk for this shard on the target device."""
        io, gate = _rime_rows.io_dtype_tag(self.dtype), _rime_rows.io_dtype_tag(self.gate_dtype)
        if io is None or gate is None or len(self.shape) != 3 or 0 in self.shape:
            return None
        return _rime_rows.ChannelWalk(sm=sm, shape=self.shape,
                                      io_dtype=io, gate_dtype=gate, group=self.group, starts=self.starts,
                                      wkv4=self.wkv4)


SUPPORTS: tuple[Requirement[ChannelCase], ...] = (
    _varying(),
    Requirement('dtype', lambda case: case.dtype in DTYPES and case.gate_dtype in DTYPES,
                lambda case: f"{case.dtype} and {case.gate_dtype} operands; the walk takes 16-bit and "
                             "fp32 ones", row=INHERENT),
)
"""What Rime's walk needs of a call: operands in dtypes it reads, walked a shard of rows at a time on a mesh
(`manual_map`). The planner admits the rest on the device's target."""


def _declined(case: ChannelCase, sm: str) -> str | None:
    """Why Rime's channel walk declines the call on `sm` (`rows_dispatch.ChannelWalk.declined`, its planner's
    reason); None where it takes it."""
    walk = case.walk(sm)
    if walk is None:
        return f"the walk reads no {case.shape} rows of {case.dtype} and {case.gate_dtype} operands"
    return walk.declined()


def channel_op(choice: Choice) -> Op[ChannelCase]:
    """Choose a native channel walk where both directions fit on the target."""
    walk = _rime_rows.rime_kernel(SUPPORTS, _declined, choice.value)
    return Op(choice, (walk, Kernel('xla', (), generic=True, portable=True)))

DIAGONAL_SCAN = channel_op(Choice.DIAGONAL_SCAN)


def channel_spec(x, gates) -> P:
    """Partition independent rows and complete groups of channels. A group
    shares one gate, so its gradient is local to the same shard as its writes.
    """
    groups = gates.shape[-1]
    rows, channels = grouped_heads((*x.shape[:2], groups, x.shape[-1] // groups), groups)
    return P(rows, None, channels)


def channel_plan(x, gates, *named: tuple[jax.Array, tuple[str | None, ...]]) -> P:
    """`channel_spec`'s rows and complete groups of channels, each as the walk's operands `named` (each an
    array beside its axes' walk dimensions: rows, time, channels, None for an axis it reads whole) place it
    where an Explicit axis places any of them (`dew.nn.sharding.named_partitions`, the portable walk's own
    placement, `dew._rime.composites.walks`), else as the rule table places it (`channel_spec`'s); a mesh
    axis on the rows alone where both would take it, the channels whole where their split cuts a group.
    The one plan the walk's choice (`channel_case`), its native map (`channel_walk`) and its portable
    recurrence read (row 21118: values or documents split by rows beside whole keys left the native map
    gathering them, each device walking every row)."""
    ruled = channel_spec(x, gates)
    planned = named_partitions(named, ("rows", "channels"))
    if planned is None:
        return ruled
    mesh, explicit = planned
    used: set[str] = set()
    walk = []
    for split, rule in zip(explicit, (ruled[0], ruled[2]), strict=True):
        axes = mesh_axes(split) or mesh_axes(rule)
        axes = tuple(axis for axis in axes if axis not in used)
        used |= set(axes)
        walk.append(axes)
    rows, channels = walk
    if gates.shape[-1] % math.prod(mesh.shape[axis] for axis in channels):
        channels = ()

    def entry(axes: tuple[str, ...]) -> MeshAxes:
        return None if not axes else axes[0] if len(axes) == 1 else axes

    return P(entry(rows), None, entry(channels))


def walked_as(plan: P, *named: tuple[jax.Array, tuple[str | None, ...]]) -> list[jax.Array]:
    """Each operand, an array beside its axes' walk dimensions (`channel_plan`'s), placed as the walk's
    `plan` places its rows and channels along the Explicit axes in context (the placement a value's type
    states; an Auto axis is the partitioner's), every other axis whole: the portable walk's operands and
    results typed as the native map's (`channel_walk`), which the portable tangent of the call's product
    reads for it (`recurrence_chunk._per_product`; row 21118). As they are where no Explicit axis is in
    context."""
    explicit = set(jax.sharding.get_abstract_mesh().explicit_axes)
    if not explicit:
        return [x for x, _ in named]
    kept = kept_axes(plan, explicit.__contains__)
    walk: dict[str | None, MeshAxes] = {"rows": kept[0], "channels": kept[2]}
    return [jax.sharding.reshard(x, P(*(walk.get(dimension) for dimension in dimensions)))
            for x, dimensions in named]


def on_operands_mesh[T](work: Callable[[], T], *operands) -> T:
    """`work()` on the mesh the first of `operands` an Explicit axis splits is placed on, where no mesh is in
    context (`dew.nn.sharding.typed_mesh`, `row_maps.mesh_anchor`), so a walk's choice, its native map and its
    portable walk read the plan its operands' own mesh gives (`channel_plan`; row 21118: a call off any mesh
    priced every row and mapped none); set and put back with interrupts held (`interrupts_let_within`)."""
    return interrupts_let_within(typed_mesh(mesh_anchor(*operands)), work)


def channel_walk(walk, operands, specs, outputs, state):
    """Walk independent channels locally. A supplied carry is also the
    caller's result layout, including when it is a replicated scan carry.
    A fresh state has no such placement and stays with its channels.
    """
    out, final = manual_map(walk, specs[:len(operands)], outputs)(*operands)
    return out, final if state is None else placed_like(final, state)


def channel_case(x, g, *operands, starts=None, wkv4=False, spec: P | None = None) -> ChannelCase:
    """The call as each shard runs it, split as `spec` splits it (its walk's plan, `channel_plan`), or as
    the rule table does inside an enclosing manual map."""
    local, = shard_shapes((x,), (channel_spec(x, g) if spec is None else spec,))
    return ChannelCase(bool(varying(x, g, *operands)), local.shape, jnp.dtype(x.dtype),
                       jnp.dtype(g.dtype), x.shape[-1] // g.shape[-1], starts is not None, wkv4)


def diagonal_kernel(x, g, *operands, starts=None, spec: P | None = None) -> str:
    """The kernel `DIAGONAL_SCAN` gives a call of `x` and `g` (`operands` the rest it reads), split as
    `spec` splits it (`channel_plan`)."""
    return select(DIAGONAL_SCAN, channel_case(x, g, *operands, starts=starts, spec=spec)).kernel


def checkpoint_stride(case: ChannelCase) -> int:
    """Number of tokens between checkpoints on this shard of an admitted walk."""
    sm = _rime_rows.target_sm()
    walk = None if sm is None else case.walk(sm)
    assert walk is not None, "a native walk requires a target and a plan for this shard"
    return walk.span()


def diagonal_scan(x, g, state=None, *, chunk_size: int = CHUNK_SIZE, starts=None):
    """A diagonal linear recurrence, `h_t = exp(g_t) h_{t-1} + x_t` a channel, each token's output its state:
    HGRN's (fla's `chunk_hgrn`, fla/ops/hgrn, `x` the layer's write `(1 - a_t) i_t`, `g` its log forget gate)
    and the carry of every recurrence whose state is a vector of channels each decaying alone (RG-LRU's,
    MinGRU's). `x` `[B, S, D]`, `g` `[B, S, D / G]` (at most zero), a log decay a group of `G` adjacent
    channels (one, each channel its own; a head's, preconditioned's), `state` `[B, D]` the state entering,
    zero where None, `starts` `[B, S]` packed documents' first tokens, each from a zero state; `(output [B, S,
    D] in `x`'s dtype, final state [B, D] in at least fp32)`, on the kernel its selector gives each product
    (`DIAGONAL_SCAN`, `_per_product`): Rime's channel walk (`_rime_scan`), per shard of rows on a mesh
    (`manual_map`), or the portable math (`_diagonal_portable`). A call of no tokens walks none: its final
    state is the one entering."""
    if x.shape[1] == 0:
        wide = at_least_fp32(x.dtype)
        return x, jnp.zeros((x.shape[0], x.shape[-1]), wide) if state is None else state.astype(wide)

    def walked(x, g, state, *given):
        # A shard's rows whole, its walk's span planned at their shape (`rows_dispatch.ChannelWalk.span`).
        starts = jnp.asarray(given[0], jnp.int32) if given else None
        return _rime_scan(x, g, state, starts, checkpoint_stride(channel_case(x, g, starts=starts)))

    given = [operand for operand in (state, starts) if operand is not None]
    along = ("rows", "time", "channels")

    def chosen_walk():
        plan = channel_plan(x, g, (x, along), (g, along), *(() if state is None else ((state, along[::2]),)),
                            *(() if starts is None else ((starts, along[:2]),)))

        def run(kernel, x, g, state, starts):
            if kernel != 'rime':
                # The portable math on the plan's rows and channels, its entering state among them, typed as
                # the native map's results; a given state's final placed as it was given.
                x, g, *rest = walked_as(plan, (x, along), (g, along),
                                        *(() if state is None else ((state, along[::2]),)),
                                        *(() if starts is None else ((starts, along[:2]),)))
                entering = None if state is None else rest.pop(0)
                out, final = _diagonal_portable(x, g, entering, rest[0] if rest else None, chunk_size)
                if state is not None:
                    return walked_as(plan, (out, along))[0], placed_like(final, state)
                return tuple(walked_as(plan, (out, along), (final, along[::2])))
            memory = P(plan[0], plan[2])
            # A zero state enters as the call's operands vary (`varying_like`), a checked map's rows.
            held = (state.astype(jnp.float32) if state is not None
                    else varying_like(jnp.zeros((x.shape[0], x.shape[-1]), jnp.float32), x, g))
            operands = (x, g, held, *([] if starts is None else [starts]))
            specs = (plan, plan, memory, P(plan[0], None))
            return channel_walk(walked, operands, specs, (plan, memory), state)

        # The starts among the operands, so the axes they vary over the others vary over too (`_per_product`).
        chosen = DIAGONAL_SCAN.bound(lambda product: diagonal_kernel(x, g, *given, starts=starts, spec=plan))
        return _per_product(chosen, run, x, g, state, starts, parameters=())

    return on_operands_mesh(chosen_walk, x, g, *given)


def _rime_scan(x, g, state, starts, span_tokens: int):
    """`diagonal_scan` on Rime's walk, its reverse Rime's backward walk (`rime.diagonal_scan_bwd`) from the
    forward's spans' entering states, which the binder keeps between them (`Realization.forward`): `state`
    `[B, D]` fp32, `starts` `[B, S]` int32 or None, `span_tokens` the walk's span
    (`rows_dispatch.ChannelWalk.span`). The walk sums each decay's gradient over its group's channels."""

    def value(x, g, state, starts):
        return tuple(_rime_composites.diagonal_scan(x, g, state, starts, span_tokens=span_tokens)[:2])

    def forward(x, g, state, starts):
        out, final, entering = _rime_composites.diagonal_scan(x, g, state, starts, span_tokens=span_tokens)
        return (out, final), entering

    def pulled(entering, operands, cotangents, live):
        # The walk's cotangents of the live leaves (`live`, of the operands' leaves: the starts, integers,
        # never are).
        x, g, _, starts = operands
        dy, dfinal = cotangents
        formed = _rime_composites.diagonal_scan_bwd(
            x, g, entering, jnp.asarray(dy, x.dtype), jnp.asarray(dfinal, jnp.float32), starts,
            span_tokens=span_tokens)
        return tuple(formed[index] for index in live)

    def portable(x, g, state, starts):
        return _diagonal_portable(x, g, state, starts, CHUNK_SIZE)

    scanned = bind(Statement("test_the_diagonal_scan_holds_its_orders", meaning=portable),
                   Realization(value, launch=True, forward=forward, pulled=pulled, primal=value))
    return scanned(x, g, state, starts)


def _diagonal_portable(x, g, state, starts, chunk_size: int):
    """`diagonal_scan` on the portable math: the chunked op's recurrence of a key width of one with its decay
    along the values (`DIAGONAL`: queries and keys one, the values `x`, `Hooks.value_decay` `g`), its
    channels `DIAGONAL_WIDTH` a head (row 1453)."""
    rows, length, channels = x.shape
    width = DIAGONAL_WIDTH if channels % DIAGONAL_WIDTH == 0 else channels
    heads = channels // width
    one = jnp.ones((rows, length, heads, 1), x.dtype)
    entered = None if state is None else state.reshape(rows, heads, 1, width)
    decays = jnp.repeat(g, channels // g.shape[-1], axis=-1)
    operands = Chunk(one, one, x.reshape(rows, length, heads, width), state=entered, starts=starts,
                     value_decay=decays.reshape(rows, length, heads, width))
    out, final = chunk(DIAGONAL, operands, chunk_size=chunk_size)
    return out.reshape(rows, length, channels), final.reshape(rows, channels)

