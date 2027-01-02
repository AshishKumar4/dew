"""The recurrence's chunked op: a sequence's tokens through the linear recurrence of
`dew.nn.kernels.recurrence` a chunk at a time, for training and prefill (`chunk`).

Per head, over a state `S` `[Dk, Dv]`, a token updates and reads

    S' = (I - delta beta k k^T) Gamma S + iota k v^T,    o = S'^T q (+ D v)

as the decode step does (`recurrence.step`), its form the same `recurrence.Hooks`. Within a chunk of
`C` tokens the dependencies resolve in matrix form, the forms written from the token map
(`recurrence_forms`: the decays between positions, the delta rule's corrections one strictly lower inverse,
fla's WY form), and only the memory crosses chunks. Without the delta rule (`delta=False`, R = 0, Mamba2's
SSD and the gated linear attentions) the inverse is the identity and nothing is corrected.

The plain-JAX mainloop (`xla_mainloop`, those forms in XLA) computes every hook: Dew's float32 reference and
the CPU path. Kernels take the rest, by what each takes and in order, no GPU named: the delta rule with one
decay a head or one per key dimension, and the linear rule of its forms without it, run on Rime's chunked
launches (`rime_rule`) where its planner takes the call, else on the port of fla 0.5.2's kernels (`fla_rule`,
`fla_gdn` and `fla_kda`) on any GPU Dew's Triton kernels run on, or a TPU's Pallas scan (`GATED_DELTA`);
without the delta rule, a rated decay (Mamba2's SSD) runs on Rime's linear rule, in 16-bit or fp32, or a
TPU's Pallas scan (`dew.nn.kernels.ssd`) (`SCAN`).
`chunk` picks one per call and applies the hooks around it.
"""

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from dew._rime.composites import common as rime_common
from dew._rime.rows_dispatch import rime_kernel
from dew.nn import norms
from dew.nn.derivatives import Realization, Statement, bind, with_gradients_formed_at
from dew.nn.inputs import cu_seqlens
from dew.nn.kernels import recurrence_coupled, setting
from dew.nn.precision import accurate_exp, at_least_fp32, exact_products, l2norm
from dew.nn.precision_values import asks_default_precision
from dew.nn.programs import holes
from dew.nn.residuals import recomputed_memory, recurrence_output
from dew.nn.sharding import (
    HEADS,
    grouped_heads,
    manual_map,
    placed_like,
    rows_like,
    shard_shapes,
    varied_alike,
    varying_like,
)

from . import generation, recurrence, recurrence_algebra as algebra, recurrence_turned as turned, rime_delta
from .forked_documents import Forked, entry_write, zero_padded
from .generation import INHERENT, Choice, cuda_at_least
from .recurrence_mainloop import Tiles, Transition, chunk_operands, grouped, walk_once, xla_mainloop
from .selection import (
    Kernel,
    KernelRefused,
    Op,
    Refusal,
    Requirement,
    portable,
    select,
    select_held,
    selected,
)
from .ssd import (
    MIN_CHUNK,
    forked_rotations,
    forked_tables,
    rated_tpu_scan,
    scan_layout,
    scan_widths,
    ssd_kernel_platform,
    ssd_kernel_runs,
    unrated_tpu_scan,
)


def held_chunk(chunk_size: int, key_width: int) -> int:
    """The delta rule's chunk at `key_width`: `chunk_size`, at most twice the keys' width. A measured
    sizing policy, not a conditioning bound: over a long sequence with its decay near one, chunks past twice
    a narrow key's width lose the final memory the token recurrence's precision under every delta family
    (tests/test_recurrence_stability.py, its long sequence)."""
    return min(chunk_size, 2 * key_width)


def chunk_gated_delta_rule(query, key, value, g, beta, state=None, chunk_size: int = recurrence.CHUNK_SIZE, *,
                           starts=None, max_segments: int | None = None, decay_bound: float | None = None,
                           firsts=None, loads=None, stores=None, held: int = 0,
                           output: norms.OutputNorm | None = None, z=None, weight=None, dtype=None,
                           valid=None, substeps: int = 1):
    """`torch_chunk_gated_delta_rule` (modeling_qwen3_next.py:374-453) with one log decay per head, `g` `[B,
    S, H]`, or `chunk_kimi_delta_attention` (modeling_glm5_next.py:482-578) with one per key dimension, `[B,
    S, H, Dk]`: the delta rule's row of the chunked op (`chunk`), its queries scaled by `Dk^-1/2`. Its queries
    and keys may sit on fewer heads than the values, each serving `Hv // Hk` of them, as fla takes them.

    Its kernels (`GATED_DELTA`: Rime's chunked launches, or fla 0.5.2's chunked rule on Dew's port of its
    kernels, `fla_rule`, on fla's numbers) take it where they take these operands; elsewhere the plain-JAX
    mainloop (`xla_mainloop`), in `chunk_size` chunks, which the kernels' 64 need not match: the rule's value
    does not depend on them. Each takes the operands as they come, which a layer rounds for the route it asks
    of them first (`kernel_routed`: the projections' dtype for a kernel, as fla's layer hands them over, the
    wide one for the math).

    `starts` `[B, S]` marks packed documents' first tokens, each starting from a zero memory (`state`
    continues a row's first document), at most `max_segments` a row (`Coordinates.max_segments`): the port
    runs each document as a sequence of its own (`fla_rule`), its kernels' grids sized by that bound, and the
    portable math resets its recurrence at each start, which needs none. `decay_bound` is the least log decay
    a token the layer proves (`recurrence.Hooks.decay_bound`), which a decay a key dimension's port prefix
    reads (`fla_gdn.prefix_limbs`). `loads`, `stores` and `held` are a forked call's (`Chunk.loads`).
    `output`, where given, is the mixer's gated norm after the rule (`recurrence.Hooks.output`), its gate `z`
    `[B, S, Hv, Dv]` and `weight` `[Dv]`, the output then normed in `dtype` (`chunk`'s epilogue): a gated
    delta net's or Kimi delta attention's own. `valid` `[B, S]`, where given, marks the tokens present, a
    padded one keeping the memory (`Chunk.valid`). `substeps` are a token's delta-rule updates, a
    DeltaProduct's (`recurrence.Hooks.substeps`): its keys, values and write gates theirs in turn.
    """
    hooks = recurrence.Hooks(decay='vector' if g.ndim == 4 else 'scalar', scale=key.shape[-1] ** -0.5,
                             decay_bound=decay_bound, output=output, substeps=substeps)
    return chunk(hooks, Chunk(query, key, value, log_decay=g, beta=beta, state=state, starts=starts,
                              firsts=firsts, loads=loads, stores=stores, held=held, z=z, weight=weight,
                              valid=valid),
                 chunk_size=chunk_size, max_segments=max_segments, dtype=dtype)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Chunk(recurrence.Gated):
    """A sequence's operands for the chunked op (`chunk`), each `[B, S, ...]`; a hook's are None where
    it is off, as a decode token's are (`recurrence.Step`).

    `query` and `key` `[B, S, Hk, Dk]`, `value` `[B, S, Hv, Dv]`, each key head serving `Hv // Hk`
    value heads. `log_decay` is `[B, S, Hv]` (scalar), `[Hv]` for a token-independent simple GLA slope,
    or `[B, S, Hv, Dk]` (vector), or with the gates
    `gate` `[B, S, Hv]`, `log_a` and `bias` `[Hv]`. `beta` `[B, S, Hv]` is the write gate (a raw beta
    with the gates), `skip` `[Hv]` the skip's `D`, `z` `[B, S, Hv, Dv]` and `weight` `[Dv]` the
    epilogue's, `rate` `[Hv]` a rated decay's, at most zero (`recurrence.Hooks.rated`). `state`
    `[B, Hv, Dk, Dv]` is the memory entering, zero where None, and `starts` `[B, S]` marks packed
    documents' first tokens, each from a zero memory, `firsts` their rows' documents' first slots as the
    batch built them (`dew.layout.Coordinates.firsts`; the kernels sort them from `starts` where None).
    Under `Hooks.substeps` (DeltaProduct's) `key`, `value` and `beta` hold a token's `m` updates in turn,
    `[B, S m, ...]`, and every other operand its `S` tokens.
    Under Oja's rule (`recurrence.Hooks.erase` 'values') `log_decay` is `[B, S, Hv, Dv]`, a decay along the
    values.
    `erase_key` and `erase_read` `[B, S, Hk, Dk]` are an erase of its own's vectors (`recurrence.Hooks.erase`
    'untied' or 'additive'), `value_decay` `[B, S, Hv, Dv]` the log decay along the values
    (`Hooks.value_decay`); under Oja's rule (`Hooks.erase` 'values') `log_decay` is `[B, S, Hv, Dv]`, a
    decay along the values.

    A forked call (`dew.layout.Forks`, `dew.nn.linear.forked_scan`) gives `loads` and `stores` `[B, D]` int,
    each of a row's documents in the order of their first slots (`firsts`, else `starts`'s,
    `dew.layout.document_firsts`), and `held`, the most of a row's documents another enters: the walk keeps
    a table of memories, `state`'s `[B, S', Hv, Dk, Dv]` given ones first (a row's start, a cache), then
    `held` it stores, and a document enters table slot `loads[d]` (one-based; zero, a zero memory) and, where
    `stores[d]` is past zero, leaves its final memory in stored slot `stores[d]` (the table's `S' +
    stores[d]`-th), which only a later document of the row enters. A document storing holds a token. One
    walk over the row in order computes every document from the memory it enters, its parent's final among
    them: the forks' depth costs nothing (kernel-templates.md section 3). The final memory is the row's
    last, `[B, Hv, Dk, Dv]`, or where `leaves` the `held` its documents stored, `[B, held, Hv, Dk, Dv]`, zero
    at a slot none did: a server's prompts, each leaving its row's memory. Where `lane` is given every
    document's first slot is a multiple of it. `entry_key` `[B, D, R, Hk, Dk]`, `entry_value` `[B, D, R, Hv,
    Dv]` and `entry_weight` `[B, D, Hv]`, where given, add `entry_weight sum_r entry_key_r entry_value_r^T` to
    the memory a document enters (Mamba-3's trapezoid: a document's first token writes its parent's last token
    again at its own weight, `dew.nn.mixers.mamba3.entered_mamba3`). `adds` `[B, D]`, where given, a second
    one-based table slot (zero, none) each document adds to the memory it enters, stored before it as a load's
    is: a looped pass's document enters its fork parent's final and its own final of the pass before (row
    7662)."""
    query: jax.Array
    key: jax.Array
    value: jax.Array
    state: jax.Array | None = None
    starts: jax.Array | None = None
    firsts: jax.Array | None = None
    loads: jax.Array | None = None
    stores: jax.Array | None = None
    entry_key: jax.Array | None = None
    entry_value: jax.Array | None = None
    entry_weight: jax.Array | None = None
    adds: jax.Array | None = None
    valid: jax.Array | None = None
    """`[B, S]` bool, None where every token is real: a padded token's decays (its value decay's too) and
    write gates none, each of its updates' (`recurrence.Hooks.substeps`), as the hooks form them
    (`recurrence.Hooks.gates`) or as given, so it leaves the memory as it came; a hook whose transition has
    more (an erase of its own, turns, a coupled momentum) refuses it."""
    held: int = dataclasses.field(default=0, metadata={'static': True})
    leaves: bool = dataclasses.field(default=False, metadata={'static': True})
    lane: int = dataclasses.field(default=0, metadata={'static': True})
    independent: bool = dataclasses.field(default=False, metadata={'static': True})
    """Each prompt enters a given memory and stores into the slot of its last lane. No prompt
    in the call reads another's result (`linear._laned_scan`)."""


def _erases_laid(hooks: recurrence.Hooks, query, key, value, g, beta, given: dict, starts, firsts):
    """A call erasing with vectors of its own (`recurrence.Hooks.erase` 'read', 'untied' or 'additive'): an
    additive one (RWKV7's) as it is, one token a token of the algebra's erase along its own vector reading the
    state the token enters (`recurrence_forms`' erased form, `D h + a (c^T h)^T + beta k v^T`, reader
    `c = -b`); a read one so too, its keys' write corrected along its read (`D h +
    beta k (v + c^T D h)^T`); an untied one (GDN-2's, Comba's) as two such a token: the decay and erase, keys
    `a`, values zero, gate `beta`, reader `c = -b`, then the write, keys `k`, values `v`, gate `beta`, no
    decay or correction, its query on the second, a packed document from its first. The erase vectors each key
    head's over its value heads, but a read erase's, each key head's. `(query, key, value, g, beta, erase,
    starts, firsts)`, `erase` the additive erase's `(a, c)`, the read's and the untied's `(None, c)`, the
    untied's laid `[B, 2S, ...]` (`_laid`)."""
    heads = value.shape[2]
    if hooks.erase == 'read':
        # Its reads and keys each key head's, as given (Rime's launches share them over the key head's value
        # heads; the portable math repeats them, `_portable`), the keys in their dtype: a 16-bit call's a
        # 16-bit call on Rime's (`rime_rule`'s `reads`).
        return query, key, value, g, beta, (None, -given['erase_read'].astype(g.dtype)), starts, firsts
    if hooks.erase == 'additive':
        b, a = (jnp.repeat(given[name].astype(g.dtype), heads // given[name].shape[2], axis=2)
                for name in ('erase_read', 'erase_key'))
        return query, key, value, g, beta, (a, -b), starts, firsts
    # An untied erase's laid keys hold its erase vectors and its keys in turn, and its laid queries its
    # queries: one stream in their common dtype, a 16-bit call's 16-bit (Rime's launches take it so).
    common = jnp.result_type(query, key, given['erase_key'], given['erase_read'])
    b, a = (jnp.repeat(given[name].astype(common), heads // given[name].shape[2], axis=2)
            for name in ('erase_read', 'erase_key'))
    group = heads // key.shape[2]
    keys = jnp.repeat(key.astype(common), group, axis=2)
    queries = jnp.repeat(query.astype(common), group, axis=2)

    def laid(first, second):
        return jnp.stack([first, second], axis=2).reshape(first.shape[0], -1, *first.shape[2:])

    return (laid(jnp.zeros_like(queries), queries), laid(a, keys), laid(jnp.zeros_like(value), value),
            laid(g, jnp.zeros_like(g)), laid(beta, beta), (None, laid(-b, jnp.zeros_like(b))),
            None if starts is None else laid(starts, jnp.zeros_like(starts)),
            None if firsts is None else firsts * 2)


def _read_checked(hooks: recurrence.Hooks, operands: Chunk) -> dict:
    """`operands` as `hooks` read them (`recurrence.read`, the decode step's checks), a call of the conv's
    output, each key head serving a whole number of value heads, its decay of its kind's rank."""
    if hooks.conv is not None:
        raise ValueError("the chunked op takes the conv's output: its queries, keys and values")
    given = recurrence.read(hooks, operands, optional=('state',))
    key, value = given['key'], given['value']
    if value.shape[2] % key.shape[2]:
        raise ValueError(f"{value.shape[2]} value heads over {key.shape[2]} key heads: each key head serves "
                         "a whole number of value heads")
    for name, like in (('erase_key', key), ('erase_read', key), ('value_decay', value)):
        if name in given and given[name].shape != like.shape:
            raise ValueError(f"{name} is {like.shape}, as its side's operand, not {given[name].shape}")
    ranks = {'scalar': 3, 'vector': 4}
    slope = ('log_decay' in given and given['log_decay'].shape == (value.shape[2],)
             and simple_gla(hooks))
    if 'log_decay' in given and not slope and given['log_decay'].ndim != ranks[hooks.decay]:
        raise ValueError(f"a {hooks.decay} decay is {ranks[hooks.decay]}-dimensional, [B, S, Hv"
                         f"{', Dk' * (hooks.decay == 'vector')}], not {given['log_decay'].shape}")
    tokens = given['query'].shape[1]
    stepped = {name: given[name].shape[1] for name in STEPPED if name in given}
    held = {name: given[name].shape[1] for name in ('log_decay', 'z')
            if name in given and given[name].ndim > 1}
    for name in ('starts', 'valid'):
        if getattr(operands, name) is not None:
            held[name] = getattr(operands, name).shape[1]
    if any(length != tokens * hooks.substeps for length in stepped.values()) or any(
            length != tokens for length in held.values()):
        raise ValueError(f"{tokens} tokens of {hooks.substeps} updates each take keys, values and write "
                         f"gates of {tokens * hooks.substeps} and a decay of {tokens}, not {stepped | held}")
    if operands.loads is None:
        # A coupled momentum's state its pair `[B, Hv, 2, Dk, Dv]`, the memory then the momentum.
        rank, laid = (5, "[B, Hv, 2, Dk, Dv]") if hooks.coupled is not None else (4, "[B, Hv, Dk, Dv]")
        if operands.state is not None and operands.state.ndim != rank:
            raise ValueError(f"an unforked call's `state` is {rank}-dimensional {laid}, not "
                             f"{operands.state.shape} (a table [B, S', Hv, Dk, Dv] takes `loads`)")
        fields = {'stores': operands.stores, 'entry_key': operands.entry_key,
                  'entry_value': operands.entry_value, 'entry_weight': operands.entry_weight,
                  'adds': operands.adds}
        forked_only = [name for name, value in fields.items() if value is not None]
        if operands.held:
            forked_only.append('held')
        if forked_only:
            raise ValueError(f"{', '.join(forked_only)} belong to a forked call (`Chunk.loads`)")
    return given


def _prologue_of(hooks: recurrence.Hooks, operands: Chunk, dtype) -> tuple:
    """`operands` as the chunked op reads them (`_read_checked`) through the prologue's arithmetic, the
    decode step's: `(given, query, key, value, g, beta, scale, dtype, work)`, the queries and keys normed
    where `hooks` norm them, the log decay and the write gate in `work` (zero and one where `hooks` form
    none), the output's `dtype` (the operands' where None) and `work` at least fp32."""
    given = _read_checked(hooks, operands)
    valid = None if operands.valid is None else jnp.asarray(operands.valid, bool)
    if valid is not None:
        if hooks.erase != 'tied' or hooks.turns or hooks.coupled is not None:
            raise ValueError(f"a padded token keeps the memory through its decay, write gate and value decay "
                             f"alone (`Chunk.valid`): {hooks}'s transition has more")
        if (slope := given.get('log_decay')) is not None and slope.ndim == 1:
            given = {**given, 'log_decay': jnp.broadcast_to(slope, given['value'].shape[:3])}
        given = _padded_zero(given, valid, hooks.substeps)
    query, key, value = given['query'], given['key'], given['value']
    dtype = jnp.result_type(query, key, value) if dtype is None else jnp.dtype(dtype)
    work = at_least_fp32(jnp.result_type(query, key, value))
    if hooks.l2norm:
        # Normalized in fp32 and rounded once to their own dtype, as fla's in-kernel norm and the layers'
        # conv hand them to a kernel: kept fp32, a bf16 call reached a kernel as an fp32 one, its final
        # memory past fla's distance from float64 in two parts (row 184's GDN cell).
        query, key = (l2norm(x.astype(work)).astype(x.dtype) for x in (query, key))
    scale = (key.shape[-1] ** -0.5 if hooks.l2norm else 1.0) if hooks.scale is None else hooks.scale
    # A padded token's gates formed from zeros, its head's rate among them (`log_gates`).
    g, beta = recurrence.log_gates(hooks, given, work, valid)
    # No decay a token's (the queries' tokens: a token of updates, `Hooks.substeps`, decays once), and every
    # update's own write gate of one.
    g = jnp.zeros((*query.shape[:2], value.shape[2]), work) if g is None else g
    beta = jnp.ones(value.shape[:3], work) if beta is None else beta
    if valid is not None:
        # A padded token's exp(0) decay and zero write leave its memory unchanged.
        g = jnp.where(valid.reshape(*valid.shape, *(1,) * (g.ndim - 2)), g, 0.0)
        # Each update's own write gate: a padded token's every update (`Hooks.substeps`) writes none.
        beta = jnp.where(jnp.repeat(valid, hooks.substeps, axis=1)[..., None], beta, 0.0)
    return given, query, key, value, g, beta, scale, dtype, work


PADDED = ('query', 'key', 'value',
          *(field.name for field in dataclasses.fields(recurrence.Gated) if field.metadata.get('rows')))
"""The operands a token holds of its own, a padded token's zeroed (`_padded_zero`): its query, key and value
and every gate's entry a row's (`recurrence.Gated`'s `ROW` fields: the epilogue's gate among them, whose
infinity met the norm weight's zero cotangent as NaN)."""

STEPPED = ('key', 'value', 'beta')
"""The operands a token holds one of an update (`Hooks.substeps`, `[B, S m, ...]`), every other a token's."""


def _padded_zero(given: dict, valid, substeps: int) -> dict:
    """`given` with every token operand (`PADDED`) of a padded token (`valid` `[B, S]` False; each of its
    `substeps` updates' where the operand is an update's, `STEPPED`) zero, before any gate is formed or
    product taken: a padded key of `2^70` overflowed its pair's product, `inf * 0` NaN through the chunk's
    inverse into the live memory."""
    updates = jnp.repeat(valid, substeps, axis=1)

    def kept(x, held):
        return jnp.where(held.reshape(*held.shape, *(1,) * (x.ndim - 2)), x, jnp.zeros((), x.dtype))

    return {name: kept(x, updates if name in STEPPED else valid) if name in PADDED else x
            for name, x in given.items()}


def chunk(hooks: recurrence.Hooks, operands: Chunk, *, chunk_size: int = recurrence.CHUNK_SIZE,
          max_segments: int | None = None, dtype=None):
    """`(output [B, S, Hv, Dv], final memory [B, Hv, Dk, Dv])` of a sequence through the recurrence of
    `hooks` (`recurrence.Hooks`, the decode step's form), the output in `dtype` (the queries', keys'
    and values' common dtype where None) and the memory in at least fp32.

    The prologue (the l2 norm, the queries' scale, the gates' activations) and the epilogue (the
    skip, the gated RMS norm) are the decode step's arithmetic (`recurrence.step_reference`) on every
    token, in at least fp32. The recurrence between them runs on the kernel the delta rule's selector gives
    each product (`GATED_DELTA`: Rime's chunked launches, the port of fla's kernels,
    `fla_rule`, or a TPU's Pallas scan); without the delta rule, a rated decay (Mamba2's SSD) runs on the
    kernel the scan's selector gives each product (`SCAN`: Rime's linear rule, or a TPU's Pallas scan where
    its tiling covers the geometry); else on the portable math
    (`xla_mainloop`, in `chunk_size` chunks, the delta rule's no longer than `held_chunk`, which a kernel's
    need not match), which `generation.chosen` names for either selector ('xla').
    Packed documents (`starts`, at most `max_segments` a row) each compute as they would alone. A conv
    runs before the op: it takes the conv's output. The operands the hooks read are checked as the
    decode step's (`recurrence.read`), and a rated decay is taken on its declared domain, a contraction.
    A memory entering is read through its chunk's decays at their size while it lies within 2^96 of the
    values: past it, a decay that leaves fp32's normals (a chunk's prefix under 2^-126) reads it as zero, as
    fla's chunked form does (row 2344). A decay past fp32's least normal reads zero as fla's does. A call
    names a kernel through `generation.chosen` alone (row 959: the selectors decide every call). A coupled
    momentum (`recurrence.Hooks.coupled`) runs on the portable math alone (`recurrence_coupled`)."""
    given, query, key, value, g, beta, scale, dtype, work = _prologue_of(hooks, operands, dtype)
    state = operands.state
    if hooks.coupled is not None:
        return recurrence_coupled.chunked(hooks, given, query, key, value, g, beta, operands,
                                          chunk_size=chunk_size, scale=scale, work=work, dtype=dtype)
    (query, key, value, g, beta, erase, starts, firsts, max_segments), stride = _laid(
        hooks, (query, key, value, g, beta), given, operands.starts, operands.firsts, max_segments)
    erase_left, correction = (None, None) if erase is None else erase
    forked = None
    if operands.loads is not None:
        forked = Forked.of(operands, starts, firsts, work)
        firsts = forked.firsts
        max_segments = firsts.shape[1]
    readout = hooks.reads == 'after' and not hooks.own_weight
    # A readout apart from its group's writes (Mamba-3's) Rime's launches and the TPU's scan read as their
    # readout names it (`_read_state`); the portable math as the decayed query's read of the state entering
    # the token, `(g q)^T S`, exactly the state after the update less the token's write.
    apart = hooks.apart
    op = GATED_DELTA
    if hooks.rated and not hooks.delta and not hooks.l2norm and hooks.scale is None and readout:
        # Each of its routes adds the skip, the port in its kernels.
        op = SCAN
        out, final = _rated_scan(hooks, query, key, value, g, beta, given, state, starts, firsts, chunk_size,
                                 work, dtype, max_segments=max_segments, forked=forked,
                                 normed=hooks.output if stride == 1 else None)
    else:
        out, final = _on_kernels(hooks, given, (query, key, value, g, beta, state, starts, firsts), forked,
                                 erase=(erase_left, correction), max_segments=max_segments, scale=scale,
                                 chunk_size=chunk_size, work=work, dtype=dtype, readout=readout, apart=apart,
                                 normed=hooks.output if stride == 1 else None, stride=stride)
    if hooks.output is not None and stride == 1:
        return out, final
    # The kernels' outputs each token's (`_on_kernels`); the epilogue in work, the output rounded once, the
    # op's own as its kernels are (`portable`).
    return portable(op, functools.partial(recurrence.normed, hooks, dtype=dtype, axes=HEADS), out, given,
                    work), final


def _on_kernels(hooks: recurrence.Hooks, given: dict, laid: tuple, forked, *, erase: tuple, max_segments,
                scale, chunk_size: int, work, dtype, readout: bool, apart: int,
                normed: norms.OutputNorm | None, stride: int = 1):
    """`chunk`'s recurrence on the kernel the delta rule's selector gives each product (`GATED_DELTA`), over
    its `laid` operands `(query, key, value, g, beta, state, starts, firsts)`: the forms its kernels do not
    run hand over to the portable math there, reported as the call's route. A kernel's output unrounded, as
    the portable math's, where an epilogue reads it wider than the operands or the caller's dtype is not
    theirs (Mamba-3's fp32 rank terms add to it, `chunk_mamba3`), so the output is rounded once. Where
    `normed` (`hooks.output`), the output leaves through it (`_normed`) in `dtype`, else in `work`. Where a
    call's token is `stride` laid updates (`_laid`), every kernel returns its tokens' outputs alone, each its
    last update's: the portable math reads those alone (`xla_mainloop`'s `readout_stride`, an unforked,
    unturned call's), every other kernel reads every update and drops the rest."""
    query, key, value, g, beta, state, starts, firsts = laid
    erase_left, correction = erase
    operand = jnp.result_type(query, key, value)
    # An epilogue reads the kernel's own rounding where it reads the output back in the operands' dtype
    # (`OutputNorm.read_in`), else the output wide.
    read_in = None if hooks.output is None else hooks.output.read_in
    narrow = read_in is not None and jnp.dtype(read_in) == operand
    epilogue = (hooks.output is not None and not narrow) or (hooks.output is None and dtype != operand)
    # The output wide where an epilogue or the caller reads it so, or a skip adds to it in `work`
    # (`recurrence.skipped`): rounded to the operands' dtype first, it loses what that sum keeps.
    wide_out = epilogue or hooks.skip
    transition, reads = _transition(hooks, correction)
    # The least log decay a token the layer proves, which a decay a key dimension's port prefix reads
    # (`fla_gdn.prefix_limbs`).
    decay_bound = hooks.decay_bound if hooks.decay == 'vector' else None
    skip = given['skip'] if hooks.skip else None
    # The selector and the kernels' rule close over the call's shapes alone (`_shaped`).
    walking = None if forked is None else forked.carrying(*_shaped(*forked.walked))
    whole = whole_intermediates(hooks, operand)
    case_of = functools.partial(
        _ported_case, hooks, _shaped(query, key, value, g, beta, state, starts, reads),
        {'max_segments': max_segments, 'wide': wide_out, 'forked': walking, 'readout': readout,
         'apart': apart, 'transition': transition, 'chunk_size': chunk_size,
         'varying': bool(jax.typeof(value).mat.varying), 'whole': whole})

    def product_kernel(product: str) -> str:
        return select(GATED_DELTA, case_of(product)).kernel

    def training_kernel(decay_trained: bool) -> str | KernelRefused:
        return select_held(GATED_DELTA, case_of('training', decay_trained))

    def run(kernel, query, key, value, g, beta, skip, state, starts, firsts, turn, correction, across,
            erase_left, own_weight, *walked):
        # Every kernel walks the packed rows, each document from its own memory, its values read once with
        # the skip's (`_read_once`), their gradients summed before they round once.
        carried = None if walking is None else walking.carrying(*walked)
        wide, own = _read_once(value, work)
        # A token's reading update its last laid one (`_laid`), which the portable math alone reads where it
        # walks an unforked, unturned call; every other kernel's output its updates' all.
        strided = stride > 1 and kernel == 'xla' and carried is None and turn is None
        reading = slice(stride - 1, None, stride) if strided else slice(None)
        if g.ndim == 1:
            g = jnp.broadcast_to(g, value.shape[:3])
        if kernel in ('fla', 'rime'):
            # Rime's output launch weighs each token's own write in its scores' diagonal; fla's port none.
            # Rime's rule takes the values' wide read where the skip reads it too, so its gradient sums with
            # the skip's before it rounds (`rime_delta.rule`); fla's port takes them in their own dtype.
            weighed = own_weight if kernel == 'rime' else None
            tokens = (query, key, wide if kernel == 'rime' and hooks.skip else own, g, beta, state)
            out, final = _on_port(hooks, kernel, tokens, turn, starts, firsts, carried, scale=scale,
                                  max_segments=max_segments, wide=wide_out, decay_bound=decay_bound,
                                  erase=(erase_left, correction), own=weighed, launched=operand,
                                  whole=whole and kernel == 'rime')
            if own_weight is not None and weighed is None:
                out = _own_written(out, query, key, beta, own_weight, wide, scale=scale, work=work)
        else:
            if kernel == 'tpu':
                query, key = query.astype(work), key.astype(work)
                if carried is not None and carried.entry is not None:
                    carried = dataclasses.replace(carried, entry=tuple(t.astype(work) for t in carried.entry))
                launch = functools.partial(_tpu_unrated_launch, scale=scale, chunk_size=chunk_size,
                                           work=work, apart=apart)
            else:
                launch = functools.partial(_portable, hooks, chunk_size, scale=scale, dtype=work,
                                           own=own_weight, correction=correction, across=across,
                                           erase_left=erase_left, readout_stride=stride if strided else 1)
            out, final = _turned_or_plain(launch, query[:, reading] if strided else query, key, wide,
                                          g, beta, state, None, turn, starts=starts, firsts=firsts,
                                          forked=carried, scale=scale, group=hooks.group)
        out = recurrence.skipped(hooks, out, wide[:, reading], {'skip': skip}, work)
        # Each token's output its last update's (`_laid`), where its kernel read every update.
        out = out if strided or stride == 1 else out[:, stride - 1::stride]
        return out.astype(work if wide_out else operand), final

    operands = (query, key, value, g, beta, skip, state, starts, firsts, given.get('turn'), correction,
                given['value_decay'].astype(work) if hooks.value_decay else None, erase_left,
                given.get('own') if hooks.own_weight else None)
    walked = () if forked is None else forked.walked
    kernel_of = GATED_DELTA.bound(product_kernel)
    # The log decay (operand 3) the reverse mode's kernel is chosen by, its gradient taken or not.
    deferred = Deferred(3, GATED_DELTA.bound(training_kernel))
    if normed is None:
        # The skip's `D` (operand 5) is the call's parameter.
        return _per_product(GATED_DELTA, kernel_of, run, *operands, *walked, parameters=(5,),
                            deferred=deferred)
    return _normed(hooks, normed, GATED_DELTA, kernel_of, run, operands, walked, given['z'], given['weight'],
                   work=work, dtype=dtype, deferred=deferred)


def _on_port(hooks: recurrence.Hooks, kernel: str, tokens: tuple, turn, starts, firsts, carried, *, scale,
             max_segments, wide: bool, decay_bound, erase: tuple, own=None, launched=None,
             whole: bool = False):
    """A call's `tokens` `(query, key, value, g, beta, state)` on the port's or Rime's launches (`kernel`'s
    `_ported_rule`), a turned call's documents each in its own frame (`_turned_or_plain`), the launches
    unturned, Rime's weighing each token's own write by `own` `[Hv, Dk]` where given, launching in the
    call's operands' dtype `launched` and keeping their intermediates fp32 where `whole` (`rime_rule`):
    their output and final memory."""
    ported = functools.partial(_ported_rule, kernel, decayed=hooks.decay != 'none',
                               max_segments=max_segments, scale=scale, wide=wide, decay_bound=decay_bound,
                               erase=erase, delta=hooks.delta, state_read=_read_state(hooks), own=own,
                               launched=launched, whole=whole)

    def ported_launch(q, k, v, decay, write, memory, starts, firsts, skip, table):
        del skip  # Added after, as the ports' launches take none.
        return ported(q, k, v, decay, write, memory, starts, firsts, forked=table)

    query, key, value, g, beta, state = tokens
    return _turned_or_plain(ported_launch, query, key, value, g, beta, state, None, turn, starts=starts,
                            firsts=firsts, forked=carried, scale=scale, group=hooks.group)


def _own_written(out, query, key, beta, own_weight, values, *, scale, work):
    """`out` of launches reading the state before the update (fla's port's) with the token's own write's
    weight added, `((q own beta k) . 1) v`, each value head's queries and keys its key head's, in `work`."""
    heads = values.shape[2]
    q, k = (jnp.repeat(x.astype(work), heads // x.shape[2], axis=2) for x in (query, key))
    strength = jnp.sum(q * own_weight.astype(work) * beta.astype(work)[..., None] * k, axis=-1)
    return out.astype(work) + (scale * strength)[..., None] * values


def _shaped(*arrays) -> tuple:
    """Each of `arrays` as its shape, dtype and weak type (`jax.ShapeDtypeStruct`), None as None: what a
    selector reads of an operand, which a span's identity states (`derivatives._span_key`). Closing over the
    operands themselves (values of the trace in progress), the kernels' rule's spans were traced again at
    every call, transform and plan of a recurrence (row 16954)."""
    return tuple(None if x is None else
                 jax.ShapeDtypeStruct(x.shape, x.dtype, weak_type=jax.typeof(x).weak_type) for x in arrays)


def _ported_case(hooks: recurrence.Hooks, shaped: tuple, options: dict, product: str,
                 decay_trained: bool = False) -> "PortCase":
    """`_on_kernels`' call's case for `product` (`port_case`), its decay's gradient taken where
    `decay_trained`, from its operands' shapes `shaped` (`_shaped`: `(query, key, value, g, beta, state,
    starts, reads)`) and its `options`."""
    query, key, value, g, _, state, starts, reads = shaped
    return port_case(query, key, value, g, state, starts, product=product, delta=hooks.delta,
                     decayed=hooks.decay != 'none', turns=hooks.turns, reads=reads, erase=hooks.erase,
                     state_read=_read_state(hooks), own=hooks.own_weight, skip=hooks.skip,
                     decay_trained=decay_trained, **options)


def _read_state(hooks: recurrence.Hooks) -> tuple[str, int]:
    """The state each query reads as Rime's chunked launches name it (`composites.chunked.READOUTS`, with its
    group's tokens): after its token's update, before it (`Hooks.reads` 'before', RWKV6's), or apart from each
    group's writes (`Hooks.group`, Mamba-3's); an own write's weight (`Hooks.own_weight`) is Rime's output
    launch's diagonal (`PortCase.own`), added after fla's port."""
    if hooks.reads == 'before':
        return ('before', 1)
    if hooks.reads == 'apart':
        return ('apart', hooks.group)
    return ('after', 1)


def _forward_as(forward: str, kernel_of: Callable[..., str], product: str) -> str:
    """`kernel_of(product)`, the forward's kernel `forward`, decided already (`_normed`)."""
    return forward if product == 'forward' else kernel_of(product)


def _normed(hooks: recurrence.Hooks, norm: norms.OutputNorm, op: Op, kernel_of: Callable[..., str], run,
            operands: tuple, walked: tuple, gate, weight, *, work, dtype, parameters: tuple = (5,),
            deferred: "Deferred"):
    """`_on_kernels`' call whose output leaves through the epilogue's gated norm `norm` (`hooks.output`): the
    recurrence on its kernels (`_per_product`), its output named as the recurrence's
    (`residuals.recurrence_output`), normed after the launches outside their rule (`recurrence.normed`),
    placed as the launch places it, so a remat rung keeps that one array and forms the norm again. In the
    rule in training a rung kept the normed output beside the output the norm read (the gate scales after the
    norm, so the norm's gradient takes the latter): 3.42 GiB a GPU of Qwen3.5-4B's two-device step (row
    14433). `parameters` are `_on_kernels`' by default; `deferred` its reverse mode's kernel
    (`_per_product`)."""
    # The forward's kernel chosen once, its route reported once, whichever rule traces it.
    forward = kernel_of('forward')
    chosen = functools.partial(_forward_as, forward, kernel_of)
    out, final = _per_product(op, chosen, run, *operands, *walked, parameters=parameters, deferred=deferred)
    read = recurrence_output(out.astype(norm.read_in or work))
    normalized = portable(op, functools.partial(recurrence.normed, hooks, dtype=dtype, axes=HEADS), read,
                          {'z': gate, 'weight': weight}, work)
    return placed_like(normalized, out), final


def _transition(hooks: recurrence.Hooks, correction) -> tuple[bool, jax.Array | None]:
    """Whether a call's transition is its own (`PortCase.transition`), and the reads its keys erase along
    where declared unit (`Hooks.erase` 'read', `Hooks.unit_reads`, the laid correction's reader negated):
    undeclared, a transition."""
    reading = hooks.erase == 'read' and hooks.unit_reads and correction is not None
    reads = -correction if reading else None
    own = hooks.erase not in ('tied', 'read') or hooks.value_decay or (hooks.erase == 'read' and not reading)
    return bool(own), reads


def _laid(hooks: recurrence.Hooks, tokens: tuple, given: dict, starts, firsts, max_segments: int | None):
    """A call's `tokens` `(query, key, value, g, beta)` laid as the op's tokens: a token's updates in turn
    (`_substeps_laid`, `Hooks.substeps`), an untied erase's two tokens or an additive erase's one beside its
    erase vectors (`_erases_laid`), or as given, each a form of its own (`recurrence.Hooks`' validation).
    `((query, key, value, g, beta, erase, starts, firsts, max_segments), stride)`: the laid tokens a call's
    token takes, its output its last's, `erase` `_erases_laid`'s."""
    query, key, value, g, beta = tokens
    if hooks.substeps > 1:
        query, g, starts, firsts, max_segments = _substeps_laid(hooks.substeps, query, g, starts, firsts,
                                                                max_segments)
        return (query, key, value, g, beta, None, starts, firsts, max_segments), hooks.substeps
    if hooks.erase in ('read', 'untied', 'additive'):
        laid = _erases_laid(hooks, query, key, value, g, beta, given, starts, firsts)
        return (*laid, max_segments), 2 if hooks.erase == 'untied' else 1
    return (query, key, value, g, beta, None, starts, firsts, max_segments), 1


def _substeps_laid(substeps: int, query, g, starts, firsts, max_segments: int | None):
    """A call of `substeps` delta-rule updates a token (`Hooks.substeps`, DeltaProduct's) as the op's tokens,
    its keys', values' and write gates' own in turn: each token's query on its last update (zeros on the
    others, whose outputs the op drops) and its decay on its first (zeros, no decay, on the others), a packed
    document from its first token's first update, fla's `chunk_gated_delta_product`'s layout; a row of
    packed documents at most a document a token where `max_segments` bounds none, its updates holding none
    of their own."""
    if starts is not None and max_segments is None:
        max_segments = starts.shape[1]
    def spread(x, at: int):
        # Padded beside each token on an axis of its own, so the laid operand keeps the token's placement.
        before = at % substeps
        widths = ((0, 0), (0, 0), (before, substeps - 1 - before)) + ((0, 0),) * (x.ndim - 2)
        laid = jnp.pad(x[:, :, None], widths)
        return laid.reshape(x.shape[0], x.shape[1] * substeps, *x.shape[2:])

    return (spread(query, -1), None if g is None else spread(g, 0),
            None if starts is None else spread(starts, 0), None if firsts is None else firsts * substeps,
            max_segments)


@dataclasses.dataclass(frozen=True)
class PortCase:
    """A delta rule's call as the port's selector reads it (`GATED_DELTA`): whether a caller's
    `shard_map` that checks varying axes holds operands that vary (`varying`), the operands' common
    `dtype`, the keys' width (`key_width`), its heads' shape on a launch's shard: key heads, value heads and
    the values' width (`heads`), the product it is selected for (`product`: 'forward' where no gradient is
    taken, 'training' where one is, `_per_product`), and the recurrence's form: whether it is the delta rule
    (`delta`) and decays (`decayed`), whether its decay is a key dimension's (`per_key`), whether its
    documents enter earlier documents' finals (`forked`, `Chunk.loads`), whether its readout reads the state
    after its token's update alone (`readout`: `Hooks.reads` 'after' and no `Hooks.own_weight`) or after it
    less its group's writes (`apart`, the group's tokens: 'apart', which no port's kernels form; zero where it
    does not), the key pairs its state turns (`turns`, `Hooks.turns`), whether its transition is other than
    the delta rule's own beside a decay along the keys (`transition`: `Hooks.erase` past 'tied', or
    `Hooks.value_decay`), whether its keys erase along reads of their own (`reads`: `Hooks.erase` 'read' of
    reads declared unit), and whether the TPU's Pallas scan runs on the device (`tpu_device`) and tiles the
    call (`tpu_geometry`) in chunks of `chunk_size`."""

    varying: bool
    dtype: np.dtype
    key_width: int
    heads: tuple[int, int, int]
    product: str = 'forward'
    delta: bool = True
    decayed: bool = True
    per_key: bool = False
    forked: bool = False
    readout: bool = True
    apart: int = 0
    turns: int = 0
    transition: bool = False
    reads: bool = False
    tpu_device: bool = False
    tpu_geometry: bool = False
    chunk_size: int = recurrence.CHUNK_SIZE
    tokens: tuple[int, int] = (1, 1)
    segments: int | None = None
    wide: bool = False
    erase: str = 'tied'
    slots: tuple[int, int, int, bool] | None = None
    leaves: bool = False
    lane: int = 0
    independent: bool = False
    state_read: tuple[str, int] = ('after', 1)
    own: bool = False
    skip: bool = False
    decay_trained: bool = False
    whole: bool = False
    """A shard's rows and tokens (`tokens`), its packed rows' documents bound (`segments`; None, its rows'
    tokens in turn), whether its caller reads its output wider than the operands (`wide`), its erase
    (`erase`, `Hooks.erase`: a read's and an untied one's laid tokens correct their keys' writes along reads
    of their own, `_erases_laid`), a forked call's table of memories where each document enters one slot
    of it (`slots`: its given memories, the held its documents leave, its documents and whether each adds its
    entry write; None unforked, or where a document enters more, an added slot or a turn), whether it returns
    the memories its documents leave (`leaves`, `Chunk.leaves`), what their first slots are multiples of
    (`lane`, `Chunk.lane`), the readout (`state_read`), its token's own weight (`own`), whether a skip
    reads its values too (`skip`, `Hooks.skip`: Rime's rule takes them wide, `rime_delta.rule`) and whether
    its training takes its decay's gradient (`decay_trained`: its log decay's cotangent live in reverse mode,
    `_per_product`'s `Deferred`) and whether its launches keep their intermediates fp32 (`whole`,
    `whole_intermediates`): what Rime's launches take and plan at (`RIME_DELTA`)."""

    @property
    def cell(self) -> tuple[str | None, tuple]:
        """Match a measured launch on the shard's own device, storage and token layout.
        The port's requirements still decide which transitions and readouts it can run."""
        target = generation.gpu_target()
        return target.generation, (target.device_kind, self.tokens, self.heads, self.key_width, self.per_key,
                                   self.dtype, self.segments, self.wide, self.product)

    @property
    def widest(self) -> int:
        """The widest keys the port takes in the call's dtype."""
        return recurrence.PORT_WIDEST_KEYS if self.dtype.itemsize == 2 else recurrence.PORT_WIDEST


class Varied(Protocol):
    @property
    def varying(self) -> bool: ...


def _varying[C: Varied]() -> Requirement[C]:
    """A checked map's varying call, which native launches take (`launches._typed`, `_per_product`)."""
    return Requirement('varying', lambda case: not case.varying or generation.backend() in ('gpu', 'tpu'),
                       "a checked shard_map's varying operands, interpreted: Pallas's interpreter traces a "
                       "launch's body apart from the map, its axes bound to none", row=INHERENT)


_TRITON = ("no CUDA GPU Dew's Triton kernels run on (sm80 or later): off one the port's kernels "
           "interpret, as the CPU suite runs them where a call names the port")


def upstream_precision(dtype) -> bool:
    """Whether the run's declaration (`dew.nn.precision_values.effective_precision`) admits the upstream's
    products (fla's and mamba_ssm's Triton dots, on a GPU) for a call in `dtype`: a 16-bit call's, exact with
    fp32 sums, where the declaration takes those (`exact_products`); an fp32 call's, TF32, at no more than the
    default. Where it does not, no run of the upstream computes at the declared precision: the port hands the
    call over (`_port_precision`), and a test's oracle is the recurrence a token at a time (testing.md)."""
    dtype = jnp.dtype(dtype)
    if dtype.itemsize == 2:
        return exact_products(None, dtype)
    return dtype == jnp.float32 and asks_default_precision(None, configured=True)


def _port_precision(case) -> bool:
    """Whether the run's declaration admits a port's products for a call of `case.dtype`, or Rime's chunked
    launches', which multiply as the upstream does (16-bit operands whole into fp32 sums, fp32 ones in TF32)
    (`upstream_precision`). Off a CUDA GPU (`generation.rime_at_least(8, 0)`) the port's kernels interpret
    and Rime's launches lower to their meaning, their products exact under any declaration (`fla_gdn._dot`'s
    `exact`: an fp32 product summed in float64 and rounded once)."""
    return not generation.rime_at_least(8, 0) or upstream_precision(case.dtype)

_PORT_PRECISION = ("a product precision the run declares that the port's products, or Rime's chunked "
                   "launches', do not compute: above the default for fp32 operands, whose products they take "
                   "in TF32, or a dot algorithm that narrows 16-bit ones")


READOUT_HANDOFF = ("a readout of the state entering its token, weighing its token's own write "
                   "(`recurrence.Hooks.reads`, `Hooks.own_weight`: RWKV6's), or apart from its group's "
                   "writes (Mamba-3 MIMO's, `Hooks.apart`), which the port's kernels form none of and the "
                   "portable math's forms write (`recurrence_forms.forms`)")
"""Why a kernel of the chunked op hands a call of another readout over to the portable math."""

TURN_HANDOFF = ("a state that turns its key pairs (`recurrence.Hooks.turns`: Mamba-3's rotating basis), "
                "which the turned wrapper takes around Rime's launches, the TPU's scan and the portable "
                "math (`recurrence_turned`) and the port's kernels do not")
"""Why a port's kernel hands a turned call over to the portable math."""


TRANSITION_HANDOFF = ("an erase of its own or a decay along the values (`recurrence.Hooks.erase`: GDN-2's, "
                      "Comba's, RWKV7's or Oja's; `Hooks.value_decay`: two-sided GLA's), whose chunk forms "
                      "the portable math writes from its token map (`recurrence_forms.forms`) and the "
                      "port's kernels do not form")
"""Why a kernel of the chunked op hands a call of another transition over to the portable math."""


PORT_FORKED = Refusal('forked', "a forked call, whose documents enter earlier documents' finals of the same "
                      "call (`Chunk.loads`): the port runs a call's documents as sequences of their own in "
                      "parallel (fla's varlen), which no document's memory can wait on", row=INHERENT)
"""Why fla's port takes no forked call, inherently: its documents run in parallel."""

READS_HANDOFF = ("an erase along reads of its own (`recurrence.Hooks.erase` 'read': the preconditioned delta "
                 "rules'), whose system and weights Rime's launches form from them and fla's kernels do not")

TRANSITION: Requirement[PortCase] = Requirement('transition', lambda case: not case.transition,
                                                TRANSITION_HANDOFF, row=INHERENT, kind='handoff')
"""A call of a transition of its own handed to the portable math before any kernel's needs are asked: a
kernel a call names refuses no such call (`selection`'s order)."""

PORT_SUPPORTS: tuple[Requirement[PortCase], ...] = (
    TRANSITION,
    Requirement('reads', lambda case: not case.reads, READS_HANDOFF, row=INHERENT, kind='handoff'),
    Requirement('gated', lambda case: case.delta and case.decayed,
                "a recurrence other than the gated delta rule, which the rule's kernels run (fla's "
                "chunk_gated_delta_rule and chunk_kda): no delta rule (a "
                "gated linear attention, a rated scan with its keys normed or scaled) or no decay (the plain "
                "delta rule), which the portable math runs", row=INHERENT, kind='handoff'),
    _varying(),
    Requirement('float64', lambda case: case.dtype != jnp.float64,
                "float64 operands, whose rule is the reference math itself", row=INHERENT),
    Requirement('key_width', lambda case: case.key_width <= case.widest,
                lambda case: f"keys {case.key_width} wide; the port takes at most {case.widest} in "
                             f"{case.dtype.name}", row=INHERENT),
    Requirement('triton', lambda case: cuda_at_least(8, 0), _TRITON, row=INHERENT, kind='measured'),
    Requirement('precision', _port_precision, _PORT_PRECISION, row=INHERENT, kind='handoff'),
    Requirement('forked', lambda case: not case.forked, PORT_FORKED.detail, row=INHERENT),
    Requirement('readout', lambda case: case.readout, READOUT_HANDOFF, row=INHERENT, kind='handoff'),
    Requirement('turns', lambda case: not case.turns, TURN_HANDOFF, row=INHERENT, kind='handoff'),
)
"""What the port (`fla_rule`) needs of a rule's call: the gated delta rule, a decay with the delta rule (the
other forms hand over to the portable math, the call's route reporting it); a GPU Dew's Triton kernels run on,
any of them (no target's row names it, so no GPU falls to the portable math's step), and every shape, dtype,
chunk size and mesh, a caller's `shard_map` that checks varying axes among them where the kernels launch
natively (`_varying`); not float64 operands, whose rule is the reference math itself, nor keys wider than the
port takes in their dtype. Packed documents take the port at any bound: it stores the memories by where they
pass, as many as the tokens' chunks, a row's and one, whatever the bound (`chunked_launch.Sequences`)."""

FLA_PORT = Kernel[PortCase]('fla', PORT_SUPPORTS)
"""Dew's port of fla's kernels (`fla_rule`)."""


def _linear_per_head(case: PortCase) -> bool:
    """Whether the delta rule's selector's call is the linear rule under a decay a head: a rated scan its
    scan's selector leaves it (a scale or norm of its own), Mamba-3's, a gated linear attention's, a
    log-linear attention's levels. The TPU Pallas scan takes no other (`TPU_PORT_SUPPORTS`)."""
    return not case.delta and case.decayed and not case.per_key


LEAVES = Requirement[PortCase](
    'leaves', lambda case: not case.leaves,
    "a call that returns the memory each of its documents leaves (a server's prompts in lanes): Rime's state "
    "launch returns its table of them, and the portable math", row=INHERENT, kind='handoff')

TPU_PORT_SUPPORTS: tuple[Requirement[PortCase], ...] = (
    TRANSITION, LEAVES,
    Requirement('reads', lambda case: not case.reads, READS_HANDOFF, row=INHERENT, kind='handoff'),
    Requirement('unrated_scan', _linear_per_head,
                "the TPU Pallas scan takes a scalar-decay recurrence without the delta rule (Mamba-3 and "
                "unrated scans), not a delta rule or per-key decay", row=INHERENT, kind='handoff'),
    _varying(),
    Requirement('float64', lambda case: case.dtype != jnp.float64,
                "float64 operands, whose scan is the reference math itself", row=INHERENT),
    Requirement('readout',
                lambda case: case.readout or (case.apart > 0 and case.chunk_size % case.apart == 0),
                READOUT_HANDOFF, row=INHERENT, kind='handoff'),
    Requirement('device', lambda case: case.tpu_device,
                "no TPU backend: off a TPU the Pallas scan interprets where a call names it",
                row=INHERENT, kind='measured'),
    Requirement('geometry', lambda case: case.tpu_geometry,
                "the TPU Pallas scan takes power-of-two widths and a chunk within its VMEM budget",
                row=INHERENT),
    Requirement('chunk', lambda case: case.chunk_size >= MIN_CHUNK,
                lambda case: f"a chunk of {case.chunk_size}, shorter than the {MIN_CHUNK} the TPU's scan is "
                             "preferred at", row=INHERENT, kind='measured'),
    Requirement('precision', lambda case: exact_products(None, at_least_fp32(case.dtype)),
                "a dot algorithm the run declares that narrows the scan's fp32 products, which the TPU's "
                "scan takes whole (`ssd._mm`, HIGHEST)", row=INHERENT, kind='handoff'),
)
"""What the TPU Pallas scan (`ssd.unrated_tpu_scan`, row 7940) needs of a non-delta scalar-decay call
(Mamba-3 turned calls, packed or forked, and unrated scans)."""

TPU_PORT = Kernel('tpu', TPU_PORT_SUPPORTS)
"""The TPU Pallas scan of a non-delta scalar-decay call (`TPU_PORT_SUPPORTS`)."""

class Typed(Protocol):
    @property
    def dtype(self) -> np.dtype: ...


def _rime_forms[C: Typed]() -> Requirement[C]:
    """What Rime's chunked launches need of a run (`fast_rounding`): its fast forms, whose numbers they
    compute; a run's accurate forms hand the call on, never rounded past its declaration."""
    return Requirement(
        'forms', lambda case: fast_rounding(case.dtype),
        "the run's accurate forms, which keep a call's states and scores whole and an fp32 call's products "
        "whole: Rime's chunked launches round them at the upstream's points (each product's operands in the "
        "tokens' dtype, an fp32 call's TF32), the fast forms' numbers; the ports' whole forms and the "
        "portable math compute the accurate ones", row=INHERENT, kind='handoff')


class Produced(Protocol):
    @property
    def decay_trained(self) -> bool: ...


_DECAY_GRADIENT = (
    "a decay a head's gradient on Rime's linear rule (Mamba2's rated scan in every form of it, a linear "
    "write gate's, Mamba-3's, a log-linear attention's levels): each step's own on its launches, held to "
    "its release's on a GPU before Rime trains it (mamba_ssm's rated scan, fla's simple GLA), a write "
    "gate's with its intermediates whole under either policy (docs/design/kernel-templates.md), whose "
    "launches keep its states and scores whole (`whole_intermediates`) and round its written values and "
    "their gradient to the tokens' dtype; its forward and a gradient leaving its decay alone run there, its "
    "decay's training on another kernel, and a run naming Rime for it is refused that gradient")
"""Why Rime's linear rule takes no training of a head's decay (`_trains_decay`, ledger 21335): a capability,
so a run naming Rime gets a refusal, never a gradient unqualified or rounded past its form's contract."""


def _trains_decay[C: Produced](unsafe: Callable[[C], bool]) -> Requirement[C]:
    """Rime's linear rule's training of a head's decay (`unsafe` of a case, its scan's every call or the delta
    rule's selector's linear calls under a head's decay), whose gradient its launches compute wrong
    (`_DECAY_GRADIENT`): asked of a call whose reverse mode takes that gradient (`PortCase.decay_trained`),
    a capability a forced choice cannot pass."""
    return Requirement('gradient', lambda case: not (case.decay_trained and unsafe(case)), _DECAY_GRADIENT,
                       row='ledger 21335')


def whole_intermediates(hooks: recurrence.Hooks, dtype) -> bool:
    """Whether Rime's launches keep a call's states, scores and their adjoints fp32 (`rime_delta.rule`'s
    `whole`; its tokens in their own dtype): the linear rule under a head's decay or none, over 16-bit
    operands (an fp32 call's are fp32 already), where no upstream release holds the form (a write gate
    without the delta rule, Mamba-3's: docs/design/kernel-templates.md), whose numbers keep them whole;
    Mamba-2's rated scan and fla's simple GLA round theirs where their releases do."""
    released = hooks.rated or simple_gla(hooks)
    return not hooks.delta and hooks.decay != 'vector' and jnp.dtype(dtype).itemsize == 2 and not released


RIME_SUPPORTS: tuple[Requirement[PortCase], ...] = (
    # Asked before the varying map's need: a call of another transition (Oja's) is handed on, not refused.
    Requirement('transition',
                lambda case: not case.transition or (case.delta and case.erase in ('read', 'untied')),
                "a transition of its own other than the delta rule's erase along reads or vectors of its "
                "own (a read erase's reads, an untied one's laid tokens): RWKV7's additive erase, Oja's "
                "along the values or a decay along the values (two-sided GLA's), whose chunk forms the "
                "portable math writes from its token map (`recurrence_forms.forms`), which Rime's chunked "
                "launches do not compute", row=INHERENT, kind='handoff'),
    _varying(),
    Requirement('precision', _port_precision, _PORT_PRECISION, row=INHERENT, kind='handoff'),
    _rime_forms(),
    Requirement('form', lambda case: not case.forked or case.slots is not None,
                "a forked call whose documents enter more than one slot of its table of memories (an added "
                "slot): Rime's chunked launches walk documents each entering one slot, adding its "
                "entry write where it gives one", row=INHERENT, kind='handoff'),
    _trains_decay(_linear_per_head),
)
"""What Rime's chunked delta rule needs of a call (`rime_delta.rule`): products at the run's declared
precision under its fast forms, the form its launches compute, and of the linear rule under a decay a head no
training of that decay (`_trains_decay`); Rime's own planner admits the rest at the call's operands
(`_rime_delta_declined`), its output fp32 where its caller reads it wide."""


def _delta_launches(query, key, value, g, beta, state, starts, reads, firsts, loads, stores, entries, own,
                    turns, *,
                    key_width: int, held: int, delta: bool, state_read: tuple[str, int], training: bool,
                    leaves: bool, lane: int, independent: bool, wide: bool, whole: bool):
    """The chunked rule's launches as its dispatch makes them on a shard (`rime_delta.local_rule`): the
    forward's, and the backward's where it trains."""
    def ruled(query, key, value, g, beta, state, reads, entries, own):
        return rime_delta.local_rule(query, key, value, g, beta, state, starts, reads, firsts, loads, stores,
                                     entries, own, turns, scale=key_width ** -0.5, held=held, delta=delta,
                                     readout=state_read, leaves=leaves, lane=lane, wide=wide,
                                     whole=whole, independent=independent)

    operands = (query, key, value, g, beta, state, reads, entries, own)
    if not training:
        return ruled(*operands)
    out, pull = jax.vjp(ruled, *operands)
    return out, pull(out)


def _delta_launch(dtype, key_width: int, heads: tuple[int, int, int], tokens: tuple[int, int],
                  segments: int | None, *, per_key: bool | None, reads: bool, training: bool,
                  slots: tuple[int, int, int, bool] | None, delta: bool, turns: int = 0,
                  state_read: tuple[str, int] = ('after', 1), own: bool = False,
                  leaves: bool = False, lane: int = 0, independent: bool = False,
                  wide: bool = False, skip: bool = False, whole: bool = False) -> rime_common.Launch:
    """The chunked rule's launches of a shard's call as Rime's planner is asked of them (`_delta_launches`):
    its queries and keys of `heads`' key heads, its values of their value heads and widths, over `tokens`,
    a decay a head's or a key's each (`per_key`, None for none), a forked call's table of memories its
    `slots`, returning what its documents leave where it `leaves` that, each from a multiple of `lane`, the
    delta rule's or the linear rule's (`delta`), each query reading the state `state_read` names.
    The token weighs its current write where `own`, with fp32 output where `wide`, its values read wide where
    a skip reads them too (`skip`, `_read_once`), its intermediates fp32 where `whole`."""
    (key_heads, value_heads, value_width), (batch, length) = heads, tokens
    keys = jax.ShapeDtypeStruct((batch, length, key_heads, key_width), dtype)
    values = jax.ShapeDtypeStruct((batch, length, value_heads, value_width),
                                  at_least_fp32(dtype) if skip else dtype)
    scalars = jax.ShapeDtypeStruct((batch, length, value_heads), jnp.float32)
    g = None if per_key is None else jax.ShapeDtypeStruct(
        (batch, length, value_heads, *((key_width,) if per_key else ())), jnp.float32)
    given, held, documents, entered = (0, 0, 0, False) if slots is None else slots
    memory = (value_heads, key_width, value_width)
    state = jax.ShapeDtypeStruct((batch, *((given,) if slots else ()), *memory), jnp.float32)
    starts = None if segments is None else jax.ShapeDtypeStruct((batch, length), jnp.bool_)
    forks = None if slots is None else jax.ShapeDtypeStruct((batch, documents), jnp.int32)
    # A forked call's documents' entry writes, where it gives them: its forks table's third column and the
    # writes' own operand (`rime_delta.local_rule`'s `entries`).
    entries = jax.ShapeDtypeStruct((batch, documents, *memory), jnp.float32) if entered else None
    weights = jax.ShapeDtypeStruct((value_heads, key_width), jnp.float32) if own else None
    frames = (jax.ShapeDtypeStruct((batch, documents, value_heads, turns, 2), jnp.float32)
              if slots and turns else None)
    operands = RuleOperands(keys, keys, values, g, scalars, state, starts, keys if reads else None, forks,
                            forks, forks, entries, weights, frames)
    return rime_common.launch(
        _delta_launches, *operands, key_width=key_width, held=held, delta=delta, state_read=state_read,
        training=training, leaves=leaves, lane=lane, independent=independent, wide=wide, whole=whole)


def _rime_delta_declined(case: PortCase, sm: str) -> str | None:
    """Why Rime's own planner declines a launch of the call's product at its shard's operands on `sm`
    (`_delta_launch`, as XLA's pass plans them): the forward's, and the backward's where it trains; a turned
    call's queries and keys a value head's each (`_turned_or_plain`)."""
    return _delta_launch(case.dtype, case.key_width, case.heads, case.tokens, case.segments,
                         per_key=case.per_key if case.decayed else None,
                         reads=case.delta and case.erase in ('read', 'untied'),
                         training=case.product == 'training', slots=case.slots, delta=case.delta,
                         turns=case.turns, state_read=case.state_read, own=case.own, wide=case.wide,
                         leaves=case.leaves, lane=case.lane, independent=case.independent,
                         skip=case.skip, whole=case.whole).declined(sm)


RIME_DELTA = rime_kernel(RIME_SUPPORTS, _rime_delta_declined, "chunked delta rule")

GATED_DELTA: Op[PortCase] = Op(
    Choice.GATED_DELTA_RULE,
    (RIME_DELTA, FLA_PORT, TPU_PORT, Kernel('xla', (), generic=True, portable=True)),
    declared={
        ('sm90', ('NVIDIA H100 80GB HBM3', (1, 4096), (32, 32, 128), 128, True, jnp.dtype(jnp.bfloat16),
                  None, False, product)): (FLA_PORT, Refusal(
                      "reference", f"Dew's port follows upstream FLA 0.5.2, whose {product} measured faster "
                      "than Rime's on H100 for (1, 4096) tokens and (32, 32, 128) heads",
                      "reference: upstream FLA 0.5.2 on NVIDIA H100 80GB HBM3", kind="measured"))
        for product in ('forward', 'training')
    })
"""The delta rule's selector: the upstream reference's port on the calls above (Kimi delta attention's
forward and training on an H100, where fla 0.5.2 measured ahead of Rime, its forward 1.16 times, past the
15% a default may trail its reference, its training 1.08; a decay a head's runs on Rime there, at parity or
ahead of fla, measurements.md M-REC-H100-2), otherwise Rime's chunked launches where its planner takes the
call on the target, else the port on any GPU Dew's Triton kernels run on, else the TPU Pallas scan for unrated
scalar-decay calls (Mamba-3 turned calls on TPU, row 7940), else the plain-JAX mainloop (`xla_mainloop`),
the forms derived from the token update."""


def port_case(query, key, value, g, state=None, starts=None, *, max_segments: int | None = None,
              wide: bool = False, product: str = 'forward', delta: bool = True, decayed: bool = True,
              forked: Forked | None = None, readout: bool = True, apart: int = 0, turns: int = 0,
              transition: bool = False, reads=None, erase: str = 'tied',
              chunk_size: int = recurrence.CHUNK_SIZE, varying: bool | None = None,
              state_read: tuple[str, int] = ('after', 1), own: bool = False, skip: bool = False,
              decay_trained: bool = False, whole: bool = False) -> PortCase:
    """The case `GATED_DELTA` reads of a call for `product` ('forward', 'training'), of form `delta` and
    `decayed`, its training taking its decay's gradient where `decay_trained`, its intermediates fp32 where
    `whole`, its heads' shape a launch's shard's (`_shard_specs`) on the target (`generation`'s). Its
    operands its arrays or their shapes (`_shaped`), whose `varying` (the manual axes its values vary over)
    is then given."""
    dtype = jnp.dtype(jnp.result_type(query, key, value))
    # Each value head turns its own keys before the shard map. Select the
    # split on those heads, just as the mapped launch sees them.
    if turns:
        key = jax.ShapeDtypeStruct((*value.shape[:3], key.shape[-1]), key.dtype)
    four = _shard_specs(value.shape, key.shape[2], g.ndim)[0]
    shard_key, shard_value = shard_shapes((key, value), (four, four))
    tpu_widths = (scan_widths(value.shape[-1]), scan_widths(key.shape[-1]))
    tpu_tables = (0 if forked is None or state is None
                  else forked_tables(state.shape[1], forked.held, forked.entry, product))
    tpu_rotations = forked_rotations(forked, turns)
    tpu_geom = ssd_kernel_runs(chunk_size, *tpu_widths, 'tpu', dtype=at_least_fp32(dtype),
                               tables=tpu_tables, rotations=tpu_rotations)
    varying = bool(jax.typeof(value).mat.varying) if varying is None else varying
    segments = _documents_bound(starts, forked, max_segments, value.shape[1])
    return PortCase(varying=varying, dtype=dtype, key_width=key.shape[-1],
                    heads=(shard_key.shape[-2], *shard_value.shape[-2:]), product=product, delta=delta,
                    decayed=decayed, per_key=g.ndim == 4, forked=forked is not None, readout=readout,
                    apart=apart, turns=turns, transition=transition, reads=reads is not None,
                    tpu_device=generation.backend() == 'tpu', tpu_geometry=tpu_geom, chunk_size=chunk_size,
                    tokens=tuple(shard_value.shape[:2]), segments=segments, wide=wide, erase=erase,
                    slots=_slots_entered(forked, state), state_read=state_read, own=own, skip=skip,
                    decay_trained=decay_trained, whole=whole,
                    leaves=forked is not None and forked.leaves, lane=0 if forked is None else forked.lane,
                    independent=forked is not None and forked.independent)


def _documents_bound(starts, forked: Forked | None, max_segments: int | None, length: int) -> int | None:
    """A packed call's documents' bound, its chunk table's (`chunked.dense_table`, `PortCase.segments`):
    `max_segments`, or its `length` tokens; None unpacked, and for a forked call, whose chunks are laid from
    its documents' firsts (`rime_delta.document_tables`)."""
    if starts is None or forked is not None:
        return None
    return length if max_segments is None else max_segments


def _slots_entered(forked: Forked | None, state) -> tuple[int, int, int, bool] | None:
    """A forked call's table of memories where each document enters one slot of it (`PortCase.slots`): its
    given memories, the held its documents leave, its documents and whether each adds its entry write
    (`Forked.entry`), which Rime's planner plans as the walks take it; None unforked, or where a document
    enters more (an added slot)."""
    if forked is None or state is None or forked.adds is not None:
        return None
    return state.shape[1], forked.held, forked.loads.shape[1], forked.entry is not None


def _portable(hooks: recurrence.Hooks, chunk_size: int, query, key, value, g, beta, state, starts, firsts,
              skip, forked, *, scale: float, dtype, own, correction=None, across=None, erase_left=None,
              readout_stride: int = 1):
    """The derived walk reads whole rank groups and substeps. Oja swaps the memory axes."""
    del firsts, skip
    group = hooks.group
    width = value.shape[-1] if hooks.erase == 'values' else key.shape[-1]
    size = held_chunk(chunk_size, width) if hooks.delta else chunk_size
    whole = math.lcm(group, readout_stride)
    tiles = Tiles(max(whole, size // whole * whole))
    if correction is not None and correction.shape[2] != value.shape[2]:
        correction = jnp.repeat(correction, value.shape[2] // correction.shape[2], axis=2)
    if hooks.erase == 'values':
        # Oja's rule: on the transposed memory the delta rule of keys `v`, values `k` and a decay along its
        # keys, read along its values (`Transition.values_read`), each key head's over its value heads.
        dtype, work, query, key = grouped(query, key, value, dtype)
        if forked is not None and forked.entry is not None:
            # A document's entry write `w sum_r k_r v_r^T` on the transposed memory, `w sum_r v_r k_r^T`.
            entry_key, entry_value, weight = forked.entry
            entry_key = jnp.repeat(entry_key.astype(work), value.shape[2] // entry_key.shape[3], axis=3)
            forked = dataclasses.replace(forked, entry=(entry_value, entry_key, weight))
        out, final = xla_mainloop(tiles, query, value, key, g, beta,
                                  None if state is None else jnp.swapaxes(state, -1, -2), starts,
                                  scale=scale, delta=True, dtype=dtype, forked=forked, values_read=True,
                                  readout_stride=readout_stride)
        return out, jnp.swapaxes(final, -1, -2)
    return xla_mainloop(tiles, query, key, value, g, beta, state, starts, scale=scale,
                        delta=hooks.delta, dtype=dtype, forked=forked,
                        reads=hooks.reads, own=own, group=group, correction=correction, erase_left=erase_left,
                        across=across, readout_stride=readout_stride)


def _read_once(value, work) -> tuple[jax.Array, jax.Array]:
    """`value` read once in the working precision `work` and in its own dtype from that one read: where a
    call reads its values twice, its recurrence's kernel and the skip's `D v` (`recurrence.skipped`), their
    gradients sum in `work` and round to the values' dtype once (Rime's rule taking the wide read, its own
    gradient unrounded to it, `rime_delta.rule`). Each widening a 16-bit value apart, the two rounded apart
    and added in it loses the values' gradient the token recurrence's precision, its forward bitwise the same
    either way (row 5447)."""
    wide = value.astype(work)
    return wide, wide.astype(value.dtype)


def _portable_training(kernel_of: Callable[..., str]) -> bool:
    """Whether a call's training product is the portable math, asked at the call: not where a kernel the call
    names refuses it, which refuses where a gradient selects it again (`_per_product`'s `training`). Asked
    apart from the run's routes (`generation.routes`' `alone`): a forward alone dispatches no training kernel,
    which a gradient's own selection reports."""
    try:
        with generation.routes(alone=True):
            return kernel_of('training') == 'xla'
    except KernelRefused:
        return False


class Deferred(NamedTuple):
    """A call's reverse-mode kernel by whether it takes the gradient of the decay at operand `decay`
    (`_per_product`): `training(trained)` the kernel its selector gives, or the refusal a kernel the run
    names gives it (`selection.select_held`), held for its reverse mode alone to raise, its forward on the
    named kernel and its forward-mode tangent the portable math's (row 21380)."""

    decay: int
    training: Callable[[bool], str | KernelRefused]


def _per_product(op: Op, kernel_of: Callable[..., str], run, *operands, parameters: tuple[int, ...],
                 deferred: Deferred | None = None):
    """`run(kernel, *operands)` on the kernel `op`'s selector gives each product (`kernel_of('forward')`,
    `kernel_of('training')`), bound as a launch of the portable math (`run('xla', ...)`,
    `derivatives.bind`): the forward's kernel where no derivative is taken, the training kernel's
    forward and its own pullback in reverse mode, and the portable tangent, in the kernels' dtypes, in
    forward mode however a jit, a scan or a remat staged the call, where a kernel's custom VJP gives none
    (row 2395). The training kernel's forward runs as it is (not `nested`), so the residuals its port names
    (`dew.nn.residuals.DELTA_RESIDUALS`) are a remat policy's to keep. The products differ where a kernel
    trains no such call (the TPU's scan takes a forward alone), and a trace cannot tell them apart before
    its gradient is asked. A training kernel that refused the call refuses where a gradient is traced, not a
    forward alone. Where both products are the portable math's (a CPU's, or a device no
    kernel takes), the call is the portable math itself, whose own derivatives hold every order: traced
    through the products' split it traced the portable math three times over, half of a gated delta net
    layer's training step's trace on a CPU (row 3142). The operands at `parameters` are the call's
    parameters (a skip's `D`, a rate, A), whose gradients reverse mode forms with the others' cotangents
    (`derivatives.with_gradients_formed_at`). With `deferred`, reverse mode's kernel is chosen by whether its
    decay's gradient is live (`Deferred`), and a named kernel that refuses that training runs the forward
    still, its refusal raised where the pullback runs, never in a forward or its tangent."""
    forward = kernel_of('forward')
    if forward == 'xla' and _portable_training(kernel_of):
        # The op's portable arm, as XLA writes it where the call or the run names it (`portable`).
        return portable(op, run, forward, *operands)
    # Operands varied alike: a varying cast's transpose sums a replicated operand's cotangent over the map.
    leaves, structure = jax.tree.flatten(operands)
    operands = jax.tree.unflatten(structure, varied_alike(leaves))

    # The decay's leaf among the operands' (`opened`'s `live`), whose gradient taken or not picks the kernel.
    decay_leaf = (None if deferred is None or operands[deferred.decay] is None
                  else len(jax.tree.leaves(operands[:deferred.decay])))

    def training(live) -> str | KernelRefused:
        # Selected as a derivative's forward runs it, so a trace none reaches (a prefill, a generation)
        # selects no training launch. The call's numbers and named kernel are its own (`kernel_of`'s, read at
        # the call): a remat's pullback runs here under its caller's precision and choices. A kernel the call
        # names that refuses it refuses where a gradient is traced, not in a forward alone.
        if deferred is None:
            return kernel_of('training')
        return deferred.training(decay_leaf is not None and decay_leaf in live)

    primal = functools.partial(run, forward)

    # The routes return the same typed output and state, so differentiating the portable walk
    # needs no extra trace of the launch to recover its result types.
    walked_portably = functools.partial(run, 'xla')

    def opened(*operands, live):
        # Reverse mode over the leaves a derivative perturbs alone (`live`), their cotangents placed back.
        moving, fill = holes(operands, [index in live for index in range(len(jax.tree.leaves(operands)))])
        kernel = training(live)
        if isinstance(kernel, KernelRefused):
            # The named kernel's forward, whose tangent forward mode takes from the portable math; reverse
            # mode alone, the training the kernel refuses, raises its refusal.
            def refusing(cotangent):
                raise kernel
            return primal(*operands), jax.tree_util.Partial(refusing)
        return jax.vjp(lambda *values: run(kernel, *fill(values)), *moving)

    def pulled(pullback, operands, cotangent, live):
        moved, structure = iter(pullback(cotangent)), jax.tree.structure(operands)
        leaves = [next(moved) if index in live else None for index in range(structure.num_leaves)]
        formed = with_gradients_formed_at(tuple(jax.tree.unflatten(structure, leaves)), parameters)
        return tuple(jax.tree.leaves(formed))

    chunked = bind(Statement("test_the_chunked_op_holds_every_order", meaning=walked_portably),
                   Realization(primal, launch=True, forward=opened, pulled=pulled, primal=primal,
                               nested=False, live_forward=True))
    return chunked(*operands)


def entering_memory(rule, query, key, value, g, beta, starts, *, axis: str, chunk_size: int,
                    substeps: int = 1):
    """The memory this shard of a sequence the mesh axis `axis` splits enters its slice with, `[B, Hv, Dk,
    Dv]` in at least fp32, inside a `shard_map` that holds `axis` manual: fla's context-parallel
    summary-then-states (fla/ops/cp/chunk_delta_h.py, fla-core 0.5.2). A delta rule's slice is affine in
    the memory it enters, `S = F S_0 + Z` (each token's transition on the left, `recurrence.update`), so
    each shard's summary is its slice's affine map: `Z` the write its last document leaves from zero,
    `rule`'s final memory over its slice from zero in the layer's own operands (at the pass's own distance
    from float64), and `F` its transfer (`transferred`), zero where that document starts inside the slice.
    The summaries are each shard's span (`recurrence_algebra.Span`), whose exclusive prefix over `axis`
    (`recurrence_algebra.entering`) from zero on the first shard is the memory each enters,
    `E_r = F_{r-1} E_{r-1} + Z_{r-1}` (a split sequence enters from none: a cached decode runs whole,
    `linear.sequence_split`); a slice that starts a document (its first token's
    `starts`) enters from zero. `rule(query, key, value, g, beta, state, *, starts)` returns `(output, final
    memory)`; `chunk_size` its chunk, the transfer's too: not `rule`'s final memory from `[0 | I]` with
    values `[v | 0]`, which in fp32 operands costs several passes and in the layer's bf16 rounds its identity
    block's products to bf16. A token's `substeps` updates (`Hooks.substeps`, `key`, `value` and `beta`
    theirs in turn) transfer the memory in the steps the chunked op lays them in (`_substeps_laid`)."""
    batch, _, heads, columns = value.shape
    width = key.shape[-1]
    wide = at_least_fp32(value.dtype)
    shards = jax.lax.axis_size(axis)
    shard = jax.lax.axis_index(axis)
    begins = (jnp.zeros((batch,), bool) if starts is None else jnp.asarray(starts[:, 0], bool)) & (shard > 0)
    zero = rows_like(jnp.zeros((batch, heads, width, columns), wide), value)
    _, write = rule(query, key, value, g, beta, zero, starts=starts)
    if shards == 2:
        # Two shards from zero: E_0 = 0 and E_1 = F_0 @ 0 + Z_0 = Z_0 (no transfer F).
        memory = jax.lax.ppermute(write.astype(wide), axis, [(0, 1)])
        return jnp.where(begins[:, None, None, None], 0.0, memory)
    if substeps > 1:
        query, g, starts, _, _ = _substeps_laid(substeps, query, g, starts, None, None)
    span = algebra.Span(transferred(query, key, value, g, beta, starts, chunk_size=chunk_size),
                        write.astype(wide))
    memory = algebra.entering(span, axis, None)
    return jnp.where(begins[:, None, None, None], 0.0, memory)


def transferred(query, key, value, g, beta, starts=None, *,
                chunk_size: int = recurrence.CHUNK_SIZE) -> jax.Array:
    """The delta rule's transfer over a slice of its tokens, `[B, Hv, Dk, Dk]` in at least fp32: the linear
    map `F` the slice's tokens apply to the memory entering it (`S_out = F S_in + Z`), zero where a document
    starts in it (`starts`), walked from the identity over zero queries and values by the derived chunk forms
    (`walk_once`, applying each chunk's factored carry to `F` directly in fp32 rather than forming a dense
    transition matrix and multiplying `T F`, row 12350), in the delta rule's chunks at the keys' width
    (`held_chunk`, the portable math's). A slice of no tokens transfers the memory as it is (the identity)."""
    _, work, _, key = grouped(query, key, value, None)
    rows, length, heads, width = key.shape
    identity = varying_like(
        rows_like(jnp.broadcast_to(jnp.eye(width, dtype=work), (rows, heads, width, width)), value),
        key, g, beta, starts)
    if length == 0:
        return identity
    chunk_size = held_chunk(chunk_size, width)
    unread = jnp.zeros_like(key, dtype=work)
    operands = chunk_operands({"q": unread, "k": key, "v": unread, "g": g, "beta": beta}, starts, chunk_size,
                              work)
    transition = Transition.of(operands, delta=True, scale=1.0)
    _, transfer = walk_once(transition, recomputed_memory(), setting.context())(operands, identity)
    return transfer


def _layer_case(query, key, value, g, *, groups: int | None = None) -> PortCase:
    """The delta rule's forward as the layer runs it. Given `groups`, the operands
    are a server's pieces `[A, W, ...]` in lanes (`dew.nn.lanes`), and the call the one that walks them: a
    group's in its one row, as many documents as lanes, each entering a memory of a table and leaving its own
    (`Chunk.leaves`)."""
    varying = not isinstance(value, jax.ShapeDtypeStruct) and bool(jax.typeof(value).mat.varying)
    if groups is None:
        return port_case(query, key, value, g, varying=varying)
    count, width = value.shape[0] // groups, value.shape[1]
    operands = (jax.ShapeDtypeStruct((groups, count * width, *x.shape[2:]), x.dtype)
                for x in (query, key, value, g))
    memories = (groups, count, value.shape[2], key.shape[-1], value.shape[-1])
    state = jax.ShapeDtypeStruct(memories, at_least_fp32(value.dtype))
    slots = jax.ShapeDtypeStruct((groups, count), jnp.int32)
    forked = jax.eval_shape(
        lambda s: Forked(s, s, s, None, count, leaves=True, lane=width, independent=True), slots)
    return port_case(*operands, state=state, forked=forked, varying=varying)


def kernel_routed(query, key, value, g, *, groups: int | None = None) -> bool:
    """Whether the delta rule's selector gives a layer's call over these operands a kernel (`_layer_case`),
    unreported: the call reports its own. What a layer rounds its operands for, the projections' dtype for a
    kernel, as fla's layer hands them over, the wide one for the portable math."""
    return selected(GATED_DELTA, _layer_case(query, key, value, g, groups=groups)).name != 'xla'


def lanes_walked(dtype: jnp.dtype, keys: tuple[int, int], values: tuple[int, int], *, per_key: bool) -> bool:
    """Whether the kernel that runs a server's pieces a row each, for a layer computing in `dtype`, of `keys`
    and `values` (their heads and a head's width) under a decay a key dimension (`per_key`) or a head, runs
    them in lanes too: Rime's launches and the portable math do, and a kernel the caller names or the run's
    forms select that does not (`LEAVES`, `PORT_FORKED`) keeps each piece a row of its own."""
    pieces = (2, recurrence.CHUNK_SIZE)
    query, value = (jax.ShapeDtypeStruct((*pieces, *heads), dtype) for heads in (keys, values))
    decay = jax.ShapeDtypeStruct((*pieces, *(keys if per_key else values[:1])), at_least_fp32(dtype))
    apart, laned = (_layer_case(query, query, value, decay, groups=groups) for groups in (None, 1))
    return selected(GATED_DELTA, apart).refused(laned) is None


def fla_rule(query, key, value, g, beta, state=None, *, starts=None, max_segments: int | None = None,
             scale: float | None = None, wide: bool = False, firsts=None, decay_bound: float | None = None):
    """The port's chunked rule for any call the portable math takes:
    `[B, S, Hk, Dk]` queries and keys, `[B, S, Hv, Dv]` values, the log decay
    `g` `[B, S, Hv]` per head (`fla_gdn.chunk_gated_delta_rule`) or `[B, S,
    Hv, Dk]` per key dimension (Kimi's delta attention, `fla_kda.chunk_kda`),
    `beta` `[B, S, Hv]`, the memory `[B, Hv, Dk, Dv]` or None, and packed
    documents' first tokens `starts` `[B, S]`, at most `max_segments` a row
    (the row length where None), the queries scaled by `scale` in the
    kernels (`Dk^-1/2` where None), the output in the operands' common dtype,
    or fp32 where `wide`, for an epilogue to read it unrounded. Each document
    runs as a sequence of its own (fla's varlen `cu_seqlens`), its chunks
    from its first token and its memory from zero, as it would alone; the
    row's first takes `state`, unless its first token begins a document of
    its own. The kernels' grids are sized by that bound, a chunk more for
    each document and the row's padding; the memories they keep are not
    (`chunked_launch.Sequences`). `decay_bound`, a decay a key dimension's
    least log decay a token its layer proves (`recurrence.Hooks.decay_bound`),
    sets the port's prefix words and clamp (`fla_gdn.prefix_limbs`).

    A known defect (ledger row 1328, its reproduction): fla's arithmetic,
    which the port is, holds the recurrence less exactly than the portable
    math, check 1 against the token-by-token reference, under saturated
    write gates, aligned keys under a decay a key dimension, documents
    resetting on chunk edges and every token at the decay's bound. Its error
    grows with the chunk's length, its prefix difference `exp2(gc_s - gc_t)`
    one fp32 word's where the port's rule takes one for the call
    (`fla_gdn.prefix_limbs`: its fast forms' numbers, `fast_rounding`, or a
    layer's `decay_bound` holding a chunk's prefix), as fla's, a decay a key
    dimension no bound holds clamped where it decays to zero
    (`fla_gdn.clamps`); else the separated prefix's.

    The operands go to their common dtype, beta with them, as fla's layer
    holds them. On a mesh the rule runs per shard (`manual_map`): rows where
    the rules split them, and value heads with the key heads they read where
    the head split divides the key heads, the time axis whole; a split that
    does not divide them keeps the heads whole, so no key's gradient is
    summed across shards after rounding. Each shard's call is shaped to the
    kernels' blocks (`_blocked_rule`) and cut back. Off a GPU its kernels
    interpret, as the CPU suite runs them.
    """
    if state is not None and state.ndim == 5:
        # A forked call's table (`Chunk.loads`) handed here, refused as the selector refuses the call.
        raise KernelRefused(GATED_DELTA.choice, 'fla', PORT_FORKED)
    dtype = jnp.result_type(query, key, value)
    query, key, value, beta = (x.astype(dtype) for x in (query, key, value, beta))
    g = g.astype(jnp.float32)
    B, _, Hv, Dv = value.shape
    state = (varying_like(jnp.zeros((B, Hv, key.shape[-1], Dv), jnp.float32), query, key, value, g, beta)
             if state is None else state.astype(jnp.float32))
    segments = None if starts is None else query.shape[1] if max_segments is None else max_segments
    starts = jnp.zeros(query.shape[:2], bool) if starts is None else jnp.asarray(starts, bool)
    four, three, memory, decays, resets = _shard_specs(value.shape, key.shape[2], g.ndim)
    if segments is not None:
        # The kernels start each row from its memory; a first token that begins a document drops it.
        state = jnp.where(starts[:, 0, None, None, None], 0.0, state)
    operands = (query, key, value, g, beta, state, starts, *(() if firsts is None else (firsts,)))
    specs = (four, four, four, decays, three, memory, resets, resets)
    return manual_map(functools.partial(_blocked_rule, segments=segments, scale=scale, wide=wide,
                                        decay_bound=decay_bound),
                      specs[:len(operands)], (four, memory))(*operands)


def _ported_rule(kernel: str, query, key, value, g, beta, state, starts, firsts, *, decayed: bool,
                 max_segments, scale, wide: bool, decay_bound, erase: tuple, forked: Forked | None = None,
                 delta: bool = True, state_read: tuple[str, int] = ('after', 1), own=None, launched=None,
                 whole: bool = False):
    """The delta rule on `kernel`, fla's port (`fla_rule`) or Rime's chunked launches (`rime_rule`, its decay
    none where the call `decayed` nothing), for a call the port's rule takes, its output fp32 where its caller
    reads it `wide`. A read or an untied erase's laid reader `c`
    (`erase`, `_erases_laid`'s) corrects its keys' writes along reads `-c` of their own, which fla's port
    reads none of (`FLA_PORT`); a forked call's documents (`forked`) each enter their slot of `state`'s table
    of memories on Rime's (`PortCase.slots`), the linear rule (`delta` false) writes its values at their gate
    there, each query reads the state `state_read` names (`_read_state`) and Rime's output launch weighs each
    token's own write by `own` `[Hv, Dk]` where given (none on fla's port, `_own_written` after it), in the
    dtype `launched`, its intermediates fp32 where `whole` (`rime_rule`'s)."""
    erase_left, correction = erase
    if kernel == 'fla':
        assert own is None, "fla's port weighs no token's own write; its caller adds it (`_own_written`)"
        return fla_rule(query, key, value, g, beta, state, starts=starts, max_segments=max_segments,
                        scale=scale, wide=wide, firsts=firsts, decay_bound=decay_bound)
    reads = None if correction is None or erase_left is not None else -correction
    return rime_rule(query, key, value, g if decayed else None, beta, state, starts=starts, scale=scale,
                     reads=reads, forked=forked, delta=delta, state_read=state_read, own=own, wide=wide,
                     dtype=launched, whole=whole)


def rime_rule(query, key, value, g, beta, state=None, *, starts=None, scale: float | None = None, reads=None,
              forked: Forked | None = None, delta: bool = True, state_read: tuple[str, int] = ('after', 1),
              own=None, wide: bool = False, dtype=None, whole: bool = False):
    """Rime's chunked delta rule (`rime_delta.local_rule`) for a call the port's rule takes (`fla_rule`'s
    operands; `g` None where the rule decays nothing; `reads` `[B, T, Hk, Dk]` the reads its keys' writes
    correct along, an erase along a read's, None where they read the keys), on each shard (`manual_map`): rows
    where the rules split them, value heads with the key heads they read, the time axis whole
    (`_shard_specs`). Each packed document runs as a sequence of its own on its row's own chunks
    (`chunked.dense_table`), however many a row holds, the row's first taking `state` unless its first
    token begins a document of its own; a forked call's (`forked`, its documents' slots a row's) each from its
    slot of `state`'s given memories `[B, S', Hv, Dk, Dv]` or of those its documents leave, plus its entry
    write where it gives them (`Forked.entry`, `_entry_writes`), its chunks laid from its documents' firsts
    whether it gives starts or its firsts alone (`rime_delta.document_tables`), the final memory the ones they
    leave where it returns those (`Forked.leaves`); the linear rule's where not `delta`; each query reading
    the state `state_read` names. Where given, `own` weighs its current write. The output is fp32 where
    its caller reads it `wide`. The launches take `dtype`, the call's operands' common one (theirs where
    None): its queries and keys cast to it and its values where narrower; values its caller reads wider for
    a skip's sum (`_read_once`) stay so, their gradient returned at their width (`rime_delta.rule`); its
    states, scores and their adjoints fp32 where `whole` (`whole_intermediates`)."""
    dtype = jnp.dtype(jnp.result_type(query, key, value) if dtype is None else dtype)
    query, key = query.astype(dtype), key.astype(dtype)
    value = value.astype(jnp.promote_types(value.dtype, dtype))
    scale = key.shape[-1] ** -0.5 if scale is None else scale
    firsts, loads, stores = (None,) * 3 if forked is None else (forked.firsts, forked.loads, forked.stores)
    entries = None if forked is None or forked.entry is None else _entry_writes(forked.entry, value.shape[2])
    turns = (None if forked is None or forked.turning is None
             else jnp.stack(forked.turning, axis=-1).astype(jnp.float32))
    starts = None if starts is None or forked is not None else jnp.asarray(starts, bool)
    reads = None if reads is None else reads.astype(dtype)
    operands = RuleOperands(query, key, value, g, beta, state, starts, reads, firsts, loads, stores, entries,
                            own, turns)
    local = functools.partial(
        rime_delta.local_rule, scale=scale, delta=delta, readout=state_read, wide=wide, whole=whole,
        **({} if forked is None else {'held': forked.held, 'leaves': forked.leaves,
                                     'lane': forked.lane, 'independent': forked.independent}))
    return operands.mapped(local, forked=forked is not None, leaves=forked is not None and forked.leaves)


class RuleOperands(NamedTuple):
    """A chunked rule's launch operands in `rime_delta.local_rule`'s order, each None where a call gives none:
    the one record of them its admission prices as a shard's shapes (`_delta_launch`) and its execution maps
    over its shards (`rime_rule`), each operand's placement its own (`specs`)."""

    query: jax.Array | jax.ShapeDtypeStruct
    key: jax.Array | jax.ShapeDtypeStruct
    value: jax.Array | jax.ShapeDtypeStruct
    g: jax.Array | jax.ShapeDtypeStruct | None
    beta: jax.Array | jax.ShapeDtypeStruct
    state: jax.Array | jax.ShapeDtypeStruct | None
    starts: jax.Array | jax.ShapeDtypeStruct | None
    reads: jax.Array | jax.ShapeDtypeStruct | None
    firsts: jax.Array | jax.ShapeDtypeStruct | None
    loads: jax.Array | jax.ShapeDtypeStruct | None
    stores: jax.Array | jax.ShapeDtypeStruct | None
    entries: jax.Array | jax.ShapeDtypeStruct | None
    own: jax.Array | jax.ShapeDtypeStruct | None
    turns: jax.Array | jax.ShapeDtypeStruct | None

    def placements(self, *, forked: bool) -> tuple[tuple[P, ...], P]:
        """Each operand's placement on a shard's map (`_shard_specs`), and its memory's: a forked call's table
        of memories its slots beside its rows, as its documents' entry writes and turns; its documents' slots
        a row's; its own write's weights a value head's."""
        four, three, memory, decays, resets = _shard_specs(self.value.shape, self.key.shape[2],
                                                           3 if self.g is None else self.g.ndim)
        table = P(memory[0], None, *memory[1:]) if forked else memory
        documents, weights = P(memory[0], None), P(memory[1], None)
        return (four, four, four, decays, three, table, resets, four, documents, documents, documents, table,
                weights, table), memory

    def mapped(self, local: Callable, *, forked: bool, leaves: bool):
        """`local(*self)` on each shard (`manual_map`, `placements`), an absent operand handed it as None
        (`_without`): its output and its final memory, placed as its values and its memory (its table of
        them where its forked documents leave theirs, `leaves`)."""
        specs, memory = self.placements(forked=forked)
        present = [at for at, x in enumerate(self) if x is not None]
        absent = tuple(at for at, x in enumerate(self) if x is None)
        return manual_map(functools.partial(_without, local, absent), tuple(specs[at] for at in present),
                          (specs[0], specs[5] if leaves else memory))(*(self[at] for at in present))


def _entry_writes(entry: tuple, heads: int) -> jax.Array:
    """A forked call's documents' entry writes `[B, D, Hv, Dk, Dv]` fp32 (`Forked.entry`'s `(key [B, D, R,
    Hk, Dk], value [B, D, R, Hv, Dv], weight [B, D, Hv])`, each value head's keys its key head's): `weight
    sum_r key_r value_r^T` (`forked_documents.entry_write`), each added to the memory its document enters."""
    key, value, weight = entry
    key = jnp.repeat(key, heads // key.shape[3], axis=3)
    return entry_write(jnp.moveaxis(key, 2, 3), jnp.moveaxis(value, 2, 3), weight[..., None, None])


def _without(function, absent: tuple[int, ...], *operands):
    """`function` of `operands` with None at each of `absent`, ascending: a shard map's operands of
    nothing."""
    operands = list(operands)
    for at in absent:
        operands.insert(at, None)
    return function(*operands)


def _shard_specs(shape: tuple[int, ...], key_heads: int, decay_ndim: int) -> tuple:
    """A delta rule's per-shard placement (`manual_map`) over values of `shape` reading `key_heads`: the
    `[B, T, H, D]` operands', the write gate's `[B, T, H]`, the memory's `[B, H, Dk, Dv]`, the decay's (a
    head's or a key dimension's), and the documents' starts' `[B, T]`: rows where the rules split them, and
    value heads with the key heads they read where the head split divides the key heads (`grouped_heads`),
    the time axis whole."""
    rows, heads = grouped_heads(shape, key_heads)
    four = P(rows, None, heads, None)
    decay = P(heads) if decay_ndim == 1 else P(*four[:decay_ndim])
    return four, P(rows, None, heads), P(rows, heads, None, None), decay, P(rows, None)


def _tpu_unrated_launch(query, key, value, g, beta, state, starts, firsts, skip, forked, **options):
    del firsts, skip
    return unrated_tpu_scan(query, key, value, g, beta, state, starts, forked, **options)


def _turned_or_plain(launch, query, key, value, g, beta, state, skip, turn, *, starts, firsts, forked,
                     scale: float, group: int):
    """All three walks see the same document frames. The turn derivative must receive the
    table, entries and rotations as separate operands so no tracer escapes into its closure.
    """
    if turn is None:
        return launch(query, key, value, g, beta, state, starts, firsts, skip, forked)
    def framed(context, q, k, v, decay, write, memory, skip, entry, turning):
        starts, firsts, table = context
        if table is not None:
            table = dataclasses.replace(table, entry=entry, turning=turning)
        return launch(q, k, v, decay, write, memory, starts, firsts, skip, table)

    entry = None if forked is None else forked.entry
    query, key, entry = _value_headed(query, key, value, entry)
    table = None if forked is None else dataclasses.replace(forked, entry=None, turning=None)
    return turned.call(framed, query, key, value, g, beta, state, skip, turn, starts, scale=scale,
                       group=group, documents=_turned_documents(forked), entry=entry,
                       held=0 if forked is None else forked.held, context=(starts, firsts, table))


def _turned_documents(forked: Forked | None):
    """`turned.call`'s `documents` tuple for `forked`, including `adds` where the call adds a second slot."""
    if forked is None:
        return None
    if forked.adds is None:
        return (forked.firsts, forked.loads, forked.stores)
    return (forked.firsts, forked.loads, forked.stores, forked.adds)


def _value_headed(query, key, value, entry) -> tuple:
    """A turned call's queries, keys and entry keys a value head's each (its turns', `_turned_or_plain`)."""
    heads = value.shape[2]
    query, key = (jnp.repeat(t, heads // t.shape[2], axis=2) for t in (query, key))
    if entry is not None:
        entry = (jnp.repeat(entry[0], heads // entry[0].shape[3], axis=3), *entry[1:])
    return query, key, entry


def _blocked_rule(query, key, value, g, beta, state, starts, firsts=None, *, segments: int | None,
                  scale: float | None = None, wide: bool = False, decay_bound: float | None = None):
    """The port's rule on one shard, shaped to its kernels' blocks: values
    wider than the port's widest split into more value heads of their key
    head, each key head's value heads as many as it serves (dqkwg's block
    holds them, loaded a head at a time, so no count need be a power of
    two); keys and values padded with zero columns to 64, 128 or 256,
    widths every block of the kernels' configs divides, a decay per key
    dimension with them. None of them changes a real output or gradient:
    every padded product is an exact zero. The outputs are cut back. Where
    `segments` bounds a row's packed documents, each begun at `starts`, each
    is a sequence of its own (fla's varlen `cu_seqlens`). The decay's shape picks
    the port: per head fla's gated delta rule, per key dimension its Kimi
    delta attention. It keeps its memory for the backward
    but where the block's remat rung recomputes it (`RECOMPUTED`)."""
    from . import fla_gdn, fla_kda

    B, S, _, Dk = key.shape
    Hv, Dv = value.shape[2:]
    scale = Dk ** -0.5 if scale is None else scale
    split = -(-Dv // recurrence.PORT_WIDEST)
    width = -(-Dv // split)
    if split > 1:
        value = zero_padded(value, 3, split * width).reshape(B, S, Hv * split, width)
        g, beta = (jnp.repeat(x, split, axis=2) for x in (g, beta))
        state = jnp.moveaxis(zero_padded(state, 3, split * width).reshape(B, Hv, Dk, split, width),
                             3, 2).reshape(B, Hv * split, Dk, width)
    blocks = (max(64, 1 << (Dk - 1).bit_length()), max(64, 1 << (value.shape[3] - 1).bit_length()))
    query, key = (zero_padded(x, 3, blocks[0]) for x in (query, key))
    per_key = g.ndim == 4
    if fla_gdn.clamps(g, query.dtype, recurrence.CHUNK_SIZE, decay_bound):
        # A decay a key dimension whose prefix is one fp32 word (`fla_gdn.prefix_limbs`) and no bound holds,
        # clamped where every pair across its token decays to zero, so a steep token's prefix keeps the mild
        # decays after it.
        g = fla_gdn.clamped(g)
    g = zero_padded(g, 3, blocks[0]) if per_key else g
    value = zero_padded(value, 3, blocks[1])
    state = zero_padded(zero_padded(state, 2, blocks[0]), 3, blocks[1])
    # A row's padding after its documents runs as one more sequence of its own.
    spans = None if segments is None else cu_seqlens(starts, B * (segments + 1), firsts)
    port = fla_kda.chunk_kda if per_key else fla_gdn.chunk_gated_delta_rule
    out, final = port(query, key, value, g, beta, state, spans, scale, recurrence.CHUNK_SIZE,
                      not cuda_at_least(8, 0), not recomputed_memory(), wide, decay_bound)
    out = out[..., :width].reshape(B, S, Hv, split * width)[..., :Dv]
    final = final[:, :, :Dk, :width]
    final = jnp.moveaxis(final.reshape(B, Hv, split, Dk, width), 2, 3).reshape(B, Hv, Dk, split * width)
    return out, final[..., :Dv]


def recurrent_delta_rule(query, key, value, g, beta, state=None, *, starts=None):
    """One token at a time, the decode path, in at least fp32 as a lax.scan over
    the time axis so the state rides the scan the way it rides the decode cache,
    returned as the chunked rule returns them (`xla_mainloop`).

    `g` is the log decay per key dimension, `[B, S, H, Dk]`, which is
    `recurrent_kimi_delta_attention` (modeling_glm5_next.py:428-478). The
    gated delta rule decays per head, one decay over every key dimension.
    A token `starts` `[B, S]` marks begins a packed document from a zero memory. Each token is the decode
    step's update (`recurrence.update`), the scan only its orchestration.
    """
    dtype = jnp.result_type(query, key, value)
    work = at_least_fp32(dtype)
    query, key, value, g, beta = (
        x.astype(work) for x in (query, key, value, g, beta))
    query = query * (key.shape[-1] ** -0.5)

    def one_token(s, step):
        s = jnp.where(step['start'][:, None, None, None], 0.0, s)
        out, s = recurrence.update(s, step['q'], step['k'], step['v'], accurate_exp(step['g']),
                                   step['beta'][..., None], delta=True)
        return s, out
    # The scan stacks along the first axis, so the operands go time-major.
    if state is None:
        state = jnp.zeros((query.shape[0], query.shape[-2], key.shape[-1],
                           value.shape[-1]), work)
    starts = jnp.zeros(query.shape[:2], bool) if starts is None else jnp.asarray(starts, bool)
    state, out = jax.lax.scan(
        one_token, state.astype(work),
        {name: jnp.moveaxis(x, 1, 0) for name, x in
         (('q', query), ('k', key), ('v', value), ('g', g), ('beta', beta), ('start', starts))})
    return jnp.moveaxis(out, 0, 1).astype(dtype), state


def _rated_scan(hooks: recurrence.Hooks, query, key, value, g, beta, given: dict, state, starts, firsts,
                chunk_size: int, work, dtype, *, max_segments: int | None = None,
                forked: Forked | None = None, normed: norms.OutputNorm | None = None):
    """`chunk` without the delta rule over a rated decay (Mamba2's SSD: `x` the values, `B` the keys,
    `C` the queries, `dt` the write gate and `A` the rate) on the kernel the scan's selector gives each
    product (`SCAN`, `scan_kernel`): Rime's linear rule, the skip added after; a TPU's Pallas scan where its
    tiling covers the geometry, which adds the skip itself and takes the rated decay's declared domain, a
    contraction (`recurrence.Hooks`), and head and state widths padded with zero columns to powers of two
    (`scan_widths`), which change no real output or gradient, the outputs cut back; or the portable math, the
    skip added after. `g` is the log decay the rate and the write gate `beta` form (`recurrence.log_gates`).
    Returns the output in the operands' dtype where the caller reads it there, else in `work` (unrounded where
    it asks it wide, Mamba-2's mixer for the earlier shards' state it adds), and the memory `[B, Hv, Dk, Dv]`;
    a forked call (`forked`, `Chunk.loads`) walks its documents in place, each taking its memory up at its
    first token (`ssd.tpu_documents`), their table's given memories `state` `[B, S', Hv, Dk, Dv]`. With
    `normed` (`hooks.output`), the output leaves through its gated norm in `dtype` (`_normed`)."""
    rate = given['rate'].astype(work)
    skip = given['skip'].astype(work) if hooks.skip else jnp.zeros(rate.shape, work)
    # The output in the operands' dtype where asked and no epilogue reads it wider, else wide.
    operand = jnp.dtype(jnp.result_type(query, key, value))
    narrow = jnp.dtype(dtype) == operand and (hooks.output is None or jnp.dtype(hooks.output.read_in or work)
                                               == operand)

    wide_read = not narrow or hooks.skip

    def product_kernel(product: str) -> str:
        return scan_kernel(query, key, value, g, state, starts, chunk_size=chunk_size,
                           max_segments=max_segments, product=product, wide=wide_read, skip=hooks.skip,
                           forked=forked)

    def training_kernel(decay_trained: bool) -> str | KernelRefused:
        return select_held(SCAN, _scan_case_of(query, key, value, g, state, starts, chunk_size=chunk_size,
                                               max_segments=max_segments, product='training', wide=wide_read,
                                               skip=hooks.skip, forked=forked, decay_trained=decay_trained))

    def run(kernel, query, key, value, g, beta, rate, skip, state, starts, firsts, *walked):
        del firsts  # Each kernel reads a packed row's documents at their starts.
        documents = None if forked is None else forked.carrying(*walked)
        output_dtype = operand if narrow else work
        if kernel == 'rime':
            # The linear rule on Rime's launches, its write gate the step, the skip added after in `work` to
            # its output, fp32 where the caller reads it wide; the rule reads the values' wide read where the
            # skip reads it too, its gradient summing with the skip's before it rounds (`rime_delta.rule`),
            # every operand in the call's common dtype, its launches'.
            values, tokens = _read_once(value, work)
            out, final = rime_rule(query, key, values if hooks.skip else tokens, g, beta, state,
                                   starts=starts, scale=1.0, forked=documents, delta=False, wide=wide_read,
                                   dtype=rime_launched(operand))
            return recurrence.skipped(hooks, out, values, {'skip': skip}, work).astype(output_dtype), final
        if kernel == 'tpu':
            x, B, C = (jnp.asarray(t, operand) for t in (value, key, query))
            head_dim, state_size = x.shape[-1], B.shape[-1]
            wide_x, wide_B, wide_C, wide_state, table, starts = scan_layout(
                x, B, C, state, starts, documents, chunk_size, work)
            # Its geometry checked where the selector took it (`scan_kernel`, forked tables and all).
            out, final = rated_tpu_scan(wide_x, beta, rate, wide_B, wide_C, skip, wide_state, chunk_size,
                                        starts, generation.backend(), work, table,
                                        0 if documents is None else documents.held)
            return out[..., :head_dim].astype(output_dtype), jnp.swapaxes(
                final[..., :head_dim, :state_size].astype(work), -1, -2)
        # The values widened once for the mainloop and the skip, their gradients summed before they round.
        wide = value.astype(work)
        out, final = xla_mainloop(Tiles(chunk_size), query, key, wide, g, beta, state, starts, scale=1.0,
                                  delta=False, dtype=work, forked=documents)
        return recurrence.skipped(hooks, out, wide, {'skip': skip}, work).astype(output_dtype), final

    # The rate and the skip's `D` (operands 5 and 6) the call's parameters; a norm as `_on_kernels` takes it.
    operands = (query, key, value, g, beta, rate, skip, state, starts, firsts)
    walked = () if forked is None else forked.walked
    kernel_of = SCAN.bound(product_kernel)
    # The log decay (operand 3), the rate's and the step's, the reverse mode's kernel is chosen by.
    deferred = Deferred(3, SCAN.bound(training_kernel))
    if normed is None:
        return _per_product(SCAN, kernel_of, run, *operands, *walked, parameters=(5, 6),
                            deferred=deferred)
    return _normed(hooks, normed, SCAN, kernel_of, run, operands, walked, given['z'], given['weight'],
                   work=work, dtype=dtype, parameters=(5, 6), deferred=deferred)

@dataclasses.dataclass(frozen=True)
class ScanCase:
    """A rated decay's scan as the scan selector reads it (`SCAN`): whether a caller's `shard_map` that checks
    varying axes holds operands that vary (`varying`), the operands' `dtype`, the TPU scan's head width, state
    width and chunk (`widths`, padded, `scan_widths`), the platform the TPU's Pallas scan builds for, None
    where it does not take the scan (`ssd_kernel_platform`), and as the delta rule's case reads them
    (`PortCase`) the product (`product`) and whether it is forked (`forked`)."""

    varying: bool
    dtype: np.dtype
    widths: tuple[int, int, int]
    tpu: str | None
    shard: tuple[int, int, int, tuple[int, int, int]]
    product: str = 'forward'
    forked: bool = False
    segments: int | None = None
    slots: tuple[int, int, int, bool] | None = None
    wide: bool = False
    skip: bool = False
    decay_trained: bool = False
    """What Rime's linear rule plans a shard's call at (`RIME_SCAN`): its rows and tokens, its keys' width and
    its heads' shape (key heads, value heads, the values' width) a shard (`shard`), its packed rows' documents
    bound (`segments`; None, its rows' tokens in turn), a forked call's table of memories (`slots`,
    `PortCase.slots`), whether its caller reads its output wider than its operands (`wide`), whether a
    skip reads its values too (`skip`, `PortCase.skip`) and whether its training takes its decay's gradient
    (`decay_trained`, `PortCase.decay_trained`)."""


TPU_SCAN_SUPPORTS: tuple[Requirement[ScanCase], ...] = (
    Requirement('geometry', lambda case: case.tpu is not None,
                lambda case: "the TPU's Pallas scan takes a float32 scan on a TPU over power-of-two widths "
                             "and a chunk its program holds, not head width {}, state {} and chunk {}"
                             .format(*case.widths), row=INHERENT),
    Requirement('chunk', lambda case: case.widths[2] >= MIN_CHUNK,
                lambda case: f"a chunk of {case.widths[2]}, shorter than the {MIN_CHUNK} the TPU's scan is "
                             "preferred at", row=INHERENT, kind='measured'),
    # The scan widens its operands first (`ssd.rated_tpu_scan`'s `work`): its products are fp32's.
    Requirement('precision', lambda case: exact_products(None, at_least_fp32(case.dtype)),
                "a dot algorithm the run declares that narrows the scan's fp32 products, which the TPU's "
                "scan takes whole (`ssd._mm`, HIGHEST)", row=INHERENT, kind='handoff'),
    Requirement('forward', lambda case: case.product != 'forward',
                "a forward alone, which the portable math runs faster than the scan on a TPU (a v5e's and a "
                "v6e's)", row='ledger 16586', kind='measured'),
)
"""What the TPU's Pallas scan (`dew.nn.kernels.ssd`) needs: its tiling over the geometry
(`ssd_kernel_runs`), a declaration its whole fp32 products compute (`exact_products`), and a gradient
(a forward alone the portable math's, faster on a TPU)."""

TPU_SCAN = Kernel('tpu', TPU_SCAN_SUPPORTS)
"""The TPU's Pallas scan of a rated scan (`TPU_SCAN_SUPPORTS`)."""

def scan_case(x, B, chunk_size: int, shard: tuple[int, int, int, tuple[int, int, int]], *,
              padded: bool = False, product: str = 'forward', forked: bool = False,
              dtype: jnp.dtype | None = None, tables: int = 0, segments: int | None = None,
              slots: tuple[int, int, int, bool] | None = None, wide: bool = False,
              skip: bool = False, decay_trained: bool = False) -> ScanCase:
    """The `ScanCase` of a scan over values `x` `[B, S, H, P]` and keys `B` `[B, S, G, N]` in
    `chunk_size` chunks, their widths as the TPU's scan takes them where `padded`
    (`scan_widths`, `_rated_scan`); on a TPU, the platform its Pallas scan builds for
    (`ssd_kernel_platform`, including any forked `tables` whole `[P, N]` VMEM slices); the `product`; in
    `dtype`, the operands' common one the scan launches in (`_rated_scan`'s), `x`'s where None; what Rime's
    linear rule plans at (`shard`, `segments`, `slots`, `wide`, `skip`, `ScanCase.shard`)."""
    dtype = jnp.dtype(x.dtype if dtype is None else dtype)
    widths = (x.shape[-1], B.shape[-1], chunk_size)
    if padded:
        widths = (scan_widths(widths[0]), scan_widths(widths[1]), chunk_size)
    tpu = (ssd_kernel_platform(chunk_size, widths[0], widths[1], dtype=at_least_fp32(dtype), tables=tables)
           if generation.backend() == 'tpu' else None)
    return ScanCase(varying=bool(jax.typeof(x).mat.varying), dtype=dtype, widths=widths, tpu=tpu,
                    product=product, forked=forked, shard=shard, segments=segments, slots=slots, wide=wide,
                    skip=skip, decay_trained=decay_trained)


def fast_rounding(dtype) -> bool:
    """Whether a call of `dtype` on a kernel takes the run's fast forms' numbers (`rounded`), resolved at
    its route, so its launches and their caches key on it, never on the run's numerics read inside them: a
    16-bit call's under the run's fast forms (`generation.numerics`), the 16-bit roundings of its
    intermediates mamba_ssm's and fla's, its products whole at any precision; an fp32 call's products TF32
    (JAX's default precision for an fp32 product, and fla's) where the run's declaration lets a route round
    them (`dew.nn.precision.rounds_products`: its fast forms at no more than the default precision; a run at
    'highest' keeps an fp32 product whole)."""
    return not generation.numerics().accurate and upstream_precision(dtype)


def simple_gla(hooks: recurrence.Hooks) -> bool:
    """Whether a form is fla's simple GLA: a decay a head, no delta rule, write gate, gates, skip or output
    epilogue (lightning attention's, `dew.nn.mixers.lightning.LIGHTNING`; fla 0.5.2's `chunk_simple_gla`,
    which its `chunk_lightning_attn` calls at a fixed decay, ops/lightning_attn/chunk.py:73-84)."""
    return hooks.decay == 'scalar' and not (hooks.delta or hooks.write_gate or hooks.rated or hooks.gates
                                            or hooks.skip or hooks.output)


def rwkv6(hooks: recurrence.Hooks) -> bool:
    """Whether a form is fla's RWKV6 (`chunk_rwkv6`): a decay a key dimension read before its update, its own
    write weighed, without the delta rule, a write gate, gates or a rated decay."""
    return (hooks.decay == 'vector' and hooks.reads == 'before' and hooks.own_weight
            and not (hooks.delta or hooks.write_gate or hooks.gates or hooks.rated))


def scan_kernel(query, key, value, g, state=None, starts=None, *, chunk_size: int,
                max_segments: int | None = None, product: str = 'forward', wide: bool = True,
                skip: bool = True, forked: Forked | None = None, report: bool = True) -> str:
    """The kernel the scan's selector (`SCAN`) gives a rated scan over these operands (`_rated_scan`'s:
    `value` the SSD's `x`, `key` its `B`, `query` its `C`) for `product` ('forward', 'training'), its output
    `wide` or in the operands' dtype, a skip reading its values too where `skip` (Mamba-2's `D x`), on the
    target (`generation`'s, an assumed one's within `assumed`), each shard's as its launches lay it
    (`_shard_specs`), reported unless `not report`; a training product's leaving its decay alone (a
    reverse pass's own, `_rated_scan`'s `Deferred`)."""
    case = _scan_case_of(query, key, value, g, state, starts, chunk_size=chunk_size,
                         max_segments=max_segments, product=product, wide=wide, skip=skip, forked=forked,
                         decay_trained=False)
    return select(SCAN, case).kernel if report else selected(SCAN, case).name


def _scan_case_of(query, key, value, g, state, starts, *, chunk_size: int, max_segments: int | None,
                  product: str, wide: bool, skip: bool, forked: Forked | None,
                  decay_trained: bool) -> ScanCase:
    """`scan_kernel`'s case, its training taking its decay's gradient where `decay_trained`."""
    # The scan launches its operands in their common dtype (`_rated_scan`'s `launched`).
    dtype = jnp.dtype(jnp.result_type(query, key, value))
    tables = (0 if forked is None or state is None
              else forked_tables(state.shape[1], forked.held, forked.entry, product))
    four = _shard_specs(value.shape, key.shape[2], g.ndim)[0]
    shard_key, shard_value = shard_shapes((key, value), (four, four))
    shard = (*shard_value.shape[:2], key.shape[-1], (shard_key.shape[-2], *shard_value.shape[-2:]))
    segments = _documents_bound(starts, forked, max_segments, value.shape[1])
    return scan_case(value, key, chunk_size, shard, padded=True, product=product,
                     forked=forked is not None, dtype=dtype, tables=tables, segments=segments,
                     slots=_slots_entered(forked, state), wide=wide, skip=skip, decay_trained=decay_trained)


def rime_launched(dtype) -> jnp.dtype:
    """The dtype Rime's linear rule takes a rated scan of `dtype` in (`_rated_scan`): its own under the run's
    fast forms, whose numbers its launches compute at mamba_ssm's points, and at least fp32 under its
    accurate forms, whose launches multiply in IEEE fp32 (the run's `accurate`,
    `composites.common.formed_accurate`; CUDA cores' `fma.rn`), so no tape, written value or gradient between
    them rounds and the scan's output and gradients round once to its dtype, as the portable math's accurate
    forms do (row 21206)."""
    return jnp.dtype(at_least_fp32(dtype) if generation.numerics().accurate else dtype)


def _rime_scan_precision() -> Requirement[ScanCase]:
    """What Rime's linear rule needs of the run's declared precision for a rated scan: the port's
    (`_port_precision`) under its fast forms; under its accurate forms, whose products its launches multiply
    in IEEE fp32 (`rime_launched`), a declaration those compute (`exact_products`), never a dot algorithm
    that narrows or widens them."""
    def admits(case: ScanCase) -> bool:
        if generation.numerics().accurate:
            return exact_products(None, rime_launched(case.dtype))
        return _port_precision(case)

    return Requirement('precision', admits, f"{_PORT_PRECISION}; under the run's accurate forms, a dot "
                       "algorithm that narrows or widens the fp32 products its launches multiply whole",
                       row=INHERENT, kind='handoff')


def _rime_scan_forms() -> Requirement[ScanCase]:
    """What Rime's linear rule needs of a run for a rated scan: its fast forms, whose numbers its launches
    compute, or its accurate forms, which they compute at fp32 (`rime_launched`), as exact as the portable
    math's from float64 under every decay regime (check 1); never a call rounded past its declaration."""
    return Requirement(
        'forms', lambda case: generation.numerics().accurate or fast_rounding(case.dtype),
        "a call the run's fast forms declare at a precision Rime's chunked launches do not compute there "
        "(an fp32 call's above the default, whose products they take in TF32, or a dot algorithm narrowing "
        "16-bit ones); the portable math computes it as declared", row=INHERENT, kind='handoff')


def _rime_scan_declined(case: ScanCase, sm: str) -> str | None:
    """Why Rime's own planner declines the linear rule's launches of the rated scan's shard on `sm`
    (`_delta_launch`, the delta rule's alike): its decay a head's, its write gate the step, the forward's and
    the backward's where it trains."""
    rows, tokens, key_width, heads = case.shard
    return _delta_launch(rime_launched(case.dtype), key_width, heads, (rows, tokens), case.segments,
                         per_key=False, reads=False, training=case.product == 'training', slots=case.slots,
                         delta=False, wide=case.wide, skip=case.skip).declined(sm)


RIME_SCAN_SUPPORTS: tuple[Requirement[ScanCase], ...] = (
    _varying(),
    _rime_scan_precision(),
    _rime_scan_forms(),
    Requirement('form', lambda case: not case.forked or case.slots is not None,
                "documents entering more than one slot each (an entry write, an added slot or a turn): "
                "Rime's linear rule computes those each entering one", row=INHERENT, kind='handoff'),
    _trains_decay(lambda case: True),
)
"""What Rime's linear rule needs of a rated scan (`RIME_SUPPORTS`' of the delta rule's call): products at the
run's declared precision under its fast forms or at fp32 under its accurate forms (`rime_launched`), a forked
call's documents each entering one slot, and no training of its decay (`_trains_decay`: its launches'
gradient held to mamba_ssm's on a GPU first, ledger 21335, refused where a run names Rime); Rime's own planner
admits the rest at the scan's shard in the dtype it launches in (`_rime_scan_declined`), its output fp32 where
its caller reads it wide."""

RIME_SCAN = rime_kernel(RIME_SCAN_SUPPORTS, _rime_scan_declined, "rated scan")
"""Rime's chunked launches of the linear rule for the rated scan (`rime_delta.rule` without the delta rule:
its values `x`, keys `B`, queries `C`, write gate the step and its decay the rate's), the skip added after."""

SCAN: Op[ScanCase] = Op(Choice.SSD, (RIME_SCAN, TPU_SCAN, Kernel('xla', (), generic=True, portable=True)))
"""The rated scan's selector: the first of its kernels that takes the call, by what each takes (no table of
GPUs or cells): Rime's linear rule where its planner takes the scan's shard on the target, in any of its
dtypes (16-bit and fp32, its products TF32 at the default precision), the TPU's Pallas scan where its tiling
covers the geometry and a gradient is taken, else the portable math. Under the run's accurate forms Rime's
launches take a call at fp32, their products IEEE (`rime_launched`); under its fast forms an fp32 call at a
precision above the default Rime declines (`_rime_scan_precision`), and the portable math trains it."""
