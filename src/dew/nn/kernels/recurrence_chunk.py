"""The recurrence template's chunked op: a sequence's tokens through the linear recurrence of
`dew.nn.kernels.recurrence` a chunk at a time, for training and prefill (`chunk`).

Per head, over a state `S` `[Dk, Dv]`, a token updates and reads

    S' = (I - delta beta k k^T) Gamma S + iota k v^T,    o = S'^T q (+ D v)

as the decode step does (`recurrence.step`), its form the same `recurrence.Hooks`. Within a chunk of
`C` tokens the dependencies resolve in matrix form, the forms derived from the token update
(`dew.algebra.scan`: the decays between positions, the delta rule's corrections one strictly lower inverse,
fla's WY form), and only the memory crosses chunks. Without the delta rule (`delta=False`, R = 0, Mamba2's
SSD and the gated linear attentions) the inverse is the identity and nothing is corrected.

The recurrence template's plain-JAX mainloop (`xla_mainloop`, those forms in XLA) computes every hook: Dew's
float32 reference and the CPU path. Kernels take the rest, by what each takes and in order, no GPU named: the
delta rule with one decay a head or one per key dimension runs on the recurrence template
(`template.mosaic_rule`) where its launches take the call, else on the port of fla 0.5.2's kernels
(`fla_rule`, `fla_gdn` and `fla_kda`) on any GPU Dew's Triton kernels run on (`GATED_DELTA`); without the
delta rule, a rated decay (Mamba2's SSD) runs on the port of mamba_ssm's kernels (`dew.nn.kernels.mamba_ssd`)
on such a GPU, or on a TPU's Pallas scan (`dew.nn.kernels.ssd`) (`SCAN`). `chunk` picks one per call and
applies the hooks around it.
"""

import contextlib
import dataclasses
import functools
import math
from collections.abc import Callable
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from dew import _cache
from dew._rime.rows_dispatch import rime_kernel
from dew.algebra import scan, setting
from dew.algebra.derive import FORMS_HELD
from dew.algebra.scan import Reads
from dew.mesh import mesh_axes
from dew.nn import norms
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Statement, bind, with_gradients_formed_at
from dew.nn.inputs import cu_seqlens
from dew.nn.kernels import recurrence_coupled
from dew.nn.nested import nested
from dew.nn.precision import accurate_exp, at_least_fp32, exact_products, l2norm, rounds_products
from dew.nn.precision_values import asks_default_precision
from dew.nn.programs import holes
from dew.nn.residuals import recomputed_memory, recurrence_output
from dew.nn.sharding import (
    HEADS,
    explicit_placement,
    explicit_spec,
    grouped_heads,
    manual_map,
    mapped_part,
    placed_like,
    rows_like,
    shard_shapes,
    spec_partitions,
    varied_alike,
    varying,
    varying_like,
    with_partitions,
)

from . import (
    fla_gdn,
    fla_kda,
    generation,
    mamba_ssd,
    recurrence,
    recurrence_algebra as algebra,
    rime_delta,
    targets,
)
from .chunked_launch import Forked, entry_write, place_tokens, take_tokens, zero_padded
from .generation import INHERENT, Choice, cuda_at_least
from .recurrence_forked import forked_adjoint, forked_replay, forked_steps, most_segments, taken_up
from .selection import Kernel, KernelRefused, Op, Refusal, Requirement, decided, forced, select, selected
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
from .templates import base, refusals, scan as block_scan


def held_chunk(chunk_size: int, key_width: int) -> int:
    """The delta rule's chunk at `key_width`: `chunk_size`, at most twice the keys' width. A measured
    sizing policy, not a conditioning bound: over a long sequence with its decay near one, chunks past twice
    a narrow key's width lose the final memory the token recurrence's precision under every delta family
    (tests/test_recurrence_stability.py, its long sequence)."""
    return min(chunk_size, 2 * key_width)



def chunk_gated_delta_rule(query, key, value, g, beta, state=None, chunk_size: int = recurrence.CHUNK_SIZE, *,
                           starts=None, max_segments: int | None = None,
                           write_bound: float | None = None, decay_bound: float | None = None,
                           unit_queries: bool = False, firsts=None, loads=None, stores=None, held: int = 0,
                           output: norms.OutputNorm | None = None, z=None, weight=None, dtype=None,
                           valid=None):
    """`torch_chunk_gated_delta_rule` (modeling_qwen3_next.py:374-453) with one log decay per head, `g` `[B,
    S, H]`, or `chunk_kimi_delta_attention` (modeling_glm5_next.py:482-578) with one per key dimension, `[B,
    S, H, Dk]`: the delta rule's row of the chunked op (`chunk`), its queries scaled by `Dk^-1/2`. Its queries
    and keys may sit on fewer heads than the values, each serving `Hv // Hk` of them, as fla takes them.

    Its kernels (`GATED_DELTA`: the recurrence template, or fla 0.5.2's chunked rule on Dew's port of its
    kernels, `fla_rule`, on fla's numbers) take it where they take these operands; elsewhere the plain-JAX
    mainloop (`xla_mainloop`), in `chunk_size` chunks, which the kernels' 64 need not match: the rule's value
    does not depend on them. Each takes the operands as they come, which a layer rounds for the route it asks
    of them first (`kernel_routed`: the projections' dtype for a kernel, as fla's layer hands them over, the
    wide one for the math).

    `starts` `[B, S]` marks packed documents' first tokens, each starting from a zero memory (`state`
    continues a row's first document), at most `max_segments` a row (`Coordinates.max_segments`): the port
    runs each document as a sequence of its own (`fla_rule`), its kernels' grids sized by that bound, and the
    portable math resets its recurrence at each start, which needs none. `write_bound` is the largest write
    gate the layer declares of keys it l2-normalized (`recurrence.Hooks.write_bound`), which the template's
    16-bit solve reads (`mainloop._merged`), and `decay_bound` the least log decay a token the layer proves
    (`recurrence.Hooks.decay_bound`), which a decay a key dimension's template prefix reads, and
    `unit_queries` whether its queries are l2-normalized (`recurrence.Hooks.unit_queries`). `loads`, `stores`
    and `held` are a forked call's (`Chunk.loads`). `output`, where given, is the mixer's gated norm after the
    rule (`recurrence.Hooks.output`), its gate `z` `[B, S, Hv, Dv]` and `weight` `[Dv]`, the output then
    normed in `dtype` (`chunk`'s epilogue, the template's output launch where it fuses it): a gated delta
    net's or Kimi delta attention's own. `valid` `[B, S]`, where given, marks the tokens present, a padded one
    keeping the memory (`Chunk.valid`).
    """
    hooks = recurrence.Hooks(decay='vector' if g.ndim == 4 else 'scalar', scale=key.shape[-1] ** -0.5,
                             write_bound=write_bound, decay_bound=decay_bound, unit_queries=unit_queries,
                             output=output)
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
    last, `[B, Hv, Dk, Dv]`. `entry_key` `[B, D, R, Hk, Dk]`, `entry_value` `[B, D, R, Hv, Dv]` and
    `entry_weight` `[B, D, Hv]`, where given, add `entry_weight sum_r entry_key_r entry_value_r^T` to the
    memory a document enters (Mamba-3's trapezoid: a document's first token writes its parent's last token
    again at its own weight, `dew.nn.mixers.mamba3.entered_mamba3`). `adds` `[B, D]`, where given, a second
    one-based table slot (zero, none) each document adds to the memory it enters, stored before it as a
    load's is: a looped pass's document enters its fork parent's final and its own final of the pass before
    (row 7662)."""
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
    write gate none, as the hooks form them (`recurrence.Hooks.gates`) or as given, so it leaves the memory as
    it came; a hook whose transition has more (an erase of its own, turns, substeps, a coupled momentum)
    refuses it."""
    held: int = dataclasses.field(default=0, metadata={'static': True})


def _erases_laid(hooks: recurrence.Hooks, query, key, value, g, beta, given: dict, starts, firsts):
    """A call erasing with vectors of its own (`recurrence.Hooks.erase` 'read', 'untied' or 'additive'): an
    additive one (RWKV7's) as it is, one token a token of the algebra's erase along its own vector reading the
    state the token enters (`_delta_forms` with `a`, `D h + a (c^T h)^T + beta k v^T`, reader
    `c = -b`); a read one so too, its keys' write corrected along its read (`corrected_by` 'after', `D h +
    beta k (v + c^T D h)^T`); an untied one (GDN-2's, Comba's) as two such a token: the decay and erase, keys
    `a`, values zero, gate `beta`, reader `c = -b`, then the write, keys `k`, values `v`, gate `beta`, no
    decay or correction, its query on the second, a packed document from its first. The erase vectors each key
    head's over its value heads, but a read erase's, each key head's. `(query, key, value, g, beta, erase,
    starts, firsts)`, `erase` the additive erase's `(a, c)`, the read's and the untied's `(None, c)`, the
    untied's laid `[B, 2S, ...]` (`_laid`)."""
    heads = value.shape[2]
    if hooks.erase == 'read':
        # Its reads and keys each key head's, as given (the template shares them over the key head's value
        # heads; the portable math repeats them, `_portable`), the keys in their dtype: a 16-bit call's a
        # 16-bit call on the template (`port_kernel`'s `reads`).
        return query, key, value, g, beta, (None, -given['erase_read'].astype(g.dtype)), starts, firsts
    b, a = (jnp.repeat(given[name].astype(g.dtype), heads // given[name].shape[2], axis=2)
            for name in ('erase_read', 'erase_key'))
    if hooks.erase == 'additive':
        return query, key, value, g, beta, (a, -b), starts, firsts
    group = heads // key.shape[2]
    keys = jnp.repeat(key.astype(g.dtype), group, axis=2)
    queries = jnp.repeat(query.astype(g.dtype), group, axis=2)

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
    stepped = {name: given[name].shape[1] for name in ('key', 'value', 'beta') if name in given}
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
        if hooks.erase != 'tied' or hooks.turns or hooks.coupled is not None or hooks.substeps > 1:
            raise ValueError(f"a padded token keeps the memory through its decay, write gate and value decay "
                             f"alone (`Chunk.valid`): {hooks}'s transition has more")
        if (slope := given.get('log_decay')) is not None and slope.ndim == 1:
            given = {**given, 'log_decay': jnp.broadcast_to(slope, given['value'].shape[:3])}
        given = _padded_zero(given, valid)
    query, key, value = given['query'], given['key'], given['value']
    dtype = jnp.result_type(query, key, value) if dtype is None else jnp.dtype(dtype)
    work = at_least_fp32(jnp.result_type(query, key, value))
    if hooks.l2norm:
        # Normalized in fp32 and rounded once to their own dtype, as fla's in-kernel norm and the layers'
        # conv hand them to a kernel: kept fp32, a bf16 call reached the template as an fp32 one, its final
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
        beta = jnp.where(valid[..., None], beta, 0.0)
    return given, query, key, value, g, beta, scale, dtype, work


PADDED = ('query', 'key', 'value',
          *(field.name for field in dataclasses.fields(recurrence.Gated) if field.metadata.get('rows')))
"""The operands a token holds of its own, a padded token's zeroed (`_padded_zero`): its query, key and value
and every gate's entry a row's (`recurrence.Gated`'s `ROW` fields: the epilogue's gate among them, whose
infinity met the norm weight's zero cotangent as NaN)."""


def _padded_zero(given: dict, valid) -> dict:
    """`given` with every token operand (`PADDED`) of a padded token (`valid` `[B, S]` False) zero, before
    any gate is formed or product taken: a padded key of `2^70` overflowed its pair's product, `inf * 0` NaN
    through the chunk's inverse into the live memory."""
    def kept(x):
        return jnp.where(valid.reshape(*valid.shape, *(1,) * (x.ndim - 2)), x, jnp.zeros((), x.dtype))

    return {name: kept(x) if name in PADDED else x for name, x in given.items()}


def chunk(hooks: recurrence.Hooks, operands: Chunk, *, chunk_size: int = recurrence.CHUNK_SIZE,
          max_segments: int | None = None, dtype=None):
    """`(output [B, S, Hv, Dv], final memory [B, Hv, Dk, Dv])` of a sequence through the recurrence of
    `hooks` (`recurrence.Hooks`, the decode step's form), the output in `dtype` (the queries', keys'
    and values' common dtype where None) and the memory in at least fp32.

    The prologue (the l2 norm, the queries' scale, the gates' activations) and the epilogue (the
    skip, the gated RMS norm) are the decode step's arithmetic (`recurrence.step_reference`) on every
    token, in at least fp32. The recurrence between them runs, for the delta rule with a decay, on the
    kernel the delta rule's selector gives each product (`GATED_DELTA`, `port_kernel`: the recurrence
    template, or the port of fla's kernels, `fla_rule`); without the delta rule, a rated decay (Mamba2's
    SSD) runs on the kernel the scan's selector gives each product (`SCAN`: the recurrence template, the port
    of mamba_ssm's kernels, or a TPU's Pallas scan where its tiling covers the geometry); else on the
    portable math (`xla_mainloop`, in `chunk_size` chunks, the delta rule's no longer than `held_chunk`,
    which a kernel's need not match), which `generation.chosen` names for either selector ('xla').
    Packed documents (`starts`, at most `max_segments` a row) each compute as they would alone. A conv
    runs before the op: it takes the conv's output. The operands the hooks read are checked as the
    decode step's (`recurrence.read`), and a rated decay is taken on its declared domain, a contraction.
    A memory entering is read through its chunk's decays at their size while it lies within 2^96 of the
    values: past it, a decay that leaves fp32's normals (a chunk's prefix under 2^-126) reads it as zero, as
    fla's chunked form does (row 2344). A decay past fp32's least normal reads zero as fla's does. A call
    names a kernel through `generation.chosen` alone, the recurrence template's 'mosaic_gpu' among them
    (row 959: the selectors decide every call). A
    coupled momentum (`recurrence.Hooks.coupled`) runs on the portable math alone (`recurrence_coupled`)."""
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
    named = forced(Choice.GATED_DELTA_RULE)
    if hooks.reads == "before" and (named == "mosaic_gpu" or (named is None and _template_device()[1])):
        # The entering state's read as the template's after-update walk over the laid identity updates
        # where its plan takes that walk's forward (or the template is named); the portable math's own
        # read before the update where another kernel would walk them, over half the tokens. Off a GPU or
        # TPU no automatic template walks it, and nothing is laid for one.
        with contextlib.suppress(_Untaken):
            out, final = _read_entering(hooks, given, (query, key, value, g, beta, state, starts, firsts),
                                        forked, scale=scale, chunk_size=chunk_size, work=work,
                                        max_segments=max_segments, dtype=dtype,
                                        only=None if named else "mosaic_gpu")
            return recurrence.normed(hooks, out, given, work, dtype=dtype, axes=HEADS), final
    # A readout apart from its token's own write (Mamba-3's) the template forms under a decay a head or none
    # without the delta rule (`mainloop.Call.apart`); any other the portable math takes, as the decayed
    # query's read of the state entering the token, `(g q)^T S`, exactly the state after the update less
    # the token's write.
    apart = hooks.apart
    if hooks.rated and not hooks.delta and not hooks.l2norm and hooks.scale is None and readout:
        # Each of its routes adds the skip, the port in its kernels.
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
    # The kernels' outputs each token's (`_on_kernels`); the epilogue in work, the output rounded once.
    return recurrence.normed(hooks, out, given, work, dtype=dtype, axes=HEADS), final


class _Untaken(Exception):
    """A walk's forward that the kernel `_on_kernels` was asked for (`only`) does not take: its caller runs
    the call another way. Raised before anything launches."""


def _read_entering(hooks, given, laid, forked, *, scale, chunk_size, work, max_segments, dtype,
                   only: str | None = None):
    """Read before each update with the ordinary after-update walk.
    A document starts with an identity update. Query i reads the preceding update's
    output, so the first query reads the memory that the walk just loaded, including
    any added slot and entry write. The last update is still the one stored. No extra
    memory slot is needed. The identity's decay and write and its incoming gradients
    have no token operand. `_Untaken` where `only` names a kernel the walk's forward
    is not given (`_on_kernels`).
    """
    query, key, value, g, beta, state, starts, firsts = laid
    length, heads = value.shape[1:3]
    # The walk and the bonus or skip read the same tokens: each read once (`_read_once`), the walk its own
    # dtype's view of that read, so a 16-bit operand's gradients from all three sum in `work` and round once.
    read = {name: _read_once(x, work) for name, x in
            (("query", query), ("key", key), ("value", value), ("beta", beta)) if x is not None}
    query, key, value = (read[name][1] for name in ("query", "key", "value"))
    beta = read["beta"][1] if beta is not None else None
    if g.ndim == 1:
        g = jnp.broadcast_to(g, value.shape[:3])
    if forked is not None:
        starts = forked.tokens(length)[0] >= 0
    updates = (key, value, g, beta)
    slots = None
    if starts is None:
        def shifted(x, offset):
            return jnp.pad(x, ((0, 0), (offset, 1 - offset)) + ((0, 0),) * (x.ndim - 2))

        delayed = (shifted(query, 0), *(shifted(x, 1) for x in updates), state, None, None)
    else:
        # The prefix before a row's first reset continues its given memory.
        starts = jnp.asarray(starts, bool)
        beginnings = starts.at[:, 0].set(True)
        slots = jnp.arange(length) + jnp.cumsum(beginnings, axis=1, dtype=jnp.int32) - 1
        if forked is not None:
            # Forked rows include their first document in the table.
            count = forked.loads.shape[1]
            size = length + count
            firsts = jnp.where(firsts < length, firsts + jnp.arange(count), size)
            forked = dataclasses.replace(forked, firsts=firsts)
        else:
            size = length + (length if max_segments is None else min(length, max_segments + 1))
            firsts = None
        delayed = (place_tokens(query, slots, size), *(place_tokens(x, slots + 1, size) for x in updates),
                   state, place_tokens(starts, slots, size), firsts)

    # The skip and bonus use the original value at the query.
    core = dataclasses.replace(hooks, reads='after', skip=False, own_weight=False, output=None)
    wide = hooks.skip or hooks.own_weight or hooks.output is not None
    # A 16-bit RWKV6 at fla's rounding, its bar fla's `chunk_rwkv6` (its fp32 call the portable math's).
    released = rwkv6(hooks) and jnp.result_type(query, key, value).itemsize == 2
    out, final = _on_kernels(core, given, delayed, forked, erase=(None, None), max_segments=max_segments,
                             scale=scale, chunk_size=chunk_size, work=work, dtype=work if wide else dtype,
                             readout=True, apart=0, normed=None, only=only, released=released)
    out = take_tokens(out, slots) if slots is not None else out[:, :-1]
    values = read["value"][0]
    if hooks.own_weight:
        q, k = (jnp.repeat(read[name][0], heads // read[name][0].shape[2], axis=2)
                for name in ("query", "key"))
        strength = jnp.sum(q * given['own'].astype(work) * read["beta"][0][..., None] * k, axis=-1)
        out = out + (scale * strength)[..., None] * values
    return recurrence.skipped(hooks, out, values, given, work), final


def _on_kernels(hooks: recurrence.Hooks, given: dict, laid: tuple, forked, *, erase: tuple, max_segments,
                scale, chunk_size: int, work, dtype, readout: bool, apart: int, released: bool = False,
                normed: norms.OutputNorm | None, stride: int = 1, only: str | None = None):
    """`chunk`'s recurrence on the kernel the delta rule's selector gives each product (`GATED_DELTA`), over
    its `laid` operands `(query, key, value, g, beta, state, starts, firsts)`: the forms its kernels do not
    run hand over to the portable math there, reported as the call's route. A kernel's output unrounded, as
    the portable math's, where an epilogue reads it wider than the operands or the caller's dtype is not
    theirs (Mamba-3's fp32 rank terms add to it, `chunk_mamba3`), so the output is rounded once. The
    template's numbers are read once, as the selector reads them: a remat's pullback runs the launch later,
    under whatever precision its caller set then, which may ask forms the selector did not give it. Where
    `normed` (`hooks.output`), the output leaves through it (`_normed`) in `dtype`, else in `work`. Where a
    call's token is `stride` laid updates (`_laid`), every kernel returns its tokens' outputs alone, each its
    last update's: the portable math reads those alone (`xla_mainloop`'s `readout_stride`, an unforked,
    unturned call's), every other kernel reads every update and drops the rest. `_Untaken` where `only`
    names a kernel the forward is not given, asked unreported before anything launches."""
    query, key, value, g, beta, state, starts, firsts = laid
    erase_left, correction = erase
    operand = jnp.result_type(query, key, value)
    # An epilogue reads the kernel's own rounding where it reads the output back in the operands' dtype
    # (`OutputNorm.read_in`), else the output wide.
    read_in = None if hooks.output is None else hooks.output.read_in
    narrow = read_in is not None and jnp.dtype(read_in) == operand
    epilogue = (hooks.output is not None and not narrow) or (hooks.output is None and dtype != operand)
    wide_out = hooks.skip or epilogue
    # fla's simple GLA rounds as its release places it, values gated (`mainloop.Call.values_gated`).
    values_gated = simple_gla(hooks)
    transition, reads = _transition(hooks, correction)
    unit_pairs = _unit_pairs(hooks)
    # The least log decay a token the layer proves, which a decay a key dimension's prefix reads
    # (`mainloop.Call.prefix_limbs`); a head's takes its compensated pair whatever it is.
    decay_bound = hooks.decay_bound if hooks.decay == 'vector' else None
    rounded = chunk_rounding(hooks.delta, operand, released=values_gated or released)
    skip = given['skip'] if hooks.skip else None
    # Without the delta rule the template takes the skip, its output wide where an epilogue or the caller
    # reads it so (`chunk_forward.forward`).
    fused_wide = wide_out if hooks.delta else epilogue
    forms = {"max_segments": max_segments, "scale": scale, "rounded": rounded, "values_gated": values_gated,
             "unit_pairs": unit_pairs, "decay_bound": decay_bound}
    # The selector and the kernels' rule close over the call's shapes alone (`_shaped`).
    walking = None if forked is None else forked.carrying(*_shaped(*forked.walked))
    case_of = functools.partial(
        _ported_case, hooks, _shaped(query, key, value, g, beta, state, starts, firsts,
                                     None if hooks.delta else skip, given.get('turn'), reads),
        dict(forms, wide=fused_wide, forked=walking, unit_write=values_gated, readout=readout, apart=apart,
             transition=transition, chunk_size=chunk_size, varying=bool(jax.typeof(value).mat.varying)))

    def product_kernel(product: str, *, decayed: bool = True, **fused) -> str:
        # A forward's or a training's epilogue in the template's output launch (`fused`: its norm, gate and
        # weight), asked unreported: the call's route is its own product's.
        case = case_of(product, decayed=decayed, **fused)
        return selected(GATED_DELTA, case).name if fused else select(GATED_DELTA, case).kernel

    taken = _decided_forward(case_of, only)

    def run(kernel, query, key, value, g, beta, skip, state, starts, firsts, turn, correction, across,
            erase_left, own_weight, *walked, decayed: bool = True, **fused):
        # Every kernel walks the packed rows, each document from its own memory, its values read once with
        # the skip's (`_read_once`). Without the delta rule the template takes the skip, its values' gradient
        # summed with the recurrence's before it rounds once (`chunk_forward.forward`), not each rounded to
        # the values' dtype apart, which loses the values' gradient the portable math's precision. A template
        # run given an epilogue (`fused`) returns its output normed.
        carried = None if walking is None else walking.carrying(*walked)
        wide, own = _read_once(value, work)
        # A token's reading update its last laid one (`_laid`), which the portable math alone reads where it
        # walks an unforked, unturned call; every other kernel's output its updates' all.
        strided = stride > 1 and kernel == 'xla' and carried is None and turn is None
        reading = slice(stride - 1, None, stride) if strided else slice(None)
        if g.ndim == 1 and kernel != 'mosaic_gpu':
            g = jnp.broadcast_to(g, value.shape[:3])
        on_template = kernel == 'mosaic_gpu' and not hooks.delta
        if kernel in ('fla', 'rime'):
            ported = functools.partial(_ported_rule, kernel, decayed=hooks.decay != 'none',
                                       max_segments=max_segments, scale=scale, wide=wide_out,
                                       decay_bound=decay_bound, erase=(erase_left, correction),
                                       delta=hooks.delta, state_read=_read_state(hooks))

            def ported_launch(q, k, v, decay, write, memory, starts, firsts, skip, table):
                del skip  # Added after, as the ports' launches take none.
                return ported(q, k, v, decay, write, memory, starts, firsts, forked=table)

            # A turned call's documents each in its own frame (`_turned_or_plain`), Rime's launches unturned.
            out, final = _turned_or_plain(ported_launch, query, key, own, g, beta, state, None, turn,
                                          starts=starts, firsts=firsts, forked=carried, scale=scale,
                                          group=hooks.group)
            if own_weight is not None:
                # Rime's launches read the state before the update; its own write's weight is added after,
                # `((q own beta k) . 1) v`, each value head's queries and keys its key head's.
                heads = value.shape[2]
                q, k = (jnp.repeat(x.astype(work), heads // x.shape[2], axis=2) for x in (query, key))
                strength = jnp.sum(q * own_weight.astype(work) * beta.astype(work)[..., None] * k, axis=-1)
                out = out.astype(work) + (scale * strength)[..., None] * wide
        else:
            if kernel == 'mosaic_gpu':
                launch = functools.partial(template_rule, apart=hooks.apart, delta=hooks.delta,
                                           bound=hooks.inverse_bound, wide=False if fused else fused_wide,
                                           reads=_transition(hooks, correction)[1], decayed=decayed,
                                           unit_write=values_gated, **forms, **fused)
            elif kernel == 'tpu':
                query, key = query.astype(work), key.astype(work)
                if carried is not None and carried.entry is not None:
                    carried = dataclasses.replace(carried, entry=tuple(t.astype(work) for t in carried.entry))
                launch = functools.partial(_tpu_unrated_launch, scale=scale, chunk_size=chunk_size,
                                           work=work, apart=apart)
            else:
                launch = functools.partial(_portable, hooks, chunk_size, scale=scale, dtype=work,
                                           own=own_weight,
                                           correction=correction, across=across,
                                           erase_left=erase_left, readout_stride=stride if strided else 1)
            values = own if kernel == 'mosaic_gpu' else wide
            out, final = _turned_or_plain(launch, query[:, reading] if strided else query, key, values,
                                          g, beta, state, skip if on_template else None, turn,
                                          starts=starts, firsts=firsts, forked=carried,
                                          scale=scale, group=hooks.group)
            if fused:
                return out, final
        if not on_template:
            out = recurrence.skipped(hooks, out, wide[:, reading], {'skip': skip}, work)
        # Each token's output its last update's (`_laid`), where its kernel read every update.
        out = out if strided or stride == 1 else out[:, stride - 1::stride]
        return out.astype(work if fused_wide else operand), final

    operands = (query, key, value, g, beta, skip, state, starts, firsts, given.get('turn'), correction,
                given['value_decay'].astype(work) if hooks.value_decay else None, erase_left,
                given.get('own') if hooks.own_weight else None)
    walked = () if forked is None else forked.walked
    kernel_of = GATED_DELTA.bound(product_kernel)
    if normed is None:
        chosen = kernel_of if taken is None else functools.partial(_forward_as, taken, kernel_of)
        # The skip's `D` (operand 5) is the call's parameter.
        return _per_product(chosen, run, *operands, *walked, parameters=(5,), decay=3)
    # The norm in the launch where no kernel is named for it: a call naming its gated norm's kernel
    # (`dew.kernels.use(rms_norm=...)`) runs that kernel after the launches.
    fuses = (not hooks.skip and given.get('turn') is None and dtype == operand and narrow
             and forced(Choice.RMS_NORM) is None)
    return _normed(hooks, normed, kernel_of, run, product_kernel, operands, walked, given['z'],
                   given['weight'], work=work, dtype=dtype, fuses=fuses)


def _shaped(*arrays) -> tuple:
    """Each of `arrays` as its shape, dtype and weak type (`jax.ShapeDtypeStruct`), None as None: what a
    selector reads of an operand, which a span's identity states (`derivatives._span_key`). Closing over the
    operands themselves (values of the trace in progress), the kernels' rule's spans were traced again at
    every call, transform and plan of a recurrence (row 16954)."""
    return tuple(None if x is None else
                 jax.ShapeDtypeStruct(x.shape, x.dtype, weak_type=jax.typeof(x).weak_type) for x in arrays)


def _ported_case(hooks: recurrence.Hooks, shaped: tuple, options: dict, product: str, *,
                 decayed: bool = True, **fused) -> "PortCase":
    """`_on_kernels`' call's case for `product` (`port_case`), from its operands' shapes `shaped` (`_shaped`:
    `(query, key, value, g, beta, state, starts, firsts, skip, turn, reads)`) and its `options`; an
    epilogue's (`fused`: its norm, gate and weight) at its output as the operands' own."""
    query, key, value, g, beta, state, starts, firsts, skip, turn, reads = shaped
    if fused:
        options = dict(options, wide=False)
    return port_case(query, key, value, g, beta, state, starts, bound=hooks.inverse_bound, product=product,
                     delta=hooks.delta, decayed=hooks.decay != 'none', decay_grad=decayed, skip=skip,
                     firsts=firsts, turns=hooks.turns, turn=turn, reads=reads, erase=hooks.erase,
                     state_read=_read_state(hooks), **options, **fused)


def _read_state(hooks: recurrence.Hooks) -> tuple[str, int]:
    """The state each query reads as Rime's chunked launches name it (`composites.chunked.READOUTS`, with its
    group's tokens): after its token's update, before it (`Hooks.reads` 'before', RWKV6's), or apart from each
    group's writes (`Hooks.group`, Mamba-3's); an own write's weight (`Hooks.own_weight`) is added after."""
    if hooks.reads == 'before':
        return ('before', 1)
    if hooks.reads == 'apart':
        return ('apart', hooks.group)
    return ('after', 1)


def _decided_forward(case_of: Callable[..., "PortCase"], only: str | None) -> str | None:
    """The forward's kernel of a call asked for one kernel's (`_on_kernels`' `only`), decided once unreported
    and published where it is that kernel, else `_Untaken`; None where no kernel was asked for."""
    if only is None:
        return None
    route = decided(GATED_DELTA, case_of('forward'))
    if route.kernel != only:
        raise _Untaken(only)
    return generation.published(route).kernel


def _forward_as(forward: str, kernel_of: Callable[..., str], product: str, **held) -> str:
    """`kernel_of(product)`, the forward's kernel `forward`, decided already (`_decided_forward`)."""
    return forward if product == 'forward' else kernel_of(product, **held)


def _normed(hooks: recurrence.Hooks, norm: norms.OutputNorm, kernel_of: Callable[..., str], run,
            product_kernel, operands: tuple, walked: tuple, gate, weight, *, work, dtype, fuses: bool,
            parameters: tuple = (5,), decay: int | None = 3, recurrent: tuple = (0, 1, 2, 3, 4, 6)):
    """`_on_kernels`' call whose output leaves through the epilogue's gated norm `norm` (`hooks.output`): the
    recurrence on its kernels (`_per_product`), its output named as the recurrence's
    (`residuals.recurrence_output`), normed after the launches outside their rule (`recurrence.normed`),
    placed as the launch places it, so a remat rung keeps that one array and forms the norm again. Where no
    derivative is taken, the forward's output launch takes the norm where the call `fuses` it, its plan holds
    it and its gate and weight vary where the recurrence does. In the rule in training a rung kept the normed
    output beside the output the norm read (the gate scales after the norm, so the norm's gradient takes the
    latter): 3.42 GiB a GPU of Qwen3.5-4B's two-device step (row 14433). `parameters`, `decay` and
    `recurrent` (the operands the recurrence varies with) are `_on_kernels`' by default."""
    def through(out, gate, weight):
        read = recurrence_output(out.astype(norm.read_in or work))
        normalized = recurrence.normed(hooks, read, {'z': gate, 'weight': weight}, work, dtype=dtype,
                                       axes=HEADS)
        return placed_like(normalized, out)

    # The forward's kernel chosen once, its route reported once, whichever rule traces it.
    forward = kernel_of('forward')
    chosen = functools.partial(_forward_as, forward, kernel_of)

    def apart(operands, walked, gate, weight):
        out, final = _per_product(chosen, run, *operands, *walked, parameters=parameters, decay=decay)
        return through(out, gate, weight), final

    def fits() -> bool:
        try:
            return product_kernel('forward', normed=norm, gate=gate, weight=weight) == 'mosaic_gpu'
        except KernelRefused:
            return False

    # Only the template's forward fuses the norm: another forward's route plans no fused call.
    if not (fuses and forward == 'mosaic_gpu'
            and varying(gate, weight) <= varying(*(operands[index] for index in recurrent)) and fits()):
        return apart(operands, walked, gate, weight)

    def alone(operands, walked, gate, weight):
        return run(forward, *operands, *walked, normed=norm, gate=gate, weight=weight)

    # The fused launch bound to its meaning, the launches then the norm apart (`derivatives.bind`): every
    # order, forward mode among them, differentiates `apart`, whose value a differentiated call takes too,
    # so the recurrence runs once there (`Realization.differentiated_meaning`).
    return bind(Statement("test_the_chunked_op_holds_every_order", meaning=apart),
                Realization(alone, kind=KernelGlue(), differentiated_meaning=True))(operands, walked, gate,
                                                                                    weight)


def _transition(hooks: recurrence.Hooks, correction) -> tuple[bool, jax.Array | None]:
    """Whether a call's transition is its own (`PortCase.transition`), and the reads its keys erase along
    where the template takes them (`Hooks.erase` 'read' of reads declared unit, `Hooks.unit_reads`,
    `chunk_forward.forward`'s `reads`, the laid correction's reader negated): undeclared, a transition."""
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
    `dtype`, the keys' width (`key_width`), its heads' shape: key heads, value heads and the values' width
    (`heads`), the recurrence template's implementations bound to the call (`call`, `templates.base.Call`;
    None where the caller asks of the port alone), the instruction family of the device it runs on
    (`family`, `targets.family`; None off a GPU or TPU) and its generation (`device`, the cells' key), and the
    product it is selected for (`product`:
    'forward' where no gradient is taken, 'training' where one is, `_per_product`), and the recurrence's
    form: whether it is the delta rule (`delta`) and decays (`decayed`), the largest entry of its chunk
    inverse the form proves (`bound`, `recurrence.Hooks.inverse_bound`; None where it proves none), whether
    its decay is a key dimension's
    (`per_key`), whether its documents enter earlier documents' finals (`forked`, `Chunk.loads`), and
    whether its readout reads the state after its token's update alone (`readout`: `Hooks.reads` 'after'
    and no `Hooks.own_weight`) or after it less its group's writes (`apart`, the group's tokens: 'apart',
    which the template forms and no port's kernels do; zero where it does not), the key pairs its state
    turns (`turns`, `Hooks.turns`), and whether its transition is other than the delta rule's own beside a
    decay along the keys (`transition`: `Hooks.erase` past 'tied', or `Hooks.value_decay`), and whether its
    keys erase along reads of their own (`reads`: `Hooks.erase` 'read' under a decay a head, the template's
    alone, `chunk_forward.forward`'s `reads`); its heads' shape
    on a launch's shard (`heads`: key heads, value heads and the values' width)."""

    varying: bool
    dtype: np.dtype
    key_width: int
    heads: tuple[int, int, int]
    call: base.Call | None = None
    family: str | None = None
    device: str | None = None
    product: str = 'forward'
    delta: bool = True
    decayed: bool = True
    bound: float | None = None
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
    state_read: tuple[str, int] = ('after', 1)
    """A shard's rows and tokens (`tokens`), its packed rows' documents bound (`segments`; None, its rows'
    tokens in turn), whether its caller reads its output wider than the operands (`wide`), its erase
    (`erase`, `Hooks.erase`: a read's and an untied one's laid tokens correct their keys' writes along reads
    of their own, `_erases_laid`), a forked call's table of memories where each document enters one slot
    of it (`slots`: its given memories, the held its documents leave, its documents and whether each adds its
    entry write; None unforked, or where a document enters more, an added slot or a turn), and the state each
    query reads (`state_read`, `_read_state`'s): what Rime's launches take and plan at (`RIME_DELTA`)."""

    @property
    def widest(self) -> int:
        """The widest keys the port takes in the call's dtype."""
        return fla_gdn.WIDEST_KEYS if self.dtype.itemsize == 2 else fla_gdn.WIDEST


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


@dataclasses.dataclass(frozen=True)
class ChannelCase:
    """A channel walk's call as its selector reads it: varying operands, dtype, channels and device family."""

    varying: bool
    dtype: np.dtype
    channels: int
    family: str | None

    @staticmethod
    def selector(choice: Choice, operands: str, row: str) -> Op["ChannelCase"]:
        needs: tuple[Requirement[ChannelCase], ...] = (
            _varying(),
            Requirement('gpu', lambda case: case.family is not None,
                        "no GPU of an instruction family the template's bundles cover: off one the template "
                        "interprets, as the CPU suite runs it where a call names it", row=INHERENT,
                        kind='measured'),
            Requirement('dtype', lambda case: case.dtype in (jnp.bfloat16, jnp.float16, jnp.float32),
                        lambda case: f"{case.dtype} {operands}; the kernels take 16-bit and fp32 ones",
                        row=INHERENT),
            Requirement('channels', lambda case: case.channels % block_scan.THREADS == 0,
                        lambda case: f"{case.channels} channels, no whole number of a warpgroup's "
                                     f"{block_scan.THREADS}", row=row),
        )
        return Op(choice, (Kernel('mosaic_gpu', needs), Kernel('xla', (), generic=True, portable=True)))

    @classmethod
    def kernel(cls, op: Op["ChannelCase"], dtype, x, *operands) -> str:
        from .templates import bundles

        family = None
        if generation.backend() == 'gpu':
            device = generation.device_generation()
            if bundles.of(device, dtype) is not None:
                family = targets.family(device)
        return select(op, cls(bool(varying(x, *operands)), jnp.dtype(dtype), x.shape[-1], family)).kernel


def upstream_precision(dtype) -> bool:
    """Whether the run's declaration (`dew.nn.precision_values.effective_precision`) admits the upstream's
    products (fla's and mamba_ssm's Triton dots, on a GPU) for a call in `dtype`: a 16-bit call's, exact with
    fp32 sums, where the declaration takes those (`exact_products`); an fp32 call's, TF32, at no more than the
    default. Where it does not, no run of the upstream computes at the declared precision: the port hands the
    call over (`_port_precision`), and a test's oracle is the recurrence a token at a time (testing.md)."""
    dtype = jnp.dtype(dtype)
    if dtype.itemsize == 2:
        return exact_products(None, dtype)
    return asks_default_precision(None, configured=True)


def _port_precision(case) -> bool:
    """Whether the run's declaration admits a port's products for a call of `case.dtype`, or Rime's chunked
    launches', which multiply as the upstream does (16-bit operands whole into fp32 sums, fp32 ones in TF32)
    (`upstream_precision`). Off a CUDA GPU (`cuda_at_least(8, 0)`) the port's kernels interpret and Rime's
    launches lower to their meaning, their products exact under any declaration (`fla_gdn._dot`'s `exact`:
    an fp32 product summed in float64 and rounded once)."""
    return not cuda_at_least(8, 0) or upstream_precision(case.dtype)

_PORT_PRECISION = ("a product precision the run declares that the port's products, or Rime's chunked "
                   "launches', do not compute: above the default for fp32 operands, whose products they take "
                   "in TF32, or a dot algorithm that narrows 16-bit ones")


READOUT_HANDOFF = ("a readout of the state entering its token, weighing its token's own write "
                   "(`recurrence.Hooks.reads`, `Hooks.own_weight`: RWKV6's), or apart from its group's "
                   "writes (Mamba-3 MIMO's) where the template's mainloop forms none (`Hooks.apart`: under "
                   "a decay a key dimension, the delta rule or an own weight; the port's kernels form none "
                   "apart), which the portable math's forms derive (`scan.Scan.reads`)")
"""Why a kernel of the chunked op hands a call of another readout over to the portable math."""

TURN_HANDOFF = ("a state that turns its key pairs (`recurrence.Hooks.turns`: Mamba-3's rotating basis), "
                "which the template's and the portable math's turned wrapper takes "
                "(`templates.recurrence.turned`) and the port's kernels do not")
"""Why a port's kernel hands a turned call over to the portable math."""



TRANSITION_HANDOFF = ("an erase of its own or a decay along the values (`recurrence.Hooks.erase`: GDN-2's, "
                      "Comba's, RWKV7's or Oja's; `Hooks.value_decay`: two-sided GLA's), whose chunk forms "
                      "the portable math derives from its token update (`scan.derive_scan`) and neither "
                      "the port's kernels nor the template's mainloop form")
"""Why a kernel of the chunked op hands a call of another transition over to the portable math."""


PORT_FORKED = Refusal('forked', "a forked call, whose documents enter earlier documents' finals of the same "
                      "call (`Chunk.loads`): the port runs a call's documents as sequences of their own in "
                      "parallel (fla's varlen), which no document's memory can wait on", row=INHERENT)
"""Why fla's port takes no forked call, inherently: its documents run in parallel."""

SSD_PORT_FORKED = Refusal('forked', "a forked call (`Chunk.loads`), whose documents take their memories up "
                          "mid-chunk, where mamba_ssm's state passing takes a memory at a sequence's first "
                          "chunk alone: the template and the portable math walk it", row=INHERENT)
"""Why mamba_ssm's port takes no forked call, inherently: it takes memories at chunks' edges alone."""

READS_HANDOFF = ("an erase along reads of its own (`recurrence.Hooks.erase` 'read': the preconditioned delta "
                 "rules'), whose system and weights the template forms from them and fla's kernels do not")

TRANSITION: Requirement[PortCase] = Requirement('transition', lambda case: not case.transition,
                                                TRANSITION_HANDOFF, row=INHERENT, kind='handoff')
"""A call of a transition of its own handed to the portable math before any kernel's needs are asked: a
kernel a call names refuses no such call (`selection`'s order)."""

PORT_SUPPORTS: tuple[Requirement[PortCase], ...] = (
    TRANSITION,
    Requirement('reads', lambda case: not case.reads, READS_HANDOFF, row=INHERENT, kind='handoff'),
    Requirement('gated', lambda case: case.delta and case.decayed,
                "a recurrence other than the gated delta rule, which the rule's kernels run (fla's "
                "chunk_gated_delta_rule and chunk_kda, the template's delta-rule mainloop): no delta rule (a "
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

def _trains(call: base.Call | None) -> bool:
    """Whether the recurrence template's gradient runs the call (`Mosaic.trains`)."""
    from .templates.recurrence import template

    if call is None or not call.eligible('mosaic_gpu'):
        return False
    implementation, bound = call.bound['mosaic_gpu']
    assert isinstance(implementation, template.Mosaic)
    return implementation.trains(bound, call.target)


class Templated(Protocol):
    """A case the recurrence template's requirements read (`TEMPLATE_SUPPORTS`): the template's
    implementations bound to the call (`call`), the instruction family of the device it runs on (`family`,
    None off a GPU or TPU), the product it is selected for (`product`), the operands' `dtype`, and whether the
    readout reads the state after its token's update alone (`readout`) or after it less its own write
    (`apart`)."""

    @property
    def call(self) -> base.Call | None: ...

    @property
    def family(self) -> str | None: ...

    @property
    def product(self) -> str: ...

    @property
    def dtype(self) -> np.dtype: ...

    @property
    def readout(self) -> bool: ...

    @property
    def apart(self) -> int: ...

    @property
    def turns(self) -> int: ...


TEMPLATE_SUPPORTS: tuple[Requirement[Templated], ...] = (
    # The measured device first: off a GPU or TPU the automatic route refuses here, before the launch's
    # eligibility fits a target's configs (18 fits a decision on the CPU, 0.86 of its 0.87 s, row 6740); a
    # call naming the template passes it (`selection`'s forcing) and reaches its eligibility interpreted.
    Requirement('device', lambda case: case.family is not None,
                "no GPU or TPU of an instruction family the template's bundles cover (a CPU, or a GPU of "
                "none, a Turing's): off them the mainloop runs interpreted where a call names it",
                row=INHERENT, kind='measured'),
    Requirement('launch', lambda case: case.call is not None and case.call.eligible('mosaic_gpu'),
                "the recurrence template's launches take no call of these dtypes or widths, or no config "
                "fits this device or holds in its compiles (each spilling, the start's misses name them), "
                "or no Mosaic bundle claims its instruction family", row='ledger 17163'),
    Requirement('backward', lambda case: case.product != 'training' or _trains(case.call),
                "a gradient the template's fast backward leaves to the portable math, no recording holding "
                "its form (`mainloop_backward.fast_backward_form`): an fp32 decay a key dimension in three "
                "bf16 parts, an fp16 call without the delta rule, a decay a key dimension without it (but "
                "RWKV6's, `chunk_forward.erased`), or a bf16 unrounded call with a wide fp32 output; or "
                "launches past the device's registers or shared memory at its tiles "
                "(`template.backward_holds`)", row='ledger 17164'),
    Requirement('precision', lambda case: exact_products(None, case.dtype),
                "a dot algorithm the run declares that narrows the operands' products (TF32's, bf16 parts of "
                "an fp32 product), which the template's whole products (its accurate parts, or a 16-bit "
                "operand's own) do not compute; it rounds an fp32 product at the default alone, under the "
                "run's fast forms (`fast_rounding`)", row=INHERENT, kind='handoff'),
    Requirement('readout', lambda case: case.readout or case.apart > 0, READOUT_HANDOFF, row=INHERENT,
                kind='handoff'),
)
"""What the recurrence template's Mosaic GPU mainloop (`templates.recurrence.template.Mosaic`) needs of a
call under either selector (`GATED_DELTA`, `SCAN`): its own launches' call (`Template.eligible`: dtypes,
widths, a bundle for the device's family, a config that fits), a GPU, and for
a training product its fast backward (`Mosaic.trains`; the rule's gradient takes no other, row 1926)."""

def _unrated(case: PortCase) -> bool:
    """Whether `case` is an unrated scalar-decay scan without the delta rule (Mamba-3's turned calls, an
    unrated scan), the TPU Pallas scan's own (`TPU_PORT_SUPPORTS`)."""
    return not case.delta and case.decayed and not case.per_key


MOSAIC_SUPPORTS: tuple[Requirement[PortCase], ...] = (
    TRANSITION, _varying(),
    # On a TPU the Pallas scan keeps the unrated scans' forwards it takes, each of its requirements read (its
    # chunk's too, row 16596), and the template trains them: a v5e forwarded Mamba-3's SISO layer (mamba_ssm's
    # defaults, 64 heads of 64, state 128, 2048 tokens) on the scan in 6.33 ms against the template's 6.46,
    # and trained it on the template in 19.17 ms against the scan's 101.85, whose gradient is the portable
    # math's (REC-tputheme-v5e1-081dcb1f, row 17160).
    Requirement('tpu scan', lambda case: case.product == 'training' or TPU_PORT.refused(case) is not None,
                "an unrated scalar-decay scan's forward on a TPU (Mamba-3's) the TPU's Pallas scan takes "
                "(`TPU_PORT`): it forwarded Mamba-3's SISO layer on a v5e in 6.33 ms against the template's "
                "6.46", row='ledger 7940', kind='measured'),
    *TEMPLATE_SUPPORTS)
"""What the recurrence template needs of a delta rule's call: the port's placement (a Pallas call's results),
and `TEMPLATE_SUPPORTS`, a forked call's (`Chunk.loads`) as another's, its walk keeping the call's table, in
every form its mainloop implements, the delta rule with a decay or without one and the forms without the
delta rule alike (row 1963: the port's 'gated' form was the template's too), but on a TPU the forward of an
unrated scan the TPU's Pallas scan takes, whose training it takes."""

MOSAIC = Kernel('mosaic_gpu', MOSAIC_SUPPORTS)

TPU_PORT_SUPPORTS: tuple[Requirement[PortCase], ...] = (
    TRANSITION,
    Requirement('reads', lambda case: not case.reads, READS_HANDOFF, row=INHERENT, kind='handoff'),
    Requirement('unrated_scan', _unrated,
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

RIME_SUPPORTS: tuple[Requirement[PortCase], ...] = (
    TRANSITION,
    _varying(),
    Requirement('precision', _port_precision, _PORT_PRECISION, row=INHERENT, kind='handoff'),
    _rime_forms(),
    Requirement('form', lambda case: ((not case.delta or case.erase in ('tied', 'read', 'untied'))
                                      and (not case.forked or case.slots is not None)),
                "a form other than the delta rule's erase along its keys or along reads of its own (a read "
                "erase's, an untied one's laid tokens), or the linear rule's write at its gate, beside a "
                "decay along the keys, read after the update, before it or apart from a group's writes, its "
                "state turned or not, of documents each entering one slot of a table of memories (no entry "
                "write, added slot or turn): Rime's chunked launches compute those", row=INHERENT,
                kind='handoff'),
    Requirement('wide', lambda case: not case.wide,
                "an output its caller reads wider than the operands, which Rime's output launch writes in "
                "the tokens' dtype", row=INHERENT, kind='handoff'),
)
"""What Rime's chunked delta rule needs of a call (`rime_delta.rule`): products at the run's declared
precision under its fast forms, the form its launches compute and an output in the tokens' dtype; Rime's own
planner admits the rest at the call's operands (`_rime_delta_plan`)."""


def _rime_delta_plan(case: PortCase, sm: str) -> bool:
    """Whether Rime's own planner takes every launch of the call's product at its shard's operands
    (`composites.planned`, as XLA's pass plans them): the forward's, and the backward's where it trains; a
    turned call's queries and keys a value head's each (`_turned_or_plain`)."""
    _, value_heads, width = case.heads
    heads = (value_heads, value_heads, width) if case.turns else case.heads
    return _rime_delta_planned(case.dtype, case.key_width, heads, case.tokens, case.segments,
                               per_key=case.per_key if case.decayed else None,
                               reads=case.delta and case.erase in ('read', 'untied'),
                               training=case.product == 'training', slots=case.slots, delta=case.delta, sm=sm,
                               state_read=case.state_read)


@functools.lru_cache(maxsize=256)
def _rime_delta_planned(dtype, key_width: int, heads: tuple[int, int, int], tokens: tuple[int, int],
                        segments: int | None, *, per_key: bool | None, reads: bool, training: bool,
                        slots: tuple[int, int, int, bool] | None, delta: bool, sm: str,
                        state_read: tuple[str, int] = ('after', 1)) -> bool:
    """`_rime_delta_plan` of a call's shapes, a forked call's table of memories its `slots`, the delta rule's
    or the linear rule's (`delta`), each query reading the state `state_read` names."""
    from dew._rime import composites as _rime_composites

    (key_heads, value_heads, value_width), (batch, length) = heads, tokens
    keys = jax.ShapeDtypeStruct((batch, length, key_heads, key_width), dtype)
    values = jax.ShapeDtypeStruct((batch, length, value_heads, value_width), dtype)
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

    def launches(query, key, value, g, beta, state, starts, reads, firsts, loads, stores, entries):
        def ruled(query, key, value, g, beta, state, reads, entries):
            return rime_delta.local_rule(query, key, value, g, beta, state, starts, reads, firsts, loads,
                                         stores, entries, segments=segments, scale=key_width ** -0.5,
                                         held=held, delta=delta, readout=state_read)
        operands = (query, key, value, g, beta, state, reads, entries)
        if not training:
            return ruled(*operands)
        return jax.vjp(ruled, *operands)[1](ruled(*operands))

    with _rime_composites.planned(sm) as verdicts:
        jax.eval_shape(launches, keys, keys, values, g, scalars, state, starts, keys if reads else None,
                       forks, forks, forks, entries)
    return bool(verdicts) and all(reason is None for _, reason in verdicts)


RIME_DELTA = rime_kernel(RIME_SUPPORTS, _rime_delta_plan,
                         "Rime's chunked launches' planner refuses the call on this target")

GATED_DELTA: Op[PortCase] = Op(Choice.GATED_DELTA_RULE,
                               (RIME_DELTA, MOSAIC, FLA_PORT, TPU_PORT,
                                Kernel('xla', (), generic=True, portable=True)))
"""The delta rule's selector: the first of its kernels that takes the call, by what each takes (no table of
GPUs or cells: the B200's two gated delta net forward cells, the last a receipt gave the port, retired once
the template's forward launches ran Qwen3.5-27B's in 322 us against the port's 390, row 17163): the
recurrence template at its derived tiles, on a GPU or a TPU core (`_template_device`), else the port on any
GPU Dew's Triton kernels run on, else the TPU Pallas scan for unrated scalar-decay calls' forwards (Mamba-3
turned calls on TPU, row 7940, which the template leaves it there, training them itself: row 17160), else
the template's plain-JAX mainloop
(`xla_mainloop`), the forms derived from the token update."""

RESET = "first"
"""The derived rule's reset operand (`scan.Scan.reset`): a packed document's first tokens."""


@dataclasses.dataclass(frozen=True)
class Tiles:
    """The plain-JAX mainloop's config (`xla_mainloop`): its walk's chunk of `chunk` tokens."""

    chunk: int


def _grouped(query, key, value, dtype):
    """A derived walk's output dtype (the operands' where `dtype` is None), its working dtype (at least
    fp32), and `query` and `key` in `work`, repeated over the value heads each key head serves: widened
    before repeating so reverse mode sums a key head's value-head gradients in `work` and rounds once to the
    input dtype (row 14093)."""
    dtype = jnp.result_type(query, key, value) if dtype is None else jnp.dtype(dtype)
    work = at_least_fp32(jnp.result_type(query, key, value))
    group = value.shape[2] // key.shape[2]
    if group > 1:
        query, key = (jnp.repeat(x.astype(work), group, axis=2) for x in (query, key))
    return dtype, work, query, key


def _chunked(named: dict, starts, chunk_size: int, work) -> dict:
    """A derived walk's operands (`_walk`): each of `named`'s `[B, S, H, ...]` in `work`, padded with tokens
    that leave the memory as it was and laid out `[B, H, chunks, C, ...]`; where `starts` `[B, S]` is
    given, each head's tokens' resets (`RESET`) where their row's document starts, a padded token starting
    none."""
    rows, length, heads = next(iter(named.values())).shape[:3]
    chunks = -(-length // chunk_size)
    padded = chunks * chunk_size - length

    def laid(x):
        x = jnp.pad(x, [(0, 0), (0, padded)] + [(0, 0)] * (x.ndim - 2))
        x = jnp.moveaxis(x, 2, 1)
        return x.reshape(rows, heads, chunks, chunk_size, *x.shape[3:])

    operands = {name: laid(x.astype(work)) for name, x in named.items()}
    if starts is not None:
        operands[RESET] = laid(jnp.broadcast_to(starts[:, :, None], (rows, length, heads)))
    return operands


def xla_mainloop(config: Tiles, query, key, value, g, beta, state=None, starts=None, *,
                 scale: float, delta: bool, dtype=None, bound: float | None = None,
                 forked: Forked | None = None, reads: Reads = 'after', own=None, group: int = 1,
                 correction=None, erase_left=None, across=None, values_read: bool = False, coupled=None,
                 readout_stride: int = 1):
    """The recurrence template's plain-JAX mainloop: the recurrence over `config.chunk`-token chunks by the
    forms derived from its token update (`dew.algebra.scan`, the compact
    WY form and its prefix derived, not written; each chunk's work that reads no memory at once, the memory's
    carry alone in sequence): each value head's update `h = D h - beta k (k^T D h) + beta
    k v^T` with the delta rule (`recurrence.update`'s), `h = D h + beta k v^T` without it, `D = exp(g)` a
    head's or each key's own, read `scale q^T h`; `(output, final memory)`, computed in at least fp32
    (`work`), the output in `dtype` (the queries', keys' and values' common dtype where None, as the port
    returns it; a caller's epilogue passes its working dtype, unrounded) and the memory in `work`, the memory
    entering `state` (zero where None). A length off the chunk grid is padded with tokens that leave the
    memory as it was (zero keys and write gates, a unit decay). `starts` `[B, S]`, where given, marks packed
    documents' first tokens, each entering a zero memory (the forms' reset, `scan.Scan.reset`). A forked call
    (`forked`, `Chunk.loads`) walks its documents in place, each taking its memory up at its first token from
    its table, `state` `[B, S', Hv, Dk, Dv]`'s given ones then those documents store at their last tokens
    (`_walk`), the final memory the row's last. `bound`,
    the layer's write gate's largest where its keys are of unit norm (`recurrence.Hooks.inverse_bound`), is
    the declaration's range facts (`scan.Scan.ranges`). The readout reads the memory entering its token where
    `reads` is 'before' (`recurrence.Hooks.reads`), or after its decay apart from every write of its `group`
    where 'apart' (`scan.Scan.group`: Mamba-3's ranks), and `own` `[Hv, Dk]`, where given, weighs the token's
    own write in it (`Hooks.own_weight`), each head's given every chunk. A turned call's turns are its
    wrapper's (`templates.recurrence.turned`), which launches this unturned. `correction` `[B, S, Hv, Dk]`,
    where given, reads each token's correction of the decayed memory in place of its keys, `h = D h + beta k
    (v + c^T D h)^T` (an untied erase's laid tokens, `_erases_laid`), or with `erase_left` `[B, S, Hv, Dk]`
    each token's erase along it of the memory it enters beside its write, `h = D h + a (c^T h)^T + beta k v^T`
    (an additive erase's); `across` `[B, S, Hv, Dv]`, where
    given, decays the memory along its values too, `h = D h E + beta k v^T`, `E = exp(across)` (two-sided
    GLA's, `recurrence.Hooks.value_decay`); `values_read` reads the memory along its values (`h scale
    q`: Oja's rule's transposed memory, `_portable`); and `coupled` `(p [B, S, Hv, Dk], log_mu [B, S, Hv])`,
    where given, is a coupled momentum's erase keys and log decay (`recurrence.Hooks.coupled`), the memory a
    pair `[B, Hv, 2, Dk, Dv]` (`_delta_forms` with momentum `p`). Where `readout_stride` passes one (a token's
    updates laid in turn, `_laid`), every `readout_stride`-th update reads (`scan.Scan.readout_stride`): the
    queries are the reading updates' alone, `[B, S / readout_stride, H, Dk]`, and so is the output, the
    chunk a whole number of reads, no readouts formed for the other updates; an unforked call's alone.
    """
    if readout_stride > 1 and (forked is not None or config.chunk % readout_stride
                               or query.shape[1] * readout_stride != value.shape[1]):
        raise ValueError(f"a walk reading every {readout_stride}-th update takes an unforked call's queries "
                         f"one a read, in chunks of whole reads, not {query.shape[1]} queries of "
                         f"{value.shape[1]} updates in chunks of {config.chunk}{' forked' if forked else ''}")
    dtype, work, query, key = _grouped(query, key, value, dtype)
    rows, length, heads, columns = value.shape
    tokens = None
    if forked is not None:
        # Each document's first token a reset of the chunk's own forms, its memory taken up there.
        tokens = forked.tokens(length)
        starts = tokens[0] >= 0
    width = key.shape[-1]
    given = {"k": key, "v": value, "g": g, "beta": beta, "c": correction, "a": erase_left, "e": across}
    if coupled is not None:
        given["p"], given["mu"] = coupled
    tokens_by_name = {name: x for name, x in given.items() if x is not None}
    # Queries follow the updates unless a single read spans several updates.
    if readout_stride == 1:
        tokens_by_name["q"] = query
    operands = _chunked(tokens_by_name, starts, config.chunk, work)
    if readout_stride > 1:
        operands["q"] = _chunked({"q": query}, None, config.chunk // readout_stride, work)["q"]
    if own is not None:
        # Each head's weight every chunk, as the walk maps a row's and head's chunks.
        chunks = operands["q"].shape[2]
        operands["own"] = jnp.broadcast_to(own.astype(work)[None, :, None], (rows, heads, chunks, width))
    transition = _Transition.of(operands, delta=delta, scale=scale, bound=bound, reads=reads, group=group,
                                values_read=values_read, readout_stride=readout_stride)
    varying = jax.tree.leaves((operands, None if forked is None else
                               (tokens, forked.entry, forked.adds, forked.turning)))
    if tokens is not None and forked is not None and state is not None:
        # The table's given memories `[B, Hv, S', Dk, Dv]`, each token's load, store and document
        # `[B, Hv, chunks, C]` (a padded token none), each document's added slot where the call gives them,
        # the entry write's operands each value head's, where the call gives one, and a turned call's load
        # rotation each value head's `[B, Hv, D, A]` (`Forked.turning`).
        adds = () if forked.adds is None else (
            jnp.broadcast_to(forked.adds[:, None], (rows, heads, forked.adds.shape[1])),)
        walked = (varying_like(jnp.moveaxis(state.astype(work), 1, 2), *varying),
                  *(_headed_tokens(x, fill, heads, config.chunk) for x, fill in zip(tokens, (-1, 0, 0),
                                                                                  strict=True)),
                  *adds,
                  *(() if forked.entry is None else _headed_entry(forked.entry, heads, work, *varying)),
                  *(() if forked.turning is None else
                    (varying_like(jnp.moveaxis(part, 2, 1).astype(work), *varying)
                     for part in forked.turning)))
        walk = _walk_once(transition, recomputed_memory(), setting.context(), held=forked.held,
                          documents=forked.loads.shape[1], added=forked.adds is not None,
                          turned=forked.turning is not None)
        outputs, final = _rows_local(walk, value)(operands, walked)
    else:
        if state is None:
            state = rows_like(jnp.zeros((rows, heads, *transition.state), work), value)
        entering = varying_like(state.astype(work), *varying)
        walk = _walk_once(transition, recomputed_memory(), setting.context())
        outputs, final = walk(operands, entering)
    out = outputs.reshape(rows, heads, -1, width if values_read else columns)
    return jnp.moveaxis(out[:, :, :length // readout_stride], 1, 2).astype(dtype), final


class _Transition(NamedTuple):
    """The update, readout and operand axes determine the portable walk and its derivatives.
    Equal layers and sequence transfers reuse the same declaration and split."""
    names: frozenset[str]
    width: int
    columns: int
    work: jnp.dtype
    per_key: bool
    delta: bool
    scale: float
    bound: float | None
    reads: Reads
    group: int
    values_read: bool
    readout_stride: int

    @classmethod
    def of(cls, operands, *, delta: bool, scale: float, bound=None, reads: Reads = 'after',
           group: int = 1, values_read: bool = False, readout_stride: int = 1):
        keys, values = operands["k"], operands["v"]
        return cls(frozenset(operands), keys.shape[-1], values.shape[-1], keys.dtype,
                   operands["g"].ndim == keys.ndim, delta, scale, bound, reads, group, values_read,
                   readout_stride)

    @property
    def state(self) -> tuple[int, ...]:
        # Coupled momentum carries the memory and its momentum.
        return (*((2,) if "p" in self.names else ()), self.width, self.columns)


@functools.lru_cache(maxsize=FORMS_HELD)
def _delta_forms(form: _Transition):
    """Derive the chunk program from the token update and the typed operands the walk receives."""
    from dew.algebra import SATURATION

    names, scale, bound = form.names, form.scale, form.bound
    reset = RESET in names
    if "p" in names:
        declaration = recurrence_coupled.declaration(
            scale, form.width, form.columns, form.work, reset, bound)
        return scan.derive_scan(declaration, saturation=SATURATION)

    def update(h, q, k, v, g, beta, own=None, c=None, e=None, a=None):
        del q, own
        # The language's exp, which the algebra reads as the decay `exp(z)` and evaluates by `scan._exp`
        # (accurate on every backend): Dew's own on a TPU is a protected span it reads no operation of.
        decayed = jnp.exp(g).reshape(-1, 1) * h
        if e is not None:
            decayed = decayed * jnp.exp(e)[None, :]
        if a is not None:
            # An additive erase reads the state before its decay.
            return decayed + a[:, None] * (c @ h)[None, :] + beta * k[:, None] * v[None, :]
        written = v + c @ decayed if c is not None else v - k @ decayed if form.delta else v
        return decayed + beta * k[:, None] * written[None, :]

    def readout(h, q, k, v, g, beta, own=None, c=None, e=None, a=None):
        del g, c, e, a
        out = scale * (h @ q if form.values_read else q @ h)
        # The token's own write weighed a key (`recurrence.Hooks.own_weight`, no delta rule's correction).
        return out if own is None else out + scale * jnp.sum(q * own * beta * k) * v

    axes = {"q": ("time", "value" if form.values_read else "key"), "k": ("time", "key"),
            "v": ("time", "value"), "g": ("time", "key") if form.per_key else ("time",),
            "beta": ("time",), "own": ("key",), "c": ("time", "key"), "e": ("time", "value"),
            "a": ("time", "key"), RESET: ("time",)}
    declared = {name: axis for name, axis in axes.items() if name in names}
    # Unit keys and a bounded gate give the same bound on overlap by Cauchy-Schwarz.
    ranges: dict[str, float | tuple[float, float]] = {
        name: (-math.inf, 0.0) for name in ("g", "e") if name in names}
    if bound is not None:
        ranges.update(k=1.0, beta=bound, overlap=bound)
    declaration = scan.Scan(update, readout, declared, walked="time", state=(form.state, form.work),
                            reset=RESET if reset else None, ranges=ranges, reads=form.reads,
                            group=form.group, readout_stride=form.readout_stride)
    return scan.derive_scan(declaration, saturation=SATURATION)


@functools.lru_cache(maxsize=FORMS_HELD)
def _walk_once(form: _Transition, recomputed: bool, context: tuple, *, held: int = 0, documents: int = 0,
               added: bool = False, turned: bool = False):
    """Trace once within a layer stack. A split depends on the target and numerics in `setting.context`.
    The portable walk launches no kernel and records no route, so its trace needs no receipt identity."""
    del context
    walked = _walk(_delta_forms(form), form.width, recomputed, held, documents, added, turned)

    @nested
    def recurrence_walk(operands, h):
        return walked(operands, h)

    def run(operands, h):
        with _cache.unrecorded():
            return recurrence_walk(operands, h)

    return run


def _mapped_alike(trees: tuple) -> tuple:
    """`trees`' arrays with the two axes the walk maps (`walk`'s `each`: rows, then heads) placed as the
    first array an Explicit axis splits places them, the rest whole, where one does; else as they are. A
    map takes its mapped axes only where every operand places them alike: a Mamba-2 layer's rows split over
    "data" beside a seed or resets made whole failed its training step in the map (row 15340)."""
    arrays = [x for x in jax.tree.leaves(trees) if jnp.ndim(x) >= 2]
    placed = next(filter(None, map(explicit_spec, arrays)), None)
    if placed is None:
        return trees

    lead = spec_partitions(placed.spec, 2)[:2]

    def alike(x):
        if jnp.ndim(x) < 2:
            return x
        partitions = (*lead, *(None,) * (x.ndim - 2))
        own = explicit_placement(jax.typeof(x))
        spec = P(*partitions) if own is None else with_partitions(own.spec, partitions)
        return jax.sharding.reshard(x, jax.sharding.NamedSharding(placed.mesh, spec))

    return jax.tree.map(alike, trees)


def _rows_local(walk, like):
    """`walk` (`_walk_once`'s, its operands and memories led by `(rows, heads)`) on each device's own rows
    and heads where Explicit axes split `like` (`[B, S, Hv, Dv]`'s axes 0 and 2), else `walk` itself: a
    forked walk's scans seed their table, outputs and memories within its local map without gathering
    independent head shards (`tensor`, row 18743) while preserving untouched-axis reduction metadata
    (`with_partitions`), and checking its varying axes (`varying_like`)."""
    raw = explicit_placement(jax.typeof(like))
    if raw is None:
        return walk
    parts = spec_partitions(raw.spec, like.ndim)
    lead = (parts[0], parts[2])
    mapped_axes = frozenset((*mesh_axes(lead[0]), *mesh_axes(lead[1])))
    if not mapped_axes:
        return walk
    out_spec = mapped_part(with_partitions(raw.spec, lead), mapped_axes)

    def local(operands, walked):
        tree = (operands, walked)

        def target_sharding(x):
            own = explicit_placement(jax.typeof(x))
            spec = P(*lead) if own is None else with_partitions(own.spec, lead)
            return jax.sharding.NamedSharding(raw.mesh, spec)

        shardings = jax.tree.map(target_sharding, tree)
        in_specs = jax.tree.map(lambda s: mapped_part(s.spec, mapped_axes), shardings)
        mapped = jax.shard_map(walk, mesh=raw.mesh, in_specs=in_specs, out_specs=out_spec,
                               axis_names=mapped_axes)
        return mapped(*jax.tree.map(jax.sharding.reshard, tree, shardings))

    return local


def _headed_tokens(x, fill: int, heads: int, chunk: int):
    """A forked call's tokens' ints `[B, S]` (`Forked.tokens`) as a walk takes them, each value head's on its
    chunks `[B, Hv, chunks, C]`, a token padding the last chunk `fill`."""
    rows, length = x.shape
    chunks = -(-length // chunk)
    x = jnp.pad(x, ((0, 0), (0, chunks * chunk - length)), constant_values=fill)
    return jnp.broadcast_to(x.reshape(rows, 1, chunks, chunk), (rows, heads, chunks, chunk))


def _headed_entry(entry, heads: int, work, *varying) -> tuple:
    """A forked call's entry write's operands (`Forked.entry`: `key [B, D, R, Hk, Dk]`, `value [B, D, R, Hv,
    Dv]`, `weight [B, D, Hv]`) each value head's, as a walk forms one document's (`_opened`): `[B, Hv, D, R,
    Dk]`, `[B, Hv, D, R, Dv]`, `[B, Hv, D]`, the key heads widened to `work` before repeating over their value
    heads so reverse mode sums across value heads before rounding."""
    key, value, weight = entry
    key = jnp.repeat(key.astype(work), heads // key.shape[3], axis=3)
    return tuple(varying_like(x, *varying) for x in (jnp.moveaxis(key, 3, 1), jnp.moveaxis(value, 3, 1),
                                                     jnp.moveaxis(weight, 2, 1)))


def _walk(forms, width: int, recomputed: bool, held: int = 0, documents: int = 0, added: bool = False,
          turned: bool = False):
    """`xla_mainloop`'s walk over every row's and head's chunks (`[rows, heads, chunks, C, ...]` operands and
    the memory entering), by the token update's derived `forms` (`dew.algebra.scan`): each chunk's values
    that read no memory at once, the memory alone in sequence, then each chunk's outputs from the memory
    entering it at once; its derivative the token update's replayed per chunk (algebra.md §6.9), each chunk's
    adjoint from the memory entering it. That memory is the backward's one checkpoint a chunk, kept but where
    the block's remat rung recomputes the delta rule's memory (`recomputed`, `recomputed_memory`, read as the
    call is traced: a scan differentiates its body's custom rules after the block's trace has left it), where
    the adjoint forms it again, as the port and the template drop theirs.

    A forked call's walk (`h` `(given [S', Dk, Dv], loads, stores and documents [chunks, C], entry?)`,
    `Forked.tokens`) walks its documents in place and holds a table of `held` stored memories beside the
    carry (`forked_steps`): a document's first token enters its table slot's memory (`table_read`, with its
    entry write added) wherever it falls in its chunk, and its last leaves its memory in its stored slot
    (`table_stored`), which a later document takes up, of the same chunk or another. Backwards, each chunk's
    token walk with its hooks is differentiated (`forked_adjoint`): a stored slot's cotangent gathers each
    document that took it up and joins the walk's at the token that stored it; a given memory's is its own,
    the walk's last memory's cotangent the row's. Its sizes are the tokens' and the table's, none the
    documents' bound's but the operands' own."""
    def entered(operands, h, segments):
        memory, forked = taken_up(h, added, turned)
        # The walk's decay in the forms' own carry dtype (`Derived.init`'s, the state's float32 at least).
        empty = forms.init({})[0]
        decayed = varying_like(jnp.zeros((width,), empty.dtype), *jax.tree.leaves(operands))
        if forked is not None:
            outputs, entering, last, table = forked_steps(forms, operands, memory, forked, held, documents,
                                                           decayed, segments)
            return outputs, last, (entering, table)
        prepared = jax.vmap(forms.prepare)(operands)

        def one(carried, chunk):
            leaving, kept = forms.step(carried, chunk)
            return leaving, (carried, kept)

        # Each chunk's state solved once, in sequence, what it kept read again by its outputs at once.
        carried, (entering, kept) = jax.lax.scan(one, (decayed, memory), prepared)
        return jax.vmap(forms.mapped)(prepared, entering, kept), carried[1], entering[1]

    def walking_one(operands, h, segments=None):
        outputs, last, kept = entered(operands, h, segments)
        return (outputs, last), None if recomputed else kept

    def replayed_one(operands, h):
        # The walk token by token (`Derived.replay`), the derivative's arithmetic at every order.
        memory, forked = taken_up(h, added, turned)
        if forked is None:
            def one(h, chunk):
                outputs, h = forms.replay(chunk, h)
                return h, outputs

            h, outputs = jax.lax.scan(one, memory, operands)
            return outputs, h
        return forked_replay(forms.replay, operands, memory, forked, held)

    def adjoint_one(operands, h, kept, d_outputs, d_final, segments=None):
        memory, forked = taken_up(h, added, turned)
        if kept is None:
            kept = entered(operands, h, segments)[2]
        if forked is None:
            def one(d_h, chunk):
                chunk, h, d_out = chunk
                return forms.backward(chunk, (None, h), d_h, d_out)

            d_h, d_operands = jax.lax.scan(one, d_final, (operands, kept, d_outputs), reverse=True)
            return d_operands, d_h
        entering, table = kept
        return forked_adjoint(forms, operands, memory, forked, entering, table, d_outputs, d_final)

    def each(function):
        # Over every row and head at once: the derivative's rule outside the batch, which a second order
        # transposes as one map.
        return jax.vmap(jax.vmap(function))

    def walking(operands, h):
        # Every row's most segments outside the rows' map, the walk's skip a conditional, not a select.
        segments = most_segments(h, added, turned)
        return each(functools.partial(walking_one, segments=segments))(*_mapped_alike((operands, h)))

    def adjoint(entering, primals, cotangent, live):
        operands, h = primals
        segments = most_segments(h, added, turned)
        d_operands, d_h = each(functools.partial(adjoint_one, segments=segments))(
            *_mapped_alike((operands, h, entering, *cotangent)))
        # Each cotangent placed as its primal is (the map placed them alike, `_mapped_alike`).
        d_operands = {name: placed_like(d, operands[name]) for name, d in d_operands.items()}
        d_h = jax.tree.map(lambda d, primal: d if d is None else placed_like(d, primal), d_h, h,
                           is_leaf=lambda d: d is None)
        # A reset's booleans take no cotangent (never `live`), held in their place.
        whole = jax.tree.leaves(({**operands, **d_operands}, d_h))
        return tuple(whole[index] for index in live)

    def replayed(operands, h):
        return each(replayed_one)(*_mapped_alike((operands, h)))

    return bind(Statement("test_the_chunked_delta_rule_holds_every_order", meaning=replayed),
                Realization(lambda operands, h: walking(operands, h)[0], forward=walking, pulled=adjoint))


def _template_device() -> tuple[str | None, str | None]:
    """The GPU or TPU the run places its arrays on and its instruction family, which the template's automatic
    route needs (`TEMPLATE_SUPPORTS`' 'device'), `(None, None)` off both. On a TPU core's bundle
    (`mainloop.tpu_offered`) a gated delta net trains more than ten times faster than on the portable math
    on a v5e and a v6e, its forward faster on the v5e and slightly slower on the v6e; a rated scan stays the
    TPU scan's where it tiles it (`TPU_RATED`)."""
    device = generation.device_generation() if generation.backend() in ('gpu', 'tpu') else None
    return device, None if device is None else targets.family(device)


def port_kernel(*args, report: bool = True, **kwargs) -> str:
    """The kernel `GATED_DELTA` gives a call (`port_case`'s), reported unless `not report`. A named kernel
    insists on it except where the rule's kernels hand off the form to the portable math."""
    case = port_case(*args, **kwargs)
    return select(GATED_DELTA, case).kernel if report else selected(GATED_DELTA, case).name


def port_case(query, key, value, g, beta, state=None, starts=None, *, max_segments: int | None = None,
              scale: float | None = None, wide: bool = False, bound: float | None = None,
              product: str = 'forward', delta: bool = True, decayed: bool = True,
              decay_grad: bool = True, unit_write: bool = False, forked: Forked | None = None, skip=None,
              rounded: bool | None = None, firsts=None, readout: bool = True, apart: int = 0,
              values_gated: bool = False, unit_pairs: bool = False, decay_bound: float | None = None,
              turns: int = 0, turn=None, transition: bool = False, reads=None, erase: str = 'tied',
              normed: norms.OutputNorm | None = None, gate=None, weight=None,
              chunk_size: int = recurrence.CHUNK_SIZE, varying: bool | None = None,
              state_read: tuple[str, int] = ('after', 1)) -> PortCase:
    """The case `GATED_DELTA` reads of a call for `product` ('forward', 'training'), of form `delta`/`decayed`
    with `decay_grad` stating whether a gradient reaches the decay (`mainloop.Call.decayed`), bound to the
    template's implementations (`template_bind`) on the target (`generation`'s). Its operands its arrays or
    their shapes (`_shaped`), whose `varying` (the manual axes its values vary over) is then given."""
    dtype = jnp.dtype(jnp.result_type(query, key, value))
    rounded = chunk_rounding(delta, dtype) if rounded is None else rounded
    call, shards = None, (None, key, value)
    if not transition:
        # A transition of its own binds no template call: no kernel but the portable math forms it. A turned
        # call's as its launch binds them (`_turned_launch`).
        launched = (query, key, forked)
        if turns:
            launched = _turned_launch(query, key, value, state, turn, starts, forked)
        call, shards = template_bind(
            launched[0], launched[1], value, g, beta, state, starts, firsts, skip, launched[2],
            max_segments=max_segments, scale=scale, delta=delta, wide=wide, bound=bound, rounded=rounded,
            apart=apart, values_gated=values_gated, unit_pairs=unit_pairs, decay_bound=decay_bound,
            decayed=decay_grad, unit_write=unit_write, reads=reads, gate=gate, weight=weight,
            **({} if normed is None else {"normed": normed}))
    _, shard_key, shard_value, *_ = shards
    if turns and call is not None:
        # The port's case reads the call's own key heads a shard, as an unturned call's are laid (a turned
        # launch's are a value head's each).
        (shard_key,) = shard_shapes((key,), (_shard_specs(value.shape, key.shape[2], g.ndim)[0],))
    device, family = _template_device()
    tpu_widths = (scan_widths(value.shape[-1]), scan_widths(key.shape[-1]))
    tpu_tables = (0 if forked is None or state is None
                  else forked_tables(state.shape[1], forked.held, forked.entry, product))
    tpu_rotations = forked_rotations(forked, turns)
    tpu_geom = ssd_kernel_runs(chunk_size, *tpu_widths, 'tpu', dtype=at_least_fp32(dtype),
                               tables=tpu_tables, rotations=tpu_rotations)
    varying = bool(jax.typeof(value).mat.varying) if varying is None else varying
    segments = _documents_bound(starts, forked, max_segments, value.shape[1])
    return PortCase(bound=bound, varying=varying, dtype=dtype,
                    key_width=key.shape[-1], heads=(shard_key.shape[-2], *shard_value.shape[-2:]),
                    call=call, family=family, device=device, product=product, delta=delta,
                    decayed=decayed, per_key=g.ndim == 4, forked=forked is not None, readout=readout,
                    apart=apart, turns=turns, transition=transition, reads=reads is not None,
                    tpu_device=generation.backend() == 'tpu', tpu_geometry=tpu_geom, chunk_size=chunk_size,
                    tokens=tuple(shard_value.shape[:2]), segments=segments, wide=wide, erase=erase,
                    slots=_slots_entered(forked, state), state_read=state_read)


def _documents_bound(starts, forked: Forked | None, max_segments: int | None, length: int) -> int | None:
    """A packed call's documents' bound, its chunk table's (`rime_delta.chunk_table`, `PortCase.segments`):
    `max_segments`, or its `length` tokens; None unpacked, and for a forked call, whose chunks are laid from
    its documents' firsts (`rime_delta.document_tables`)."""
    if starts is None or forked is not None:
        return None
    return length if max_segments is None else max_segments


def _slots_entered(forked: Forked | None, state) -> tuple[int, int, int, bool] | None:
    """A forked call's table of memories where each document enters one slot of it (`PortCase.slots`): its
    given memories, the held its documents leave, its documents and whether each adds its entry write
    (`Forked.entry`), which Rime's planner plans as the walks take it; None unforked, or where a document
    enters more (an added slot, a turn)."""
    if forked is None or state is None or forked.adds is not None or forked.turning is not None:
        return None
    return state.shape[1], forked.held, forked.loads.shape[1], forked.entry is not None


def _turned_launch(query, key, value, state, turn, starts, forked: Forked | None) -> tuple:
    """A turned call's operands as its launch binds them, `(query, key, forked)` as shapes: its queries and
    keys a value head's each and in its documents' frames, a forked call's entry keys with them and its load
    rotation its documents' (`Forked.entry`, `Forked.turning`), formed by the functions its launch's
    operands are (`_value_headed`, `turned.bound`) under `jax.eval_shape`, so the call a selector certifies
    (`template_bind`) is the launch that runs, not restated by hand beside them (rows 7976, 12402,
    12478)."""
    from .templates.recurrence import turned

    def bound(query, key, value, state, turn, starts, forked):
        entry = None if forked is None else forked.entry
        query, key, entry = _value_headed(query, key, value, entry)
        documents = _turned_documents(forked)
        query, key, _, entry, turning = turned.bound(query, key, value, state, entry, turn, starts, documents)
        if forked is not None:
            forked = dataclasses.replace(forked, entry=entry, turning=turning)
        return query, key, forked

    return jax.eval_shape(bound, query, key, value, state, turn, starts, forked)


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
        # keys, read along its values (`_delta_forms`' `values_read`), each key head's over its value heads.
        dtype, work, query, key = _grouped(query, key, value, dtype)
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
                        delta=hooks.delta, dtype=dtype, bound=hooks.inverse_bound, forked=forked,
                        reads=hooks.reads, own=own, group=group, correction=correction, erase_left=erase_left,
                        across=across, readout_stride=readout_stride)


def _read_once(value, work) -> tuple[jax.Array, jax.Array]:
    """`value` read once in the working precision `work` and in its own dtype from that one read: where a
    call reads its values twice, its recurrence's kernel and the skip's `D v` (`recurrence.skipped`), their
    gradients sum in `work` and round to the values' dtype once. Each widening a 16-bit value apart, the two
    rounded apart and added in it loses the values' gradient the token recurrence's precision, its forward
    bitwise the same either way (row 5447)."""
    wide = value.astype(work)
    return wide, wide.astype(value.dtype)


def _portable_training(kernel_of: Callable[..., str]) -> bool:
    """Whether a call's training product is the portable math, asked uncertified at the call (a template's
    eligibility certifies in reverse mode alone, `Template.holds`, and certification only narrows the
    portable math's): not where a kernel the call names refuses it, which refuses where a gradient selects
    it again (`_per_product`'s `training`). Asked apart from the run's routes (`generation.routes`'
    `alone`): a forward alone dispatches no training kernel, which a gradient's own selection reports."""
    try:
        with generation.routes(alone=True):
            return kernel_of('training') == 'xla'
    except KernelRefused:
        return False


def _per_product(kernel_of: Callable[..., str], run, *operands, parameters: tuple[int, ...],
                 decay: int | None = None):
    """`run(kernel, *operands)` on the kernel a selector gives each product (`kernel_of('forward')`,
    `kernel_of('training')`), bound as a launch of the portable math (`run('xla', ...)`,
    `derivatives.bind`): the forward's kernel where no derivative is taken, the training kernel's
    forward and its own pullback in reverse mode, and the portable tangent, in the kernels' dtypes, in
    forward mode however a jit, a scan or a remat staged the call, where a kernel's custom VJP gives none
    (row 2395). The training kernel's forward runs as it is (not `nested`), so the residuals its port names
    (`dew.nn.residuals.DELTA_RESIDUALS`) are a remat policy's to keep. The products differ where a template
    trains no such call, and a trace cannot tell them apart
    before its gradient is asked. A training kernel that refused the call refuses where a gradient is
    traced, not a forward alone. Where both products are the portable math's (a CPU's, or a device no
    kernel takes), the call is the portable math itself, whose own derivatives hold every order: traced
    through the products' split it traced the portable math three times over, half of a gated delta net
    layer's training step's trace on a CPU (row 3142). The operands at `parameters` are the call's
    parameters (a skip's `D`, a rate, A), whose gradients reverse mode forms with the others' cotangents
    (`derivatives.with_gradients_formed_at`). A `decay` leaf no derivative reaches (Lightning's slopes) the
    training run takes as `decayed=False`, statically (`mainloop.Call.decayed`, `templates.replay`)."""
    forward = kernel_of('forward')
    if forward == 'xla' and _portable_training(kernel_of):
        return run(forward, *operands)
    # Operands varied alike: a varying cast's transpose sums a replicated operand's cotangent over the map.
    leaves, structure = jax.tree.flatten(operands)
    operands = jax.tree.unflatten(structure, varied_alike(leaves))

    def training(*operands, **held):
        # Selected and certified as reverse mode runs it, its forward and pullback (`refusals.pulled`),
        # which only a gradient calls, so a trace no gradient reaches (a prefill, a generation) certifies no
        # training launch; selected outside it, eligibility would certify the forward alone and a training
        # step could raise inside its trace. The call's numbers and named kernel are its own (`kernel_of`'s,
        # read at the call): a remat's pullback runs here under its caller's precision and choices. A kernel
        # the call names that refuses it refuses here, where a gradient is traced, not in a forward alone.
        with refusals.pulled():
            return run(kernel_of('training', **held), *operands, **held)

    primal = functools.partial(run, forward)

    # The routes return the same typed output and state, so differentiating the portable walk
    # needs no extra trace of the launch to recover its result types.
    portable = functools.partial(run, 'xla')

    def opened(*operands, live):
        # Reverse mode over the leaves a derivative perturbs alone (`live`), their cotangents placed back.
        moving, fill = holes(operands, [index in live for index in range(len(jax.tree.leaves(operands)))])
        held = {} if decay is None else {"decayed": decay in live}
        return jax.vjp(lambda *values: training(*fill(values), **held), *moving)

    def pulled(pullback, operands, cotangent, live):
        moved, structure = iter(pullback(cotangent)), jax.tree.structure(operands)
        leaves = [next(moved) if index in live else None for index in range(structure.num_leaves)]
        formed = with_gradients_formed_at(tuple(jax.tree.unflatten(structure, leaves)), parameters)
        return tuple(jax.tree.leaves(formed))

    chunked = bind(Statement("test_the_chunked_op_holds_every_order", meaning=portable),
                   Realization(primal, launch=True, forward=opened, pulled=pulled, primal=primal,
                               nested=False, live_forward=True))
    return chunked(*operands)


def entering_memory(rule, query, key, value, g, beta, starts, *, axis: str, chunk_size: int, state=None):
    """The memory this shard of a sequence the mesh axis `axis` splits enters its slice with, `[B, Hv, Dk,
    Dv]` in at least fp32, inside a `shard_map` that holds `axis` manual: fla's context-parallel
    summary-then-states (fla/ops/cp/chunk_delta_h.py, fla-core 0.5.2). A delta rule's slice is affine in
    the memory it enters, `S = F S_0 + Z` (each token's transition on the left, `recurrence.update`), so
    each shard's summary is its slice's affine map: `Z` the write its last document leaves from zero,
    `rule`'s final memory over its slice from zero in the layer's own operands (at the pass's own distance
    from float64), and `F` its transfer (`transferred`), zero where that document starts inside the slice.
    The summaries are each shard's span (`recurrence_algebra.Span`), whose exclusive prefix over `axis`
    (`recurrence_algebra.entering`) from the row's `state` (zero where None) on the first shard is the memory
    each enters, `E_r = F_{r-1} E_{r-1} + Z_{r-1}`; a slice that starts a document (its first token's
    `starts`) enters from zero. `rule(query, key, value, g, beta, state, *, starts)` returns `(output, final
    memory)`; `chunk_size` its chunk, the transfer's too: not `rule`'s final memory from `[0 | I]` with
    values `[v | 0]`, which in fp32 operands costs several passes and in the layer's bf16 rounds its identity
    block's products to bf16."""
    batch, _, heads, columns = value.shape
    width = key.shape[-1]
    wide = at_least_fp32(value.dtype)
    shard = jax.lax.axis_index(axis)
    begins = (jnp.zeros((batch,), bool) if starts is None else jnp.asarray(starts[:, 0], bool)) & (shard > 0)
    zero = rows_like(jnp.zeros((batch, heads, width, columns), wide), value)
    _, write = rule(query, key, value, g, beta, zero, starts=starts)
    span = algebra.Span(transferred(query, key, value, g, beta, starts, chunk_size=chunk_size),
                        write.astype(wide))
    memory = algebra.entering(span, axis, None if state is None else state.astype(wide))
    return jnp.where(begins[:, None, None, None], 0.0, memory)


def transferred(query, key, value, g, beta, starts=None, *,
                chunk_size: int = recurrence.CHUNK_SIZE) -> jax.Array:
    """The delta rule's transfer over a slice of its tokens, `[B, Hv, Dk, Dk]` in at least fp32: the linear
    map `F` the slice's tokens apply to the memory entering it (`S_out = F S_in + Z`), zero where a document
    starts in it (`starts`), walked from the identity over zero queries and values by the derived chunk forms
    (`_walk_once`, applying each chunk's factored carry to `F` directly in fp32 rather than forming a dense
    transition matrix and multiplying `T F`, row 12350), in the delta rule's chunks at the keys' width
    (`held_chunk`, the portable math's). A slice of no tokens transfers the memory as it is (the identity)."""
    _, work, _, key = _grouped(query, key, value, None)
    rows, length, heads, width = key.shape
    identity = varying_like(
        rows_like(jnp.broadcast_to(jnp.eye(width, dtype=work), (rows, heads, width, width)), value),
        key, g, beta, starts)
    if length == 0:
        return identity
    chunk_size = held_chunk(chunk_size, width)
    unread = jnp.zeros_like(key, dtype=work)
    operands = _chunked({"q": unread, "k": key, "v": unread, "g": g, "beta": beta}, starts, chunk_size, work)
    transition = _Transition.of(operands, delta=True, scale=1.0)
    _, transfer = _walk_once(transition, recomputed_memory(), setting.context())(operands, identity)
    return transfer


def _unit_pairs(hooks: recurrence.Hooks) -> bool:
    """Whether `hooks` bound every own pair's operand at most one in size, which the template's own pairs may
    fold their decays against (`mainloop.Call.unit_pairs`): keys of unit norm (the op's `l2norm`, or as
    `write_bound` declares: `Hooks.inverse_bound`'s contract), queries so (`l2norm`, or as `unit_queries`
    declares), and under the delta rule each system row's write gate at most one (`write_bound`), its rows
    the keys or a read erase's reads, declared so (`unit_reads`). Keys alone bounded, a query of 2^100 times
    a key of 2^-100 decayed by 2^-60 loses its term, the decayed key 2^-160 rounding to zero; an undeclared
    read erase takes the portable math (`_transition`)."""
    keys = hooks.l2norm or hooks.write_bound is not None
    gates = not hooks.delta or (hooks.write_bound is not None and hooks.write_bound <= 1)
    reads = hooks.erase != 'read' or hooks.unit_reads
    return keys and (hooks.l2norm or hooks.unit_queries) and gates and reads


def kernel_routed(query, key, value, g, beta, *, write_bound: float | None = None,
                  decay_bound: float | None = None, unit_queries: bool = False) -> bool:
    """Whether the delta rule's selector gives a call over these operands a kernel, its forward's
    (`port_kernel`, unreported: the call reports its own), under the layer's declared `write_bound`,
    `decay_bound` and `unit_queries` (`chunk_gated_delta_rule`'s): what a layer rounds its operands for, the
    projections' dtype for a kernel, as fla's layer hands them over, the wide one for the portable math."""
    hooks = recurrence.Hooks(write_bound=write_bound, decay_bound=decay_bound, unit_queries=unit_queries)
    return port_kernel(query, key, value, g, beta, bound=hooks.inverse_bound,
                       decay_bound=hooks.decay_bound if g.ndim == 4 else None, report=False) != 'xla'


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
    sets the port's prefix words and clamp, as the template's.

    A known defect (ledger row 1328, its reproduction): fla's arithmetic,
    which the port is, holds the recurrence less exactly than the portable
    math, check 1 against the token-by-token reference, under saturated
    write gates, aligned keys under a decay a key dimension, documents
    resetting on chunk edges and every token at the decay's bound. Its error
    grows with the chunk's length, its prefix difference `exp2(gc_s - gc_t)`
    one fp32 word's where the template's rule takes one for the call
    (`fla_gdn.prefix_limbs`: its fast forms' numbers, `fast_rounding`, or a
    layer's `decay_bound` holding a chunk's prefix), as fla's, a decay a key
    dimension no bound holds clamped where it decays to zero
    (`mainloop.clamps`); else the separated prefix's.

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
        raise KernelRefused(GATED_DELTA.choice, 'fla', PORT_FORKED, iter(()))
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
                 delta: bool = True, state_read: tuple[str, int] = ('after', 1)):
    """The delta rule on `kernel`, fla's port (`fla_rule`) or Rime's chunked launches (`rime_rule`, its decay
    none where the call `decayed` nothing), for a call the port's rule takes: Rime's output in the tokens'
    dtype, which its selector asks of the call (`RIME_SUPPORTS`). A read or an untied erase's laid reader `c`
    (`erase`, `_erases_laid`'s) corrects its keys' writes along reads `-c` of their own, which fla's port
    reads none of (`FLA_PORT`); a forked call's documents (`forked`) each enter their slot of `state`'s table
    of memories on Rime's (`PortCase.slots`), the linear rule (`delta` false) writes its values at their gate
    there, and each query reads the state `state_read` names (`_read_state`)."""
    erase_left, correction = erase
    if kernel == 'fla':
        return fla_rule(query, key, value, g, beta, state, starts=starts, max_segments=max_segments,
                        scale=scale, wide=wide, firsts=firsts, decay_bound=decay_bound)
    reads = None if correction is None or erase_left is not None else -correction
    return rime_rule(query, key, value, g if decayed else None, beta, state, starts=starts,
                     max_segments=max_segments, scale=scale, reads=reads, forked=forked, delta=delta,
                     state_read=state_read)


def rime_rule(query, key, value, g, beta, state=None, *, starts=None, max_segments: int | None = None,
              scale: float | None = None, reads=None, forked: Forked | None = None, delta: bool = True,
              state_read: tuple[str, int] = ('after', 1)):
    """Rime's chunked delta rule (`rime_delta.local_rule`) for a call the port's rule takes (`fla_rule`'s
    operands; `g` None where the rule decays nothing; `reads` `[B, T, Hk, Dk]` the reads its keys' writes
    correct along, an erase along a read's, None where they read the keys), on each shard (`manual_map`):
    rows where the rules split them, value heads with the key heads they read, the time axis whole
    (`_shard_specs`). Each packed document runs as a sequence of its own, its chunks a table's of its own, the
    row's first taking `state` unless its first token begins a document of its own; a forked call's
    (`forked`, its documents' slots a row's) each from its slot of `state`'s given memories `[B, S', Hv, Dk,
    Dv]` or of those its documents leave, plus its entry write where it gives them (`Forked.entry`,
    `_entry_writes`), its chunks laid from its documents' firsts whether it gives starts or its firsts alone
    (`rime_delta.document_tables`); the linear rule's where not `delta`; each query reading the state
    `state_read` names (`_read_state`)."""
    dtype = jnp.result_type(query, key, value)
    query, key, value = (x.astype(dtype) for x in (query, key, value))
    scale = key.shape[-1] ** -0.5 if scale is None else scale
    four, three, memory, decays, resets = _shard_specs(value.shape, key.shape[2], 3 if g is None else g.ndim)
    firsts, loads, stores = (None,) * 3 if forked is None else (forked.firsts, forked.loads, forked.stores)
    entries = None if forked is None or forked.entry is None else _entry_writes(forked.entry, value.shape[2])
    starts = None if starts is None or forked is not None else jnp.asarray(starts, bool)
    operands = (query, key, value, g, beta, state, starts, None if reads is None else reads.astype(dtype),
                firsts, loads, stores, entries)
    # A forked call's table of memories has its slots beside its rows, as its documents' entry writes; its
    # documents' slots are a row's.
    table = memory if forked is None else jax.sharding.PartitionSpec(memory[0], None, *memory[1:])
    documents = jax.sharding.PartitionSpec(memory[0], None)
    specs = (four, four, four, decays, three, table, resets, four, documents, documents, documents, table)
    absent = tuple(at for at, x in enumerate(operands) if x is None)
    local = functools.partial(_without, functools.partial(
        rime_delta.local_rule, segments=max_segments, scale=scale, held=0 if forked is None else forked.held,
        delta=delta, readout=state_read), absent)
    present = [at for at, x in enumerate(operands) if x is not None]
    return manual_map(local, tuple(specs[at] for at in present), (four, memory))(
        *(operands[at] for at in present))


def _entry_writes(entry: tuple, heads: int) -> jax.Array:
    """A forked call's documents' entry writes `[B, D, Hv, Dk, Dv]` fp32 (`Forked.entry`'s `(key [B, D, R,
    Hk, Dk], value [B, D, R, Hv, Dv], weight [B, D, Hv])`, each value head's keys its key head's): `weight
    sum_r key_r value_r^T` (`chunked_launch.entry_write`), each added to the memory its document enters."""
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
    P = jax.sharding.PartitionSpec
    four = P(rows, None, heads, None)
    decay = P(heads) if decay_ndim == 1 else P(*four[:decay_ndim])
    return four, P(rows, None, heads), P(rows, heads, None, None), decay, P(rows, None)


def template_rule(query, key, value, g, beta, state=None, starts=None, firsts=None, skip=None,
                  forked: Forked | None = None, reads=None, gate=None, weight=None, **options):
    """The recurrence template's op (`templates.recurrence.template.MOSAIC`, its `mosaic_rule`) on each
    shard (`manual_map`), placed as `fla_rule`: its tiles derived from each shard's shapes, its forward and
    its gradient on each device's own rows, not every device on the global batch beside its gathers (row
    1897). `options` are the op's (`max_segments`, `scale`, `delta`, `wide`, `bound`,
    `rounded`); whether the block's remat rung recomputes the delta rule's memory is resolved as
    the selectors' binds resolve it (`recomputed_memory`). A `forked` call's documents (`Chunk.loads`), its
    table's given memories `state` `[B, S', Hv, Dk, Dv]`, are each shard's rows'; `reads` the keys'; an
    epilogue's (`options`' `normed`) `gate` the values' and `weight` every shard's."""
    from .templates.recurrence import template

    operands, specs, out_specs, bound = _template_launch(query, key, value, g, beta, state, starts, firsts,
                                                         skip, forked, reads, gate, weight, **options)

    def local(*given):
        arguments, keywords = bound(*given)
        return template.MOSAIC(*arguments, **keywords)

    return manual_map(local, specs, out_specs)(*operands)


def template_bind(query, key, value, g, beta, state=None, starts=None, firsts=None, skip=None,
                  forked: Forked | None = None, reads=None, gate=None, weight=None,
                  **options) -> tuple[base.Call, tuple]:
    """The template's call a selector reads (`port_kernel`, `scan_kernel`), bound as `template_rule` binds
    its launch on each shard (`_template_launch`): each shard's shapes, its documents' firsts and its
    forked call's carried tables, so the launch its eligibility certifies (`Template.holds`) is the one the
    call runs; and the operands as each shard holds them (`shard_shapes`, the queries, keys and values
    first), as the ports lay theirs too (`_shard_specs`, `_ssd_ported`); not
    the whole batch, without its firsts and with the whole fork, a launch no step runs."""
    from .templates.recurrence import template

    operands, specs, _, bound = _template_launch(query, key, value, g, beta, state, starts, firsts, skip,
                                                 forked, reads, gate, weight, **options)
    shards = shard_shapes(operands, specs)
    arguments, keywords = bound(*shards)
    return base.call((template.MOSAIC,), *arguments, **keywords), shards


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
    from .templates.recurrence import turned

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


def _template_launch(query, key, value, g, beta, state, starts, firsts, skip, forked: Forked | None, reads,
                     gate=None, weight=None, **options) -> tuple:
    """The template's launch on each shard: `(operands, specs, out_specs, bound)`, its operands in order with
    their placements (`_shard_specs`), its outputs', and `bound(*local)` the op's arguments and keywords
    from each shard's operands (`template_rule`'s launch and `template_bind`'s alike), the run's scope read as
    they bind (`recomputed_memory`, `descending_sums`), not as a pullback traces."""
    from .templates.recurrence.mainloop_backward import descending_sums

    four, three, memory, decays, resets = _shard_specs(value.shape, key.shape[2], g.ndim)
    P = jax.sharding.PartitionSpec
    walked = ()
    if forked is not None:
        # The table's memories a row's and head's, and the documents' operands as `Forked` places them.
        memory = P(four[0], None, four[2], None, None)
        walked = forked.specs(four[0], four[2])
    # An epilogue's gate the values', and its weight every shard's whole, a head's own split with its heads.
    held = P() if weight is None or weight.ndim == 1 else P(four[2], None)
    optional = [(state, memory), (starts, resets), (firsts, resets), (skip, P(four[2])), (reads, four),
                (gate, four), (weight, held)]
    operands = (query, key, value, g, beta, *(x for x, _ in optional if x is not None),
                *(() if forked is None else forked.walked))
    specs = (four, four, four, decays, three, *(spec for x, spec in optional if x is not None),
             *walked)

    def bound(query, key, value, g, beta, *given):
        given = iter(given)
        state, starts, firsts, skip, reads, gate, weight = (None if x is None else next(given)
                                                            for x, _ in optional)
        sides = {} if gate is None else {"gate": gate, "weight": weight}
        return (query, key, value, g, beta, state, starts), dict(
            firsts=firsts, skip=skip, forked=None if forked is None else forked.carrying(*given),
            recomputed=recomputed_memory(), descending=descending_sums(), reads=reads, **sides, **options)

    return operands, specs, (four, P(four[0], four[2], None, None)), bound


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
    B, S, _, Dk = key.shape
    Hv, Dv = value.shape[2:]
    scale = Dk ** -0.5 if scale is None else scale
    split = -(-Dv // fla_gdn.WIDEST)
    width = -(-Dv // split)
    if split > 1:
        value = zero_padded(value, 3, split * width).reshape(B, S, Hv * split, width)
        g, beta = (jnp.repeat(x, split, axis=2) for x in (g, beta))
        state = jnp.moveaxis(zero_padded(state, 3, split * width).reshape(B, Hv, Dk, split, width),
                             3, 2).reshape(B, Hv * split, Dk, width)
    blocks = (max(64, 1 << (Dk - 1).bit_length()), max(64, 1 << (value.shape[3] - 1).bit_length()))
    query, key = (zero_padded(x, 3, blocks[0]) for x in (query, key))
    per_key = g.ndim == 4
    from .templates.recurrence import mainloop

    if mainloop.clamps(per_key, decay_bound, recurrence.CHUNK_SIZE, query.dtype,
                       rounded=fast_rounding(query.dtype)):
        # A decay a key dimension whose prefix is one fp32 word (`fla_gdn.prefix_limbs`, the template's rule)
        # and no bound holds, clamped where every pair across its token decays to zero, as the template clamps
        # its own, so a steep token's prefix keeps the mild decays after it.
        g = mainloop.clamped(g)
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
    product (`SCAN`, `scan_kernel`): the recurrence template; the port of mamba_ssm's kernels, which adds
    the skip itself and takes the rated decay's declared domain, a contraction (`recurrence.Hooks`), as its
    kernels clamp each pairwise decay to at most one; a TPU's Pallas scan where its tiling covers the
    geometry; or the portable math, the skip added after. `g` is the log decay the rate and the write gate
    `beta` form (`recurrence.log_gates`), which the port's kernels form themselves. The port and the TPU's
    scan take head and state widths padded with zero columns to powers of two (`scan_widths`), which change
    no real output or gradient, the outputs cut back (an 80-wide head would otherwise take the portable
    math). Returns the output in the operands' dtype where the caller reads it there, else in `work`
    (unrounded where it asks it wide, Mamba-2's mixer for
    the earlier shards' state it adds), and the memory `[B, Hv, Dk, Dv]`; a forked call (`forked`,
    `Chunk.loads`) walks its documents in place on the portable math and the TPU's scan, each taking its
    memory up at its first token (`ssd.tpu_documents`), their table's given memories `state` `[B, S', Hv, Dk,
    Dv]`; mamba_ssm's port takes none (`SSD_SUPPORTS`). With `normed` (`hooks.output`), the output leaves
    through its gated norm in `dtype` (`_normed`), in the template's launch where the forward fuses it."""
    rate = given['rate'].astype(work)
    skip = given['skip'].astype(work) if hooks.skip else jnp.zeros(rate.shape, work)
    # The skip the template's own and its gradient's (`chunk_forward.forward`, `_local_back`) as mamba_ssm
    # adds it: in its output launch under the fast forms, else after its launches where it holds no 16-bit
    # values ungated (`mainloop.Call.gated_keys`); the output in the operands' dtype where asked and no
    # epilogue reads it, else wide, not added after in launches of their own. Decided once, for the call the
    # run makes.
    operand = jnp.dtype(jnp.result_type(query, key, value))
    fast = fast_rounding(operand)
    narrow = jnp.dtype(dtype) == operand and (hooks.output is None or jnp.dtype(hooks.output.read_in or work)
                                               == operand)
    taken = skip if hooks.skip else None

    def product_kernel(product: str, **fused) -> str:  # its epilogue's (`_normed`'s probe) unreported
        return scan_kernel(query, key, value, g, beta, state, starts, chunk_size=chunk_size,
                           max_segments=max_segments, product=product, skip=taken, report=not fused,
                           wide=not narrow, forked=forked, rounded=fast, firsts=firsts, **fused)

    def run(kernel, query, key, value, g, beta, rate, skip, state, starts, firsts, *walked, **fused):
        documents = None if forked is None else forked.carrying(*walked)
        if kernel == 'mosaic_gpu':
            return template_rule(query, key, value, g, beta, state, starts, firsts,
                                 skip=skip if hooks.skip else None, forked=documents,
                                 max_segments=max_segments, scale=1.0, delta=False,
                                 wide=not narrow, rounded=fast, **fused)
        output_dtype = operand if narrow else work
        if kernel == 'rime':
            # The linear rule on Rime's launches, its write gate the step, the skip added after in `work`.
            out, final = rime_rule(query, key, value, g, beta, state, starts=starts,
                                   max_segments=max_segments, scale=1.0, forked=documents, delta=False)
            return recurrence.skipped(hooks, out, value.astype(work), {'skip': skip}, work).astype(
                output_dtype), final
        if kernel in ('pallas', 'tpu'):
            x, B, C = (jnp.asarray(t, operand) for t in (value, key, query))
            head_dim, state_size = x.shape[-1], B.shape[-1]
            wide_x, wide_B, wide_C, wide_state, table, starts = scan_layout(
                x, B, C, state, starts, documents, chunk_size, work)
            if kernel == 'pallas':
                out, final = _ssd_ported(wide_x, beta, rate, wide_B, wide_C, skip, wide_state, chunk_size,
                                         starts)
            else:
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
    if normed is None:
        return _per_product(SCAN.bound(product_kernel), run, *operands, *walked, parameters=(5, 6))
    # A launch reads what it stores (the norm's read dtype the operands'), each shard's heads whole groups.
    (local,) = shard_shapes((value,), (_shard_specs(value.shape, key.shape[2], g.ndim)[0],))
    eligible = local.shape[2] % normed.heads == 0 and forced(Choice.RMS_NORM) is None
    fuses = jnp.dtype(dtype) == operand == jnp.dtype(normed.read_in or work) and eligible
    return _normed(hooks, normed, SCAN.bound(product_kernel), run, product_kernel, operands, walked,
                   given['z'], given['weight'], work=work, dtype=dtype, fuses=fuses, parameters=(5, 6),
                   decay=None, recurrent=(0, 1, 2, 3, 4, 7))



@dataclasses.dataclass(frozen=True)
class ScanCase:
    """A rated decay's scan as the scan selector reads it (`SCAN`): whether a caller's `shard_map` that checks
    varying axes holds operands that vary (`varying`), the operands' `dtype`, the port's head width, state
    width and chunk (`widths`, padded, `scan_widths`), the platform the TPU's Pallas scan builds for, None
    where it does not take the scan (`ssd_kernel_platform`), and as the delta rule's case reads them
    (`PortCase`) the recurrence template's implementations bound to the call (`call`), the device's
    instruction family (`family`) and generation (`device`), the product (`product`) and whether it is forked
    (`forked`)."""

    varying: bool
    dtype: np.dtype
    widths: tuple[int, int, int]
    tpu: str | None
    shard: tuple[int, int, int, tuple[int, int, int]]
    call: base.Call | None = None
    family: str | None = None
    device: str | None = None
    product: str = 'forward'
    forked: bool = False
    readout: bool = True
    apart: int = 0
    turns: int = 0
    segments: int | None = None
    slots: tuple[int, int, int, bool] | None = None
    wide: bool = False
    """What Rime's linear rule plans a shard's call at (`RIME_SCAN`): its rows and tokens, its keys' width and
    its heads' shape (key heads, value heads, the values' width) a shard (`shard`), its packed rows' documents
    bound (`segments`; None, its rows' tokens in turn), a forked call's table of memories (`slots`,
    `PortCase.slots`) and whether its caller reads its output wider than its operands (`wide`)."""


SSD_SUPPORTS: tuple[Requirement[ScanCase], ...] = (
    _varying(),
    Requirement('float64', lambda case: case.dtype != jnp.float64,
                "float64 operands, whose scan is the reference math itself", row=INHERENT),
    Requirement('widths', lambda case: all(width >= 16 and width & (width - 1) == 0 for width in case.widths),
                lambda case: "head width {}, state {} and chunk {}; the port takes powers of two of at least "
                             "16".format(*case.widths), row=INHERENT),
    Requirement('triton', lambda case: cuda_at_least(8, 0), _TRITON, row=INHERENT, kind='measured'),
    Requirement('precision', _port_precision, _PORT_PRECISION, row=INHERENT, kind='handoff'),
    Requirement('forked', lambda case: not case.forked, SSD_PORT_FORKED.detail, row=INHERENT),
)
"""What mamba_ssm's kernels (`mamba_ssd.ssd_scan`) need of a scan: a caller's `shard_map` that checks
varying axes over operands that vary only where they launch natively (`_varying`); no float64 operands,
whose scan is the reference math itself; head widths, state widths and chunks that are powers of
two of at least 16, the smallest block Triton's dot takes (a call's head and state widths padded to them,
`_rated_scan`); a GPU Dew's Triton kernels run on, any of them; and no forked call."""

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

FORWARD_TPUS = frozenset({'v5e'})
"""The TPU generations where the template's rated scan ran a forward alone ahead of the portable math:
Nemotron-H 4B's SSD at 2,048 tokens on a v5e in 3.80 ms against 7.12. Its training there, 15.13 ms against
the TPU's Pallas scan's 15.40, is no lead to move it off the scan."""

TPU_RATED: Requirement[ScanCase] = Requirement(
    'tpu', lambda case: case.family != 'tpu' or (
        case.device in FORWARD_TPUS if case.product == 'forward' else TPU_SCAN.refused(case) is not None),
    "a rated scan on a TPU the TPU's Pallas scan trains, or a forward alone off the TPUs the template's "
    "forward led (`FORWARD_TPUS`): on a v6e the scan trains faster than the template and the portable math "
    "runs a forward fastest", row='ledger 16586', kind='measured')
"""The template's rated scan on a TPU core: a forward alone on a TPU whose timing it led (`FORWARD_TPUS`),
and a training call the TPU's Pallas scan does not take, each of its requirements read (its geometry, and
its chunk, row 16596), where the template still trains an order of magnitude faster than the portable
math."""


def scan_case(x, B, chunk_size: int, shard: tuple[int, int, int, tuple[int, int, int]], *,
              padded: bool = False, call: base.Call | None = None, product: str = 'forward',
              forked: bool = False, dtype: jnp.dtype | None = None, tables: int = 0,
              segments: int | None = None, slots: tuple[int, int, int, bool] | None = None,
              wide: bool = False) -> ScanCase:
    """The `ScanCase` of a scan over values `x` `[B, S, H, P]` and keys `B` `[B, S, G, N]` in
    `chunk_size` chunks, their widths as the port and the TPU's scan take them where `padded`
    (`scan_widths`, `_rated_scan`); on a TPU, the platform its Pallas scan builds for
    (`ssd_kernel_platform`, including any forked `tables` whole `[P, N]` VMEM slices); the template's `call`
    and the `product`; in `dtype`, the operands' common one the scan launches in (`_rated_scan`'s), `x`'s
    where None; what Rime's linear rule plans at (`shard`, `segments`, `slots`, `wide`, `ScanCase.shard`)."""
    dtype = jnp.dtype(x.dtype if dtype is None else dtype)
    widths = (x.shape[-1], B.shape[-1], chunk_size)
    if padded:
        widths = (scan_widths(widths[0]), scan_widths(widths[1]), chunk_size)
    device, family = _template_device()
    tpu = (ssd_kernel_platform(chunk_size, widths[0], widths[1], dtype=at_least_fp32(dtype), tables=tables)
           if generation.backend() == 'tpu' else None)
    return ScanCase(varying=bool(jax.typeof(x).mat.varying), dtype=dtype, widths=widths, tpu=tpu, call=call,
                    family=family, device=device, product=product, forked=forked, shard=shard,
                    segments=segments, slots=slots, wide=wide)


def fast_rounding(dtype) -> bool:
    """Whether a call of `dtype` on the template takes the run's fast forms' numbers (`rounded`), resolved at
    its route, so its launches and their caches key on it, never on the run's numerics read inside them: a
    16-bit call's under the run's fast forms (`generation.numerics`), the 16-bit roundings of its
    intermediates mamba_ssm's and fla's, its products whole at any precision; an fp32 call's products TF32
    (JAX's default precision for an fp32 product, and fla's) where the run's declaration lets a route round
    them (`dew.nn.precision.rounds_products`: its fast forms at no more than the default precision; a run at
    'highest' keeps an fp32 product whole, the template's accurate parts)."""
    if jnp.dtype(dtype).itemsize == 2:
        return generation.numerics().forms == 'fast'
    return rounds_products()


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


def chunk_rounding(delta: bool, dtype, *, released: bool = False) -> bool:
    """Whether a call of `dtype` on the delta rule's route (`chunk`, `port_kernel`) takes the run's fast
    forms' numbers (`fast_rounding`): a form whose upstream release is its bar (docs/design/testing.md) at
    that release's rounding, the delta rule's, fla's (TF32 products in an fp32 call), and fla's simple GLA
    without it (`released`, `simple_gla`): its states and scores bf16 at each product, its sums fp32 (fla
    0.5.2 ops/common/chunk_h.py:84-151, chunk_o.py:88-139), not fp32's three parts whole, which fall far
    behind fla's (row 6823); under the accurate forms it keeps them whole, its bar the recurrence a token at
    a time. A form no release holds has no port, its bar the portable math at full fp32, which an fp32
    call's two bf16 parts miss on every leaf (row 184's write gate cell; test_recurrence_mosaic's hooks7,
    hooks12 and hooks26 and the step-gated packed cell), so it takes three; a 16-bit call's rounded numbers
    are mamba_ssm's, the SSD's, which its scan's route alone asks (`_rated_scan`). A write gate without the
    delta rule, rounded there, or passed in the fast forms' two bf16 parts, and Mamba-3's bf16 layer, miss
    the portable math too: no fast form of these is as exact, so the fast forms leave them whole."""
    return fast_rounding(dtype) and (delta or released)


def scan_kernel(query, key, value, g, beta, state=None, starts=None, *, chunk_size: int,
                max_segments: int | None = None, product: str = 'forward', skip=None,
                wide: bool = True, forked: Forked | None = None, rounded: bool | None = None,
                firsts=None, normed: norms.OutputNorm | None = None, gate=None, weight=None,
                report: bool = True) -> str:
    """The kernel the scan's selector (`SCAN`) gives a rated scan over these operands (`_rated_scan`'s:
    `value` the SSD's `x`, `key` its `B`, `query` its `C`) for `product` ('forward', 'training'), the
    template's implementations bound to it as the run calls it (its fused `skip`, None where added after,
    its output `wide` or in the operands' dtype, its epilogue's norm `normed` over `gate` and `weight` as
    `port_kernel` binds it), on the target (`generation`'s, an assumed one's within `assumed`), at the call's
    numbers `rounded` (`fast_rounding`'s where None; `port_kernel`'s rule), reported unless `not report`."""
    # The scan launches its operands in their common dtype (`_rated_scan`'s `launched`), which its rounding
    # reads.
    dtype = jnp.dtype(jnp.result_type(query, key, value))
    call, shards = template_bind(
        query, key, value, g, beta, state, starts, firsts, skip, forked, max_segments=max_segments, scale=1.0,
        delta=False, wide=wide, rounded=fast_rounding(dtype) if rounded is None else rounded, gate=gate,
        weight=weight, **({} if normed is None else {"normed": normed}))
    tables = (0 if forked is None or state is None
              else forked_tables(state.shape[1], forked.held, forked.entry, product))
    _, shard_key, shard_value, *_ = shards
    shard = (*shard_value.shape[:2], key.shape[-1], (shard_key.shape[-2], *shard_value.shape[-2:]))
    segments = _documents_bound(starts, forked, max_segments, value.shape[1])
    case = scan_case(value, key, chunk_size, shard, padded=True, call=call, product=product,
                     forked=forked is not None, dtype=dtype, tables=tables, segments=segments,
                     slots=_slots_entered(forked, state), wide=wide)
    return select(SCAN, case).kernel if report else selected(SCAN, case).name


SSD_PORT = Kernel[ScanCase]('pallas', SSD_SUPPORTS)
"""Dew's port of mamba_ssm's SSD kernels (`mamba_ssd.ssd_scan`)."""


def _rime_scan_plan(case: ScanCase, sm: str) -> bool:
    """Whether Rime's own planner takes the linear rule's launches of the rated scan's shard
    (`_rime_delta_plan`'s of the delta rule): its decay a head's, its write gate the step, the forward's and
    the backward's where it trains."""
    rows, tokens, key_width, heads = case.shard
    return _rime_delta_planned(case.dtype, key_width, heads, (rows, tokens), case.segments,
                               per_key=False, reads=False, training=case.product == 'training',
                               slots=case.slots, delta=False, sm=sm)


RIME_SCAN_SUPPORTS: tuple[Requirement[ScanCase], ...] = (
    _varying(),
    Requirement('precision', _port_precision, _PORT_PRECISION, row=INHERENT, kind='handoff'),
    _rime_forms(),
    Requirement('form', lambda case: (case.readout and not (case.apart or case.turns)
                                      and (not case.forked or case.slots is not None)),
                "a readout other than after the update, a group's or turns', or documents entering more "
                "than one slot each: Rime's linear rule computes the rest", row=INHERENT, kind='handoff'),
    Requirement('wide', lambda case: not case.wide,
                "an output its caller reads wider than the operands, which Rime's output launch writes in "
                "the tokens' dtype", row=INHERENT, kind='handoff'),
)
"""What Rime's linear rule needs of a rated scan (`RIME_SUPPORTS`' of the delta rule's call): products at the
run's declared precision under its fast forms, a readout after the update and an output in the tokens' dtype;
Rime's own planner admits the rest at the scan's shard (`_rime_scan_plan`)."""

RIME_SCAN = rime_kernel(RIME_SCAN_SUPPORTS, _rime_scan_plan,
                        "Rime's chunked launches' planner refuses the rated scan on this target")
"""Rime's chunked launches of the linear rule for the rated scan (`rime_delta.rule` without the delta rule:
its values `x`, keys `B`, queries `C`, write gate the step and its decay the rate's), the skip added after."""

SCAN: Op[ScanCase] = Op(Choice.SSD, (RIME_SCAN,
                                     Kernel('mosaic_gpu', (_varying(), TPU_RATED, *TEMPLATE_SUPPORTS)),
                                     SSD_PORT, TPU_SCAN,
                                     Kernel('xla', (), generic=True, portable=True)))
"""The rated scan's selector: the first of its kernels that takes the call, by what each takes (no table of
GPUs or cells): the recurrence template at its derived tiles (`TEMPLATE_SUPPORTS`: its own dtypes, widths
and chunks, none of the port's Triton blocks), Dew's port of mamba_ssm's kernels (`mamba_ssd.ssd_scan`) on
any GPU Dew's Triton kernels run on, the TPU's Pallas scan where its tiling covers the geometry, else the
portable math, which a GPU that names no kernel would otherwise reach at tens of times the port's step.
The template precedes the port because it trained and ran forward faster than the port on every GPU and
shape timed against it; on a TPU it takes the training calls the TPU's scan does not, and a forward alone
where it led the portable math (`TPU_RATED`). It
trains the
rated scan's bf16 calls under either forms, its intermediates in fp32's three parts under the accurate ones,
and an fp32 call under the fast forms (`mainloop_backward.fast_backward_form`); an fp32 call under the
accurate ones it does not, by its refusal: at the default precision the port then trains it, its products
one TF32 as mamba_ssm's, and at a precision above it (`dew.nn.numerics.ACCURATE`) the port declines too
(`_port_precision`) and the portable math trains it. An fp16 call's gradient the template refuses alike,
so the port, the next kernel that takes it, trains it on a GPU (row 5739)."""


def _ssd_ported(x, dt, A, B, C, D, state, chunk_size: int, starts):
    """The scan on mamba_ssm's kernels, each token's document counted from
    `starts` (mamba_ssm's `seq_idx`). On a mesh it runs per shard
    (`manual_map`): rows where the rules split them, and heads with their
    groups where the head split divides the groups, the time axis whole; off a
    CUDA GPU its kernels interpret, as the CPU suite runs them."""
    interpret, exact = not cuda_at_least(8, 0), generation.exact_sums()
    seq = None if starts is None else jnp.cumsum(starts, axis=1, dtype=jnp.int32)
    rows, heads = grouped_heads(x.shape, B.shape[2])
    four, carried = P(rows, None, heads, None), P(rows, heads, None, None)

    def scan(x, dt, A, B, C, D, state, *seq):
        return mamba_ssd.ssd_scan(x, dt, A, B, C, D, state, *(seq or (None,)), chunk_size, interpret, exact)

    operands = (x, dt, A, B, C, D, state, *([] if seq is None else [seq]))
    specs = (four, P(rows, None, heads), P(heads), four, four, P(heads), carried, P(rows, None))
    return manual_map(scan, specs[:len(operands)], (four, carried))(*operands)
