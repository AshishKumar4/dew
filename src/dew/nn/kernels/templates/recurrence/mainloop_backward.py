"""The recurrence mainloop's training pass on its machinery (`mainloop`): the fast backward's launches
(`gradients`, fla's DAG of the delta rule and, without it, mamba_ssm's rounding of Mamba2's SSD) and the
forms they take (`fast_backward_form`). The plan of a call's launches, forward and backward, is the
template's (`template.planned`, `template.backward_holds`)."""

import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from dew._rime import facts as cost
from dew.nn import derivative_kinds, derivatives
from dew.nn.kernels import recurrence_algebra as algebra, tables
from dew.nn.kernels.chunked_launch import zero_padded
from dew.nn.kernels.templates import mosaic, operands, product, resources, stores
from dew.nn.kernels.templates.operands import Issuer, Parts
from dew.nn.kernels.templates.recurrence import key_backward
from dew.nn.kernels.templates.recurrence.chunk_forward import ForkedTable, _Run, erased_form, prepared
from dew.nn.kernels.templates.recurrence.mainloop import (
    Call,
    Held,
    Laid,
    Operand,
    Tiles,
    Walked,
    block_stored,
    chunk_liveness,
    column_tile,
    diagonal,
    f32,
    final_memory_landing,
    finished_form,
    fitting_block,
    fp32_operand,
    head_names,
    held_tile,
    issuing,
    laid_launch,
    launch_fits,
    launch_kernel,
    lowered_once,
    masks,
    named,
    plain_memory,
    prefix_reader,
    product_fragments,
    product_results,
    role_tiles,
    sequence_live,
    sequence_walk,
    staging_tiles,
    stored_unless,
    stream_blocks,
    stream_tile,
    stream_views,
    summed_issuer,
    summed_memory,
    summing_staging,
    table_held,
    value_unit,
    vector_blocks,
    vector_views,
    walk_stores,
    whole_blocks,
)
from dew.nn.kernels.templates.recurrence.state_checkpoint import memory_landing, memory_stored, memory_stores
from dew.nn.kernels.templates.recurrence.states import walked_keys
from dew.nn.kernels.templates.recurrence.table import (
    Table,
    returned_by,
    table_landing,
    table_returned,
    turn_load_scale,
)
from dew.nn.kernels.templates.recurrence.token_outputs import TokenLaid
from dew.nn.kernels.templates.resources import largest_live_set
from dew.nn.precision import compensated_sum, issued_total, two_product


def fast_backward_form(delta: bool, rounded: bool, dtype, *, per_key: bool = False,
                       wide: bool = False) -> bool:
    """Whether the fast backward takes a call's form: the delta rule, fla's DAG at fla's rounding, a decay a
    head's or a key dimension's (fla_kda's, `key_backward`); or a bf16 call without it and a decay a head or
    none, the same DAG without the delta rule's: `rounded` (the SSD's under the run's fast forms, its route's)
    at mamba_ssm's rounding (`prepared`), held to recorded mamba_ssm's bf16 case, else its intermediates in
    fp32's three parts as its forward holds them (lightning attention's, a write gate's, the SSD's under the
    accurate forms), held to the portable math; either in fp32 under the run's fast forms (`rounded`), its
    operands in two bf16 parts (`mainloop.FAST_PARTS`), or in three under the accurate forms, held to the
    portable math (tests/test_recurrence_mosaic_gradient.py, row 9700). An fp16 call without the delta
    rule, which no recording holds, a decay a key dimension without it (but 16-bit RWKV6's at fla's
    rounding, trained as the read erase's, `chunk_forward.erased`) or in fp32's three parts, and a bf16
    call's held in three parts whose output is fp32 (`wide`: an epilogue reads it, Mamba2's gated norm), its
    gradient fp32 where the launches read it in bf16 (rounded so, Mamba2's step's gradient under its norm was
    2.2e-3 from float64 against the portable math's 3.1e-7), take none. A decay a key dimension's form takes
    each sub-chunk's own pairs each their own decay (`algebra.key_diagonal_pairs_back`)."""
    dtype = jnp.dtype(dtype)
    if per_key and dtype == jnp.float32 and not rounded:
        return False
    if delta:
        return True
    if per_key or dtype == jnp.float16:
        return False
    return rounded or dtype == jnp.float32 or not wide


class Kept(NamedTuple):
    """Each launch of the fast backward's outputs as it stores them (`kept_backward`), nothing computed again
    for them: what check 2's witness holds each launch to (tests/recurrence_witness.py). Without the delta
    rule the system's, values' and keys' launches take none (their fields None)."""

    run: _Run
    """The prepared call (`chunk_forward.prepared`): its laid operands, decay prefix, inverse, corrected
    values and stored memories, which the launches read."""
    local: jax.Array | None
    """`_local_back`'s corrected values' gradient from each chunk's own output, where the walk adds it (None
    where the local launch forms the whole, `Call.walks_values`)."""
    dh: jax.Array
    """`_reverse`'s gradient of the memory each chunk leaves."""
    dv: jax.Array
    """The corrected values' gradient: `_reverse`'s, or `_local_back`'s where it forms the whole."""
    dh0: jax.Array
    """`_reverse`'s gradient of the initial memory."""
    ds: jax.Array | None
    """The scores' gradient in `_score_grads`' form: `_scores_back`'s, a key head's group summed after it
    (`_grouped_scores`)."""
    decay_pairs: jax.Array | None
    """`_scores_back`'s decay pair terms (None where no gradient reaches the decay, `Call.decayed`)."""
    dq: jax.Array
    dk: jax.Array
    dw: jax.Array | None
    after: jax.Array | None
    leaving: jax.Array | None
    memory: jax.Array | None
    """`_query_key`'s queries', keys' and weights' gradients and its decay terms (None where no gradient
    reaches the decay)."""
    d_l: jax.Array | None
    """`_system_back`'s system's gradient."""
    values: jax.Array | None
    values_beta: jax.Array | None
    """`_system_back`'s values' gradient and beta's through `u`."""
    keys: jax.Array | None
    keys_beta: jax.Array | None
    keys_after: jax.Array | None
    keys_decay: jax.Array | None
    """`_keys_back`'s keys' gradient, finished (a key head's, the queries and keys launch's added), and its
    beta, range and pair terms, a key block's and value head's each, unsummed."""


def gradients(q, k, v, g, beta, h0, do, dfinal, **options):
    """The fast backward's gradients (`kept_backward`'s first)."""
    return kept_backward(q, k, v, g, beta, h0, do, dfinal, **options)[0]


def _compensates(call) -> bool:
    """Whether the scores' gradient compensates its value products across the value blocks: operands in
    fp32's parts (`_compensated_values`)."""
    return max(call.given.parts, call.held.parts) > 2


def kept_backward(q, k, v, g, beta, h0, do, dfinal, *, tiles: Tiles, starts=None, firsts=None,
                  max_segments: int | None = None, scale: float | None = None,
                  family: mosaic.Family | None = None, interpret: bool = False,
                  inverse=None, kept=None, delta: bool = True,
                  rounded: bool = False, apart: int = 0, values_gated: bool = False,
                  unit_pairs: bool = False, decay_bound: float | None = None, ranged: bool = False,
                  skip=None, forked: ForkedTable | None = None,
                  reads=None, decayed: bool = True, unit_write: bool = False
                  ) -> tuple[tuple, "Kept | key_backward.KeyKept"]:
    """The fast backward of the gated delta rule, a decay a head (`forward`'s, `g` `[B, T, HV]`), in a 16-bit
    call, or of a call without it whose form it takes (`fast_backward_form`): `(dq, dk, dv, dg, dbeta, dh0,
    dskip, dentries, dreads)` for `do`, `dfinal`, fla's DAG through the algebra's backward tile functions
    (`_local_back`, `_reverse`, `_scores_back`, `_query_key`, `_system_back`, `_keys_back`),
    the decay's gradient summed token by token (`algebra.summed_pairs`, `algebra.summed_ranges`) and memory's
    decay added, a key head's value heads summed; reusing `inverse` and `kept` where given (`kept_forward`'s).
    Its rounding is fla's (mamba_ssm's for a `rounded` call without the delta rule; another holds its
    intermediates in fp32's three parts, as its forward holds them). Without the delta rule there is no
    system: the corrected values are `u = v beta`, giving `dv = du beta` and `dbeta = sum(v du)`, and a
    `skip` `[HV]` (Mamba2's `D`, `chunk_forward.forward`'s) adds `D do` to `dv` with `dskip = sum(v do)`.
    Returns them with each launch's outputs as stored (`Kept`; per-key `key_backward.KeyKept`). A `forked`
    call's (`chunk_forward.ForkedTable`) `dh0` is its given memories' and `dentries` its entry write's
    (`_tabled_gradients`, `_entered_gradient`). Under `reads` the system's rows and weights are theirs,
    `dreads` their gradient. Where `not decayed` (`Call.decayed`), `dg` is None and no decay terms emit."""
    dtype = jnp.result_type(q, k, v)
    given_reads = reads
    delta, reads, erasing = erased_form(delta, k, g, reads, rounded=rounded, skipped=skip is not None,
                                        apart=apart, values_gated=values_gated, unit_write=unit_write)
    if not fast_backward_form(delta, rounded, dtype, per_key=g.ndim == 4, wide=jnp.dtype(do.dtype) != dtype):
        raise NotImplementedError("the fast backward takes the delta rule (under a decay a key dimension "
                                  "not in fp32 three-part form), or a bf16 or fp32 call without it and a "
                                  "decay a head (a bf16 call's output gradient bf16 where not rounded)")
    run = prepared(q, k, v, g, beta, h0, starts=starts, max_segments=max_segments, scale=scale, delta=delta,
                   tiles=tiles, family=family, interpret=interpret, inverse=inverse, kept=kept,
                   firsts=firsts, rounded=rounded, apart=apart, values_gated=values_gated,
                   unit_pairs=unit_pairs, decay_bound=decay_bound, ranged=ranged, forked=forked,
                   skipped=skip is not None, reads=reads, unit_write=unit_write, erasing=erasing)
    run = dataclasses.replace(run, call=dataclasses.replace(run.call, decayed=decayed, unit_write=unit_write))
    call = run.call
    rows, heads, width, columns = call.rows, call.heads, call.width, call.value_width
    laid_do = call.given.split(run.laid(zero_padded(do.astype(run.dtype), 3, columns)).reshape(rows, -1))
    dht = zero_padded(zero_padded(dfinal.astype(jnp.float32), 2, width), 3, columns).reshape(-1, columns)
    if call.per_key:
        return _key_kept_backward(run, (q, k, v, g, beta), laid_do, dht, tiles, starts, given_reads)
    # Without the delta rule the launch forming the values' gradient gates them where their columns are the
    # call's own, sparing XLA's separate pass over them; a padded copy's gate saves nothing.
    gates = not delta and not unit_write and run.value_width == columns
    if call.walks_values:
        local = _local_back(run.q, run.k, laid_do, run.prefix, run.taken, call, scale=run.scale)
        dh, dv2, dh0, *gated = _reverse(run.q, run.k, run.w, laid_do, local, run.prefix, dht, run.sequences,
                                        call, tiles, scale=run.scale, table=run.table)
    else:
        # The walk the memory's gradient alone, the values' every chunk's at once after it (`_local_back`).
        dh, dh0, *walked = _reverse(run.q, run.k, run.w, laid_do, None, run.prefix, dht, run.sequences, call,
                                    tiles, scale=run.scale, table=run.table)
        dv2, *gated = _local_back(run.q, run.k, laid_do, run.prefix, run.taken, call, scale=run.scale, dh=dh,
                                  **({"v": run.v, "beta": run.beta, "skip": skip} if gates else {}))
        local, gated = None, [*gated, *walked]
    taken = gated.pop() if run.table is not None else None
    # The grouped read's d(C B^T) keeps the scores' diagonal: a full readout's alone, not one apart from its
    # token's own writes (`Call.apart`), whose diagonal pairs are no scores (row 15195).
    grouped = (tiles.grouped_read and call.gated_keys and call.limbed and run.scale == 1. and decayed
               and run.batch == 1 and starts is None and run.table is None and call.given.parts == 1
               and call.held.parts == 1 and call.group > 1 and not call.apart and _grouped_takes(call))
    read_grads = _read_gradients(run, laid_do, dv2, dh, grouped=grouped)
    dq, dk, dw, after, leaving, memory, ds, decay_pairs = read_grads
    kept_ = Kept(run, local, dh, dv2, dh0, ds, decay_pairs, dq, dk, dw, after, leaving, memory,
                 *[None] * 7)
    chunks = call.chunks
    dskip = None
    d_reads = None
    if delta:
        # The system's rows and the weights the reads' where the call erases along reads of its own.
        rows_of = run.k if run.reads is None else run.reads
        d_l, dv, dbeta_u = _system_back(run.a, rows_of, run.v, dw, dv2, run.prefix, run.beta, run.taken,
                                        call)
        # The keys' gradient finished there, the queries and keys launch's added (`_keys_back`), and the
        # queries' finished beside it where it finishes them (`_finishes_queries`).
        keys_call = issuing(call, _keys_back)
        finishing = _finishes_queries(keys_call, dq)
        dk, *rest = _keys_back(run.a, run.k, dw, d_l, run.prefix, run.beta, run.taken, keys_call, dk,
                               reads=run.reads, queries=dq if finishing else None)
        d_reads = rest.pop(0) if run.reads is not None else None
        dq = rest.pop(0) if finishing else dq
        dbeta_k, *decay_terms = rest
        after_w, decay_w = decay_terms if decayed else (None, None)
        kept_ = kept_._replace(d_l=d_l, values=dv, values_beta=dbeta_u, keys=dk, keys_beta=dbeta_k,
                               keys_after=after_w, keys_decay=decay_w)
        dbeta = (dbeta_u + dbeta_k.sum(0)).T
        if decayed:
            assert after_w is not None and decay_w is not None
            after_w, decay_w = after_w.sum(0).reshape(heads, chunks, call.chunk), decay_w.sum(0)
    else:
        if unit_write:
            dv, dbeta, dskip = dv2, None, None
        else:
            dv, dbeta, dskip = _gate_back(run, call, dv2, gated, laid_do, skip)
        after_w, decay_w = 0.0, 0.0
    dg = (_read_decay_gradient(run, after, leaving, memory, decay_pairs, after_w, decay_w)
          if decayed else None)

    # The launches' gradients in the operands' dtype (fla's), summed in fp32, the held operand's parts joined.
    dv = call.held.joined(dv) if delta else dv
    if dg is not None:
        dg = run.unlaid(dg)
        if run.resets:
            # A start's decay scales a memory reset to none (`chunk_forward.RESET`): no gradient.
            dg = jnp.where(jnp.asarray(starts, bool)[..., None], 0.0, dg)
        if g.ndim == 1:
            dg = dg.sum((0, 1))
    grads = _unlaid(run, (q, k, v, g, beta), dq, dk, dv, dg,
                    None if dbeta is None else run.unlaid(dbeta), dh0, starts)
    dreads = None if d_reads is None or reads is None else _key_headed(run, d_reads).astype(reads.dtype)
    return (*_tabled_gradients(run, grads, taken), dskip, _entered_gradient(run, taken), dreads), kept_


def _taken_up(run, taken):
    """The gradient of the memory each chunk takes up (`taken`, the reverse walk's, `[chunks * HV * Dk, Dv]`),
    `[NC, HV, Dk, Dv]`, zero at a chunk that takes nothing up (which the walk wrote nothing to)."""
    call, table = run.call, run.table
    taken = taken[table.pad:taken.shape[0] - table.pad]
    taken = taken.reshape(-1, call.heads, call.width, call.value_width)
    return jnp.where((table.loads >= 0)[:, None, None, None], taken, 0.0)


def _turned_back(run, taken):
    """`taken` (`_taken_up`'s) turned back by each chunk's load rotation (`table.Table.turning`), its slots'
    own frames; as it is where the call turns none."""
    table = run.table
    if table.turning is None:
        return taken
    rows, after, before = (part.reshape(*taken.shape[:2], -1)[..., None] for part in table.turning)
    shifted = jnp.pad(taken, ((0, 0),) * 2 + ((1, 1), (0, 0)))
    return rows * taken - after * shifted[..., 2:, :] - before * shifted[..., :-2, :]


def _tabled_gradients(run, grads: tuple, taken) -> tuple:
    """`grads` (`_unlaid`'s) with a forked call's entering memories' gradient its given memories', `[B, S',
    HV, Dk, Dv]`: each the sum of what the chunks that took it up gave it (`taken`); `grads` as they are
    for another call."""
    if taken is None:
        return grads
    table = run.table
    # Each chunk taking a given slot up adds to its row's slot (a stored slot's, its storing chunk's walk),
    # its gradient turned back into the slot's frame where the call turns it (`_turned_back`); a slot a chunk
    # adds (`Table.adds`) takes the same gradient as the one it loads.
    returned = _turned_back(run, _taken_up(run, taken))
    given = jnp.zeros((run.batch, table.count, *returned.shape[1:]), jnp.float32)
    for slots in (table.loads, *(() if table.adds is None else (table.adds,))):
        given_slot = (slots > 0) & (slots <= table.count)
        given = given.at[table.rows, jnp.clip(slots - 1, 0, table.count - 1)].add(
            jnp.where(given_slot[:, None, None, None], returned, 0.0), mode="drop")
    return (*grads[:5], given[..., :run.key_width, :run.value_width])


def _entered_gradient(run, taken):
    """A forked call's entry write's gradient `[NC, HV, Dk, Dv]` (`chunk_forward.ForkedTable.entries`): the
    memory's each chunk takes up, which its entry write adds to; None where the call gives none."""
    if taken is None or run.table.entries is None:
        return None
    return _taken_up(run, taken)[..., :run.key_width, :run.value_width]

def _key_kept_backward(run, operands: tuple, laid_do, dht, tiles: Tiles, starts, reads) -> tuple:
    """`kept_backward` under a decay a key dimension (`key_backward.gradients`), its gradients laid back as
    the call's `operands` `(q, k, v, g, beta)` and its reads' where it erases along them."""
    call, g = run.call, operands[3]
    rows, heads, width = call.rows, call.heads, call.width
    # A clamped call's log decays laid, the clamp's derivative's (`chunk_forward.prepared`'s): summed back
    # over its chunk, a log decay below the floor took the terms' fp32 residue where float64's is zero.
    # Applied as the decay's gradient is finished (`key_backward.gradients`).
    clamp = (run.laid(zero_padded(g.astype(jnp.float32), 3, width)).reshape(rows, -1)
             if call.clamped and call.decayed else None)
    (dq, dk, dv, dg, dbeta, dh0, taken, d_reads), key_kept = key_backward.gradients(run, laid_do, dht, tiles,
                                                                                    clamp=clamp)
    dg = None if dg is None else run.unlaid(dg.reshape(rows, heads, width))[..., :run.key_width]
    grads = _unlaid(run, operands, dq, dk, dv, dg, run.unlaid(dbeta), dh0, starts)
    # The reads' gradient a key head's, laid back as the keys' are (`_unlaid`).
    dreads = None if d_reads is None or reads is None else _key_headed(run, d_reads).astype(reads.dtype)
    return (*_tabled_gradients(run, grads, taken), None, _entered_gradient(run, taken), dreads), key_kept


def _grouped_takes(call: Call) -> bool:
    """Whether the grouped read's Triton kernels (`_grouped_read_gradients`' `mamba_ssd.grouped_read_grads`)
    take `call`: on a bundle addressing a GPU's threads (a TPU core's, `mosaic_tpu.MXU`, runs no Triton
    kernel and keeps the Mosaic read), its keys', values' and chunk's widths each a power of two, which
    their tiles load whole; a padded value head of 80 or 96 keeps the Mosaic read."""
    return call.family.addresses_threads and all(n & (n - 1) == 0
                                                 for n in (call.width, call.value_width, call.chunk))


def _grouped_read_gradients(run, dy, leaving):
    """mamba_ssm's group-major SSD read adjoints on the walk's saved boundaries (`_grouped_takes`): dB and dC
    in separate grouped programs (`mamba_ssd.grouped_read_grads`), then their shared d(C Bᵀ) products added.
    The chunks are contiguous (one unpacked sequence); the state planes stay split, no residual joined before
    its bf16 product; every product reads the compensated natural-log prefix, and the boundary trace's
    reduction is the scalar dA's alone."""
    from dew.nn.kernels import mamba_ssd

    call = run.call
    heads, groups = call.heads, call.heads // call.group
    width, values, length = call.width, call.value_width, call.rows

    def tokens(x, count, columns):
        return x.reshape(1, length, count, columns)

    def planes(x, shape):
        return tuple(p[None] for p in x.reshape(shape.parts, call.chunks, heads, width, values))

    entered = planes(run.h, call.memories)
    future = planes(leaving, call.gradient_memories)
    q, k = tokens(run.q, groups, width), tokens(run.k, groups, width)
    x, do = tokens(run.v, heads, values), tokens(dy, heads, values)
    dt = run.beta[None]
    hi, *lo = run.prefix
    ln2 = np.float32(np.log(2.))
    logs, err = two_product(hi, jnp.full_like(hi, ln2), bit_split=True)
    low = err + functools.reduce(jnp.add, (limb * ln2 for limb in lo),
                                 hi * np.float32(np.log(2.) - float(ln2)))
    prefix = (logs[None], low[None])
    grads = mamba_ssd.grouped_read_grads(x, dt, prefix, k, q, do, entered, future,
                                         chunk=call.chunk, interpret=call.interpret)
    dc, db, dcb, prev, after, intra = grads
    ds = dcb.transpose(0, 1, 3, 2, 4).reshape(length, groups * call.chunk)
    # The gate prefix derivative across an entire chunk reads just the two leading state planes, like the
    # memory's own reduction; each key block's partial is left for its existing sum.
    trace = (entered[0].astype(jnp.float32) * future[0].astype(jnp.float32)).sum(-1)
    memory = trace.reshape(call.chunks, heads, width // call.block, call.block).transpose(2, 1, 0, 3)
    return (dc.reshape(length, -1), db.reshape(length, -1), None, prev, after,
            memory.reshape(-1, heads, call.chunks * call.block), ds, intra.reshape(heads, length))


def _read_gradients(run, do, dv, dh, *, grouped):
    """Q/K and scalar rate products. The direct SSD grouping and fused Lightning score are
    independent alternatives to the generic separately stored score gradient."""
    call = run.call
    if grouped:
        return _grouped_read_gradients(run, do, dh)
    # The query/key launch's own call (`Call.at`, as its lowering narrows it), so both choose once.
    if call.fuse_scores and _query_key_split(query_key_call(call))[0] == call.value_width:
        ds, pairs = None, None
    else:
        ds, pairs = _scores_back(run.q, run.k, run.corrected, do, run.prefix, run.taken, run.beta,
                                 issuing(call, _scores_back), scale=run.scale)
        ds = _grouped_scores(ds, call)
    loads = run.table.loads if run.table is not None and run.table.turning is not None else None
    # On the issuer its tiles took for it (`issuing`), as its split above was chosen.
    grads = _query_key(run.q, run.k, run.corrected, do, dv, run.h, dh, ds, run.prefix, run.taken,
                       run.beta, issuing(call, _query_key), scale=run.scale, turn_loads=loads)
    return *grads, ds, pairs


def _read_decay_gradient(run, after, leaving, memory, pairs, after_w, decay_w):
    """Combine local, range and boundary rate terms only for a live scalar-decay adjoint."""
    assert pairs is not None and after_w is not None and decay_w is not None
    call = run.call
    heads, chunks = call.heads, call.chunks
    memory = memory.reshape(-1, heads, chunks, call.block).sum((0, 3))
    ending = functools.reduce(jnp.add, run.prefix).reshape(heads, chunks, call.chunk)[..., -1]
    after, leaving = (x.sum(0).reshape(heads, chunks, call.chunk) for x in (after, leaving))
    return algebra.decay_gradient((pairs + decay_w).reshape(heads, chunks, call.chunk),
                                  after + after_w, leaving, memory, ending).reshape(heads, call.rows).T


def _key_headed(run, x):
    """`[R, H * Dk]`, a key head's, laid back as `[B, T, H, Dk]`."""
    call = run.call
    return run.unlaid(x.reshape(call.rows, call.heads // call.group, call.width))[..., :run.key_width]


def _unlaid(run, operands: tuple, dq, dk, dv, dg, dbeta, dh0, starts) -> tuple:
    """The backward's gradients laid back as the call's operands (`operands`, `(q, k, v, g, beta)`) and in
    their dtypes: the queries' and keys' `[R, H * Dk]` a key head's (fp32, or in their dtype already:
    `_query_key_summed`'s, the delta rule's keys' `_keys_back`'s and the queries' it finishes beside them,
    `_finishes_queries`), the values' `[R, HV * Dv]`, the log decay's and write gates' as the call's (laid
    back already), and the entering memories' `[B * HV * Dk, Dv]` (`chunk_forward._Run.shaped`), zero for a
    row a document starts."""
    call = run.call
    q, k, v, g, beta = operands
    dv = run.unlaid(dv.reshape(call.rows, call.heads, call.value_width))[..., :run.value_width]
    dh0 = run.shaped(dh0)
    if starts is not None:
        dh0 = jnp.where(jnp.asarray(starts, bool)[:, 0, None, None, None], 0.0, dh0)
    return (_key_headed(run, dq).astype(q.dtype), _key_headed(run, dk).astype(k.dtype), dv.astype(v.dtype),
            None if dg is None else dg.astype(g.dtype),
            None if dbeta is None else dbeta.astype(beta.dtype), dh0)


# The fast backward of a decay a head under the delta rule (fla's DAG through the algebra's backward tile
# functions, `algebra.local_gradient` ... `algebra.summed_ranges`), a 16-bit call's: the memory's reverse
# recurrence a sequence at a time (`_reverse`), each chunk's scores' gradient (`_scores_back`), the queries',
# keys' and weights' gradients a key block of a chunk at a time (`_query_key`), and the WY representation's
# (`_system_back`, `_keys_back`); each launch writes its decay's terms a chunk and value
# head, its pairs' summed token by token (`summed_pairs`) and its ranges' by XLA's cumulative sums, which
# XLA adds.



def _local_back_held(call: Call, vb: int) -> Held:
    """`_local_back`'s consumer thread at value block `vb`: the local scores, their decays and masks; then
    their narrow form's product with a block of the output's gradient and its cast (`algebra.local_gradient`:
    the scores are narrowed before the products), in phases: as one, the model overstates ptxas's need.
    Where it forms the values' gradient whole (`Call.walks_values` false), each value block's local part then
    held beside the keys' product with the memory's gradient, then beside the values its gate reads, a phase
    apart from the local product (in one, its overstated need refused the launch)."""
    pair, blocks = call.pair, call.pair_blocks
    held, given = call.held, call.given
    narrow = [*held_tile(held, pair, pair)] * blocks
    # The memory's part of the values' gradient where the walk forms none (`_local_back`'s `stored`): the
    # local part and the product's accumulator and fragments, then the local part and the values the gate
    # reads.
    whole = () if call.walks_values else (
        [*narrow, f32(pair, vb), f32(pair, vb),
         *product_fragments(call, (given, pair, call.block), (call.entered, call.block, vb))],
        [*narrow, f32(pair, vb), *held_tile(given, pair, vb)])
    # A block of query rows' keys against its queries read transposed (`algebra.local_gradient`'s 'local_t'),
    # the blocks' narrow scores before it held; then each block's narrow scores against its rows of a block of
    # the output's gradient ('local_dv'), whose multi-part product issues an accumulator a term (or an order,
    # `Family.apart`) where products overlap: stated two, a write-gated forked call planned its consumers
    # short of ptxas's three and spilled.
    overlapping = call.family.products_overlap and max(held.parts, given.parts) > 2
    sums = product.accumulators(held.parts, given.parts, grouped=call.grouped_terms) if overlapping else 1
    apart = ([[*narrow, *[f32(pair, vb)] * sums]] if sums > 1 else [])
    return Held(phases=(*apart,
        [f32(pair, pair)] * 2 + masks(pair, pair) + [*held_tile(held, pair, pair)] * (blocks - 1)
        + product_fragments(call, (given, pair, call.block), (given, call.block, pair),
                            rhs_transposed=True),
        [*narrow, f32(pair, vb), *held_tile(_value_grads(call), pair, vb),
         *product_fragments(call, (held, pair, pair), (given, pair, vb))], *whole))


def _local_back_staged(call: Call, vb: int, *, gates: bool = False) -> tuple:
    """`_local_back`'s staging tiles and landings at value block `vb`: the scores' narrow form, a block of
    pairs a tile (one tile of them all where its blocks loop, `Call.loops_pairs`, a block's rows at its
    place), and a value block's gradient's landing, in the form it leaves in (`_local_values`)."""
    pair, blocks = call.pair, call.pair_blocks
    staging = (staging_tiles(call.family, call.held, (blocks * pair, pair)) if call.loops_pairs
               else staging_tiles(call.family, call.held, *[(pair, pair)] * blocks))
    return staging, {"row": _local_values(call, gates=gates).landing(pair, vb)}


def _local_values(call: Call, *, gates: bool) -> Operand:
    """The form `_local_back` leaves its gradient in: where it `gates` the values (forming them whole without
    the delta rule, `Call.walks_values` false), their gradient leaves it whole, the gate's and the skip's
    terms in it, its one reader the call's own result (`_query_key` streams none): the operands' form,
    rounded once in the launch, no XLA pass narrowing an fp32 tile after it. Otherwise `_value_grads`', which
    later launches read."""
    return finished_form(call, once=True) if gates or call.unit_write else _value_grads(call)


def _local_slab(call: Call, *, gates: bool):
    """The widest value slab whose streamed operands, score staging and landing fit the CTA."""
    whole = not call.walks_values
    base = stream_blocks(queries=((call.chunk, call.width), call.given),
                         keys=((call.chunk, call.width), call.given))
    base |= (vector_blocks(call, *head_names(call))
             | vector_blocks(call, *head_names(call, column=True), rows=call.chunk))
    held = functools.partial(_local_back_held, call)
    staged = functools.partial(_local_back_staged, call, gates=gates)
    unit = call.value_block
    for span in whole_blocks(call.value_width, unit):
        blocks = base | stream_blocks(out=((call.chunk, span), call.given),
                                      **({'leaving': ((call.width, span), call.entered)} if whole else {}),
                                      **({'values': ((call.chunk, span), call.given)} if gates else {}))
        vb = fitting_block(call, held, staged, span, unit)
        staging, landing = staged(vb)
        if span == unit or launch_fits(call, held(vb), (staging, landing), blocks):
            return span, vb, blocks, staging, landing
    raise ValueError('the padded value width contains no value block')


def _local_looped(call: Call, stacked: tuple, block: Callable, read: tuple, out_grads: Callable,
                  stored: Callable, value_blocks: int, sizes: tuple[int, float]) -> None:
    """`_local_back`'s walk where its launches loop (`Call.loops_pairs`): a key block at a time in a loop,
    each block of query rows from its own on scored (`algebra.local_scores`) and staged at its place in one
    tile (`stacked`, `_local_back_staged`), then each of its `value_blocks` value blocks' products over them
    in a loop into one accumulator, `stored(c, j, dv)`; `read` the prefix's rows and columns
    (`prefix_reader`), `sizes` a value block's width and the scale."""
    pair, blocks, family = call.pair, call.pair_blocks, call.family
    (rows_of, columns_of), (vb, scale) = read, sizes
    issue = Issuer(call)

    def placed(r):
        return tuple(ref.at[pl.ds(r * pair, pair)] for ref in stacked)

    def key_block(c, carry):
        prefix = rows_of(c)

        def scored(r, carry):
            scores = algebra.local_scores(
                functools.partial(block, "keys", c), call.width // call.block, prefix,
                functools.partial(block, "queries", r), functools.partial(columns_of, r), (r - c) * pair,
                scale, call.held.dtype, issue.summed, apart=call.apart, plain=call.plain_decays)
            operands.staged(call, scores, placed(r))
            return carry

        jax.lax.fori_loop(c, blocks, scored, None)
        for j in range(value_blocks):
            def one(r, acc, j=j):
                product = ("local_dv", Parts(placed(r), call.held.dtype), out_grads(j, r))
                return issue.summed([product], into=acc)

            stored(c, j, jax.lax.fori_loop(c, blocks, one, family.as_tile(family.zeros((pair, vb)))))
        return carry

    jax.lax.fori_loop(0, blocks, key_block, None)


@lowered_once
def _local_back(q, k, do, prefix: tuple, taken, call: Call, *, scale: float, dh=None, v=None, beta=None,
                skip=None):
    """`[R, HV * Dv]`: the corrected values' gradient from each chunk's own output (`algebra.local_gradient`,
    fla's chunk_bwd_dv_local), its scores in the held operand's form (fla's rounding under the delta rule and
    mamba_ssm's for a rounded call; fp32's three parts for an unrounded call without the delta rule, as its
    forward's output holds them: rounded to the operands' 16 bits, its write gate's gradient `sum(v du)` lost
    the portable math's precision), a program a chunk and value head (persistent): apart from the memory's
    reverse walk (`_reverse`), whose tiles beside these spill. A program walks its chunk's key rows a block
    of `Call.pair` at a time against each block of query rows from its own on, its operands read once.
    Where the walk forms no values' gradient (`Call.walks_values` false: `dh` the memory's gradient each
    chunk leaves, `_reverse`'s), it forms them whole, fla's chunk_bwd_dv: the keys' product with `dh`
    decayed to the chunk's end added, the values' gate taken where `v` and `beta` are given and the skip's
    where `skip` is (`_values_gated_back`), the gradient in `_local_values`' form beside each value block's
    part of beta's and the skip's sums `[Dv / BV, HV, R]` fp32, as the walk's gate formed them."""
    call = issuing(call, _local_back)
    chunk, pair, blocks = call.chunk, call.pair, call.pair_blocks
    width, value_width, family = call.width, call.value_width, call.family
    gates, skips, whole = v is not None, skip is not None, not call.walks_values
    given, grads = call.given, _local_values(call, gates=gates)
    # A value row a block at a time, from the whole width down to whole value tiles (`Call.value_block`).
    slab, vb, tiles, staged, lands = _local_slab(call, gates=gates)

    def program(at, q_ref, k_ref, do_ref, *refs, streams, staging, landing):
        limbs = call.prefix_limbs
        prefix_refs, column_refs, refs = refs[:limbs], refs[limbs:2 * limbs], refs[2 * limbs + 1:]
        dh_ref, refs = (refs[0], refs[1:]) if whole else (None, refs)
        v_ref, beta_ref, refs = (refs[0], refs[1], refs[2:]) if gates else (None, None, refs)
        skip_ref, refs = (refs[0], refs[1:]) if skips else (None, refs)
        dv_ref, *gated_ref = refs
        n, h = at["chunks"], at["heads"]
        first = n * chunk
        keyed = h // call.group * width
        offset = at['values'] * slab if slab < value_width else 0
        views = stream_views(queries=given.views(q_ref, first, chunk, keyed, width),
                             keys=given.views(k_ref, first, chunk, keyed, width),
                             out=given.views(do_ref, first, chunk, h * value_width + offset, slab))
        vectors = {**dict(zip(head_names(call), prefix_refs, strict=True)),
                   **dict(zip(head_names(call, column=True), column_refs, strict=True))}
        streamed = family.copies_vectors
        if streamed:
            views |= vector_views(n, h, **vectors)
        if whole:
            # The memory's gradient the chunk leaves, as the walk cast it for its product (`Call.entered`:
            # a limbed call's leading limb), and the values the gate reads.
            views |= stream_views(leaving=call.entered.views(dh_ref, (n * call.heads + h) * width, width,
                                                             offset, slab))
            if gates:
                views |= stream_views(values=given.views(v_ref, first, chunk, h * value_width + offset, slab))
        read = prefix_reader(call, vectors, h, streamed=streamed, first=first)
        last = first + chunk - 1

        def step(index, slots, carry, accumulators, loaded=None):
            del index
            found = read(slots) if streamed else loaded
            assert found is not None, "a family that streams no vectors loads them in the prologue"
            rows_of, columns_of = found

            def block(name, r, c):
                return stream_tile(slots, name, given, rows=pl.ds(r * pair, pair),
                                   columns=pl.ds(c * call.block, call.block))

            def stored(c, j, dv):
                rows, columns = pl.ds(c * pair, pair), pl.ds(j * vb, vb)
                if whole:
                    # The memory's part, its keys' product with the gradient the chunk leaves decayed to the
                    # chunk's end, then the gate (`algebra.reverse_carried`'s, as the walk formed it).
                    memory = Issuer(call).summed([
                        ("values_dv", block("keys", c, i),
                         stream_tile(slots, "leaving", call.entered, rows=pl.ds(i * call.block, call.block),
                                     columns=columns))
                        for i in range(width // call.block)])
                    ending = tuple(jnp.full((pair,), family.entry_of(ref.at[h], last)) for ref in prefix_refs)
                    decay = algebra.range_decay(ending, rows_of(c), plain=call.plain_decays)
                    dv = memory * decay[:, None] + dv
                    if gates:
                        out = stream_tile(slots, "out", given, rows=rows, columns=columns)
                        dv = _gated_values_stored(call, slots, columns, out, dv,
                                                  (beta_ref, skip_ref, gated_ref), h,
                                                  pl.ds(first + c * pair, pair), offset // vb + j, rows=rows)
                grads.store(dv_ref, dv, first + c * pair, pair, h * value_width + offset + j * vb, vb,
                            family=family, smem=landing["row"])

            def out_grads(j, r):
                return stream_tile(slots, "out", given, rows=pl.ds(r * pair, pair), columns=pl.ds(j * vb, vb))

            if call.loops_pairs:
                _local_looped(call, staging[0], block, (rows_of, columns_of), out_grads, stored,
                              slab // vb, (vb, scale))
                return carry, accumulators
            # Each key block's gradient in turn: each block of query rows from its own on, its scores staged
            # once for every value block's product with its rows of the output's gradient.
            for c in range(blocks):
                issue = Issuer(call, {"local_dv": list(staging[:blocks - c])})
                pairs = [(functools.partial(block, "queries", r), functools.partial(columns_of, r),
                          (r - c) * pair) for r in range(c, blocks)]
                algebra.local_gradient(
                    functools.partial(block, "keys", c), width // call.block, rows_of(c), pairs,
                    lambda j, r, c=c: out_grads(j, c + r), slab // vb, scale, call.held.dtype, issue,
                    issue.summed, emit=functools.partial(stored, c), apart=call.apart,
                    plain=call.plain_decays)
            return carry, accumulators

        return mosaic.Walk(views, step, prologue=None if streamed else lambda: read(None))

    model = pair * pair * blocks * (blocks + 1) * (width + slab) + 2 * chunk * width * slab * whole
    out_type = (grads.shape(call.heads * value_width),
                *((TokenLaid((value_width // vb, call.heads, call.rows)),) * gates),
                *((TokenLaid((2 * (value_width // vb), call.heads, call.rows)),) * skips))
    inputs = (q, k, do, *prefix, *prefix, taken, *((dh,) if whole else ()), *((v, beta) if gates else ()),
              *(() if skip is None else (skip.astype(jnp.float32),)))
    grid = {'chunks': call.chunks, 'heads': call.heads}
    if slab < value_width:
        grid['values'] = value_width // slab
    launched = launch_kernel(program, call, rows=0, out_type=out_type, grid=tuple(grid.values()),
                             grid_names=tuple(grid), blocks=tiles, stages=1,
                             live=chunk_liveness(3 + 2 * len(prefix)),
                             steps=1, model=model, held=_local_back_held(call, vb), staging=staged,
                             landing=lands, persistent=True)(*inputs)
    return launched if whole else launched[0]


def _sum_skip_bands(hi: jax.Array, lo: jax.Array, axes: tuple[int, ...]) -> jax.Array:
    """Sum two-band skip terms `(hi, lo)` over `axes`, joining each row's bands first when the high words
    alone could overflow across the reduced axes (or hold a nonfinite value)."""
    count = math.prod(hi.shape[axis] for axis in axes)
    bound = jnp.float32(np.finfo(np.float32).max / count)
    safe = jnp.max(jnp.abs(hi), axis=axes, keepdims=True) <= bound
    return compensated_sum(jnp.where(safe, hi, hi + lo), axes,
                           residual=jnp.where(safe, lo, jnp.float32(0.0)))


def _gate_back(run, call: Call, dv2, gated: list, laid_do, skip) -> tuple:
    """`(dv, dbeta, dskip)` without the delta rule, where the values gated, `u = v beta`, are the corrected
    ones: the reverse walk's gradients through the gate and the skip and its value blocks' sums of beta's and
    the skip's, where it formed them (`gated`); else the same from its gradient of the values gated `dv2`,
    elementwise in fp32, beta's sum over the value columns in the rows' own layout, and the skip's from the
    output's gradient `laid_do`. `dskip` None without a `skip`."""
    if gated:
        dbeta, *skipped = gated
        # The skip's terms summed over the call's tokens alone: the walk visits the chunks of the rows'
        # sequences and leaves a laid chunk no sequence takes unwritten (non-finite where a packed call's
        # table holds one, the SSD's skip gradient on every draw).
        if skipped:
            unlaid = run.unlaid(jnp.moveaxis(skipped[0], 2, 0))
            dskip = _sum_skip_bands(unlaid[:, :, 0::2, :], unlaid[:, :, 1::2, :], (0, 1, 2))
        else:
            dskip = None
        return dv2, dbeta.sum(0).T, dskip
    rows, heads, columns = call.rows, call.heads, call.value_width
    du = dv2.astype(jnp.float32).reshape(rows, heads, columns)
    values = call.given.joined(run.v).reshape(rows, heads, columns)
    (dv, dbeta), dskip = algebra.gated_values_back(du, values, run.beta.T), None
    if skip is not None:
        read = call.given.joined(laid_do).reshape(rows, heads, columns)
        skipped, skip_hi, skip_lo = algebra.skipped_bands(read, values, skip.astype(jnp.float32)[:, None])
        dv, dskip = dv + skipped, _sum_skip_bands(skip_hi, skip_lo, (0,))
    return dv.reshape(rows, heads * columns), dbeta, dskip

def _reverse_held(call: Call, bv: int) -> Held:
    """What `_reverse`'s consumer thread holds at value block `bv`: the memory's gradient carried, its key
    slices in fp32, and the one it gives the chunk before as it is summed; a step's two fp32 tiles at once,
    the corrected values' gradient beside the local one it adds or the decayed output's gradient read after
    it (`algebra.reverse_carried`: the local one folds into it before the read forms; one fp32 tile, the
    read, where it forms no values' gradient, `Call.walks_values`), beside the output's gradient, a memory
    slice as an operand, and the stored tiles' casts; under a decay a key dimension a key slice of the memory
    entered, widened for the memory decay's sum. A block of the chunk's rows at a time (`Call.pair`)."""
    chunk, walks = call.pair, call.walks_values
    held, given = call.held, call.given
    keyed, _, read = _reverse_operands(call)
    return Held(carried=[f32(call.width, bv)] * 2, phases=(
        [f32(chunk, bv)] * (1 + walks) + [f32(call.block, bv)] * (call.per_key and call.decayed)
        + held_tile(given, chunk, bv)
        + held_tile(held, call.block, bv) + held_tile(call.memories, call.block, bv)
        + held_tile(_value_grads(call), chunk, bv) * walks
        # The step's products' fragments, issued in turn (`algebra.reverse_carried`): the keys against the
        # memory's gradient staged ('values_dv'); the queries read transposed against the output's gradient
        # read ('reads', `_reverse_operands`); with the delta rule the weights read transposed against the
        # corrected values' gradient ('weights_dv').
        + largest_live_set(
            *([product_fragments(call, (keyed, chunk, call.block), (held, call.block, bv))] * walks),
            product_fragments(call, (keyed, call.block, chunk), (read, chunk, bv)),
            *([product_fragments(call, (held, call.block, chunk), (held, chunk, bv))] if call.delta else [])),
        [f32(chunk, bv)] * (1 + walks + _coarse_reads(call))
        + held_tile(given, chunk, call.block) * _coarse_reads(call)
        + [f32(call.block, bv)] * _reverse_sums(call)))


def _reverse_sums(call: Call) -> int:
    """The fresh sums `_reverse`'s step holds at once beside its two fp32 tiles, its operands staged in shared
    memory: where its products' operands take three parts (`Issuer.apart`: a write held whole, lightning
    attention's, its memory's gradient and the decayed output's in fp32's three parts) and a family's
    products overlap, every key slice's terms of both its products ('values_dv' and 'reads',
    `algebra.reverse_carried`), each term its own accumulator, as the states and output walks state theirs;
    else none. Unstated, lightning attention's reverse walk understated its peak under the registers a thread
    launches with, so no register moved to its consumers and ptxas spilled at every rung of its ladder (row
    6816)."""
    keyed, held, read = _reverse_operands(call)
    if not call.family.products_overlap or max(keyed.parts, held.parts, read.parts) <= 2:
        return 0
    # 'values_dv''s terms where the walk forms the values' gradient (`Call.walks_values`), and the coarse
    # read's, a query part's each (`algebra._read_product`).
    return (call.width // call.block) * (len(product.terms(keyed.parts, held.parts)) * call.walks_values
                                         + len(product.terms(keyed.parts, read.parts))
                                         + len(product.terms(keyed.parts, 1)) * _coarse_reads(call))


def _reverse_operands(call: Call) -> tuple[Operand, Operand, Operand]:
    """`_reverse`'s step's product operands (`algebra.reverse_carried`): the keys (the held memory's rows
    under a decay a key dimension, the keys as given else), the held memory's gradient, and the output's
    gradient read (`reads`: the gradient as given under a decay a key dimension, else decayed in fp32 and
    staged in two parts under a decay a head, a value tile's own parts where it holds more)."""
    held = call.held
    if call.per_key:
        return held, held, call.given
    return call.given, held, Operand(call.rows, 2 if held.parts == 1 else held.parts, jnp.dtype(jnp.float32),
                                     stacked=call.family.copies_in_pieces)


def _coarse_reads(call: Call) -> bool:
    """Whether the reverse walk's read product takes a coarse leading term (`algebra._read_product`): a scalar
    decay's bf16 or fp32 call whose memory is held in fp32's three parts, the decayed output gradient read in
    as many, its queries a bf16 part or fp32's three (without it, an fp32 rated call's initial memory's
    gradient lay past the portable math's distance from float64)."""
    return (not call.per_key and call.given.dtype in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32))
            and call.held.parts > 2)


def _reverse_issuer(call: Call, sliced, chunked, second) -> algebra.Issue:
    """`_reverse`'s step's products' issuer over its staging tiles: a key slice's (`sliced`), a chunk's
    (`chunked`) and the spare chunk tile (`second`). The decayed output gradient fp32 as two parts against the
    queries (fla's split product, 16 of its significand's bits; one part loses the initial memory's gradient
    the port's precision). Its first part reuses the memory products' tile, each consumed before the next
    stages; an fp32 call's two parts are the memory products' own (a third takes the product's parts apart,
    each its own accumulator, and spills). Where the reads take a coarse term
    (`_coarse_reads`) it stages in `second`, which the reads' three parts leave free."""
    issuer = Issuer(call, {"values_dv": sliced, "weights_dv": chunked,
                           "reads": chunked if len(chunked) > 1 else (*chunked, second)})
    if _coarse_reads(call):
        issuer.buffers["coarse_reads"] = (second,)
    return issuer


def _compensated_values(issuer: Issuer, name: str, blocks: list) -> jax.Array:
    """The sum of `blocks`' products `lhs @ rhs` (`algebra.scores_gradient`'s `ds`, operands in bf16 parts)
    compensated across the blocks: each block's smaller parts' products in an accumulator of their own, then
    its leading parts' product in another, each such partial halved and added as it is read to a running total
    with its rounding carried, the total and its carry rounded once and doubled (`precision.issued_total`, as
    `templates.attention`'s compensated blocks sum). A cancellation among the blocks' products leaves
    no residual the compensated sum's precision does not (rows 15301, 15314); halved, neither the running
    total nor TwoSum's difference passes fp32's range before a later partial brings it back (a finite score
    near fp32's largest read NaN or inf in fp32's own frame). Within one product the
    tensor core's own order and truncation stand (row 15315)."""
    def part(operand: Parts, index: int) -> Parts:
        return Parts((operand.refs[index],), operand.dtype if len(operand.refs) == 1 else jnp.bfloat16)

    terms = product.terms(len(blocks[0][0].refs), len(blocks[0][1].refs))
    (lead_left, lead_right), smaller = terms[-1], terms[:-1]

    def partials():
        for lhs, rhs in blocks:
            if smaller:
                yield issuer.summed([(name, part(lhs, i), part(rhs, j)) for i, j in smaller])
            yield issuer.summed([(name, part(lhs, lead_left), part(rhs, lead_right))])

    return issued_total(partials(), scale_exponent=-1)


def _reverse_views(call: Call, q_ref, k_ref, w_ref, do_ref, local_ref, h, walked, walked_width: int,
                   key_start, key_width: int) -> dict:
    """`_reverse`'s walked streams' views for value head `h`'s `walked_width` columns from `walked`: step `f`
    the chunk `chunks - 1 - f`, a sequence's chunks from its last, walked forward; the queries' `key_width`
    columns from `key_start` (a program's key block, `states.walked_keys`); the keys' and the local gradient's
    where it forms the values' gradient (`Call.walks_values`), which takes the key head whole."""
    width, value_width, given = call.width, call.value_width, call.given
    keyed, key_columns = _reverse_keyed(call, h)
    value_columns = h * value_width + walked
    held = call.held
    valued = {"keys": keyed.views(k_ref, 0, call.rows, key_columns, width),
              "local": _value_grads(call).views(local_ref, 0, call.rows, value_columns, walked_width)}
    return stream_views(lambda f: (call.chunks - 1 - f, 0),
                        queries=keyed.views(q_ref, 0, call.rows, key_columns + key_start, key_width),
                        **(valued if call.walks_values else {}),
                        **({"w": held.views(w_ref, 0, call.rows, h * width, width)} if call.delta else {}),
                        out=given.views(do_ref, 0, call.rows, value_columns, walked_width))


def _entered_views(call: Call, entered_ref, h, walked, walked_width: int) -> dict:
    """The per-key reverse walk's streams of the memory each chunk entered (`memory`, the forward's, in
    `call.memories`' form), a key slice `entered{i}` each, value head `h`'s `walked_width` columns from
    `walked`: step `f` the chunk `chunks - 1 - f`'s slice, as `_reverse_views`' steps, its ring prefetching it
    for the memory decay's sum: read from global memory in the step, its load in the accumulator's layout
    stalls the walk's consumer at every key slice."""
    slices = call.width // call.block
    whole = call.memories.views(entered_ref, 0, call.chunks * call.heads * call.width, walked, walked_width)
    views: dict = {}
    for i in range(slices):
        # The slice's block of rows: chunk-major, then head, then key slice (`memory`'s rows).
        views |= stream_views(lambda f, i=i: (((call.chunks - 1 - f) * call.heads + h) * slices + i, 0),
                              **{f"entered{i}": whole})
    return views


def _reverse_keyed(call: Call, h) -> tuple[Operand, object]:
    """The form and columns of the queries and keys `_reverse` takes for value head `h`: the key head's as
    given under a decay a head; under one a key dimension each value head's own, gated (`key_gated`'s
    queries, `key_decayed_write`'s keys) and held."""
    if call.per_key:
        return call.held, h * call.width
    return call.given, h // call.group * call.width


def _reverse_launched(program, call: Call, tiles: Tiles, batch: int, sequences: int, *,
                      table: Table | None, walks: int, walk_call: Call):
    """`_reverse`'s `program` launched (`launch_kernel`): its outputs, its walked streams and its final
    memories' streams, a program walking `tiles.walkers` value blocks of `walk_call`'s keys (a key block of
    them where the states walk takes one, `states.walked_keys`); the corrected values' gradient where
    it forms them (`Call.walks_values`), under a decay a key dimension the memory decay's sums, and a forked
    call's `table`'s (`table_returned`); its staging and landing tiles, its
    walk over the laid sequences' mean of chunks (its walks' table the `walks`-th operand, `sequence_live`)
    and its register model (`_reverse_held`, `table_held`)."""
    chunk, bv = call.chunk, tiles.block_v
    walked_width = bv * tiles.walkers
    width, value_width, given = call.width, call.value_width, call.given
    final = Operand(batch * call.heads * width, 1, jnp.dtype(jnp.float32))
    values = _value_grads(call)
    key_decays = call.per_key and call.decayed
    out_type = (call.memories.shape(value_width),
                *((values.shape(call.heads * value_width),) if call.walks_values else ()),
                TokenLaid((batch * call.heads * width, value_width), 0),
                *((TokenLaid((value_width // bv, call.chunks * call.heads * width)),) * key_decays))
    keyed, key_width = _reverse_keyed(call, 0)[0], walk_call.width
    valued = {"keys": ((chunk, width), keyed), "local": ((chunk, walked_width), _value_grads(call))}
    blocks = stream_blocks(queries=((chunk, key_width), keyed), **(valued if call.walks_values else {}),
                           **({"w": ((chunk, width), call.held)} if call.delta else {}),
                           out=((chunk, walked_width), given))
    if key_decays:
        # The memory each chunk entered, a key slice a stream (`_entered_views`).
        blocks |= stream_blocks(**{f"entered{i}": ((call.block, walked_width), call.memories)
                                   for i in range(width // call.block)})
    finals = stream_blocks(**{f"final{i}": ((call.block, walked_width), final)
                              for i in range(key_width // call.block)})
    out_type = (*out_type, *(() if table is None else table_returned(call, table, batch)))
    # The memory's carried gradient: three memory products a chunk, two without the delta rule's weights.
    steps = call.chunks / sequences
    held = call.held
    final_landing, after = final_memory_landing(call, bv)
    # A sequence and head's value blocks adjacent in the launch's order, reading its keys while L2 holds them,
    # and a value block's key blocks reading its output's gradient (`states._states_launched`).
    grid = {"sequences": sequences, "heads": call.heads, "blocks": value_width // walked_width}
    if key_width != width:
        grid["key_blocks"] = width // key_width
    return launch_kernel(program, call, rows=0, out_type=out_type, grid=tuple(grid.values()),
                         # Two deep where the block holds both, else one: fp32's two parts and 256-wide keys
                         # overflow an H100's block.
                         grid_names=tuple(grid), blocks=blocks, stages=(1, 2),
                         walks_roles=True,
                         steps=steps, model=2 * (1 + call.walks_values + call.delta) * chunk * key_width
                         * walked_width * steps,
                         held=table_held(_reverse_held(walk_call, bv), call, table, bv),
                         consumers=tiles.walkers, reducing=_coarse_reads(call),
                         live=sequence_live(walks),
                         staging=(*staging_tiles(call.family, held,
                                                 *dict.fromkeys(((call.block, bv), (call.pair, bv)))),
                                  (call.family.staged_memory((call.pair, bv), held.stored),)),
                         once=finals,
                         landing={**memory_landing(walk_call, bv),
                                  **{f"corrected{b}": values.landing(call.pair, bv)
                                     for b in range(call.pair_blocks if call.walks_values else 0)},
                                  **final_landing, **table_landing(call, table is not None, bv)},
                         after=after)


@lowered_once
def _reverse(q, k, w, do, local, prefix: tuple, dht, sequences, call: Call, tiles: Tiles, *,
             scale: float, memory=None, table: Table | None = None):
    """`(dh [chunks * HV * Dk, Dv], dv [R, HV * Dv], dh0 [B * HV * Dk, Dv])`: the gradient of the memory each
    chunk leaves as `call.memories`, the corrected values' gradient in `_value_grads`' form (their own
    output's, `local`, `_local_back`'s, and the memory's, `algebra.reverse_carried`) and each row's initial
    memory's gradient, fp32, each sequence's chunks from its last over a value block, the states launch's
    (`tiles.block_v`; fla's dhu). `q`, `k`, `w`, `do` and `local` are laid as the forward's and `prefix` the
    decay's; `dht` `[B * HV * Dk, Dv]` fp32 each row's final memory's gradient. A program walks
    `tiles.walkers` value blocks of its sequence and head, one a consumer role, as the states launch does.
    Where it forms no values' gradient (`Call.walks_values`: without the delta rule and a key dimension's
    decay, whose dv `_local_back` forms whole) there is no `dv` output and `local` is None; without the delta
    rule `w` is None and the memory's gradient takes no `w^T dv` (`algebra.reverse_carried`). Under a decay a
    key dimension `memory` is the memories each chunk enters (`call.memories`), and a
    fourth output `[Dv / BV, chunks * HV * Dk]` fp32 each value block's part of the memory decay's gradient
    `sum(h dh)` (`algebra.key_memory_decay`) from the memory's gradient the walk holds, its key rows a tile's
    (where the keys' columns met them, no layout held on an sm90). A forked call's `table`
    returns its slots' gradients (`Returning`): the gradient of the memory each chunk takes up, an output
    after the rest (`table_returned`'s first; its stored slots' sums no caller reads). On the bundle its
    tiles take for it (`mainloop.issuing`)."""
    call = issuing(call, _reverse)
    chunk, width, value_width, family = call.chunk, call.width, call.value_width, call.family
    grads = _value_grads(call)
    # A key block a program where the states walk takes one (`states.walked_keys`), as fla's chunk_bwd_dh.
    _, key_width, walk_call = walked_keys(call, tiles, table)
    bv, slices, walkers = tiles.block_v, key_width // call.block, tiles.walkers
    walked_width = bv * walkers
    batch, chunks = dht.shape[0] // (call.heads * width), call.chunks
    final = Operand(dht.shape[0], 1, jnp.dtype(jnp.float32))
    producer = call.producer(_reverse)
    key_decays = call.per_key and call.decayed
    assert key_decays == (memory is not None), (
        "the walk takes the memories under a live decay a key dimension")
    returns = 0 if table is None else 1 + (table.held > 0)

    def program(at, q_ref, k_ref, w_ref, do_ref, local_ref, *refs, streams, staging, landing):
        prefix_refs, (dht_ref, seq_ref, *refs) = refs[:len(prefix)], refs[len(prefix):]
        entered_ref, refs = (refs[0], refs[1:]) if key_decays else (None, refs)
        taken = 0 if table is None else len(table.returning)
        table_refs, refs = refs[:taken], refs[taken:]
        refs, returned_refs = refs[:len(refs) - returns], refs[len(refs) - returns:]
        dh_ref, *refs = refs
        dv_ref, (dh0_ref, *decay_ref) = (refs[0], refs[1:]) if call.walks_values else (None, refs)
        j, s, h = at["blocks"], at["sequences"], at["heads"]
        key_start = at["key_blocks"] * key_width if key_width != width else 0
        sequence = tables.unpacked(Walked, lambda i: call.family.entry_of(seq_ref.at[s], i))
        row = sequence.row
        roled = role_tiles(staging, landing, walkers)
        walked = j * walked_width

        def memory(base, i):
            return (base * call.heads + h) * width + key_start + i * call.block

        views = _reverse_views(call, q_ref, k_ref, w_ref, do_ref, local_ref, h, walked, walked_width,
                               key_start, key_width)
        if entered_ref is not None:
            views |= _entered_views(call, entered_ref, h, walked, walked_width)
        final_views = stream_views(**{f"final{i}": final.views(dht_ref, memory(row, i), call.block, walked,
                                                               walked_width) for i in range(slices)})
        walked_streams = family.opened(streams["walked"], views)
        leaving = family.opened(streams["once"], final_views)

        # Each key slice's part of the memory's gradient and each block's corrected values', a store each in
        # flight.
        before_store = walk_stores(family, memory_stores(walk_call) + call.pair_blocks * call.walks_values)

        def step(role):
            (*staged, (second,)), lands = roled(role)
            sliced, chunked = staged[0], staged[-1]  # a key slice's operand, a block's where wider
            issue = _reverse_issuer(call, sliced, chunked, second)
            return functools.partial(_reverse_step, lands, issue, walked + role * bv, pl.ds(role * bv, bv))

        def _reverse_step(lands, issue, column, columns, f, slots, grad, accumulators):
            n = chunks - 1 - f
            load_scale = turn_load_scale(
                family, table_refs[0] if table is not None and table.turning is not None else None, n)
            @stored_unless(call, lambda: sequence.quiet_at(n, back=True))
            def _():
                for i, part in enumerate(grad):
                    memory_stored(call, dh_ref, part, i, memory(n, i), column, bv, lands, before_store)
                    if entered_ref is not None:
                        entered = stream_tile(slots, f"entered{i}", call.memories, columns=columns)
                        decayed_mem = algebra.key_memory_decay(entered.value(), part)
                        call.family.vector_written(
                            decay_ref[0].at[column // bv, pl.ds(memory(n, i), call.block)],
                            decayed_mem if load_scale is None else decayed_mem * load_scale)

            def stored(b, dv):
                # Block `b`'s corrected values' gradient, as it is formed.
                @stored_unless(call, lambda: sequence.quiet_at(n, back=True))
                def _():
                    before_store()
                    grads.store(dv_ref, dv, n * chunk + b * call.pair, call.pair, h * value_width + column,
                                bv, family=family, smem=lands[f"corrected{b}"], wait=False)

            grad = _reverse_carried(walk_call, slots, grad, columns, issue, prefix_refs, h, n, scale=scale,
                                    emit=stored if call.walks_values else None)
            return grad, accumulators

        # The sequence walked from its last chunk: its gradient the final's where it gives one, the initial
        # memory's where it takes one.
        backward = sequence._replace(first=chunks - sequence.first - sequence.chunks, takes=sequence.gives,
                                     gives=sequence.takes)
        sequence_walk(walk_call, final, "final", (leaving, final_views), (walked_streams, views), step,
                      backward, lambda role, i: dh0_ref.at[pl.ds(memory(row, i), call.block),
                                                           pl.ds(walked + role * bv, bv)], bv,
                      landing=lambda role: roled(role)[1].get("final"), walkers=walkers, producer=producer,
                      table=returned_by(table, table_refs, returned_refs, call, h,
                                        lambda role: walked + role * bv, bv, row,
                                        lambda role: roled(role)[1]["table"]))

    # Its operands in order and the index of its walks' table (`sequences`, `sequence_live`'s) among them:
    # the keys in place of weights without the delta rule, and the output's gradient in that of the local
    # one a walk forming no values' gradient reads none of (operands no step reads).
    walked = (q, k, k if w is None else w, do, do if local is None else local, *prefix, dht, sequences)
    operands, walks = (*walked, *(() if memory is None else (memory,)),
                       *(() if table is None else table.returning)), len(walked) - 1
    launched = _reverse_launched(program, call, tiles, batch, sequences.shape[0], table=table,
                                 walks=walks, walk_call=walk_call)(*operands)
    # A forked call's stored slots' gathered gradients the walk alone reads.
    return launched[:-1] if returns == 2 else launched


def _reverse_carried(call: Call, slots, grad: list, columns, issue: algebra.Issue, prefix: tuple, h, n, *,
                     scale: float, emit: Callable | None) -> list:
    """`_reverse`'s step's algebra on chunk `n` of head `h`: the memory's gradient carried through the chunk
    and the corrected values' (`algebra.reverse_carried`; under a decay a key dimension
    `algebra.key_reverse_carried`, each key slice's rows decayed across the chunk by `exp2(g_last)` a
    column's), from the walk's tiles (`slots`, the value block's `columns`) and the refs of the prefix
    (`_reverse`'s), a block of the chunk's rows at a time (`Call.pair`): the memory entered's gradient, each
    block's corrected values' gradient to `emit(b, dv)` as it is formed."""
    chunk, pair = call.chunk, call.pair
    family, held, width = call.family, call.held, call.width
    last = n * chunk + chunk - 1

    def block(name, operand, i, b=None):
        return stream_tile(slots, name, operand, rows=None if b is None else pl.ds(b * pair, pair),
                           columns=pl.ds(i * call.block, call.block))

    def rowed(name, operand, b):
        return stream_tile(slots, name, operand, rows=pl.ds(b * pair, pair), columns=columns)

    keyed = _reverse_keyed(call, h)[0]
    weights = functools.partial(block, "w", held) if call.delta else None
    if call.per_key:
        keys, queries = (functools.partial(block, name, keyed) for name in ("keys", "queries"))
        local = stream_tile(slots, "local", _value_grads(call), columns=columns).value().astype(jnp.float32)
        out = stream_tile(slots, "out", call.given, columns=columns)

        def last_row(ref, i):
            return family.rows_of(ref.at[last, pl.ds(h * width + i * call.block, call.block)])

        kept = [algebra.raised_decay(tuple(last_row(ref, i) for ref in prefix),
                                     plain=call.plain_decays)[:, None] for i in range(width // call.block)]
        grad, dv = algebra.key_reverse_carried(grad, keys, weights, queries, out, local, kept, held.dtype,
                                               issue)
        if emit is not None:
            emit(0, dv)
        return grad
    spans = [pl.ds(n * chunk + b * pair, pair) for b in range(call.pair_blocks)]
    prefixes = [tuple(family.rows_of(ref.at[h, span]) for ref in prefix) for span in spans]
    ending = tuple(jnp.full((pair,), family.entry_of(ref.at[h], last)) for ref in prefix)
    kept = [algebra.raised_decay(tuple(jnp.full((call.block,), family.entry_of(ref.at[h], last))
                                       for ref in prefix), plain=call.plain_decays)[:, None]] * len(grad)
    walks = call.walks_values
    return algebra.reverse_carried(
        grad, (lambda i, b: block("keys", keyed, i, b)) if walks else None, weights,
        lambda i, b: block("queries", keyed, i, b), lambda b: rowed("out", call.given, b).value(),
        (lambda b: rowed("local", _value_grads(call), b).value().astype(jnp.float32)) if walks else None,
        prefixes, ending, kept, scale, held.dtype, issue, emit, coarse=_coarse_reads(call),
        plain=call.plain_decays)


def _values_gated_back(call: Call, slots, columns, out: Parts, dv, betas, skip, *, rows=None) -> tuple:
    """`_local_back`'s gate on the values (`algebra.gated_values_back`) and, with a `skip`, the skip's
    two-band sum (`algebra.skipped_bands`) on the output's gradient `out`: `(dv, beta's terms)`, then
    `(skip_hi, skip_lo)`; the walk's tiles' `rows` where given (a block of the chunk's)."""
    values = stream_tile(slots, "values", call.given, rows=rows, columns=columns).value().astype(jnp.float32)
    dv, beta_grad = algebra.gated_values_back(dv, values, betas)
    if skip is None:
        return dv, beta_grad
    skipped, skip_hi, skip_lo = algebra.skipped_bands(out.value().astype(jnp.float32), values, skip)
    return dv + skipped, beta_grad, (skip_hi, skip_lo)

def _query_key_views(call: Call, keyed: tuple, served: tuple, memory: tuple, *, row, key_columns, first,
                     chunk, block, scores: tuple, vq: int | None = None, split=0) -> dict:
    """`_query_key`'s streams' views (`stream_views`) for a program's key block `block` of chunk `chunk`, its
    key head's first value head `first`: the queries' and keys' block (`keyed`, their refs), and each step `i`
    a value head's value split, the group's `i // splits`-th value head's `i % splits`-th `vq` columns
    (`_query_key_steps`; every column where `vq` is None, `_query_key_split`), or where a program takes one
    split (`_walks_splits`, its `split`) the `i`-th value head's at that split: its values, output gradient
    and corrected values' gradient (`served`) there, its entered memory and leaving memory's gradient
    (`memory`) a head's rows apart, and its scores' gradient (`scores`: the ref and the key head; without the
    delta rule the key head's, summed over its value heads, `_grouped_scores`, loaded once)."""
    width, value_width, group = call.width, call.value_width, call.group
    held, memories, given = call.held, call.memories, call.given
    q_ref, k_ref = keyed
    operands = dict(zip(("values", "out", "value_grads"), ((held, served[0]), (given, served[1]),
                                                           (held, served[2])), strict=True))
    if not call.delta:
        # Without the delta rule no weights, so no stream of the corrected values' gradient.
        del operands["value_grads"]
    memory_row = (chunk * call.heads + first) * width + block * call.block
    vq = value_width if vq is None else vq
    splits = value_width // vq
    rows = call.chunk
    ds_ref, keyed_head = scores
    scored = (first, group) if call.delta else (keyed_head, 1)
    walked = splits if _walks_splits(call) else 1
    ds = ({} if ds_ref is None else stream_views(lambda i: (0, i // walked if call.delta else 0),
          ds=_score_grads(call).views(ds_ref, row, rows, scored[0] * rows, scored[1] * rows)))
    keyed_views = stream_views(lambda i: (0, 0),
                               queries=given.views(q_ref, row, rows, key_columns, call.block),
                               keys=given.views(k_ref, row, rows, key_columns, call.block))
    memories_named = tuple(zip(('entered', 'leaving'), (memories, call.gradient_memories), memory,
                               strict=True))
    if walked == 1:
        # Step `i` the `i`-th value head's columns from the program's split's, a value head's columns apart:
        # the view from the first head's split to the last head's, `vq` blocks.
        columns, apart = first * value_width + split * vq, value_width // vq
        return {**ds, **keyed_views,
                **stream_views(lambda i: (0, i * apart),
                               **{name: operand.views(ref, row, rows, columns, (group - 1) * value_width + vq)
                                  for name, (operand, ref) in operands.items()}),
                **stream_views(lambda i: (i * (width // call.block), 0),
                               **{name: form.views(ref, memory_row, group * width, split * vq, vq)
                                  for name, form, ref in memories_named})}
    # Step `i` the group's columns' `i`-th `vq` block (a value head's splits side by side, the heads one
    # after another), and its value head's memory rows' `i % splits`-th block.
    return {**ds, **keyed_views,
            **stream_views(lambda i: (0, i),
                           **{name: operand.views(ref, row, rows, first * value_width, group * value_width)
                              for name, (operand, ref) in operands.items()}),
            **stream_views(lambda i: (i // splits * (width // call.block), i % splits),
                           **{name: form.views(ref, memory_row, group * width, 0, value_width)
                              for name, form, ref in memories_named})}


def _gradient_stored(call: Call, kind: str, block: int, grad, *, weights: Sequence, sums: dict, first,
                     landing: dict, held_sums: dict | None, steps: int, weights_sum=None,
                     marks: "_StepMarks | None" = None, split: bool = False, reduced: bool = True) -> None:
    """`algebra.memory_gradients`' emit in `_query_key`: the weights' gradient (`kind` 'dw') in the
    operands' dtype to `weights` (its parts' views) as it is final, as fla's dqkwg writes it; the queries'
    and keys' ('dq', 'dk') summed over the walk's `steps` (the key head's value heads' value splits) in
    fp32, the first step's (`first`) taken as it is and the rest added, in the order the steps take them:
    in their own shared tiles where the launch holds them (`held_sums[kind]`, `_query_key_holds`), which the
    walk stores once at its last step; else into `sums[kind]` in turn (`Family.added`: a TMA reduction, or
    an A100's element-wise global atomics), each through the launch's landing tile. A value head split in
    parts its walk takes in turn (`_weights_summed`) sums its weights' gradient in fp32 across its splits
    in a shared tile of its own (`weights_sum`, by `marks` of the head's first and last split) and
    stores the last split's sum once, final; one a program takes apart (`split`, `_walks_splits`) stores
    its split's part in fp32, which XLA adds (`_joined_key_gradients`). `reduced`: whether a reduction
    adds into the sums the first step stores (a later step's, a split walk's scores', `_scores_summed`),
    which their writes land before."""
    del block
    family = call.family
    if kind == "dw":
        if split:
            family.stored([grad], weights, smem=landing["weights"])
        elif weights_sum is None:
            _weights_stored(call, grad, weights, landing)
        else:
            assert marks is not None
            grad = grad.astype(jnp.float32)

            @pl.when(jnp.logical_not(marks.split_last))
            def _():
                pl.when(marks.split_first)(lambda: family.written(weights_sum, grad, optimized=False))
                pl.when(jnp.logical_not(marks.split_first))(lambda: _summed_into(call, weights_sum, grad))

            pl.when(marks.split_last)(
                lambda: _weights_stored(call, family.tile_of(weights_sum) + grad, weights, landing))
        return

    if held_sums is None:
        @pl.when(first)
        def _():
            # Its writes landed before the reductions adding into them, where any follows: later steps' and a
            # split walk's scores' of this step (`_scores_summed`, `reduced`; `Family.store_wait`).
            family.stored([grad], [sums[kind]], smem=landing["sums"])
            if reduced:
                family.store_wait(0, landed=True)

        # A walk of one step (a key head's one value head, whole) has none later to add: its sums stored
        # once, in their dtype.
        if steps > 1:
            @pl.when(jnp.logical_not(first))
            def _():
                family.added(grad, sums[kind], call.interpret, smem=landing["sums"])
        return

    @pl.when(first)
    def _():
        family.written(held_sums[kind], grad, optimized=False)

    @pl.when(jnp.logical_not(first))
    def _():
        _summed_into(call, held_sums[kind], grad)


def _scores_summed(call: Call, issue, ds, keys, queries, *, sums: dict, landing: dict,
                   held_sums: dict | None, scored: tuple | None = None) -> None:
    """A split's scores' gradient's products (`ds @ k` the queries', `ds^T @ q` the keys'; a block of the
    chunk's rows' its `scored` `(dq's, dk's)` products into one accumulator each, `Call.pair`) added to its
    queries' and keys' sums, after its memory products: into their held tiles (`_gradient_stored`), or each
    into the output (`Family.added`)."""
    family = call.family
    for kind in ("dq", "dk"):
        if scored is None:
            product_sum = issue("scores_dq", *((ds, keys) if kind == "dq" else (ds.T, queries)))
        else:
            product_sum = issue.summed(scored[kind == "dk"])
        if held_sums is None:
            family.store_wait(0)
            family.added(product_sum, sums[kind], call.interpret, smem=landing["sums"])
        else:
            _summed_into(call, held_sums[kind], product_sum)


def _sums_stored(call: Call, held_sums: dict, sums: dict, landing, last) -> None:
    """The key head's queries' and keys' sums (`_gradient_stored`'s shared tiles) stored to `sums` once, at
    its last value head's step (`last`), each in turn through the launch's `landing` tile, in their dtype
    (`_query_key_summed`, `_query_key_landing`)."""
    family = call.family

    @pl.when(last)
    def _():
        for kind in ("dq", "dk"):
            family.store_wait(0)
            family.stored([family.tile_of(held_sums[kind])], [sums[kind]], smem=landing)


def _weights_stored(call: Call, grad: jax.Array, weights: Sequence, landing: dict) -> None:
    """The weights' gradient `grad`, final, stored to `weights` in the held form (its parts where it holds
    several, `product.formed`) through the launch's landing tile, as fla's dqkwg writes it."""
    pieces = product.formed(grad.astype(jnp.float32), call.held.parts) if call.held.parts > 1 else (grad,)
    call.family.stored([piece.astype(call.held.stored) for piece in pieces], weights, smem=landing["weights"])


def _summed_into(call: Call, tile, value: jax.Array) -> None:
    """`value` added into the fp32 shared `tile` in the family's accumulator layout, which each thread reads
    and writes its own words of (`Family.tile_of`): no thread reads another's, so none waits on them."""
    call.family.written(tile, call.family.tile_of(tile) + value, optimized=False)


def _memory_sum(call: Call, issue: Issuer, entered: Parts, leaving: Parts) -> jax.Array:
    """`sum(S dS)` over the value columns of a block of the memories entered and left, `[rows]`, of their
    parts as the decay's sum reads them (`Call.entered`: limbed, the leading limbs, one product where both
    limbs' terms were three): the diagonal of their product `S dS^T` where the family's products read
    registers, else their elementwise product's rows (`_query_key`)."""
    read = call.entered
    entered, leaving = (Parts(tile.refs[:read.parts], read.dtype) for tile in (entered, leaving))
    if call.family.operands_in_registers:
        traced = issue("memory_trace", entered, leaving.T)
        return jnp.sum(jnp.where(diagonal(traced.shape[0], call.family), traced, 0.0), axis=1)
    return jnp.sum(entered.value().astype(jnp.float32) * leaving.value().astype(jnp.float32), axis=1)


def query_key_call(call: Call) -> Call:
    """`call` as `_query_key`'s lowering gives it (`lowered_once`'s `Call.at`): its own producers',
    residents', keys' and issuer's caps alone, on its issuer (`issuing`)."""
    return issuing(call.at([named("recurrence_query_key", call)]), _query_key)


QUERY_KEY_CHOSEN_KEPT = 64
"""The calls `_query_key_chosen` keeps its choice and laid launch for, the least recently read given way
first: a model's distinct gated layer geometries, each chosen once however many layers and products read
it."""


def _query_key_split(call: Call) -> tuple[int, int]:
    """`_query_key`'s value split and value block (`_query_key_chosen`'s)."""
    vq, vb, _ = _query_key_chosen(call)
    return vq, vb


@functools.lru_cache(maxsize=QUERY_KEY_CHOSEN_KEPT)
def _query_key_chosen(call: Call) -> tuple[int, int, "QueryKeyLaunch"]:
    """`_query_key`'s value columns a program takes of each value head, the value block its products step over
    and its launch there (`query_key_launch`): of the whole numbers of value tiles (`Call.value_block`)
    dividing the value width whose streams (each step's values, output gradient and corrected values' gradient
    `[C, vq]`, its memories `[block, vq]`, the queries', keys' and scores' gradient's blocks) fit the block's
    shared memory (`targets.shared_budget`) and their live registers (`_query_key_held`) at the widest block
    that holds them (`_query_key_blocks`), the one whose launch, planned as it launches (`query_key_launch`,
    `mainloop.laid_launch`: at its tiles' cap on its residents), keeps the most bytes loading
    (`query_key_ranks`), the widest among equals, on a family of resident warps the widest; a program walks
    every split of its value heads (`_query_key_steps`), so a narrower split takes more steps, not more
    programs; a tile where none fits: an fp32
    call's two parts and a 256-wide value row overflow an A100's block. A split of whole tiles, not a half
    (192 columns would take 96, a block and a half), so its programs read no column past their first block's.
    Each split's bytes are the launch's own (`shared_allocation`, as `launch_kernel` lays it: its streams one
    deep, its landing). Natively as interpreted: ptxas's fold of the weights' gradient's sign flip into a
    zero-register HGMMA is the JAX fork's float-sign-ops lowering's to avoid (row 4346)."""
    blocks = _query_key_blocks(call)
    splits = query_key_splits(call)
    if not splits:
        # Where none fits, the launch plans itself as it lowers.
        return call.value_block, blocks[0], query_key_launch(call, call.value_block, blocks[0])._replace(
            laid=None)
    # A family of resident warps (mma.sync, no producer) takes the widest split that fits, its warps hiding
    # latency whatever the split (ranked, a Nemotron-H SSD's derived chunk moved on an A100); another ranks.
    candidates = [max(splits)] if call.family.warpgroups(1) == 1 else list(splits)
    launched = {vq: query_key_launch(call, vq, splits[vq]) for vq in candidates}
    plans = {vq: launch.plan for vq, launch in launched.items()}
    ranks = query_key_ranks(launched, plans)
    vq = candidates[0] if len(candidates) == 1 else max(launched, key=ranks.__getitem__)
    # Its launch takes the winner as `query_key_launch` laid it: planned once, chosen once a call (cached).
    return vq, splits[vq], launched[vq]


def query_key_splits(call: Call) -> dict[int, int]:
    """`_query_key_chosen`'s candidates: each value split of whole value tiles whose streams fit, with the
    widest value block that holds them (`_query_key_blocks`, `_query_key_fits`)."""
    blocks = _query_key_blocks(call)
    fitting = {vq: next((vb for vb in blocks if _query_key_fits(call, vq, vb, holds=False)), None)
               for vq in whole_blocks(call.value_width, call.value_block)}
    return {vq: vb for vq, vb in fitting.items() if vb is not None}


def query_key_ranks(launched: dict, plans: dict) -> dict:
    """Each value split's rank as `_query_key_chosen` ranks its `launched` (`query_key_launch`'s) at their
    `plans`, a split's each: the bytes its plan keeps loading on a multiprocessor at once (its programs
    there times its ring's depth times the bytes of a step's walked blocks; none where no plan holds it, its
    loads' latency hidden as those bytes over it, Little's law), then its width. Every split's program walks
    the same columns (`_query_key_steps`), a narrower split's in more, smaller steps: ranked by its plan's
    slots alone (`resources.hidden`), the 4B SSD's 16-column split of its 80 was taken at a fifth of the
    bytes loading and five times the steps."""
    def step_bytes(vq: int) -> int:
        return sum(cost.stored_bytes(shape, dtype)
                   for shape, dtype in launched[vq].arguments["blocks"].values())

    return {vq: (found.programs * found.stages * step_bytes(vq) if found else 0, vq)
            for vq, found in plans.items()}


def _query_key_steps(call: Call, vq: int) -> int:
    """`_query_key`'s walk's steps at value split `vq`: each of its key head's value heads' splits, a value
    head's splits in turn (`_query_key_views`), so a program sums every column of its group's value heads;
    where a program takes one split (`_walks_splits`), each value head's at its split."""
    return call.group * (call.value_width // vq if _walks_splits(call) else 1)


def _walks_splits(call: Call) -> bool:
    """Whether a `_query_key` program walks every value split of its value heads (`_query_key_steps`), its
    sums the walk's: where its products read shared memory. Where they read registers (mma.sync's) a program
    takes one split, a grid axis, each split's sums its own, which XLA adds (`_joined_key_gradients`): its
    splits walked, the 27B gated delta net's training spilled query_key on an sm89 at every value block (64,
    32 and 16, its split 64 of 128), no tiles derived, where a split a program holds."""
    return not call.family.operands_in_registers


class QueryKeyLaunch(NamedTuple):
    """`_query_key`'s launch at a value split (`query_key_launch`): whether it holds its sums
    (`_query_key_holds`), `launch_kernel`'s planning arguments, and the launch as `query_key_launch` laid
    and planned it (`mainloop.laid_launch`), which its choice ranks (`_query_key_chosen`) and `launch_kernel`
    takes as given; None where no split fits, the launch planning itself as it lowers."""

    holds: bool
    arguments: dict
    laid: Laid | None = None

    @property
    def plan(self) -> resources.LaunchPlan | None:
        """Its laid launch's plan (`mainloop.laid_launch`'s first): None where none holds it, or where it
        plans itself as it lowers (`laid` None)."""
        return None if self.laid is None else self.laid[0]


def query_key_launch(call: Call, vq: int, vb: int) -> QueryKeyLaunch:
    """`_query_key`'s launch at value split `vq` and value block `vb` as its plan reads it (`launch_kernel`'s
    arguments, which `_query_key_split` plans each split by, `mainloop.laid_launch`): its grid, its streams
    and those its walk loads once (`_walked_once`), its sums held where they fit (`_query_key_holds`), its
    landing, staging and register model. Persistent (a program a tile pays each tile's setup), but without
    the delta rule where products read registers (a forked SSD spills there at every rung); two deep, a
    tile's walk past no steps, a persistent ring's the next tile's. A program a key block of a chunk and key
    head, its walk every value head's every split (`_query_key_steps`), or one split's where it takes one
    (`_walks_splits`, a grid axis). Its sums held where they fit and cost no program a multiprocessor holds
    (`laid_launch`): held at a program fewer, a small Mamba-2's walk on an H100 planned at two programs where
    it held three, its residency's ladder past its foot (row 6718's)."""
    family, splits = call.family, call.value_width // vq
    tiles, once = _walked_once(call, _query_key_streams(call, vq), _query_key_shared(call))
    grid = (call.width // call.block, call.chunks, call.heads // call.group)

    def launch(*, holds: bool) -> QueryKeyLaunch:
        return QueryKeyLaunch(holds, {"stages": (1, min(2, _query_key_steps(call, vq))),
                "grid": grid if _walks_splits(call) or splits == 1 else (splits, *grid),
                "blocks": tiles, "once": once or None, "held": _query_key_held(call, vq, vb, holds=holds),
                "swizzles": _query_key_swizzles(call, vq, vb),
                "landing": _query_key_landing(call, splits, _query_key_summed(call, splits, holds)),
                "staging": _query_key_staged(call, vq, holds),
                "persistent": call.delta or not family.operands_in_registers,
                "together": (call.block,) * (2 + call.delta + 2 * (splits == 1))})

    def planned(each: QueryKeyLaunch) -> QueryKeyLaunch:
        return each._replace(laid=laid_launch(call, "recurrence_query_key", **each.arguments))

    unheld = planned(launch(holds=False))
    if not _query_key_holds(call, vq, vb):
        return unheld
    held = planned(launch(holds=True))
    found, without = held.plan, unheld.plan
    return held if found is not None and found.programs >= (without.programs if without else 0) else unheld


def _query_key_blocks(call: Call) -> list[int]:
    """The value blocks `_query_key`'s products may step over, widest first: the value tile
    (`Call.value_block`), then where products read registers each half of it down to the narrowest columns
    a family stages (`value_unit`), their operands' fragments and the memories' parts' a block's (a limbed
    call's two, `Call.limbed`), which a 64-wide value tile holds past 255 registers on a consumer
    Blackwell where a 32-wide block's fit. Products reading shared memory hold no fragments a block narrows.
    Capped by `Call.keys` where a compile spilled at wider blocks
    (`template.Mosaic._narrowed`)."""
    blocks = [call.value_block]
    while call.family.operands_in_registers and blocks[-1] // 2 >= value_unit(call.family):
        blocks.append(blocks[-1] // 2)
    cap = call.keys.of("recurrence_query_key")
    capped = [vb for vb in blocks if cap is None or vb <= cap]
    return capped or blocks[-1:]


def _query_key_fits(call: Call, vq: int, vb: int, *, holds: bool) -> bool:
    """Whether `_query_key` at value split `vq` and value block `vb` fits the block's shared memory
    (`targets.shared_budget`) and a thread's registers (`_query_key_held`), its streams one deep, its
    landing and its staging (`_query_key_staged`: where it `holds` its sums, theirs): each split's bytes the
    launch's own (`shared_allocation`, as `launch_kernel` lays it)."""
    splits = call.value_width // vq
    landing = _query_key_landing(call, splits, _query_key_summed(call, splits, holds))
    staging = _query_key_staged(call, vq, holds)
    return launch_fits(call, _query_key_held(call, vq, vb, holds=holds), (staging, landing),
                       _query_key_streams(call, vq), swizzles=_query_key_swizzles(call, vq, vb))


def _query_key_held(call: Call, vq: int, vb: int, *, holds: bool) -> Held:
    """What `_query_key`'s consumer thread holds (`algebra.memory_gradients`): a block's gradient's fp32 sum
    (one accumulator over the value blocks), that sum gated, its scores' product, and a block's queries or
    keys in fp32 for the range terms; then `sum(S dS)` (`_memory_sum`): the memories' product and its
    diagonal's mask where products read registers, with a block of each operand, else the memories in fp32.
    One accumulator, not one a value block (which spills). Where it `holds` its sums (`_query_key_holds`) or
    sums its weights' gradient over a value head's splits (`_weights_summed`), each sum's tile read back
    beside the gradient it adds (`_summed_into`), which unstated understates its need.
    Its products step over value blocks `vb` wide (`_query_key_blocks`), a block of the chunk's rows'
    (`Call.pair`)."""
    chunk = call.pair
    held, memories, given = call.held, call.memories, call.given

    def read(rows: int, lhs, rhs_parts: int, *, retained: bool = False) -> list:
        # A product of `lhs` `[rows, vb]` and the memories read transposed, their fragments `rhs_parts` times.
        return resources.operand_fragments(
            call.family, rows, vb, call.block, resources.OperandRead.of(lhs, retained=retained),
            resources.OperandRead(memories.stored, rhs_parts, retained=retained, transposed=True))

    # The output's gradient and the corrected values against the memories entered and leaving, read
    # transposed ('memory_dq', 'memory_dk'); then the memories against themselves (`_memory_sum`), in the
    # parts its sum reads (`Call.entered`).
    # The unscored head segment reads each memory in its gradients and again in its trace, with no
    # weights store between them: its staged operands remain live across those products. Each value block
    # has its own operands. A scored head or a weights store ends that phase.
    retained = not call.delta and call.group > 1
    traced = call.entered
    trace_operands = [tile for _ in range(vq // vb if retained else 1)
                      for tile in read(call.block, traced, traced.parts, retained=retained)]
    summed = ([f32(call.block, call.block), *masks(call.block, call.block), *trace_operands]
              if call.family.operands_in_registers else [f32(call.block, vb)] * 2)
    # An fp32 call's products overlapping (warpgroup MMA's) keep its row results `after` and `leaving`
    # beside them (unstated, the planner claims a residency whose cap spills).
    # Without a decay gradient (`Call.decayed`) no range terms and no trace.
    rows = [f32(chunk, 4)] * 2 if call.family.products_overlap and held.parts > 1 and call.decayed else []
    read_back = holds + _weights_summed(call, call.value_width // vq)
    gradients = ([f32(chunk, call.block)] * (4 + read_back) + rows
                 + read(chunk, given, max(memories.parts, call.gradient_memories.parts))
                 + read(chunk, held, 0))
    phases = (gradients, summed) if call.decayed else (gradients,)
    if call.fuse_scores and vq == call.value_width:
        phases = (*phases, *_scores_back_held(call, _score_grads(call)).phases)
    return Held(phases=phases)


def _query_key_landing(call: Call, splits: int, summed: jnp.dtype) -> dict:
    """`_query_key`'s stores' tiles at `splits` value splits: the weights' gradient with the delta rule
    (fp32 where a program takes one split of two or more, `_weights_summed`) and the queries' and keys'
    sums, stored once each in turn (`_sums_stored`): fp32 where its family's stores go through registers,
    whose row copies round each row block to the sums' dtype `summed` (`swizzling.narrowed`), else in it
    (`_query_key_summed`), as a TMA copy converts none (rounded whole before its landing, the 16-bit sums'
    tile spills an A100's narrow query_key)."""
    chunk = call.pair
    once = splits == 1 or _weights_summed(call, splits)
    weights = call.held.landing(chunk, call.block) if once else ((chunk, call.block), jnp.float32)
    sums = jnp.float32 if call.family.stores_through_registers else summed
    return {**({"weights": weights} if call.delta else {}), "sums": ((chunk, call.block), sums)}


def _query_key_summed(call: Call, splits: int, holds: bool) -> jnp.dtype:
    """The dtype `_query_key` stores the queries' and keys' sums in (`finished_form`'s): each stored once
    where its walk holds them whole (its sums held, or a walk of one step: a key head's one value head at
    one split), its program every split's (`_walks_splits`), and nothing is added after (the delta rule adds
    the keys launch's to the keys')."""
    whole = _walks_splits(call) or splits == 1
    once = (holds or _query_key_steps(call, call.value_width // splits) == 1) and whole and not call.delta
    return jnp.dtype(finished_form(call, once).dtype)


def _score_stage(call: Call, vq: int) -> tuple:
    if call.fuse_scores and vq == call.value_width:
        return staging_tiles(call.family, _score_grads(call), (call.chunk, call.chunk))
    return ()


def _query_key_staged(call: Call, vq: int, holds: bool) -> tuple:
    """`_query_key`'s staging at value split `vq`: the scores' (`_score_stage`), then where it `holds` them
    the queries' and keys' sums over a key head's value heads (`_query_key_holds`), and where it sums them
    the weights' gradient's over a value head's splits (`_weights_summed`), fp32, held across the walk's
    steps (`_gradient_stored`) and read and written in the accumulator's layout (`summed_memory`): staging
    of their own, as a launch's landing tiles are its stores' in turn, which a family whose stores finish
    when they return keys by shape (`_landing_keys`: the two sums one tile there, each value head's 'dk'
    landing on its 'dq')."""
    sums = (summed_memory(call.family, (call.chunk, call.block)),)
    return (_score_stage(call, vq) + sums * 2 * holds
            + sums * _weights_summed(call, call.value_width // vq))


def _held_tiles(call: Call, vq: int, holds: bool, staging: tuple) -> tuple[dict[str, Any] | None, Any]:
    """`_query_key`'s tiles its walk holds its sums in, of its `staging` (`_query_key_staged`'s, past the
    scores'): the queries' and keys' by kind where it `holds` them, and the weights' gradient's where it
    sums it over a value head's splits (`_weights_summed`); each None where it does not."""
    at = len(_score_stage(call, vq))
    held_sums = {"dq": staging[at], "dk": staging[at + 1]} if holds else None
    return held_sums, staging[at + 2 * holds] if _weights_summed(call, call.value_width // vq) else None


def _weights_summed(call: Call, splits: int) -> bool:
    """Whether `_query_key` sums the weights' gradient over a value head's `splits` in a shared tile of its
    own (`_query_key_staged`) and stores it once, in the held form: the delta rule's, where a program walks
    a value head's splits in turn (`_walks_splits`) and there are two or more. Stored at a head's first split
    and added at each later one (a TMA reduction), it stayed fp32, which an XLA pass rounded to the held
    form after: a B200's packed 32k-token Qwen3-Next layer's training, 116 us of its 5.95 ms."""
    return call.delta and splits > 1 and _walks_splits(call)


def _query_key_holds(call: Call, vq: int, vb: int) -> bool:
    """Whether `_query_key` at value split `vq` and value block `vb` holds its sums in shared memory
    (`_query_key_staged`): where its block's shared memory and its registers fit them beside its streams,
    as `_query_key_split` fits those, on every family. Else each step's added into the output in turn
    (`Family.added`), the same fp32 sums in the same order: held, a step's element-wise global atomics (an
    A100's) or TMA reduction (a Hopper's or a Blackwell's) are one store a program, where a 4B SSD's key
    head took eleven reductions of each key block's sums, each awaited before the next was staged. A walk
    of one step (a key head's one value head at one split) adds nothing to hold: its sums stored as they
    come."""
    if _query_key_steps(call, vq) == 1:
        return False
    return _query_key_fits(call, vq, vb, holds=True)


def _query_key_sliced(call: Call, vq: int) -> dict:
    """`_query_key`'s streams a step reads a value block of at a time (`column_tile`), `[rows, vq]` each in
    its `Operand` (`stream_blocks`' arguments)."""
    chunk, held, memories = call.chunk, call.held, call.memories
    return dict(values=((chunk, vq), held), out=((chunk, vq), call.given),
                **({"value_grads": ((chunk, vq), held)} if call.delta else {}),
                entered=((call.block, vq), memories), leaving=((call.block, vq), call.gradient_memories))


def _query_key_swizzles(call: Call, vq: int, vb: int) -> dict[str, int]:
    """`_query_key`'s value-sliced streams' parts (`_query_key_sliced`), each staged at the widest swizzle a
    value block `vb` wide fills, as `_weighted_swizzles` stages a block's, so a block is whole swizzle rows:
    a 64-wide stream's 128-byte swizzle split into 32-wide blocks (`_query_key_blocks`) leaves each block
    half a swizzle row, which an sm80's register products load whole."""
    return {part: resources.widest_swizzle(dtype, vb)
            for part, (_, dtype) in stream_blocks(**_query_key_sliced(call, vq)).items()}


def _query_key_streams(call: Call, vq: int) -> dict:
    """`_query_key`'s streams at value split `vq` (`_query_key_split`)."""
    chunk, given = call.chunk, call.given
    score = ({} if call.fuse_scores and vq == call.value_width
             else {'ds': ((chunk, chunk), _score_grads(call))})
    return stream_blocks(queries=((chunk, call.block), given), keys=((chunk, call.block), given),
                         **_query_key_sliced(call, vq), **score)


def _query_key_outputs(call: Call, vq: int, summed: jnp.dtype) -> tuple:
    """`_query_key`'s outputs' types at value split `vq`: the queries' and keys' sums over every split in
    `summed` (`_query_key_summed`'s), the weights' gradient (the delta rule's alone) summed over a value
    head's splits, in the held form (`_weights_summed`); where a program takes one split (`_walks_splits`)
    each split's sums its own, a split's columns after another's, which XLA adds (`_joined_key_gradients`);
    the decay's range terms a value head's over its splits where its program walks them (`_ranges_summed`),
    else each split's its own, which XLA adds."""
    width = call.width
    splits = call.value_width // vq
    apart = 1 if _walks_splits(call) else splits
    keyed_out = TokenLaid((call.rows, apart * call.heads // call.group * width), 0, jnp.dtype(summed))
    terms = TokenLaid((apart * width // call.block, call.heads, call.rows))
    weights = (call.held.shape(call.heads * width) if splits == 1 or _weights_summed(call, splits)
               else TokenLaid((call.rows, apart * call.heads * width), 0))
    # The decay's terms where a gradient reaches it (`Call.decayed`).
    decayed = (terms, terms, TokenLaid((apart * width // call.block, call.heads, call.chunks * call.block)))
    return (keyed_out, keyed_out, *((weights,) if call.delta else ()), *(decayed if call.decayed else ()))


@lowered_once
def _query_key(q, k, corrected, do, dv, h, dh, ds, prefix: tuple, taken, beta, call: Call, *, scale: float,
               turn_loads=None):
    """`(dq, dk [R, H * Dk] fp32, dw [R, HV * Dk] as call.held or None, after, leaving [blocks, HV, R],
    memory [blocks, HV, chunks * block] fp32)`: each chunk and key block's memory and score-gradient
    products (`algebra.memory_gradients`, `_scored_products`), stepping over a key head's value heads, each
    value head's columns `vq` at a time where its streams exceed shared memory (`_query_key_split`; its
    splits steps of the same walk, `_query_key_steps`, their sums the walk's, held or added, never a sum of
    XLA's), with `ds` products on a value head's first split and without delta the walk's first step alone,
    and walking rows in `Call.pair` blocks. `h`/`dh` use `call.memories`; `after`, `leaving`, and `sum(S dS)`
    return per-block fp32 range terms when `call.decayed`, a split's each, which XLA adds."""
    chunk, pair, pairs = call.chunk, call.pair, call.pair_blocks
    width, value_width, family = call.width, call.value_width, call.family
    held, memories, given = call.held, call.memories, call.given
    grads = _score_grads(call)
    vq, vb, launched = _query_key_chosen(call)
    holds = launched.holds
    splits, blocks, group = value_width // vq, vq // vb, call.group
    steps, key_blocks = _query_key_steps(call, vq), width // call.block
    # The splits a program walks (`_walks_splits`), else one a program, a grid axis.
    walked = splits if _walks_splits(call) else 1
    keyed_width = call.heads // group * width
    # A program walking its value heads' splits sums each value head's range terms over them in its carry
    # (`_ranges_summed`), stored once at its last split; else each split's its own, which XLA adds.
    summing = walked > 1 and call.decayed

    def program(at, q_ref, k_ref, v_ref, do_ref, dv_ref, h_ref, dh_ref, *args, streams, staging, landing):
        ds_ref, args = (args[0], args[1:]) if ds is not None else (None, args)
        prefix_refs, (_taken, beta_ref, *outs) = args[:len(prefix)], args[len(prefix):]
        holding = _held_tiles(call, vq, holds, staging)
        loads_ref, outs = (outs[0], outs[1:]) if turn_loads is not None else (None, outs)
        dq_ref, dk_ref, *weights_ref = outs[:2 + call.delta]
        after_ref, leaving_ref, memory_ref = outs[2 + call.delta:] if call.decayed else (None,) * 3
        c, n, keyed = at["blocks"], at["chunks"], at["heads"]
        program_split = at["values"] if walked == 1 and splits > 1 else 0
        start, last = n * chunk, n * chunk + chunk - 1
        load_scale = turn_load_scale(family, loads_ref, n)
        key_columns = keyed * width + c * call.block
        first = keyed * group
        views, once = _walked_once(call, _query_key_views(
            call, (q_ref, k_ref), (v_ref, do_ref, dv_ref), (h_ref, dh_ref), row=start,
            key_columns=key_columns, first=first, chunk=n, block=c, vq=vq, scores=(ds_ref, keyed),
            split=program_split), _query_key_shared(call))

        def step(index, slots, carry, accumulators, *, scores: bool = True):
            # A step a value head's split, its splits in turn (`_query_key_views`), or the program's split.
            split = program_split if walked == 1 else index % splits
            marks = _step_marks(call, index, split, splits, steps, walked, scores=scores)
            h = first + (index if walked == 1 else index // splits)
            issue = Issuer(call)
            ds = stream_tile(slots, "ds", grads) if scores and ds_ref is not None else None
            ending = tuple(jnp.full((pair,), family.entry_of(ref.at[h], last)) for ref in prefix_refs)
            ranges = _Ranges(call, summing, (c if summing else split * key_blocks + c, h))

            def row_block(r):
                row = start + r * pair
                rows = None if pairs == 1 else pl.ds(r * pair, pair)
                span = pl.ds(row, pair)

                def column(name, operand, j, rows=rows):
                    return stream_tile(slots, name, operand, rows=rows, columns=pl.ds(j * vb, vb))

                def tile(name, operand, rows=rows):
                    return lambda i: stream_tile(slots, name, operand, rows=rows)

                block_sums, sums, stored = _query_key_sinks(
                    call, (dq_ref, dk_ref, *weights_ref), h, row, c, split, splits,
                    key_columns if walked > 1 else split * keyed_width + key_columns,
                    holding=holding, rows=rows, marks=marks, landing=landing, steps=steps)
                scored = None if pairs == 1 or ds is None else _scored_products(call, slots, r)
                rowed = tuple(family.rows_of(ref.at[h, span]) for ref in prefix_refs)
                block_ds = ds if ds_ref is not None else _fused_score(
                    call, tile, column, blocks, rowed, tuple(family.vector_of(ref.at[h, span])
                                                             for ref in prefix_refs),
                    scale, grads, issue, staging[0][0])
                after, leaving = algebra.memory_gradients(
                    tile("queries", given), tile("keys", given), 1,
                    functools.partial(column, "values", held), functools.partial(column, "out", given),
                    functools.partial(column, "value_grads", held) if call.delta else None,
                    lambda i, j: column("entered", memories, j, None),
                    lambda i, j: column("leaving", call.gradient_memories, j, None),
                    blocks, block_ds if splits == 1 else None, rowed, ending, None,
                    scale, issue.summed, emit=stored,
                    row_scale=family.rows_of(beta_ref.at[h, span]) if call.gated_keys else None,
                    summed_all=issue.summed_together, scored=scored, ranged=call.decayed,
                    memory_scale=load_scale, plain=call.plain_decays)
                if splits > 1 and block_ds is not None:
                    # The scores' gradient's products the first split's alone, after its memory products.
                    pl.when(marks.split_first)(functools.partial(
                        _scores_summed, call, issue, block_ds, tile("keys", given, None)(0),
                        tile("queries", given, None)(0), sums=sums, landing=landing, held_sums=block_sums,
                        scored=scored))
                ranges.emitted(span, (after_ref, after), (leaving_ref, leaving))
                if block_sums is not None:
                    _sums_stored(call, block_sums, sums, landing["sums"], marks.last)
            _rows_walked(call, row_block)
            if memory_ref is not None:
                ranges.emitted(pl.ds(n * call.block, call.block), (memory_ref, _memory_traced(
                    call, issue, functools.partial(column_tile, call, slots, width=vb), blocks,
                    memory_scale=load_scale)))
            carry = ranges.carried(carry, split == splits - 1)
            family.store_wait(0)  # by design: Mosaic GPU waits on no copy at its exit
            return carry, accumulators

        # Without the delta rule the scores' products the first step's alone.
        return mosaic.Walk(views, step, steps=steps, segments=() if call.delta else (
            (step, 0, 1), (functools.partial(step, scores=False), 1, steps)), once=once,
            carry=_ranges_carried(call) if summing else ())

    dq, dk, *rest = launch_kernel(
        program, call, rows=0, out_type=_query_key_outputs(call, vq, _query_key_summed(call, splits, holds)),
        live=chunk_liveness(7 + (ds is not None) + len(prefix)),
        grid_names=("blocks", "chunks", "heads") if walked > 1 or splits == 1 else ("values", "blocks",
                                                                                     "chunks", "heads"),
        steps=steps, model=(_query_key_model(call) * walked / splits
                            + (2 * chunk * chunk * value_width if ds is None else 0)),
        block=vb if family.operands_in_registers else None, laid=launched.laid, **launched.arguments)(
        q, k, corrected, do, dv, h, dh, *((ds,) if ds is not None else ()), *prefix, taken, beta,
        *(() if turn_loads is None else (turn_loads,)))
    weights, decayed = rest[:call.delta], rest[call.delta:]
    return _joined_key_gradients(call, held, splits, dq, dk, weights, decayed, walked=walked > 1)


def _joined_key_gradients(call, held, splits, dq, dk, weights, decayed, *, walked: bool = True):
    # The walk's sums its own (every split a step of it), or where a program takes one split
    # (`_walks_splits`) each split's its own, added here; the range terms the walk's own where it walks the
    # splits (`_ranges_summed`), else each split's, added here.
    if splits > 1 and not walked:
        dq, dk, *weights = (x.reshape(call.rows, splits, -1).sum(1) for x in (dq, dk, *weights))
        decayed = [x.reshape(splits, -1, *x.shape[1:]).sum(0) for x in decayed]
    after, leaving, memory = decayed if decayed else (None,) * 3
    dw = None if not weights else held.split(weights[0]) if splits > 1 and not walked else weights[0]
    return dq, dk, dw, after, leaving, memory


def _fused_score(call, tile, column, blocks, prefix, columns, scale, grads, issue, landing):
    """The once-rounded local score gradient, held on-chip to feed both transpose products.
    Read the column prefix in its consumer's layout; casting the same reference to both the
    row and the column layout makes the lowered program's layouts inconsistent.
    """
    q, k = tile('queries', call.given), tile('keys', call.given)
    u, dy = functools.partial(column, 'values', call.held), functools.partial(column, 'out', call.given)
    grad, _ = algebra.scores_gradient(q, k, 1, u, dy, blocks, prefix, scale, grads.dtype, issue.summed,
                                      laid=columns, paired=False, plain=call.plain_decays)
    return Parts((call.family.staged(grad, landing),), grads.dtype)


def _rows_walked(call: Call, row_block: Callable) -> None:
    """`row_block(r)` for each of a chunk's blocks of rows (`Call.pair_blocks`): in a loop where its launches
    loop (`Call.loops_pairs`, each row's scores' products then loops over the blocks to the diagonal,
    `_scored_products`), else unrolled."""
    if call.loops_pairs:
        jax.lax.fori_loop(0, call.pair_blocks, lambda r, carry: (row_block(r), carry)[1], None)
        return
    for r in range(call.pair_blocks):
        row_block(r)


def _scored_products(call: Call, slots, r: int | jax.Array) -> tuple:
    """`_query_key`'s row block `r`'s scores' gradient products, `(dq's, dk's)` (`Call.pair`): its row of the
    scores' gradient against the blocks of keys up to its own, and its column against the blocks of queries
    from its own on, each a loop of its blocks (`product.Blocks`, a traced count where a looped walk's `r`
    is): no block past the diagonal read."""
    pair, grads, given = call.pair, _score_grads(call), call.given

    def keys(b):
        return stream_tile(slots, "keys", given, rows=pl.ds(b * pair, pair))

    def queries(b):
        return stream_tile(slots, "queries", given, rows=pl.ds((r + b) * pair, pair))

    def row(b):
        return stream_tile(slots, "ds", grads, rows=pl.ds(r * pair, pair), columns=pl.ds(b * pair, pair))

    def column(b):
        return stream_tile(slots, "ds", grads, rows=pl.ds((r + b) * pair, pair),
                           columns=pl.ds(r * pair, pair)).T

    return ([product.Blocks("scores_dq", row, keys, r + 1)],
            [product.Blocks("scores_dq", column, queries, call.pair_blocks - r)])


class _StepMarks(NamedTuple):
    """A `_query_key` step's predicates (`_step_marks`): the walk's first step, its value head's first and
    last splits and the walk's last step."""

    first: jax.Array
    split_first: jax.Array
    split_last: jax.Array
    last: jax.Array


def _step_marks(call: Call, index, split, splits: int, steps: int, walked: int, *,
                scores: bool) -> _StepMarks:
    """`_query_key`'s predicates of its walk's step `index` (`_StepMarks`; the program's `split` its value
    head's first where a program takes one, `walked` 1), each held at its share of the steps it is one of
    (`_step_held`): the walk's, or without the delta rule (its `mosaic.Walk.segments`) its first alone, which
    `scores`, and the rest."""
    lo, hi = (0, steps) if call.delta else (0, 1) if scores else (1, steps)
    held = functools.partial(_step_held, index, lo=lo, hi=hi)
    return _StepMarks(held(lambda step: step == 0),
                      split == 0 if walked == 1 else held(lambda step: step % splits == 0),
                      split == splits - 1 if walked == 1 else held(lambda step: step % splits == splits - 1),
                      held(lambda step: step == steps - 1))


def _step_held(index, holds: Callable, lo: int, hi: int):
    """`holds(index)` of a walk's step `index`, one of its steps `lo` to `hi`, marked as holding at the share
    of those steps it holds at (`derivative_kinds.Taken`): a count of the launch's work charges what it guards
    at that share and what its negation guards at the rest, where it charged both every step. Each tile's
    first store and later adds counted every step, an H100's Qwen3-Next query and key gradient counted 2 GB
    of reductions where its walk adds 1.2."""
    share = sum(bool(holds(step)) for step in range(lo, hi)) / max(hi - lo, 1)
    return derivatives.marked(derivative_kinds.Taken(share), holds)(index)


def _query_key_sinks(call: Call, refs: tuple, h, row, c, split, splits: int, columns, *, holding: tuple,
                     rows, marks: _StepMarks, landing, steps: int) -> tuple:
    """`_query_key`'s step's sinks at value head `h`, key block `c` and value split `split` of `splits` for
    its block of rows from `row` (`Call.pair`, `rows` of the walk's tiles), at its walk's step of `steps`
    (`marks`: its first, its value head's first and last splits): `(held sums, sums, stored)`, its held
    sums' rows where it holds them (`holding`, `_held_tiles`), the queries' and keys' sums at `columns`, and
    its gradients' store (`_gradient_stored`; the weights' gradient's views none without the delta rule, a
    value head's at its columns: in the held form where it is stored once, its splits' sum held in its tile
    (`_weights_summed`), else a split's own in fp32, which XLA adds)."""
    dq_ref, dk_ref, *weights_ref = refs
    held_sums, weights_sum = holding
    span, block = pl.ds(row, call.pair), pl.ds(columns, call.block)
    weights_at, held = h * call.width + c * call.block, call.held
    # A program a split (`_walks_splits`): each split's weights' gradient at its own columns.
    apart = splits > 1 and weights_sum is None
    weights = (() if not weights_ref else
               held.views(weights_ref[0], row, call.pair, weights_at, call.block) if not apart else
               [weights_ref[0].at[span, pl.ds(split * call.heads * call.width + weights_at, call.block)]])
    block_sums = None if held_sums is None else {
        kind: tile if rows is None else tile.at[rows] for kind, tile in held_sums.items()}
    weights_sum = weights_sum if weights_sum is None or rows is None else weights_sum.at[rows]
    sums = {"dq": dq_ref.at[span, block], "dk": dk_ref.at[span, block]}
    return block_sums, sums, functools.partial(
        _gradient_stored, call, weights=weights, sums=sums, first=marks.first, landing=landing,
        held_sums=block_sums, steps=steps, weights_sum=weights_sum, marks=marks, split=apart,
        reduced=steps > 1 or splits > 1)


def _memory_traced(call: Call, issue: Issuer, column: Callable, blocks: int, *,
                   memory_scale=None) -> jax.Array:
    """`_query_key`'s `sum(S dS)` over a key block's rows, `[block]` fp32, read here rather than both
    memories again: where products read registers (mma.sync's), each value block's `S^T dS` diagonal, a
    product of the memories as they lie in shared memory (their elementwise product held two fp32 tiles
    beside the step's fragments past 255 registers); where they read shared memory, that elementwise product
    (the product's accumulator spills)."""
    memories = call.memories
    traced = functools.reduce(jnp.add, (
        _memory_sum(call, issue, column("entered", memories, j), column("leaving", call.gradient_memories, j))
        for j in range(blocks)))
    return traced if memory_scale is None else traced * memory_scale


class _Ranges:
    """A `_query_key` step's range terms (`after` and `leaving` a row block's, `sum(S dS)` its key block's),
    each at `at` (its key block, among its splits' where each split's is its own, and its value head) of its
    output: stored as formed where its program takes one split, else gathered (`summing`) and summed over
    the value head's splits in the walk's carry (`_ranges_summed`)."""

    def __init__(self, call: Call, summing: bool, at: tuple):
        self.call, self.summing, self.at, self.terms = call, summing, at, []

    def emitted(self, span, *terms) -> None:
        """Each of `terms` `(ref, value)` at `span` of its output: none where the call forms no range terms
        (`Call.decayed`: its refs and values None)."""
        for ref, value in terms:
            if ref is None or value is None:
                continue
            place = ref.at[(*self.at, span)]
            if self.summing:
                self.terms.append((value, place))
            else:
                self.call.family.vector_written(place, value)

    def carried(self, carry: tuple, last) -> tuple:
        """The walk's carry past the step: its terms added (`_ranges_summed`) where it sums them."""
        return _ranges_summed(self.call, carry, self.terms, last) if self.summing else carry


def _ranges_carried(call: Call) -> tuple:
    """The carry `_ranges_summed` sums a value head's range terms in, zero as `_query_key`'s walk starts: each
    row block's `after` and `leaving` (`Call.pair` rows each), then `sum(S dS)` (a key block's), fp32 in a
    row's layout (`Family.as_row`), as the walk's products reduce them."""
    def zero(size: int) -> jax.Array:
        return call.family.as_row(call.family.zeros((size,)))

    return (*(zero(call.pair) for _ in range(2 * call.pair_blocks)), zero(call.block))


def _ranges_summed(call: Call, carry: tuple, terms: Sequence, last) -> tuple:
    """`_query_key`'s step's range terms `terms` (each `(value, ref)`, in `_ranges_carried`'s order) added to
    the walk's `carry`, the totals stored once to their refs at the value head's `last` split, whose next
    step starts the next head's from zero: a program walking a value head's splits (`_walks_splits`) sums its
    range terms over them itself, one store a head, where XLA summed every split's apart after the launch."""
    family = call.family
    totals = tuple(total + family.as_row(value) for total, (value, _) in zip(carry, terms, strict=True))

    @pl.when(last)
    def _():
        for total, (_, ref) in zip(totals, terms, strict=True):
            family.vector_written(ref, total)

    return tuple(jnp.where(mosaic.laid(last, total), jnp.zeros_like(total), total) for total in totals)

def _query_key_shared(call: Call) -> tuple[str, ...]:
    """`_query_key`'s streams every value head's step reads alike (`_walked_once`): the key head's queries
    and keys, and without the delta rule its scores' gradient too (under it each step's value head's own)."""
    return ("queries", "keys") if call.delta else ("queries", "keys", "ds")


def _walked_once(call: Call, streams: dict, shared: tuple[str, ...]) -> tuple[dict, dict]:
    """A walk's `streams` (its views or its blocks, by part name) as those its steps stream and those it
    loads once (`mosaic.Walk.once`, on a family whose walks load them, `Family.walks_once`, a persistent
    tile's at its turn): the `shared` ones every step reads alike (`_query_key_shared`, `_KEYED`). Streamed,
    a step each of a group's value heads loaded them again, the 4B SSD's twelve where one serves."""
    once = shared if call.family.walks_once else ()
    held = {name: value for name, value in streams.items() if name.rstrip("0123456789") in once}
    return {name: value for name, value in streams.items() if name not in held}, held


def _query_key_model(call: Call) -> float:
    """`_query_key`'s model FLOPs of a key block of a chunk and key head, over every value split, a step a
    value head of its group: each value head's three memory products (two without the delta rule's weights)
    and the scores' gradient's two, a key head's two without the delta rule; a split's tile its share
    (`_query_key`); its scores' products a block of pairs each up to the diagonal (`Call.pair`)."""
    chunk, pair, blocks = call.chunk, call.pair, call.pair_blocks
    scores = pair * pair * blocks * (blocks + 1) * call.block
    each = (2 + call.delta) * chunk * call.value_width * call.block + scores * call.delta
    return 2 * (each * call.group + scores * (not call.delta))


def _value_grads(call: Call) -> Operand:
    """The form the corrected values' gradient `du` passes from `_local_back` through `_reverse` in: the held
    operand's for the delta rule (fla rounds its `dv` so); without it fp32, as mamba_ssm accumulates `dx` and
    sums `ddt` from it in fp32 (`_chunk_scan_chunk_state_bwd_dx`): rounded, a token's write gate's gradient
    `sum(v du)` took the rounding of every `du` it sums."""
    return call.held if call.delta else fp32_operand(call)


def _gated_values_stored(call: Call, slots, columns, out, dv, refs, h, span, slice_index, *, rows=None):
    """A block of a chunk's rows' values' gradient through the walk's gate (`_values_gated_back`, at the
    head's write gate and skip; the block's `rows` of the walk's tiles, `span` of the call's), its gate's and
    two-band skip's terms stored at the block's span of their outputs: the gated gradient."""
    beta_ref, skip_ref, gated_ref = refs
    skip = None if skip_ref is None else call.family.entry_of(skip_ref, h)
    dv, beta_grad, *skipped = _values_gated_back(call, slots, columns, out, dv,
                                                 call.family.rows_of(beta_ref.at[h, span]), skip, rows=rows)
    call.family.vector_written(gated_ref[0].at[slice_index, h, span], beta_grad)
    if skipped:
        skip_hi, skip_lo = skipped[0]
        call.family.vector_written(gated_ref[1].at[2 * slice_index, h, span], skip_hi)
        call.family.vector_written(gated_ref[1].at[2 * slice_index + 1, h, span], skip_lo)
    return dv

def _score_grads(call: Call) -> Operand:
    """The form the scores' gradient passes from `_scores_back` to `_query_key` in: the held operand's
    (`Call.held`), each value head's for the delta rule (fla's dqkwg rounds it so); without it a key head's,
    summed over its value heads in fp32 first, as mamba_ssm sums its `dCB` over a group's heads before its
    products round it (`_chunk_scan_bwd_dcb`, `_bmm_chunk_bwd`'s `dot_dtype`). Each value head's rounded on
    its own, even in two bf16 parts, a one-token document's C row, far smaller than the rest, lay past
    mamba_ssm's allowed distance from float64. Under the run's fast forms (`Call.rounded`) the held form is
    the operands' 16-bit one, mamba_ssm's rounding; under the accurate forms fp32's three parts, as the
    portable math holds it: rounded to bf16 there, a query row whose terms cancel under aligned keys lay at
    0.94 of its size against the recurrence's 3.3e-3 in fp32 (row 16686)."""
    return call.held


def _head_grads(call: Call) -> Operand:
    """The form `_scores_back` stores each value head's scores' gradient in: `_score_grads`' where a value
    head is its key head's alone (the delta rule's, or a group of one), else fp32, the group's sum's terms
    (`_grouped_scores`)."""
    grouped = not call.delta and call.group > 1
    return fp32_operand(call) if grouped else _score_grads(call)


def _grouped_scores(ds: jax.Array, call: Call) -> jax.Array:
    """`_scores_back`'s value heads' scores' gradients `[R, HV * C]` fp32 summed over each key head's group
    in `_score_grads`' form, compensated and rounded once (`precision.compensated_sum`): near-zero decays
    leave a token's own ds dominant, its heads cancelling far below their terms, which a plain sum loses
    (row 2066). Summed in XLA, not the launch: a program a chunk and key head stepping its value heads
    underfills the device at many heads, and its running pair holds a consumer-fed thread past 255
    registers (row 10522)."""
    if call.delta or call.group == 1:
        return ds
    summed = compensated_sum(ds.reshape(ds.shape[0], call.heads // call.group, call.group, call.chunk), (2,))
    return _score_grads(call).split(summed.reshape(ds.shape[0], -1))


def _scores_back_held(call: Call, grads: Operand) -> Held:
    """What `_scores_back`'s consumer thread holds: the scores' gradient fp32 and narrow, the pairs'
    decays, the scores and the pair terms, the masks, and the pairs' sum's product: three fp32 tiles at
    once, the decays taken before the scores' product and each block sum into one accumulator
    (`algebra.scores_gradient`; an accumulator a block raises the need past one accumulator's). Where the
    scores' gradient leaves in parts (an fp32 call's), the remainder each part after the first is formed from
    (`product.formed`), which unstated understates ptxas's need. Stored fp32 (a key head's group's terms,
    `_head_grads`), the fp32 tile is stored as it is, no narrow copy."""
    chunk, given, held = call.pair, call.given, call.held
    # A block of the chunk's pairs at a time (`Call.pair`), each block's row sums carried to the next.
    narrow = [] if grads.stored == jnp.float32 else held_tile(grads, chunk, chunk)
    # In turn: the queries against the keys read transposed ('local_t'); the output's gradient against the
    # corrected values read transposed ('values_ds'); the pairs' sum's three fp32 parts against the exact
    # bf16 triangle (`algebra.scores_gradient`). Without a decay gradient (`Call.decayed`) the values' alone,
    # no scores or pairs beside the scores' gradient.
    paired = [
        product_fragments(call, (given, chunk, call.block), (given, call.block, chunk), rhs_transposed=True),
        product_fragments(call, (Operand(call.rows, 3, jnp.dtype(jnp.float32)), chunk, chunk),
                          (Operand(call.rows, 1, jnp.dtype(jnp.bfloat16)), chunk, chunk)),
    ] if call.decayed else []
    phases = ([f32(chunk, chunk)] * (1 + 2 * call.decayed + (grads.parts > 1))
              + [f32(chunk, 1)] * (call.pair_blocks > 1) + narrow + masks(chunk, chunk)
              + largest_live_set(
                  product_fragments(call, (given, chunk, call.value_block), (held, call.value_block, chunk),
                                    rhs_transposed=True), *paired),)
    return Held(phases=phases)


def _pairs_walked(call: Call, pair_block: Callable, zero: Callable) -> None:
    """`_scores_back`'s walk of a chunk's blocks of pairs: each block `(r, c)` to the diagonal
    `pair_block(r, c, before, behind=..., diagonal=...)`, its rows' terms from the column blocks before it
    carried to the next, and `zero(r, c)` each block past it, as `_grouped_scores` sums every block.
    Unrolled a column block at a time; where its launches loop (`Call.loops_pairs`), a row block a loop, its
    blocks before the diagonal a loop carrying its terms from zero at a static offset `pair` (every pair of
    a block past the diagonal kept at any offset past its rows, so no mask is traced), then its diagonal
    block, then the zeros past it."""
    pair, blocks, family = call.pair, call.pair_blocks, call.family
    if call.loops_pairs:
        def row_block(r, carry):
            def off_diagonal(c, before):
                return pair_block(r, c, before, behind=pair, diagonal=False)

            terms = family.as_row(family.zeros((pair,))) if call.decayed else None
            if call.decayed:
                terms = jax.lax.fori_loop(0, r, off_diagonal, terms)
            else:
                jax.lax.fori_loop(0, r, lambda c, carry: (off_diagonal(c, None), carry)[1], None)
            pair_block(r, r, terms, behind=0, diagonal=True)
            return jax.lax.fori_loop(r + 1, blocks, lambda c, carry: (zero(r, c), carry)[1], carry)

        jax.lax.fori_loop(0, blocks, row_block, None)
        return
    before: list = [None] * blocks
    for c in range(blocks):
        for r in range(c):
            zero(r, c)
        for r in range(c, blocks):
            before[r] = pair_block(r, c, before[r], behind=(r - c) * pair, diagonal=r == c)


@lowered_once
def _scores_back(q, k, corrected, do, prefix: tuple, taken, beta, call: Call, *, scale: float):
    """`(ds in `_head_grads`' form, decay [HV, R] fp32)`: each chunk and value head's scores' gradient and
    the decay's gradient from its pair terms (`algebra.scores_gradient`, `algebra.summed_pairs`), fla's
    dqkwg's part the memory's products do not take, a program a chunk and value head; without the delta rule
    a key head's value heads' each fp32, which `_grouped_scores` sums. Persistent: apart from `_query_key`,
    each launch's tiles a thread's registers hold (one launch spills). A program walks its chunk's pairs a
    block of `Call.pair` rows and columns at a time, a column block against each row block from its own on,
    its operands read once: ds a block at a time (zero past the diagonal), each block's part of its column's
    tokens' decay sums its row block's own row of the launch's `[blocks, HV, R]`, which XLA sums (held
    across the row blocks, the sums and each block's columns' vectors spill a 128-token chunk), and each row
    block's terms before a column block carried to it."""
    chunk, pair, blocks = call.chunk, call.pair, call.pair_blocks
    width, value_width, family = call.width, call.value_width, call.family
    grads = _head_grads(call)
    held, given = call.held, call.given
    value_blocks = value_width // call.value_block

    def program(at, q_ref, k_ref, v_ref, do_ref, *refs, streams, staging, landing):
        limbs = call.prefix_limbs
        prefix_refs, column_refs = refs[:limbs], refs[limbs:2 * limbs]
        _taken_ref, beta_ref, ds_ref, *decay_ref = refs[2 * limbs:]
        n, h = at["chunks"], at["heads"]
        first = n * chunk
        keyed = h // call.group * width
        # The queries and keys where the scores' product forms pair terms (`Call.decayed`).
        views = stream_views(lambda i: (0, 0), queries=given.views(q_ref, first, chunk, keyed, width),
                             keys=given.views(k_ref, first, chunk, keyed, width)) if call.decayed else {}
        views |= stream_views(lambda i: (0, 0), values=held.views(v_ref, first, chunk, h * value_width,
                                                                  value_width),
                              out=given.views(do_ref, first, chunk, h * value_width, value_width))
        vectors = {**dict(zip(head_names(call), prefix_refs, strict=True)),
                   **dict(zip(head_names(call, column=True), column_refs, strict=True))}
        # The head's vectors streamed where the family copies them, else read in its prologue.
        streamed = family.copies_vectors
        if streamed:
            views |= vector_views(n, h, **vectors)
        read = prefix_reader(call, vectors, h, streamed=streamed, first=first)

        def step(index, slots, carry, accumulators, loaded=None):
            del index
            found = read(slots) if streamed else loaded
            assert found is not None, "a family that streams no vectors loads them in the prologue"
            rows_of, columns_of = found
            summing = summed_issuer(tuple(staging), call) if call.decayed else None

            def tile(name, operand, b, j, *, width=call.block):
                return stream_tile(slots, name, operand, rows=pl.ds(b * pair, pair),
                                   columns=pl.ds(j * width, width))

            def stored(ds, r, c):
                grads.store(ds_ref, ds, first + r * pair, pair, h * chunk + c * pair, pair, family=family,
                            smem=landing["square"])

            issuer = Issuer(call)
            # A call's value products in fp32's parts compensated across the value blocks (rows 15301, 15314).
            value_issue = functools.partial(_compensated_values, issuer) if _compensates(call) else None

            def pair_block(r, c, before, *, behind: int, diagonal: bool):
                # Block `(r, c)`, its rows `behind` its columns' (a block past the diagonal's every pair kept
                # at any offset past its rows, so a looped walk's is static): its scores' gradient stored,
                # its pairs' sums written where a gradient reaches the decay, and its rows' terms with
                # `before` (the earlier column blocks') returned for the next column block.
                span = pl.ds(first + c * pair, pair)
                # The columns' vectors read once the products are summed (`algebra.scores_gradient`).
                ds, pairs = algebra.scores_gradient(
                    functools.partial(tile, "queries", given, r),
                    functools.partial(tile, "keys", given, c), width // call.block,
                    functools.partial(tile, "values", held, c, width=call.value_block),
                    functools.partial(tile, "out", given, r, width=call.value_block), value_blocks,
                    rows_of(r), scale, grads.dtype, issuer.summed, laid=functools.partial(columns_of, c),
                    column_scale=(functools.partial(family.columns_of, beta_ref.at[h, span])
                                  if call.gated_keys else None),
                    value_issue=value_issue, apart=call.apart, behind=behind, paired=call.decayed,
                    plain=call.plain_decays)
                # A gradient stored in one part, before the pairs' sum, so it is gone through the sum's
                # products; in parts (an fp32 call's), after it, its parts formed once the pairs are gone.
                whole = grads.parts == 1
                if whole:
                    stored(ds, r, c)
                carried = None
                if summing is not None and pairs is not None:
                    # Its rows' terms carried to the next column block taken before the pairs' sum, so the
                    # pairs are gone with it.
                    if not diagonal:
                        carried = jnp.sum(pairs, axis=1) + (0.0 if before is None else before)
                    call.family.vector_written(decay_ref[0].at[r, h, span], algebra.summed_pairs(
                        pairs, *summing, before=before, diagonal=diagonal))
                if not whole:
                    stored(ds, r, c)
                return carried

            _pairs_walked(call, pair_block, functools.partial(stored, jnp.zeros((pair, pair), grads.dtype)))
            return carry, accumulators

        return mosaic.Walk(views, step, steps=1, prologue=None if streamed else lambda: read(None))

    keyed = {"queries": ((chunk, width), given), "keys": ((chunk, width), given)} if call.decayed else {}
    tiles = stream_blocks(**keyed, values=((chunk, value_width), held), out=((chunk, value_width), given))
    tiles |= vector_blocks(call, *head_names(call), *head_names(call, column=True))
    # The pairs' decay sums where a gradient reaches the decay (`Call.decayed`).
    out_type = (grads.shape(call.heads * chunk),
                *((TokenLaid((blocks, call.heads, call.rows)),) * call.decayed))
    # The scores' gradient, scores and pairs' sums a block of pairs each up to the diagonal, each value
    # head's: the model's.
    model = pair * pair * blocks * (blocks + 1) * (value_width + (width + pair) * call.decayed)
    ds, *decay = launch_kernel(program, call, rows=0, out_type=out_type, grid=(call.chunks, call.heads),
                               grid_names=("chunks", "heads"), blocks=tiles, stages=1,
                               live=chunk_liveness(4 + 2 * len(prefix)), steps=1, model=model,
                               held=_scores_back_held(call, grads),
                               staging=summing_staging(call) if call.decayed else (),
                               landing={"square": grads.landing(pair, pair)},
                               persistent=True)(q, k, corrected, do, *prefix, *prefix, taken, beta)
    if not decay:
        return ds, None
    (decay,) = decay
    if blocks == 1:
        return ds, decay[0]
    # Each token's terms from the row blocks at or past its own, which wrote them.
    wrote = jnp.arange(blocks)[:, None, None] >= (jnp.arange(call.rows) % chunk // pair)[None, None, :]
    return ds, jnp.where(wrote, decay, 0.0).sum(0)


@lowered_once
def _system_back(a, k, v, dw, du, prefix: tuple, beta, taken, call: Call):
    """`(dL [R, HV * C], dv [R, HV * Dv])` as `call.held` and `dbeta [HV, R]` fp32: the WY representation's
    backward's system and values parts a chunk and value head at a time (fla's prepare_wy_repr_bwd's,
    `algebra.system_gradient`, `algebra.values_gradient`) from `w`'s and `u`'s gradients `dw`, `du`
    (`call.held`) and the inverse `a` less its unit diagonal (`_solved`'s): the system's gradient, which
    `_keys_back` takes, then the values' gradient and beta's through `u` from the inverse, values and `du` the
    launch streamed for the system's, read once. Apart from `_keys_back`, whose tiles beside these a thread's
    registers do not hold."""
    call = issuing(call, _system_back)
    chunk, vb = call.chunk, call.value_block
    width, value_width, family = call.width, call.value_width, call.family
    held, given = call.held, call.given
    # The square's operand and a value tile's, each shape's tile one (a chunk as wide as a value tile): the
    # keys and values the inverse's gradient takes are read as they are streamed.
    shapes = (chunk, chunk), (chunk, vb)
    staged = list(dict.fromkeys(shapes))

    def program(at, a_ref, k_ref, v_ref, dw_ref, du_ref, *refs, streams, staging, landing):
        limbs = call.prefix_limbs
        prefix_refs, (beta_ref, *refs) = refs[:limbs], refs[limbs:]
        # The prefix and beta read as a row's vectors and again as a column's, each from an operand of its
        # own: one ref loaded in both layouts is refused by a cp.async family's layout inference (an A100's).
        column_refs, (beta_column_ref, _taken_ref, dl_ref, dv_ref, dbeta_ref) = refs[:limbs], refs[limbs:]
        n, h = at["chunks"], at["heads"]
        row, span = n * chunk, pl.ds(n * chunk, chunk)
        square, valued = (staging[staged.index(shape)] for shape in shapes)
        views = stream_views(lower=held.views(a_ref, row, chunk, h * chunk, chunk),
                             keys=given.views(k_ref, row, chunk, h // call.group * width, width),
                             values=given.views(v_ref, row, chunk, h * value_width, value_width),
                             w_grads=held.views(dw_ref, row, chunk, h * width, width),
                             u_grads=held.views(du_ref, row, chunk, h * value_width, value_width))

        def step(index, slots, carry, accumulators):
            del index

            column = functools.partial(column_tile, call, slots)
            value_column = functools.partial(column, width=vb)

            beta = family.rows_of(beta_ref.at[h, span])
            lower = stream_tile(slots, "lower", held)
            issue = Issuer(call, {"inverse_t": square, "inverse_l": square})
            d_l = algebra.system_gradient(
                lower, functools.partial(column, "keys", given),
                width // call.block, functools.partial(value_column, "values", given), value_width // vb,
                functools.partial(column, "w_grads", held), functools.partial(value_column, "u_grads", held),
                beta, tuple(family.rows_of(ref.at[h, span]) for ref in prefix_refs), held.dtype, issue,
                issue.summed_together, laid=tuple(family.columns_of(ref.at[h, span]) for ref in column_refs),
                laid_beta=family.columns_of(beta_column_ref.at[h, span]), plain=call.plain_decays)
            held.store(dl_ref, d_l, row, chunk, h * chunk, chunk, family=family, smem=landing["square"])
            stored = block_stored(call, dv_ref, row, h * value_width, landing["block"], width=vb)
            family.vector_written(dbeta_ref.at[h, span], algebra.values_gradient(
                lower, functools.partial(value_column, "values", given), value_width // vb,
                functools.partial(value_column, "u_grads", held), beta, held.dtype,
                Issuer(call, {"inverse_t": valued}), emit=stored))
            return carry, accumulators

        return mosaic.Walk(views, step)

    tiles = stream_blocks(lower=((chunk, chunk), held), keys=((chunk, width), given),
                          values=((chunk, value_width), given), w_grads=((chunk, width), held),
                          u_grads=((chunk, value_width), held))
    # The weighted keys' and values' products into the inverse's gradient, its products through it, and the
    # inverse's product into each value block's gradient: the model's.
    model = 2 * chunk * chunk * (width + 2 * value_width + 2 * chunk)
    # Where products overlap (warpgroup MMA's), the values' phase holds the write gates' and their gradient's
    # rows, and past two value blocks the next block's values loaded beside them (unstated, wide values
    # claim a residency whose cap spills).
    overlapping = ((held_tile(call.given, chunk, vb) if value_width // vb > 2 else []) + [f32(chunk, 4)] * 2
                   if call.family.products_overlap else [])
    held_tiles = Held(phases=(
        # In turn: the weights' and the values' gradients against the keys and values read transposed as
        # streamed, each sum its own accumulator ('inverse_dx', 'inverse_du'); then the masked gradient
        # against the inverse read transposed and the inverse read transposed against its product
        # ('inverse_l', 'inverse_t'; `algebra.system_gradient`).
        [f32(chunk, chunk)] * 2
        + largest_live_set(
            product_fragments(call, (held, chunk, call.block), (held, call.block, chunk),
                              rhs_transposed=True),
            product_fragments(call, (held, chunk, call.value_block), (held, call.value_block, chunk),
                              rhs_transposed=True)),
        # The adjoint's (`_wy_inverse_adjoint`): each product's fp32 sum beside the narrow one it read, then
        # its result beside the pairs' decays; four fp32 squares counted here overstate the need and refuse
        # the launch at every value block (row 13064).
        [f32(chunk, chunk)] * 2 + held_tile(held, chunk, chunk) + masks(chunk, chunk)
        + largest_live_set(
            product_fragments(call, (held, chunk, chunk), (held, chunk, chunk), rhs_transposed=True,
                              lhs_staged=True),
            product_fragments(call, (held, chunk, chunk), (held, chunk, chunk), rhs_staged=True)),
        # A value block's gradient in fp32 and narrow, the inverse read transposed against it ('inverse_t',
        # `algebra.values_gradient`), and the values in fp32.
        [f32(chunk, vb)] * 3 + held_tile(held, chunk, vb) + overlapping
        + product_fragments(call, (held, chunk, chunk), (held, chunk, vb))))
    out_type = (held.shape(call.heads * chunk), held.shape(call.heads * value_width),
                TokenLaid((call.heads, call.rows)))
    return launch_kernel(program, call, rows=1, out_type=out_type, grid=(call.chunks, call.heads),
                         grid_names=("chunks", "heads"), blocks=tiles, stages=1,
                         live=chunk_liveness(7 + 2 * len(prefix)), steps=1, model=model, held=held_tiles,
                         staging=staging_tiles(call.family, held, *staged), together=(chunk,) * 2,
                         landing={"square": held.landing(chunk, chunk), "block": held.landing(chunk, vb)})(
        a, k, v, dw, du, *prefix, beta, *prefix, beta, taken)


@lowered_once
def _keys_back(a, k, dw, dl, prefix: tuple, beta, taken, call: Call, summed, reads=None, queries=None):
    """`dk [R, H * Dk]` finished (`finished_form`: in the operands' dtype, the backward's keys' gradient) and
    `(dbeta, after, decay [blocks, HV, R])` fp32: the WY representation's backward's keys' part a key block of
    a chunk and key head at a time, a step each of its value heads (`algebra.keys_gradient`), given the
    system's gradient `dl` (`_system_back`'s): the keys' gradient through `w` and through the system, summed
    over the key head's value heads in fp32 in shared memory (`_keys_summed`) and added to the queries and
    keys launch's (`summed` `[R, H * Dk]` fp32, `_query_key`'s), stored once; beta's through both, the decay's
    range terms through `w`, and its gradient from the pair terms (`algebra.summed_pairs`, in the launch),
    each a key block's and value head's, which `gradients` sums (each linear in its block's terms). Each
    value head's keys' gradient stored apart (`[R, HV * Dk]`) took an XLA pass summing a key head's and adding
    the queries and keys launch's, the 27B gated delta net's 34 us on an H100. A program takes one key block:
    a program walking a chunk's key blocks holds each block's operand fragments across the walk, past 255
    registers. Under reads of their own (`reads` `[R, H * Dk]`, `recurrence.Hooks.erase` 'read'), `(dk,
    dreads, dbeta, after, decay)`: the keys' gradient through the system's columns alone, the reads' through
    `w` and its rows (`algebra.keys_gradient`'s `reads`), their key block streamed beside the keys' and summed
    alike. Its key block the call's, or narrower where a compile found it spilling (`Call.key_block`,
    `Tiles.keys`). Given the queries and keys launch's fp32 queries' gradient (`queries` `[R, H * Dk]`,
    `_finishes_queries`), the queries' finished beside the keys' and returned after theirs (`_keys_summed`).
    """
    chunk, block = call.chunk, call.key_block("recurrence_keys_back")
    width, family, group = call.width, call.family, call.group
    held, given, finished = call.held, call.given, finished_form(call, once=True)
    reading, finishing = reads is not None, queries is not None
    kinds = ("keys", "reads") if reading else ("keys",)
    # Its sums stored through the products' key block tile, which holds their finished form, else each
    # through its own tile, laid as its family's stores copy it (`_keys_summed`).
    lands = finished.stored == held.stored
    assert lands or not finishing, (finished, held)

    def program(at, a_ref, k_ref, dw_ref, dl_ref, *refs, streams, staging, landing):
        del landing
        prefix_refs, (beta_ref, _taken_ref, *refs) = refs[:len(prefix)], refs[len(prefix):]
        reads_ref, refs = (refs[0], refs[1:]) if reading else (None, refs)
        summed_ref, *refs = refs
        queries_ref, refs = (refs[0], refs[1:]) if finishing else (None, refs)
        outs, refs = refs[:len(kinds)], refs[len(kinds):]
        queries_out, (dbeta_ref, *decay_refs) = (refs[0], refs[1:]) if finishing else (None, refs)
        after_ref, decay_ref = decay_refs if call.decayed else (None, None)
        c, n, keyed = at["blocks"], at["chunks"], at["heads"]
        row, span, first = n * chunk, pl.ds(n * chunk, chunk), keyed * group
        # The step's squares and, where a chunk is wider than a key block, a block's apart: the products'
        # operands in registers (the rest are streamed); the decay's pair sums', the key head's sums last.
        sums: dict[str, Any] = dict(zip(kinds, staging[-len(kinds):], strict=True))
        square, *rest = staging[:-len(kinds)]
        blocked, summing = (rest[0], rest[1:]) if chunk != block else (square, rest)
        column = keyed * width + c * block
        views, once = _keys_views(call, (a_ref, dl_ref, dw_ref, k_ref, reads_ref, summed_ref), row=row,
                                  first=first, column=column, key_column=c * block)

        def zeroed():
            # In the accumulator's layout, as the walk adds into them: a splat stores into no tiled staging.
            for tile in sums.values():
                family.written(tile, family.as_tile(family.zeros((chunk, block))), optimized=False)

        def step(index, slots, carry, accumulators):
            h = first + index

            rowed = tuple(family.rows_of(ref.at[h, span]) for ref in prefix_refs)
            beta = family.rows_of(beta_ref.at[h, span])
            # Finish the system's pair reduction before forming the row gradients: no decay term
            # or key gradient needs to stay in registers across the three-part triangle product.
            system = stream_tile(slots, 'system', held)
            key = stream_tile(slots, 'keys', given)
            issue = Issuer(call, {"inverse_t": blocked, "keys_dlt": square})
            if decay_ref is not None:
                rows = stream_tile(slots, 'reads', given) if reading else key
                pairs = algebra.key_decay_pairs(system, key, rows, beta, issue)
                summed, columns = summed_issuer(tuple(summing), call)
                call.family.vector_written(decay_ref.at[c, h, span],
                                           algebra.summed_pairs(pairs, summed, columns))
            d_beta, after = algebra.keys_gradient(
                stream_tile(slots, "lower", held), key, stream_tile(slots, "w_grads", held), system, beta,
                rowed, held.dtype, issue, emit=lambda kind, grad: _summed_into(call, sums[kind], grad),
                reads=stream_tile(slots, "reads", given) if reading else None, decayed=call.decayed,
                plain=call.plain_decays)
            call.family.vector_written(dbeta_ref.at[c, h, span], d_beta)
            if after_ref is not None and after is not None:
                call.family.vector_written(after_ref.at[c, h, span], after)

            @pl.when(index == group - 1)
            def _():
                # Stored through the products' key block tile, free at the walk's end, where it holds the
                # finished form, else through each sum's own tile: no landing tile of its own.
                _keys_summed(call, sums, slots, dict(zip(kinds, outs, strict=True)), row, column, block,
                             blocked[0] if lands else None,
                             queries=(queries_ref, queries_out) if finishing else None)

            return carry, accumulators

        return mosaic.Walk(views, step, steps=group, prologue=zeroed, once=once)

    tiles = stream_blocks(lower=((chunk, chunk), held), keys=((chunk, block), given),
                          w_grads=((chunk, block), held), system=((chunk, chunk), held),
                          summed=((chunk, block), fp32_operand(call)),
                          **({"reads": ((chunk, block), given)} if reading else {}))
    blocks = width // block
    terms = TokenLaid((blocks, call.heads, call.rows))
    out_type = (*(finished.shape(call.heads // group * width),) * (len(kinds) + finishing), terms,
                *((terms, terms) * call.decayed))
    # A value head's key block's products through `w` and the system, and (where decayed) its keys' own pairs.
    model = 2 * chunk * chunk * ((3 + call.decayed) * block) * group
    grid, (streamed, once) = (blocks, call.chunks, call.heads // group), _walked_once(call, tiles, _KEYED)
    # Each kind's sum at its fragments' swizzle (`summed_memory`) where it lands through the products' tile,
    # else plain, as a family copying rows out of it reads it (`_keys_summed`).
    sum_tile = (summed_memory(call.family, (chunk, block)) if lands
                else plain_memory(call.family, (chunk, block), jnp.float32))
    return launch_kernel(program, call, rows=1, out_type=out_type, grid=grid,
                         grid_names=("blocks", "chunks", "heads"), blocks=streamed, once=once or None,
                         stages=_keys_stages(call), live=chunk_liveness(5 + len(prefix)), steps=group,
                         model=model, held=_keys_back_held(call, block, reading),
                         staging=(staging_tiles(call.family, held,
                                                *dict.fromkeys(((chunk, chunk), (chunk, block))))
                                  + (summing_staging(call) if call.decayed else ())
                                  + (sum_tile,) * len(kinds)),
                         block=block)(
        a, k, dw, dl, *prefix, beta, taken, *(() if reads is None else (reads,)),
        summed.astype(jnp.float32), *(() if queries is None else (queries.astype(jnp.float32),)))


def _finishes_queries(call: Call, dq) -> bool:
    """Whether `_keys_back` finishes the queries' gradient `dq` beside the keys' (`_keys_summed`): where `dq`
    is fp32 (`_query_key_summed`'s under the delta rule, which adds to the keys' sums alone) and the keys'
    finished form is narrower and lands through the products' tile (`finished_form`). Rounded by XLA after,
    it took a pass of its own: a B200's packed 32k-token Qwen3-Next layer's training, 53 us of its 5.95 ms."""
    finished = finished_form(call, once=True)
    return (jnp.dtype(dq.dtype) == jnp.float32 and jnp.dtype(finished.stored) != jnp.float32
            and finished.stored == call.held.stored)


def _keys_stages(call: Call) -> int | tuple[int, int]:
    """The depth of `_keys_back`'s walk over its key head's value heads: the next head's blocks in flight
    beside the products where a TMA copy moves each (`Transport.loads_ahead` one), one head's at a time where
    its consumers' threads issue cp.async's copies between their products (`loads_ahead` past one): two in
    flight took the last of an A100's registers, its keys launch at a 64-wide key block spilling at 255
    where one held at 251 to 253 (Qwen3-Next's and Qwen3.5-27B's gated delta nets, a 192-wide value head)."""
    return (1, min(2, call.group)) if call.family.loads_ahead == 1 else 1


_KEYED = ("keys", "reads", "summed")
"""`_keys_back`'s streams of its key head's key block, which every value head's step reads alike: its keys,
its reads and the queries and keys launch's keys' gradient (`_keys_views`), loaded once a walk where its
family walks them (`_walked_once`), else again a step."""


def _keys_views(call: Call, refs: tuple, *, row, first, column, key_column) -> tuple[dict, dict]:
    """`_keys_back`'s streams' views (`stream_views`) for a program's key block of chunk rows from `row`, its
    key head's first value head `first`, its keys' and the summed gradient's columns from `column`: step `i`
    the key head's `i`-th value head's inverse, system gradient (a chunk's columns a head) and weights'
    gradient (a value head's key block, `key_column` into it), the key head's keys, reads and summed keys'
    gradient alike each step (`_KEYED`), as those streamed and those loaded once (`_walked_once`)."""
    chunk, width, block, group = call.chunk, call.width, call.key_block("recurrence_keys_back"), call.group
    held, given = call.held, call.given
    a_ref, dl_ref, dw_ref, k_ref, reads_ref, summed_ref = refs
    views = {**stream_views(lambda i: (0, i),
                            lower=held.views(a_ref, row, chunk, first * chunk, group * chunk),
                            system=held.views(dl_ref, row, chunk, first * chunk, group * chunk)),
             **stream_views(lambda i: (0, i * (width // block)),
                            w_grads=held.views(dw_ref, row, chunk, first * width + key_column,
                                               (group - 1) * width + block)),
             **stream_views(lambda i: (0, 0),
                            keys=given.views(k_ref, row, chunk, column, block),
                            summed=fp32_operand(call).views(summed_ref, row, chunk, column, block),
                            **({"reads": given.views(reads_ref, row, chunk, column, block)}
                               if reads_ref is not None else {}))}
    return _walked_once(call, views, _KEYED)


def _keys_summed(call: Call, sums: dict, slots, outs: dict, row, column, block: int, landed, *,
                 queries: tuple | None = None) -> None:
    """`_keys_back`'s key head's sums over its value heads (`sums`, fp32 tiles in shared memory, by kind),
    the keys' with the queries and keys launch's keys' gradient added (the walk's `summed` slot), each stored
    once to `outs[kind]` in its finished form (`finished_form`), through `landed` in turn (`Family.stored`
    waits out the last one's read of it), or where None through its sum's own tile: a landing tile beside the
    sums' passed an fp32 call's keys launch's addresses past a thread's registers on an H100. A sum's own
    tile lies plainly (`plain_memory`), its parts written back as they lie, as the walk adds into it
    (`_summed_into`): no optimized transfer takes the warpgroup's layout into an unswizzled tile, and an
    fp32 call's keys launch did not lower on an H100. With `queries` (`(given, out)`: the queries and keys
    launch's fp32 queries' gradient and its finished output, `_finishes_queries`), the key block's queries'
    read from global memory in the accumulator's layout and stored finished through `landed` after them."""
    family, finished = call.family, finished_form(call, once=True)
    added = {"keys": stream_tile(slots, "summed", fp32_operand(call)).value()}
    for kind, tile in sums.items():
        value = family.tile_of(tile) + added[kind] if kind in added else family.tile_of(tile)
        views = finished.views(outs[kind], row, call.chunk, column, block)
        if landed is None:
            written = [functools.partial(family.written, value=piece, optimized=False)
                       for piece in finished.pieces(value)]
            family.stored([stores.StagedWriter(write) for write in written], views, smem=tile)
        else:
            family.stored(finished.pieces(value), views, smem=landed)
    if queries is not None:
        given, out = queries
        value = family.tile_of(given.at[pl.ds(row, call.chunk), pl.ds(column, block)])
        family.stored(finished.pieces(value), finished.views(out, row, call.chunk, column, block),
                      smem=landed)


def _keys_back_held(call: Call, block: int, reading: bool) -> Held:
    """`_keys_back`'s consumer thread at key block `block`: the system's gradient narrow and scaled by beta
    beside the key block's terms: through `w`, the keys in fp32, the product being issued and the sum it joins
    (`algebra.keys_gradient`: each term dies as the next forms); then its keys' own pairs, the pair terms, and
    the pairs' sums' masks and product; at its last value head its sums and the summed keys' gradient read
    for their store (`_keys_summed`). In turn (`algebra.keys_gradient`): the inverse read transposed against
    the weights' gradient ('inverse_t'), the system's gradient and its transpose against the keys ('keys_dl',
    'keys_dlt'). Under reads of their own a block's reads in fp32 beside its keys; the reads' gradient and the
    keys' are summed in turn, neither beside the other."""
    chunk, held = call.chunk, call.held
    keyed = largest_live_set(
        product_fragments(call, (held, chunk, chunk), (held, chunk, block)),
        product_fragments(call, (held, chunk, chunk), (call.given, chunk, block)))
    apart = [f32(chunk, block)] * reading
    first_phase = held_tile(held, chunk, chunk) * 2 + [f32(chunk, block)] * 4 + apart + keyed
    pair_phase = held_tile(held, chunk, chunk) + [f32(chunk, chunk)] * 4 + masks(chunk, chunk)
    stored = [f32(chunk, block)] * 2
    if held.parts > 1 and product_results(call) == "registers":
        # An fp32 call's on warpgroup MMA (without these, its stated registers short of its need): its row
        # outputs kept beside the gradient's phase, and the pair sums' three-part operand, its exact bf16
        # triangle and their partial sums.
        rows = f32(chunk, 4)
        first_phase = first_phase + [rows] * (2 + 2 * call.decayed)
        pair_phase = (held_tile(Operand(call.rows, 3, jnp.dtype(jnp.float32)), chunk, chunk)
                      + held_tile(Operand(call.rows, 1, jnp.dtype(jnp.bfloat16)), chunk, chunk)
                      + [f32(chunk, chunk)] * 4 + masks(chunk, chunk) + [rows] * 2)
    return Held(phases=(first_phase, pair_phase, stored) if call.decayed else (first_phase, stored))
