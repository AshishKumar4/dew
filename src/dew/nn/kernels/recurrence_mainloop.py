"""The chunked recurrences' plain-JAX mainloop (`xla_mainloop`): the chunk forms written from a recurrence's
token map (`recurrence_forms`, a coupled pair's `recurrence_coupled`), walked a chunk at a time in XLA, a
sequence's documents, its forked calls' tables and its shards included. It computes every hook
(`recurrence.Hooks`): Dew's float32 reference and the portable route of the chunked op
(`recurrence_chunk.chunk`), which takes it where no kernel takes a call."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from dew import _cache
from dew.mesh import mesh_axes
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.nested import nested
from dew.nn.precision import at_least_fp32
from dew.nn.residuals import recomputed_memory
from dew.nn.sharding import (
    explicit_placement,
    explicit_spec,
    mapped_part,
    placed_like,
    rows_like,
    spec_partitions,
    varying_like,
    with_partitions,
)

from . import recurrence_coupled, recurrence_forms, setting
from .forked_documents import Forked
from .recurrence import Reads
from .recurrence_forked import forked_adjoint, forked_replay, forked_steps, most_segments, taken_up
from .recurrence_forms import FORMS_HELD, RESET, Transition


@dataclasses.dataclass(frozen=True)
class Tiles:
    """The plain-JAX mainloop's config (`xla_mainloop`): its walk's chunk of `chunk` tokens."""

    chunk: int


def grouped(query, key, value, dtype):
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


def chunk_operands(named: dict, starts, chunk_size: int, work) -> dict:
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
                 scale: float, delta: bool, dtype=None,
                 forked: Forked | None = None, reads: Reads = 'after', own=None, group: int = 1,
                 correction=None, erase_left=None, across=None, values_read: bool = False, coupled=None,
                 readout_stride: int = 1):
    """The plain-JAX mainloop: the recurrence over `config.chunk`-token chunks by the
    forms written from its token map (`recurrence_forms`, the compact WY form; each chunk's work that reads
    no memory at once, the memory's carry alone in sequence): each value head's update `h = D h - beta k
    (k^T D h) + beta k v^T` with the delta rule (`recurrence.update`'s), `h = D h + beta k v^T` without it,
    `D = exp(g)` a head's or each key's own, read `scale q^T h`; `(output, final memory)`, computed in at
    least fp32 (`work`), the output in `dtype` (the queries', keys' and values' common dtype where None, as
    the port returns it; a caller's epilogue passes its working dtype, unrounded) and the memory in `work`,
    the memory entering `state` (zero where None). A length off the chunk grid is padded with tokens that
    leave the memory as it was (zero keys and write gates, a unit decay). `starts` `[B, S]`, where given,
    marks packed documents' first tokens, each entering a zero memory (the forms' reset,
    `recurrence_forms.RESET`). A forked call (`forked`, `Chunk.loads`) walks its documents in place, each
    taking its memory up at its first token from its table, `state` `[B, S', Hv, Dk, Dv]`'s given ones then
    those documents store at their last tokens (`_walk`), the final memory the row's last, or where the call
    returns them (`Forked.leaves`) the stored ones `[B, held, Hv, Dk, Dv]`. The readout
    reads the memory entering its token where `reads` is 'before' (`recurrence.Hooks.reads`), or after its
    decay apart from every write of its `group` where 'apart' (`recurrence.Hooks.ranks`: Mamba-3's), and `own`
    `[Hv, Dk]`, where given, weighs the token's own write in it (`Hooks.own_weight`), each head's given every
    chunk. A turned call's turns are its wrapper's (`recurrence_turned`), which launches this
    unturned. `correction` `[B, S, Hv, Dk]`,
    where given, reads each token's correction of the decayed memory in place of its keys, `h = D h + beta k
    (v + c^T D h)^T` (an untied erase's laid tokens, `_erases_laid`), or with `erase_left` `[B, S, Hv, Dk]`
    each token's erase along it of the memory it enters beside its write, `h = D h + a (c^T h)^T + beta k v^T`
    (an additive erase's); `across` `[B, S, Hv, Dv]`, where
    given, decays the memory along its values too, `h = D h E + beta k v^T`, `E = exp(across)` (two-sided
    GLA's, `recurrence.Hooks.value_decay`); `values_read` reads the memory along its values (`h scale
    q`: Oja's rule's transposed memory, `_portable`); and `coupled` `(p [B, S, Hv, Dk], log_mu [B, S, Hv])`,
    where given, is a coupled momentum's erase keys and log decay (`recurrence.Hooks.coupled`), the memory a
    pair `[B, Hv, 2, Dk, Dv]` (`recurrence_coupled.forms`). Where `readout_stride` passes one (a token's
    updates laid in turn, `_laid`), every `readout_stride`-th update reads (`Transition.readout_stride`): the
    queries are the reading updates' alone, `[B, S / readout_stride, H, Dk]`, and so is the output, the
    chunk a whole number of reads, no readouts formed for the other updates; an unforked call's alone.
    """
    if readout_stride > 1 and (forked is not None or config.chunk % readout_stride
                               or query.shape[1] * readout_stride != value.shape[1]):
        raise ValueError(f"a walk reading every {readout_stride}-th update takes an unforked call's queries "
                         f"one a read, in chunks of whole reads, not {query.shape[1]} queries of "
                         f"{value.shape[1]} updates in chunks of {config.chunk}{' forked' if forked else ''}")
    dtype, work, query, key = grouped(query, key, value, dtype)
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
    operands = chunk_operands(tokens_by_name, starts, config.chunk, work)
    if readout_stride > 1:
        operands["q"] = chunk_operands({"q": query}, None, config.chunk // readout_stride, work)["q"]
    if own is not None:
        # Each head's weight every chunk, as the walk maps a row's and head's chunks.
        chunks = operands["q"].shape[2]
        operands["own"] = jnp.broadcast_to(own.astype(work)[None, :, None], (rows, heads, chunks, width))
    transition = Transition.of(operands, delta=delta, scale=scale, reads=reads, group=group,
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
        walk = walk_once(transition, recomputed_memory(), setting.context(), held=forked.held,
                          documents=forked.loads.shape[1], added=forked.adds is not None,
                          turned=forked.turning is not None, leaves=forked.leaves)
        outputs, final = _rows_local(walk, value)(operands, walked)
        final = jnp.moveaxis(final, 1, 2) if forked.leaves else final
    else:
        if state is None:
            state = rows_like(jnp.zeros((rows, heads, *transition.state), work), value)
        entering = varying_like(state.astype(work), *varying)
        walk = walk_once(transition, recomputed_memory(), setting.context())
        outputs, final = walk(operands, entering)
    out = outputs.reshape(rows, heads, -1, width if values_read else columns)
    return jnp.moveaxis(out[:, :, :length // readout_stride], 1, 2).astype(dtype), final


def _forms(form: Transition) -> recurrence_forms.Forms:
    """`form`'s chunk forms: a coupled pair's (`recurrence_coupled.forms`) or a single state's
    (`recurrence_forms.forms`)."""
    return (recurrence_coupled.forms if form.coupled else recurrence_forms.forms)(form)


@functools.lru_cache(maxsize=FORMS_HELD)
def walk_once(form: Transition, recomputed: bool, context: tuple, *, held: int = 0, documents: int = 0,
               added: bool = False, turned: bool = False, leaves: bool = False):
    """Trace once within a layer stack, under the setting its forms read (`setting.context`: the numerics and
    precision its products take). The portable walk launches no kernel and records no route, so its trace
    needs no receipt identity."""
    del context
    walked = _walk(form, recomputed, held, documents, added, turned, leaves)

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
    """`walk` (`walk_once`'s, its operands and memories led by `(rows, heads)`) on each device's own rows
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


def _walk(form: Transition, recomputed: bool, held: int = 0, documents: int = 0, added: bool = False,
          turned: bool = False, leaves: bool = False):
    """`xla_mainloop`'s walk over every row's and head's chunks (`[rows, heads, chunks, C, ...]` operands and
    the memory entering), by its token map's chunk forms (`_forms`): each chunk's values
    that read no memory at once, the memory alone in sequence, then each chunk's outputs from the memory
    entering it at once; its derivative the token update's replayed per chunk (algebra.md §6.9), each chunk's
    adjoint from the memory entering it. That memory is the backward's one checkpoint a chunk, kept but where
    the block's remat rung recomputes the delta rule's memory (`recomputed`, `recomputed_memory`, read as the
    call is traced: a scan differentiates its body's custom rules after the block's trace has left it), where
    the adjoint forms it again, as the port drops its own.

    A forked call's walk (`h` `(given [S', Dk, Dv], loads, stores and documents [chunks, C], entry?)`,
    `Forked.tokens`) walks its documents in place and holds a table of `held` stored memories beside the
    carry (`forked_steps`): a document's first token enters its table slot's memory (`table_read`, with its
    entry write added) wherever it falls in its chunk, and its last leaves its memory in its stored slot
    (`table_stored`), which a later document takes up, of the same chunk or another. Backwards, each chunk's
    token walk with its hooks is differentiated (`forked_adjoint`). A stored slot's cotangent gathers each
    document that read it and joins the walk at the token that stored it. A given memory gets the cotangent
    of its own readers. The walk's sizes are the tokens' and the table's, none the
    documents' bound's but the operands' own. One that `leaves` its documents' memories returns the stored
    ones in the last's place. Their cotangents enter the walk at the corresponding stores."""
    def entered(forms, operands, h, segments):
        memory, forked = taken_up(h, added, turned)
        if forked is not None:
            outputs, entering, last, table = forked_steps(forms, operands, memory, forked, held, documents,
                                                           segments)
            return outputs, table if leaves else last, (entering, table)
        prepared = jax.vmap(forms.prepare)(operands)

        def one(carried, chunk):
            leaving, kept = forms.step(carried, chunk)
            return leaving, (carried, kept)

        # Each chunk's state solved once, in sequence, what it kept read again by its outputs at once.
        last, (entering, kept) = jax.lax.scan(one, memory, prepared)
        return jax.vmap(forms.mapped)(prepared, entering, kept), last, entering

    def walking_one(forms, operands, h, segments=None):
        outputs, last, kept = entered(forms, operands, h, segments)
        return (outputs, last), None if recomputed else kept

    def replayed_one(forms, operands, h):
        # The walk token by token (`Forms.replay`), the derivative's arithmetic at every order.
        memory, forked = taken_up(h, added, turned)
        if forked is None:
            def one(h, chunk):
                outputs, h = forms.replay(chunk, h)
                return h, outputs

            h, outputs = jax.lax.scan(one, memory, operands)
            return outputs, h
        return forked_replay(forms.replay, operands, memory, forked, held, leaves=leaves)

    def adjoint_one(forms, operands, h, kept, d_outputs, d_final, segments=None):
        memory, forked = taken_up(h, added, turned)
        if kept is None:
            kept = entered(forms, operands, h, segments)[2]
        if forked is None:
            def one(d_h, chunk):
                chunk, h, d_out = chunk
                return forms.backward(chunk, h, d_h, d_out)

            d_h, d_operands = jax.lax.scan(one, d_final, (operands, kept, d_outputs), reverse=True)
            return d_operands, d_h
        entering, table = kept
        return forked_adjoint(forms, operands, memory, forked, entering, table, d_outputs, d_final)

    def each(function):
        # Over every row and head at once: the derivative's rule outside the batch, which a second order
        # transposes as one map.
        return jax.vmap(jax.vmap(functools.partial(function, _forms(form))))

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
