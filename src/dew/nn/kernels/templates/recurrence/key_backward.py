"""The fast backward of the gated delta rule under a decay a key dimension (Kimi delta attention's), fla_kda's
chunk_kda_bwd DAG through the algebra's per-key backward tile functions: each chunk's local part
(`_key_scores_back`, fla_kda's dAv), the memory's reverse walk under the per-key decay
(`mainloop_backward._reverse`, its gated queries and keys), the memory's and the WY representation's part
(`_key_memory_back`, fla_kda's wy_dqkg) and the chunk's pairs' part (`_key_pairs_back`, fla_kda's intra),
which XLA sums over a key head's value heads and cumulates over each chunk (`gradients`)."""

import dataclasses
import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels import recurrence_algebra as algebra, tables
from dew.nn.kernels.templates import mosaic, operands, resources, swizzling
from dew.nn.kernels.templates.operands import Issuer
from dew.nn.kernels.templates.recurrence import own_pairs
from dew.nn.kernels.templates.recurrence.mainloop import (
    FAST_PARTS,
    Call,
    Held,
    Operand,
    Walked,
    chunk_liveness,
    clamped_gradient,
    column_sums,
    column_sums_scratch,
    column_tile,
    f32,
    finished_form,
    fitting_block,
    fp32_operand,
    held_tile,
    key_block,
    key_blocks,
    launch_fits,
    launch_kernel,
    limb_blocks,
    limb_tiles,
    limb_views,
    lowered_once,
    masks,
    product_fragments,
    product_results,
    staging_tiles,
    stream_blocks,
    stream_tile,
    stream_views,
    whole_blocks,
)
from dew.nn.kernels.templates.recurrence.table import turn_load_scale
from dew.nn.kernels.templates.resources import largest_live_set


def _parted(call: Call) -> Operand:
    """The form a register operand of the pairs' gradients' products takes: fp32 in `FAST_PARTS` bf16 parts
    (a transposed fp32 operand is no warpgroup MMA's, and 16 bits of each, past the TF32 fla_kda's intra
    takes them in)."""
    return Operand(call.rows, FAST_PARTS, jnp.dtype(jnp.float32), stacked=call.family.copies_in_pieces)


def _value_blocks(form: Operand, ref, row, column, call: Call, smem,
                  vb: int | None = None) -> Callable[[int, jax.Array], None]:
    """A store of a chunk's value tile `j` `[C, vb]` (`Call.value_block` where None) into `ref` in `form` at
    `row`, its columns from `column` on (`algebra.key_scores_back`'s and `key_values_back`'s `emit`)."""
    vb = call.value_block if vb is None else vb

    def stored(j, value):
        form.store(ref, value, row, call.chunk, column + j * vb, vb, family=call.family, smem=smem)

    return stored


@lowered_once
def _key_scores_back(scores, do, corrected, taken, call: Call):
    """`(dAqk [R, HV * C] fp32, dv [R, HV * Dv])`: each chunk and value head's scores' gradient and the
    corrected values' gradient from the chunk's own output (`algebra.key_scores_back`, fla_kda's dAv), the
    latter in `_value_grads`' form, from the intra launch's scores (`call.held`), a program a chunk and value
    head (persistent)."""
    chunk = call.chunk
    from dew.nn.kernels.templates.recurrence.mainloop_backward import _value_grads

    value_width, family = call.value_width, call.family
    held, given = dataclasses.replace(call.held, rows=call.rows), call.given
    grads, square = _value_grads(call), fp32_operand(call)
    vb = call.value_block
    blocks = value_width // vb

    def program(at, s_ref, do_ref, v_ref, taken_ref, ds_ref, dv_ref, *, streams, staging, landing):
        del staging
        n, h = at["chunks"], at["heads"]
        row = n * chunk
        views = stream_views(scores=held.views(s_ref, row, chunk, h * chunk, chunk),
                             out=given.views(do_ref, row, chunk, h * value_width, value_width),
                             corrected=held.views(v_ref, row, chunk, h * value_width, value_width))

        def step(index, slots, carry, accumulators):
            del index

            stored = _value_blocks(grads, dv_ref, row, h * value_width, call, landing["row"])
            d_scores = algebra.key_scores_back(
                stream_tile(slots, "scores", held),
                functools.partial(column_tile, call, slots, "out", given, width=vb),
                functools.partial(column_tile, call, slots, "corrected", held, width=vb), blocks,
                Issuer(call), emit=stored)
            square.store(ds_ref, d_scores, row, chunk, h * chunk, chunk, family=family,
                         smem=landing["square"])
            return carry, accumulators

        return mosaic.Walk(views, step)

    tiles = stream_blocks(scores=((chunk, chunk), held), out=((chunk, value_width), given),
                          corrected=((chunk, value_width), held))
    # The scores' gradient summed over the value blocks, then held beside each block's local product.
    # The local products' results beside the scores' sum: three `[C, C]` warpgroup accumulators live at once
    # (jsf-three-back: 90 registers against an H100's need of 112), a tensor memory read's beside them, and
    # mma.sync's two (one stated, an A100 claimed 3 programs at 152 registers, whose cap spilled, jsf-owncap).
    accumulators = {"fragments": 2, "registers": 2, "tensor": 3}[product_results(call)]
    # The output's gradient against the corrected values read transposed ('values_ds'); then the scores
    # (read transposed) against it ('local_dv', `algebra.key_scores_back`).
    held_tiles = Held(carried=[f32(chunk, chunk)], phases=(
        masks(chunk, chunk)
        + product_fragments(call, (given, chunk, vb), (held, vb, chunk), rhs_transposed=True),
        [f32(chunk, vb)] * accumulators + held_tile(grads, chunk, vb)
        + product_fragments(call, (held, chunk, chunk), (given, chunk, vb))))
    return launch_kernel(program, call, rows=1,
                         out_type=(square.shape(call.heads * chunk), grads.shape(call.heads * value_width)),
                         grid=(call.chunks, call.heads), grid_names=("chunks", "heads"), blocks=tiles,
                         stages=1,
                         live=chunk_liveness(3), steps=1, model=4 * chunk * chunk * value_width,
                         held=held_tiles,
                         landing={"square": square.landing(chunk, chunk),
                                  "row": grads.landing(chunk, vb)},
                         persistent=True)(scores, do, corrected, taken)


@lowered_once
def _key_memory_back(q, k, prefix, do, corrected, dv, memory, dh, a, beta, taken, call: Call, *,
                     scale: float, reads=None, turn_loads=None):
    """`(dq, dk, dg [R, HV * Dk], dA [R, HV * C], dbeta [HV, R])` fp32: each chunk and value head's gradients
    from the memory and the weights' part of the WY representation (`algebra.key_memory_block` a key block a
    step, its system's and write gates' terms carried across them and stored on the last; fla_kda's
    wy_dqkg's), the system's gradient before the values' part and the inverse (`_key_values_back`'s), the
    queries' and keys' each value head's, which `gradients` sums over its key head's. `memory` and `dh` the
    memories each chunk enters and the gradient of the one it leaves (`call.memories`), `dv` the corrected
    values' whole gradient (`_reverse`'s), `a` the inverse less its unit diagonal (`intra._intra`'s).

    A step a key block and a value row's columns (`_key_memory_tiles`): a row whole where it fits, else
    walked a few value blocks a step, the key block's three memory sums carried across its steps, each
    step's taken onto them (`algebra.key_memory_sums`, `_carried_summed`), its last step's
    `algebra.key_memory_block` reading them. Under an erase along reads of their own (`reads` `[R, H * Dk]`,
    `recurrence.Hooks.erase` 'read'), `(dq, dk, dr, dg, dA, dbeta)`: the weights' terms the reads'
    (`algebra.key_memory_block`'s `read`), their key block streamed beside the keys'."""
    chunk = call.chunk
    reading = reads is not None
    from dew.nn.kernels.templates.recurrence.mainloop_backward import _value_grads

    width, value_width, family = call.width, call.value_width, call.family
    held, memories, given = dataclasses.replace(call.held, rows=call.rows), call.memories, call.given
    grads, square = _value_grads(call), fp32_operand(call)
    keys, values = _key_memory_tiles(call, reads=reading)
    key_steps, value_steps = width // keys, value_width // values
    steps, blocks, walked = key_steps * value_steps, values // call.value_block, value_steps > 1
    staging, landing = _key_memory_staged(call, keys)

    def sums_carried() -> list:
        """The key block's memory sums a walk of its value blocks carries, zero (none where a step takes a
        row whole), laid out as their products leave them (`Family.as_tile`)."""
        return [family.as_tile(family.zeros((chunk, keys))) for _ in range(3)] if walked else []

    def program(at, q_ref, k_ref, *refs, streams, staging, landing):
        reads_ref, refs = (refs[0], refs[1:]) if reading else (None, refs)
        prefix_refs, refs = refs[:len(prefix)], refs[len(prefix):]
        (do_ref, v_new_ref, dv_ref, h_ref, dh_ref, a_ref, beta_ref, _taken_ref, *refs) = refs
        loads_ref, refs = (refs[0], refs[1:]) if turn_loads is not None else (None, refs)
        dq_ref, dk_ref, *rest = refs
        dr_ref, rest = (rest[0], rest[1:]) if reading else (None, rest)
        dg_ref, rest = (rest[0], rest[1:]) if call.decayed else (None, rest)
        da_ref, db_ref = rest
        weights, scratch = staging
        n, h = at["chunks"], at["heads"]
        row, span, last = n * chunk, pl.ds(n * chunk, chunk), n * chunk + chunk - 1
        load_scale = turn_load_scale(loads_ref, n)
        views = _key_memory_views(call, n, h, value_steps, (q_ref, k_ref, reads_ref), prefix_refs,
                                  (do_ref, v_new_ref, dv_ref, a_ref, h_ref, dh_ref))
        issue = Issuer(call, {"weights_merge": list(weights)})
        def sums(slots, carried) -> tuple:
            """The step's value blocks' memory sums (`algebra.key_memory_sums`), onto the `carried` ones
            (`_carried_summed`)."""
            column = functools.partial(column_tile, call, slots, width=call.value_block)
            loads = {name: functools.partial(column, name, operand) for name, operand in (
                ("out", given), ("corrected", held), ("value_grads", grads), ("entered", memories),
                ("leaving", memories))}
            return algebra.key_memory_sums(loads["out"], loads["corrected"], loads["value_grads"],
                                           loads["entered"], loads["leaving"], blocks,
                                           tuple(_carried_summed(call, issue, each) for each in carried))

        def finished(index, slots, carry, accumulators):
            """A key block's last step: its sums read, its gradients stored, its system's and write gates'
            terms added to the carried ones."""
            d_system, d_betas, *carried = carry
            c = index // value_steps
            betas = family.rows_of(beta_ref.at[h, span])
            at = pl.ds(h * width + c * keys, keys)
            last_prefix = tuple(family.columns_of(ref.at[last, at]) for ref in prefix_refs)

            def stored(kind, grad):
                ref = {"dq": dq_ref, "dk": dk_ref, "dr": dr_ref, "dg": dg_ref}[kind]
                square.store(ref, grad, row, chunk, h * width + c * keys, keys, family=family,
                             smem=landing["block"])

            d_system, beta_terms = algebra.key_memory_block(
                stream_tile(slots, "queries", given), stream_tile(slots, "keys", given),
                tuple(tile.value() for tile in limb_tiles(call, slots)), last_prefix,
                sums(slots, tuple(carried) if walked else (None,) * 3), stream_tile(slots, "lower", held),
                betas, d_system, scale, held.dtype, issue, emit=stored,
                columns=column_sums(call, scratch) if call.decayed else None,
                read=stream_tile(slots, "reads", given) if reading else None, memory_scale=load_scale,
                decayed=call.decayed)
            d_betas = d_betas + beta_terms
            # Store the inverse's gradient a key block's columns at a time (row 12890).
            @pl.when(index == steps - 1)
            def _():
                for start in range(0, chunk, keys):
                    square.store(da_ref, d_system[:, start:start + keys], row, chunk, h * chunk + start, keys,
                                 family=family, smem=landing["block"])
                db_ref.at[h, span][...] = d_betas

            return (d_system, d_betas, *sums_carried()), accumulators

        def summed(index, slots, carry, accumulators):
            """A key block's step before its last: its value blocks' sums onto the carried ones."""
            del index
            d_system, d_betas, *carried = carry
            return (d_system, d_betas, *(each() for each in sums(slots, tuple(carried)))), accumulators

        # A walked key block's steps before its last apart from its last, a segment each.
        segments = tuple(segment for c in range(key_steps) for segment in (
            (summed, c * value_steps, (c + 1) * value_steps - 1),
            (finished, (c + 1) * value_steps - 1, (c + 1) * value_steps))) if walked else ()
        # The carries laid out as their sums are: splats, Mosaic GPU's layout inference ran out of its
        # search's fuel (kda-lower4-sm90 at 739b21575).
        return mosaic.Walk(views, finished, steps=steps, segments=segments, carry=(
            family.as_tile(family.zeros((chunk, chunk))), family.as_row(family.zeros((chunk,))),
            *sums_carried()))

    fp32_rows = square.shape(call.heads * width)
    out_type = (*(fp32_rows,) * (2 + call.decayed + reading), square.shape(call.heads * chunk),
                jax.ShapeDtypeStruct((call.heads, call.rows), jnp.float32))
    products = 2 * 3 * chunk * width * value_width + 2 * 2 * chunk * chunk * width
    inputs = (q, k, *((reads,) if reading else ()), *prefix, do, corrected, dv, memory, dh, a, beta, taken)
    return launch_kernel(program, call, rows=0, out_type=out_type, grid=(call.chunks, call.heads),
                         grid_names=("chunks", "heads"),
                         blocks=_key_memory_streams(call, keys, values, reads=reading),
                         stages=(1, 2), live=chunk_liveness(len(inputs) - 1), steps=steps, model=products,
                         held=_key_memory_held(call, keys, values, reads=reading), staging=staging,
                         landing=landing)(*inputs, *(() if turn_loads is None else (turn_loads,)))


def _key_memory_views(call: Call, n, h, value_steps: int, keyed_refs: tuple, prefix_refs: tuple,
                      refs: tuple) -> dict:
    """`_key_memory_back`'s streams' views at chunk `n` and value head `h`, step `i` its key block
    `i // value_steps` and that block's value columns `i % value_steps`: the output's gradient, the corrected
    values and their gradient a value block, the inverse once, the queries, keys (and reads, where
    `keyed_refs` holds them) and prefix a key block, the memories entered and left a key and value block."""
    from dew.nn.kernels.templates.recurrence.mainloop_backward import _value_grads

    chunk, width, value_width, given = call.chunk, call.width, call.value_width, call.given
    held, memories = dataclasses.replace(call.held, rows=call.rows), call.memories
    (q_ref, k_ref, reads_ref), (do_ref, v_new_ref, dv_ref, a_ref, h_ref, dh_ref) = keyed_refs, refs
    row, keyed, memory_row = n * chunk, h // call.group * width, (n * call.heads + h) * width
    valued = (row, chunk, h * value_width, value_width)
    return {**stream_views(lambda i: (0, i % value_steps), out=given.views(do_ref, *valued),
                           corrected=held.views(v_new_ref, *valued),
                           value_grads=_value_grads(call).views(dv_ref, *valued)),
            **stream_views(lambda i: (0, 0), lower=held.views(a_ref, row, chunk, h * chunk, chunk)),
            **stream_views(lambda i: (0, i // value_steps),
                           queries=given.views(q_ref, row, chunk, keyed, width),
                           keys=given.views(k_ref, row, chunk, keyed, width),
                           **({} if reads_ref is None else {"reads": given.views(reads_ref, row, chunk, keyed,
                                                                                 width)}),
                           **limb_views(call, prefix_refs, row, chunk, h * width, width)),
            **stream_views(lambda i: (i // value_steps, i % value_steps),
                           entered=memories.views(h_ref, memory_row, width, 0, value_width),
                           leaving=memories.views(dh_ref, memory_row, width, 0, value_width))}


def _key_memory_tiles(call: Call, *, reads: bool = False) -> tuple[int, int]:
    """`_key_memory_back`'s key block and the value columns a step takes: of the widths a whole number of
    value blocks dividing the values' (`whole_blocks`), widest first, and at each the key blocks
    (`mainloop.key_blocks`), widest first, the first whose launch fits the GPU (`mainloop.launch_fits`: its
    registers a thread's, its streams, staging and landing a block's shared memory); the narrowest key block
    at a whole row where none does, which the launch then refuses. A value row whole where it fits (Kimi
    Linear's 128 on a 99 KB part, sm86 and sm120); at 192 there, whole rows took 129024 bytes of its 101376,
    the output's, corrected values' and their gradient's `[C, Dv]` and the memories' `[keys, Dv]` one deep
    (row 12192, scratch jsf-v192). `reads` where the launch streams reads beside its keys."""
    pairs = [(keys, values) for values in whole_blocks(call.value_width, call.value_block)
             for keys in key_blocks(call)]
    return next((pair for pair in pairs if launch_fits(call, _key_memory_held(call, *pair, reads=reads),
                                                       _key_memory_staged(call, pair[0]),
                                                       _key_memory_streams(call, *pair, reads=reads))),
                (key_blocks(call)[-1], call.value_width))


def _key_memory_streams(call: Call, keys: int, values: int, *, reads: bool = False) -> dict:
    """`_key_memory_back`'s streams' blocks at key block `keys` and `values` columns a step (`stream_blocks`):
    the output's gradient, the corrected values and their gradient `[C, values]`, the inverse `[C, C]`, the
    key block's queries, keys (and `reads`, where the call erases along them) and prefix `[C, keys]` and its
    memories `[keys, values]`."""
    from dew.nn.kernels.templates.recurrence.mainloop_backward import _value_grads

    chunk, given, memories = call.chunk, call.given, call.memories
    held = dataclasses.replace(call.held, rows=call.rows)
    return stream_blocks(out=((chunk, values), given), corrected=((chunk, values), held),
                         value_grads=((chunk, values), _value_grads(call)), lower=((chunk, chunk), held),
                         queries=((chunk, keys), given), keys=((chunk, keys), given),
                         **({"reads": ((chunk, keys), given)} if reads else {}),
                         **limb_blocks(call, chunk, keys),
                         entered=((keys, values), memories), leaving=((keys, values), memories))


def _key_memory_staged(call: Call, keys: int) -> tuple:
    """`_key_memory_back`'s staging tiles and landings at key block `keys`: the weights' merge's two sets of
    a key block's, the column sums' scratch where they take the consumer's own
    (`mainloop.column_sums_scratch`); a key block's landing and the system's square."""
    held = dataclasses.replace(call.held, rows=call.rows)
    staging = ([staging_tiles(held, (call.chunk, keys))[0] for _ in range(2)],
               column_sums_scratch(call) if call.decayed else ())
    return staging, _landings(call, keys)


@lowered_once
def _key_values_back(dv, v, a, beta, d_system, taken, call: Call):
    """`(dv [R, HV * Dv], dA [R, HV * C], dbeta [HV, R])`: each chunk and value head's values' part of the
    WY representation's gradient and its system's through the inverse (`algebra.key_values_back`,
    `algebra.key_system_back`; fla_kda's wy_dqkg's last), from the corrected values' whole gradient `dv`
    (`_reverse`'s), the inverse less its unit diagonal `a` and the weights' part of the system's gradient
    `d_system` (`_key_memory_back`'s), a program a chunk and value head (persistent); `dv`, the values'
    gradient whole, in `finished_form`'s form, the rest fp32. Apart from the memory launch's walk: its last
    step's, beside the walk's carries, spilled 516 of its 720 bytes a thread on an H100 (kda-ablate at
    7d5cd5447). Persistent where its products read their operands from shared memory (warpgroup MMA's,
    tcgen05's), not where they read registers (`Family.operands_in_registers`, mma.sync's): there the
    persistent loop's registers held it at 255 on an A100 and spilled 80 bytes a thread on an sm86 and 32 on
    an sm89, where a program a chunk compiled at 226 spilling none (scratch jsf-kvvar at d435bdd71), as the
    doubling solve's (`mainloop.solve_persistent`, row 9637).

    A step a value row's columns (`_key_values_walked`): the row whole where it fits, else walked a few value
    blocks a step, the system's and the write gates' sums carried across the steps (`_carried_summed`), the
    last step finishing them, a segment of its own (as `_key_memory_back`'s walk), persistent as a whole
    row's is (a persistent tile's plan its segments and carry, `mosaic.Walk.persisted`)."""
    chunk = call.chunk
    from dew.nn.kernels.templates.recurrence.mainloop_backward import _value_grads

    value_width, family = call.value_width, call.family
    held, given, grads, square = dataclasses.replace(call.held, rows=call.rows), call.given, _value_grads(
        call), fp32_operand(call)
    vb = _key_values_block(call)
    values = _key_values_walked(call, vb)
    steps, blocks = value_width // values, values // vb
    walked = steps > 1
    # The values' gradient whole, stored once, nothing added to it after.
    values_out = finished_form(call, once=True)

    def program(at, dv_ref, v_ref, a_ref, beta_ref, system_ref, taken_ref, dv_out_ref, da_ref, db_ref, *,
                streams, staging, landing):
        merged, system = staging
        n, h = at["chunks"], at["heads"]
        row, span = n * chunk, pl.ds(n * chunk, chunk)
        views = {**stream_views(lambda i: (0, i),
                                value_grads=grads.views(dv_ref, row, chunk, h * value_width, value_width),
                                values=given.views(v_ref, row, chunk, h * value_width, value_width)),
                 **stream_views(lambda i: (0, 0), lower=held.views(a_ref, row, chunk, h * chunk, chunk),
                                system=square.views(system_ref, row, chunk, h * chunk, chunk))}

        def step(index, slots, carry, accumulators, *, last: bool = True):
            column = functools.partial(column_tile, call, slots, width=vb)
            lower = stream_tile(slots, "lower", held)
            issue = Issuer(call, {"values_merge": merged, "system_merge": system})

            first = h * value_width + (index * values if walked else 0)
            stored = _value_blocks(values_out, dv_out_ref, row, first, call, landing["values"], vb)
            summed_before, d_betas = carry if walked else (None, None)
            summed, d_betas = algebra.key_values_back(
                functools.partial(column, "value_grads", grads), functools.partial(column, "values", given),
                blocks, lower, family.rows_of(beta_ref.at[h, span]), held.dtype, issue,
                _carried_summed(call, issue, summed_before), emit=stored, d_betas=d_betas)
            if not last:
                return (summed, d_betas), accumulators
            d_system = stream_tile(slots, "system", square).value() + summed
            square.store(da_ref, algebra.key_system_back(d_system, lower, held.dtype, issue), row, chunk,
                         h * chunk, chunk, family=family, smem=landing["square"])
            db_ref.at[h, span][...] = d_betas
            return carry, accumulators

        if not walked:
            return mosaic.Walk(views, step)
        # The sums carried laid out as their products leave them (`Family.as_tile`, as `_key_memory_back`'s).
        return mosaic.Walk(views, step, steps=steps, segments=(
            (functools.partial(step, last=False), 0, steps - 1), (step, steps - 1, steps)), carry=(
            family.as_tile(family.zeros((chunk, chunk))), family.as_row(family.zeros((chunk,)))))

    out_type = (values_out.shape(call.heads * value_width), square.shape(call.heads * chunk),
                jax.ShapeDtypeStruct((call.heads, call.rows), jnp.float32))
    # The values' two products a value block, then the system's two: the model's.
    model = 2 * 2 * chunk * chunk * value_width + 2 * 2 * chunk ** 3
    staging, landing = _key_values_staged(call, vb)
    return launch_kernel(program, call, rows=1, out_type=out_type, grid=(call.chunks, call.heads),
                         grid_names=("chunks", "heads"), blocks=_key_values_streams(call, values), stages=1,
                         live=chunk_liveness(5), steps=steps, model=model,
                         held=_key_values_held(call, vb, walked=walked), staging=staging, landing=landing,
                         persistent=not family.operands_in_registers)(
        dv, v, a, beta, d_system, taken)


def _carried_summed(call: Call, issue: Issuer, carried) -> Callable[..., jax.Array]:
    """A walk's sum onto `carried`, the sum its earlier steps left (None: a step's own, `Issuer.summed`'s):
    its products issued into it in place where the family's accumulators are values it carries (mma.sync's,
    `mainloop.product_results` 'fragments'), else into a fresh accumulator added onto it (a warpgroup's or
    tensor memory's accumulator is no value a loop carries)."""
    if carried is None:
        return issue.summed
    if product_results(call) == "fragments":
        return functools.partial(issue.summed, into=carried)
    return lambda products, **given: carried + issue.summed(products, **given)


def _key_values_block(call: Call) -> int:
    """`_key_values_back`'s value block: the widest whole number of 16 columns dividing `Call.value_block`
    whose register model fits a consumer thread's (`mainloop.fitting_block`): an RTX PRO 6000's fed
    mma.sync, 20 registers a thread held past mma.sync's 40 (`bundles.MmaFed.HELD_ON`), took Kimi Linear's
    at 64 to 260 of its 255 and refused its fast backward (row 10153, scratch jsf-sm120diag)."""
    return fitting_block(call, functools.partial(_key_values_held, call),
                         functools.partial(_key_values_staged, call), call.value_block, 16)


def _key_values_walked(call: Call, vb: int) -> int:
    """`_key_values_back`'s value columns a step at value block `vb`: of the widths a whole number of value
    blocks dividing the values' (`whole_blocks`), widest first, the first whose launch fits the GPU
    (`mainloop.launch_fits`); the row whole where none does (a walk fits no better), which the launch then
    refuses. A value row whole
    where it fits; at 192 on a 99 KB part, whole rows took 116736 bytes of its 101376, the corrected values'
    gradient and the values `[C, Dv]` one deep beside the inverse and the system's square (row 12192)."""
    widths = whole_blocks(call.value_width, vb)
    return next((values for values in widths
                 if launch_fits(call, _key_values_held(call, vb, walked=values < call.value_width),
                                _key_values_staged(call, vb), _key_values_streams(call, values))), widths[0])


def _key_values_streams(call: Call, values: int) -> dict:
    """`_key_values_back`'s streams' blocks at `values` columns a step (`stream_blocks`): the corrected
    values' gradient and the values `[C, values]`, the inverse and the system's gradient `[C, C]`."""
    from dew.nn.kernels.templates.recurrence.mainloop_backward import _value_grads

    chunk, held = call.chunk, dataclasses.replace(call.held, rows=call.rows)
    return stream_blocks(value_grads=((chunk, values), _value_grads(call)),
                         values=((chunk, values), call.given), lower=((chunk, chunk), held),
                         system=((chunk, chunk), fp32_operand(call)))


def _key_values_staged(call: Call, vb: int) -> tuple:
    """`_key_values_back`'s staging at value block `vb` (a value block's and the square's operand tiles) and
    its landings (the values' gradient's a value block wide, the system's)."""
    chunk, held = call.chunk, dataclasses.replace(call.held, rows=call.rows)
    staging = (staging_tiles(held, (chunk, vb))[0], staging_tiles(held, (chunk, chunk))[0])
    landing = {"values": finished_form(call, once=True).landing(chunk, vb),
               "square": fp32_operand(call).landing(chunk, chunk)}
    return staging, landing


def _key_values_held(call: Call, vb: int, *, walked: bool = False) -> Held:
    """`_key_values_back`'s consumer thread at value block `vb`: the system's gradient summed over the value
    blocks beside a value block's values, their gradient and the gated values' (`algebra.key_values_back`);
    then the system's gradient and its two products through the inverse, their mask and a product's narrow
    operand (`algebra.key_system_back`). Where its steps are `walked` a few value blocks at a time, the
    system's sum and the write gates' carried across them beside each step's own."""
    chunk = call.chunk
    held = dataclasses.replace(call.held, rows=call.rows)
    carried = [f32(chunk, chunk), f32(chunk, 1)] if walked else []
    # A walk's step's products into its carried sum where the family carries its accumulators as values
    # (`_carried_summed`), else into a fresh one beside it.
    squares = 1 if walked and product_results(call) == "fragments" else 0
    # In turn: the inverse (read transposed) against a value block's gradient, that gradient against the
    # gated values read transposed ('values_merge'); then the system's gradient against the inverse read
    # transposed, the inverse (read transposed) against their product ('system_merge').
    return Held(carried=carried, phases=(
        [f32(chunk, chunk)] * (2 - squares) + [f32(chunk, vb)] * 3
        + largest_live_set(
            product_fragments(call, (held, chunk, chunk), (held, chunk, vb)),
            product_fragments(call, (held, chunk, vb), (held, vb, chunk), rhs_transposed=True,
                              rhs_staged=True)),
        [f32(chunk, chunk)] * (3 - (1 if walked else 0)) + masks(chunk, chunk)
        + largest_live_set(
            product_fragments(call, (held, chunk, chunk), (held, chunk, chunk), rhs_transposed=True,
                              lhs_staged=True),
            product_fragments(call, (held, chunk, chunk), (held, chunk, chunk), rhs_staged=True))))


def _key_memory_held(call: Call, keys: int, values: int, *, reads: bool = False) -> Held:
    """`_key_memory_back`'s consumer thread at key block `keys` and `values` columns a step: the system's
    gradient and the write gates' carried, and a key block's three memory products' sums where a step takes
    part of a value row (carried across the block's steps), else held beside a value block's fragments; then
    the key block's decays, gated keys and their WY gradient beside the log decay's terms gathered so far,
    the system's product (`algebra.key_memory_block`'s 'weights_merge') and its operands' fragments."""
    chunk = call.chunk
    held, given, memories = dataclasses.replace(call.held, rows=call.rows), call.given, call.memories
    # The three sums, held at most beside four more `[C, keys]` tiles where the last's terms are formed;
    # carried across a key block's steps where they walk its value row, each step's fresh sum beside them
    # where the family carries no accumulator as a value (`_carried_summed`).
    sums = [f32(chunk, keys)] * 3
    walked = values < call.value_width
    apart = [] if walked else sums
    fresh = [f32(chunk, keys)] if walked and product_results(call) != "fragments" else []
    # The system's update a second square around the merge where warpgroup accumulators hold it
    # (jsf-three-back: 208 registers against an H100's need of 240).
    merged = 2 if product_results(call) == "registers" else 1
    from dew.nn.kernels.templates.recurrence.mainloop_backward import _value_grads

    vb = call.value_block
    # In turn: the output's gradient, the corrected values and their gradient against the memories entered
    # and leaving, read transposed ('memory_dq', 'memory_dk', 'memory_dw'); then the inverse (read
    # transposed) against the weights' gradient, that against the gated keys read transposed
    # ('weights_merge', `algebra.key_memory_block`).
    memory = largest_live_set(
        *(product_fragments(call, (operand, chunk, vb), (memories, vb, keys), rhs_transposed=True)
          for operand in (given, held, _value_grads(call))))
    merging = largest_live_set(
        product_fragments(call, (held, chunk, chunk), (held, chunk, keys)),
        product_fragments(call, (held, chunk, keys), (held, keys, chunk), rhs_transposed=True))
    # Under `reads`, the reads read beside the queries and keys, and in fp32 beside them where the weights'
    # terms are formed.
    return Held(carried=[f32(chunk, chunk), f32(chunk, 1)] + (sums if walked else []), phases=(
        apart + fresh + memory,
        [f32(chunk, keys)] * (4 + reads) + apart + fresh + held_tile(held, chunk, keys) * (2 + reads)
        + [f32(chunk, chunk)] * merged + merging))


def _landings(call: Call, keys: int) -> dict:
    """A launch's landing tile for its fp32 stores, a key block's `[C, keys]`: the key block's gradients' and,
    a key block's columns at a time, the inverse's (`_key_memory_back`)."""
    return {"block": fp32_operand(call).landing(call.chunk, keys)}


@lowered_once
def _key_pairs_back(q, k, prefix, beta, d_scores, d_system, taken, call: Call, *, scale: float, reads=None):
    """`(dq, dk, dg [R, HV * Dk], dbeta [HV, R])` fp32: each chunk and value head's gradients through its
    pairs, the scores' `scale (q . k) exp2(g_q - g_k)` and the keys' system's `beta (k . k) exp2(..)`
    (`algebra.key_decayed_pairs_back` a key block a step, the write gates' terms carried; fla_kda's intra),
    given their gradients `d_scores` (`_key_scores_back`'s) and `d_system` (`_key_memory_back`'s), read and
    staged once a program in `_parted`'s form (`pairs_gradients`). The queries' and keys' the sub-chunks' own
    pairs' launch finishes (`own_pairs.key_pairs_own`). Under an erase along reads of their own (`reads`
    `[R, H * Dk]`), `(dq, dk, dr, dg, dbeta)`: the system's rows the reads (`intra.intra_rows`), their
    gradient `dr`, the keys' their columns' (`own_pairs.pairs_back_stored`'s `read`)."""
    chunk, width, family = call.chunk, call.width, call.family
    given, square, reading = call.given, fp32_operand(call), reads is not None
    keys = key_block(call, functools.partial(_key_pairs_held, call, reads=reading),
                     functools.partial(_key_pairs_staged, call))
    steps = width // keys
    def program(at, q_ref, k_ref, *refs, streams, staging, landing):
        reads_ref, refs = (refs[0], refs[1:]) if reading else (None, refs)
        prefix_refs, refs = refs[:len(prefix)], refs[len(prefix):]
        beta_ref, ds_ref, da_ref, _taken_ref, dq_ref, dk_ref, *grads, db_ref = refs
        dr_ref, grads = (grads[0], grads[1:]) if reading else (None, grads)
        dg_ref = grads[0] if call.decayed else None
        keyed, squares, gated_rows, referenced = staging
        n, h = at["chunks"], at["heads"]
        row, span = n * chunk, pl.ds(n * chunk, chunk)
        views = own_pairs.pairs_back_views(call, row, h, q_ref, k_ref, prefix_refs, reads_ref=reads_ref)

        def pairs_gradients():
            """Each pairs' gradient, the same every key block, read once from the program's chunk and staged
            once in its parts, the scores' scaled as their pairs were: streamed and staged every key block,
            two `[C, C]` fp32 tiles took two of the ring's slots and their split into parts each step."""
            d_pairs = []
            with family.staged_together():
                for (ref, scaled), buffers in zip(((ds_ref, scale), (da_ref, 1.0)), squares, strict=True):
                    (view,) = square.views(ref, row, chunk, h * chunk, chunk)
                    d_pairs.append(operands.staged(call, family.tile_of(view) * scaled, buffers))
            return d_pairs

        def step(index, slots, d_betas, accumulators, loaded):
            # Every slot acquired in the step's own trace: the rolled sub-chunks read them.
            slots.acquire_all()
            betas = family.rows_of(beta_ref.at[h, span])
            at = pl.ds(h * width + index * keys, keys)
            # The sub-chunks' first tokens' prefix read once a step into a plain tile, a row each a limb, as
            # the intra launch reads its own (`intra._intra`).
            for limb, ref in enumerate(prefix_refs):
                for sub in range(chunk // algebra.SUB):
                    referenced[limb, sub, :] = family.columns_of(ref.at[row + sub * algebra.SUB, at])

            def reference(sub, c):
                del c
                return tuple(family.columns_of(referenced.at[limb, sub]) for limb in range(len(prefix_refs)))

            # Each pairs' gradient's parts, staged once (`pairs_gradients`), read by every product as they are
            # and transposed.
            d_pairs = loaded

            # The queries and keys read from their slots where each is taken, so neither tile lives across
            # the sub-chunks' turns.
            def read(name, c):
                return stream_tile(slots, name, given).value().astype(jnp.float32)

            # The system's rows the reads where the call erases along them, else the keys.
            query, key, rows = (functools.partial(read, name) for name in (
                "queries", "keys", "reads" if reading else "keys"))

            def gated(c):
                return tuple(tile.value() for tile in limb_tiles(call, slots))

            staged_rows = iter(gated_rows)

            def staged(value):
                """A pairs' rows gated down staged once a key block in `_parted`'s form, its own set, its
                parts published once (`Family.staged_together`)."""
                with family.staged_together():
                    return operands.staged(call, value.astype(jnp.float32), next(staged_rows))

            def raised(value):
                """A sub-chunk's keys gated up staged in `_parted`'s form, every pairs' product reads, its
                parts published once."""
                with family.staged_together():
                    return operands.staged(call, value.astype(jnp.float32), keyed)

            found = {}
            algebra.key_decayed_pairs_back(
                d_pairs, [query, lambda c: algebra.write_gated(rows(c), betas)], key, 1,
                gated, reference, Issuer(call).summed_together, staged, raised, chunk=chunk,
                emit=lambda kind, p, c, grad: found.__setitem__((kind, p), grad))
            d_query, d_keyed, d_key = found["rows", 0], found["rows", 1], found["keys", 0]
            refs = (dq_ref, dk_ref, *((dg_ref,) if call.decayed else ()), *((dr_ref,) if reading else ()))
            d_betas = d_betas + own_pairs.pairs_back_stored(
                call, refs, (row, h * width + index * keys), keys, (landing["block"],) * len(refs),
                (query(0), key(0), betas), (d_query, d_keyed, d_key),
                added=((),) * len(refs), finished=(None,) * len(refs),
                read=rows(0) if reading else None, decayed=call.decayed)

            @pl.when(index == steps - 1)
            def _():
                db_ref.at[h, span][...] = d_betas

            return d_betas, accumulators

        return mosaic.Walk(views, step, steps=steps, prologue=pairs_gradients,
                           carry=family.as_row(family.zeros((chunk,))))

    tiles = stream_blocks(queries=((chunk, keys), given), keys=((chunk, keys), given),
                          **({"reads": ((chunk, keys), given)} if reading else {}),
                          **limb_blocks(call, chunk, keys))
    staging, landing = _key_pairs_staged(call, keys)
    fp32_rows = square.shape(call.heads * width)
    out_type = (*(fp32_rows,) * (2 + call.decayed + reading),
                jax.ShapeDtypeStruct((call.heads, call.rows), jnp.float32))
    products = 2 * 2 * 2 * chunk * chunk * keys * (chunk // algebra.SUB) * steps
    inputs = (q, k, *((reads,) if reading else ()), *prefix, beta, d_scores, d_system, taken)
    return launch_kernel(program, call, rows=0, out_type=out_type, grid=(call.chunks, call.heads),
                         grid_names=("chunks", "heads"), blocks=tiles, stages=(1, 2),
                         live=chunk_liveness(len(inputs) - 1), steps=steps, model=products,
                         held=_key_pairs_held(call, keys, reads=reading), staging=staging, landing=landing,
                         # A sub-chunk's products issued together, an accumulator each: each pairs' rows' and
                         # the keys' (`algebra.key_decayed_pairs_back`).
                         together=(keys,) * 3)(*inputs)


def _key_pairs_staged(call: Call, keys: int) -> tuple:
    """`_key_pairs_back`'s staging tiles and landings at key block `keys`: a key block's set (a sub-chunk's
    keys gated up), two of a chunk's square (the pairs' gradients, staged once before the walk) and two of a
    key block's (the pairs' rows gated down, staged once a key block) in `_parted`'s form, and the sub-chunks'
    references' plain tile; a key block's landing."""
    chunk = call.chunk
    parted = _parted(call)
    # The squares' and gated rows' sub-chunk products contract `algebra.SUB` rows, which tcgen05 issues in
    # whole swizzles: their swizzle fits that depth, where inference's 128 bytes refused the launch on an
    # sm100 ('K must be a multiple of 64, got: 16', jsf-gate100g).
    transforms = swizzling.swizzle_transforms(parted.stored,
                                              swizzling.swizzle_for(parted.stored, algebra.SUB))

    def sub_parts(columns):
        return tuple(plgpu.SMEM((chunk, columns), parted.stored, transforms=transforms)
                     for _ in range(parted.parts))

    staging = (staging_tiles(parted, (chunk, keys))[0],
               [sub_parts(chunk) for _ in range(2)],
               [sub_parts(keys) for _ in range(2)],
               plgpu.SMEM((call.prefix_limbs, chunk // algebra.SUB, keys), jnp.float32))
    return staging, {"block": fp32_operand(call).landing(chunk, keys)}


def _key_pairs_held(call: Call, keys: int, *, reads: bool = False) -> Held:
    """`_key_pairs_back`'s consumer thread at key block `keys`: the write gates' terms carried; across the
    rolled sub-chunks (`algebra.key_decayed_pairs_back`) a key block's prefix, its rows' decays to
    their common points, the rows' and keys' gradients carried and the rows' indices; in a sub-chunk's turn
    its keys read from their slot, their gate up, the keys raised, a product's sum and the operand its product
    forms, its parts (`product.formed`) and their remainder, their mask, beside a product's fragments. Before
    the walk, each pairs' gradient read whole and split into its parts and their remainder in turn."""
    chunk = call.chunk
    parted = _parted(call)
    # As an sm100's lowered peak counts it (row 5298, jsf-sm100-backward): eight tiles a block, their masks,
    # the rows' parts, and a product's fragments with mma.sync's right operand loaded ahead.
    # In turn: a pair's gradient against the keys raised; a sub-chunk's (read transposed) against its gated
    # rows (`algebra.key_decayed_pairs_back`); with the first's right operand loaded ahead.
    ahead = resources.operand_fragments(call.family, chunk, chunk, keys,
                                        resources.OperandRead(parted.stored, parts=0),
                                        resources.OperandRead.of(parted))
    return Held(carried=[f32(chunk, 1)], phases=(
        [f32(chunk, chunk)] * 2 + held_tile(parted, chunk, chunk),
        [f32(chunk, keys)] * (8 + reads) + masks(chunk, keys) * 2 + held_tile(parted, chunk, keys)
        + largest_live_set(
            product_fragments(call, (parted, chunk, chunk), (parted, chunk, keys)),
            product_fragments(call, (parted, chunk, algebra.SUB), (parted, algebra.SUB, keys)))
        + ahead,))


class KeyKept(NamedTuple):
    """Each launch of a decay a key dimension's backward's outputs as it stores them (`gradients`), nothing
    computed again for them: what check 2's witness holds each launch to (tests/recurrence_witness.py)."""

    run: object
    """The prepared call (`chunk_forward.prepared`): its laid operands, intra scores, inverse, gated keys,
    corrected values and stored memories."""
    d_scores: jax.Array
    local: jax.Array
    """`_key_scores_back`'s scores' gradient and corrected values' gradient from each chunk's own output."""
    dh: jax.Array
    dv: jax.Array
    dh0: jax.Array
    decayed: jax.Array | None
    """`_reverse`'s gradient of the memory each chunk leaves, corrected values' and initial memory's
    gradients, and its memory decay's terms (None where no gradient reaches the decay)."""
    dq_memory: jax.Array
    dk_memory: jax.Array
    dg_memory: jax.Array | None
    d_weights: jax.Array
    dbeta_memory: jax.Array
    """`_key_memory_back`'s queries', keys' and log decay's gradients, the weights' and beta's."""
    values: jax.Array
    d_system: jax.Array
    dbeta_values: jax.Array
    """`_key_values_back`'s values' gradient, the system's and beta's."""
    dq_pairs: jax.Array
    dk_pairs: jax.Array
    dg_pairs: jax.Array | None
    dbeta_pairs: jax.Array
    """`own_pairs.key_pairs_own`'s queries' and keys' gradients (finished, the factored pairs' and the
    memory's added), its log decay's (finished: every launch's terms summed back over each chunk, each
    sequence's first token's not yet taken from its memory, `_first_decays`), and its and
    `_key_pairs_back`'s beta's gradients through the pairs, summed."""


def _first_decays(dg, run, dh0, taken=None, clamp=None):
    """`dg` `[R, HV * Dk]` with each sequence's first token's taken from the memory its decay scales
    (`algebra.first_decays`, as fla_kda's port takes it): `<h0, dh0>` for a sequence that takes its memory
    (begins its row), at its first chunk's first row. A forked call's documents each take theirs up at a
    chunk's first token (`table.Table.loads`): `<h, taken>` there, the memory the chunk took up in fp32
    (`_taken_memories`, as the walk took it, not its 16-bit copy the states launch stored) and its gradient
    (`taken`, the reverse walk's). A clamped call's `clamp`, its log decays laid, takes its clamp's
    derivative on those tokens too (`mainloop.clamped_gradient`), as the launch that finished `dg` did."""
    call = run.call
    walked = tables.unpacked(Walked, lambda i: run.sequences[:, i])
    passed = None if clamp is None else clamped_gradient(clamp, jnp.ones_like(clamp)) != 0
    dg = algebra.first_decays(dg, run.h0, dh0, walked.first * call.chunk, walked.row, walked.takes == 1,
                              walked.chunks > 0, passed)
    if taken is None:
        return dg
    chunks = jnp.arange(call.chunks)
    took = run.table.loads >= 0
    return algebra.first_decays(dg, _taken_memories(run), taken, chunks * call.chunk, chunks, took, took,
                                passed)


def _taken_memories(run) -> jax.Array:
    """The memory each chunk of a forked call took up `[chunks * HV * Dk, Dv]` fp32, as its walk formed it
    (`table.Taking`): its given or stored slot's (`table.Table.loads`; the forward's stored finals,
    `run.stored`), the slot it adds where it adds one (`table.Table.adds`), its entry write added; zero at a
    chunk that took none up."""
    call, table = run.call, run.table
    slots = call.heads * call.width

    def by_row(memories):
        memories = memories[table.pad:memories.shape[0] - table.pad]
        return memories.reshape(run.batch, -1, slots, memories.shape[-1])

    held = [] if run.stored is None else [by_row(run.stored)]
    given = by_row(table.given)
    # Slot zero a zero memory, then the given slots and the stored ones, one-based as `loads` counts them;
    # each chunk its own row's.
    slotted = jnp.concatenate([jnp.zeros_like(given[:, :1]), given, *held], axis=1)
    rows = jnp.clip(table.rows, 0, run.batch - 1)
    memories = slotted[rows, jnp.maximum(table.loads, 0)]
    if table.adds is not None:
        # The slot it adds to the one it loads (`Table.adds`), zero for none.
        memories = memories + slotted[rows, jnp.maximum(table.adds, 0)]
    memories = memories.reshape(-1, memories.shape[-1])
    if table.entries is not None:
        memories = memories + table.entries[table.pad:table.entries.shape[0] - table.pad]
    return jnp.where((table.loads >= 0).repeat(slots)[:, None], memories, 0.0)


def gradients(run, laid_do, dht, tiles, *, clamp=None) -> tuple[tuple, KeyKept]:
    """`(dq [R, H * Dk], dk [R, H * Dk], dv [R, HV * Dv], dg [R, HV * Dk], dbeta [R, HV], dh0 [B * HV * Dk,
    Dv])` fp32 of the gated delta rule under a decay a key dimension, laid as the prepared run's
    (`chunk_forward.prepared`'s, its intra launch's scores and inverse, its gated keys), fla_kda's DAG: the
    local part, the memory's reverse walk on the queries gated by their decays to the chunk's start and scaled
    (XLA's, `algebra.key_gated`'s), the memory's and WY part and the pairs' part, summed; the log decay's
    gradient each token's terms, the memory decay's on each chunk's last token (`_reverse`'s fourth),
    cumulated from the chunk's end (its prefix is the chunk's own), a key head's value heads' queries' and
    keys' gradients summed. Returns them, and a forked call's gradient of the memory each chunk takes up
    (`_reverse`'s table output, None for another), and under an erase along reads of their own (the run's
    `reads`, `chunk_forward.forward`'s) their gradient `[R, H * Dk]` (the system's rows' and the weights',
    None without them), with each launch's outputs as stored (`KeyKept`)."""
    from dew.nn.kernels.templates.recurrence.mainloop_backward import _reverse

    call = run.call
    rows, heads, width, group = call.rows, call.heads, call.width, call.group
    held = dataclasses.replace(call.held, rows=rows)
    prefix = run.prefix
    query = call.given.joined(run.q) if call.given.parts > 1 else run.q
    query = jnp.repeat(query.reshape(rows, heads // group, width), group, axis=1).reshape(rows, heads * width)
    gated = held.split(algebra.key_gated(query, run.prefix, run.scale))
    d_scores, local = _key_scores_back(run.scores, laid_do, run.corrected, run.taken, call)
    dh, dv2, dh0, *rev_rest = _reverse(gated, run.keys, run.w, laid_do, local, run.prefix, dht,
                                       run.sequences, call, tiles, scale=run.scale,
                                       memory=run.h if call.decayed else None, table=run.table)
    decayed = rev_rest.pop(0) if call.decayed else None
    taken = rev_rest[0] if rev_rest else None
    reads = run.reads
    turn_loads = run.table.loads if run.table is not None and run.table.turning is not None else None
    dq_m, dk_m, *mem_rest = _key_memory_back(
        run.q, run.k, prefix, laid_do, run.corrected, dv2, run.h, dh, run.a, run.beta, run.taken,
        call, scale=run.scale, reads=reads, turn_loads=turn_loads)
    dr_m = [mem_rest.pop(0)] if reads is not None else []
    dg_m = mem_rest.pop(0) if call.decayed else None
    d_weights, dbeta_m = mem_rest
    dv, d_system, dbeta_v = _key_values_back(dv2, run.v, run.a, run.beta, d_weights, run.taken, call)
    pairs = (run.q, run.k, prefix, run.beta, d_scores, d_system, run.taken)
    # The sub-chunks' factored pairs' gradients, then their own pairs', two launches, the latter finishing
    # the queries' and keys' (`own_pairs.key_pairs_own`).
    dq_f, dk_f, *pair_rest = _key_pairs_back(*pairs, call, scale=run.scale, reads=reads)
    dr_f = [pair_rest.pop(0)] if reads is not None else []
    dg_f = pair_rest.pop(0) if call.decayed else None
    (dbeta_f,) = pair_rest
    if call.decayed:
        # The memory decay's term on each chunk's last token, `sum(h dh) exp2(g_last)`, the reverse walk's
        # value blocks' sums added: each suffix sum's start in `own_pairs.key_pairs_own`.
        assert decayed is not None
        last = (limb.reshape(call.chunks, call.chunk, heads * width)[:, -1] for limb in prefix)
        ending = decayed.sum(0).reshape(call.chunks, -1) * algebra.raised(*last)
        decays = (dg_f, dg_m)
    else:
        ending, decays = None, ()
    dq_p, dk_p, *own_rest = own_pairs.key_pairs_own(
        *pairs, (dq_f, dk_f), (dq_m, dk_m), decays, ending, call, scale=run.scale, clamp=clamp,
        reads=reads, read_grads=(*dr_f, *dr_m))
    dr_p = [own_rest.pop(0)] if reads is not None else []
    dg_p = own_rest.pop(0) if call.decayed else None
    (dbeta_o,) = own_rest
    dbeta_p = dbeta_f + dbeta_o
    dg = (_first_decays(dg_p.reshape(rows, heads * width), run, dh0, taken, clamp)
          if dg_p is not None else None)
    def keyed(x):
        """A value head's gradient `[R, HV * Dk]` summed onto its key head's `[R, H * Dk]`."""
        return x.reshape(rows, heads // group, group, width).sum(2).reshape(rows, -1)

    kept = KeyKept(run, d_scores, local, dh, dv2, dh0, decayed, dq_m, dk_m, dg_m, d_weights, dbeta_m, dv,
                   d_system, dbeta_v, dq_p, dk_p, dg_p, dbeta_p)
    d_reads = keyed(dr_p[0]) if dr_p else None
    return (keyed(dq_p), keyed(dk_p), dv, dg, (dbeta_m + dbeta_v + dbeta_p).T, dh0, taken, d_reads), kept
