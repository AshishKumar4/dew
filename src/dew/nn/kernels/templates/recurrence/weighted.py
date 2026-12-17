"""The recurrence template's weighted launch (`mainloop`'s list: weighted): each chunk's inverse against its
write-gated keys and values (`algebra.weighted`, the delta rule's WY form), or under a decay a key dimension
without the delta rule its keys decayed to their chunk's end alone (`recurrence_decayed_keys`), on the
mainloop's machinery."""

import functools
from collections.abc import Callable

import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

from dew.nn.kernels import recurrence_algebra as algebra
from dew.nn.kernels.templates import mosaic, resources
from dew.nn.kernels.templates.operands import Issuer
from dew.nn.kernels.templates.recurrence.mainloop import (
    PREFIX_STREAMS,
    Call,
    Held,
    building,
    chunk_liveness,
    f32,
    head_names,
    held_tile,
    key_block,
    launch_kernel,
    limb_blocks,
    limb_tiles,
    limb_views,
    product_fragments,
    staging_tiles,
    stream_blocks,
    stream_tile,
    stream_views,
    vector_blocks,
    vector_views,
)
from dew.nn.kernels.templates.resources import largest_live_set


def _weighted_held(call: Call, block: int) -> Held:
    """`_weighted`'s consumer thread at key block `block`: under the delta rule the inverse beside a value
    block's product; its decay and its keys or values; under a decay a key dimension the key block's prefix,
    its range decay's two terms (`algebra.range_decay`, as `between`'s) and its decayed write too.
    The decayed keys alone (`recurrence_decayed_keys`, no delta rule) hold no inverse, which no step reads."""
    chunk = call.chunk
    held = call.held
    # Under a decay a key dimension with the delta rule, a value block's steps before the key blocks': the
    # inverse, a value tile, its write-gated fp32 copy beside the product's accumulator and fragments
    # (unstated, the gated copy took registers past its residency's).
    vb = call.value_block
    # The key block's last-token prefix, a column's vector a limb, read before the step's wait and held
    # through its value block's product (`_weighted`): a column vector's lanes hold its columns as a
    # 32-row tile's (`f32(32, n)`, the output's and the states' column vectors).
    valued = ([held_tile(held, chunk, chunk) + held_tile(call.given, chunk, vb) + [f32(chunk, vb)] * 2
               + product_fragments(call, (held, chunk, chunk), (held, chunk, vb))
               + [f32(32, block)] * call.prefix_limbs]
              if call.per_key and call.delta else [])
    return Held(phases=(
        *valued,
        held_tile(held, chunk, chunk) * call.delta + [f32(chunk, call.block)] * 2
        + held_tile(call.given, chunk, call.block)
        + [f32(chunk, block)] * (3 + call.prefix_limbs) * call.per_key
        # The inverse against the scaled values and keys in turn, the delta rule's alone (`algebra.weighted`).
        + (largest_live_set(
            product_fragments(call, (held, chunk, chunk), (held, chunk, vb)),
            product_fragments(call, (held, chunk, chunk),
                              (held, chunk, block if call.per_key else call.block)))
           if call.delta else []),))


def weighted_kernel(call: Call) -> str:
    """`_weighted`'s kernel: without the delta rule the decayed keys alone, a kernel apart from the delta
    rule's in a training call forming both, so the gate reads each module and its spill apart."""
    return "recurrence_weighted" if call.delta else "recurrence_decayed_keys"


@building(lambda launch: ("recurrence_weighted", "recurrence_decayed_keys"))
def _weighted(k, v, a, prefix: tuple, beta, taken, call: Call):
    """`(w [R, HV * Dk], u [R, HV * Dv])` as `call.held` (`algebra.weighted`): the inverse against the decayed
    write-gated keys and against the write-gated values, under the decay's `prefix` (`chunk_forward._Run`'s);
    under a decay a key dimension `(w, u, the keys decayed to their chunk's end [R, HV * Dk])` as `call.held`
    (`algebra.key_decayed_write`, which the memory takes), and the decayed keys alone without the delta rule
    (`a` None). There a step takes a key block and a value block (the longer row's blocks alone past the
    shorter's), the inverse and the write gates loaded once a chunk for both where the family holds once
    streams apart (`mosaic.Walk.once`), as fla_kda's recompute_w_u forms w and u in one program: the values'
    products formed beside the key walk's first step hold one program a multiprocessor, and a launch of
    their own reads the inverse and the write gates again."""
    chunk, width, value_width, family, held = call.chunk, call.width, call.value_width, call.family, call.held
    # Under a decay a key dimension a walk of the key blocks, the block a multiprocessor holds most programs
    # of (`key_block`): streaming every block at once, its shared memory holds one program.
    keyed = (key_block(call, functools.partial(_weighted_held, call),
                       functools.partial(_weighted_staged, call),
                       functools.partial(_weighted_streamed, call)) if call.per_key else call.block)
    # Under a decay a key dimension with the delta rule, the call's value block beside each step's key block,
    # not as many narrow value blocks as key blocks.
    key_steps = width // keyed if call.per_key else 1
    vb, plain = call.value_block, call.plain_decays
    value_steps = value_width // vb if call.per_key and call.delta else 0
    steps = max(key_steps, value_steps)
    # The inverse and the write gates loaded once a chunk where the family holds once streams apart.
    once = _weighted_once(call)

    def program(at, k_ref, v_ref, a_ref, *refs, streams, staging, landing):
        prefix_refs, (beta_ref, _taken_ref, *outs) = refs[:len(prefix)], refs[len(prefix):]
        n, h = at["chunks"], at["heads"]
        row = n * chunk
        streamed = family.copies_vectors
        views, read = _weighted_views(call, (k_ref, v_ref, a_ref, prefix_refs, beta_ref), n, h,
                                      (key_steps, value_steps))
        walked = {name: view for name, view in views.items() if name not in once}

        def weighted_values(slots, betas, issue, c: int, columns=None) -> None:
            """Value block `c`'s weights, the inverse against its write-gated values (`algebra.weighted`'s
            'apply_u'), stored."""
            tile = stream_tile(slots, "values", call.given, columns=columns).value()
            inverse = stream_tile(slots, "inverse", held)
            u = algebra.weighted("apply_u", inverse, tile.astype(held.dtype), betas, issue)
            held.store(outs[1], u, row, chunk, h * value_width + c * vb, vb, family=family,
                       smem=landing["values"])

        def step(index, slots, carry, accumulators, loaded=None, *, keys: bool = True, values: bool = True):
            """A step: under a decay a key dimension its value block (where `values`) and its key block
            (where `keys`), else every block of both."""
            key_step = call.per_key and keys
            # The key block's last token's prefix, read from global memory ahead of the slots' wait.
            ends = pl.ds(h * width + index * keyed, keyed)
            last = (tuple(family.columns_of(ref.at[row + chunk - 1, ends]) for ref in prefix_refs)
                    if key_step else ())
            # Every slot waited for each step, the values' too, which the first step alone reads: a load no
            # step waits for leaves its barrier's phases unobserved (the interpreter refuses it).
            slots.acquire_all()
            found = read(slots) if streamed else loaded
            assert found is not None, "a family that streams no vectors loads them in the prologue"
            betas, rowed = found
            # The inverse, the write gates and the issuer under the delta rule, which a decay a head's call
            # of this launch always takes (`prepared`).
            applied, decay = None, None
            if call.delta:
                # A key block's own staging where it is narrower than a value block's.
                issue = Issuer(call, {"apply_u": staging[0], "apply_w": staging[-1]})
                inverse = stream_tile(slots, "inverse", held)
                applied = inverse, betas, issue

                # The values' weights, a value tile at a time (`Call.value_block`): under a decay a head
                # every tile of the whole row, under a key dimension's the step's own.
                if call.per_key and values:
                    weighted_values(slots, betas, issue, index)
                for c in range(0 if call.per_key else value_width // vb):
                    weighted_values(slots, betas, issue, c, pl.ds(c * vb, vb))
            if rowed is not None:
                decay = lax.broadcast_in_dim(algebra.raised_decay(rowed, plain=plain), (chunk, keyed), (0,))
            # Under a decay a key dimension the step's own key block (its streams' slots whole), else each.
            for c, block in (([(index, None)] if keys else []) if call.per_key
                             else [(c, pl.ds(c * keyed, keyed)) for c in range(width // keyed)]):
                tile = stream_tile(slots, "keys", call.given, columns=block).value()
                if call.per_key:
                    limbs = tuple(tile.value() for tile in limb_tiles(call, slots))
                    decay = algebra.raised_decay(limbs, plain=plain)
                    written = algebra.key_decayed_write(tile, limbs, last, plain=plain)
                    held.store(outs[-1], written, row, chunk, h * width + c * keyed, keyed,
                               family=family, smem=landing["keyed"])
                if applied is not None:
                    inverse, betas, issue = applied
                    w = algebra.weighted("apply_w", inverse, tile.astype(held.dtype), betas, issue, decay)
                    held.store(outs[0], w, row, chunk, h * width + c * keyed, keyed, family=family,
                               smem=landing["keyed" if call.per_key else "block"])
            return carry, accumulators

        return mosaic.Walk(walked, step, steps=steps, segments=_paired_segments(step, key_steps, value_steps),
                           once={name: view for name, view in views.items() if name in once},
                           prologue=None if streamed else lambda: read(None))

    values = value_width if call.delta else 0
    out_type = ((held.shape(call.heads * width), held.shape(call.heads * value_width)) * call.delta
                + (held.shape(call.heads * width),) * call.per_key)
    # Without the delta rule the inverse's place takes the keys, an operand no step reads: the model's
    # products, the inverse applied to the keys and values, none.
    model = 2 * chunk * chunk * (width + values) if call.delta else 0
    staging, landing = _weighted_staged(call, keyed)
    inputs = (k, v, k if a is None else a, *prefix, beta, taken)
    # Its streams split into those its walk steps through and those loaded `once` (`_weighted_once`).
    streamed = _weighted_streamed(call, keyed)
    walked = {name: block for name, block in streamed.items() if name not in once}
    held_once = {name: block for name, block in streamed.items() if name in once}
    return launch_kernel(program, call, rows=0, out_type=out_type, grid=(call.chunks, call.heads),
                         grid_names=("chunks", "heads"),
                         blocks=walked, once=held_once or None,
                         stages=(1, 2) if call.per_key else 1, live=chunk_liveness(len(inputs) - 1),
                         steps=steps, model=model, held=_weighted_held(call, keyed),
                         staging=staging, landing=landing,
                         name=weighted_kernel(call),
                         # A key block's walk a program a tile: persistent, it overstates its model's FLOPs.
                         persistent=not call.per_key,
                         swizzles=_weighted_swizzles(call, keyed))(*inputs)


def _weighted_views(call: Call, refs: tuple, n, h, steps: tuple[int, int]) -> tuple[dict, Callable]:
    """`_weighted`'s streams' views at chunk `n` and value head `h` of its keys', values', inverse's,
    prefix's and write gates' refs (`refs`), and the read of its row's vectors: under a decay a key
    dimension a key block and a value block a step (`steps`, the rows' block counts: the shorter row held at
    its last block past them), else the keys and values whole; the inverse whole; the write gates and a
    decay a head's prefix streamed with the tiles where the family copies vectors (`vector_views`, a tile
    ahead), else read from global memory (`read(None)`)."""
    key_steps, value_steps = steps
    k_ref, v_ref, a_ref, prefix_refs, beta_ref = refs
    chunk, width, value_width, family = call.chunk, call.width, call.value_width, call.family
    row, span = n * chunk, pl.ds(n * chunk, chunk)
    given = {"keys": call.given.views(k_ref, row, chunk, h // call.group * width, width)}
    if call.per_key:
        given.update(limb_views(call, prefix_refs, row, chunk, h * width, width))
    held = call.held
    whole = {"inverse": held.views(a_ref, row, chunk, h * chunk, chunk)} if call.delta else {}
    values = call.given.views(v_ref, row, chunk, h * value_width, value_width)
    if call.delta and not call.per_key:
        whole.update(values=values)
    def at(blocks: int):
        """A row of `blocks` blocks' index at step `i`, held at its last past them."""
        return (lambda i: (0, i)) if blocks >= max(steps) else (lambda i: (0, jnp.minimum(i, blocks - 1)))

    views = {**stream_views(at(key_steps), **given), **stream_views(lambda i: (0, 0), **whole)}
    if value_steps:
        views |= stream_views(at(value_steps), values=values)
    vectors = {**({"write": beta_ref} if call.delta else {}),
               **({} if call.per_key else dict(zip(head_names(call), prefix_refs, strict=True)))}
    streamed = family.copies_vectors
    if streamed:
        views |= vector_views(n, h, **vectors)

    def read(refs):
        """The write gates and a decay a head's prefix, a row's vectors, from their streams' slots or from
        global memory."""
        rows = {name: family.rows_of(refs[f"{name}0"] if streamed else ref.at[h, span])
                for name, ref in vectors.items()}
        return rows.get("write"), None if call.per_key else tuple(rows[name] for name in head_names(call))

    return views, read


def _paired_segments(step: Callable, key_steps: int, value_steps: int) -> tuple:
    """`_weighted`'s walk's segments where it walks a value row beside its key row (`value_steps`): both
    rows' blocks a step while both have one, then the longer row's alone (`step`'s `keys` or `values`
    false); none where it walks no values."""
    steps, both = max(key_steps, value_steps), min(key_steps, value_steps)
    if not value_steps:
        return ()
    if both == steps:
        return ((step, 0, steps),)
    alone = functools.partial(step, **{"keys" if value_steps > key_steps else "values": False})
    return ((step, 0, both), (alone, both, steps))


def _weighted_swizzles(call: Call, keyed: int) -> dict:
    """`_weighted`'s streams a block of their row (a tile slices only whole swizzle rows): the keys and a
    decay a key dimension's prefix, each part's widest swizzle at `keyed` columns, and the values at their
    block (`Call.value_block`) where it walks them."""
    walked: dict[str, int] = dict.fromkeys(("keys", *PREFIX_STREAMS), keyed)
    if call.per_key:
        walked["values"] = call.value_block
    return {part: resources.widest_swizzle(operand.stored, walked[name])
            for name, (_, operand) in _weighted_blocks(call, keyed).items() if name in walked
            for part in operand.parted(name).names}


def _weighted_once(call: Call) -> tuple[str, ...]:
    """`_weighted`'s streams loaded once a chunk (`mosaic.Walk.once`): under a decay a key dimension with the
    delta rule, where the family holds once streams apart (`walks_once`), the inverse and the write gates
    every step reads alike; none else (a decay a head's launch walks one step)."""
    if not (call.per_key and call.delta and call.family.walks_once):
        return ()
    return (*call.held.parted("inverse").names, *vector_blocks(call, "write"))


def _weighted_blocks(call: Call, keyed: int) -> dict:
    """`_weighted`'s streams' tiles by name, `(shape, operand)`: the keys and a decay a key dimension's prefix
    a key block (`keyed`) wide where it walks them (the keys whole under a decay a head), the inverse and the
    values whole."""
    chunk = call.chunk
    width = keyed if call.per_key else call.width
    given = {"keys": ((chunk, width), call.given)}
    if call.per_key:
        given.update(limb_blocks(call, chunk, width))
    if call.delta:
        # The values whole under a decay a head; a value block a step beside the key blocks' under a key
        # dimension's (`Call.value_block`).
        values = call.value_block if call.per_key else call.value_width
        given.update(inverse=((chunk, chunk), call.held), values=((chunk, values), call.given))
    return given


def _weighted_streamed(call: Call, keyed: int) -> dict:
    """`_weighted`'s walked streams at key block `keyed` (`_weighted_blocks`), its vectors' beside."""
    return stream_blocks(**_weighted_blocks(call, keyed)) | vector_blocks(
        call, *(("write",) if call.delta else ()), *(() if call.per_key else head_names(call)))


def _weighted_staged(call: Call, keyed: int) -> tuple:
    """`_weighted`'s staging tiles and landings at key block `keyed`: its products' staged operands where
    the delta rule takes them, a value tile's (`Call.value_block`) and a key block's, one set where they
    are as wide, and their landings: a value tile's, a block's and a key block's own only where it is one."""
    chunk, vb = call.chunk, call.value_block
    held = call.held
    widths = ((chunk, vb), (chunk, keyed if call.per_key else call.block))
    staging = staging_tiles(call.family, held, *dict.fromkeys(widths)) if call.delta else ()
    return staging, {"block": held.landing(chunk, call.block),
                     **({"values": held.landing(chunk, vb)} if call.delta else {}),
                     **({"keyed": held.landing(chunk, keyed)} if call.per_key else {})}
