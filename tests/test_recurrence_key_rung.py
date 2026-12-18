"""The recurrence template's block-narrowing rung (`template.Mosaic._narrowed`, `mainloop.Keys`): a launch
walking a narrowable block (`Launch.block`), spilled with no producer or residency rung left, walks half of
it."""


import dataclasses

import jax
import jax.numpy as jnp
import pytest
from generation_support import COMPILES_ON_CPU, lowers
from kernel_compile import compile_mosaic_kernels, mosaic_failures
from test_mamba_ssd import seeded_case

from dew.nn.kernels import generation
from dew.nn.kernels.templates import refusals
from dew.nn.kernels.templates.recurrence import mainloop, template

QUERY_KEY = "recurrence_query_key"


def _launch(bound, tiles, facts, name: str) -> mainloop.Launch:
    [launch] = [launch for launch in template.MOSAIC.launches(bound, tiles, facts, backward=True)
                if launch.name == name]
    return launch


def _ssd_bound(batch: int, length: int, heads: int, value_width: int, groups: int, key_width: int, *,
               dtype: jnp.dtype, documents: bool):
    q = k = jax.ShapeDtypeStruct((batch, length, groups, key_width), dtype)
    v = jax.ShapeDtypeStruct((batch, length, heads, value_width), dtype)
    g = jax.ShapeDtypeStruct((batch, length, heads), jnp.float32)
    beta = jax.ShapeDtypeStruct((batch, length, heads), jnp.float32)
    starts = jax.ShapeDtypeStruct((batch, length), jnp.bool_) if documents else None
    return template.MOSAIC.bind(q, k, v, g, beta, None, starts, delta=False, rounded=True)


def test_a_spilled_query_key_narrows_its_value_block_on_register_families():
    """The seeded bf16 SSD on an sm80 (`recurrence_query_key` spilled 24 bytes at 255 registers, rows
    14261, 14264): refusing `recurrence_query_key` derives the same tiles with that launch alone at half its
    value block (`Tiles.keys`), a legal divisor meeting `narrowest_columns`, leaving every other launch
    record and the forward alone's tiles equal; refused at every narrower block down to `value_unit`, its
    training derives none at its chunk, the derivation taking another chunk whose tiles hold
    (`Mosaic.derived`)."""
    sm80 = generation.gpu_target("sm80")
    shape, _, dtype, documents = seeded_case("bf16")
    bound = _ssd_bound(*shape, dtype=dtype, documents=documents)
    with refusals.scope(), generation.assumed(sm80):
        tiles = template.MOSAIC.derived(bound, sm80)
        assert tiles is not None and tiles.keys == mainloop.Keys()
        base_launches = template.MOSAIC.launches(bound, tiles, sm80, backward=True)
        base = _launch(bound, tiles, sm80, QUERY_KEY)
        family = template.bundle(sm80, dtype)
        assert family is not None
        narrowest = family.narrowest_columns(jnp.bfloat16)
        assert base.block is not None and base.block // 2 >= narrowest
        expected = base.block // 2
        assert base.block % expected == 0
        refusals.refuse_launch(template.MOSAIC, bound, tiles, {QUERY_KEY})
        narrowed = template.MOSAIC.derived(bound, sm80)
        assert narrowed is not None and narrowed.keys.of(QUERY_KEY) == expected
        assert narrowed.forward == tiles.forward
        assert dataclasses.replace(narrowed, keys=mainloop.Keys()) == tiles
        narrowed_launches = template.MOSAIC.launches(bound, narrowed, sm80, backward=True)
        assert _launch(bound, narrowed, sm80, QUERY_KEY).block == expected
        assert ([launch for launch in narrowed_launches if launch.name != QUERY_KEY]
                == [launch for launch in base_launches if launch.name != QUERY_KEY])
        rung = narrowed
        while rung is not None and rung.keys.of(QUERY_KEY):
            refusals.refuse_launch(template.MOSAIC, bound, rung, {QUERY_KEY})
            rung = template.MOSAIC.derived(bound, sm80)
        assert rung is None or rung.chunk != tiles.chunk, rung


def test_an_h100s_query_key_walks_past_its_value_tile_and_narrows_where_it_spills():
    """Nemotron-H 4B's bf16 SSD training on an sm90 (96 heads of 80 values, products reading shared memory):
    its query/key products step over the widest of its split's whole value tiles that holds
    (`_query_key_blocks`), past the 16-wide tile its states take (16-wide warpgroup products took 0.96 of
    the training step's 2.08 ms on an H100). Refused rung by rung (its producer's and residency's ladders
    first, `Mosaic._stepped`), the derivation narrows that launch alone (`Tiles.keys`), never widening it,
    to the value tile, where it states no block and its ladder ends (`mainloop_backward.narrowable`)."""
    sm90 = generation.gpu_target("sm90")
    bound = _ssd_bound(1, 4096, 96, 80, 8, 128, dtype=jnp.bfloat16, documents=False)
    with refusals.scope(), generation.assumed(sm90):
        tiles = template.MOSAIC.derived(bound, sm90)
        assert tiles is not None
        blocks, rung = [_launch(bound, tiles, sm90, QUERY_KEY).block], tiles
        assert blocks[0] is not None and blocks[0] > tiles.block_v, (blocks, tiles)
        for _ in range(64):
            refusals.refuse_launch(template.MOSAIC, bound, rung, {QUERY_KEY})
            rung = template.MOSAIC.derived(bound, sm90)
            if rung is None or rung.chunk != tiles.chunk:
                break
            blocks.append(_launch(bound, rung, sm90, QUERY_KEY).block)
            if blocks[-1] is None:
                break
            assert blocks[-1] <= blocks[-2], blocks
        narrowed = [block for block in blocks if block is None or block < blocks[0]]
        assert narrowed and (blocks[-1] is None or rung is None or rung.chunk != tiles.chunk), blocks


def test_a_refused_keys_split_derives_its_unsplit_tiles():
    """Nemotron-H 4B's bf16 SSD on an sm80 under the fast forms, whose walk takes its key head's blocks in
    programs apart past one wave (`template.Mosaic._split`, row 15695): with the split tiles refused (a
    compile past their rungs, `_chunked`'s round), the derivation takes the unsplit tiles it allowed, at the
    same value block, never offering the refused split again (row 15746: each round rebuilt it from the
    unsplit tiles). A round refuses the training call's tiles as its derivation gives them, the joined
    tiles less a forward alone's own (`Tiles.forward`).

    The same call in fp16, whose forward the template takes and whose gradient the port trains
    (`recurrence_chunk.SCAN`, `Mosaic.trains`), derives its tiles at its forward's price, tracing no backward
    the template refuses (row 16126's review: its derivation raised `mosaic_rule`'s refusal).

    Its chunks, 64 and 128 both legal, are priced by their launches under the caller's FSDP mesh, its axis
    automatic: traced as each device's launch runs inside its `manual_map` (`launches.priced_trace`), never
    under that mesh, whose automatic axes a launch refuses (`sharding.per_shard`: a gated delta net's step
    over eight compile-only H100s raised there)."""
    sm80 = generation.gpu_target("sm80")
    bound = _ssd_bound(1, 4096, 96, 80, 8, 128, dtype=jnp.bfloat16, documents=False)
    fast = dataclasses.replace(generation.numerics(), forms="fast")
    fsdp = jax.sharding.AbstractMesh((2,), ("fsdp",), axis_types=(jax.sharding.AxisType.Auto,))
    with refusals.scope(), generation.assumed(sm80), generation.run_precision(fast):
        with jax.sharding.use_abstract_mesh(fsdp):
            split = template.MOSAIC.derived(bound, sm80)
        assert split is not None and split.split_keys, split
        half = _ssd_bound(1, 4096, 96, 80, 8, 128, dtype=jnp.float16, documents=False)
        assert template.MOSAIC.derived(half, sm80) is not None and not template.MOSAIC.trains(half, sm80)
        trained = dataclasses.replace(split, forward=None)
        unsplit = template.MOSAIC._derive(bound, sm80, split.chunk, training=True, refused={trained})
        assert unsplit is not None and not unsplit.split_keys and unsplit.block_v == split.block_v, unsplit

        # Spill the short chunk's query/key walk down to its narrowest block. A compile's refusal of
        # every such launch does not exhaust the device's resources at the next chunk length.
        seen = set()
        offered = split
        while offered is not None and offered.chunk == split.chunk:
            assert offered not in seen, offered
            seen.add(offered)
            refusals.refuse_launch(template.MOSAIC, bound, offered, {QUERY_KEY})
            for rung in template.MOSAIC.rungs(bound, offered):
                refusals.refuse_launch(template.MOSAIC, bound, rung, {QUERY_KEY})
            offered = template.MOSAIC.derived(bound, sm80)
        assert offered is not None and offered.chunk > split.chunk, seen


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", [pytest.param("sm80", marks=lowers("sm80"))])
def test_the_seeded_bf16_ssd_training_step_compiles_for_an_a100(target):
    """The seeded bf16 SSD training step (test_mamba_ssd's `the_template_is_as_exact_as_mamba_ssm`) compiles
    spill-free on a compile-only A100: `recurrence_query_key` narrows its value block on its spill instead
    of refusing the call (rows 14261, 14264)."""
    from fla_gdn_support import KernelCase
    from ssd_support import mamba_ssd_draw, mamba_ssd_xla

    shape, chunk, dtype, documents = seeded_case("bf16")
    arrays = mamba_ssd_draw(0, shape, dtype, documents=documents)
    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), arrays)

    def step(inputs):
        with generation.chosen(ssd="mosaic_gpu"):
            return mamba_ssd_xla(inputs, chunk, dtype)

    records = compile_mosaic_kernels([KernelCase("seeded-bf16-ssd", lambda: (step, (shapes,)))], target)
    assert mosaic_failures(records) == [], records
