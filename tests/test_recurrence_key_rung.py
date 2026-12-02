"""The recurrence template's block-narrowing rung (`template.Mosaic._narrowed`, `mainloop.Keys`): a launch
walking a narrowable block (`Launch.block`), spilled with no producer or residency rung left, walks half of
it."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest
from generation_support import COMPILES_ON_CPU, lowers
from kernel_compile import compile_mosaic_kernels, mosaic_failures

from dew.nn.kernels import generation
from dew.nn.kernels.templates import report
from dew.nn.kernels.templates.recurrence import mainloop, template

KEYS = "recurrence_keys_back"
QUERY_KEY = "recurrence_query_key"


def _launch(bound, tiles, facts, name: str) -> mainloop.Launch:
    [launch] = [launch for launch in template.MOSAIC.launches(bound, tiles, facts, backward=True)
                if launch.name == name]
    return launch


def test_a_spilled_keys_backward_walks_half_its_key_block_and_nothing_else_moves():
    """The gated delta net's 16-bit training at Qwen3.5-27B's widths on an sm120, its keys' backward refused
    for a spill (as its packed training's spilled 8 bytes at 255 registers, row 13064): the call's tiles
    derive again with that launch alone at half its key block (`Tiles.keys`), its programs twice as many,
    every other launch and the forward alone's tiles as they were (head review of 78586ea1f); refused at
    every narrower block, its training derives none."""
    facts = generation.gpu_target("sm120")
    q = k = jax.ShapeDtypeStruct((1, 256, 16, 128), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, 256, 48, 128), jnp.bfloat16)
    g = jax.ShapeDtypeStruct((1, 256, 48), jnp.float32)
    beta = jax.ShapeDtypeStruct((1, 256, 48), jnp.bfloat16)
    bound = template.MOSAIC.bind(q, k, v, g, beta, None, None, bound=1.0)
    block = mainloop.block_of(template.bundle(facts, jnp.bfloat16))
    with report.refusals(), generation.assumed(facts):
        tiles = template.MOSAIC.derived(bound, facts)
        assert tiles is not None and tiles.keys == mainloop.Keys()
        report.refuse_launch(template.MOSAIC, bound, tiles, {KEYS})
        narrowed = template.MOSAIC.derived(bound, facts)
        assert narrowed is not None and narrowed.keys.of(KEYS) == block // 2
        assert narrowed.forward == tiles.forward
        assert dataclasses.replace(narrowed, keys=mainloop.Keys()) == tiles
        assert (_launch(bound, narrowed, facts, KEYS).programs
                == 2 * _launch(bound, tiles, facts, KEYS).programs)
        rung = narrowed
        while rung is not None and rung.keys.of(KEYS):
            report.refuse_launch(template.MOSAIC, bound, rung, {KEYS})
            rung = template.MOSAIC.derived(bound, facts)
        assert rung is None


def _ssd_bound(batch: int, length: int, heads: int, value_width: int, groups: int, key_width: int):
    q = k = jax.ShapeDtypeStruct((batch, length, groups, key_width), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((batch, length, heads, value_width), jnp.bfloat16)
    g = jax.ShapeDtypeStruct((batch, length, heads), jnp.float32)
    beta = jax.ShapeDtypeStruct((batch, length, heads), jnp.float32)
    starts = jax.ShapeDtypeStruct((batch, length), jnp.bool_)
    return template.MOSAIC.bind(q, k, v, g, beta, None, starts, delta=False, rounded=True)


def test_a_spilled_query_key_narrows_its_value_block_on_register_families():
    """The seeded bf16 SSD on an sm80 (`recurrence_query_key` spilled 24 bytes at 255 registers at its
    64-wide value block, rows 14261, 14264): refusing `recurrence_query_key` derives the same tiles with that
    launch alone at half its value block (`Tiles.keys`), leaving every other launch and the forward alone's
    tiles untouched; refused at every narrower block down to `value_unit`, its training derives none. On sm90
    (products reading shared memory, no operand fragments to narrow), `recurrence_query_key` declares no
    narrowable block and never enters `_narrowed`; Nemotron-H 30B's spill-free sm80 plan is untouched."""
    sm80 = generation.gpu_target("sm80")
    bound = _ssd_bound(2, 200, 24, 16, 8, 32)
    with report.refusals(), generation.assumed(sm80):
        tiles = template.MOSAIC.derived(bound, sm80)
        assert tiles is not None and tiles.keys == mainloop.Keys()
        base = _launch(bound, tiles, sm80, QUERY_KEY)
        assert base.block == 64
        report.refuse_launch(template.MOSAIC, bound, tiles, {QUERY_KEY})
        narrowed = template.MOSAIC.derived(bound, sm80)
        assert narrowed is not None and narrowed.keys.of(QUERY_KEY) == 32
        assert narrowed.forward == tiles.forward
        assert dataclasses.replace(narrowed, keys=mainloop.Keys()) == tiles
        assert _launch(bound, narrowed, sm80, QUERY_KEY).block == 32
        rung = narrowed
        while rung is not None and rung.keys.of(QUERY_KEY):
            report.refuse_launch(template.MOSAIC, bound, rung, {QUERY_KEY})
            rung = template.MOSAIC.derived(bound, sm80)
        assert rung is None

    sm90 = generation.gpu_target("sm90")
    with report.refusals(), generation.assumed(sm90):
        hopper = template.MOSAIC.derived(bound, sm90)
        assert hopper is not None and _launch(bound, hopper, sm90, QUERY_KEY).block is None

    nemotron = _ssd_bound(1, 256, 64, 64, 8, 128)
    with report.refusals(), generation.assumed(sm80):
        production = template.MOSAIC.derived(nemotron, sm80)
        assert production is not None and production.keys == mainloop.Keys()
        assert _launch(nemotron, production, sm80, QUERY_KEY).block == 64


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", [pytest.param("sm80", marks=lowers("sm80"))])
def test_the_seeded_bf16_ssd_training_step_compiles_for_an_a100(target):
    """The seeded bf16 SSD training step (test_mamba_ssd's `the_template_is_as_exact_as_mamba_ssm`) compiles
    spill-free on a compile-only A100: `recurrence_query_key` narrows from its 64-wide value block to 32 on
    its spill instead of refusing the call (rows 14261, 14264)."""
    from fla_gdn_support import KernelCase
    from ssd_support import mamba_ssd_draw, mamba_ssd_xla

    arrays = mamba_ssd_draw(0, (2, 200, 24, 16, 8, 32), jnp.bfloat16, documents=True)
    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), arrays)

    def step(inputs):
        with generation.chosen(ssd="mosaic_gpu"):
            return mamba_ssd_xla(inputs, 64, jnp.bfloat16)

    records = compile_mosaic_kernels([KernelCase("seeded-bf16-ssd", lambda: (step, (shapes,)))], target)
    assert mosaic_failures(records) == [], records
