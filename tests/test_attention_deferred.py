"""FlashAttention 3's schedule on an H100's forward: its intra-warpgroup overlap (`Tiles.ahead` on a register
family, `attention_mosaic_forward._deferred_step`: each step's weighted values issued under the next step's
logits and softmax) and its persistent launch (`Tiles.persistent`, `attention_mosaic_launch._persisted`: a
program a multiprocessor walking its query tiles in turn, by default), on par with the reference interpreted,
and its launch compiled unserialized and unspilled on a compile-only H100."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS
from reference_error import assert_as_exact, equations
from test_attention_mosaic import SEEDS, WGMMA, _device, _pinned

from dew.nn.kernels import generation
from dew.nn.kernels.templates import attention as template, attention_mosaic

ROWS, HEADS, KV_HEADS = 1, 2, 1
"""Calls of two 64-key tiles a query block's walk reaches (or past it, 200 tokens, the last tile's queries
padded), so a step's deferred product runs under the next one's softmax, the first step's from its zero
weights and the last's the drain's; a query tile a head (two at 200 tokens), which a persistent launch's
programs walk in turn."""


def drawing(tokens: int, width: int):
    """A draw `(query, key, value)` by seed: unit Gaussians in bf16."""
    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 3)
        return tuple(jax.random.normal(stream, (ROWS, tokens, heads, width), jnp.float32).astype(jnp.bfloat16)
                     for stream, heads in zip(streams, (HEADS, KV_HEADS, KV_HEADS), strict=True))

    return draw


def _grids(fn, *args) -> list[tuple]:
    """The grids of the launches `fn` traces: a Pallas call's, or an interpreted Mosaic GPU kernel's mesh."""
    found = []
    for eqn in equations(jax.make_jaxpr(fn)(*args).jaxpr):
        if eqn.primitive.name == "pallas_call":
            found.append(tuple(eqn.params["grid_mapping"].grid))
        elif eqn.primitive.name == "mpmd_map":
            found.extend(tuple(mesh.grid) for mesh in eqn.params["meshes"])
    return found


_DEFERRED_SCHEDULES = [
    (128, (("per-tile", False, 132, None), ("persistent", None, 1, None),
           ("per-tile-paired", False, 132, True))),
    (200, (("persistent", None, 3, None),)),
]


@INTERPRETS
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("tokens, schedules", _DEFERRED_SCHEDULES, ids=["128", "200-persistent"])
def test_a_deferring_forward_is_on_par_interpreted(tokens, schedules, width, causal):
    """The H100 forward pinned to defer its weighted values (`Tiles.ahead`), a program a query tile where its
    pin says so, else persistent: one program walking both heads' tiles in turn, or three walking four (the
    first the longest and the shortest); unpaired by default or taking turns in pairs where pinned
    (`Tiles.turns`: a causal call's first consumer passes the step past its reach, a turn all the same),
    under the interpreter: its output on par with the reference's (check 1), its persistent launches one
    program a multiprocessor, as many as its tiles at most. Schedules at identical `tokens` share one
    reference and float64 truth per draw."""
    spans = template.spans(tokens, tokens, ROWS, causal=causal)
    draw = drawing(tokens, width)
    sample = draw(0)
    arms = []
    for name, persistent, multiprocessors, turns in schedules:
        tiles = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA, ahead=True, persistent=persistent,
                                       turns=turns)
        target = dataclasses.replace(generation.gpu_target("sm90"), multiprocessors=multiprocessors)

        def run_one(query, key, value, *, target=target, tiles=tiles):
            with _device(interpret=True, target=target), _pinned(tiles):
                return attention_mosaic.forward(query, key, value, spans, interpret=True)

        grids = _grids(run_one, *sample)
        if persistent is False:
            assert grids and not any(len(grid) == 1 for grid in grids), (name, grids)
        else:
            visited = HEADS * -(-tokens // 128)
            assert (min(visited, multiprocessors),) in grids, (name, grids)
        arms.append((name, run_one))

    def ours(query, key, value):
        if len(arms) == 1:
            return arms[0][1](query, key, value)
        return {name: fn(query, key, value) for name, fn in arms}

    def reference(query, key, value):
        ref = template.reference(query, key, value, spans)
        return ref if len(arms) == 1 else {name: ref for name, _ in arms}

    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, f"deferring forward {tokens} {width}",
                    seeds=SEEDS)


@INTERPRETS
def test_a_packed_forwards_tile_walking_no_key_is_zero_interpreted():
    """An H100's forward over packed documents whose last query tile is all padding (ids 0: its walk reaches
    no key tile), pinned at two consumers of 64 x 64 on three stages and its deferral its derivation's
    (`MosaicForward._deferring`), under the interpreter at one draw: every output finite, the padding tile's
    rows zero, as the reference's are. A deferring walk took no step there and drained a values slot none had
    loaded: every seed read NaN in that tile (row 13687, row 3171's call on an H100). The tile's walk is the
    document ids', whatever the draw, so one draw states it; a packed forward's parity is check 1's at
    test_attention_mosaic's packed cells (row 15496)."""
    tokens, padded = 256, 64
    documents = jnp.repeat(jnp.arange(1, 3, dtype=jnp.int32), 96)
    ids = jnp.concatenate([documents, jnp.zeros(padded, jnp.int32)])[None]
    spans = template.spans(tokens, tokens, ROWS, causal=True, segment_ids=ids)
    tiles = attention_mosaic.Tiles(64, 64, 3, 2, family=WGMMA)
    with _device(interpret=True), _pinned(tiles):
        out = attention_mosaic.forward(*drawing(tokens, 128)(0), spans, interpret=True)
    out = np.asarray(out, np.float32)
    assert np.isfinite(out).all(), f"{int((~np.isfinite(out)).sum())} outputs not finite"
    assert not out[:, tokens - padded:].any()


_DEFERRED_COMPILE_CASES = (
    ("64", 64, 128, 3, None, None),
    ("128", 128, 128, 3, None, None),
    ("128-per-tile", 128, 128, 3, False, None),
    ("128-paired", 128, 128, 3, None, True),
    ("256-s2", 256, 64, 2, None, None),
)


@COMPILES_ON_CPU
def test_a_deferring_forward_compiles_unserialized_and_unspilled_on_an_h100():
    """An H100's forward deferring its weighted values on two consumers (64 x 128 on 3 stages at widths 64
    and 128, and 64 x 64 on 2 stages at width 256), launched persistent by default or a program a query tile,
    unpaired by default or with paired turns where pinned: every launch compiled by ptxas spilling nothing
    and certified, its warpgroup MMAs not serialized (`mosaic_failures`), where issuing the next logits ahead
    serialized them at width 128 (C7514) and spilled at 64 (C7511)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    tokens, heads, kv_heads = 8192, 32, 8
    spans = template.spans(tokens, tokens, 1, causal=True)
    with generation.assumed("sm90"):
        cases = []
        for label, width, block_k, stages, persistent, turns in _DEFERRED_COMPILE_CASES:
            query = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
            key = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)
            op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None,
                                                      natural=attention_mosaic.NATURAL)
            ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
            config = op.completed(ba, attention_mosaic.Tiles(64, block_k, stages, 2, family=WGMMA, ahead=True,
                                                             persistent=persistent, turns=turns))
            cases.append(KernelCase(f"deferring-{label}",
                                    lambda op=op, ba=ba, cfg=config: op.lowering(ba, cfg)))
        found = compile_mosaic_kernels(cases, "sm90")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
def test_a_wide_h100_forward_derives_deferred_without_turns():
    """An H100's 256-wide causal inference forward derives two ring stages with deferred weighted values
    (`Tiles.ahead is True`) and unpaired consumers (`pairs_turns` false by default, true only when pinned),
    while a two-stage borrowed-key (`in_key=True`) call leaves `ahead` unset and still refuses a forced
    `ahead=True` pin; a forward stating its rows' rewalk flags runs persistent."""
    from dew.nn.kernels.templates import attention_mosaic_forward as fwd

    tokens, heads, kv_heads, width = 8192, 16, 4, 256
    spans = template.spans(tokens, tokens, 1, causal=True)
    with generation.assumed("sm90"):
        query = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
        key = jax.ShapeDtypeStruct((1, tokens, kv_heads, width), jnp.bfloat16)
        op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None,
                                                  natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        target = generation.gpu_target("sm90")
        config = op.derived(ba, target)
        assert isinstance(config, attention_mosaic.Tiles), config
        assert config.ahead is True, config
        family = attention_mosaic.bundle_of(config, query.dtype, target=target)
        assert fwd.ring_stages(family, config, tokens) == 2, config
        assert not fwd.pairs_turns(family, config), config
        assert fwd.pairs_turns(family, dataclasses.replace(config, turns=True)), config
        # A 128-wide call of 2 x 8192 tokens, 32/8 heads, rewalks its rows in place (`rewalks_in_place`), its
        # launch stating their flags, and runs persistent all the same: a 1-D grid of at most a program a
        # multiprocessor.
        rows = template.spans(tokens, tokens, 2, causal=True)
        flagged = (jax.ShapeDtypeStruct((2, tokens, 32, 128), jnp.bfloat16),
                   *(jax.ShapeDtypeStruct((2, tokens, 8, 128), jnp.bfloat16),) * 2)
        grids = _grids(lambda q, k, v: attention_mosaic.forward(q, k, v, rows, natural=False), *flagged)
        assert any(len(grid) == 1 and grid[0] <= target.multiprocessors for grid in grids), grids

        borrowed_op, borrowed_args = attention_mosaic._forward_call(
            query, key, key, spans, None, scale=None, natural=attention_mosaic.NATURAL, in_key=True)
        borrowed_ba = borrowed_op.bind(*borrowed_args, residuals=template.Kept.NONE, interpret=False)
        pin = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA)
        completed = borrowed_op.completed(borrowed_ba, pin)
        assert isinstance(completed, attention_mosaic.Tiles) and completed.ahead is None, completed
        assert borrowed_op.legal(borrowed_ba, completed, target), completed
        borrowed_derived = borrowed_op.derived(borrowed_ba, target)
        assert isinstance(borrowed_derived, attention_mosaic.Tiles), borrowed_derived
        assert borrowed_derived.ahead is None, borrowed_derived
        forced = borrowed_op.completed(borrowed_ba, dataclasses.replace(pin, ahead=True))
        assert isinstance(forced, attention_mosaic.Tiles), forced
        assert not borrowed_op.legal(borrowed_ba, forced, target), forced


@COMPILES_ON_CPU
@pytest.mark.parametrize("width, block_k", [(64, 256), (128, 128)])
def test_a_pinned_schedule_leaves_its_natural_rewalk_its_own(width, block_k):
    """An H100's forward pinned to defer its weighted values (`Tiles.ahead`) rewalks at the tiles the same
    config unpinned does: the rewalk's candidates are judged at their own schedule, as `Tiles.relaunch`
    launches them, not the main walk's (row 15201: at width 64 a 64 x 256 rewalk holding deferred weights
    states 298 registers past 240, so the pin's schedule dropped it)."""
    spans = template.spans(8192, 8192, 2, causal=True)
    query = jnp.zeros((2, 8192, 32, width), jnp.bfloat16)
    key = jnp.zeros((2, 8192, 8, width), jnp.bfloat16)
    with generation.assumed("sm90"):
        op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None,
                                                  natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        walks = [op.completed(ba, attention_mosaic.Tiles(64, block_k, 3, 2, family=WGMMA, ahead=ahead))
                 for ahead in (None, True, False)]
    tiles = [walk for walk in walks if isinstance(walk, attention_mosaic.Tiles)]
    rewalks = {(walk.relaunch_k, walk.relaunch_consumers, walk.relaunch_columns) for walk in tiles}
    assert len(tiles) == 3 and len(rewalks) == 1 and tiles[0].relaunch_k is not None, walks

