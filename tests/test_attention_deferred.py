"""Deferred weighted-values and persistent forward schedule witnesses (`Tiles.ahead`, `Tiles.persistent`)."""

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
from dew.nn.numerics import Numerics

ROWS, HEADS, KV_HEADS = 1, 2, 1


def drawing(tokens: int, width: int):
    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 3)
        return tuple(jax.random.normal(stream, (ROWS, tokens, heads, width), jnp.float32).astype(jnp.bfloat16)
                     for stream, heads in zip(streams, (HEADS, KV_HEADS, KV_HEADS), strict=True))

    return draw


def _arms_and_references(arms: dict, refs: dict) -> tuple:
    """Every arm's output by name, and the reference's at each arm's spans."""
    def ours(q, k, v):
        return {key: fn(q, k, v) for key, (_, fn) in arms.items()}

    def reference(q, k, v):
        by_tag = {tag: template.reference(q, k, v, spans) for tag, spans in refs.items()}
        return {key: by_tag[tag] for key, (tag, _) in arms.items()}

    return ours, reference


def _grids(fn, *args) -> list[tuple]:
    found = []
    for eqn in equations(jax.make_jaxpr(fn)(*args).jaxpr):
        if eqn.primitive.name == "pallas_call":
            found.append(tuple(eqn.params["grid_mapping"].grid))
        elif eqn.primitive.name == "mpmd_map":
            found.extend(tuple(mesh.grid) for mesh in eqn.params["meshes"])
    return found


@INTERPRETS
@pytest.mark.parametrize("tokens, width, causals, schedules", [
    (128, 64, (True, False), (("per-tile", False, 132, None), ("persistent", None, 1, None),
                              ("per-tile-paired", False, 132, True))),
    (200, 128, (True,), (("persistent", None, 3, None),)),
], ids=["128-w64-schedules", "200-w128-persistent"])
def test_a_deferring_forward_is_on_par_interpreted(tokens, width, causals, schedules):
    """Deferred H100 schedules (per-tile, persistent, paired turns; causal and full; widths 64 and 128) match
    the reference interpreted (check 1) with expected persistent grid sizes."""
    draw = drawing(tokens, width)
    sample = draw(0)
    arms, refs = {}, {}
    for causal in causals:
        spans = template.spans(tokens, tokens, ROWS, causal=causal)
        tag = "causal" if causal else "full"
        refs[tag] = spans
        for name, persistent, mps, turns in schedules:
            tiles = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA, ahead=True, persistent=persistent,
                                           turns=turns)
            target = dataclasses.replace(generation.gpu_target("sm90"), multiprocessors=mps)

            def run_one(q, k, v, *, spans=spans, target=target, tiles=tiles):
                with _device(interpret=True, target=target), _pinned(tiles):
                    return attention_mosaic.forward(q, k, v, spans, interpret=True)

            grids = _grids(run_one, *sample)
            if persistent is False:
                assert grids and not any(len(grid) == 1 for grid in grids), (name, grids)
            else:
                assert (min(HEADS * -(-tokens // 128), mps),) in grids, (name, grids)
            arms[f"{tag}-{name}"] = (tag, run_one)

    ours, reference = _arms_and_references(arms, refs)
    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, f"deferring forward {tokens} {width}",
                    seeds=SEEDS)


@INTERPRETS
def test_a_deferring_training_forward_is_on_par_interpreted():
    """An H100's anchored training walk defers its PV a step under the next step's softmax
    (`_deferred_trained`, FlashAttention 3's intra-warpgroup overlap), alone and with paired turns, causal and
    full: its output from its split sums matches the reference interpreted (check 1)."""
    from dew.nn.kernels.templates import attention_mosaic_forward as fwd, attention_mosaic_program

    tokens, width = 128, 64
    draw = drawing(tokens, width)
    sm90 = generation.gpu_target("sm90")
    family = attention_mosaic_program.bundle_of(attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA),
                                                jnp.bfloat16, target=sm90)
    arms, refs = {}, {}
    for causal in (True, False):
        spans = template.spans(tokens, tokens, ROWS, causal=causal)
        tag = "causal" if causal else "full"
        refs[tag] = spans
        for turns in (None, True):
            tiles = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA, ahead=True, turns=turns)
            assert fwd.logits_ahead(family, tiles, width, jnp.bfloat16, stages=2, training=True)

            def run_one(q, k, v, *, spans=spans, tiles=tiles):
                with _device(interpret=True, target=sm90), _pinned(tiles):
                    return attention_mosaic.forward(q, k, v, spans, residuals=template.Kept.SPLIT,
                                                    interpret=True)[0]

            arms[f"{tag}-{'paired' if turns else 'alone'}"] = (tag, run_one)

    ours, reference = _arms_and_references(arms, refs)
    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, "deferring training forward", seeds=SEEDS)


@INTERPRETS
def test_a_packed_forwards_tile_walking_no_key_is_zero_interpreted():
    """Row 13687: trailing all-padding query tile under deferred schedule writes finite zeros, its inference
    walk's and its anchored training walk's, whose empty walk drains nothing."""
    tokens, padded = 256, 64
    ids = jnp.concatenate([jnp.repeat(jnp.arange(1, 3, dtype=jnp.int32), 96),
                           jnp.zeros(padded, jnp.int32)])[None]
    spans = template.spans(tokens, tokens, ROWS, causal=True, segment_ids=ids)
    tiles = attention_mosaic.Tiles(64, 64, 3, 2, family=WGMMA, ahead=True)
    draw = drawing(tokens, 128)

    def packed(q, k, v):
        with _device(interpret=True), _pinned(tiles):
            return {"inference": attention_mosaic.forward(q, k, v, spans, interpret=True),
                    "training": attention_mosaic.forward(q, k, v, spans, residuals=template.Kept.SPLIT,
                                                         interpret=True)[0]}

    def held(out, _inputs):
        for walked in out.values():
            assert np.isfinite(walked).all() and not np.asarray(walked)[..., tokens - padded:, :, :].any()

    def reference(q, k, v):
        return dict.fromkeys(("inference", "training"), template.reference(q, k, v, spans))

    assert_as_exact(jax.jit(packed), jax.jit(reference), draw, "packed deferred PV", seeds=SEEDS, held=held)


@COMPILES_ON_CPU
def test_deferred_derivation_and_rewalk_invariants():
    """H100 d256 derives deferred without turns, declines `ahead=True` on borrowed keys, and keeps natural
    rewalk tiles independent of pinned `ahead` (row 15201)."""
    from dew.nn.kernels.templates import attention_mosaic_forward as fwd

    tokens = 8192
    spans = template.spans(tokens, tokens, 1, causal=True)
    with generation.assumed("sm90"):
        target = generation.gpu_target("sm90")
        q256 = jax.ShapeDtypeStruct((1, tokens, 16, 256), jnp.bfloat16)
        k256 = jax.ShapeDtypeStruct((1, tokens, 4, 256), jnp.bfloat16)
        op, args = attention_mosaic._forward_call(q256, k256, k256, spans, None, scale=None,
                                                  natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        cfg = op.derived(ba, target)
        assert isinstance(cfg, attention_mosaic.Tiles) and cfg.ahead is True, cfg
        # Its anchored training walk defers at widths 256 and 64 alike, unpinned (`MosaicForward._with_mode`),
        # where its registers hold the deferred weights (`_deferring`): no width refuses it ahead of its
        # compile, which steps a serialized deferred walk down (`_serializes_deferred`).
        trained = op.bind(*args, residuals=template.Kept.SPLIT, interpret=False)
        trained_cfg = op.derived(trained, target)
        assert isinstance(trained_cfg, attention_mosaic.Tiles) and trained_cfg.ahead is True, trained_cfg
        q64, k64 = (jax.ShapeDtypeStruct((1, tokens, heads, 64), jnp.bfloat16) for heads in (16, 4))
        n_op, n_args = attention_mosaic._forward_call(q64, k64, k64, spans, None, scale=None,
                                                      natural=attention_mosaic.NATURAL)
        narrow = n_op.derived(n_op.bind(*n_args, residuals=template.Kept.SPLIT, interpret=False), target)
        assert isinstance(narrow, attention_mosaic.Tiles) and narrow.ahead is True, narrow
        fam = attention_mosaic.bundle_of(cfg, q256.dtype, target=target)
        assert fwd.ring_stages(fam, cfg, tokens) == 2 and not fwd.pairs_turns(fam, cfg)
        assert fwd.pairs_turns(fam, dataclasses.replace(cfg, turns=True))

        b_op, b_args = attention_mosaic._forward_call(q256, k256, k256, spans, None, scale=None,
                                                      natural=attention_mosaic.NATURAL, in_key=True)
        b_ba = b_op.bind(*b_args, residuals=template.Kept.NONE, interpret=False)
        pin = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA)
        comp = b_op.completed(b_ba, pin)
        assert (isinstance(comp, attention_mosaic.Tiles) and comp.ahead is None
                and b_op.legal(b_ba, comp, target))
        b_cfg = b_op.derived(b_ba, target)
        assert isinstance(b_cfg, attention_mosaic.Tiles) and b_cfg.ahead is None
        forced = b_op.completed(b_ba, dataclasses.replace(pin, ahead=True))
        assert isinstance(forced, attention_mosaic.Tiles) and not b_op.legal(b_ba, forced, target)

        spans2 = template.spans(tokens, tokens, 2, causal=True)
        # A walk's natural rewalk alike deferred or not, under the accurate forms, whose 16-bit walks rewalk.
        for width, block_k in ((64, 256), (128, 128)):
            q = jax.ShapeDtypeStruct((2, tokens, 32, width), jnp.bfloat16)
            k = jax.ShapeDtypeStruct((2, tokens, 8, width), jnp.bfloat16)
            with generation.run_precision(Numerics(forms="accurate")):
                r_op, r_args = attention_mosaic._forward_call(q, k, k, spans2, None, scale=None,
                                                              natural=attention_mosaic.NATURAL)
            r_ba = r_op.bind(*r_args, residuals=template.Kept.NONE, interpret=False)
            walks = [r_op.completed(r_ba, attention_mosaic.Tiles(
                64, block_k, 3, 2, family=WGMMA, ahead=ahead))
                     for ahead in (None, True, False)]
            tiles = [w for w in walks if isinstance(w, attention_mosaic.Tiles)]
            rewalks = {(w.relaunch_k, w.relaunch_consumers, w.relaunch_columns) for w in tiles}
            assert len(tiles) == 3 and len(rewalks) == 1 and tiles[0].relaunch_k is not None, walks
