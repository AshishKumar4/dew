"""The Mosaic mainloop's launches as Dew's FLOP count reads them: each states its hardware work, counted
from its kernel's emission, and declares the model's share of it (`instrumentation`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from test_attention_mosaic import WGMMA, _pinned

from dew.nn.kernels import generation
from dew.nn.kernels.templates import attention as template, attention_algebra, attention_mosaic, product
from dew.nn.kernels.templates.attention_mosaic_program import TileWalk, stated
from dew.nn.kernels.templates.cost import SegmentSteps

pytestmark = pytest.mark.kernel


def _counted(fn, *arrays, generation_name: str = "sm90") -> tuple[float, float]:
    """The model's share of the Mosaic launches' work `fn` lowers for a GPU of `generation_name` (an H100's)
    each declares (`instrumentation.MODEL_FLOPS`) and the hardware's work each states (its cost estimate), as
    the lowered program's structured reader reads them (`lowered.kernel_launches`, each launch times the calls
    a call of the program makes)."""
    from dew.nn.kernels.lowered import kernel_launches

    # Lowered deviceless for the GPU whatever the host, so a GPU host of another generation lowers no TMA of
    # its own.
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), generation_name)
    with generation.assumed(generation_name), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(fn).trace(*arrays).lower(lowering_platforms=("cuda",))
    launches = [(call, times) for call, times in kernel_launches(lowered) if call.kind == "mosaic_gpu"]
    assert launches and all(call.flops is not None and call.model_flops is not None for call, _ in launches)
    return (sum((call.model_flops or 0.0) * times for call, times in launches),
            sum((call.flops or 0.0) * times for call, times in launches))


@pytest.mark.parametrize("causal, queries, keys, pairs", [
    (True, 256, 256, 256 * 257 // 2), (True, 128, 256, 128 * 129 // 2),
    (True, 256, 128, 128 * 129 // 2 + 128 * 128), (True, 64, 192, 64 * 65 // 2),
    (False, 256, 256, 256 * 256), (False, 64, 192, 64 * 192)],
    ids=["causal", "causal-fewer-queries", "causal-more-queries", "causal-padded", "full", "full-padded"])
def test_the_mosaic_launches_state_the_models_attention_flops(causal, queries, keys, pairs):
    """A bf16 call's plain forward, training forward and backward through the Mosaic mainloop, each lowered
    for an H100: every launch states its hardware work, counted from its kernel's emission
    (`emission.costed`), which Dew's FLOP count reads to size it (`instrumentation._stated_flops`: no launch
    unsized), and declares the model's share of it; together the model's are the library's fused
    attention's own count, a multiply-add a
    reached pair, head and product column (a causal call's `pairs` each query's keys up to its own place,
    written out: the first key aligned to the first query, as the mainloop masks them): the forward's two
    products, the training forward's two and the backward's four (`instrumentation._fused_attention_flops`).
    The hardware's work is every tile its walk issues, whole: each 64 by 64 tile holding a reached pair over
    the padded rows (a padded consumer's and a causal diagonal tile's masked half computed with the rest, as
    an H100's tensor-pipe counts read them, row 3948's receipt), and one recomputed `Q K^T` more in the
    training forward and in the backward; a rerun (the fold's natural walk) adds none. The launches' own
    statements are read."""
    from dew.telemetry.instrumentation import hlo_flops

    rows, heads, kv_heads, width = 1, 4, 2, 64
    query = jax.ShapeDtypeStruct((rows, queries, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), jnp.bfloat16)
    spans = template.spans(queries, keys, rows, causal=causal)
    forward = 2 * rows * heads * pairs * (width + width)
    # The 64 by 64 tiles the pinned launches walk that hold a pair a causal call reaches (a key at or before
    # its query), each computed whole, over the queries padded to a program's two consumers' rows (a padded
    # consumer walks its keys as a real one does) and the call's keys: the keys pad to two tiles too, a tile
    # wholly past them walked by none.
    block, consumers = 64, 2
    padded = -(-queries // (consumers * block)) * consumers * block
    walked = sum(block * block for first_q in range(0, padded, block) for first_k in range(0, keys, block)
                 if not causal or first_k < first_q + block)
    issued = 2 * rows * heads * walked * (width + width)
    # The backward's key blocks read the query tiles holding any query alone (`attention_mosaic_program.
    # read_tiles`): a tile wholly padding none.
    read = sum(block * block for first_q in range(0, queries, block) for first_k in range(0, keys, block)
               if not causal or first_k < first_q + block)
    backward_issued = 2 * rows * heads * read * (width + width)

    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")

    def trained(query, key, value):
        return attention_mosaic.forward(query, key, value, spans, residuals=template.Kept.SPLIT)

    with generation.assumed("sm90"):
        residuals = jax.eval_shape(trained, query, key, key)[1:]

    def backward(query, key, value, dout, residuals):
        return attention_mosaic.backward(query, key, value, spans, None, dout, residuals=residuals)

    # The training forward recomputes its walk's `Q K^T`; the fast backward its `S` beside its four.
    product = issued // 2
    pins = (attention_mosaic.Tiles(block, block, 2, consumers, family=WGMMA),
            attention_mosaic.BackwardTiles(block, block, 2, consumers, fused=True, family=WGMMA))
    with _pinned(*pins):
        plain = _counted(lambda q, k, v: attention_mosaic.forward(q, k, v, spans), query, key, key)
    assert plain == (forward, issued)
    # A forward whose launches walk its value columns a block apiece: each recomputes `Q K^T`, which the
    # model owns once. The blocks' launches are one kernel called once a block, as the step's FLOP count
    # weighs it (`hlo_flops`, against the whole walk's count).
    def weighed(fn):
        with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
            found = hlo_flops(jax.jit(fn).trace(query, key, key).lower(lowering_platforms=("cuda",))
                              .as_text(dialect="hlo"))
        assert found is not None
        return found.model, found.hardware

    with _pinned(*pins):
        whole = weighed(lambda q, k, v: attention_mosaic.forward(q, k, v, spans))
    with _pinned(attention_mosaic.Tiles(block, block, 2, consumers, family=WGMMA, columns=width // 2)):
        blocked = weighed(lambda q, k, v: attention_mosaic.forward(q, k, v, spans))
    assert blocked == (whole[0], whole[1] + product)
    with _pinned(*pins):
        assert _counted(trained, query, key, key) == (forward, issued + product)
        assert _counted(backward, query, key, key, query, residuals) == (
            2 * forward, 2 * backward_issued + backward_issued // 2)


def test_a_common_walk_states_every_tile_each_holder_walks():
    """The fast backward's one launch fed by its consumers (`wgmma.fed`, a program two key blocks, each
    consumer walking every query tile either block is read by, `Family.walk_own`) over a causal call of 128
    queries and 192 keys, its keys padded to 256, lowered for an H100: the launch states the tiles each
    consumer walks (`attention_mosaic_program.walks`), one its own keys are not seen by too. The first
    program's consumers walk both 64-row query tiles each, the second keys' tile read by the second alone;
    the second program's none, its first keys past every query's and its second past the keys."""
    rows, heads, width, block = 1, 2, 64, 64
    query = jax.ShapeDtypeStruct((rows, 128, heads, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((rows, 192, heads, width), jnp.bfloat16)
    spans = template.spans(128, 192, rows, causal=True)
    with generation.assumed("sm90"):
        residuals = jax.eval_shape(lambda q, k, v: attention_mosaic.forward(
            q, k, v, spans, residuals=template.Kept.SPLIT), query, key, key)[1:]

    def backward(query, key, value, dout, residuals):
        return attention_mosaic.backward(query, key, value, spans, None, dout, residuals=residuals)

    # The backward's five products (`S` recomputed, dP's, dV's, dK's and dQ's) over four tiles where each
    # consumer walked its own keys' readers alone: three.
    walked, pairs = 4 * block * block, 128 * 129 // 2
    with _pinned(backward=attention_mosaic.BackwardTiles(block, block, 2, 2, fused=True, family="wgmma.fed")):
        assert _counted(backward, query, key, key, query, residuals) == (
            2 * rows * heads * pairs * 4 * width, 2 * rows * heads * walked * 5 * width)


@pytest.mark.parametrize(("queries", "consumers", "whole"),
                         [(256, 1, 6), (192, 1, 3), (256, 2, 6)],
                         ids=["causal", "padded-queries", "paired"])
def test_a_segmented_causal_walk_states_the_share_of_its_steps_it_sees_whole(queries, consumers, whole):
    """A causal forward whose query blocks walk the key tiles they see whole in a loop apart from their
    masked ones (`_Program.segmented`) states each segment's share of its steps (`cost.Stated.segments`, row
    14308): 256 queries over 256 keys at 64 by 64 walk 1, 2, 3 and 4 tiles a block, 0, 1, 2 and 3 of them
    whole, alike two consumers a program; 192 queries padded to 256, whose last block holds padding rows,
    walk the same tiles and see none of that block's whole. An unsegmented walk states none."""
    spec = attention_algebra.Forward("causal", 256, ids=False, scale=0.125,
                                     queries=None if queries == 256 else queries)
    walk = TileWalk((256, 256), (64, 64), consumers)
    segmented = stated(spec, 2, 4, tile_walk=walk, segmented=True)
    # Aggregate over two rows and four heads, not an equal split across all warpgroups.
    assert segmented.segments == SegmentSteps((8 * whole, 8 * (10 - whole)))
    assert segmented.segment_shares == (whole / 10, (10 - whole) / 10)
    assert stated(spec, 2, 4, tile_walk=walk).segments is None


@pytest.mark.parametrize(("form", "longest"), [("causal", 8 + 6 + 2), ("full", 3 * 8)])
def test_a_persistent_walk_states_each_tile_it_visits_and_its_longest_programs_visits(form, longest):
    """A persistent forward's launch (`attention_mosaic_launch._persisted`) of three programs over a row's two
    heads of 512 queries in four pairs of 64-row blocks, 64-key tiles: its programs visit the eight tiles in
    turn, a tile each head, a causal call's longest first (each pair streaming 8, 6, 4 and 2 key tiles, a
    full call's 8), so the first program's visits stream 8, 6 and 2 (a full call's three 8s), its span; each
    tile's own work counted at its visit (`Stated.tiles`), and its steps those of a program a tile."""
    spec = attention_algebra.Forward(form, 512, ids=False, scale=0.125)
    walk = TileWalk((512, 512), (64, 64), 2)
    plain, persisted = stated(spec, 1, 2, tile_walk=walk), stated(spec, 1, 2, tile_walk=walk, programs=3)
    assert (persisted.steps, persisted.longest, persisted.tiles) == (plain.steps, longest, 8)
    assert (plain.longest, plain.tiles) == (8, None)


def test_an_fp32_forwards_launch_states_its_logical_calls_walk_and_model():
    """An fp32 forward's launch (at the default precision, which alone takes its parts) walks its operands'
    bf16 parts stacked along the batch (`MosaicForward.parts`), its grid the logical batch's and each step
    issuing every pair of parts' products (`product.terms`): at one tile it states its logical call's
    steps, the bf16 call's six times over in hardware work, and the model's FLOPs of its logical call, the
    bf16 call's, where counted at the stacked batch both were its parts' count times as many."""
    rows, heads, kv_heads, width, tokens = 1, 4, 2, 64, 256
    spans = template.spans(tokens, tokens, rows, causal=True)

    def forward(query, key, value):
        return attention_mosaic.forward(query, key, value, spans)

    def counted(dtype):
        query = jax.ShapeDtypeStruct((rows, tokens, heads, width), dtype)
        key = jax.ShapeDtypeStruct((rows, tokens, kv_heads, width), dtype)
        pinned = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA)
        with jax.default_matmul_precision("default"), _pinned(pinned):
            return _counted(forward, query, key, key)

    (model, hardware), (model_fp32, hardware_fp32) = counted(jnp.bfloat16), counted(jnp.float32)
    parts = product.bf16_part_count(accurate=True)
    assert model == model_fp32 == 2 * rows * heads * (tokens * (tokens + 1) // 2) * 2 * width
    assert hardware_fp32 == len(product.terms(parts, parts)) * hardware


@pytest.mark.parametrize(("generation_name", "pinned", "added"), [
    ("sm100", "placed", 1),
    ("sm90", attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, family=WGMMA), 2)],
    ids=["b200-placed", "h100"])
def test_a_fused_backwards_reduced_dq_grows_with_the_tiles_its_walk_takes(generation_name, pinned, added):
    """The fused backward's dQ added by TMA reductions: its launch's reduced bytes (`Work.bulk_reductions`,
    counted from its kernel's emission) one fp32 tile of 64 queries a walked step a key block of 128 (a
    B200's placed walk's one block a program, its reducer warps' adds; an H100's two consumers each its own
    64 keys'), over a full call of 256 and of 512 tokens, four heads 64 wide (each its own
    keys, so dK and dV are stored, not added): the bytes grow with the tiles the walk takes (row 14303: the
    placed reducer's loop counted its adds once a program, whatever its walk took)."""
    from test_attention_placed import KEYS_TILES

    from dew.nn import programs
    from dew.nn.kernels.templates import emission

    config = KEYS_TILES["fused"] if pinned == "placed" else pinned
    width, heads = 64, 4

    def reduced(tokens: int) -> float:
        spans = template.spans(tokens, tokens, 1)
        query = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.bfloat16)
        with generation.assumed(generation_name), _pinned(backward=config):
            residuals = tuple(jax.eval_shape(lambda q, k, v: attention_mosaic.forward(
                q, k, v, spans, residuals=template.Kept.SPLIT), query, query, query)[1:])
            traced = jax.make_jaxpr(lambda q, d, r: attention_mosaic.backward(
                q, q, q, spans, None, d, residuals=r, accurate=False))(query, query, residuals)
        works = [work for equation in programs.equations(traced.jaxpr)
                 if equation.primitive in programs.NATIVE_KERNELS
                 and (work := emission.work_of(equation)) is not None]
        assert works
        return sum(work.bulk_reductions for work in works)

    for tokens in (256, 512):
        blocks, steps = heads * tokens // 128, tokens // 64
        assert reduced(tokens) == blocks * steps * added * 64 * width * 4, tokens

