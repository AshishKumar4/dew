"""Residual reads across decoder, diffusion and spatial transformer loops."""

import contextlib
import dataclasses
import functools
import json
import math
import re
import zlib
from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_store import ShapedAlike
from flax import linen as nn
from model_support import (
    TINY_DECODER,
    assert_leaves_equal,
    attending,
    decode_steps,
    model_draw,
    prefixes_forward,
)
from reference_error import as_given, assert_as_exact, dew_path

from dew._records import JSON
from dew.nn.attention_blocks import BasicTransformerBlock, Stage
from dew.nn.attention_residuals import ReadTables, anchored_departure
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.dit import SimpleDiT
from dew.nn.backbones.looping import refined_point
from dew.nn.backbones.unet import Unet
from dew.nn.backbones.unet_condition import UNet2DCondition, UNetStage
from dew.nn.cross_pass import CrossPass
from dew.nn.inputs import DenoisingCondition
from dew.nn.pass_rules import (
    CrossPassMemory,
    MemoryBank,
    PassReads,
    ResidualReads,
    TimedStep,
    TimeReads,
    evaluation_plan,
    knot_weights,
    walk,
)
from dew.nn.protocols import REFINEMENT
from dew.registry import from_record, to_record

VOCAB = 37


def decoder(loop: Loop | None) -> CausalTransformer:
    """A two-layer decoder 32 wide over `loop`."""
    return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False, "loop": loop})


def ids(rows: int = 2, length: int = 12, seed: int = 0) -> jax.Array:
    return jax.random.randint(jax.random.key(seed), (rows, length), 0, VOCAB)


READS = ("loop_read_", "loop_shift", "loop_step_gate", "loop_memory")
"""The names a loop's residual reads are stored under, wherever the looped stack lies."""


def moved_reads(variables, seed: int):
    def drawn(tree, key):
        return jax.tree.map(lambda leaf: 0.5 * jax.random.normal(key, leaf.shape, leaf.dtype), tree)

    def moved(tree, key):
        if not isinstance(tree, dict):
            return tree
        keys = {name: jax.random.fold_in(key, index) for index, name in enumerate(sorted(tree))}
        return {name: drawn(value, keys[name]) if name.startswith(READS) else moved(value, keys[name])
                for name, value in tree.items()}
    return {**variables, "params": moved(variables["params"], jax.random.key(seed))}


def moved_draw(model):
    """A check-1 draw of a looped `model`'s arms: seed `seed`'s variables, its reads drawn away from their
    starts (`moved_reads`), and its token ids; every draw's variables of one compiled init, where an eager one
    dispatches each primitive of a loop's init apart at every draw (row 19296)."""
    init = jax.jit(model.init)
    return lambda seed: (moved_reads(init(jax.random.key(seed), ids(seed=seed)), seed), ids(seed=seed))


def reached(model, variables, params, tokens, name: str) -> bool:
    """Whether a step's gradient of `model`'s squared logits over `tokens` at `params` (beside `variables`'
    other collections) reaches some leaf under a key starting with `name`, nonzero."""
    def loss(params):
        logits = jnp.asarray(model.apply({**variables, "params": params}, tokens), jnp.float32)
        return jnp.sum(jnp.square(logits))

    grads = jax.tree_util.tree_flatten_with_path(jax.grad(loss)(params))[0]
    leaves = [leaf for path, leaf in grads
              if any(str(getattr(key, "key", "")).startswith(name) for key in path)]
    return bool(leaves) and any(np.any(np.asarray(leaf) != 0) for leaf in leaves)


def without_reads(variables):
    def kept(tree):
        return ({name: kept(value) for name, value in tree.items() if not name.startswith(READS)}
                if isinstance(tree, dict) else tree)
    return kept(variables)


def test_each_sampler_walks_the_flow_by_its_own_rule():
    first = np.array([0.0, 1.0])
    asked = []

    def field(index, evaluation, point):
        asked.append((evaluation.tau, point))
        return first + (evaluation.tau - point)

    euler_first = first + 0.5 * (0.0 - first)
    np.testing.assert_array_equal(walk(evaluation_plan("euler", 3), first, field),
                                  euler_first + 0.5 * (0.5 - euler_first))
    asked.clear()
    slope = 0.0 - first
    np.testing.assert_array_equal(walk(evaluation_plan("heun", 3), first, field),
                                  first + 0.5 * (slope + (1.0 - (first + slope))))
    assert [tau for tau, _ in asked] == [0.0, 1.0]
    np.testing.assert_array_equal(asked[1][1], first + slope)
    asked.clear()
    walk(evaluation_plan("rising", 4), first, field)
    second = first + (0.0 - first)
    np.testing.assert_array_equal(asked[1][1], 0.5 * first + 0.5 * second)
    assert [tau for tau, _ in asked] == [0.0, 0.5, 1.0]


def test_a_host_walk_computes_in_its_offsets_own_float64():
    first = np.array([1.0 + 2.0**-40, -3.0])
    asked = []

    def field(index, evaluation, point):
        asked.append(point)
        return point + 2.0**-41

    ended = walk(evaluation_plan("euler", 3), first, field)
    stepped = first + 0.5 * ((first + 2.0**-41) - first)
    np.testing.assert_array_equal(asked[0], first)
    np.testing.assert_array_equal(asked[1], stepped)
    np.testing.assert_array_equal(ended, stepped + 0.5 * ((stepped + 2.0**-41) - first))


def refined_estimate(looped, variables, tokens, *, forward: bool):
    """A walk's estimate at τ = 0.25: asked of its forward (`loop_refining`), or its refined query from the
    point `refined_point` forms between the walk's ends."""
    walk = looped.apply(variables, tokens, loop_refining=0.25 if forward else None,
                        mutable=[REFINEMENT])[1][REFINEMENT]
    if forward:
        return walk["estimate"][0]
    point = refined_point(walk["first"][0], walk["last"][0], jnp.full(tokens.shape, 0.25))
    return looped.apply(variables, walk["anchor"][0], point, 0.25, tokens, method="refined")


def test_a_residual_read_loop_refuses_what_moves_or_skips_its_evaluations():
    by_pass, by_time = ResidualReads(1, PassReads(3)), ResidualReads(1, TimeReads(3))
    for steps, rule, fields in ((3, by_pass, {"implicit": True}), (3, by_pass, {"shared_cache": True}),
                                (4, by_pass, {}), (3, by_pass, {"sampler": "rising"}),
                                (4, by_time, {"sampler": "heun"}),
                                (3, dataclasses.replace(by_time, core_read=True), {"sampler": "heun"}),
                                (3, dataclasses.replace(by_time, core_read=True), {"sampler": "euler"})):
        with pytest.raises(ValueError):
            Loop(steps, step_norm=False, rule=rule, **fields)
    with pytest.raises(ValueError):
        ResidualReads(3, PassReads(3)).sub_blocks((0, 2))
    for rule, mutable in ((by_pass, [REFINEMENT]), (by_time, [])):
        model, tokens = decoder(Loop(3, step_norm=False, rule=rule)), ids()
        with pytest.raises(ValueError):
            model.apply(model.init(jax.random.key(0), tokens), tokens, loop_refining=0.5, mutable=mutable)
    widened = _middle(Loop(2, step_norm=False, rule=by_time), depths=(16, 32))
    with pytest.raises(ValueError):
        widened.init(jax.random.key(0), jnp.zeros((1, 8, 8, 4)), jnp.zeros((1,)))


def test_a_residual_read_loop_of_one_pass_is_its_decoder_whatever_its_reads():
    from dew.nn.sharding import boxed, boxed_axes
    from dew.optim import muon_weight_dimension_numbers

    rule = ResidualReads(1, TimeReads(3, anchor_shift=True, shortcut=True), previous_weight=0.5,
                         adapter_rank=4, memory_lanes=2, step_gate=True)
    loop = Loop(1, step_norm=False, rule=rule, sampler="spread", horizon=5)
    looped, tokens = decoder(from_record(Loop, to_record(loop, Loop))), ids(length=4)
    variables = looped.init(jax.random.key(0), tokens)
    plain = decoder(None).apply(without_reads(variables), tokens)
    np.testing.assert_array_equal(looped.apply(variables, tokens), plain)
    moved = moved_reads(variables, 1)
    np.testing.assert_array_equal(looped.apply(moved, tokens), plain)
    with boxed(boxed_axes(variables["params"])):
        axes = muon_weight_dimension_numbers(nn.unbox(variables["params"]))
    for side in ("adapter_a", "adapter_b"):
        spec = axes["loop_read_0"][side]
        assert spec.reduction_axis == (1,) and spec.output_axis == (2,)
    assert not jax.tree.leaves((axes["loop_step_gate"], axes["loop_memory"]))

    many = looped.with_passes(5).clone(dtype=jnp.bfloat16, residual_in_fp32=False)

    @jax.jit
    def counted(variables, tokens, count):
        return many.apply(variables, tokens, loop_passes=count, mutable=[REFINEMENT])[1][REFINEMENT]

    with jax.enable_x64(new_val=True):
        initial, middle, four, end = (counted(moved, tokens, jnp.int32(k)) for k in (1, 3, 4, 5))
    jax.tree.map(np.testing.assert_array_equal, initial["first"][0], initial["last"][0])
    # The midpoint's time is where the walk stands with it (row 16703): of a spread walk's times 0, 1/3, 2/3
    # and 1, at four passes the time the pass after it reads it at, never the first's 0; and a three-pass
    # Heun walk's midpoint, after its first stage, which moves no state, the state's own 0, never the 1
    # its trial point is read at.
    assert (four["mid_time"][0], end["mid_time"][0]) == (np.float32(1 / 3), np.float32(2 / 3))
    assert "estimates" not in end
    three = looped.with_passes(3)
    heun = three.clone(loop=dataclasses.replace(three.loop, sampler="heun", horizon=None))
    stepped = heun.apply(moved, tokens, mutable=[REFINEMENT])[1][REFINEMENT]
    assert (stepped["mid_step"][0], stepped["mid_time"][0]) == (1, np.float32(0))
    fixed = many.apply(moved, tokens, mutable=[REFINEMENT])[1][REFINEMENT]
    # Each point whole: its offsets, its memory's lanes and the total they move toward.
    jax.tree.map(lambda mid, history: np.testing.assert_array_equal(mid, history[1]), fixed["mid"][0],
                 fixed["estimates"][0])
    jax.tree.map(np.testing.assert_array_equal, end["mid"][0], middle["last"][0])
    start = end["mid"][0]
    assert isinstance(start, MemoryBank)

    def query(step):
        updated = many.apply(moved, end["anchor"][0], start, TimedStep(0.5, step), tokens, method="refined")
        assert isinstance(updated, MemoryBank)
        return updated

    split = query(jnp.zeros(tokens.shape).at[1].set(1.0))
    zero, one = (query(jnp.full(tokens.shape, h)) for h in (0.0, 1.0))
    for row, same in enumerate((zero, one)):
        np.testing.assert_array_equal(split.point[:, row], same.point[:, row])
        np.testing.assert_array_equal(split.lanes[:, row], same.lanes[:, row])
    assert not np.array_equal(zero.point, one.point)


def test_a_multi_stream_decoders_reads_weigh_each_rows_streams_at_its_own_time():
    """Hyper-connections' four streams `[B, S, M, D]` under a residual-read loop of time reads that shift
    the anchor, gate each step and keep memory lanes (row 16547): every read's weights, a row's
    `[B, 1, rows]` or a token's `[B, S, rows]`, weigh that row's streams alone, so each row's refined query
    at its own time is the query of every row at that time, bit for bit, its point and its lanes; a walk's
    forward estimate at τ is its refined query from the point `refined_point` forms between its streams'
    ends; its exits leave the streams collapsed to the one residual the head reads; and its loss trains
    every read. Streams over a range of layers that crosses the block's edge, which a state of the block
    would hold and its next not, are refused."""
    from dew.nn.hyper_connections import HyperConnections

    streams = HyperConnections(hc_mult=4)
    rule = ResidualReads(1, TimeReads(3, anchor_shift=True, shortcut=True), previous_weight=0.5,
                         adapter_rank=4, memory_lanes=2, step_gate=True)
    looped = decoder(Loop(3, step_norm=False, rule=rule, sampler="spread", horizon=5)).clone(
        hyper_connections=streams)
    tokens = ids(length=6)
    variables = moved_reads(looped.init(jax.random.key(0), tokens), 3)
    logits, sown = looped.apply(variables, tokens, mutable=[REFINEMENT])
    walk = sown[REFINEMENT]
    anchor = jnp.asarray(walk["anchor"][0])
    assert anchor.shape == (*tokens.shape, streams.hc_mult, looped.emb_features)
    assert jnp.shape(logits) == (*tokens.shape, VOCAB) and np.isfinite(np.asarray(logits)).all()
    start = walk["last"][0]
    assert isinstance(start, MemoryBank)

    def query(tau) -> MemoryBank:
        updated = looped.apply(variables, anchor, start, tau, tokens, method="refined")
        assert isinstance(updated, MemoryBank)
        return updated

    # A row's time `[B]`, which its weights read as `[B, 1, rows]`, and a token's `[B, S]`, as `[B, S, rows]`.
    for shape in ((2,), tokens.shape):
        queried = query(TimedStep(jnp.zeros(shape).at[1].set(0.75), 0.5))
        for row, tau in enumerate((0.0, 0.75)):
            same = query(TimedStep(jnp.full(shape, tau), 0.5))
            np.testing.assert_array_equal(queried.point[:, row], same.point[:, row])
            np.testing.assert_array_equal(queried.lanes[:, row], same.lanes[:, row])

    gradients = jax.grad(lambda params: jnp.sum(looped.apply({**variables, "params": params}, tokens)))(
        variables["params"])
    for name in ("loop_read_0", "loop_shift", "loop_step_gate", "loop_memory"):
        leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(gradients[name])]
        assert all(np.isfinite(leaf).all() for leaf in leaves) and any(leaf.any() for leaf in leaves), name

    crossing = decoder(Loop(2, layers=(1, 3), step_norm=False, rule=ResidualReads(1, TimeReads(3)))).clone(
        num_layers=3, hyper_connections=HyperConnections(hc_mult=4, hc_layers=(0, 2)))
    with pytest.raises(ValueError):
        crossing.init(jax.random.key(0), tokens)

    exiting = decoder(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3)), exits=True)).clone(
        hyper_connections=streams)
    held = moved_reads(exiting.init(jax.random.key(1), tokens), 4)
    _, exits = exiting.apply(held, tokens, mutable=["exits"])
    assert [jnp.shape(state) for state in exits["exits"]["states"]] == [(*tokens.shape, exiting.emb_features)]

    np.testing.assert_array_equal(refined_estimate(exiting, held, tokens, forward=True),
                                  refined_estimate(exiting, held, tokens, forward=False))


def _streamed_memory_loop() -> CausalTransformer:
    """Hyper-connections' four streams under a residual-read loop of three passes keeping two memory lanes:
    each site's comb and each pass's lane mixing a softmax normalized by Sinkhorn's sums
    (`hyper_connections.softmax_sinkhorn`), each pass's lanes blended toward its total
    (`pass_rules._blended_lanes`)."""
    from dew.nn.hyper_connections import HyperConnections

    rule = ResidualReads(1, TimeReads(3, anchor_shift=True, shortcut=True), previous_weight=0.5,
                         adapter_rank=4, memory_lanes=2, step_gate=True)
    return decoder(Loop(3, step_norm=False, rule=rule)).clone(hyper_connections=HyperConnections(hc_mult=4))


FUSED_MIXES = {"sinkhorn": "pallas", "memory_blend": "pallas"}
"""The fused Sinkhorn normalization's and memory blend's launches chosen (`norm_swiglu.softmax_sinkhorn`,
`norm_swiglu.memory_blend`), named so a test's route is theirs whatever its selectors would take."""


def _stepped(model):
    """`model`'s logits and every variable's gradient under a cotangent, a step's forward and reverse."""
    from reference_error import with_gradients

    def run(variables, tokens, cotangent):
        return with_gradients(lambda variables: model.apply(variables, tokens))(variables, cotangent)
    return run


@pytest.mark.parametrize("rows", [1, 2], ids=["one device", "rows split by a data axis"])
def test_a_streamed_memory_loops_step_runs_its_sinkhorns_and_blend_as_their_launches_where_chosen(rows):
    """The streamed memory loop's step (`_streamed_memory_loop`), lowered for H100s with the fused launches
    chosen (`FUSED_MIXES`) and the fused RMS norm with them, on one device and on an automatic data axis
    splitting its rows, runs each comb and lane mixing as the Sinkhorn launch, each pass's lanes' blend as the
    blend's and its depth reads' unweighted norms as the norm's, forward and reverse: the sites ask their
    selectors with their logits', totals' and sources' logical axes (`sharding.residual_axes`), by which each
    launch runs on its shard's rows, where the selectors refused an unnamed placement on the data axis
    (row 16776; the reads' norms after it)."""
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for

    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_calls

    looped, tokens = _streamed_memory_loop(), ids(length=6)
    variables = jax.eval_shape(looped.init, jax.random.key(0), tokens)
    specs = (variables, jax.ShapeDtypeStruct(tokens.shape, tokens.dtype),
             jax.ShapeDtypeStruct((*tokens.shape, VOCAB), jnp.float32))
    placed = None if rows == 1 else Expected((("data", rows),), (None, PartitionSpec("data"),
                                                                 PartitionSpec("data")), frozenset())
    with generation.assumed("sm90"), generation.chosen(**FUSED_MIXES, rms_norm="pallas"):
        lowered = lowered_for(_stepped(looped), specs, "sm90", placed)
        names = [call.name for call in kernel_calls(lowered, unrun=True)]
    launches = ("sinkhorn_forward", "sinkhorn_backward", "memory_blend_forward", "memory_blend_backward",
                "rms_norm_forward")
    assert all(any(launch in name for name in names) for launch in launches), names


@pytest.mark.gpu(reason="the fused Sinkhorn and blend launches, Pallas Triton kernels, on a GPU")
def test_a_streamed_memory_loops_fused_sinkhorns_and_blend_are_as_exact_as_xlas():
    """The streamed memory loop (`_streamed_memory_loop`) run with the fused launches chosen
    (`FUSED_MIXES`): its logits and every parameter's gradient are as exact as XLA's arithmetic gives them
    (check 1, against the float64 decoder)."""
    from dew.nn.kernels.generation import chosen

    looped = _streamed_memory_loop()
    init = jax.jit(looped.init)

    def draw(seed):
        tokens = ids(length=6, seed=seed)
        cotangent = jax.random.normal(jax.random.key(seed + 1), (*tokens.shape, VOCAB))
        return moved_reads(init(jax.random.key(seed), tokens), seed), tokens, cotangent

    held = jax.jit(_stepped(looped))

    def fused(*drawn):
        with chosen(**FUSED_MIXES):
            return held(*drawn)

    assert_as_exact(fused, dew_path(jax.jit(_stepped(looped))), ShapedAlike(draw),
                    "a streamed memory loop's fused launches", seeds=8,
                    truth_fn=jax.jit(_stepped(looped.clone(dtype=jnp.float64))))


@pytest.mark.parametrize("block, layers", [(1, None), (4, None), (4, (4, 8))],
                         ids=["a read a layer", "sub-blocks one scan", "a sub-block's reads one bank"])
def test_a_bf16_reads_launch_hands_on_its_stream_in_the_streams_dtype(block, layers):
    """A bf16 residual-read loop's training step, its stream in bf16: each read's launch adds its departure to
    the stream inside it and hands the stream on in bf16 (`attention_residuals.AppliedShift`), wherever the
    read runs: a read a layer (`DepthAttention.shifted`), a pass's sub-blocks one scan (`PeriodReads`), a
    sub-block's later layers one bank (`ReadBank`). A launch handing out the float32 departure wrote a wide
    copy of the stream for the add to read back, each later pass's every layer, and the shift held across
    the layer another, which the add then wrote: twice the stream's bytes, twice over. A launch reading no
    stream (a constant the reverse of a scan keeps, of no operand) hands none on."""
    from jax.core import ShapedArray

    from dew.nn.derivative_kinds import KernelGlue, marked_call_p
    from dew.nn.programs import equations

    rule = ResidualReads(block, TimeReads(3), adapter_rank=4)
    looped = decoder(Loop(3, layers=layers, step_norm=False, rule=rule)).clone(
        num_layers=8, emb_features=96, dtype=jnp.bfloat16, residual_in_fp32=False)
    tokens = ids(length=12)
    tree = jax.eval_shape(looped.init, jax.random.key(0), tokens)

    def loss(params):
        return jnp.sum(looped.apply({**tree, "params": params}, tokens, train=True))

    def launched(equation) -> bool:
        kind = equation.params.get("kind")
        return (equation.primitive is marked_call_p and isinstance(kind, KernelGlue)
                and kind.declared is not None
                and kind.declared.contract == "test_a_bound_launch_holds_every_order")

    stream = (*tokens.shape, looped.emb_features)

    def streams(atoms, dtype=None):
        return any(isinstance(atom.aval, ShapedArray) and atom.aval.shape == stream
                   and (dtype is None or atom.aval.dtype == dtype) for atom in atoms)

    launches = [equation for equation in equations(jax.make_jaxpr(jax.grad(loss))(tree["params"]).jaxpr)
                if launched(equation) and streams(equation.invars)]
    assert launches
    wide = [equation.params["kind"].declared.meaning for equation in launches
            if streams(equation.outvars, jnp.float32)]
    assert not wide, wide


WATCHED_READS = {"one later pass alone": (2, False, None), "later passes one scan": (3, False, None),
                 "a feed-forward's read, one later pass": (2, True, None),
                 "a feed-forward's read under its layers' checkpoint": (3, True, "full")}


@pytest.mark.parametrize("case", list(WATCHED_READS))
def test_a_watched_read_site_reports_its_read(case):
    """A residual-read loop's read sites watched by name (`inspection.watching`, a trainer's
    `Inspection(modules=("loop_read_*",))`): its later passes, traced alone (`_Passes.form`'s `unrolled`,
    as a loop's one later pass is) or under one scan of them, which carries the watch's reports as it
    carries captured intermediates (`_Passes.pass_stack`; row 17096: Flax refused a sow into the collection
    it broadcast), report each read through the site's own call, which a watch intercepts, though its shift
    is otherwise one launch with the read (`DepthAttention.shifted`); and where its sublayers read apart
    (`ResidualReads.sublayers`), each feed-forward's read too, which its layer takes past its mixer
    (`PassRead.departure`), under its layers' checkpoint (`RematPolicy`) or not (row 17114)."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.inspection import INSPECTED, watching

    steps, sublayers, rung = WATCHED_READS[case]
    rule = ResidualReads(1, TimeReads(3), sublayers=sublayers)
    looped = decoder(Loop(steps, step_norm=False, rule=rule))
    looped = looped if rung is None else looped.clone(remat=REMAT_POLICIES[rung])
    tokens = ids()
    variables = looped.init(jax.random.key(0), tokens)
    with watching(("loop_read_*",)):
        _, sown = looped.apply(variables, tokens, mutable=[INSPECTED])
    watched = jax.tree_util.tree_leaves_with_path(sown.get(INSPECTED))
    reported = [jax.tree_util.keystr(path) for path, _ in watched]
    sites = ("loop_read_0", "loop_read_mlp_0") if sublayers else ("loop_read_0",)
    assert all(any(f"'{site}'" in path for path in reported) for site in sites), reported


@pytest.mark.parametrize("window", [None, 2], ids=["every pass one scan", "a training window"])
def test_a_counts_last_pass_reports_its_reads_past_the_passes_it_skips(window):
    """A residual-read loop of four passes run at a count of two given per call (a batch's `LOOP_PASSES`),
    its read sites watched (`inspection.watching`): its later passes one scan, or its training window's
    (`Loop.backprop_steps`), each pass past the count skipped, sowing zeros. A site reports the last pass
    that ran, which the skipped passes' zeros, appended after it, stood in for (row 17129)."""
    from dew.nn.inspection import INSPECTED, watching

    looped = decoder(Loop(4, step_norm=False, backprop_steps=window, rule=ResidualReads(1, TimeReads(3))))
    tokens = ids()
    variables = moved_reads(looped.init(jax.random.key(0), tokens), 3)

    @jax.jit
    def reported(variables, count):
        return looped.apply(variables, tokens, train=window is not None, loop_passes=count,
                            mutable=[INSPECTED])[1][INSPECTED]

    with watching(("loop_read_*",)):
        sown = reported(variables, jnp.int32(2))
    maxima = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(sown)
              if all(name in jax.tree_util.keystr(path) for name in ("'loop_read_0'", "'abs_max'"))]
    assert maxima and all(float(leaf) > 0 for leaf in maxima), maxima


MEMORIES = {"pass reads": lambda: Loop(3, step_norm=False,
                                       rule=ResidualReads(1, PassReads(3), memory_lanes=2)),
            "messages, two later passes": lambda: Loop(3, step_norm=False,
                                                       messages=CrossPass(block_size=1, memory_lanes=2)),
            "messages at a clock": lambda: Loop(4, step_norm=False, messages=CrossPass(
                block_size=1, memory_lanes=2, read_at=TimeReads(3)))}
"""Loops a memory updates lanes the first pass leaves at zero in, by pass reads or passing messages."""


@pytest.mark.parametrize("case", list(MEMORIES))
def test_a_loop_memorys_every_table_trains(case):
    """A loop memory (`pass_rules.CrossPassMemory`) of residual reads by pass or of passed messages, plain or
    at a clock of knots: its first later pass's update moves the lanes the first pass leaves at zero, whose
    mixing moves nothing, so the memory holds no mixing row no later update of a loop of any count reads, and
    in a loop whose later passes reach every row it holds, every table takes a gradient (row 17116, a
    messaged loop's among them)."""
    looped = decoder(MEMORIES[case]())
    tokens = ids()
    variables = looped.init(jax.random.key(0), tokens)
    # Every loop-owned table drawn away from its start, a message merge's zero up projection among them, which
    # holds a messaged memory apart from the loss at initialization.
    def drawn(path, leaf):
        where = jax.tree_util.keystr(path)
        if not any(name in where for name in ("loop_", "cross_pass_")):
            return leaf
        return 0.5 * jax.random.normal(jax.random.key(zlib.crc32(where.encode())), leaf.shape, leaf.dtype)

    variables = {**variables, "params": jax.tree_util.tree_map_with_path(drawn, variables["params"])}

    def loss(params):
        return jnp.sum(jnp.square(looped.apply({**variables, "params": params}, tokens)))

    grads = jax.grad(loss)(variables["params"])["loop_memory"]
    still = [jax.tree_util.keystr(path) for path, leaf in jax.tree_util.tree_leaves_with_path(grads)
             if not np.any(np.asarray(leaf))]
    assert not still, still


def test_a_bridged_loop_trains_its_gate_and_refinement_and_holds_its_calibrated_alignment():
    """A loop's bridge (`ResidualReads.bridge_init`, `pass_rules.LoopBridge`): each later pass's entry moves
    toward the end of the pass before it, aligned, by its knots' gate, so the gate and the refinement's up
    projection (drawn at zero, its down projection's gradient through it zero as drawn) take a gradient, and
    the calibrated alignment its caller sets takes none; drawn, it moves a pretrained decoder's later passes
    by its gate."""
    rule = ResidualReads(1, PassReads(3), bridge_init=0.08, bridge_rank=4)
    looped, tokens = decoder(Loop(3, step_norm=False, rule=rule)), ids()
    variables = looped.init(jax.random.key(0), tokens)
    unbridged = decoder(Loop(3, step_norm=False, rule=dataclasses.replace(rule, bridge_init=None)))
    held = {**variables, "params": {name: leaf for name, leaf in variables["params"].items()
                                    if name != "loop_bridge"}}
    assert not np.array_equal(looped.apply(variables, tokens), unbridged.apply(held, tokens))

    def loss(params):
        return jnp.sum(jnp.square(looped.apply({**variables, "params": params}, tokens)))

    grads = jax.grad(loss)(variables["params"])["loop_bridge"]
    trained = {name for name, leaf in grads.items() if np.any(np.asarray(leaf))}
    assert trained == {"gate_logit", "adapter_b"}, trained


def test_a_bridged_loop_rebound_over_a_loaded_source_draws_its_calibration_among_its_constants():
    """A loaded decoder holding no bridge rebound onto one gaining a bridged loop (`Pretrained.with_model`)
    draws the bridge's parameters, named fresh, and its calibration among its constants (`constants`, the
    identity as drawn), which no fresh name lists and no optimizer holds; the rebound model applies, and a
    source holding a calibration keeps its own rebound again (row: the rebind drew parameters alone, and the
    bridge read constants the source never held)."""
    from pathlib import Path

    from dew.interop import Pretrained

    source = Path(__file__).with_name("fixtures") / "hf" / "qwen35-tiny"
    loaded = Pretrained.load(str(source), dtype="float32")
    looped = loaded.model.with_passes(2, (1, 4))
    rule = ResidualReads(1, PassReads(3), bridge_init=0.08, bridge_rank=4)
    bridged = loaded.with_model(looped.with_loop(dataclasses.replace(looped.loop, rule=rule)), key=0)
    held = bridged.variables["constants"]["loop_bridge"]
    assert np.array_equal(np.asarray(held["align_matrix"], np.float32), np.eye(held["align_matrix"].shape[0]))
    assert not any("align" in name for name in bridged.fresh), bridged.fresh
    bridged.model.apply(bridged.variables, jnp.zeros((1, 4), jnp.int32))
    calibrated = {**bridged.variables, "constants": {**bridged.variables["constants"], "loop_bridge": {
        **held, "align_scale": np.full_like(np.asarray(held["align_scale"]), 2.0)}}}
    again = dataclasses.replace(bridged, variables=calibrated).with_model(bridged.model, key=1)
    assert np.all(np.asarray(again.variables["constants"]["loop_bridge"]["align_scale"]) == 2.0)


def _earlier(node):
    """`node` (a state, a mapping, an optimizer's tuple) with a loop memory's tables as an earlier Dew named
    them, while the update took the writing pass's row: a shortcut's knot `k` at its iterative row `2k`, its
    jump row beside it (an optimizer group's placeholder of a table it leaves to another, `optax.MaskedNode`,
    at both)."""
    from dew.state import TrainState

    if isinstance(node, Mapping):
        held = {}
        for key, value in node.items():
            found = re.fullmatch(r"update_(rate|mix)_(\d+)(_\d+)?", key)
            if found is None:
                held[key] = _earlier(value)
                continue
            kind, row, lane = found.groups()
            name = "beta_bias" if kind == "rate" else "mix_bias"
            held[f"{name}_{2 * int(row)}{lane or ''}"] = value
            jump = value + 3 if isinstance(value, jax.Array) else value
            held[f"{name}_{2 * int(row) + 1}{lane or ''}"] = jump
        return held
    if isinstance(node, tuple):
        children = [_earlier(child) for child in node]
        return type(node)(*children) if hasattr(node, "_fields") else tuple(children)
    if isinstance(node, TrainState):
        return dataclasses.replace(node, variables=_earlier(node.variables),
                                   opt_state=_earlier(node.opt_state), ema=_earlier(node.ema))
    return node


@pytest.mark.parametrize("held", ["a mapping", "a train state", "a train state, its tables frozen too"])
@pytest.mark.parametrize("written", ["as a run writes it", "before the rename"])
def test_a_memorys_tables_resume_from_either_layout_a_checkpoint_holds(tmp_path, written, held):
    """A loop memory's tables (`pass_rules.CrossPassMemory`) and an optimizer's moments of them, saved as a
    run writes them (`update_rate_<k>`, `update_mix_<k>_<lane>`) or as a Dew wrote them while the update took
    the writing pass's row (`beta_bias_<row>`, `mix_bias_<row>_<lane>`: a shortcut's knot `k` at its iterative
    row `2k`, its jump row beside it), restore through the run's template, each table and each moment of it
    the one the checkpoint holds for its knot (row 17119: a resume refused the earlier layout's tables, which
    the template no longer named). A train state's average of them too, which a save writes as byte planes of
    its difference from the weights, read and decoded under the names the step holds them by; and a frozen
    collection of them (a LoRA run's base), which the store holds apart under its own record (row 17203: the
    resume asked the store's collection by the template's names)."""
    import optax

    from dew.batch import FROZEN
    from dew.checkpoints import Checkpoints
    from dew.state import TrainState

    rule = ResidualReads(1, TimeReads(3, shortcut=True), memory_lanes=2)
    looped = decoder(Loop(3, step_norm=False, rule=rule))
    # Unboxed, as a run's state holds its weights (their axes recorded apart).
    params = nn.unbox(moved_reads(looped.init(jax.random.key(0), ids()), 1)["params"])
    optimizer = optax.adam(1e-3)
    grads = jax.tree.map(lambda leaf: jnp.full_like(leaf, 0.5), params)
    _, moments = optimizer.update(grads, optimizer.init(params), params)
    state = {"params": params, "opt_state": moments}
    if held != "a mapping":
        zero = jnp.zeros((), jnp.int32)
        average = {"params": jax.tree.map(lambda leaf: 0.75 * leaf + 0.125, params)}
        weights = {"params": params, **({FROZEN: params} if held.endswith("frozen too") else {})}
        # At the step it is saved as.
        state = TrainState(step=jnp.ones((), jnp.int32), microstep=zero, updates=zero, variables=weights,
                           opt_state=moments, ema=average, key=jax.random.key(0), scale=None,
                           window_size=jnp.ones((), jnp.int32))

    def trees(state):
        # What a resume reads of the tables: the weights and the moments, and a train state's average.
        if isinstance(state, Mapping):
            return state
        return {"variables": state.variables, "opt_state": state.opt_state, "ema": state.ema}

    template = (jax.tree.map(jnp.zeros_like, state) if held == "a mapping" else jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding), state))
    with Checkpoints(str(tmp_path / "run")) as checkpoints:
        checkpoints.save(1, state if written == "as a run writes it" else _earlier(state))
        checkpoints.wait()
        restored, _ = checkpoints.restore(template)
    for (path, want), got in zip(jax.tree_util.tree_leaves_with_path(trees(state)),
                                 jax.tree.leaves(trees(restored)), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=jax.tree_util.keystr(path))


@pytest.mark.parametrize("written", ["as a run writes it", "before the rename", "frozen before the rename"])
def test_a_steps_stored_tables_say_the_timing_its_memory_ran_at(tmp_path, written):
    """A step's stored model trees and frozen collections say the timing its loop memory ran at, which a
    record written before that timing was recorded states none of: 'writer' where a `loop_memory` table
    bears a name an earlier Dew gave a writer's (`legacy_named`), in the step's trees or a frozen collection
    it records (a LoRA run's base, which the store holds apart), else 'reader'
    (`checkpoints.stored_memory_timing`, read off the files alone; `Checkpoints.memory_timing`; row 17554)."""
    import optax

    from dew.batch import FROZEN
    from dew.checkpoints import Checkpoints
    from dew.state import TrainState

    rule = ResidualReads(1, TimeReads(3, shortcut=True), memory_lanes=2)
    looped = decoder(Loop(3, step_norm=False, rule=rule))
    params = nn.unbox(moved_reads(looped.init(jax.random.key(0), ids()), 1)["params"])
    variables = ({"params": params} if written == "as a run writes it" else
                 _earlier({"params": params}) if written == "before the rename" else
                 {"params": {"head": jnp.zeros((2,), jnp.float32)}, FROZEN: _earlier(params)})
    zero = jnp.zeros((), jnp.int32)
    state = TrainState(step=jnp.ones((), jnp.int32), microstep=zero, updates=zero, variables=variables,
                       opt_state=optax.sgd(0.1).init(variables["params"]), ema=None, key=jax.random.key(0),
                       scale=None, window_size=jnp.ones((), jnp.int32))
    with Checkpoints(str(tmp_path / "run")) as checkpoints:
        checkpoints.save(1, state)
        checkpoints.wait()
        assert checkpoints.memory_timing(1) == ("reader" if written == "as a run writes it" else "writer")


def _untimed(value: JSON) -> JSON:
    """`value`, a record, stating no memory timing at any depth, as a Dew before the timing was recorded
    wrote a run's record and its steps' declarations (row 17554)."""
    return json.loads(json.dumps(value), object_hook=lambda held: {
        key: entry for key, entry in held.items() if key != "memory_timing"})


def _timings(value: Mapping[str, object]) -> set[object]:
    """The memory timings `value`, a record, states at any depth."""
    found: set[object] = set()

    def stated(held: dict[str, object]) -> dict[str, object]:
        if "memory_timing" in held:
            found.add(held["memory_timing"])
        return held

    json.loads(json.dumps(value), object_hook=stated)
    return found


SAVED_TIMINGS = {"reader": ("reader", False, False), "writer": ("writer", False, False),
                 "writer, its step a local copy alone": ("writer", True, False),
                 "writer over a pretrained decoder, its step a local copy alone": ("writer", True, True)}
"""Each run the untimed witness saves: its memory's timing, whether its step is a local copy alone, and
whether its loop is the run's own over a pretrained decoder (`DecoderRunConfig.loop`) or its model's."""


def _saved_untimed(tmp_path, monkeypatch, case: str):
    """The run `case` names (`SAVED_TIMINGS`), its memory's loop trained one step by Muon and saved as a Dew
    before the timing was recorded saved it: its `run.json` and its step's declarations stating none, a
    writer's tables under the names that Dew gave them on each tier (`_earlier`), its persistent step gone
    where its local copy is to be left alone. Its runs at a timing (`configured(timing, name, steps)`), its
    directory and the state its step holds."""
    import shutil

    from test_lm_recipe import export_tiny_decoder, pretrained_config, run_config, write_token_files

    from dew.checkpoints import Checkpoints
    from dew.inference.tasks import record_needs_memory_timing
    from dew.optim import Muon, OptimConfig

    timing, local, pretrained = SAVED_TIMINGS[case]
    tokens = write_token_files(tmp_path / "tokens", 1280, 256)
    decoder = export_tiny_decoder(tmp_path / "decoder") if pretrained else None
    tiers = (("--trainer.local-directory", str(tmp_path / "local"), "--trainer.local-every", "1") if local
             else ())

    def configured(timing: str, name: str, steps: int):
        # A decoder whose loop memory runs at `timing`, trained by Muon, under `name`: the run's loop over a
        # pretrained one, or a fresh two-layer one's own.
        flags = ("--trainer.steps", str(steps), "--trainer.name", name, "--max-new-tokens", "0",
                 "--trainer.eval-every", "None", *tiers)
        loop = Loop(3, step_norm=False, rule=ResidualReads(1, TimeReads(3, shortcut=True), memory_lanes=2,
                                                           memory_timing=timing))
        optim = OptimConfig(optimizer=Muon(), lr=5e-2)
        if decoder is not None:
            return dataclasses.replace(pretrained_config(tokens, decoder, *flags, loop=loop), optim=optim)
        config = run_config(tokens, *flags, model='{"emb_features": 16, "num_layers": 2, "num_heads": 2}')
        return dataclasses.replace(config, optim=optim, model=config.model.with_fields(loop=loop))

    saving, staging = Checkpoints.save, Checkpoints._stage_item

    def earlier(self, step, state, *args, artifact: JSON = None, **kwargs):
        return saving(self, step, _earlier(state) if timing == "writer" else state, *args,
                      artifact=_untimed(artifact), **kwargs)

    def staged(self, step, state, *args, **kwargs):
        return staging(self, step, _earlier(state) if timing == "writer" else state, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Checkpoints, "save", earlier)
        patched.setattr(Checkpoints, "_stage_item", staged)
        first = configured(timing, "earlier", 1).run()
    directory = tmp_path / "runs" / "earlier"
    record = directory / "run.json"
    record.write_text(json.dumps(_untimed(json.loads(record.read_text()))))
    assert record_needs_memory_timing(json.loads(record.read_text()))
    if local:
        shutil.rmtree(directory / "1")
    return configured, directory, first


def _assert_served_and_fit_at(configured, directory, first, timing: str) -> None:
    """The saved run in `directory` (`SavedRun`, as every loader of a run reads it) declares `timing`, and its
    model's logits and gradient at the run's weights (`first`'s) are the run's model's, which the other
    timing's are not; the trainer the run builds (`RunConfig.built`), fit in Python over a copy of it, is
    refused at the other timing, which trained another computation, and resumes at its own."""
    import shutil

    from dew.checkpoints import Checkpoints
    from dew.inference.tasks import SavedRun, saved_model
    from dew.training import MeshSpec

    other = "writer" if timing == "reader" else "reader"
    saved = SavedRun.pinned(str(directory))
    assert _timings(saved.record) == {timing}
    variables = saved.variables(ema=False)
    assert_leaves_equal(variables["params"], first.variables["params"], "saved")
    built = {each: configured(each, "apart", 2).prepare() for each in ("reader", "writer")}
    tokens = ids()

    def computed(model):
        def loss(params):
            logits = model.apply({**variables, "params": params}, tokens)
            return jnp.sum(jnp.square(jnp.asarray(logits, jnp.float32))), logits
        return jax.jit(jax.grad(loss, has_aux=True))(variables["params"])

    run = computed(built[timing].objective.model)
    assert_leaves_equal(computed(saved_model(saved.record, None).build()), run, "saved, the run's model")
    assert not np.array_equal(np.asarray(computed(built[other].objective.model)[1]), np.asarray(run[1]))
    copied = directory.parent / "copied"
    shutil.copytree(directory, copied)
    for each in (other, timing):
        prepared = built[each]
        with Checkpoints(str(copied)) as checkpoints:
            trainer = prepared.run.built(prepared.objective, MeshSpec(), None, checkpoints=checkpoints)
            if each == other:
                with pytest.raises(ValueError):
                    trainer.fit(prepared.dataset, steps=2)
            else:
                assert int(trainer.fit(prepared.dataset, steps=2).step) == 2


@pytest.mark.mesh
@pytest.mark.parametrize("case", list(SAVED_TIMINGS))
def test_a_run_saved_before_its_memorys_timing_was_recorded_resumes_and_serves_at_the_timing_it_ran(
        tmp_path, monkeypatch, case):
    """A language model run whose loop memory ran at `timing` (`ResidualReads.memory_timing`), saved as a Dew
    before the timing was recorded saved it (`_saved_untimed`), is read by every reader of it at the timing
    its step's stored tables say (`Checkpoints.memory_timing`): its record, loaded by its directory or as
    `dew train run.json` names it (`RunConfig.load`, `run_named`); its saved run and the trainer it builds
    (`_assert_served_and_fit_at`, `Checkpoints.artifact`, the one boundary resume and serving share); and a
    resume as `dew train run.json` reads it, whose next Muon step is bit for bit the step of the run trained
    on without a stop. A run whose step is its local copy alone (its persistent save never landed), its loop
    its model's or its own over a pretrained decoder, holds its record's timing unresolved until its resume
    reads it off the local step it selects (`RunConfig._timed_as`), through an override of the run too, and a
    run stating the other timing is refused its step; a step the fit then saved beside the record is read at
    the timing its declaration states. Row 17554: such a run read as the reader's, so a writer's resumed
    under another recurrence and served another model, a `run.json` loaded by its file read its loop at the
    reader's timing while its resume read the writer's, and a fit compared a declaration stating no timing
    and resumed under any."""
    from dew._cli.main import run_named
    from dew.checkpoints import Checkpoints
    from dew.config.lm import LMRunConfig

    timing, local, pretrained = SAVED_TIMINGS[case]
    configured, directory, first = _saved_untimed(tmp_path, monkeypatch, case)
    named = run_named(str(directory / "run.json"), ())
    other = "writer" if timing == "reader" else "reader"
    if local:
        with pytest.raises(ValueError):
            configured(other, "earlier", 2).run()
        if pretrained:
            # A timing an override states is the run's, the default's value too, refused the step it resumes.
            with pytest.raises(ValueError):
                named.override({"trainer.steps": 2, "loop.rule.memory_timing": other}).run()
    else:
        assert _timings(LMRunConfig.load(str(directory)).record()) == _timings(named.record()) == {timing}
        _assert_served_and_fit_at(configured, directory, first, timing)
        with Checkpoints(str(directory)) as checkpoints:
            assert checkpoints.memory_timing(1) == timing
        # The copy the fit continued saved its step under the timing's own names, its record as it was.
        assert _timings(LMRunConfig.load(str(directory.parent / "copied")).record()) == {timing}
    resumed = named.override({"trainer.steps": 2}).run()
    straight = configured(timing, "straight", 2).run()
    assert int(resumed.step) == int(straight.step) == 2
    for tree in ("variables", "opt_state"):
        assert_leaves_equal(getattr(resumed, tree), getattr(straight, tree), tree)


def test_a_saved_run_an_earlier_dew_wrote_reads_its_memorys_tables_by_its_models_names(tmp_path):
    """A saved run (`SavedRun`) whose step an earlier Dew wrote, its loop memory's tables under their earlier
    names (`_earlier`), reads its model's variables, placed and on the host alike, under the names its model
    gives them, as its resume restores them, so the decoder it rebuilds applies to them, and a task served
    narrower than the run stored it, over a mesh, places its host weights by the step's placement named so
    too (row 17204: both reads handed it the earlier names, `update_rate_0` missing, and the placement the
    task places them by kept them)."""
    import optax

    from dew.checkpoints import Checkpoints
    from dew.data import Loading, Memory
    from dew.data.compile import compile
    from dew.inference import TextGeneration
    from dew.inference.tasks import SavedRun
    from dew.objectives.lm import LMObjective
    from dew.training import MeshSpec, Trainer

    rule = ResidualReads(1, TimeReads(3, shortcut=True), memory_lanes=2)
    looped = decoder(Loop(3, step_norm=False, rule=rule))
    tokens = ids()
    rows = [{"text": np.asarray(np.concatenate([tokens[0], tokens[0][:1]]) + index) % looped.vocab_size}
            for index in range(16)]
    # A row a device of the eight.
    data = compile(Memory(rows).repeat().batch(8), read="memory",
                   loading=Loading(workers=0, threads=1, read_buffer=1))
    class Earlier(Checkpoints):
        # Its steps written as the earlier Dew wrote them.
        def save(self, step, state, *args, **kwargs):
            return super().save(step, _earlier(state), *args, **kwargs)

    directory = str(tmp_path / "run")
    state = Trainer(LMObjective(looped, seq_len=tokens.shape[1]), optax.sgd(0.1), key=0,
                    checkpoints=Earlier(directory, keep=1), mesh=MeshSpec()).fit(
        data, steps=1, checkpoint_every=1, log_every=100)
    saved = SavedRun.pinned(directory)
    for on_host in (False, True):
        read = saved.variables(ema=False, on_host=on_host)
        assert_leaves_equal(read["params"], state.variables["params"], f"on_host={on_host}")
        assert np.isfinite(np.asarray(looped.apply(read, tokens))).all()
    task = TextGeneration.from_saved(saved, ema=False, mesh=MeshSpec(), dtype=jnp.bfloat16)
    placed = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(task.placed)]
    assert any("update_rate_0" in path for path in placed), placed
    assert not any("beta_bias" in path for path in placed), placed


def test_a_leaf_an_earlier_memorys_name_names_elsewhere_is_kept_where_no_memory_migrates():
    """A step holding a loop memory's tables under an earlier Dew's names (`pass_rules.legacy_tables`) beside
    another module's own parameter that happens to bear such a name, read as the template holds it
    (`checkpoints._legacy.migration`): the memory's tables renamed and its jump rows, which no table reads,
    left out, the other module's parameter kept, its mapping migrating nothing (row 17204's review: every
    leaf of an earlier name was left out, wherever it lay)."""
    from dew.checkpoints._legacy import migrated, migration

    template = {"loop_memory": {"update_rate_0": jnp.zeros(2)}, "custom": {"beta_bias_0": jnp.zeros(3)}}
    stored = {"loop_memory": {"beta_bias_0": jnp.full(2, 1.0), "beta_bias_1": jnp.full(2, 4.0)},
              "custom": {"beta_bias_0": jnp.arange(3.0)}}
    read = migrated(stored, migration(template, stored))
    assert jax.tree.structure(read) == jax.tree.structure(template)
    np.testing.assert_array_equal(np.asarray(read["loop_memory"]["update_rate_0"]), np.full(2, 1.0))
    np.testing.assert_array_equal(np.asarray(read["custom"]["beta_bias_0"]), np.arange(3.0))


def test_a_one_lane_memory_is_a_gated_running_mean():
    """A loop memory of one lane (`ResidualReads.memory_lanes`, `pass_rules.CrossPassMemory`) reads its lane
    whole and moves it toward a pass's total at its learned rate, with no other lane to mix: a lane already at
    the total stays there, where a Sinkhorn of its one-entry mixing, each of its 21
    divisions carrying its `eps`, shrank the lane's kept share by about 2e-5 a pass."""
    from dew.nn.pass_rules import CrossPassMemory

    memory = CrossPassMemory(rows=1, update_rows=1, lanes=1, features=64)
    lanes = jnp.asarray(np.random.default_rng(0).standard_normal((1, 2, 8, 64)), jnp.float32)
    weights = jnp.ones((2, 8, 1), jnp.float32)
    variables = memory.init(jax.random.key(0), lanes, weights, method=CrossPassMemory.read)
    read = memory.apply(variables, lanes, weights, method=CrossPassMemory.read)
    np.testing.assert_array_equal(read, lanes[0])
    # Its rate at its drawn parameters is a half, so a lane at the total keeps every bit.
    written = memory.apply(variables, lanes, lanes[0], weights, method=CrossPassMemory.update)
    np.testing.assert_array_equal(written, lanes)


TIMED_WALKS = {"two passes": (2, None), "four passes": (4, None), "eight passes": (8, None),
               "eight passes cut at four": (8, 4)}
"""Exp walks of residual reads by time (`Loop.sampler`), each its passes and its truncated backpropagation's
passes (`Loop.backprop_steps`)."""


@pytest.mark.parametrize("timing", ["reader", "writer"])
@pytest.mark.parametrize("walked", list(TIMED_WALKS))
def test_a_memorys_lanes_move_at_the_row_its_timing_names(walked, timing):
    """A loop memory's lanes (`ResidualReads.memory_timing`) as an exp walk of reads by time leaves them after
    each evaluation (its sown estimates) are the memory's own recursion over its update (`CrossPassMemory`),
    its tables and reads drawn away from their starts: under the reader's timing, from zero lanes, each
    evaluation's moved toward the total the evaluation before wrote at its own row before it reads them;
    under the writer's, from the first pass's total, each evaluation's moved toward its own total at its own
    row once written, as a memory trained before the reader's timing moved them (row 17554: such a memory
    read the reader's lanes, half its own at two passes). A one-lane memory at its drawn rate of a half,
    each total 2: the writer's reads 2 at every pass, the reader's 1 at two passes and 1.984375 at eight. The
    walk's lanes are as exact as the recursion's arithmetic gives them (check 1, against the float64
    recursion), where a pass a row apart moves them by their whole update."""
    steps, cut = TIMED_WALKS[walked]
    reads = ResidualReads(1, TimeReads(3), memory_lanes=2, memory_timing=timing)
    loop = Loop(steps, step_norm=False, sampler="exp", backprop_steps=cut, rule=reads)
    looped = decoder(loop)
    written = timing == "writer"
    taus = [row.tau for row in evaluation_plan(loop.sampler, loop.steps, loop.horizon)]

    def walk(pending, totals, taus, *, count: int, dtype, moved):
        # The lanes the first pass leaves and those each evaluation after it leaves, from its `pending`
        # total, by the timing's recursion.
        lanes = jnp.broadcast_to(pending.astype(dtype) if written else jnp.zeros(pending.shape, dtype),
                                 (count, *pending.shape[1:]))
        left, pending = [lanes], pending[0]
        for total, tau in zip(totals, taus, strict=True):
            lanes = moved(lanes, total if written else pending, tau)
            left.append(lanes)
            pending = total
        return jnp.stack(left)

    def sown(model, variables, tokens):
        state = model.apply(variables, tokens, mutable=[REFINEMENT])[1][REFINEMENT]
        first, estimates = state["first"][0], state["estimates"][0]
        assert isinstance(first, MemoryBank) and isinstance(estimates, MemoryBank)
        return first, estimates

    def lanes_of(model, *, recursed: bool):
        # The lanes each evaluation leaves: as the walk sows them, or by the memory's own recursion over
        # the totals it sows.
        memory = CrossPassMemory(reads.read_at.rows, reads.memory_rows, reads.memory_lanes,
                                 model.emb_features, model.norm_eps, mixed=reads.memory_mixed)

        def run(variables, tokens):
            first, estimates = sown(model, variables, tokens)
            if not recursed:
                return estimates.lanes

            def moved(lanes, total, tau):
                # Its rows weighed in the lanes' dtype: the float64 truth's are float64's.
                weights = reads.memory_weights(reads.row_weights(tau=jnp.asarray(tau, lanes.dtype)))
                return memory.apply({"params": variables["params"]["loop_memory"]}, lanes, total, weights,
                                    method=CrossPassMemory.update)

            totals = [estimates.pending[index][0] for index in range(len(taus))]
            return walk(first.pending, totals, taus, count=reads.memory_lanes, dtype=first.lanes.dtype,
                        moved=moved)[1:]
        return jax.jit(run)

    tokens = ids()
    first, _ = sown(looped, moved_reads(looped.init(jax.random.key(0), tokens), 17554), tokens)
    np.testing.assert_array_equal(np.asarray(first.lanes), np.asarray(walk(
        first.pending, [], [], count=reads.memory_lanes, dtype=first.lanes.dtype, moved=None)[0]))

    assert_as_exact(lanes_of(looped, recursed=False), dew_path(lanes_of(looped, recursed=True)),
                    moved_draw(looped),
                    f"a {timing}'s memory lanes over {walked}", seeds=WALK_SEEDS,
                    truth_fn=lanes_of(looped.clone(dtype=jnp.float64), recursed=True))
    # One lane at its drawn rate, a half, its totals each 2.
    single = CrossPassMemory(1, 1, 1, 4)
    tables = single.init(jax.random.key(0), jnp.zeros((1, 4)), jnp.ones((1,)), method=CrossPassMemory.read)

    def halved(lanes, total, tau, tables=tables):
        return single.apply(tables, lanes, total, jnp.ones((1,)), method=CrossPassMemory.update)

    two = jnp.full((1, 4), 2.0)
    for passes, read in ((2, 1.0), (8, 1.984375)):
        lanes = walk(two, [two[0]] * (passes - 1), [0.0] * (passes - 1), count=1, dtype=two.dtype,
                     moved=halved)
        np.testing.assert_array_equal(np.asarray(lanes[-1]), np.full((1, 4), 2.0 if written else read))


@pytest.mark.parametrize("timing", ["reader", "writer"])
@pytest.mark.parametrize("steps", [2, 4, 8])
def test_a_memorys_update_tables_train_at_the_rows_its_timing_reads(steps, timing):
    """A loop memory of reads by pass, every pass's row its own (`PassReads`), its tables and reads drawn
    away from their starts: under the reader's timing every table it holds takes a gradient (row 17116);
    under the writer's (`ResidualReads.memory_timing`), the last later pass's update moves lanes no pass
    reads, so its row's rate and mixing tables take none, nor, at two passes, the queries of an update no
    pass reads, and every other table takes one (row 17554: the tables a writer's checkpoint trained), but
    its first row's mixing, of lanes alike (each the first pass's total): a doubly stochastic mixing moves
    none, and the finite Sinkhorn's rounding of one leaves its gradient no exact zero, nor any it holds."""
    reads = ResidualReads(1, PassReads(steps), memory_lanes=2, memory_timing=timing)
    looped = decoder(Loop(steps, step_norm=False, rule=reads))
    tokens = ids()
    variables = moved_reads(looped.init(jax.random.key(0), tokens), 17554)

    def loss(params):
        return jnp.sum(jnp.square(looped.apply({**variables, "params": params}, tokens)))

    grads = jax.grad(loss)(variables["params"])["loop_memory"]
    still = {name for name, leaf in grads.items() if not np.any(np.asarray(leaf))}
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in grads.values())
    last = steps - 2
    unread = ({f"update_rate_{last}", *(f"update_mix_{last}_{lane}" for lane in range(2))}
              if timing == "writer" else set())
    if timing == "writer" and last:
        still -= {f"update_mix_0_{lane}" for lane in range(2)}
    if timing == "writer" and steps == 2:
        unread |= {name for name in grads if name.startswith(("q_beta_", "q_mix_"))}
    assert still == unread, (still, unread)


def test_a_memorys_timing_is_recorded_and_stated_where_a_saved_rule_states_none():
    """A residual read's memory timing (`ResidualReads.memory_timing`) refused where it moves no lanes, or
    names no timing; recorded beside its rule and read back. A saved record's rules of memory lanes stating
    no timing, by their class record or their fields alone at any depth, are found
    (`tasks.record_needs_memory_timing`) and stated (`tasks.with_record_memory_timing`), a rule stating its
    own, one of no lanes and a messaged loop's `CrossPass` left as they are (row 17554: a writer's
    checkpoint's record states none, which reads as the reader's)."""
    from dew.inference.tasks import (
        record_needs_memory_timing,
        stated_memory_timing,
        with_record_memory_timing,
    )

    for refused in ({"memory_timing": "writer"}, {"memory_lanes": 2, "memory_timing": "later"}):
        with pytest.raises(ValueError):
            ResidualReads(1, PassReads(3), **refused)
    loop = Loop(3, step_norm=False,
                rule=ResidualReads(1, PassReads(3), memory_lanes=2, memory_timing="writer"))
    assert from_record(Loop, to_record(loop, Loop)) == loop

    def entry(value: JSON, *path: str | int) -> JSON:
        for key in path:
            if isinstance(key, int) and isinstance(value, list):
                value = value[key]
                continue
            if not (isinstance(key, str) and isinstance(value, dict)):
                raise AssertionError(f"{value!r} holds no {key!r}")
            value = value[key]
        return value

    def untimed(loop) -> dict[str, JSON]:
        record = to_record(loop, Loop)
        held, rule, fields = (entry(record, *path) for path in ((), ("rule",), ("rule", "fields")))
        assert isinstance(held, dict) and isinstance(rule, dict) and isinstance(fields, dict)
        kept = {key: value for key, value in fields.items() if key != "memory_timing"}
        return {**held, "rule": {**rule, "fields": kept}}

    saved = untimed(loop)
    read = from_record(Loop, saved).rule
    assert isinstance(read, ResidualReads) and read.memory_timing == "reader"
    bare = entry(saved, "rule", "fields")
    assert isinstance(bare, dict)
    explicit = to_record(Loop(3, step_norm=False, rule=ResidualReads(1, PassReads(3), memory_lanes=2)), Loop)
    untouched: JSON = {"untouched": [{"a": 1}]}
    nested: JSON = {"model": {"fields": {"loop": saved, "rules": [bare, explicit], "other": untouched}}}
    assert record_needs_memory_timing(nested)
    assert stated_memory_timing(nested) == "reader"
    assert stated_memory_timing(saved) is None
    stated = with_record_memory_timing(nested, "writer")
    assert not record_needs_memory_timing(stated)
    assert stated_memory_timing(stated) == "writer"
    assert from_record(Loop, entry(stated, "model", "fields", "loop")) == loop
    assert entry(stated, "model", "fields", "rules", 0) == {**bare, "memory_timing": "writer"}
    assert entry(stated, "model", "fields", "rules", 1) is explicit
    assert entry(stated, "model", "fields", "other") is untouched
    kept = [explicit,
            untimed(Loop(3, step_norm=False, rule=ResidualReads(1, PassReads(3)))),
            to_record(Loop(3, step_norm=False, messages=CrossPass(block_size=1, memory_lanes=2)), Loop)]
    for held in kept:
        assert not record_needs_memory_timing(held)
        assert with_record_memory_timing(held, "writer") is held


WALK_SEEDS = 8
"""Paired sizing for the spread walk against queries and the cached walk against prefixes."""


@pytest.mark.parametrize("moved", [False, True], ids=["reads at zero", "reads moved"])
def test_a_walks_sown_ends_are_what_its_refined_query_reads(moved):
    looped = decoder(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    tokens = ids()
    variables = looped.init(jax.random.key(0), tokens)
    variables = moved_reads(variables, 2) if moved else variables
    _, state = looped.apply(variables, tokens, mutable=[REFINEMENT])
    anchor, first, last, estimates = (jnp.asarray(state[REFINEMENT][name][0])
                                      for name in ("anchor", "first", "last", "estimates"))
    assert first.shape == last.shape == (2, *anchor.shape) and first.dtype == jnp.float32
    # The passes it ran, which an objective's continuation reads beside its ends however the walk ran.
    assert int(state[REFINEMENT]["total_passes"][0]) == 2
    np.testing.assert_array_equal(estimates, last[None])
    np.testing.assert_array_equal(looped.apply(variables, anchor, first, 0.0, tokens, method="refined"), last)
    if not moved:
        np.testing.assert_array_equal(last, first)
    else:
        # A spread walk's later passes, each its refined query from the estimate before it at its own time,
        # τ = 0, ½, 1 over a horizon of 4 whatever count a run sets: a shorter walk its prefix (check 1).
        spread = Loop(4, step_norm=False, sampler="spread", rule=ResidualReads(1, TimeReads(3)))
        for steps in (4, 3):
            model = decoder(dataclasses.replace(spread, steps=steps))

            def walked(*, queried: bool, model=model, steps=steps):
                def run(variables, tokens):
                    sown = model.apply(variables, tokens, mutable=[REFINEMENT])[1][REFINEMENT]
                    estimates, start = [], sown["first"][0]
                    for tau in (0.0, 0.5, 1.0)[:steps - 1] if queried else ():
                        start = model.apply(variables, sown["anchor"][0], start, tau, tokens,
                                            method="refined")
                        estimates.append(start)
                    return jnp.stack(estimates) if queried else sown["estimates"][0]
                return jax.jit(run)

            assert_as_exact(walked(queried=False), dew_path(walked(queried=True)), moved_draw(model),
                            f"a spread walk of {steps} passes", seeds=WALK_SEEDS,
                            truth_fn=walked(queried=True, model=model.clone(dtype=jnp.float64)))
    for sampler, steps in (("spread", 1), ("rising", 2), ("euler", 2)):
        # Each rebuilt from its record (a spread walk's at one evaluation) and run at two.
        loop = Loop(steps, step_norm=False, sampler=sampler, rule=ResidualReads(1, TimeReads(3)))
        two = decoder(from_record(Loop, to_record(loop, Loop))).with_passes(2)
        np.testing.assert_array_equal(two.apply(variables, tokens), looped.apply(variables, tokens))

    def asked(params, *, forward: bool):
        return refined_estimate(looped, {**variables, "params": params}, tokens, forward=forward)

    np.testing.assert_array_equal(asked(variables["params"], forward=True),
                                  asked(variables["params"], forward=False))
    jax.tree.map(np.testing.assert_array_equal, *(jax.grad(lambda params, forward=forward: jnp.sum(asked(
        params, forward=forward)))(variables["params"]) for forward in (True, False)))


def _zeroed(tree, names):
    """`tree` with every leaf under a key starting with one of `names` zero."""
    if not isinstance(tree, dict):
        return tree
    return {name: jax.tree.map(jnp.zeros_like, value) if name.startswith(names) else _zeroed(value, names)
            for name, value in tree.items()}


def _dropped(tree, names):
    """`tree` without the keys starting with one of `names`."""
    if not isinstance(tree, dict):
        return tree
    return {name: _dropped(value, names) for name, value in tree.items() if not name.startswith(names)}


@pytest.mark.parametrize("fields", [{"identity_keys": True}, {"core_read": True},
                                    {"identity_keys": True, "core_read": True}],
                         ids=["identity keys", "core read", "both"])
def test_a_reads_identity_keys_and_core_read_start_silent(fields):
    """A residual-read loop's identity keys (`ResidualReads.identity_keys`) and core read (`core_read`) leave
    its logits as the loop without them gives them, bit for bit, its reads moved off zero, at their drawn
    parameters: the identity queries zero, and the core read's departure zero, its weights `ω` the pass's
    output's own; a one-pass call's core read, its previous pass's sub-blocks masked, alike. A step's
    gradient reaches the identity queries and the core read's queries, which it trains from there."""
    tokens = ids()
    plain = decoder(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    added = decoder(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3), **fields)))
    silent = ("identity_query_", "loop_core_read")
    variables = added.init(jax.random.key(0), tokens)
    variables = {**variables, "params": _zeroed(moved_reads(variables, 3)["params"], silent)}
    held = {**variables, "params": _dropped(variables["params"], (*silent, "loop_keys", "loop_core_keys"))}
    for passes in (2, 1):
        np.testing.assert_array_equal(added.with_passes(passes).apply(variables, tokens),
                                      plain.with_passes(passes).apply(held, tokens))

    for name in (("identity_query_",) if fields.get("identity_keys") else ()) + (
            ("loop_core_read",) if fields.get("core_read") else ()):
        assert reached(added, variables, variables["params"], tokens, name), name


def test_a_loops_feed_forwards_read_its_sources_apart_from_its_layers():
    """A residual-read loop whose sublayers read apart (`ResidualReads.sublayers`): every read at its drawn
    parameters leaves its logits as the loop reading once a layer gives them, bit for bit, at two passes and
    one; its feed-forwards' reads (`loop_read_mlp_`) moved alone move them; its layers' reads moved alone
    move them apart from the loop reading once a layer's, its feed-forwards reading the stream past the
    mixer in place of the layer's read's shift; a step's gradient reaches the feed-forwards' reads. A
    decoder whose feed-forward reads no stream its mixer wrote (a parallel residual) refuses them."""
    tokens = ids()
    reads = ResidualReads(1, TimeReads(3))
    once = decoder(Loop(2, step_norm=False, rule=reads))
    apart = decoder(Loop(2, step_norm=False, rule=dataclasses.replace(reads, sublayers=True)))
    variables = apart.init(jax.random.key(0), tokens)
    held = {**variables, "params": _dropped(variables["params"], ("loop_read_mlp_",))}
    for passes in (2, 1):
        np.testing.assert_array_equal(apart.with_passes(passes).apply(variables, tokens),
                                      once.with_passes(passes).apply(held, tokens))
    moved = moved_reads(variables, 3)["params"]
    logits = apart.apply(variables, tokens)
    mids = {**variables, "params": _zeroed(moved, ("loop_read_0", "loop_read_1"))}
    assert np.any(np.asarray(apart.apply(mids, tokens)) != np.asarray(logits))
    layers = {**variables, "params": _zeroed(moved, ("loop_read_mlp_",))}
    held = {**variables, "params": _dropped(layers["params"], ("loop_read_mlp_",))}
    assert np.any(np.asarray(apart.apply(layers, tokens)) != np.asarray(once.apply(held, tokens)))

    assert reached(apart, variables, moved, tokens, "loop_read_mlp_")
    parallel = CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False,
                                    "parallel_residual": True, "loop": apart.loop})
    with pytest.raises(ValueError):
        parallel.init(jax.random.key(0), tokens)


@pytest.mark.parametrize("kv_heads", [4, 2], ids=["heads of their own", "grouped query"])
def test_a_loops_differential_attention_is_its_pass_until_its_reads_move_and_trains_its_strength(kv_heads):
    """A residual-read loop whose later passes difference their attention against the stream before their
    reads (`ResidualReads.differential_attention`), its heads each a key/value head's own or two to one
    (grouped-query attention, each head's reference read at its own key/value head, `paired_heads`):
    every read at its drawn parameters, the reference reads as the pass does and the strength starts at
    `λ₀`, so its logits are the loop's without it, bit for bit, at two passes and one; its reads moved, its
    reference reads otherwise and moves them; a step's gradient reaches the strength's parameters
    (`differential_strength`, `differential_bias`). A loop over a block of no softmax attention refuses it,
    as one under attention dropout does, which would drop a head and its reference apart (row 16815)."""
    from test_loop import DELTA_NETS

    tokens = ids()
    reads = ResidualReads(1, TimeReads(3))
    loop = Loop(2, step_norm=False, rule=reads)

    def model(rule):
        return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False,
                                    "num_kv_heads": kv_heads, "loop": dataclasses.replace(loop, rule=rule)})

    plain, differenced = model(reads), model(dataclasses.replace(reads, differential_attention=True))
    variables = differenced.init(jax.random.key(0), tokens)
    held = {**variables, "params": _dropped(variables["params"], ("differential_",))}
    for passes in (2, 1):
        np.testing.assert_array_equal(differenced.with_passes(passes).apply(variables, tokens),
                                      plain.with_passes(passes).apply(held, tokens))
    moved = moved_reads(variables, 3)
    unmoved = {**moved, "params": _dropped(moved["params"], ("differential_",))}
    assert np.any(np.asarray(differenced.apply(moved, tokens)) != np.asarray(plain.apply(unmoved, tokens)))
    for name in ("differential_strength", "differential_bias"):
        assert reached(differenced, moved, moved["params"], tokens, name), name
    linear = CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False,
                                  "layer_types": ("linear_attention",) * 2, "kinds": DELTA_NETS,
                                  "loop": differenced.loop})
    with pytest.raises(ValueError):
        linear.init(jax.random.key(0), tokens)
    with pytest.raises(ValueError):
        differenced.clone(attention_dropout_rate=0.1).init(jax.random.key(0), tokens)


def test_a_loops_differential_attention_reads_its_alibi_and_position_biases_over_its_paired_heads():
    """A residual-read loop's differential attention (`ResidualReads.differential_attention`) over ALiBi
    position biases, its heads each a key/value head's own or grouped: every read at its drawn parameters,
    the reference reads as the pass does, so its logits are the loop's without it, bit for bit, at two passes
    (each head's slope its own and its reference's, `paired_bias`, a caller's position bias with them),
    where ALiBi's slopes were refused (row 16911)."""
    tokens = ids()
    reads = ResidualReads(1, TimeReads(3))
    loop = Loop(2, step_norm=False, rule=reads)
    for kv_heads in (4, 2):
        def model(rule, kv_heads=kv_heads):
            return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False,
                                        "num_kv_heads": kv_heads, "position_embedding": "alibi",
                                        "loop": dataclasses.replace(loop, rule=rule)})

        plain, differenced = model(reads), model(dataclasses.replace(reads, differential_attention=True))
        variables = differenced.init(jax.random.key(0), tokens)
        held = {**variables, "params": _dropped(variables["params"], ("differential_",))}
        np.testing.assert_array_equal(differenced.apply(variables, tokens), plain.apply(held, tokens))


def test_differential_attentions_pairs_stay_with_their_heads_split_wider_than_their_key_value_heads():
    """Differential attention's pairs (`paired_heads`) and their difference (`differenced`), each own head
    beside its reference's: 32 query heads over 4 key/value heads, split over an explicit tensor axis of
    eight devices, pair and difference on the devices holding them, the difference split as the heads
    were, where pairing by key/value head split eight ways over four groups (row 16815); head by head, the
    difference is `M + (λ₀ M - λ R) / (1 - λ₀)` of its own head `M` and its reference's `R`."""
    from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec

    from dew.nn.inputs import REFERENCE_START
    from dew.nn.mixers.attention import differenced, paired_heads

    def difference(own, reference, strength):
        return differenced(paired_heads(own, reference), strength)

    mesh = AbstractMesh((8,), ("tensor",), axis_types=(AxisType.Explicit,))
    split = PartitionSpec(None, None, "tensor", None)
    heads = jax.ShapeDtypeStruct((2, 3, 32, 4), jnp.float32, sharding=NamedSharding(mesh, split))
    strength = jax.ShapeDtypeStruct((2, 3, 32), jnp.float32,
                                    sharding=NamedSharding(mesh, PartitionSpec(None, None, "tensor")))
    with jax.sharding.use_abstract_mesh(mesh):
        out = jax.eval_shape(difference, heads, heads, strength)
    assert out.shape == heads.shape and out.sharding.spec == split, out
    rng = np.random.default_rng(16815)
    own, reference = (jnp.asarray(rng.standard_normal((2, 3, 32, 4)), jnp.float32) for _ in range(2))
    lam = jnp.asarray(rng.uniform(0, 1, (2, 3, 32)), jnp.float32)
    start = jnp.float32(REFERENCE_START)
    np.testing.assert_array_equal(difference(own, reference, lam),
                                  own + (start * own - lam[..., None] * reference) / (1 - start))


def test_a_looped_decoders_count_holds_its_differential_attention_each_later_pass():
    """A residual-read decoder's count (`model_flops`) holds its differential attention
    (`ResidualReads.differential_attention`: each softmax layer's reference queries and their products, and
    its strength's projection) once each later pass: over three passes the count with it less the count
    without is twice what it is over two."""
    lengths = np.array([12, 12])

    def counted(passes: int, *, differential: bool) -> float:
        reads = ResidualReads(1, TimeReads(3), differential_attention=differential)
        return decoder(Loop(passes, step_norm=False, rule=reads)).model_flops(lengths)

    two, three = (counted(passes, differential=True) - counted(passes, differential=False)
                  for passes in (2, 3))
    assert two > 0 and three == 2 * two, (two, three)


DEPARTURE_SEEDS = 16
"""Check 1's declared draws of the anchored departure against a NumPy reading of its formula."""


def _numpy_departure(values, at, queries, bias, identities, keys, starts, dtype, *, scaled: bool,
                     mixture: bool):
    values = [np.asarray(value, dtype) for value in values]
    at = np.asarray(at, dtype)
    query = at @ np.asarray(queries, dtype)
    normed = [value / np.sqrt(np.mean(value * value, axis=-1, keepdims=True) + dtype(1e-6))
              for value in values]
    scores = np.stack([np.sum(key * query, axis=-1) for key in normed], axis=-1)
    if scaled:
        scores = scores / np.sqrt(dtype(query.shape[-1]))
    scores = scores + (at @ np.asarray(identities, dtype)) @ np.asarray(keys, dtype).T
    shares = np.exp(scores - scores.max(axis=-1, keepdims=True))
    shares = shares / shares.sum(axis=-1, keepdims=True)
    if mixture:
        # The softmax mixture of the sources less the stream they sum to.
        return sum((shares[..., index, None] - dtype(start)) * value
                   for index, (value, start) in enumerate(zip(values, starts, strict=True)))
    shares = len(values) * shares
    weights = at @ np.asarray(bias, dtype).reshape(bias.shape[0], -1)
    weights = weights.reshape(*np.shape(at)[:-1], len(values), -1)
    return sum(((dtype(start) + weights[..., index, :]) * shares[..., index, None] - dtype(start)) * value
               for index, (value, start) in enumerate(zip(values, starts, strict=True)))


def test_a_bf16_reads_adapters_contract_its_sources_bf16_into_float32():
    """A read of bf16 sources (`anchored_departure`) contracts its adapters' maps (`ReadTables.adapter_a`,
    `adapter_b`, `[rows, D, r]` and `[rows, r, D]`) as the run computes a layer's small products
    (`precision.computed_einsum`): bf16 operands, a bf16 run's Tensor Cores, summed in float32, where each
    took its float32 stream and maps at the run's float32 matmul level; a read whose time rows weigh every
    token alike (here a scalar time's) the second as its one product's (`kernels.adapted_read`, its rows'
    ranks `rows·r` its contraction), its time rows each token's (`[B, S, rows]`) as XLA's einsum."""
    from jax._src.lax import lax as lax_internal

    from dew.nn.programs import dtype_of, equations, shape_of

    rows, rank = 2, 4
    tables = ReadTables(jnp.zeros((rows, 16)), jnp.zeros((rows, 2, 16)), jnp.ones((rows, 16, rank)),
                        jnp.ones((rows, rank, 16)))
    sources = tuple(jnp.ones((2, 3, 16), jnp.bfloat16) for _ in range(2))
    contractions = (jax.lax.dot_general_p, lax_internal.ragged_dot_general_p)
    for at in (jnp.array([0.25, 0.75]), jnp.full((2, 3, rows), 0.5)):
        program = jax.make_jaxpr(lambda sources, at=at: anchored_departure(sources, (1.0, 0.5), at, tables,
                                                                           norm_eps=1e-6))(sources)
        adapters = [eqn for eqn in equations(program.jaxpr, distinct=True) if eqn.primitive in contractions
                    and any({rank, rows * rank} & set(shape_of(var)) for var in eqn.invars)]
        assert len(adapters) >= 2, adapters
        # A ragged product's operands its first two, its groups' sizes after them.
        assert all(dtype_of(var) == jnp.bfloat16 for eqn in adapters for var in eqn.invars[:2]), adapters
        assert all(dtype_of(var) == jnp.float32 for eqn in adapters for var in eqn.outvars), adapters


def test_an_anchored_reads_reverse_holds_its_tables_with_its_cotangent():
    """An anchored read (`DepthAttention.anchored`) is a launch of its meaning whose last operand is its
    tables (`read_parameters`): its reverse reads them only once its cotangent has arrived, through one
    barrier with the cotangent, so XLA holds none of them from the forward (`derivatives._launched`). Its
    rows read where not all (`valid`) were its last operand, the tables plain inputs (row 11713's)."""
    from dew.nn.attention_residuals import DepthAttention
    from dew.nn.programs import bodies, shape_of

    read = DepthAttention(emb_features=8, norm_eps=1e-6, sources=3, anchored=(0.0, 0.0, 1.0), scaled=True)
    values = tuple(jnp.asarray(np.random.default_rng(11713 + source).normal(size=(2, 4, 8)), jnp.float32)
                   for source in range(3))
    at = jnp.ones((1,), jnp.float32)
    params = read.init(jax.random.key(0), values, at)["params"]
    tables = jax.eval_shape(lambda: read.apply({"params": params}, method=DepthAttention.read_parameters))
    held = sorted(math.prod(leaf.shape) for leaf in jax.tree.leaves(tables))

    def loss(params, values):
        return jnp.sum(read.apply({"params": params}, values, at) ** 2)

    def walked(jaxpr):
        yield jaxpr
        for eqn in jaxpr.eqns:
            for body in bodies(eqn):
                yield from walked(body)

    program = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1)))(params, values).jaxpr
    barriers = [sorted(math.prod(shape_of(var)) for var in eqn.invars) for jaxpr in walked(program)
                for eqn in jaxpr.eqns if eqn.primitive is jax.lax.optimization_barrier_p]
    cotangent = math.prod(values[0].shape)
    assert sorted([cotangent, *held]) in barriers, (held, barriers)


STARTS = (1.0, 0.5, 0.5, 1.0)
"""An adapted read's starts (`ω`): its anchor and its stream's whole, two halves between."""


READ_CASES = [pytest.param(mixture, offset, traced, 4, id="-".join((
    "mixture" if mixture else "anchored", "its stream's partial offset" if offset else "whole sources",
    "an array of starts" if traced else "its site's starts"))) for mixture in (False, True)
    for offset in (True, False) for traced in (False, True)]
"""The adapted reads' shifts of four sources: anchored or a mixture, its last source its stream's partial
offset or whole, its starts its site's or an array."""


@pytest.mark.parametrize(("mixture", "offset", "traced", "count"), [*READ_CASES, pytest.param(
    False, True, True, 17, id="a long loop's seventeen sources, its launch its selector's")])
def test_an_adapted_anchored_reads_shift_is_its_second_products_epilogue(mixture, offset, traced, count):
    """An adapted anchored read's shift (`attention_residuals._adapted_shift`, row 17674) of the stream
    `state` it departs from, its last source that stream's partial offset (a later layer's read) or its
    sources whole beside it (a first layer's), its starts operands as a scan's layer row is (traced), on an
    sm90 with both its seams interpreted as they run there: its shares and normalized stream one row walk
    (`mixed_sources.adapter_inputs`), its adapters' second product one launch of the template, grouped by
    batch row, its epilogue reading the state, the sources and each one's row and column weights
    (`kernels.adapted_read`), no wide departure written; its shifted stream, its departure alone (no
    `state`) and their gradients of the sources and tables as exact as XLA's arithmetic of the same read
    gives them (`_formed_departure` plus the state; check 1, against it in float64), over 37 tokens a batch
    row (no whole 128-row tile); of four sources each way, and of a long loop's seventeen."""
    from dew.nn import attention_residuals
    from dew.nn.kernels import generation, grouped_matmul, tuning
    from dew.nn.kernels.mixed_sources import Partial

    batch, tokens, width, rows, rank = 2, 37, 64, 3, 8
    stated = tuple(STARTS[at % len(STARTS)] for at in range(count))  # the site's starts, a source each

    def draw(seed):
        rng = np.random.default_rng(seed)
        # The sources but the last, then the stream and the last source (its anchor, where an offset).
        streams = tuple(rng.standard_normal((batch, tokens, width)).astype(jnp.bfloat16)
                        for _ in range(count + 1))
        starts = np.asarray(stated, np.float32)
        at = np.asarray(knot_weights(rng.uniform(size=(batch, 1)), rows), np.float32)
        queries, bias = ((0.5 * rng.standard_normal(shape)).astype(np.float32)
                         for shape in ((rows, width), (rows, count, width)))
        adapters = tuple((rng.standard_normal(shape) / 8).astype(np.float32)
                         for shape in ((rows, width, rank), (rows, rank, width)))
        cotangent = rng.standard_normal((batch, tokens, width)).astype(np.float32)
        return streams, starts, at, queries, bias, *adapters, cotangent

    def formed(streams):
        *values, state, last = streams
        sources = (*values, Partial(state, last) if offset else last)
        return tuple(attention_residuals._formed(each) for each in sources), state

    def read(sources, state, starts, at, tables):
        # A site's starts the floats it states, a constant of the shift's program; an array its data.
        return attention_residuals._adapted_shift(sources, at, state, starts if traced else stated, tables,
                                                  None, norm_eps=1e-6, scaled=True, interpret=True)

    def apart(sources, state, starts, at, tables):
        departure = attention_residuals._formed_departure(sources, starts, at, tables, norm_eps=1e-6)
        return departure if state is None else (state.astype(departure.dtype) + departure).astype(state.dtype)

    def stepped(fn):
        """The read's shifted stream, its departure and the departure's gradients of the streams and
        tables, `fn` the read (`read`, `apart`)."""
        def step(streams, starts, at, queries, bias, adapter_a, adapter_b, cotangent):
            def departed(streams, tables, shifted=False):
                sources, state = formed(streams)
                return fn(sources, state if shifted else None, starts, at, tables)

            tables = ReadTables(queries, None if mixture else bias, adapter_a, adapter_b)
            departure, pull = jax.vjp(departed, streams, tables)
            return departed(streams, tables, shifted=True), departure, pull(cotangent.astype(departure.dtype))
        return step

    # Four sources' launch named, its sides its own; a long loop's seventeen its selector's, whichever takes
    # them (past an sm90's shared memory the template's refusal, XLA's arithmetic): its values alone checked.
    named = count == len(STARTS)

    def interpreted(*drawn):
        """The read with its seams an sm90's, interpreted: its forward's and its reverse's."""
        with generation.assumed("sm90", interpreted=True), (
                generation.chosen(grouped_matmul="mosaic") if named else contextlib.nullcontext()):
            return stepped(read)(*drawn)

    with tuning.seen() as launched:
        jax.eval_shape(interpreted, *draw(0))
    hooked = [each.arguments.arguments["epilogue_operands"] for each in launched
              if isinstance(each.op, grouped_matmul.MosaicGmm) and each.arguments.arguments["hooks"].epilogue
              is not None]
    # The shifted read's one launch and the departure's: each source's tile and its row's share (a mixture's
    # weight), an anchored read's batch row's columns, an array of starts its anchored rows' second values,
    # beside the shifted read's state.
    sides = count * (2 + (not mixture) * (1 + traced))
    assert not named or sorted(map(len, hooked)) == [sides + shifted for shifted in (False, True)], launched
    assert_as_exact(interpreted, dew_path(stepped(apart)), draw, "an adapted anchored read's shift",
                    seeds=8)


@pytest.mark.parametrize("block, layers, depth", [(1, None, 4), (4, None, 8), (4, (4, 8), 8)],
                         ids=["a read a layer", "sub-blocks one scan", "a sub-block's reads one bank"])
def test_an_adapted_loops_reads_shift_their_stream_in_their_second_products_epilogue(block, layers, depth):
    """A residual-read loop with low-rank adapters (`ResidualReads(adapter_rank=8)`, its time rows a batch
    row's, `TimeReads`), its step lowered for H100s, each launch its selector's: each read's shift is its
    adapters' second product's launch (`kernels.adapted_read`), its epilogue reading the stream it shifts,
    wherever the read runs: a read a layer (`DepthAttention.shifted`, a first layer's of whole sources among
    them), a pass's sub-blocks one scan (`PeriodReads`, its starts a traced layer row) and a sub-block's
    later layers one bank (`ReadBank`), forward and reverse (row 17674)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import generation, tuning

    rule = ResidualReads(block, TimeReads(3), adapter_rank=8)
    looped = decoder(Loop(3, layers=layers, step_norm=False, rule=rule)).clone(
        num_layers=depth, emb_features=128, dtype=jnp.bfloat16, residual_in_fp32=False)
    tokens = ids(length=16)
    variables = jax.eval_shape(looped.init, jax.random.key(0), tokens)
    specs = (variables, jax.ShapeDtypeStruct(tokens.shape, tokens.dtype),
             jax.ShapeDtypeStruct((*tokens.shape, VOCAB), jnp.float32))
    # Each launch its selector's (no kernel named for the step's every product).
    with generation.assumed("sm90"), tuning.seen() as launched:
        lowered_for(_stepped(looped), specs, "sm90", None)
    _assert_shifts_launch(launched, tokens.size, 3 * 8, looped.emb_features, jnp.bfloat16)


def test_an_adapted_loops_reads_shift_on_a_tpus_launch_where_its_template_is_named():
    """An adapted residual-read loop's step (`ResidualReads(adapter_rank=128)`, its time rows a batch row's)
    on a v5e, the grouped launches named: each read's shift is its adapters' second product's launch on the
    MXU, its epilogue reading the stream it shifts, forward and reverse
    (`attention_residuals._shift_launches`: the product's own capability, not the GPU row walks' its inputs
    may take), as on a GPU (row 17674)."""
    from dew.nn.kernels import generation, tuning

    rule = ResidualReads(1, TimeReads(3), adapter_rank=128)
    looped = decoder(Loop(3, step_norm=False, rule=rule)).clone(emb_features=128, dtype=jnp.bfloat16,
                                                                residual_in_fp32=False)
    tokens = ids(length=16)
    variables = jax.eval_shape(looped.init, jax.random.key(0), tokens)
    specs = (variables, jax.ShapeDtypeStruct(tokens.shape, tokens.dtype),
             jax.ShapeDtypeStruct((*tokens.shape, VOCAB), jnp.float32))
    with generation.assumed("v5e"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launched:
        jax.eval_shape(_stepped(looped), *specs)
    _assert_shifts_launch(launched, tokens.size, 3 * 128, looped.emb_features, looped.dtype)


def test_a_decode_steps_adapted_read_launches_no_tile_its_token_does_not_fill():
    """An adapted read of one token on an H100, a decode step's, launches no template product: its departure
    is XLA's, formed in its adapters' reduction (`attention_residuals._under_a_tile`: the shift's launch
    padded every source and side to its tile's rows, three launches a read of a looped decode's step). A
    read of a tile's tokens keeps the launch, as does one token's where the grouped launches are named."""
    from dew.nn.kernels import generation, grouped_matmul, tuning

    width, knots, rank = 128, 2, 8
    tables = ReadTables(jax.ShapeDtypeStruct((knots, width), jnp.float32),
                        jax.ShapeDtypeStruct((knots, 3, width), jnp.float32),
                        jax.ShapeDtypeStruct((knots, width, rank), jnp.float32),
                        jax.ShapeDtypeStruct((knots, rank, width), jnp.float32))

    def launches(tokens, **named):
        values = tuple(jax.ShapeDtypeStruct((1, tokens, width), jnp.bfloat16) for _ in range(3))
        with generation.assumed("sm90"), generation.chosen(**named), tuning.seen() as launched:
            jax.eval_shape(lambda values, at, tables: anchored_departure(
                values, (1.0, 0.5, 0.5), at, tables, norm_eps=1e-6, state=values[0]),
                values, jax.ShapeDtypeStruct((knots,), jnp.float32), tables)
        return [each for each in launched if isinstance(each.op, grouped_matmul.MosaicGmm)]

    assert not launches(1)
    assert launches(16) and launches(1, grouped_matmul="mosaic")


def test_an_adapted_mixtures_read_by_each_tokens_time_shifts_on_a_tpus_launch_as_one_group():
    """An adapted mixture read (no bias: `ResidualReads.anchored` False) whose time rows weigh each token its
    own (a packed refinement's `[B, S, knots]`), its stream handed in, on a v5e with the grouped launches
    named: its shift is its adapters' second product's launch, every token one group (`adapted_read.shifted`
    takes no bias's weights), its epilogue reading the stream it shifts and storing it in the stream's dtype,
    where no row walk mixes the tokens' rows (a TPU's) and the read once fell to XLA's arithmetic (row
    17822)."""
    from dew.nn.kernels import generation, grouped_matmul, tuning

    batch, length, width, knots, rank = 2, 8, 128, 3, 128
    values = tuple(jax.ShapeDtypeStruct((batch, length, width), jnp.bfloat16) for _ in range(3))
    at = jax.ShapeDtypeStruct((batch, length, knots), jnp.float32)
    tables = ReadTables(jax.ShapeDtypeStruct((knots, width), jnp.float32), None,
                        jax.ShapeDtypeStruct((knots, width, rank), jnp.float32),
                        jax.ShapeDtypeStruct((knots, rank, width), jnp.float32))

    def read(values, at, tables, state):
        return anchored_departure(values, (1.0, 0.5, 0.5), at, tables, norm_eps=1e-6, state=state)

    with generation.assumed("v5e"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launched:
        jax.eval_shape(read, values, at, tables, values[0])
    shifts = [each.arguments.arguments for each in launched if isinstance(each.op, grouped_matmul.MosaicGmm)
              and each.arguments.arguments["tokens"].shape == (batch * length, knots * rank)]
    assert shifts, launched
    for call in shifts:
        state, *_ = call["epilogue_operands"]
        assert state.shape == (batch * length, width) and state.dtype == jnp.bfloat16, call
        assert call["sizes"].shape == (1,), call


@pytest.mark.parametrize("rows", [1, 2], ids=["one device", "rows split by a data axis"])
def test_an_adapted_loops_shift_launches_on_each_shards_rows(rows):
    """An adapted residual-read loop's step (`ResidualReads(adapter_rank=8)`, its time rows a batch row's),
    lowered for H100s, each launch its selector's, on one device and on an automatic data axis splitting its
    rows: each read's shift is its adapters' second product's launch on its shard's own rows, its batch rows
    its groups (`mixed_sources.rows_per_shard`, as a mixed read's own), forward and reverse (row
    17674), not XLA's program of the whole rows."""
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for

    from dew.nn.kernels import generation, tuning

    rule = ResidualReads(1, TimeReads(3), adapter_rank=8)
    looped = decoder(Loop(3, step_norm=False, rule=rule)).clone(emb_features=128, dtype=jnp.bfloat16,
                                                                residual_in_fp32=False)
    tokens = ids(length=16)
    variables = jax.eval_shape(looped.init, jax.random.key(0), tokens)
    specs = (variables, jax.ShapeDtypeStruct(tokens.shape, tokens.dtype),
             jax.ShapeDtypeStruct((*tokens.shape, VOCAB), jnp.float32))
    placed = None if rows == 1 else Expected((("data", rows),), (None, PartitionSpec("data"),
                                                                 PartitionSpec("data")), frozenset())
    # Each launch its selector's (no kernel named for the step's every product).
    with generation.assumed("sm90"), tuning.seen() as launched:
        lowered_for(_stepped(looped), specs, "sm90", placed)
    _assert_shifts_launch(launched, tokens.size // rows, 3 * 8, looped.emb_features, looped.dtype)


def test_a_b300s_scalar_time_adapted_read_takes_xla_departure_only_where_no_grouped_kernel_is_named():
    """A scalar-time adapted read (`at` `[rows]`, one weight a pass) on a B300, whose receipt measured XLA's
    departure ahead of the hooked shift (`grouped_cells.adapted_shift_prefers_xla`), takes XLA's departure
    where no grouped kernel is named or XLA's is, and the shift's launch where the grouped products are named
    Mosaic's (`generation.chosen(grouped_matmul='mosaic')`): the one decision the read and its pass's
    fixed-source precompute read (`scalar_time_prefers_xla`; row 19292: the receipt overrode a named
    kernel)."""
    from dew.nn.attention_residuals import scalar_time_prefers_xla
    from dew.nn.kernels import generation

    values = tuple(jnp.zeros((2, 8, 128), jnp.bfloat16) for _ in range(3))
    at = jnp.zeros((3,), jnp.float32)
    with generation.assumed("sm103"):
        automatic = scalar_time_prefers_xla(values, at)
        with generation.chosen(grouped_matmul="mosaic"):
            named = scalar_time_prefers_xla(values, at)
        with generation.chosen(grouped_matmul="xla"):
            portable = scalar_time_prefers_xla(values, at)
    assert automatic and not named and portable


def test_an_adapted_reads_shift_reads_its_one_adapter_matrix_by_batch_rows_and_sums_its_gradient_once():
    """An adapted anchored read (`attention_residuals._adapted_shift`) whose time rows weigh each of two
    batch rows apart (`at` `[2, rows]`: a refined walk's rows each at its own time), differentiated, lowered
    for a B300 with the template named: its shift's product multiplies the adapters' one second matrix
    (`[1, rows * rank, width]`: every batch row's group reads it, `templates.gemm.shares_matrix`), no bank of
    it a batch row, its two groups its epilogue's batch rows' columns alone; and its matrix's gradient one
    kernel gradient over every routed row, no gradient a group summed after (row 17847)."""
    from dew.nn import attention_residuals
    from dew.nn.kernels import generation, grouped_matmul, tuning

    batch, tokens, width, rows, rank, count = 2, 64, 128, 3, 8, 4
    rng = np.random.default_rng(17847)
    streams = tuple(jnp.asarray(rng.standard_normal((batch, tokens, width)), jnp.bfloat16)
                    for _ in range(count + 1))
    at = jnp.asarray(knot_weights(rng.uniform(size=(batch, 1)), rows), jnp.float32)
    queries, bias = (jnp.asarray(0.5 * rng.standard_normal(shape), jnp.float32)
                     for shape in ((rows, width), (rows, count, width)))
    adapters = tuple(jnp.asarray(rng.standard_normal(shape) / 8, jnp.float32)
                     for shape in ((rows, width, rank), (rows, rank, width)))

    def departed(streams, tables):
        *values, state = streams
        sources = tuple(attention_residuals._formed(each) for each in values)
        return attention_residuals._adapted_shift(sources, at, state, STARTS, tables, None, norm_eps=1e-6,
                                                  scaled=True)

    def step(streams, adapter_b):
        tables = ReadTables(queries, bias, adapters[0], adapter_b)
        shifted, pull = jax.vjp(departed, streams, tables)
        return pull(jnp.ones_like(shifted))

    with (generation.assumed("sm103"), generation.chosen(grouped_matmul="mosaic"),
          tuning.seen() as launched):
        jax.eval_shape(step, streams, adapters[1])
    depth = rows * rank
    shifts = [each.arguments.arguments for each in launched if isinstance(each.op, grouped_matmul.MosaicGmm)
              and each.arguments.arguments["tokens"].shape == (batch * tokens, depth)]
    assert shifts, launched
    assert all(call["kernel"].shape == (1, depth, width) and call["sizes"].shape == (batch,)
               for call in shifts), shifts
    gradients = [each.arguments.arguments for each in launched
                 if isinstance(each.op, grouped_matmul.MosaicTgmm)
                 and each.arguments.arguments["tokens"].shape == (batch * tokens, depth)]
    assert gradients and all(call["sizes"].shape == (1,) for call in gradients), gradients


def _assert_shifts_launch(launched, rows: int, depth: int, width: int, dtype) -> None:
    """The adapters' second products a step launched (`tuning.seen`'s), each its `rows` tokens' `[rows,
    depth]` (the read's time rows' ranks) by `[depth, width]`: every one shifts its stream in its epilogue,
    the stream its first side and its output in the stream's `dtype` (no wide departure handed out and added
    apart, `attention_residuals._bound_shift`), and each one's reverse launched (its matrix's gradient, a
    kernel gradient over those rows)."""
    from dew.nn.kernels import grouped_matmul

    products = [each.arguments.arguments for each in launched if isinstance(each.op, grouped_matmul.MosaicGmm)
                and each.arguments.arguments["tokens"].shape == (rows, depth)
                and each.arguments.arguments["kernel"].shape[-1] == width]
    assert products, launched
    for call in products:
        state, *_ = call["epilogue_operands"]
        assert state.shape == (rows, width) and state.dtype == dtype, call
        assert jnp.dtype(call["out_dtype"]) == dtype, call
    assert any(isinstance(each.op, grouped_matmul.MosaicTgmm) and each.arguments.arguments["tokens"].shape
               == (rows, depth) for each in launched), launched


@pytest.mark.parametrize("scaled, mixture", [(True, False), (False, False), (False, True)],
                         ids=["scaled", "unscaled", "unscaled mixture"])
def test_an_anchored_departure_reads_its_formula(scaled, mixture):
    """An anchored site's departure (`attention_residuals.anchored_departure`) of drawn sources, queries,
    identity queries, keys and biases on par with a NumPy reading of its formula (check 1): each source's
    score its content query's dot with its normalized rows, over the root of the width where `scaled`, plus
    its identity query's dot with the source's key (`mixed_sources.portable_departure`); of no bias, the
    softmax mixture of
    the sources less the stream they sum to (`ResidualReads.anchored` False); and a rank-one adapter's maps
    mixed by their outputs, not their factors."""
    # Orthogonal rank-one maps distinguish mixing their outputs from mixing their factors.
    a, b = jnp.eye(2)[..., None], jnp.eye(2)[:, None]
    tables = ReadTables(jnp.zeros((2, 2)), jnp.zeros((2, 1, 2)), a, b)
    adapted = anchored_departure((jnp.ones((1, 2)),), (1.0,), jnp.array([0.25, 0.75]), tables, norm_eps=0.0)
    np.testing.assert_array_equal(adapted, [[0.25, 0.75]])
    starts = (1.0, 0.5, 0.5, 1.0)

    def draw(seed):
        rng = np.random.default_rng(seed)
        values = tuple(rng.standard_normal((2, 3, 16)).astype(np.float32) for _ in starts)
        at = np.asarray(knot_weights(rng.uniform(size=(2, 3)), 3), np.float32)
        queries, identities = ((0.5 * rng.standard_normal((3, 16))).astype(np.float32) for _ in range(2))
        bias = (0.5 * rng.standard_normal((3, len(starts), 16))).astype(np.float32)
        keys = rng.standard_normal((len(starts), 16)).astype(np.float32)
        return values, at, queries, bias, identities, keys

    def departed(values, at, queries, bias, identities, keys):
        tables = ReadTables(queries, None if mixture else bias, identities=identities, keys=keys)
        return anchored_departure(values, starts, at, tables, norm_eps=1e-6, scaled=scaled)

    def formula(dtype):
        form = {"scaled": scaled, "mixture": mixture}
        return as_given(lambda *drawn: _numpy_departure(*drawn, starts, dtype, **form))

    assert_as_exact(departed, formula(np.float32), draw, "an anchored departure", seeds=DEPARTURE_SEEDS,
                    truth_fn=formula(np.float64))


def test_a_differential_loops_reference_norm_launches_on_each_shards_rows():
    """A residual-read loop's differential attention (`ResidualReads.differential_attention`), its later
    pass's reference strength read off the stream's unweighted RMS norm, its training step lowered for H100s
    with the fused norm chosen: on an automatic data axis splitting its rows it runs the launches it runs on
    one device, the reference's norm placed as a residual's (`norms.residual_rmsnorm`), where on the data
    axis the chosen norm refused its unnamed placement."""
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.sharding import placing

    reads = ResidualReads(1, TimeReads(3), differential_attention=True)
    model = CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False,
                                 "loop": Loop(2, step_norm=False, rule=reads)})
    tokens = jax.ShapeDtypeStruct((2, 12), jnp.int32)
    variables = nn.unbox(jax.eval_shape(model.init, jax.random.key(0), tokens))

    def step(variables, tokens):
        return jax.grad(lambda params: jnp.sum(model.apply({**variables, "params": params}, tokens)))(
            variables["params"])

    def launches(placed: Expected | None) -> list[str]:
        # Each launch by its kernel's name, its digest (`__l...`, the launch's identity) dropped.
        with (nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)),
              generation.chosen(rms_norm="pallas")):
            calls = kernel_calls(lowered_for(step, (variables, tokens), "sm90", placed), unrun=True)
        return sorted(call.name.split("__l")[0] for call in calls)

    whole = launches(None)
    assert "rms_norm_forward" in whole, whole
    assert launches(Expected((("data", 2),), (None, PartitionSpec("data")), frozenset())) == whole


@pytest.mark.parametrize("reads", [ResidualReads(1, PassReads(3), previous_weight=0.5),
                                   ResidualReads.loop_res(1, PassReads(3), previous_weight=0.5,
                                                          differential_attention=True)],
                         ids=["anchored", "loop res, differenced"])
def test_a_residual_read_loops_cached_decode_is_its_prefills(reads):
    """A residual-read loop's cached decode, a token at a time after its prompt's prefill, scores each place
    as the prefill of its prefix does (check 1): anchored reads, and LoopRes's (`ResidualReads.loop_res`: its
    layers' and feed-forwards' mixtures of their sources by their keys, and each pass's core read) beside a
    differential attention (`differential_attention`), its reference's queries reading the one cache, each
    head normed once by its drawn scale (a decoding token's reference queries were normed twice, which
    norms of unit scale hid)."""
    looped = decoder(Loop(3, step_norm=False, rule=reads))
    drawn = model_draw(looped, (2, 12), VOCAB)
    prompt = 8

    def draw(seed):
        variables, tokens = drawn(seed)
        rng = np.random.default_rng(seed)
        scaled = jax.tree_util.tree_map_with_path(
            lambda path, leaf: (leaf + rng.normal(0.0, 0.3, leaf.shape).astype(leaf.dtype)
                                if any(getattr(key, "key", None) in ("q_norm", "k_norm") for key in path)
                                else leaf), variables)
        return moved_reads(scaled, seed), tokens

    def decoded(variables, tokens):
        made, step = decode_steps(looped)
        logits, cache = step(variables, made(variables, tokens.shape[0]), tokens[:, :prompt])
        steps = [logits]
        for position in range(prompt, tokens.shape[1]):
            logits, cache = step(variables, cache, tokens[:, position:position + 1])
            steps.append(logits)
        return jnp.concatenate(steps, axis=1)

    assert_as_exact(decoded, dew_path(prefixes_forward(looped, prompt)), draw,
                    "a residual-read loop's decode", seeds=WALK_SEEDS,
                    truth_fn=prefixes_forward(looped.clone(dtype=jnp.float64), prompt))


def _dit(loop: Loop | None) -> SimpleDiT:
    return SimpleDiT(patch_size=4, emb_features=32, num_layers=2, num_heads=2, mlp_ratio=1,
                     output_channels=4, loop=loop)


def _middle(loop: Loop | None, depths: tuple[int, int] = (32, 32)) -> Unet:
    """A FlaxDiff U-Net whose middle stage (res, attention, res at the bottleneck) loops by `loop`."""
    return Unet(output_channels=4, emb_features=32, feature_depths=depths,
                attention_configs=(None, Stage(heads=2)), num_res_blocks=1, num_middle_res_blocks=1,
                norm_groups=4, loop=loop)


@pytest.mark.parametrize("looped", [_dit, _middle], ids=["dit", "u-net middle stage"])
def test_a_looped_stack_is_its_stack_at_one_pass_and_its_refined_query_reads_its_walk(looped):
    images, noise = jax.random.normal(jax.random.key(1), (2, 8, 8, 4)), jnp.array([0.3, 0.7])
    once = looped(Loop(1, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    variables = moved_reads(once.init(jax.random.key(0), images, noise), 3)
    np.testing.assert_array_equal(once.apply(variables, images, noise),
                                  looped(None).apply(without_reads(variables), images, noise))
    twice = looped(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    variables = moved_reads(twice.init(jax.random.key(0), images, noise), 4)
    _, state = twice.apply(variables, images, noise, mutable=[REFINEMENT])
    anchor, first, last = (jnp.asarray(state[REFINEMENT][name][0]) for name in ("anchor", "first", "last"))
    np.testing.assert_array_equal(
        twice.apply(variables, anchor, first, 0.0, temb=noise, method="refined"), last)


@pytest.mark.parametrize("looped", [_dit, _middle], ids=["dit", "u-net middle stage"])
def test_a_looped_stacks_count_holds_a_core_read_each_pass(looped):
    """A looped DiT's or U-Net middle stage's count (`image_flops`, `spatial_flops`) holds its core read once
    a pass, its first pass's among them (`ResidualReads.core_read`, `decoder_counts.first_read_flops`): the
    count of a loop of three passes with it less the count without it is three of its core reads, which
    one pass's count with it less one pass's without is one of."""
    def counted(passes: int, *, core: bool) -> float:
        model = looped(Loop(passes, step_norm=False, rule=ResidualReads(1, TimeReads(3), core_read=core)))
        if isinstance(model, SimpleDiT):
            return model.image_flops(model.image_lengths((8, 8, 4), 2), 4)
        return model.spatial_flops((8, 8, 4), 2)

    one, three = (counted(passes, core=True) - counted(passes, core=False) for passes in (1, 3))
    assert one > 0 and three == 3 * one, (one, three)


def test_a_looped_decoders_count_holds_its_feed_forwards_reads_each_later_pass():
    """A residual-read decoder's count (`model_flops`) holds its feed-forwards' reads
    (`ResidualReads.sublayers`) once each later pass: over three passes the count with them less the count
    without is twice what it is over two."""
    lengths = np.array([12, 12])

    def counted(passes: int, *, sublayers: bool) -> float:
        reads = ResidualReads(1, TimeReads(3), identity_keys=True, sublayers=sublayers)
        return decoder(Loop(passes, step_norm=False, rule=reads)).model_flops(lengths)

    two, three = (counted(passes, sublayers=True) - counted(passes, sublayers=False) for passes in (2, 3))
    assert two > 0 and three == 2 * two, (two, three)


def test_a_refined_evaluations_count_holds_its_routers_changes_by_pass():
    """A refined evaluation's count (`refined_flops`) of a looped MoE decoder whose routers change by pass
    (`Loop.router_deltas`) holds each token's product of its routers' rows of change, which it reads at its
    own time: with them less without, it grows with the rows its reads hold, five knots' five thirds of
    three's."""
    from dew.nn.backbones.decoder_block import Mixture

    lengths = np.array([12, 12])

    def counted(knots: int, *, deltas: bool) -> float:
        loop = Loop(2, step_norm=False, router_deltas=deltas, rule=ResidualReads(1, TimeReads(knots)))
        model = CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False,
                                     "loop": loop, "mixture": Mixture(experts=4, top_k=2)})
        return model.refined_flops(lengths)

    three, five = (counted(knots, deltas=True) - counted(knots, deltas=False) for knots in (3, 5))
    assert three > 0 and 3 * five == 5 * three, (three, five)


def test_a_refined_query_reads_its_routers_changes_by_pass_as_its_walks_pass_did():
    """A looped MoE decoder whose routers change by pass (`Loop.router_deltas`), its changes moved off zero:
    its refined query from the walk's first estimate at its later pass's time is that pass's estimate, its
    routers reading the rows the pass read, and one at each row's own time (`[B]`, weights `[B, 1, rows]`)
    reads them over each row's tokens (row 16812)."""
    from flax.traverse_util import flatten_dict, unflatten_dict

    from dew.nn.backbones.decoder_block import Mixture

    loop = Loop(2, step_norm=False, router_deltas=True, rule=ResidualReads(1, TimeReads(3)))
    looped = CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False, "loop": loop,
                                  "mixture": Mixture(experts=4, top_k=2)})
    tokens = ids()
    variables = nn.unbox(looped.init(jax.random.key(0), tokens))
    flat = flatten_dict(variables["params"])
    deltas = [path for path in flat if path[-1] == "pass_delta"]
    assert deltas, sorted(flat)
    key = jax.random.key(16812)
    moved = {path: jax.random.normal(jax.random.fold_in(key, index), np.shape(flat[path]))
             for index, path in enumerate(deltas)}
    variables = {**variables, "params": unflatten_dict({**flat, **moved})}
    _, state = looped.apply(variables, tokens, mutable=[REFINEMENT])
    anchor, first, last = (jnp.asarray(state[REFINEMENT][name][0]) for name in ("anchor", "first", "last"))
    queried = looped.apply(variables, anchor, first, 0.0, tokens, method="refined")
    np.testing.assert_array_equal(queried, last)
    # A row's own time, its rows of change read over each of its tokens (`moe.Router.logits`).
    by_row = looped.apply(variables, anchor, first, jnp.zeros(tokens.shape[0]), tokens, method="refined")
    assert np.shape(by_row) == np.shape(last) and np.isfinite(np.asarray(by_row)).all()


def _unet(loop: Loop | None) -> UNet2DCondition:
    return UNet2DCondition(stages=(UNetStage(32, 2, depth=2, loop=loop),), blocks_per_level=1, norm_groups=8)


def test_a_looped_spatial_attention_block_is_its_block_at_one_pass_and_refined_reads_each_sites_walk():
    images, noise = jax.random.normal(jax.random.key(1), (1, 8, 8, 4)), jnp.array([0.4])
    condition = DenoisingCondition(context=jax.random.normal(jax.random.key(2), (1, 3, 16)))
    once = _unet(Loop(1, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    variables = moved_reads(once.init(jax.random.key(0), images, noise, conditioning=condition), 5)
    np.testing.assert_array_equal(once.apply(variables, images, noise, conditioning=condition),
                                  _unet(None).apply(without_reads(variables), images, noise,
                                                    conditioning=condition))
    twice = _unet(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    variables = twice.init(jax.random.key(0), images, noise, conditioning=condition)
    called = []

    def recorded(next_fn, args, kwargs, context):
        if isinstance(context.module, BasicTransformerBlock) and context.method_name == "__call__":
            called.append(tuple(context.module.path))
        return next_fn(*args, **kwargs)

    with nn.intercept_methods(recorded):
        _, state = twice.apply(variables, images, noise, conditioning=condition, mutable=[REFINEMENT])
    forward = set(called)
    sites = twice.refined_sites()
    assert set(sites) == {"down_0/attention_0", "middle_attention", "up_0/attention_0", "up_0/attention_1"}
    for site in sites:
        sown = state[REFINEMENT]
        for key in site.split("/"):
            sown = sown[key]
        anchor, first, last = (jnp.asarray(sown[name][0]) for name in ("anchor", "first", "last"))
        called.clear()
        with nn.intercept_methods(recorded):
            refined = twice.apply(variables, anchor, first, 0.0, condition.context, site=site,
                                  method="refined")
        np.testing.assert_array_equal(refined, last)
        steps = tuple(site.split("/"))
        assert set(called) == {path for path in forward if path[:len(steps)] == steps}


def test_a_u_net_looping_by_pass_lists_no_refined_site_and_counts_no_query():
    images, noise = jax.random.normal(jax.random.key(1), (1, 8, 8, 4)), jnp.array([0.4])
    condition = DenoisingCondition(context=jax.random.normal(jax.random.key(2), (1, 3, 16)))
    by_pass = _unet(Loop(2, step_norm=False, rule=ResidualReads(1, PassReads(2))))
    variables = by_pass.init(jax.random.key(0), images, noise, conditioning=condition)
    out, sown = by_pass.apply(variables, images, noise, conditioning=condition, mutable=[REFINEMENT])
    assert out.shape == images.shape and sown.get(REFINEMENT, {}) == {}
    assert by_pass.refined_sites() == {}


SPAN_SEEDS = 16
"""Paired draws for a loop whose passes are recomputed, against the same loop keeping its spans' residuals."""


@attending("reference")
def test_a_recomputed_residual_read_loop_draws_its_forwards_masks_again():
    """A training step of a residual-read loop whose layers draw dropout masks and whose passes are recomputed
    (`Loop.remat`): each pass's span's reverse applies its sub-blocks again in the run's own scope
    (`scoped.applied_in_scope`), drawing its forward's masks, so its logits and every gradient are those of
    the same loop recomputing nothing, whose spans keep their sub-blocks' pullbacks (check 1, row 17115)."""
    from model_support import with_logit_cotangent
    from test_loop import VOCAB, _results, drawn, tiny

    loop = Loop(3, layers=(0, 6), step_norm=False, rule=ResidualReads(3, TimeReads(3)))
    kept = tiny(num_layers=6, dtype="float32", dropout_rate=0.25, loop=loop)
    recomputed = kept.clone(loop=dataclasses.replace(loop, remat=True))

    def run(model):
        return _results(functools.partial(model.apply, train=True, rngs={"dropout": jax.random.key(17115)}))

    draw = with_logit_cotangent(drawn(kept, 16, 8), VOCAB, 0x115)
    assert_as_exact(run(recomputed), dew_path(run(kept)), draw,
                    "a recomputed residual-read loop's dropout masks",
                    seeds=SPAN_SEEDS, truth_fn=run(kept.clone(dtype=jnp.float64)))


@pytest.mark.parametrize("mixer", ["attention", "in-context memory"])
def test_a_cut_residual_read_loop_holds_its_window_where_a_step_hands_streams_no_layer_draws(mixer):
    """A training step of a residual-read loop whose first pass spans its sub-blocks (`spanned.spanned_run`),
    a count of its passes given per call under a cut (`Loop.backprop_steps`), handed a dropout and a
    stochastic-rounding stream no layer of it draws from (no dropout rate, no quantizer), its layers
    attention or in-context memories whose networks draw none: its later passes run as held passes and a
    window (`loop_window.window_taken`), as the same step handed no stream does, its compiled temporaries
    within a tenth of theirs, its loss and every gradient theirs (row 17641: the span's draw of a key a row
    of each stream it held counted as its passes' draw, and the step ran one scan of every pass, keeping
    each pass's residuals; row 17711: a memory's draw of a key a token of each stream alike)."""
    from test_loop import tiny, tokens

    from dew.nn.backbones.layer_plan import LayerKind
    from dew.nn.memory import InContextMemory, LinearMemory, Objective
    from dew.nn.mixers.memory import InContextMemoryMixer

    loop = Loop(8, layers=(0, 6), step_norm=False, backprop_steps=1, rule=ResidualReads(3, TimeReads(3)))
    memory = InContextMemoryMixer(InContextMemory(network=LinearMemory(), objective=Objective("dot")))
    layers = ({} if mixer == "attention" else
              {"layer_types": ("memory",) * 6, "kinds": {"memory": LayerKind(mixer=memory)}})
    model = tiny(num_layers=6, dtype="float32", loop=loop, **layers)
    ids = tokens(jax.random.key(1))
    variables = nn.unbox(model.init(jax.random.key(0), ids))
    params, count = variables["params"], jnp.int32(6)

    def step(streams):
        def loss(params, count):
            logits = model.apply({**variables, "params": params}, ids, train=True, rngs=streams,
                                 loop_passes=count)
            return jnp.mean(jnp.square(logits))
        return jax.jit(jax.value_and_grad(loss))

    handed = step({"dropout": jax.random.key(17641), "stochastic_rounding": jax.random.key(17642)})
    bare = step(None)
    (value, gradients), (bare_value, bare_gradients) = handed(params, count), bare(params, count)
    np.testing.assert_array_equal(np.asarray(value), np.asarray(bare_value))
    assert_leaves_equal(gradients, bare_gradients)
    streamed, unstreamed = (run.lower(params, count).compile().memory_analysis().temp_size_in_bytes
                            for run in (handed, bare))
    assert streamed < 1.1 * unstreamed, (streamed, unstreamed)


@attending("reference")
@pytest.mark.parametrize("reads", [True, False], ids=["residual reads", "plain"])
def test_a_recomputed_loops_reverse_applies_the_interceptors_its_forward_ran_under(reads):
    """A loop whose passes are recomputed (`Loop.remat`), plain or reading residuals, its forward run inside
    `jax.vjp` under a caller's Flax method interceptor scaling its layers' feed-forwards by a trainable
    coefficient the loss is differentiated in, its pullback run after the interceptor's block closed: its
    reverse recomputes each span's sub-blocks by the program its forward staged, intercepted, what that
    program closes over (the coefficient) an operand of the span's rule (`spanned._staged`), so its logits,
    every parameter's gradient and the coefficient's are those of the same loop keeping its forward's
    residuals (check 1; row 17115's review: the reverse applied them under whatever was installed where it
    ran, here none, and closed over the coefficient again, taking no cotangent of it)."""
    from model_support import with_logit_cotangent
    from test_loop import VOCAB, drawn, tiny

    rule = ResidualReads(3, TimeReads(3)) if reads else None
    kept = tiny(num_layers=6, dtype="float32", loop=Loop(3, layers=(0, 6), step_norm=False, rule=rule))
    recomputed = kept.clone(loop=dataclasses.replace(kept.loop, remat=True))

    def run(model):
        def results(variables, ids, cotangent, scale):
            def forward(variables, scale):
                def scaled(call, args, kwargs, context):
                    out = call(*args, **kwargs)
                    mlp = context.method_name == "__call__" and context.module.path[-1:] == ("mlp",)
                    return scale.astype(out.dtype) * out if mlp else out

                with nn.intercept_methods(scaled):
                    return model.apply(variables, ids, train=True)
            logits, pull = jax.vjp(forward, variables, scale)
            gradients, d_scale = pull(cotangent.astype(logits.dtype))
            return {"logits": logits, "gradients": gradients, "scale": d_scale}
        return jax.jit(results)

    plain = with_logit_cotangent(drawn(kept, 16, 8), VOCAB, 0x116)

    def draw(seed):
        # The coefficient drawn beside the variables, widened with them for the truth.
        return (*plain(seed), np.float32(1.25 + seed / 64))
    assert_as_exact(run(recomputed), dew_path(run(kept)), draw,
                    "a recomputed loop's reverse, its forward intercepted",
                    seeds=SPAN_SEEDS, truth_fn=run(kept.clone(dtype=jnp.float64)))


@attending("reference")
@pytest.mark.parametrize("wrapper", ["qwix", "dew"], ids=["Qwix alone", "Dew's quantization"])
def test_a_recomputed_loop_quantized_takes_its_quantized_forwards_gradient_through_its_spans(wrapper):
    """A float64 loop whose passes are recomputed (`Loop.remat`), quantized to int8, by Qwix's QAT provider
    directly (`qwix.quantize_model`, which sets none of Dew's own quantization contexts and installs its hooks
    for the model's call alone) or through Dew's own (`Quantization.apply`, under its interceptor and
    quantized trace): each pass's run one span (`spanned.spanned_run`, its endpoints named in the step's
    program), its reverse recomputing each sub-block by the program its forward staged, quantized
    (`spanned._staged`), so every gradient is that of the same loop keeping its forward's residuals within a
    float32 rounding, the two computing alike in float64 (row 17115's review: the reverse, run after the call
    returned, recomputed its sub-blocks' products unquantized, a percent off; and a run under Dew's
    quantization took no span, keeping every sub-block's offsets whole)."""
    qwix = pytest.importorskip("qwix")
    from arm_arithmetic import on_float64_device
    from reference_error import assert_within_roundings
    from test_loop import VOCAB, drawn, tiny

    from dew.nn import programs
    from dew.nn.backbones.spanned import SPANNED_ENDPOINTS
    from dew.quantization import Quantization

    kept = tiny(num_layers=6, dtype="float64", loop=Loop(3, layers=(0, 6), step_norm=False))

    def quantized(model):
        if wrapper == "qwix":
            rules = [qwix.QtRule(module_path=".*_proj", weight_qtype=jnp.int8, act_qtype=jnp.int8)]
            return qwix.quantize_model(model, qwix.QtProvider(rules))
        return Quantization(dtype="int8", patterns=(".*_proj",)).apply(model)

    def gradients(model, variables, ids, cotangent):
        applied = quantized(model)

        def loss(params):
            return jnp.sum(applied.apply({**variables, "params": params}, ids, train=True) * cotangent)
        return jax.jit(jax.grad(loss)), jax.grad(loss)

    def named(jaxpr) -> list[str]:
        held = [str(each.params.get("name")) for each in jaxpr.eqns if each.primitive.name == "name"]
        return held + [name for each in jaxpr.eqns for body in programs.bodies(each) for name in named(body)]

    with jax.enable_x64(new_val=True), on_float64_device():
        variables, ids = drawn(kept, 16, 8)(0)
        variables = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64), variables)
        cotangent = jnp.asarray(np.random.default_rng(17115).normal(size=(*ids.shape, VOCAB)), jnp.float64)
        want = gradients(kept, variables, ids, cotangent)[0](variables["params"])
        recomputed = kept.clone(loop=dataclasses.replace(kept.loop, remat=True))
        compiled, traced = gradients(recomputed, variables, ids, cotangent)
        got = compiled(variables["params"])
        assert SPANNED_ENDPOINTS in named(jax.make_jaxpr(traced)(variables["params"]).jaxpr)
    for (path, leaf), other in zip(jax.tree_util.tree_leaves_with_path(want), jax.tree.leaves(got),
                                   strict=True):
        truth, ours = np.asarray(leaf), np.asarray(other)
        np.testing.assert_array_equal(ours[truth == 0], 0, err_msg=jax.tree_util.keystr(path))
        assert_within_roundings(ours[truth != 0], truth[truth != 0], roundings=1, dtype=jnp.float32)


@pytest.mark.parametrize("watcher", ["an interceptor", "a watch"])
@pytest.mark.parametrize("reads", [True, False], ids=["residual reads", "plain"])
def test_a_recomputed_loops_spans_meet_what_names_their_layers_by_path(reads, watcher):
    """A training forward of a loop whose passes are recomputed (`Loop.remat`), each pass's run one span
    (`spanned.spanned_run`), whose layers' feed-forwards a caller's Flax method interceptor takes by their
    paths, or a watch names by path (`inspection.watching`): the interceptor meets each at the path it meets
    where a caller's capture keeps the passes in the decoder's scope (an `intermediates` collection open),
    and the watch reports every one it reports there. The spans applied each layer as a model of its own, at
    paths no interceptor of the caller's named, and the watch's reports went missing (row 17115): its layers
    now apply in the run's own scope (`scoped.applied_in_scope`)."""
    from test_loop import tiny, tokens

    from dew.nn.inspection import INSPECTED, watching

    rule = ResidualReads(3, TimeReads(3)) if reads else None
    model = tiny(num_layers=6, dtype="float32",
                 loop=Loop(3, layers=(0, 6), step_norm=False, rule=rule, remat=True))
    ids = tokens(jax.random.key(3), length=8)
    variables = model.init(jax.random.key(0), ids)

    def met(*collections) -> set:
        if watcher == "a watch":
            with watching(("layers_*/mlp",)):
                sown = model.apply(variables, ids, train=True, mutable=[INSPECTED, *collections])[1]
            return {jax.tree_util.keystr(path)
                    for path, _ in jax.tree_util.tree_leaves_with_path(sown.get(INSPECTED, {}))}
        paths = set()

        def seen(call, args, kwargs, context):
            if context.method_name == "__call__" and context.module.path[-1:] == ("mlp",):
                paths.add(context.module.path)
            return call(*args, **kwargs)

        with nn.intercept_methods(seen):
            model.apply(variables, ids, train=True, mutable=list(collections))
        return paths

    scoped = met("intermediates")
    assert scoped and met() == scoped, (met(), scoped)


def test_a_local_save_lists_span_forward_fuses_no_more_than_the_list_alone():
    """A recomputed loop's bf16 training step reading its residuals three layers at a time, compiled for a
    GPU, its blocks under a save list whose spans' reverses recompute each sub-block outside it
    (`RematPolicy.spanned_local`): its span forward computes its layers as their rung does, under no
    checkpoint, the one program its reverse replays (`decoder_block.span_forward`), so the step holds no
    more fusions than under the list alone (row 17115's review: the forward ran as no rung does, nine fusions
    more; a replay staged apart, as no rung does, held one more)."""
    from jax.sharding import Mesh
    from test_loop import tiny

    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.telemetry import hlo

    listed = REMAT_POLICIES["minimal"]
    ids = jnp.zeros((4, 128), jnp.int32)

    def fusions(rung) -> int:
        loop = Loop(3, layers=(0, 6), step_norm=False, rule=ResidualReads(3, TimeReads(3)), remat=True)
        model = tiny(num_layers=6, dtype="bfloat16", remat=rung, loop=loop)
        tree = jax.eval_shape(model.init, jax.random.key(0), ids)

        def loss(params):
            return jnp.sum(model.apply({**tree, "params": params}, ids, train=True), dtype=jnp.float32)

        with jax.set_mesh(Mesh(compile_only_gpus("sm103", 1), ("data",))):
            compiled = jax.jit(jax.value_and_grad(loss)).lower(tree["params"]).compile()
        return sum(each.opcode == "fusion" for module in hlo.compiled_modules(compiled)
                   for each in hlo.instructions(module))

    assert fusions(dataclasses.replace(listed, spanned_local=True)) <= fusions(listed)


def test_a_span_stages_its_sub_block_from_its_rows_types_alone():
    """A span's sub-block program (`spanned._staged`) is staged from the types of its stacked rows: banks of
    weights and of keys given as their shapes alone stage the program a row of them then runs (row 17398: an
    eager call read a row of each bank on its device to stage it)."""
    from dew.nn.backbones import spanned

    def row(index, others, rng, metadata, weights, rows, stream, initial, fixed, row_weights, read):
        return stream * weights

    stream = jnp.ones(3)
    banks = (jax.ShapeDtypeStruct((2, 3), jnp.float32), {}, jax.ShapeDtypeStruct((2,), jnp.int32), None)
    program, hoisted = spanned._staged(row, (*banks, stream, None, None, None), [], (), forward=False)
    ran = program(jnp.zeros((), jnp.int32), {}, jnp.zeros((), jnp.int32), [], jnp.full(3, 2.0), None, stream,
                  None, None, None, [], *hoisted)
    np.testing.assert_array_equal(np.asarray(ran), np.full(3, 2.0))



@pytest.mark.parametrize("head", [{"loop": Loop(2, layers=(0, 4), step_norm=False,
                                               rule=ResidualReads(2, TimeReads(2)))},
                                  {"loop": None, "logits_scaling": 4.0}], ids=["a loop's", "a scaled head's"])
def test_a_bf16_tied_heads_logits_are_its_output_tables(head):
    """A bf16 decoder whose head is tied to its embeddings, handed float32 final states (a looped stack
    leaves them wide; a head scaling its states, `logits_scaling`, divides them in float32): its logits
    (`logits_from_hidden`) are its output table's (`OutputTable.logits`, the chunked loss's head) bit for
    bit at the default precision, each a product of the model's compute dtype's operands, as an untied
    head's and the reference's bf16 head are (a tied head that followed its states and a table that took
    the model's dtype trained other logits than a draw sampled)."""
    from test_loop import tiny

    model = tiny(num_layers=4, dtype="bfloat16", tie_embeddings=True, **head)
    tokens = ids(length=8, seed=1)
    variables = jax.jit(model.init)(jax.random.key(0), tokens)
    states = jax.eval_shape(functools.partial(model.apply, method="hidden_states"), variables, tokens)
    hidden = jax.random.normal(jax.random.key(1), states.shape, jnp.float32)
    # At the default precision a bf16 run's products take (`operand_precision`), as a GPU run's do.
    with jax.default_matmul_precision("default"):
        logits = jax.jit(functools.partial(model.apply, method="logits_from_hidden"))(variables, hidden)
        table = model.bind(variables).output_table()
        assert table is not None
        tabled = jax.jit(table.logits)(hidden)
    np.testing.assert_array_equal(logits, tabled.astype(logits.dtype))

def test_spanned_chunk_matches_unchunked_with_uneven_chunks_sows_and_interceptors():
    """`RematPolicy.spanned_chunk` splits a periodic `spanned_local` sub-block into physical replay chunks
    (both even and uneven), preserving `SPANNED_ENDPOINTS`, auxiliary sows, Flax interceptors, and Check 1
    float64 gradient parity across Pass 1 and two later passes in BF16, the later ones reading each of the
    rule's two knots and the memory carried between them (row 19319). Every draw's variables come of one
    compiled init: an eager one dispatched each primitive of the loop's init apart at each of the gate's
    draws, 8 s and a cache of programs a draw, which ran the site to 596 s and its process to 6.6 GB (row
    19296)."""
    from dew.nn.backbones.decoder_block import (
        REMAT_POLICIES,
        Mixture,
        RematPolicy,
        remat_policy,
        remat_record,
    )
    from dew.nn.backbones.spanned import SPANNED_ENDPOINTS

    with pytest.raises(ValueError):
        RematPolicy(save=("o_proj",), spanned_local=False, spanned_chunk=2)
    with pytest.raises(ValueError):
        RematPolicy(save=("o_proj",), spanned_local=True, spanned_chunk=0)
    pol = dataclasses.replace(REMAT_POLICIES["minimal"], spanned_local=True, spanned_chunk=2)
    assert remat_policy(remat_record(pol)) == pol

    rule = ResidualReads(
        block_size=4, read_at=TimeReads(knots=2, anchor_shift=True),
        previous_weight=0.0, adapter_rank=4, memory_lanes=1,
        identity_keys=True, core_read=True,
    )
    base_kw = {
        "vocab_size": VOCAB, "num_layers": 8, "emb_features": 64, "num_heads": 4,
        "num_kv_heads": 2, "head_dim": 16, "mlp_features": 128, "tie_embeddings": False,
        "mixture": Mixture(experts=4, top_k=2),
        "loop": Loop(steps=3, step_norm=False, remat=True, backprop_steps=3, sampler="exp", rule=rule),
    }
    base_pol = dataclasses.replace(REMAT_POLICIES["save_dot_with_context_except_mlp"], spanned_local=True)
    m_ref = CausalTransformer(**base_kw, dtype=jnp.bfloat16, remat=base_pol)
    m_c2 = CausalTransformer(**base_kw, dtype=jnp.bfloat16,
                             remat=dataclasses.replace(base_pol, spanned_chunk=2))
    m_c3 = CausalTransformer(**base_kw, dtype=jnp.bfloat16,
                             remat=dataclasses.replace(base_pol, spanned_chunk=3))
    m_f64 = CausalTransformer(**base_kw, dtype=jnp.float64, remat=None)

    tok = ids(length=16, seed=3)
    init = jax.jit(functools.partial(m_ref.init, train=True))
    variables = moved_reads(init(jax.random.key(3), tok), 3)

    def _seen_paths(model):
        paths: list[tuple[str, ...]] = []

        def intercept(call, args, kwargs, ctx):
            if ctx.method_name == "__call__":
                paths.append(ctx.module.path)
            return call(*args, **kwargs)

        with nn.intercept_methods(intercept):
            out, state = model.apply(variables, tok, train=True, mutable=["aux_losses"])
        return out, state, paths

    _, st_ref, p_ref = _seen_paths(m_ref)
    for m_chk in (m_c2, m_c3):
        _, st_c, p_c = _seen_paths(m_chk)
        assert p_c == p_ref
        assert jax.tree.structure(st_c) == jax.tree.structure(st_ref)

    def _traced(p_):
        return jnp.sum(jnp.asarray(m_c2.apply({**variables, "params": p_}, tok, train=True), jnp.float32))

    def _markers(jaxpr):
        found = set()
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "name":
                found.add(eqn.params.get("name", ""))
            for v in eqn.params.values():
                if hasattr(v, "jaxpr"):
                    found |= _markers(v.jaxpr)
                elif hasattr(v, "eqns"):
                    found |= _markers(v)
        return found

    traced_vg = jax.make_jaxpr(jax.value_and_grad(_traced))(variables["params"]).jaxpr
    assert SPANNED_ENDPOINTS in _markers(traced_vg)

    def draw(seed):
        t = ids(length=16, seed=seed + 10)
        c = jax.random.normal(jax.random.key(seed + 11), (*t.shape, VOCAB), jnp.float32) * 0.1
        v = moved_reads(init(jax.random.key(seed + 10), t), seed + 10)
        return v, t, c

    def _step(model, *, dt=jnp.float32):
        def run(v, t, c):
            def loss(p):
                y, st = model.apply({**v, "params": p}, t, train=True, mutable=["aux_losses"])
                aux = sum((jnp.sum(a.astype(dt)) for a in jax.tree.leaves(st)
                           if jnp.issubdtype(a.dtype, jnp.floating)), jnp.asarray(0.0, dt))
                return jnp.sum(jnp.asarray(y, dt) * c.astype(dt)) + 0.01 * aux, y
            (_, y), g = jax.value_and_grad(loss, has_aux=True)(v["params"])
            return (y, *jax.tree.leaves(g))
        return jax.jit(run)

    m_off = CausalTransformer(**base_kw, dtype=jnp.bfloat16,
                              remat=dataclasses.replace(REMAT_POLICIES["minimal_with_context_offload_gate"],
                                                        spanned_local=True, spanned_chunk=3))
    truth_step = _step(m_f64, dt=jnp.float64)
    for m_chk, lbl in ((m_c2, "spanned_chunk=2 bf16"), (m_off, "spanned_chunk=3 offload bf16")):
        # Each row held to its own float64 value, no cancelling row sized by its terms (`terms=False`): the
        # stricter verdict, where sizing them walked the float64 program, 300 s of the site's 420.
        assert_as_exact(_step(m_chk), dew_path(_step(m_ref)), draw, lbl, seeds=8, truth_fn=truth_step,
                        terms=False)


def test_a_spanned_local_rung_offloading_a_residual_replays_its_layers_outside_their_checkpoints():
    """A `spanned_local` rung of replay chunks of two that offloads a named residual (`Residual.Q_PROJ`)
    runs a span's layers outside their checkpoints as the same rung offloading none does, its host placement
    the span's own (`recomputed_pass` offloads its `SPANNED_ENDPOINTS`): no checkpoint of a layer its
    replay would recompute again (row 19293: an offload list turned `spanned_local` off, a checkpoint a
    layer inside the chunks' replay)."""
    from jax.extend.core import primitives

    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.programs import equations
    from dew.nn.residuals import Residual

    rule = ResidualReads(block_size=4, read_at=TimeReads(knots=2, anchor_shift=True), adapter_rank=4)
    kw = {"vocab_size": VOCAB, "num_layers": 8, "emb_features": 64, "num_heads": 4, "num_kv_heads": 2,
          "head_dim": 16, "mlp_features": 128, "dtype": jnp.bfloat16,
          "loop": Loop(steps=4, step_norm=False, remat=True, backprop_steps=4, sampler="exp", rule=rule)}
    tok = ids(length=16, seed=5)
    variables = CausalTransformer(**kw).init(jax.random.key(5), tok, train=True)
    local = RematPolicy(save=(Residual.O_PROJ,), spanned_local=True, spanned_chunk=2)

    def checkpoints(remat: RematPolicy) -> int:
        model = CausalTransformer(**kw, remat=remat)

        def loss(params):
            return jnp.sum(jnp.asarray(model.apply({**variables, "params": params}, tok, train=True),
                                       jnp.float32))

        traced = jax.make_jaxpr(jax.grad(loss))(variables["params"])
        return sum(eqn.primitive is primitives.remat_p for eqn in equations(traced.jaxpr))

    # A span's layers checkpointed apart where the rung keeps none local: the spans run here.
    apart = checkpoints(dataclasses.replace(local, spanned_local=False, spanned_chunk=None))
    assert checkpoints(dataclasses.replace(local, offload=(Residual.Q_PROJ,))) == checkpoints(local) < apart



@pytest.mark.parametrize("remat", [True, False], ids=["recomputed", "kept"])
def test_a_spans_reverse_writes_its_finished_offsets_a_slot_a_step(remat):
    """A later pass's span reverse (`spanned._pulled`), its sub-blocks replayed or their pullbacks kept, gives
    each finished slot back its initial offset as it reaches the sub-block that wrote it and gathers the
    slots' cotangents in one buffer, each a slot a step: no select over the pass's whole bank of offsets
    (row 18900: each step selected the pass's final offsets against its initial ones, and split the read's
    cotangents between two banks, a bank-wide select apiece)."""
    from dew.nn.programs import equations

    rows, length, width, layers = 3, 16, 64, 12
    rule = ResidualReads(block_size=4, read_at=TimeReads(knots=2))
    model = CausalTransformer(vocab_size=VOCAB, num_layers=layers, emb_features=width, num_heads=4,
                              num_kv_heads=2, head_dim=16, mlp_features=128, dtype=jnp.bfloat16,
                              loop=Loop(steps=3, step_norm=False, remat=remat, rule=rule))
    tok = ids(rows=rows, length=length, seed=7)
    variables = model.init(jax.random.key(7), tok, train=True)

    def loss(params):
        logits = model.apply({**variables, "params": params}, tok, train=True)
        return jnp.sum(jnp.asarray(logits, jnp.float32))

    traced = jax.make_jaxpr(jax.grad(loss))(variables["params"])
    bank = (layers // rule.block_size, rows, length, width)
    shapes = [tuple(getattr(var.aval, "shape", ())) for eqn in equations(traced.jaxpr) for var in eqn.outvars]
    assert bank in shapes
    assert not [eqn for eqn in equations(traced.jaxpr) if eqn.primitive.name == "select_n"
                and any(tuple(getattr(var.aval, "shape", ())) == bank for var in eqn.outvars)]

def test_span_offsets_shared_slots_cancelling_cotangents():
    """Sharing one wide FP32 `SpanOffsets.slots()` tuple across `sum_slots` and BF16 consumers preserves
    small cancelling endpoint gradients that independent BF16 transposes would round to zero."""
    from dew.nn.pass_rules import SpanOffsets, sum_slots

    def _draw(seed):
        rng = np.random.default_rng(18772 + seed)
        return (jnp.asarray(rng.normal(size=(1, 2, 8, 16)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(5, 2, 8, 16)), jnp.bfloat16))

    def shared_grad(ent, eps):
        def loss(e, p):
            slots = SpanOffsets(e, p).slots()
            return jnp.sum(slots[-1].astype(jnp.bfloat16).astype(jnp.float32) - 0.999 * sum_slots(slots))
        return jax.grad(loss, argnums=(0, 1))(ent, eps)

    def mat_grad(ent, eps):
        def loss(e, p):
            mat = SpanOffsets(e, p).materialize()
            return jnp.sum(mat[-1].astype(jnp.bfloat16).astype(jnp.float32) - 0.999 * jnp.sum(mat, axis=0))
        return jax.grad(loss, argnums=(0, 1))(ent, eps)

    def truth_grad(ent, eps):
        def loss(e, p):
            mat = SpanOffsets(e, p).materialize()
            return jnp.sum(mat[-1].astype(jnp.float64) - 0.999 * jnp.sum(mat.astype(jnp.float64), axis=0))
        return jax.grad(loss, argnums=(0, 1))(ent.astype(jnp.float64), eps.astype(jnp.float64))

    g_sample = shared_grad(*_draw(0))
    assert bool(jnp.any(g_sample[1][-1] != 0))
    assert_as_exact(jax.jit(shared_grad), dew_path(jax.jit(mat_grad)), _draw,
                    "shared SpanOffsets slots with cancelling cotangents", seeds=8,
                    truth_fn=jax.jit(truth_grad))
