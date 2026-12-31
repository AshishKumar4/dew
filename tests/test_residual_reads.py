"""Residual reads across decoder, diffusion and spatial transformer loops."""

import contextlib
import dataclasses
import functools
import json
import math
import re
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


def decoder(loop: Loop | None, **fields) -> CausalTransformer:
    """A two-layer decoder 32 wide over `loop`, or as `fields` set it."""
    return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False, "loop": loop,
                                **fields})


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

    grads = jax.tree_util.tree_flatten_with_path(jax.jit(jax.grad(loss))(params))[0]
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
        variables = jax.eval_shape(model.init, jax.random.key(0), tokens)
        with pytest.raises(ValueError):
            jax.eval_shape(functools.partial(model.apply, loop_refining=0.5, mutable=mutable), variables,
                           tokens)
    widened = _middle(Loop(2, step_norm=False, rule=by_time), depths=(16, 32))
    with pytest.raises(ValueError):
        jax.eval_shape(widened.init, jax.random.key(0), jnp.zeros((1, 8, 8, 4)), jnp.zeros((1,)))


def test_a_residual_read_loop_of_one_pass_is_its_decoder_whatever_its_reads():
    from dew.nn.sharding import boxed, boxed_axes
    from dew.optim import muon_weight_dimension_numbers

    rule = ResidualReads(1, TimeReads(3, anchor_shift=True, shortcut=True), previous_weight=0.5,
                         adapter_rank=4, memory_lanes=2, step_gate=True)
    loop = Loop(1, step_norm=False, rule=rule, sampler="spread", horizon=5)
    looped, tokens = decoder(from_record(Loop, to_record(loop, Loop))), ids(length=4)
    variables = jax.jit(looped.init)(jax.random.key(0), tokens)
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
    variables = moved_reads(jax.jit(looped.init)(jax.random.key(0), tokens), 3)
    logits, sown = jax.jit(functools.partial(looped.apply, mutable=[REFINEMENT]))(variables, tokens)
    walk = sown[REFINEMENT]
    anchor = jnp.asarray(walk["anchor"][0])
    assert anchor.shape == (*tokens.shape, streams.hc_mult, looped.emb_features)
    assert jnp.shape(logits) == (*tokens.shape, VOCAB) and np.isfinite(np.asarray(logits)).all()
    start = walk["last"][0]
    assert isinstance(start, MemoryBank)

    refined = jax.jit(functools.partial(looped.apply, method="refined"))

    def query(tau) -> MemoryBank:
        updated = refined(variables, anchor, start, tau, tokens)
        assert isinstance(updated, MemoryBank)
        return updated

    # A row's time `[B]`, which its weights read as `[B, 1, rows]`, and a token's `[B, S]`, as `[B, S, rows]`.
    for shape in ((2,), tokens.shape):
        queried = query(TimedStep(jnp.zeros(shape).at[1].set(0.75), 0.5))
        for row, tau in enumerate((0.0, 0.75)):
            same = query(TimedStep(jnp.full(shape, tau), 0.5))
            np.testing.assert_array_equal(queried.point[:, row], same.point[:, row])
            np.testing.assert_array_equal(queried.lanes[:, row], same.lanes[:, row])

    gradients = jax.jit(jax.grad(lambda params: jnp.sum(looped.apply(
        {**variables, "params": params}, tokens))))(variables["params"])
    for name in ("loop_read_0", "loop_shift", "loop_step_gate", "loop_memory"):
        leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(gradients[name])]
        assert all(np.isfinite(leaf).all() for leaf in leaves) and any(leaf.any() for leaf in leaves), name

    crossing = decoder(Loop(2, layers=(1, 3), step_norm=False, rule=ResidualReads(1, TimeReads(3)))).clone(
        num_layers=3, hyper_connections=HyperConnections(hc_mult=4, hc_layers=(0, 2)))
    with pytest.raises(ValueError):
        jax.eval_shape(crossing.init, jax.random.key(0), tokens)

    exiting = decoder(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3)), exits=True)).clone(
        hyper_connections=streams)
    held = moved_reads(jax.jit(exiting.init)(jax.random.key(1), tokens), 4)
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


FUSED_MIXES = {"sinkhorn": "rime", "memory_blend": "rime"}
"""The fused Sinkhorn normalization's and memory blend's launches chosen (`norm_swiglu.softmax_sinkhorn`,
`norm_swiglu.memory_blend`), named so a test's route is theirs whatever its selectors would take."""


def _stepped(model):
    """`model`'s logits and every variable's gradient under a cotangent, a step's forward and reverse."""
    from reference_error import with_gradients

    def run(variables, tokens, cotangent):
        return with_gradients(lambda variables: model.apply(variables, tokens))(variables, cotangent)
    return run


def _check_explicit_sequence_lane_dots():
    """All-leading-axes-sharded Explicit `MeshSpec(sequence=2)` (`[H, 1, 32768, 4096]`, 256 MiB FP32 per
    local shard) chunks inside the local shard under `streaming_working_bytes()` in both forward and backward
    (no full-lane reverse-scan carry, compiled `sm103` f32 intervals within budget) and matches unchunked."""
    from jax.core import ShapedArray
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
    from reference_error import assert_fp32_reduction_bound, assert_rows_near

    from dew.nn import pass_rules, programs
    from dew.nn.kernels import generation
    from dew.nn.kernels.norm_swiglu import streaming_working_bytes
    from dew.training.live_buffers import assignment_of

    seq_mesh = Mesh(np.array(generation.compile_only_gpus("sm103", 2)), ("sequence",),
                    axis_types=(AxisType.Explicit,))
    with jax.set_mesh(seq_mesh), generation.assumed("sm103"):
        budget = streaming_working_bytes()
        for n_lanes in (1, 2):
            lanes_seq = jax.ShapeDtypeStruct(
                (n_lanes, 1, 32768, 4096), jnp.bfloat16,
                sharding=NamedSharding(seq_mesh, PartitionSpec(None, None, "sequence", None)))
            queries_seq = jax.ShapeDtypeStruct(
                (n_lanes, 4, 4096), jnp.float32, sharding=NamedSharding(seq_mesh, PartitionSpec()))
            traced, out_shape = jax.make_jaxpr(
                lambda l_in, q_in: pass_rules._lane_dots(l_in, q_in, 1e-6),
                return_shape=True)(lanes_seq, queries_seq)
            assert out_shape.sharding.spec == PartitionSpec(None, "sequence", None, None)

            def _seq_loss(l_in, q_in):
                return jnp.sum(pass_rules._lane_dots(l_in, q_in, 1e-6))

            bwd_traced = jax.make_jaxpr(jax.value_and_grad(_seq_loss, argnums=(0, 1)))(lanes_seq, queries_seq)
            for kind, jaxpr in (("fwd", traced.jaxpr), ("bwd", bwd_traced.jaxpr)):
                widened_max = max(
                    (int(np.prod(v.aval.shape)) * v.aval.dtype.itemsize
                     for eq in programs.equations(jaxpr)
                     if eq.primitive.name == "convert_element_type"
                     for v in eq.outvars
                     if isinstance(v.aval, ShapedArray) and v.aval.dtype == jnp.float32),
                    default=0,
                )
                assert 0 < widened_max <= budget, (kind, n_lanes, widened_max, budget)
                for eq in programs.equations(jaxpr):
                    if eq.primitive.name == "scan":
                        num_consts, num_carry = programs.scan_counts(eq)
                        carries = eq.invars[num_consts:num_consts + num_carry]
                        carry_max = max(
                            (int(np.prod(v.aval.shape)) * v.aval.dtype.itemsize
                             for v in carries if isinstance(v.aval, ShapedArray)),
                            default=0,
                        )
                        assert carry_max <= budget, (kind, n_lanes, carry_max, budget)
            comp = jax.jit(jax.value_and_grad(_seq_loss, argnums=(0, 1))).lower(
                lanes_seq, queries_seq).compile()
            intervals = assignment_of(comp).intervals()
            max_f32 = max((math.prod(iv.shape) * 4 for iv in intervals if iv.dtype == "f32"), default=0)
            assert 0 < max_f32 <= budget, (n_lanes, max_f32, budget)

    # Mixed Auto-FSDP + Explicit-sequence mesh: `manual_map(..., over=tuple(sorted(lead_axes)))` must map
    # only Explicit `sequence` so Auto `fsdp` batch sharding stays partitioned rather than replicated (21636).
    mixed_devices = np.array(generation.compile_only_gpus("sm103", 4, 268 << 30)).reshape(2, 2)
    mixed_mesh = Mesh(mixed_devices, ("fsdp", "sequence"), axis_types=(AxisType.Auto, AxisType.Explicit))
    lanes_mix = jax.ShapeDtypeStruct(
        (1, 2, 16384, 2048), jnp.bfloat16,
        sharding=NamedSharding(mixed_mesh, PartitionSpec(None, "fsdp", "sequence", None)))
    queries_mix = jax.ShapeDtypeStruct(
        (1, 5, 2048), jnp.float32, sharding=NamedSharding(mixed_mesh, PartitionSpec()))
    with jax.set_mesh(mixed_mesh), generation.assumed("sm103"):
        def _mixed_loss(l_in, q_in):
            return jnp.sum(pass_rules._lane_dots(l_in, q_in, 1e-6))

        mix_fwd = jax.make_jaxpr(lambda l_in, q_in: pass_rules._lane_dots(l_in, q_in, 1e-6))(
            lanes_mix, queries_mix)
        mix_bwd = jax.make_jaxpr(jax.value_and_grad(_mixed_loss, argnums=(0, 1)))(lanes_mix, queries_mix)
        for kind, jaxpr in (("fwd", mix_fwd.jaxpr), ("bwd", mix_bwd.jaxpr)):
            smaps = [eq for eq in programs.equations(jaxpr) if eq.primitive.name == "shard_map"]
            assert smaps and all(eq.params["newly_manual_axes"] == frozenset({"sequence"})
                                 for eq in smaps), (
                kind, [eq.params["newly_manual_axes"] for eq in smaps])
        mix_comp = jax.jit(jax.value_and_grad(_mixed_loss, argnums=(0, 1))).lower(
            lanes_mix, queries_mix).compile()
        # Local `lanes` shard per device is `[1, 1, 8192, 2048]` (16,777,216 elems), never `[1, 2, ...]`.
        mix_ivs = assignment_of(mix_comp).intervals()
        assert mix_ivs
        bf16_max = max((math.prod(iv.shape) for iv in mix_ivs if iv.dtype == "bf16"), default=0)
        assert bf16_max <= 1 * 1 * 8192 * 2048, (bf16_max, 1 * 1 * 8192 * 2048)
        f32_max = max((math.prod(iv.shape) * 4 for iv in mix_ivs if iv.dtype == "f32"), default=0)
        assert 0 < f32_max <= budget, (f32_max, budget)

    cpu_mesh = Mesh(np.array(jax.devices()[:2]), ("sequence",), axis_types=(AxisType.Explicit,))
    rng = np.random.default_rng(16710)
    for n_lanes in (1, 2):
        l_bf = jnp.asarray(rng.normal(size=(n_lanes, 1, 22, 32)).astype(np.float32), jnp.bfloat16)
        q_f32 = jnp.asarray(rng.normal(size=(n_lanes, 3, 32)).astype(np.float32), jnp.float32)
        ref = jax.jit(jax.value_and_grad(
            lambda li, qi: (jnp.sum(o := pass_rules._lane_dots(li, qi, 1e-6, chunk_bytes=1 << 30)), o),
            argnums=(0, 1), has_aux=True))(l_bf, q_f32)
        with jax.set_mesh(cpu_mesh):
            l_sh = jax.device_put(l_bf, NamedSharding(cpu_mesh, PartitionSpec(None, None, "sequence", None)))
            q_sh = jax.device_put(q_f32, NamedSharding(cpu_mesh, PartitionSpec()))
            got = jax.jit(jax.value_and_grad(
                lambda li, qi: (jnp.sum(o := pass_rules._lane_dots(li, qi, 1e-6, chunk_bytes=512)), o),
                argnums=(0, 1), has_aux=True))(l_sh, q_sh)
        assert_fp32_reduction_bound(np.asarray(got[0][1]), np.asarray(ref[0][1], np.float64),
                                    np.abs(np.asarray(ref[0][1], np.float64)) + 1.0, terms=64)
        assert_rows_near(np.asarray(got[1][0], np.float32).reshape(-1, 32),
                         np.asarray(ref[1][0], np.float32).reshape(-1, 32),
                         f"seq_lane_dots_dl H={n_lanes}", scaled=1e-2)
        assert_fp32_reduction_bound(np.asarray(got[1][1]), np.asarray(ref[1][1], np.float64),
                                    np.abs(np.asarray(ref[1][1], np.float64)) + 1.0, terms=64)


@pytest.mark.mesh(devices=2)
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
    with generation.assumed("sm90"), generation.chosen(**FUSED_MIXES, rms_norm="rime"):
        lowered = lowered_for(_stepped(looped), specs, "sm90", placed)
        calls = kernel_calls(lowered, unrun=True)
    names = [call.name for call in calls]
    # Rime's blend, norm and Sinkhorn launches, forward and reverse alike (their direction an attribute).
    launched = [call.name for call in calls if call.kind == "rime"]
    wanted = ("mhc_stream_mix", "mhc_stream_mix", "row_norm_fwd", "sinkhorn", "sinkhorn")
    assert all(launched.count(name) >= wanted.count(name) for name in wanted), names

    # Chunked `_lane_dots` matches the unchunked path (including uneven tail) on 1 device and Explicit mesh.
    from reference_error import assert_fp32_reduction_bound, assert_rows_near

    from dew.nn import pass_rules

    if rows == 1:
        rng = np.random.default_rng(11)
        lanes = jnp.asarray(rng.standard_normal((4, 2, 11, 2, 32)), jnp.bfloat16)
        queries = jnp.asarray(rng.standard_normal((4, 5, 32)), jnp.float32)

        def dots_loss(l_in, q_in, chunk_bytes):
            out = pass_rules._lane_dots(l_in, q_in, 1e-6, chunk_bytes=chunk_bytes)
            return jnp.sum(out * out), out

        ref = jax.jit(jax.value_and_grad(
            lambda l_in, q_in: dots_loss(l_in, q_in, 1 << 30),
            argnums=(0, 1), has_aux=True))(lanes, queries)
        got = jax.jit(jax.value_and_grad(
            lambda l_in, q_in: dots_loss(l_in, q_in, 2048),
            argnums=(0, 1), has_aux=True))(lanes, queries)
        out_ref = np.asarray(ref[0][1], np.float64)
        assert_fp32_reduction_bound(np.asarray(got[0][1]), out_ref, np.abs(out_ref) + 1.0, terms=64)
        assert_rows_near(np.asarray(got[1][0], np.float32).reshape(-1, 32),
                         np.asarray(ref[1][0], np.float32).reshape(-1, 32),
                         "chunked_lane_dots_dl", scaled=1e-2)
        dq_ref = np.asarray(ref[1][1], np.float64)
        assert_fp32_reduction_bound(np.asarray(got[1][1]), dq_ref, np.abs(dq_ref) + 1.0, terms=64)
    else:
        _check_explicit_sequence_lane_dots()


@pytest.mark.gpu(reason="the fused Sinkhorn and blend launches, Rime's, on a GPU")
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
    stream (a constant the reverse of a scan keeps, of no operand) hands none on: no launch's span of the
    step, forward or reverse, reading the stream writes a float32 stream."""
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

    stream = (*tokens.shape, looped.emb_features)

    def streams(atoms, dtype):
        return any(isinstance(atom.aval, ShapedArray) and atom.aval.shape == stream
                   and atom.aval.dtype == dtype for atom in atoms)

    # The step, forward and reverse: each launch's span (`derivative_kinds.KernelGlue`) reading the bf16
    # stream.
    launches = [equation for equation in equations(jax.make_jaxpr(jax.grad(loss))(tree["params"]).jaxpr)
                if equation.primitive is marked_call_p and isinstance(equation.params["kind"], KernelGlue)
                and streams(equation.invars, jnp.bfloat16)]
    assert launches
    wide = [equation for equation in launches if streams(equation.outvars, jnp.float32)]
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
    variables = jax.eval_shape(looped.init, jax.random.key(0), tokens)
    with watching(("loop_read_*",)):
        _, sown = jax.eval_shape(functools.partial(looped.apply, mutable=[INSPECTED]), variables, tokens)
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
    variables = moved_reads(jax.jit(looped.init)(jax.random.key(0), tokens), 3)

    @jax.jit
    def reported(variables, count):
        return looped.apply(variables, tokens, train=window is not None, loop_passes=count,
                            mutable=[INSPECTED])[1][INSPECTED]

    with watching(("loop_read_*",)):
        sown = reported(variables, jnp.int32(2))
    maxima = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(sown)
              if all(name in jax.tree_util.keystr(path) for name in ("'loop_read_0'", "'abs_max'"))]
    assert maxima and all(float(leaf) > 0 for leaf in maxima), maxima


def test_a_bridged_loop_trains_its_gate_and_refinement_and_holds_its_calibrated_alignment():
    """A loop's bridge (`ResidualReads.bridge_init`, `pass_rules.LoopBridge`): each later pass's entry moves
    toward the end of the pass before it, aligned, by its knots' gate, so the gate and the refinement's up
    projection (drawn at zero, its down projection's gradient through it zero as drawn) take a gradient, and
    the calibrated alignment its caller sets takes none; drawn, it moves a pretrained decoder's later passes
    by its gate."""
    rule = ResidualReads(1, PassReads(3), bridge_init=0.08, bridge_rank=4)
    looped, tokens = decoder(Loop(3, step_norm=False, rule=rule)), ids()
    variables = jax.jit(looped.init)(jax.random.key(0), tokens)
    unbridged = decoder(Loop(3, step_norm=False, rule=dataclasses.replace(rule, bridge_init=None)))
    held = {**variables, "params": {name: leaf for name, leaf in variables["params"].items()
                                    if name != "loop_bridge"}}
    assert not np.array_equal(looped.apply(variables, tokens), unbridged.apply(held, tokens))

    def loss(params):
        return jnp.sum(jnp.square(looped.apply({**variables, "params": params}, tokens)))

    grads = jax.jit(jax.grad(loss))(variables["params"])["loop_bridge"]
    trained = {name for name, leaf in grads.items() if np.any(np.asarray(leaf))}
    assert trained == {"gate_logit", "adapter_b"}, trained


def _bridged_loops_on_fsdp(prepared=lambda variables: variables, *, by_layout: bool = False,
                           **fields) -> tuple:
    """A decoder (`decoder`'s, of `fields`) over a bridged loop (`ResidualReads(bridge_init=...)`, its
    calibration among `constants`), ungathered and gathered, on `MeshSpec(fsdp=2)`: each one's loss over its
    draw's variables as `prepared` leaves them, every array placed on the mesh, replicated or where the
    layout places it (`by_layout`), each collection but the parameters an argument of the step beside them,
    its parameters' gradient and its step's program."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn.sharding import boxed, boxed_axes, tracing
    from dew.training import Layout, MeshSpec
    from dew.training.execution import on_mesh

    rule = ResidualReads(1, PassReads(3), bridge_init=0.08, bridge_rank=4)
    plain = decoder(Loop(3, step_norm=False, rule=rule, gathered=False), **fields)
    gathered = decoder(Loop(3, step_norm=False, rule=rule, gathered=True), **fields)
    mesh, layout = MeshSpec(fsdp=2).build(jax.devices()[:2]), Layout(min_shard=1)
    tokens = ids(rows=2, length=8)
    axes = boxed_axes(jax.eval_shape(plain.init, jax.random.key(0), tokens))
    variables = prepared(nn.unbox(jax.jit(plain.init)(jax.random.key(0), tokens)))
    placed_tokens = jax.device_put(tokens, NamedSharding(mesh, PartitionSpec("fsdp", None)))
    def placed(path, x):
        spec = layout.leaf_spec(mesh, path, x) if by_layout else PartitionSpec()
        return jax.device_put(x, NamedSharding(mesh, spec)) if isinstance(x, jax.Array | np.ndarray) else x

    placed_vars = jax.tree_util.tree_map_with_path(placed, variables)
    rest = {name: tree for name, tree in placed_vars.items() if name != "params"}

    def run(model):
        def loss(params, rest):
            out = model.apply({**rest, "params": params}, placed_tokens, train=True)
            return jnp.sum(out.astype(jnp.float32))

        with (on_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES),
              tracing(layout, DEFAULT_RULES, 1, {}, boxed(axes))):
            traced = jax.jit(jax.value_and_grad(loss)).trace(placed_vars["params"], rest)
            val, grads = traced.lower().compile()(placed_vars["params"], rest)
            return val, grads, traced.jaxpr

    return run(plain), run(gathered)


@pytest.mark.mesh(devices=2)
def test_a_gathered_bridged_loop_on_fsdp_batches_gathers_and_reshards_constants():
    """`Loop(gathered=True)` with `ResidualReads(bridge_init=...)` on `MeshSpec(fsdp=2)` moves `constants`
    (`LoopBridge` calibration) onto the Explicit mesh alongside batched `gathered_over_many` parameter gathers
    and matches ungathered forward and backward numerically."""
    from reference_error import assert_fp32_reduction_bound

    (ref_val, ref_grads, _), (got_val, got_grads, got_jaxpr) = _bridged_loops_on_fsdp()
    assert_fp32_reduction_bound(np.asarray([[got_val]], np.float32), np.asarray([[ref_val]], np.float64),
                                np.abs(np.asarray([[ref_val]], np.float64)) + 1.0, terms=64)
    for got_leaf, ref_leaf in zip(jax.tree.leaves(got_grads["loop_bridge"]),
                                  jax.tree.leaves(ref_grads["loop_bridge"]), strict=True):
        ref_arr = np.asarray(ref_leaf, np.float64).reshape(-1, 1)
        got_arr = np.asarray(got_leaf, np.float32).reshape(-1, 1)
        assert_fp32_reduction_bound(got_arr, ref_arr, np.abs(ref_arr) + 1.0, terms=64)
    shard_maps = [eqn for eqn in got_jaxpr.jaxpr.eqns if eqn.primitive.name == "shard_map"]
    # Batched `gathered_over_many` emits one shared gather `shard_map` instead of one per parameter leaf.
    assert len(shard_maps) < 10, len(shard_maps)


@pytest.mark.mesh(devices=2)
def test_a_gathered_loop_reads_its_resident_windows_on_its_region_mesh():
    """A float32 decoder's gathered loop on `MeshSpec(fsdp=2)` (an Auto axis outside its region, Explicit
    within) whose MLP kernels are resident bfloat16 windows (`quantization.bf16_windows`, its `QUANTIZATION`
    collection): the region places every collection it carries, the windows' planes beside the bridge's
    constants, on its own mesh (row 21722), where its rows meet them, its planes whole over the region's
    axes, replicated or split over fsdp outside it as the layout places them, and the loop computes and
    learns as the ungathered one does."""
    from reference_error import assert_rows_near

    from dew import quantization

    def windowed_site(path, leaf) -> bool:
        return (jax.tree_util.keystr(path[-1:], simple=True) == "kernel" and jnp.ndim(leaf) == 2
                and "mlp" in jax.tree_util.keystr(path, simple=True, separator="/").lower())

    def windowed(variables):
        # Its MLP kernels in bfloat16, which a window holds whole, the decoder computing in float32.
        params = jax.tree_util.tree_map_with_path(
            lambda path, leaf: jnp.asarray(leaf, jnp.bfloat16) if windowed_site(path, leaf) else leaf,
            variables["params"])
        sites = sorted({jax.tree_util.keystr(path[:-1], simple=True, separator="/")
                        for path, leaf in jax.tree_util.tree_leaves_with_path(params)
                        if windowed_site(path, leaf)})
        return quantization.bf16_windows({**variables, "params": params}, sites=sites)

    for by_layout in (False, True):
        # 128 wide, so each MLP kernel's depth is whole 128-deep groups, which a window encodes.
        (ref, ref_grads, _), (got, got_grads, _) = _bridged_loops_on_fsdp(
            windowed, by_layout=by_layout, emb_features=128, mlp_features=256)
        for (path, found), wanted in zip(jax.tree_util.tree_leaves_with_path((got, got_grads)),
                                         jax.tree.leaves((ref, ref_grads)), strict=True):
            assert_rows_near(np.asarray(found, np.float64).reshape(1, -1),
                             np.asarray(wanted, np.float64).reshape(1, -1),
                             f"{jax.tree_util.keystr(path)} placed by layout: {by_layout}", scaled=2.0**-16)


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


def test_a_memorys_tables_an_earlier_dew_named_resume_as_the_run_names_them(tmp_path):
    """A loop memory's tables as a Dew wrote them while the update took the writing pass's row (`_earlier`)
    restore under the names a run gives them, each the one its knot held (rows 17119, 17203): in the weights,
    an optimizer's moments, an average saved as its difference from them, and a LoRA run's frozen base, which
    the store holds apart; another module's parameter of such a name is its own (row 17204). The names say
    the memory moved at the writer's row, in the step's trees or its base alone, a run's own names the
    reader's (`Checkpoints.memory_timing`, row 17554)."""
    import optax

    from dew.batch import FROZEN
    from dew.checkpoints import Checkpoints
    from dew.state import TrainState

    looped = decoder(Loop(3, step_norm=False, rule=ResidualReads(1, TimeReads(3, shortcut=True),
                                                                 memory_lanes=2)))
    # Unboxed, as a run's state holds its weights (their axes recorded apart).
    params = nn.unbox(moved_reads(jax.jit(looped.init)(jax.random.key(0), ids()), 1)["params"])
    apart, zero = {"custom": {"beta_bias_0": jnp.arange(3.0)}}, jnp.zeros((), jnp.int32)

    def state(step: int, variables) -> TrainState:
        trained, optimizer = variables["params"], optax.adam(1e-3)
        _, moments = optimizer.update(jax.tree.map(lambda leaf: jnp.full_like(leaf, 0.5), trained),
                                      optimizer.init(trained), trained)
        return TrainState(step=jnp.full((), step, jnp.int32), microstep=zero, updates=zero,
                          variables=variables, opt_state=moments, key=jax.random.key(0), scale=None,
                          ema={"params": jax.tree.map(lambda leaf: 0.75 * leaf + 0.125, trained)},
                          window_size=jnp.ones((), jnp.int32))

    trained, frozen = {"params": {**params, **apart}}, {"params": apart, FROZEN: params}
    with Checkpoints(str(tmp_path / "run")) as checkpoints:
        for step, held, timing in ((1, trained, "writer"), (2, frozen, "writer"), (3, trained, "reader")):
            asked = state(step, held)
            earlier = asked if timing == "reader" else _earlier(asked)
            if step == 1:
                earlier = dataclasses.replace(earlier, variables={"params": {**_earlier(params), **apart}})
            checkpoints.save(step, earlier)
            checkpoints.wait()
            restored, _ = checkpoints.restore(jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(
                leaf.shape, leaf.dtype, sharding=leaf.sharding), asked), step)
            for field in ("variables", "opt_state", "ema"):
                assert_leaves_equal(getattr(restored, field), getattr(asked, field), f"{step} {field}")
            assert checkpoints.memory_timing(step) == timing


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


@pytest.mark.mesh
def test_a_run_saved_before_its_memorys_timing_was_recorded_resumes_and_serves_at_the_timing_it_ran(
        tmp_path, monkeypatch):
    """A run over a pretrained decoder whose loop memory moved at the writer's row, trained a step by Muon and
    saved as a Dew before the timing was recorded saved it: `run.json` and the step's declarations stating
    none, its tables under that Dew's names (`_earlier`) on each tier. Every reader takes the timing its
    tables say (row 17554, `Checkpoints.memory_timing`), where it read as the reader's, another recurrence:

    - its saved run (`SavedRun`), whose weights, placed or on the host, are the run's under its model's names
      (row 17204), and whose model computes the run's logits and gradient, the reader's computing others; a
      task served narrower over a mesh places them by those names;
    - a trainer fit in Python over a copy of it, refused at the reader's timing;
    - and `dew train run.json`, its persistent step gone and its local copy alone left: refused where an
      override states the reader's, else its next step bit for bit that of the run trained on without a
      stop."""
    import shutil

    from test_lm_recipe import export_tiny_decoder, pretrained_config, write_token_files

    from dew._cli.main import run_named
    from dew.checkpoints import Checkpoints
    from dew.config.lm import LMRunConfig
    from dew.inference import TextGeneration
    from dew.inference.tasks import SavedRun, saved_model
    from dew.optim import Muon, OptimConfig
    from dew.training import MeshSpec

    tokens, source = write_token_files(tmp_path / "tokens", 1280,
                                       256), export_tiny_decoder(tmp_path / "decoder")

    def configured(timing: str, name: str, steps: int):
        loop = Loop(3, step_norm=False, rule=ResidualReads(1, TimeReads(3, shortcut=True), memory_lanes=2,
                                                           memory_timing=timing))
        return dataclasses.replace(pretrained_config(
            tokens, source, "--trainer.steps", str(steps), "--trainer.name", name, "--max-new-tokens", "0",
            "--trainer.eval-every", "None", "--trainer.local-directory", str(tmp_path / "local"),
            "--trainer.local-every", "1", loop=loop), optim=OptimConfig(optimizer=Muon(), lr=5e-2))

    saving, staging = Checkpoints.save, Checkpoints._stage_item

    def earlier(self, step, state, *args, artifact: JSON = None, **kwargs):
        return saving(self, step, _earlier(state), *args, artifact=_untimed(artifact), **kwargs)

    def staged(self, step, state, *args, **kwargs):
        return staging(self, step, _earlier(state), *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Checkpoints, "save", earlier)
        patched.setattr(Checkpoints, "_stage_item", staged)
        first = configured("writer", "earlier", 1).run()
    directory = tmp_path / "runs" / "earlier"
    record = directory / "run.json"
    record.write_text(json.dumps(_untimed(json.loads(record.read_text()))))

    saved, named = SavedRun.pinned(str(directory)), run_named(str(record), ())
    assert _timings(saved.record) == _timings(LMRunConfig.load(str(directory)).record()) == {"writer"}
    variables = saved.variables(ema=False)
    for read in (variables, saved.variables(ema=False, on_host=True)):
        assert_leaves_equal(read["params"], first.variables["params"], "saved")
    task = TextGeneration.from_saved(saved, ema=False, mesh=MeshSpec(), dtype=jnp.bfloat16)
    placed = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(task.placed)]
    assert any("update_rate_0" in path for path in placed) and not any("beta_bias" in path for path in placed)

    def computed(model):
        def loss(params):
            logits = model.apply({**variables, "params": params}, ids())
            return jnp.sum(jnp.square(jnp.asarray(logits, jnp.float32))), logits
        return jax.jit(jax.grad(loss, has_aux=True))(variables["params"])

    built = {timing: configured(timing, "apart", 2).prepare() for timing in ("reader", "writer")}
    run = computed(built["writer"].objective.model)
    assert_leaves_equal(computed(saved_model(saved.record, None).build()), run, "saved, the run's model")
    assert not np.array_equal(np.asarray(computed(built["reader"].objective.model)[1]), np.asarray(run[1]))
    copied = tmp_path / "copied"
    shutil.copytree(directory, copied)
    for timing, prepared in built.items():
        with Checkpoints(str(copied)) as checkpoints:
            trainer = prepared.run.built(prepared.objective, MeshSpec(), None, checkpoints=checkpoints)
            with pytest.raises(ValueError) if timing == "reader" else contextlib.nullcontext():
                assert int(trainer.fit(prepared.dataset, steps=2).step) == 2

    shutil.rmtree(directory / "1")
    named = run_named(str(record), ())
    with pytest.raises(ValueError):
        named.override({"trainer.steps": 2, "loop.rule.memory_timing": "reader"}).run()
    resumed = named.override({"trainer.steps": 2}).run()
    straight = configured("writer", "straight", 2).run()
    assert int(resumed.step) == int(straight.step) == 2
    for tree in ("variables", "opt_state"):
        assert_leaves_equal(getattr(resumed, tree), getattr(straight, tree), tree)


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


TIMED_WALKS = {"two passes": (2, None), "four passes": (4, None), "eight passes cut at four": (8, 4)}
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
        # the totals it sows; and what the first pass's hold past the lanes its timing begins at, nothing.
        memory = CrossPassMemory(reads.read_at.rows, reads.memory_rows, reads.memory_lanes,
                                 model.emb_features, model.norm_eps, mixed=reads.memory_mixed)

        def run(variables, tokens):
            first, estimates = sown(model, variables, tokens)
            begun = walk(first.pending, [], [], count=reads.memory_lanes, dtype=first.lanes.dtype,
                         moved=None)[0]
            if not recursed:
                return {"lanes": estimates.lanes, "past begun": first.lanes - begun}

            def moved(lanes, total, tau):
                # Its rows weighed in the lanes' dtype: the float64 truth's are float64's.
                weights = reads.memory_weights(reads.row_weights(tau=jnp.asarray(tau, lanes.dtype)))
                return memory.apply({"params": variables["params"]["loop_memory"]}, lanes, total, weights,
                                    method=CrossPassMemory.update)

            totals = [estimates.pending[index][0] for index in range(len(taus))]
            left = walk(first.pending, totals, taus, count=reads.memory_lanes, dtype=first.lanes.dtype,
                        moved=moved)[1:]
            return {"lanes": left, "past begun": jnp.zeros_like(begun)}
        return jax.jit(run)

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
@pytest.mark.parametrize("steps", [2, 4])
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
    variables = moved_reads(jax.jit(looped.init)(jax.random.key(0), tokens), 17554)

    def loss(params):
        return jnp.sum(jnp.square(looped.apply({**variables, "params": params}, tokens)))

    grads = jax.jit(jax.grad(loss))(variables["params"])["loop_memory"]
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


def test_a_memorys_timing_is_recorded_beside_its_rule_and_refused_where_it_moves_no_lanes():
    """`ResidualReads.memory_timing` names the row a memory's lanes move at, so a rule of no lanes states none
    but its default, and a loop's record reads back at the timing it states."""
    for refused in ({"memory_timing": "writer"}, {"memory_lanes": 2, "memory_timing": "later"}):
        with pytest.raises(ValueError):
            ResidualReads(1, PassReads(3), **refused)
    loop = Loop(3, step_norm=False,
                rule=ResidualReads(1, PassReads(3), memory_lanes=2, memory_timing="writer"))
    assert from_record(Loop, to_record(loop, Loop)) == loop


WALK_SEEDS = 8
"""Paired sizing for the spread walk against queries and the cached walk against prefixes."""


def test_a_walks_sown_ends_are_what_its_refined_query_reads():
    looped = decoder(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    tokens = ids()
    variables = jax.jit(looped.init)(jax.random.key(0), tokens)
    start = looped.apply(variables, tokens, mutable=[REFINEMENT])[1][REFINEMENT]
    np.testing.assert_array_equal(start["last"][0], start["first"][0], "reads at zero move the walk")
    variables = moved_reads(variables, 2)
    _, state = looped.apply(variables, tokens, mutable=[REFINEMENT])
    anchor, first, last, estimates = (jnp.asarray(state[REFINEMENT][name][0])
                                      for name in ("anchor", "first", "last", "estimates"))
    assert first.shape == last.shape == (2, *anchor.shape) and first.dtype == jnp.float32
    # The passes it ran, which an objective's continuation reads beside its ends however the walk ran.
    assert int(state[REFINEMENT]["total_passes"][0]) == 2
    np.testing.assert_array_equal(estimates, last[None])
    np.testing.assert_array_equal(looped.apply(variables, anchor, first, 0.0, tokens, method="refined"), last)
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
    from dew.nn.kernels.generation import chosen

    tokens = ids()
    plain = decoder(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    added = decoder(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3), **fields)))
    silent = ("identity_query_", "loop_core_read")
    variables = jax.jit(added.init)(jax.random.key(0), tokens)
    variables = {**variables, "params": _zeroed(moved_reads(variables, 3)["params"], silent)}
    held = {**variables, "params": _dropped(variables["params"], (*silent, "loop_keys", "loop_core_keys"))}
    def check():
        for passes in (2, 1):
            np.testing.assert_array_equal(added.with_passes(passes).apply(variables, tokens),
                                          plain.with_passes(passes).apply(held, tokens))

        for name in (("identity_query_",) if fields.get("identity_keys") else ()) + (
                ("loop_core_read",) if fields.get("core_read") else ()):
            assert reached(added, variables, variables["params"], tokens, name), name

    check()
    if fields == {"core_read": True}:
        with chosen(mixed_sources="xla"):
            check()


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
    variables = jax.jit(apart.init)(jax.random.key(0), tokens)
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
        jax.jit(parallel.init)(jax.random.key(0), tokens)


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
    variables = jax.jit(differenced.init)(jax.random.key(0), tokens)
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
        jax.jit(linear.init)(jax.random.key(0), tokens)
    with pytest.raises(ValueError):
        jax.jit(differenced.clone(attention_dropout_rate=0.1).init)(jax.random.key(0), tokens)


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
        variables = jax.jit(differenced.init)(jax.random.key(0), tokens)
        held = {**variables, "params": _dropped(variables["params"], ("differential_",))}
        np.testing.assert_array_equal(differenced.apply(variables, tokens), plain.apply(held, tokens))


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
                     mixture: bool, adapters=None):
    values = [np.asarray(value, dtype) for value in values]
    if adapters is not None:
        # The adapters' maps of the normalized stream, each weight row's output weighed.
        down, up = (np.asarray(each, dtype) for each in adapters)
        stream = sum(dtype(start) * value for value, start in zip(values, starts, strict=True))
        stream = stream / np.sqrt(np.mean(stream * stream, axis=-1, keepdims=True) + dtype(1e-6))
        low = np.einsum("...d,rdk->...rk", stream, down) * np.asarray(at, dtype)[..., None]
        return np.einsum("...rk,rkd->...d", low, up) + _numpy_departure(
            values, at, queries, bias, identities, keys, starts, dtype, scaled=scaled, mixture=mixture)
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
    params = jax.jit(read.init)(jax.random.key(0), values, at)["params"]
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


@pytest.mark.parametrize("scaled, mixture, stepped", [
    (True, False, False), (False, False, False), (False, True, False), (True, False, True)],
    ids=["scaled", "unscaled", "unscaled mixture", "adapted, a decode step's"])
def test_an_anchored_departure_reads_its_formula(scaled, mixture, stepped):
    """An anchored site's departure (`attention_residuals.anchored_departure`) of drawn sources, queries,
    identity queries, keys and biases on par with a NumPy reading of its formula (check 1): each source's
    score its content query's dot with its normalized rows, over the root of the width where `scaled`, plus
    its identity query's dot with the source's key (`mixed_sources.portable_departure`); of no bias, the
    softmax mixture of the sources less the stream they sum to (`ResidualReads.anchored` False); a rank-one
    adapter's maps mixed by their outputs, not their factors; and an adapted read of fewer tokens than a GPU
    launch's tile holds, a decode step's, its small products reductions (`xla_products.small_product`)."""
    from dew.nn.kernels import generation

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
        adapters = tuple(rng.standard_normal(shape).astype(np.float32) for shape in ((3, 16, 4), (3, 4, 16)))
        return values, at, queries, bias, identities, keys, adapters if stepped else (None, None)

    def departed(values, at, queries, bias, identities, keys, adapters):
        tables = ReadTables(queries, None if mixture else bias, *adapters, identities=identities, keys=keys)
        with generation.assumed("sm103" if stepped else None):
            return anchored_departure(values, starts, at, tables, norm_eps=1e-6, scaled=scaled)

    def formula(dtype):
        form = {"scaled": scaled, "mixture": mixture}
        return as_given(lambda *drawn: _numpy_departure(*drawn[:-1], starts, dtype, **form,
                                                        adapters=drawn[-1] if stepped else None))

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
              generation.chosen(rms_norm="rime")):
            calls = kernel_calls(lowered_for(step, (variables, tokens), "sm90", placed), unrun=True)
        return sorted(call.name.split("__l")[0] for call in calls)

    whole = launches(None)
    assert "row_norm_fwd" in whole, whole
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
    variables = moved_reads(jax.jit(once.init)(jax.random.key(0), images, noise), 3)
    np.testing.assert_array_equal(once.apply(variables, images, noise),
                                  looped(None).apply(without_reads(variables), images, noise))
    twice = looped(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    variables = moved_reads(jax.jit(twice.init)(jax.random.key(0), images, noise), 4)
    _, state = twice.apply(variables, images, noise, mutable=[REFINEMENT])
    anchor, first, last = (jnp.asarray(state[REFINEMENT][name][0]) for name in ("anchor", "first", "last"))
    np.testing.assert_array_equal(
        twice.apply(variables, anchor, first, 0.0, temb=noise, method="refined"), last)


@pytest.mark.parametrize("looped", [_dit, _middle], ids=["dit", "u-net middle stage"])
def test_a_looped_stack_refuses_write_control_its_layers_hold_no_site_for(looped):
    """A looped DiT's or U-Net middle stage's layers name no mixer that writes, so write control
    (`ResidualReads.write_control`) refuses at its draw and at its count (row 20730's review: each raised an
    AttributeError looking for a decoder's mixers)."""
    model = looped(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3), write_control=True)))
    images, noise = jax.random.normal(jax.random.key(1), (2, 8, 8, 4)), jnp.array([0.3, 0.7])
    with pytest.raises(ValueError):
        jax.eval_shape(model.init, jax.random.key(0), images, noise)
    with pytest.raises(ValueError):
        if isinstance(model, SimpleDiT):
            model.image_flops(model.image_lengths((8, 8, 4), 2), 4)
        else:
            model.spatial_flops((8, 8, 4), 2)


@pytest.mark.parametrize("asked", [{"share_selection": True}, {"pass_kv_window": 0}],
                         ids=["a shared selection", "its first pass's keys"])
@pytest.mark.parametrize("looped", [_dit, _middle], ids=["dit", "u-net middle stage"])
def test_a_looped_stack_refuses_what_a_decoders_first_pass_leaves_its_later_passes(looped, asked):
    """A looped DiT's or U-Net middle stage's later passes read nothing their first pass leaves them: a
    decoder attention's shared selection (`Loop.share_selection`) or first pass's keys
    (`Loop.pass_kv_window`) is refused at its draw (row 20862's review: each ran as if unset)."""
    model = looped(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3)), **asked))
    images, noise = jax.random.normal(jax.random.key(1), (2, 8, 8, 4)), jnp.array([0.3, 0.7])
    with pytest.raises(ValueError):
        jax.eval_shape(model.init, jax.random.key(0), images, noise)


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


def test_a_refined_evaluations_count_holds_its_first_passs_keys_as_a_later_pass_does():
    """A refined evaluation's count (`refined_flops`) of a loop whose later passes read their first pass's
    keys beside their window's (`Loop.pass_kv_window`) holds the attention past the call's count a later
    pass of its walk does: with the window less without it, one of the walk's two later passes' share
    (`later_pass_flops`)."""
    from dew.nn.backbones.decoder_counts import later_pass_flops

    lengths = np.array([12, 12])

    def looped(window: int | None) -> CausalTransformer:
        loop = Loop(3, step_norm=False, pass_kv_window=window, rule=ResidualReads(1, TimeReads(3)))
        return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False,
                                    "loop": loop})

    windowed = looped(2)
    beyond = windowed.refined_flops(lengths) - looped(None).refined_flops(lengths)
    assert beyond > 0 and 2 * beyond == later_pass_flops(windowed, lengths), beyond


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
    variables = nn.unbox(jax.jit(looped.init)(jax.random.key(0), tokens))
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
    variables = moved_reads(jax.jit(once.init)(jax.random.key(0), images, noise, conditioning=condition), 5)
    np.testing.assert_array_equal(once.apply(variables, images, noise, conditioning=condition),
                                  _unet(None).apply(without_reads(variables), images, noise,
                                                    conditioning=condition))
    twice = _unet(Loop(2, step_norm=False, rule=ResidualReads(1, TimeReads(3))))
    variables = jax.jit(twice.init)(jax.random.key(0), images, noise, conditioning=condition)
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
    variables = jax.jit(by_pass.init)(jax.random.key(0), images, noise, conditioning=condition)
    out, sown = jax.jit(lambda held: by_pass.apply(held, images, noise, conditioning=condition,
                                                   mutable=[REFINEMENT]))(variables)
    assert out.shape == images.shape and sown.get(REFINEMENT, {}) == {}
    assert by_pass.refined_sites() == {}


SPAN_SEEDS = 16
"""Paired draws for a loop whose passes are recomputed, against the same loop keeping its spans' residuals."""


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
    variables = nn.unbox(jax.jit(model.init)(jax.random.key(0), ids))
    params, count = variables["params"], jnp.int32(6)

    def step(streams):
        def loss(params, count):
            logits = model.apply({**variables, "params": params}, ids, train=True, rngs=streams,
                                 loop_passes=count)
            return jnp.mean(jnp.square(logits))
        return jax.jit(jax.value_and_grad(loss)).lower(params, count).compile()

    handed = step({"dropout": jax.random.key(17641), "stochastic_rounding": jax.random.key(17642)})
    bare = step(None)
    assert_leaves_equal(handed(params, count), bare(params, count))
    streamed, unstreamed = (run.memory_analysis().temp_size_in_bytes for run in (handed, bare))
    assert streamed < 1.1 * unstreamed, (streamed, unstreamed)


@attending("reference")
@pytest.mark.parametrize("reads", [True, False], ids=["residual reads", "plain"])
def test_a_recomputed_loops_reverse_runs_the_masks_and_interceptors_its_forward_ran(reads):
    """A loop whose passes are recomputed (`Loop.remat`), plain, or reading residuals and drawing dropout
    masks, its forward run inside `jax.vjp` under a caller's Flax method interceptor scaling its layers'
    feed-forwards by trainable coefficients, one a feature, that the loss is differentiated in, its
    pullback run after the interceptor's block closed: its reverse applies each span's sub-blocks again in
    the run's own scope (`scoped.applied_in_scope`), drawing its forward's masks, by the program its
    forward staged, intercepted, what that program closes over (the coefficients) an operand of the span's
    rule (`spanned._staged`). So its logits, every parameter's gradient and the coefficients' are those of
    the same loop keeping its forward's residuals (check 1; row 17115 and its review: the reverse applied
    them under whatever was installed where it ran, here none, and closed over the coefficients again,
    taking no cotangent of them)."""
    from model_support import with_logit_cotangent
    from test_loop import VOCAB, drawn, tiny

    rule = ResidualReads(3, TimeReads(3)) if reads else None
    kept = tiny(num_layers=6, dtype="float32", dropout_rate=0.25 if reads else 0.0,
                loop=Loop(3, layers=(0, 6), step_norm=False, rule=rule))
    recomputed = kept.clone(loop=dataclasses.replace(kept.loop, remat=True))

    def run(model):
        def results(variables, ids, cotangent, scale):
            def forward(variables, scale):
                def scaled(call, args, kwargs, context):
                    out = call(*args, **kwargs)
                    mlp = context.method_name == "__call__" and context.module.path[-1:] == ("mlp",)
                    return scale.astype(out.dtype) * out if mlp else out

                with nn.intercept_methods(scaled):
                    return model.apply(variables, ids, train=True, rngs={"dropout": jax.random.key(17115)})
            logits, pull = jax.vjp(forward, variables, scale)
            gradients, d_scale = pull(cotangent.astype(logits.dtype))
            return {"logits": logits, "gradients": gradients, "scale": d_scale}
        return jax.jit(results)

    plain = with_logit_cotangent(drawn(kept, 16, 8), VOCAB, 0x116)

    def draw(seed):
        # A coefficient a feature, drawn beside the variables and widened with them for the truth.
        scale = np.random.default_rng([17115, seed]).uniform(1.0, 2.0, kept.emb_features)
        return (*plain(seed), scale.astype(np.float32))
    assert_as_exact(run(recomputed), dew_path(run(kept)), draw,
                    "a recomputed loop's reverse, its forward masked and intercepted",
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
    variables = jax.eval_shape(model.init, jax.random.key(0), ids)

    def met(*collections) -> set:
        def traced(*held):
            return jax.eval_shape(functools.partial(model.apply, train=True, mutable=[*held, *collections]),
                                  variables, ids)

        if watcher == "a watch":
            with watching(("layers_*/mlp",)):
                sown = traced(INSPECTED)[1]
            return {jax.tree_util.keystr(path)
                    for path, _ in jax.tree_util.tree_leaves_with_path(sown.get(INSPECTED, {}))}
        paths = set()

        def seen(call, args, kwargs, context):
            if context.method_name == "__call__" and context.module.path[-1:] == ("mlp",):
                paths.add(context.module.path)
            return call(*args, **kwargs)

        with nn.intercept_methods(seen):
            traced()
        return paths

    scoped = met("intermediates")
    assert scoped and met() == scoped, (met(), scoped)


@pytest.mark.parametrize("grouped", ["rime", "xla"])
def test_an_adapted_reads_kernel_gradient_is_rimes_launch_on_each_shards_rows_where_named(grouped):
    """A looped decoder's adapted reads (`ResidualReads`, adapters of rank 32 at two knots, 512 wide) in a
    bf16 training step compiled for two B300s over an FSDP axis: their adapters' up projection's kernel
    gradient `dB` a launch of Rime's the compiled step runs at the read's site on each shard's own rows
    (`kernel_compile.adapted_kernel_gradients`) where its grouped products are Rime's, and none where they
    are named XLA's, whose portable product forms it there: what binds a step's compiled `dB` to Rime's
    launch, where the lowering's composites state only what it may."""
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import adapted_kernel_gradients, compiling_for

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import generation
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import Layout, MeshSpec

    built = MeshSpec(fsdp=2).build(compile_only_gpus("sm103", 2))
    rule = ResidualReads(block_size=2, read_at=TimeReads(knots=2, anchor_shift=True, shortcut=False),
                         previous_weight=0.0, adapter_rank=32, step_gate=False, memory_lanes=1,
                         identity_keys=True, core_read=True)
    batch, seq_len, width = 4, 256, 512
    model = CausalTransformer(vocab_size=256, emb_features=width, num_heads=4, num_kv_heads=2, head_dim=128,
                              mlp_features=512, max_seq_len=seq_len, dtype="bfloat16", num_layers=2,
                              loop=Loop(steps=2, layers=(0, 2), step_norm=False, remat=True, rule=rule))
    rows = NamedSharding(built, PartitionSpec("fsdp"))
    ids = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32, sharding=rows)
    drawn = jax.eval_shape(model.init, jax.random.key(0), ids)
    whole = NamedSharding(built, PartitionSpec())
    tree = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=whole),
                        nn.unbox(drawn))

    def loss(params, tokens):
        out = model.apply({**tree, "params": params}, tokens)
        logits = out[0] if isinstance(out, tuple) else out
        return jnp.mean(jnp.square(jnp.asarray(logits, jnp.float32)))

    with (compiling_for("sm103", built), nn.logical_axis_rules(DEFAULT_RULES), boxed(boxed_axes(drawn)),
          placing(Layout(min_shard=1)), generation.chosen(grouped_matmul=grouped, attention="rime")):
        compiled = jax.jit(jax.value_and_grad(loss)).trace(tree["params"], ids).lower().compile()
    found = adapted_kernel_gradients(hlo_instructions(compiled), rows=batch // 2 * seq_len * 2, depth=2 * 32,
                                     width=width)
    assert bool(found) == (grouped == "rime"), [(inst.target, inst.shapes) for inst in found]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_a_local_save_lists_span_forward_fuses_no_more_than_the_list_alone(dtype):
    """A recomputed loop's training step reading its residuals three layers at a time, compiled for a GPU, its
    blocks under a save list whose spans' reverses recompute each sub-block outside it
    (`RematPolicy.spanned_local`): its span forward computes its layers as their rung does, under no
    checkpoint, the one program its reverse replays (`decoder_block.span_forward`), so the step holds no
    more launches, fusions and either library's products, than under the list alone (row 17115's review: the
    forward ran as no rung does, nine fusions more; a replay staged apart, as no rung does, held one more).
    In fp32, whose steps launch the same of Rime's kernels under both: two fewer, and seven more where the
    forward runs as no rung does. In bf16 Rime prices what it fuses in each apart, and folds each input
    norm into its q, k and v products under both, a span's forward as the list's (row 21273: under the
    list alone, its spanned norms left XLA's loops beside their casts)."""
    from jax.sharding import Mesh
    from test_loop import tiny

    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.kernels import generation
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.telemetry import hlo

    listed = REMAT_POLICIES["minimal"]
    ids = jnp.zeros((4, 128), jnp.int32)

    def launches(rung) -> int:
        loop = Loop(3, layers=(0, 6), step_norm=False, rule=ResidualReads(3, TimeReads(3)), remat=True)
        model = tiny(num_layers=6, dtype=dtype, remat=rung, loop=loop, emb_features=256)
        tree = jax.eval_shape(model.init, jax.random.key(0), ids)

        def loss(params):
            return jnp.sum(model.apply({**tree, "params": params}, ids, train=True), dtype=jnp.float32)

        # The attention XLA's under both rungs, which a host with no cuDNN lowers (bf16 picks cuDNN's).
        with jax.set_mesh(Mesh(compile_only_gpus("sm103", 1), ("data",))), generation.chosen(attention="xla"):
            compiled = jax.jit(jax.value_and_grad(loss)).lower(tree["params"]).compile()
        return sum(each.opcode == "fusion" or each.custom_call_target == "__rime$kernel"
                   or "cublas" in (each.custom_call_target or "")
                   for module in hlo.compiled_modules(compiled) for each in hlo.instructions(module))

    assert launches(dataclasses.replace(listed, spanned_local=True)) <= launches(listed)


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


def _chunk_step(model, *, dt=jnp.float32):
    """`model`'s training step on a draw of `spanned_chunks`: its logits along a cotangent and a hundredth of
    its sown auxiliary losses, in `dt`; its logits and every gradient."""
    def run(v, t, c):
        def loss(p):
            y, st = model.apply({**v, "params": p}, t, train=True, mutable=["aux_losses"])
            aux = sum((jnp.sum(a.astype(dt)) for a in jax.tree.leaves(st)
                       if jnp.issubdtype(a.dtype, jnp.floating)), jnp.asarray(0.0, dt))
            return jnp.sum(jnp.asarray(y, dt) * c.astype(dt)) + 0.01 * aux, y
        (_, y), g = jax.value_and_grad(loss, has_aux=True)(v["params"])
        return (y, *jax.tree.leaves(g))
    return jax.jit(run)


@pytest.fixture(scope="module")
def spanned_chunks():
    """The loop `RematPolicy.spanned_chunk` is held on, made once for its tests: a BF16 decoder over two
    experts whose loop's later passes read each of its rule's two knots and the memory carried between them
    (row 19319), its constructor's arguments (`config`) and unchunked `spanned_local` rung (`rung`), a token
    batch and its variables' shapes (`tokens`, `tree`), check 1's draw (`draw`), and the steps a chunked
    rung's is held to, the unchunked rung's and the float64 run's (`reference`, `truth`), each compiled once
    for every site. Every draw's variables come of one compiled init: an eager one dispatched each primitive
    of the loop's init apart at each of the gate's draws, 8 s and a cache of programs a draw, which ran the
    site to 596 s and its process to 6.6 GB (row 19296)."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, Mixture

    rule = ResidualReads(
        block_size=4, read_at=TimeReads(knots=2, anchor_shift=True),
        previous_weight=0.0, adapter_rank=4, memory_lanes=1,
        identity_keys=True, core_read=True,
    )
    config = {
        "vocab_size": VOCAB, "num_layers": 8, "emb_features": 64, "num_heads": 4,
        "num_kv_heads": 2, "head_dim": 16, "mlp_features": 128, "tie_embeddings": False,
        "mixture": Mixture(experts=4, top_k=2),
        "loop": Loop(steps=3, step_norm=False, remat=True, backprop_steps=3, sampler="exp", rule=rule),
    }
    rung = dataclasses.replace(REMAT_POLICIES["save_dot_with_context_except_mlp"], spanned_local=True)
    unchunked = CausalTransformer(**config, dtype=jnp.bfloat16, remat=rung)
    tokens = ids(length=16, seed=3)
    init = jax.jit(functools.partial(unchunked.init, train=True))

    def draw(seed):
        t = ids(length=16, seed=seed + 10)
        c = jax.random.normal(jax.random.key(seed + 11), (*t.shape, VOCAB), jnp.float32) * 0.1
        v = moved_reads(init(jax.random.key(seed + 10), t), seed + 10)
        return v, t, c

    return {"config": config, "rung": rung, "tokens": tokens,
            "tree": jax.eval_shape(init, jax.random.key(3), tokens), "draw": draw,
            "reference": dew_path(_chunk_step(unchunked)),
            "truth": _chunk_step(CausalTransformer(**config, dtype=jnp.float64, remat=None), dt=jnp.float64)}


@pytest.mark.shared_setup("spanned_chunks")
def test_spanned_chunk_matches_unchunked_with_uneven_chunks_sows_and_interceptors(spanned_chunks):
    """`RematPolicy.spanned_chunk` splits a periodic `spanned_local` sub-block into physical replay chunks
    (both even and uneven), preserving `SPANNED_ENDPOINTS`, auxiliary sows, Flax interceptors, and Check 1
    float64 gradient parity across Pass 1 and two later passes in BF16 (`spanned_chunks`). Its uneven chunks
    offloading residuals: `test_an_offloading_spanned_chunk_computes_the_unchunked_rungs_gradients`."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, RematPolicy, remat_policy, remat_record
    from dew.nn.backbones.spanned import SPANNED_ENDPOINTS
    from dew.nn.programs import equations

    with pytest.raises(ValueError):
        RematPolicy(save=("o_proj",), spanned_local=False, spanned_chunk=2)
    with pytest.raises(ValueError):
        RematPolicy(save=("o_proj",), spanned_local=True, spanned_chunk=0)
    pol = dataclasses.replace(REMAT_POLICIES["minimal"], spanned_local=True, spanned_chunk=2)
    assert remat_policy(remat_record(pol)) == pol

    rung, tok, tree = spanned_chunks["rung"], spanned_chunks["tokens"], spanned_chunks["tree"]
    m_ref, m_c2, m_c3 = (
        CausalTransformer(**spanned_chunks["config"], dtype=jnp.bfloat16, remat=remat)
        for remat in (rung, *(dataclasses.replace(rung, spanned_chunk=chunk) for chunk in (2, 3))))

    def _seen_paths(model):
        paths: list[tuple[str, ...]] = []

        def intercept(call, args, kwargs, ctx):
            if ctx.method_name == "__call__":
                paths.append(ctx.module.path)
            return call(*args, **kwargs)

        with nn.intercept_methods(intercept):
            _, state = jax.eval_shape(functools.partial(model.apply, train=True, mutable=["aux_losses"]),
                                      tree, tok)
        return jax.tree.structure(state), paths

    assert _seen_paths(m_c2) == _seen_paths(m_c3) == _seen_paths(m_ref)

    def _traced(params, rest):
        return jnp.sum(jnp.asarray(m_c2.apply({**rest, "params": params}, tok, train=True), jnp.float32))

    traced = jax.make_jaxpr(jax.value_and_grad(_traced))(tree["params"], tree).jaxpr
    assert SPANNED_ENDPOINTS in {eqn.params["name"] for eqn in equations(traced)
                                 if eqn.primitive.name == "name"}
    # Each row held to its own float64 value, no cancelling row sized by its terms (`terms=False`): the
    # stricter verdict, where sizing them walked the float64 program, 300 s of the site's 420.
    assert_as_exact(_chunk_step(m_c2), spanned_chunks["reference"], spanned_chunks["draw"],
                    "spanned_chunk=2 bf16", seeds=8, truth_fn=spanned_chunks["truth"], terms=False)


@pytest.mark.shared_setup("spanned_chunks")
def test_an_offloading_spanned_chunk_computes_the_unchunked_rungs_gradients(spanned_chunks):
    """A `spanned_local` rung of uneven replay chunks of three that offloads its context and gate
    (`minimal_with_context_offload_gate`) computes the unchunked rung's logits and gradients
    (`spanned_chunks`), check 1 in BF16 against float64, each row held to its own value (`terms=False`)."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES

    offloading = CausalTransformer(**spanned_chunks["config"], dtype=jnp.bfloat16, remat=dataclasses.replace(
        REMAT_POLICIES["minimal_with_context_offload_gate"], spanned_local=True, spanned_chunk=3))
    assert_as_exact(_chunk_step(offloading), spanned_chunks["reference"], spanned_chunks["draw"],
                    "spanned_chunk=3 offload bf16", seeds=8, truth_fn=spanned_chunks["truth"], terms=False)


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
    tree = jax.eval_shape(functools.partial(CausalTransformer(**kw).init, train=True), jax.random.key(5), tok)
    local = RematPolicy(save=(Residual.O_PROJ,), spanned_local=True, spanned_chunk=2)

    def checkpoints(remat: RematPolicy) -> int:
        model = CausalTransformer(**kw, remat=remat)

        def loss(params):
            return jnp.sum(jnp.asarray(model.apply({**tree, "params": params}, tok, train=True), jnp.float32))

        traced = jax.make_jaxpr(jax.grad(loss))(tree["params"])
        return sum(eqn.primitive is primitives.remat_p for eqn in equations(traced.jaxpr))

    # A span's layers checkpointed apart where the rung keeps none local: the spans run here.
    apart = checkpoints(dataclasses.replace(local, spanned_local=False, spanned_chunk=None))
    assert checkpoints(dataclasses.replace(local, offload=(Residual.Q_PROJ,))) == checkpoints(local) < apart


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


def test_differential_attention_reference_writes_no_fp32_normed_copy():
    """MFU03: `DecoderBlock._reference` scales the small `[B, S, H]` strength projection by the inverse RMS
    instead of materializing a full `[B, S, D]` fp32 normalized copy across `value_and_grad` on `sm103`,
    while holding float64 parity against `residual_rmsnorm(stream) @ strength + bias`."""
    import math

    from cold_compiles import uncached
    from kernel_compile import lowered_for
    from reference_error import assert_rows_near

    from dew.nn.activations import logistic
    from dew.nn.attention_residuals import AppliedShift, PassRead
    from dew.nn.backbones import decoder_block
    from dew.nn.inputs import REFERENCE_START, Reference
    from dew.nn.norms import residual_rmsnorm
    from dew.training.live_buffers import assignment_of

    # 1. Float64 value + gradient parity of `DecoderBlock._reference` against normed-first formula.
    reads = ResidualReads(1, TimeReads(3), differential_attention=True)
    small = CausalTransformer(vocab_size=VOCAB, num_layers=1, emb_features=32, num_heads=4, num_kv_heads=2,
                              head_dim=8, mlp_features=64, max_seq_len=16, dtype="float64",
                              loop=Loop(2, step_norm=False, rule=reads))
    block, = small.counted_blocks()
    rng = np.random.default_rng(20922)
    x_np = rng.normal(size=(2, 8, 32))
    cot_np = rng.normal(size=(2, 8, 4))

    def ref_strength(stream_in, strength_in, bias_in):
        normed = residual_rmsnorm(stream_in, block.norm_eps)
        logits = jnp.einsum('...d,dh->...h', normed, strength_in) + bias_in
        start = (logistic(jnp.asarray(decoder_block._STRENGTH_START, jnp.float64))
                 - jnp.asarray(REFERENCE_START, jnp.float64))
        return jnp.sum((logistic(logits) - start) * jnp.asarray(cot_np, jnp.float64))

    with jax.enable_x64(new_val=True):
        v_small = nn.unbox(block.init(jax.random.key(0), jnp.asarray(x_np, jnp.float64)))
        v_small["params"]["differential_strength"] = jnp.asarray(rng.normal(size=(32, 4)) * 0.2, jnp.float64)
        v_small["params"]["differential_bias"] = jnp.asarray(rng.normal(size=(4,)) * 0.1, jnp.float64)

        def got_strength(stream_in, strength_in, bias_in):
            params = {**v_small, "params": {**v_small["params"],
                                            "differential_strength": strength_in,
                                            "differential_bias": bias_in}}
            passed = PassRead(AppliedShift(stream_in, stream_in, stream_in.dtype), differential=True)
            ref = block.apply(params, passed, stream_in, method=block._reference)
            assert isinstance(ref, Reference)
            return jnp.sum(ref.strength * jnp.asarray(cot_np, jnp.float64))

        got_vg = jax.value_and_grad(got_strength, argnums=(0, 1, 2))(
            jnp.asarray(x_np, jnp.float64), v_small["params"]["differential_strength"],
            v_small["params"]["differential_bias"])
        ref_vg = jax.value_and_grad(ref_strength, argnums=(0, 1, 2))(
            jnp.asarray(x_np, jnp.float64), v_small["params"]["differential_strength"],
            v_small["params"]["differential_bias"])
    for g_leaf, r_leaf in zip(jax.tree.leaves(got_vg), jax.tree.leaves(ref_vg), strict=True):
        assert_rows_near(np.asarray(g_leaf, np.float64).reshape(-1, 1),
                         np.asarray(r_leaf, np.float64).reshape(-1, 1),
                         "differential _reference f64", scaled=1e-11)

    # 2. Production sm103 bf16 live-buffer check: at most 1 full-width fp32 buffer (the cotangent alone,
    # never a saved `[B, S, D]` fp32 normed copy).
    batch, seq, width, heads = 2, 2048, 2048, 32
    big = CausalTransformer(vocab_size=128, num_layers=1, emb_features=width, num_heads=heads,
                            num_kv_heads=4, head_dim=64, mlp_features=4096, max_seq_len=seq,
                            dtype="bfloat16", loop=Loop(2, step_norm=False, rule=reads))
    big_block, = big.counted_blocks()
    x_sp = jax.ShapeDtypeStruct((batch, seq, width), jnp.bfloat16)
    v_big = nn.unbox(jax.eval_shape(big_block.init, jax.random.key(0), x_sp))
    cot_sp = jax.ShapeDtypeStruct((batch, seq, heads), jnp.float32)

    def sm103_step(variables, stream_in, cot_in):
        passed = PassRead(AppliedShift(stream_in, stream_in, stream_in.dtype), differential=True)
        ref = big_block.apply(variables, passed, stream_in, method=big_block._reference)
        assert isinstance(ref, Reference)
        return jnp.sum(ref.strength * cot_in)

    with uncached():
        comp = lowered_for(jax.value_and_grad(sm103_step, argnums=(0, 1)),
                           (v_big, x_sp, cot_sp), "sm103").compile()
    intervals = assignment_of(comp).intervals()
    assert intervals is not None
    full_elems = batch * seq * width
    wide = [(iv.instruction, iv.shape) for iv in intervals
            if iv.dtype == "f32" and math.prod(iv.shape) == full_elems]
    assert len(wide) <= 1, wide
