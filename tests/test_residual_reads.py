"""Residual reads across decoder, diffusion and spatial transformer loops."""

import dataclasses
import functools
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

from dew.nn.attention_blocks import Stage
from dew.nn.attention_residuals import ReadTables, anchored_departure
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.dit import SimpleDiT
from dew.nn.backbones.looping import refined_point
from dew.nn.backbones.unet import Unet
from dew.nn.backbones.unet_condition import UNet2DCondition, UNetStage
from dew.nn.pass_rules import (
    CrossPassMemory,
    MemoryBank,
    PassReads,
    ResidualReads,
    TimedStep,
    TimeReads,
    evaluation_plan,
    knot_weights,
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


def refined_estimate(looped, variables, tokens, *, forward: bool):
    """A walk's estimate at τ = 0.25: asked of its forward (`loop_refining`), or its refined query from the
    point `refined_point` forms between the walk's ends."""
    walk = looped.apply(variables, tokens, loop_refining=0.25 if forward else None,
                        mutable=[REFINEMENT])[1][REFINEMENT]
    if forward:
        return walk["estimate"][0]
    point = refined_point(walk["first"][0], walk["last"][0], jnp.full(tokens.shape, 0.25))
    return looped.apply(variables, walk["anchor"][0], point, 0.25, tokens, method="refined")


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


def _bridged_loops_on_fsdp(prepared=lambda _model, variables, _tokens: variables, *, by_layout: bool = False,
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
    variables = prepared(plain, nn.unbox(jax.jit(plain.init)(jax.random.key(0), tokens)), tokens)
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
def test_a_gathered_loop_reads_its_resident_windows_on_its_region_mesh():
    """A float32 decoder's gathered loop on `MeshSpec(fsdp=2)` (an Auto axis outside its region, Explicit
    within) whose MLP kernels are resident bfloat16 windows (`quantization.frozen_storage`, its `QUANTIZATION`
    collection): the region places every collection it carries, the windows' planes beside the bridge's
    constants, on its own mesh (row 21722), where its rows meet them, its planes whole over the region's
    axes, replicated or split over fsdp outside it as the layout places them, and the loop computes and
    learns as the ungathered one does."""
    from reference_error import assert_rows_near

    from dew import quantization

    def windowed_site(path, leaf) -> bool:
        return (jax.tree_util.keystr(path[-1:], simple=True) == "kernel" and jnp.ndim(leaf) == 2
                and "mlp" in jax.tree_util.keystr(path, simple=True, separator="/").lower())

    def windowed(model, variables, tokens):
        # Its MLP kernels in bfloat16, which a window holds whole, the decoder computing in float32.
        params = jax.tree_util.tree_map_with_path(
            lambda path, leaf: jnp.asarray(leaf, jnp.bfloat16) if windowed_site(path, leaf) else leaf,
            variables["params"])
        sites = sorted({jax.tree_util.keystr(path[:-1], simple=True, separator="/")
                        for path, leaf in jax.tree_util.tree_leaves_with_path(params)
                        if windowed_site(path, leaf)})
        return quantization.frozen_storage(model, {**variables, "params": params}, tokens, windows=sites)

    for by_layout in (False, True):
        # 128 wide, so each MLP kernel's depth is whole 128-deep groups, which a window encodes.
        (ref, ref_grads, _), (got, got_grads, _) = _bridged_loops_on_fsdp(
            windowed, by_layout=by_layout, emb_features=128, mlp_features=256)
        for (path, found), wanted in zip(jax.tree_util.tree_leaves_with_path((got, got_grads)),
                                         jax.tree.leaves((ref, ref_grads)), strict=True):
            assert_rows_near(np.asarray(found, np.float64).reshape(1, -1),
                             np.asarray(wanted, np.float64).reshape(1, -1),
                             f"{jax.tree_util.keystr(path)} placed by layout: {by_layout}", scaled=2.0**-16)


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


TIMED_WALKS = {"two passes": (2, None), "four passes": (4, None), "eight passes cut at four": (8, 4)}
"""Exp walks of residual reads by time (`Loop.sampler`), each its passes and its truncated backpropagation's
passes (`Loop.backprop_steps`)."""


# Each walk once, each timing at least once.
@pytest.mark.parametrize("walked, timing", [("two passes", "writer"), ("four passes", "writer"),
                                            ("eight passes cut at four", "reader")],
                         ids=["two passes-writer", "four passes-writer", "eight passes cut at four-reader"])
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


def _dropped(tree, names):
    """`tree` without the keys starting with one of `names`."""
    if not isinstance(tree, dict):
        return tree
    return {name: _dropped(value, names) for name, value in tree.items() if not name.startswith(names)}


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


def test_a_loops_differential_attention_reaches_an_attention_beside_a_mamba_in_a_parallel_layer():
    """A residual-read loop differencing its attention (`ResidualReads.differential_attention`) over
    Falcon-H1's parallel layers, an attention beside a Mamba-2, each scaled in and out: its strength holds the
    attention branch's heads, its logits the loop's without it until its reads move, then not, where the
    loop refused a block whose softmax attention sat in a parallel branch."""
    from dew.nn.mixers.attention import AttentionMixer
    from dew.nn.mixers.mamba2 import Mamba2Mixer
    from dew.nn.mixers.parallel import ParallelBranch, ParallelMixer

    tokens = ids()
    reads = ResidualReads(1, TimeReads(3))
    mixer = ParallelMixer(branches=(
        ParallelBranch("mamba", Mamba2Mixer(num_heads=4, head_dim=8, state_size=8, n_groups=1, chunk_size=4),
                       1.3, 0.7),
        ParallelBranch("attention", AttentionMixer(), 0.8, 0.6)))

    def model(rule):
        return CausalTransformer(**{"vocab_size": VOCAB, **TINY_DECODER, "tie_embeddings": False,
                                    "mixer": mixer, "loop": Loop(2, step_norm=False, rule=rule)})

    plain, differenced = model(reads), model(dataclasses.replace(reads, differential_attention=True))
    variables = jax.jit(differenced.init)(jax.random.key(0), tokens)
    strength = [leaf.shape for path, leaf in jax.tree_util.tree_leaves_with_path(variables["params"])
                if "differential_strength" in jax.tree_util.keystr(path)]
    assert strength and all(shape == (TINY_DECODER["emb_features"], 4) for shape in strength), strength
    held = {**variables, "params": _dropped(variables["params"], ("differential_",))}
    np.testing.assert_array_equal(differenced.apply(variables, tokens), plain.apply(held, tokens))
    moved = moved_reads(variables, 3)
    unmoved = {**moved, "params": _dropped(moved["params"], ("differential_",))}
    assert np.any(np.asarray(differenced.apply(moved, tokens)) != np.asarray(plain.apply(unmoved, tokens)))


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


def _unet(loop: Loop | None) -> UNet2DCondition:
    return UNet2DCondition(stages=(UNetStage(32, 2, depth=2, loop=loop),), blocks_per_level=1, norm_groups=8)


SPAN_SEEDS = 16
"""Paired draws for a loop whose passes are recomputed, against the same loop keeping its spans' residuals."""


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
