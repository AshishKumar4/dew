"""mHC's streams over a range of layers (`HyperConnections.hc_layers`), composed with what reads them.

A range is entered at its first layer as the stack enters its streams (`enter_streams`) and left at its
last by the head the stack's end would collapse them by (`leave_streams`), or, where the stack ends in
the range and no loop runs it again, by the stack's own collapse (`HyperConnections.ends_stack`). So a
range spanning the stack computes what streams over the whole stack do, whatever reads them: engram
layers, DSpark's targets, V4's prediction depths, a learned head and Single-Pass mHC. Each released
fixture's whole-stack decoder is the reference arm, check 1 against it in float64.
"""

import contextlib
import dataclasses
import math
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from interop_support import assert_restores
from model_support import attending
from reference_error import assert_as_exact, assert_rows_near, dew_path, with_gradients

from dew.interop import Pretrained, PretrainedDecoder
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.hyper_connections import GatedRead, GatedResidual, HyperConnections
from dew.nn.kernels import generation
from dew.nn.kernels.lowered import kernel_calls

FIXTURES = Path(__file__).parent / "fixtures" / "hf"

SPANNING = ("deepseek-v4-tiny", "deepseek-v4-dspark-tiny", "deepseek-v41-tiny", "qwen4-exp-tiny",
            "glm5-next-tiny")
"""The released fixtures streaming their whole stack: V4's weighted head and prediction depths, V4's
DSpark, V4.1's Single-Pass schedule, carried head, engram layers and DSpark, Qwen4-Exp's gated residual
and engram layers, and GLM-5.3-Flash's mean."""

SPANNING_SEEDS = 8
"""Check 1's declared seeds for each spanning range, sized by `seeds_for` on armada."""


def _loaded(name: str) -> Pretrained:
    return Pretrained.load(FIXTURES / name, dtype="float32")


def _spanning(model):
    """`model` with its streams over the range of layers spanning its stack, [0, num_layers)."""
    hc = model.hyper_connections
    return model.clone(hyper_connections=dataclasses.replace(hc, hc_layers=(0, model.num_layers)))


def _drawn(loaded: Pretrained):
    """Check 1's draw: the fixture's weights and two rows of sixteen drawn ids."""
    vocab = loaded.model.vocab_size
    return lambda seed: (loaded.variables,
                         np.random.default_rng(seed).integers(0, vocab, (2, 16)).astype(np.int32))


def _read(model):
    """What a decoder streaming its layers hands its readers, jitted: its logits, V4's prediction depths'
    logits where it has depths (from the streams its trunk ends with), and DSpark's context where it
    drafts (its targets' streams)."""
    def run(variables, ids):
        prediction, logits = model.apply(variables, ids, method="states_and_logits")
        read = {"logits": logits}
        if model.mtp_hyper_connections is not None:
            read["depths"] = model.apply(variables, prediction, ids, method="mtp_logits")
        if model.dspark is not None:
            _, sown = model.apply(variables, ids, mutable=["prediction_inputs"])
            read["draft context"] = model.apply(variables, sown["prediction_inputs"], method="draft_context")
        return read
    return jax.jit(run)


def _head_moved(model, variables):
    """`variables` with the stack's head's weights (`hc_head`) moved to `model`'s last layer, which leaves
    the streams itself under a loop over a range ending there."""
    params = dict(variables["params"])
    if "hc_head" in params:
        last = f"layers_{model.num_layers - 1}"
        params[last] = {**params[last], "hc_head": params.pop("hc_head")}
    return {**variables, "params": params}


@attending("reference")
@pytest.mark.parametrize("name", SPANNING)
def test_streams_over_a_range_spanning_the_stack_compute_the_whole_stacks(name):
    """A released decoder's streams over the range of layers spanning its stack, entered by its first
    layer and left by the stack's own collapse, are on par with its streams over the whole stack (check
    1, against them in float64): its logits, its engram layers', learned head's and Single-Pass
    schedule's included, V4's prediction depths reading the streams the trunk ends with, and DSpark's
    context, its targets' streams. So are its logits under a loop of one pass, which computes the stack once:
    a loop runs the range again, so the range's last layer leaves the streams itself, by the head the stack's
    end would collapse them by, which it holds (`hc_head`): V4's learned head, Qwen4-Exp's gated read,
    V4.1's carried pre or the mean. The loop drafts by no DSpark, which reads beside a loop's residual, and
    V4's depths, which read the streams the trunk ends with, are refused under one."""
    loaded = _loaded(name)
    whole = loaded.model
    ranged = _spanning(whole)
    looped = (None if whole.mtp_hyper_connections is not None
              else ranged.clone(dspark=None, loop=Loop(1, step_norm=False)))

    def left(logits) -> dict:
        return {} if looped is None else {"left by its last layer": logits()}

    def over_the_range(variables, ids):
        return {"read": _read(ranged)(variables, ids),
                **left(lambda: looped.apply(_head_moved(whole, variables), ids))}

    def over_the_stack(model):
        def run(variables, ids):
            read = _read(model)(variables, ids)
            return {"read": read, **left(lambda: read["logits"])}
        return jax.jit(run)

    assert_as_exact(jax.jit(over_the_range), dew_path(over_the_stack(whole)), _drawn(loaded),
                    f"{name} over a spanning range", seeds=SPANNING_SEEDS,
                    truth_fn=over_the_stack(whole.clone(dtype=jnp.float64)))
    if name == "qwen4-exp-tiny":
        _check_deferred_write_observations_and_mixed_scan(loaded)


def _check_deferred_write_observations_and_mixed_scan(loaded: Pretrained):
    """Observed/intercepted `DecoderBlock` boundaries materialize `DeferredWrite` instead of leaking
    pre-FFN streams, and mixed-storage (bf16 embeddings + fp32 `dtype=None` layers) scanned runs keep
    uniform carry dtypes matching the plain stack bit for bit."""
    from dew.nn import inspection
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.base import Step
    from dew.objectives.lm.objective import LMObjective

    whole = loaded.model
    text = jnp.asarray(np.random.default_rng(7).integers(0, whole.vocab_size, (2, 17)), jnp.int32)
    step = Step(jnp.asarray(0), jax.random.key(0), None)
    objective = LMObjective(whole, 16)
    _, (layer1, last) = jax.jit(
        lambda v: objective.final_states(v, {"text": text}, step, layers=(1, -1)))(loaded.variables)
    expected_shape = (2, 16, whole.hyper_connections.hc_mult, whole.emb_features)
    assert isinstance(layer1, jax.Array) and layer1.shape == expected_shape, type(layer1)
    assert isinstance(last, jax.Array) and last.shape == expected_shape, type(last)
    with inspection.watching(("DecoderBlock",)):
        _, watched = jax.jit(
            lambda v: whole.apply(v, text[:, :-1], mutable=[inspection.INSPECTED]))(loaded.variables)
    seen = watched[inspection.INSPECTED]["layers_1"][inspection.SOWN]
    expected_stats = jax.jit(inspection.statistics)(layer1)
    for field in expected_stats:
        np.testing.assert_array_equal(np.asarray(seen[field]), np.asarray(expected_stats[field]),
                                      err_msg=f"layers_1 watched {field}")

    mixed = CausalTransformer(
        vocab_size=64, emb_features=32, num_layers=4, num_heads=2, mlp_features=64, max_seq_len=32,
        dtype=None, pre_norms=False,
        hyper_connections=HyperConnections(head="gated", hc_mult=4, hc_lowrank=8))
    truth_model = mixed.clone(dtype=jnp.float64)
    init_mixed = jax.jit(mixed.init)

    def draw_mixed(seed: int):
        ids = np.random.default_rng(seed + 11).integers(0, 64, (2, 16)).astype(np.int32)
        raw = nn.unbox(init_mixed(jax.random.key(seed + 3), ids))
        params = dict(raw["params"])
        params["embed_tokens"] = {**params["embed_tokens"],
                                  "embedding": params["embed_tokens"]["embedding"].astype(jnp.bfloat16)}
        return {**raw, "params": params}, ids

    def mixed_step(model, scan_mode: str, *, widen: bool = False):
        def run(variables, ids):
            used = jax.tree.map(lambda leaf: leaf.astype(jnp.float64), variables) if widen else variables

            def loss(p):
                logits = model.apply({**used, "params": p}, ids, train=True)
                assert isinstance(logits, jax.Array)
                return jnp.mean(jnp.sin(logits.astype(jnp.float64 if widen else jnp.float32)))

            with generation.chosen(layer_scan=scan_mode):
                return jax.value_and_grad(loss)(used["params"])

        return jax.jit(run)

    assert_as_exact(
        mixed_step(mixed, "scanned"), dew_path(mixed_step(mixed, "plain")), draw_mixed,
        "mixed-storage scanned gated streams", seeds=SPANNING_SEEDS,
        truth_fn=mixed_step(truth_model, "plain", widen=True))
    mixed_vars, _ = draw_mixed(0)
    tiny_ids = jnp.asarray(np.random.default_rng(11).integers(0, 64, (2, 17)), jnp.int32)
    mixed_obj = LMObjective(mixed, 16)
    with generation.chosen(layer_scan="scanned"):
        _, (scan_l1, scan_last) = jax.jit(
            lambda v: mixed_obj.final_states(v, {"text": tiny_ids}, step, layers=(1, -1)))(mixed_vars)
    assert isinstance(scan_l1, jax.Array) and scan_l1.shape == (2, 16, 4, 32), type(scan_l1)
    assert isinstance(scan_last, jax.Array) and scan_last.shape == (2, 16, 4, 32), type(scan_last)


class _Launch(NamedTuple):
    """A compiled step's native launch: each operand's shape and the launch and result it is a view of (None
    where it is no launch's), its results' shapes, and those sources that are fp32 row statistics."""

    name: str
    inputs: list[tuple[int, ...]]
    sources: list[tuple[str, int | None] | None]
    outputs: list[tuple[int, ...]]
    stats: set[tuple[str, int | None]]

    def reads(self, source, shape) -> bool:
        """Whether an operand of `shape` is a view of `source`."""
        return (shape, source) in zip(self.inputs, self.sources, strict=True)


def _launches(compiled, count) -> list[_Launch]:
    """A compiled step's native launches, `count` the rows whose statistics they share."""
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import element_type

    module, = hlo.compiled_modules(compiled)
    entry = {op.name: op for op in hlo.instructions(module) if op.entry}
    names = {name for name, op in entry.items() if op.custom_call_target == "__rime$kernel"}

    def source(value):
        while value.opcode in ("reshape", "bitcast"):
            value = entry[value.operands[0]]
        slot = None
        if value.opcode == "get-tuple-element":
            slot, value = value.proto.tuple_index, entry[value.operands[0]]
        return (value.name, slot) if value.name in names else None

    found = []
    for name in names:
        operands = [entry[argument] for argument in entry[name].operands]
        shapes = [operand.proto.shape for operand in operands]
        inputs, sources = [tuple(shape.dimensions) for shape in shapes], [source(each) for each in operands]
        result = entry[name].proto.shape
        found.append(_Launch(
            name, inputs, sources, [tuple(s.dimensions) for s in result.tuple_shapes or (result,)],
            {read for shape, read in zip(shapes, sources, strict=True) if read is not None
             and element_type(shape) == "f32" and math.prod(shape.dimensions) == count}))
    return found


@pytest.mark.parametrize("mode", ["narrow", "wide", "training", "split", "host"])
def test_a_gated_site_projects_the_streams_and_joins_injection_on_blackwell(mode):
    """Keep the stream projection and gated read native through partitioning and host lookups.
    The grouped write accepts both fp32 and bf16 injection factors on bf16 streams."""
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import _device, compiling_for

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.host_memory import rows_at
    from dew.nn.norms import Injected
    from dew.nn.sharding import placing

    devices = 2 if mode == "split" else 1
    mesh = _device("sm103", (("data", devices),))
    whole = NamedSharding(mesh, PartitionSpec())
    split = NamedSharding(mesh, PartitionSpec("data"))
    factors = jnp.float32 if mode == "wide" else jnp.bfloat16
    train = mode in ("training", "split", "host")
    spec = HyperConnections(head="gated", hc_mult=4, hc_lowrank=256)
    site = GatedResidual(spec, 2048, dtype=jnp.bfloat16)
    rows = 512
    streams = jax.ShapeDtypeStruct((devices, rows, 4, 2048), jnp.bfloat16, sharding=split)
    injection = jax.ShapeDtypeStruct((devices, rows, 4), factors, sharding=split)
    variables = nn.unbox(jax.eval_shape(site.init, jax.random.key(0), streams))
    variables = jax.tree.map(lambda leaf: leaf.update(sharding=whole), variables)

    def update(params, x, branch, weights):
        return site.apply(params, x, Injected(branch, weights))

    def step(params, x, weights, branch, ids):
        if ids is not None:
            branch = rows_at(branch, ids)
        if not train:
            return update(params, x, branch, weights)
        values, pull = jax.vjp(update, params, x, branch, weights)
        return values, pull(jax.tree.map(jnp.ones_like, values))

    if mode == "host":
        branch = jax.ShapeDtypeStruct((65536, 2048), factors, sharding=whole.with_memory_kind("pinned_host"))
        ids = jax.ShapeDtypeStruct((devices, rows), jnp.int32, sharding=split)
    else:
        branch = jax.ShapeDtypeStruct((devices, rows, 2048), factors, sharding=split)
        ids = None
    with (nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)), compiling_for("sm103", mesh),
          generation.chosen(rms_norm="rime", gated_read="rime", grouped_matmul="rime")):
        lowered = jax.jit(step).lower(variables, streams, injection, branch, ids)
    calls = kernel_calls(lowered)
    norm, = (call for call in calls if call.name == "row_norm_fwd")
    assert ((rows, 2048), "bf16") in norm.signature[0], norm.signature
    products = [shape for call in calls if call.name == "gemm" for shape, _ in call.signature[1]]
    assert (rows, 260) in products and (rows, 4) not in products, products
    compiled = lowered.compile()
    if mode == "host":
        memory = compiled.memory_analysis()
        held = branch.size * branch.dtype.itemsize
        assert memory is not None and memory.host_argument_size_in_bytes == held, memory
    launches = _launches(compiled, rows * 4)
    streams_shape, read_shape, joint = (rows, 8192), (rows, 2048), (rows, 260)
    projection, = (each for each in launches
                   if (8192, 260) in each.inputs and streams_shape in each.inputs and joint in each.outputs)
    assert all((8192, 4) not in each.inputs for each in launches)
    # Every reader of the streams takes the norm's first result, as the projection does. The cost model joins
    # the norm into its readers, each then taking its one row statistic too, or runs it apart, that result
    # then the normed rows.
    normed = projection.sources[projection.inputs.index(streams_shape)]
    assert normed is not None and normed[1] == 0 and len(projection.stats) <= 1, launches
    source, = (each for each in launches if each.name == normed[0])
    assert (rows * 4,) in source.outputs, launches

    def takes_streams(each, at):
        return (each.inputs[at], each.sources[at], each.stats) == (streams_shape, normed, projection.stats)

    # The gate and the streams have one shape: the read's first operand is the gate's product, its second
    # the streams, forward and in the pullback that makes both their cotangents.
    reads = [each for each in launches if each.inputs[:2] == [streams_shape] * 2]
    read, = (each for each in reads if each.outputs == [read_shape])
    assert takes_streams(read, 1) and read.sources[0] not in (None, normed), launches
    if train:
        pullback, = (each for each in reads if each.outputs == [streams_shape] * 2)
        assert takes_streams(pullback, 1) and pullback.sources[0] == read.sources[0], launches
        assert pullback.inputs[2] == read_shape, launches
        # The weight pullback reduces over tokens.
        assert any(each.inputs[1] == joint and (1, 8192, 260) in each.outputs and takes_streams(each, 0)
                   for each in launches), launches
        # `d_normed_down + d_normed_gated` folds into `down_inject_proj` backward's GEMM epilogue.
        from dew.telemetry import hlo

        mod = hlo.walked_module(compiled)
        assert mod is not None
        wide_adds = [
            ins.name for ins in hlo.instructions(mod)
            if ins.entry and ins.opcode == "fusion"
            and tuple(ins.proto.shape.dimensions) == streams_shape
            and "add_any" in (ins.proto.metadata.op_name or "")
        ]
        assert not wide_adds, wide_adds
        if mode == "training":
            _check_plain_seam_and_deferred_write_on_sm103(site, variables, streams, mesh, whole, split, rows)


def _check_plain_seam_and_deferred_write_on_sm103(site, variables, streams, mesh, whole, split, rows):
    """Plain (`branch=None`) `GatedResidual` seams fuse `d_stream` inside `rime.row_norm_bwd`, and
    adjacent gated decoder layers defer FFN writes into the next layer's `RMSNorm.seam` (`DeferredWrite`)."""
    from kernel_compile import compiling_for

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.sharding import placing
    from dew.telemetry import hlo

    def plain_step(params, x):
        values, pull = jax.vjp(lambda p, s: site.apply(p, s, None), params, x)
        return values, pull(jax.tree.map(jnp.ones_like, values))

    with (nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)), compiling_for("sm103", mesh),
          generation.chosen(rms_norm="rime", gated_read="rime", grouped_matmul="rime")):
        plain_compiled = jax.jit(plain_step).lower(variables, streams).compile()
    plain_mod = hlo.walked_module(plain_compiled)
    assert plain_mod is not None
    plain_adds = [
        ins.name for ins in hlo.instructions(plain_mod)
        if ins.entry and ins.opcode == "fusion"
        and tuple(ins.proto.shape.dimensions) in ((rows, 8192), (1, rows, 4, 2048))
        and "add_any" in (ins.proto.metadata.op_name or "")
    ]
    assert not plain_adds, plain_adds
    loaded = _loaded("qwen4-exp-tiny")
    gated_model = loaded.model.clone(dtype=jnp.bfloat16)
    tiny_ids = jax.ShapeDtypeStruct((1, 16), jnp.int32, sharding=split)
    tiny_vars = jax.tree.map(lambda leaf: leaf.update(sharding=whole),
                             nn.unbox(jax.eval_shape(gated_model.init, jax.random.key(0), tiny_ids)))

    def gated_mean_loss(v, tok):
        out = gated_model.apply(v, tok, train=True)
        assert isinstance(out, jax.Array) and out.ndim == 3
        return jnp.mean(jnp.sin(out.astype(jnp.float32)))

    with (nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)), compiling_for("sm103", mesh),
          generation.chosen(rms_norm="rime", gated_read="rime", grouped_matmul="rime")):
        stack_exe = jax.jit(
            jax.value_and_grad(gated_mean_loss, allow_int=True)).lower(tiny_vars, tiny_ids).compile()
    stack_mod = hlo.walked_module(stack_exe)
    assert stack_mod is not None
    # `qwen4-exp-tiny` has 1-indexed `ple_layer_ids=[2]` (engram on `layers_1`), so `layers_0` must
    # materialize before `layers_1`'s engram while `layers_1 -> layers_2 -> layers_3 -> hc_head` defer.
    eager_writes = [
        ins.proto.metadata.op_name for ins in hlo.instructions(stack_mod)
        if ins.entry and "._write/" in (ins.proto.metadata.op_name or "")
    ]
    assert any("layers_0._write/" in op for op in eager_writes), eager_writes
    deferred_leaks = [
        op for op in eager_writes
        if any(f"layers_{i}._write/" in op for i in (1, 2, 3))
    ]
    assert not deferred_leaks, deferred_leaks
    _check_gated_site_seam_on_sm103(site, variables, mesh, whole, split)


def _check_gated_site_seam_on_sm103(site, variables, mesh, whole, split):
    """Above `streaming_working_bytes()`, `GatedResidual` fuses `RMSNorm.seam` and projections into
    one `bind` (`gated_site_seam`): single-pass `row_norm_fwd` and `down_proj`, zero `add_any`,
    non-CSE'd recomputed `up` (bounded peak temporaries), Explicit `data=2` sharding, and Check 1
    first/second-order derivative parity."""
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import _device, compiling_for

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.norms import Injected
    from dew.nn.sharding import placing
    from dew.telemetry import hlo

    wide_rows = 16384
    big_streams = jax.ShapeDtypeStruct((1, wide_rows, 4, 2048), jnp.bfloat16, sharding=split)
    big_out = jax.ShapeDtypeStruct((1, wide_rows, 2048), jnp.bfloat16, sharding=split)
    big_inj = jax.ShapeDtypeStruct((1, wide_rows, 4), jnp.bfloat16, sharding=split)

    for has_branch in (False, True):
        def run_big(params, x, bo, bi, *, with_branch=has_branch):
            br = Injected(bo, bi) if with_branch else None
            values, pull = jax.vjp(lambda p, s, b: site.apply(p, s, b), params, x, br)
            return values, pull(jax.tree.map(jnp.ones_like, values))

        with (nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)),
              compiling_for("sm103", mesh),
              generation.chosen(rms_norm="rime", gated_read="rime", grouped_matmul="rime")):
            low = jax.jit(run_big).lower(variables, big_streams, big_out, big_inj)
        calls = kernel_calls(low)
        assert sum(call.name == "row_norm_fwd" for call in calls) == 1, calls
        down_calls = [shape for call in calls if call.name == "gemm"
                      for shape, _ in call.signature[1] if shape == (wide_rows, 260)]
        assert len(down_calls) == 1, down_calls
        exe = low.compile()
        mod = hlo.walked_module(exe)
        assert mod is not None
        adds = [
            ins.name for ins in hlo.instructions(mod)
            if ins.entry and ins.opcode == "fusion"
            and tuple(ins.proto.shape.dimensions) in ((wide_rows, 8192), (1, wide_rows, 4, 2048))
            and "add_any" in (ins.proto.metadata.op_name or "")
        ]
        assert not adds, adds
        # Backward recomputes `up_proj` rather than CSE-ing with forward `up` across layers.
        entry = {ins.name: ins for ins in hlo.instructions(mod) if ins.entry}
        up_launches = [
            ins.name for ins in entry.values()
            if ins.custom_call_target in ("__cublas$lt$matmul", "__rime$kernel")
            and any(tuple(entry[op].proto.shape.dimensions) == (wide_rows, 256) for op in ins.operands)
            and any(tuple(sh.dimensions) == (wide_rows, 8192)
                    for sh in (ins.proto.shape.tuple_shapes or (ins.proto.shape,)))
        ]
        assert len(up_launches) == 2, up_launches

    split_mesh = _device("sm103", (("data", 2),))
    s_whole = NamedSharding(split_mesh, PartitionSpec())
    s_split = NamedSharding(split_mesh, PartitionSpec("data"))
    s_vars = jax.tree.map(lambda leaf: leaf.update(sharding=s_whole), variables)
    s_x = jax.ShapeDtypeStruct((2, 8192, 4, 2048), jnp.bfloat16, sharding=s_split)
    s_bo = jax.ShapeDtypeStruct((2, 8192, 2048), jnp.bfloat16, sharding=s_split)
    s_bi = jax.ShapeDtypeStruct((2, 8192, 4), jnp.bfloat16, sharding=s_split)

    def run_split(params, x, bo, bi):
        values, pull = jax.vjp(lambda p, s, o, i: site.apply(p, s, Injected(o, i)), params, x, bo, bi)
        return values, pull(jax.tree.map(jnp.ones_like, values))

    with (nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)),
          compiling_for("sm103", split_mesh),
          generation.chosen(rms_norm="rime", gated_read="rime", grouped_matmul="rime")):
        s_low = jax.jit(run_split).lower(s_vars, s_x, s_bo, s_bi)
    s_calls = kernel_calls(s_low)
    assert sum(call.name == "row_norm_fwd" for call in s_calls) == 1, s_calls
    assert sum(shape == (8192, 260) for call in s_calls if call.name == "gemm"
               for shape, _ in call.signature[1]) == 1, s_calls
    _check_gated_site_seam_numerics()


def _check_gated_site_seam_numerics():
    """Check 1 parity of `gated_site_seam` across primal, VJP, JVP, and `jvp(vjp)` for all
    `(injects, has_branch)` arms against portable XLA and float64 truth."""
    from dew._rime.composites import common as rime_common
    from dew.nn.norms import Injected

    small_l2 = generation.gpu_target("sm103").replace(l2_bytes=4096)
    tiny_spec = HyperConnections(head="gated", hc_mult=4, hc_lowrank=8)
    for injects, has_branch in ((True, False), (True, True), (False, True)):
        tiny_site = GatedResidual(tiny_spec, 32, injects=injects, dtype=jnp.bfloat16)
        truth_site = GatedResidual(tiny_spec, 32, injects=injects, dtype=jnp.float64)

        def draw_tiny(seed: int, *, _site=tiny_site):
            rng = np.random.default_rng(seed + 101)
            x = jnp.asarray(rng.normal(0.0, 0.5, (2, 16, 4, 32)), jnp.bfloat16)
            bo = jnp.asarray(rng.normal(0.0, 0.5, (2, 16, 32)), jnp.bfloat16)
            bi = jnp.asarray(rng.normal(0.0, 0.5, (2, 16, 4)), jnp.bfloat16)
            v = nn.unbox(jax.jit(_site.init)(jax.random.key(seed + 7), x))
            return v, x, bo, bi

        def eval_site(mdl, *, use_rime: bool, widen: bool = False, _has_branch=has_branch):
            def run(v, x, bo, bi):
                if widen:
                    v = jax.tree.map(lambda a: a.astype(jnp.float64), v)
                    x, bo, bi = x.astype(jnp.float64), bo.astype(jnp.float64), bi.astype(jnp.float64)

                def scalar(p, s, o, i):
                    res = mdl.apply(p, s, Injected(o, i) if _has_branch else None)
                    assert isinstance(res, GatedRead)
                    total = jnp.mean(jnp.sin(res.read.astype(jnp.float64 if widen else jnp.float32)))
                    total = total + 0.5 * jnp.mean(
                        jnp.cos(res.streams.astype(jnp.float64 if widen else jnp.float32)))
                    if res.injection is not None:
                        total = total + 0.25 * jnp.mean(
                            res.injection.astype(jnp.float64 if widen else jnp.float32))
                    return total

                ctx = ((rime_common.meaning(), generation.assumed(small_l2),
                        generation.chosen(rms_norm="rime", gated_read="rime", grouped_matmul="rime"))
                       if use_rime else (generation.chosen(rms_norm="xla", gated_read="xla"),))
                with contextlib.ExitStack() as stack:
                    for cm in ctx:
                        stack.enter_context(cm)
                    val, grads = jax.value_and_grad(scalar, argnums=(0, 1, 2, 3))(v, x, bo, bi)
                    tangents = jax.tree.map(lambda a: jnp.full_like(a, 0.1), (v, x, bo, bi))
                    _, dval = jax.jvp(scalar, (v, x, bo, bi), tangents)
                    _, hvp = jax.jvp(lambda *a: jax.grad(scalar, argnums=(0, 1, 2, 3))(*a),
                                     (v, x, bo, bi), tangents)
                    return val, grads, dval, hvp

            return jax.jit(run)

        assert_as_exact(
            eval_site(tiny_site, use_rime=True), dew_path(eval_site(tiny_site, use_rime=False)),
            draw_tiny, f"gated_site_seam injects={injects} branch={has_branch}",
            seeds=SPANNING_SEEDS, truth_fn=eval_site(truth_site, use_rime=False, widen=True))


TINY_SITE = HyperConnections(head="gated", hc_mult=4, hc_lowrank=8)
"""A gated site small enough to run on a CPU whose streams, four of 32, dwarf its rank of 8, as a wide model's
do: where `GatedResidual` takes its fused seam (`joined.gated_site_seam`) past the streaming working set."""


@contextlib.contextmanager
def _on_the_seam():
    """Rime's launches lowered to their meaning, on a target whose streaming working set the tiny site's
    streams pass (`norm_swiglu.streaming_working_bytes`), its norm, read and products Rime's: the fused seam's
    route, as a wide model takes it on a GPU."""
    from dew._rime.composites import common as rime_common

    with (rime_common.meaning(), generation.assumed(generation.gpu_target("sm103").replace(l2_bytes=4096)),
          generation.chosen(rms_norm="rime", gated_read="rime", grouped_matmul="rime")):
        yield


def _seam_pulled(site, variables, operands: tuple, cotangents: tuple):
    """`site`'s parameters', streams', branch output's and injection's gradients of `cotangents` (its read's,
    injection's and streams'), on its fused seam: the one `bind` it takes, no rematerialized site beside it
    (`nn.remat`'s checkpoint, the seam's fallback)."""
    from dew.nn import programs
    from dew.nn.norms import Injected

    def update(params, streams, output, injection):
        made = site.apply(params, streams, Injected(output, injection))
        return made.read, made.injection, made.streams

    def pulled(*arguments):
        return jax.vjp(update, *arguments)[1](cotangents)

    with _on_the_seam():
        traced = jax.make_jaxpr(pulled)(variables, *operands)
        assert not [eq for eq in programs.equations(traced.jaxpr) if eq.primitive.name == "checkpoint"]
        return jax.jit(pulled)(variables, *operands)


def test_a_gated_seams_gradients_read_its_norms_weight_as_its_forward_rounds_it():
    """A bf16 `GatedResidual` on its fused seam (`joined.gated_site_seam`), its parameters bf16 as a bf16
    model holds them, its norm's scale 1/256: its offset gain `1 + 1/256` rounds to one in bf16, as the
    forward's launch adds it (`norms.rms_gain`), so the site computes a zero scale's forward, and every
    gradient is bitwise a zero scale's (row 21870: the backward's replay of the normed rows took the gain in
    fp32, 1.00390625, moving the projections' and the streams' gradients)."""
    site = GatedResidual(TINY_SITE, 32, dtype=jnp.bfloat16)
    rng = np.random.default_rng(21870)
    operands = tuple(jnp.asarray(rng.normal(0.0, 0.5, shape), jnp.bfloat16)
                     for shape in ((2, 16, 4, 32), (2, 16, 32), (2, 16, 4)))
    cotangents = tuple(jnp.asarray(rng.normal(0.0, 1.0, shape), jnp.bfloat16)
                       for shape in ((2, 16, 32), (2, 16, 4), (2, 16, 4, 32)))
    variables = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16),
                             nn.unbox(jax.jit(site.init)(jax.random.key(7), operands[0])))

    def scaled(value: float):
        def held(path, leaf):
            return jnp.full_like(leaf, value) if "hc_norm" in jax.tree_util.keystr(path) else leaf

        return jax.tree_util.tree_map_with_path(held, variables)

    offset, zero = (_seam_pulled(site, scaled(value), operands, cotangents) for value in (1 / 256, 0.0))
    for got, want in zip(jax.tree.leaves(offset), jax.tree.leaves(zero), strict=True):
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))


@pytest.mark.mesh(devices=2)
def test_a_split_gated_seam_sums_its_norms_weight_gradient_before_rounding_it():
    """A bf16 `GatedResidual` on its fused seam over two data shards, each a row of 16 tokens, its parameters
    bf16: its norm's scale's gradient is the one-device call's, each shard's partial summed in fp32 before
    one rounding to bf16 (`sharding.widened_whole`). The second row repeats the first's tokens, its
    cotangents the first's negated, the last eight's halved (exact in every rounding), so each shard's
    partial is far larger than their sum (row 21871: each shard's partial rounded to bf16 before the map's
    transpose summed them, its error that rounding of the partials, not of their sum)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.sharding import placing

    site = GatedResidual(TINY_SITE, 32, dtype=jnp.bfloat16)
    rng = np.random.default_rng(21871)
    first = [rng.normal(0.0, 0.5, shape) for shape in ((1, 16, 4, 32), (1, 16, 32), (1, 16, 4))]
    operands = tuple(jnp.asarray(np.concatenate([each, each]), jnp.bfloat16) for each in first)
    # Large cotangents on the first eight tokens, small on the last eight: the partials cancel to the last's.
    weights = np.where(np.arange(16) < 8, 64.0, 4.0)
    turned = np.where(np.arange(16) < 8, -1.0, -0.5)

    def cotangent(*shape):
        drawn = rng.normal(0.0, 1.0, (1, 16, *shape)) * weights.reshape(1, 16, *(1,) * len(shape))
        drawn = np.asarray(jnp.asarray(drawn, jnp.bfloat16), np.float64)
        return jnp.asarray(np.concatenate([drawn, drawn * turned.reshape(1, 16, *(1,) * len(shape))]),
                           jnp.bfloat16)

    cotangents = (cotangent(32), cotangent(4), cotangent(4, 32))
    variables = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16),
                             nn.unbox(jax.jit(site.init)(jax.random.key(7), operands[0])))

    def norm_gradient(gradients) -> np.ndarray:
        found = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(gradients[0])
                 if "hc_norm" in jax.tree_util.keystr(path)]
        return np.asarray(found[0], np.float64).reshape(1, -1)

    whole = norm_gradient(_seam_pulled(site, variables, operands, cotangents))
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    split, replicated = NamedSharding(mesh, PartitionSpec("data")), NamedSharding(mesh, PartitionSpec())
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)):
        placed = tuple(jax.device_put(each, split) for each in (*operands, *cotangents))
        params = jax.device_put(variables, replicated)
        shards = norm_gradient(_seam_pulled(site, params, placed[:3], placed[3:]))
    # One bf16 rounding of the fp32 total apart: the two calls' fp32 sums in their own orders.
    assert_rows_near(shards.T, whole.T, "a split seam's norm weight gradient", scaled=2.0 ** -6)


def test_a_gated_seam_on_a_mixed_mesh_takes_its_branch_as_its_map_places_it():
    """A bf16 `GatedResidual`'s training step with a branch written into its streams on four B300s of
    `MeshSpec(fsdp=2, explicit=("data",))`, four rows split on the Explicit data axis: the fused seam takes
    it (one `row_norm_fwd`, one down projection), its map placing the branch as its rows' split on the
    Explicit axis and leaving the Auto one to the partitioner (`sharding.placed_for_map`) (row 21872: the
    seam compared the branch's type, placed on data alone, with its rows' split over data and fsdp, refused
    every injected seam and rematerialized the whole site)."""
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.norms import Injected
    from dew.nn.sharding import placing
    from dew.training import MeshSpec

    mesh = MeshSpec(fsdp=2, explicit=("data",)).build(generation.compile_only_gpus("sm103", 4))
    whole, split = NamedSharding(mesh, PartitionSpec()), NamedSharding(mesh, PartitionSpec("data"))
    site = GatedResidual(HyperConnections(head="gated", hc_mult=4, hc_lowrank=256), 2048, dtype=jnp.bfloat16)
    streams = jax.ShapeDtypeStruct((4, 8192, 4, 2048), jnp.bfloat16, sharding=split)
    output = jax.ShapeDtypeStruct((4, 8192, 2048), jnp.bfloat16, sharding=split)
    injection = jax.ShapeDtypeStruct((4, 8192, 4), jnp.bfloat16, sharding=split)
    variables = jax.tree.map(lambda leaf: leaf.update(sharding=whole),
                             nn.unbox(jax.eval_shape(site.init, jax.random.key(0), streams)))

    def update(params, x, branch, weights):
        return site.apply(params, x, Injected(branch, weights))

    def step(*operands):
        values, pull = jax.vjp(update, *operands)
        return values, pull(jax.tree.map(jnp.ones_like, values))

    # The mesh's Explicit axis typed on its concrete devices, as a run places its rows.
    with (nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)), compiling_for("sm103", mesh),
          jax.set_mesh(mesh), generation.chosen(rms_norm="rime", gated_read="rime", grouped_matmul="rime")):
        lowered = jax.jit(step).lower(variables, streams, output, injection)
    calls = kernel_calls(lowered)
    assert sum(call.name == "row_norm_fwd" for call in calls) == 1, calls
    downs = [shape for call in calls if call.name == "gemm"
             for shape, _ in call.signature[1] if shape[-1] == 260]
    assert len(downs) == 1, downs


@pytest.mark.parametrize("kind", ["direct", "dense", "train", "weights", "master", "experts", "one tile",
                                  "hopper"])
def test_projected_rows_use_their_saved_statistic_on_the_product_input(kind):
    """Check shared statistics on Blackwell and register use in a wide Hopper training step. A fused norm
    replays for each tile of N its product stages, so on Hopper Rime joins it where N is one tile ("one
    tile": 128 columns, where the product must read the scale and row statistic beside its input) and may
    keep it apart where N spans several (1536 columns), or on Blackwell, whose product then waits for each
    stage it computes; either way the forward and both pullbacks are there."""
    from kernel_compile import lowered_for

    from dew.nn.backbones.decoder_block import _read_prenormed, residual_normed
    from dew.nn.dense import Dense
    from dew.nn.kernels import gemm
    from dew.nn.norms import RMSNorm

    hopper = kind == "hopper"
    rows, depth, width = (32768, 2560, 4096) if hopper else (512, 1024, 128 if kind == "one tile" else 1536)
    matrix = (4, depth, width) if kind == "experts" else (depth, width)
    matrix_dtype = jnp.float32 if kind == "master" else jnp.bfloat16
    args = (jax.ShapeDtypeStruct((2, rows // 2, depth), jnp.bfloat16),
            jax.ShapeDtypeStruct((depth,), jnp.float32), jax.ShapeDtypeStruct(matrix, matrix_dtype),
            jax.ShapeDtypeStruct((4,), jnp.int32))

    def projected(x, scale, w, sizes):
        norm = RMSNorm(dtype=x.dtype, scale_after_cast=not hopper, scale_offset=hopper)
        norm = norm.bind({"params": {"scale": scale}})
        # Isolate the weight pullback from the checkpoint boundary in the other training case.
        prenorm = residual_normed if kind in ("direct", "weights") else _read_prenormed
        normalized = prenorm(norm, x)
        if kind == "experts":
            return gemm.gemm(normalized.reshape(rows, depth), w, sizes, out_dtype=x.dtype,
                             precision=jax.lax.Precision.DEFAULT, interpret_on_cpu=True)
        return Dense(width, use_bias=False, dtype=x.dtype).apply({"params": {"kernel": w}}, normalized)

    def trained(x, scale, w, sizes):
        if kind == "weights" or hopper:
            out, pull = jax.vjp(lambda x, scale, w: projected(x, scale, w, sizes), x, scale, w)
        else:
            out, pull = jax.vjp(lambda x, scale: projected(x, scale, w, sizes), x, scale)
        return out, *pull(out)

    with generation.chosen(rms_norm="rime", grouped_matmul="rime"):
        call = trained if kind in ("train", "weights", "hopper") else projected
        compiled = lowered_for(call, args, "sm90" if hopper or kind == "one tile" else "sm103").compile()
    launches = _launches(compiled, rows)
    x, y = (rows, depth), (rows, width)
    trains, weights = kind in ("train", "weights", "hopper"), kind in ("weights", "hopper")
    # The forward and each gradient the call takes are native, by their input pairs and results, whatever
    # the route, the gate or the tile.
    made = [({x, matrix}, y)]
    if trains:
        made.append(({y, matrix}, x))
    if weights:
        made.append(({x, y}, matrix))
    products = [[each for each in launches if pair <= set(each.inputs)
                 and any(shape[-2:] == output for shape in each.outputs)] for pair, output in made]
    assert all(products), (made, launches)
    # A product that takes the norm's depth scale takes its row statistic.
    fused = [each.stats for each in launches if {matrix, (depth,), x} <= set(each.inputs)]
    if fused:
        product, = fused
        assert product, launches
        if trains:
            assert any(product & each.stats for each in launches
                       if matrix not in each.inputs and x in each.inputs), launches
        if weights:
            assert any(product & each.stats for each in products[2]), launches
    else:
        assert kind != "one tile", launches
        # The cost model may choose a separate norm, whose first result each product of the rows then reads.
        norms = [(each.name, slot) for each in launches for slot in (0, None)
                 if {x, (depth,)} <= set(each.inputs) and each.outputs[0] == x and (rows,) not in each.inputs]
        for (pair, _), found in zip(made, products, strict=True):
            assert x not in pair or any(each.reads(norm, x) for each in found for norm in norms), launches
        if trains:
            # The norm's pullback takes the statistic its forward made.
            assert any({name for name, _ in each.stats} & {name for name, _ in norms} for each in launches
                       if {x, (depth,), (rows,)} <= set(each.inputs)), launches
    if hopper:
        from dew.nn.kernels import assembled

        # A kernel a launch, and one more for a weight gradient whose rows are split, which adds up the sums
        # its launch's second result holds.
        binaries = [b for b in assembled.binaries(compiled) if b.kind == "rime"]
        finishes = [b for b in binaries if b.kernel.startswith("rime_tgmm_finish_")]
        split = [each for each in products[2] if len(each.outputs) == 2]
        assert (len(binaries) - len(finishes), len(finishes)) == (len(launches), len(split)), binaries
        assert all(b.frame == 0 for b in binaries), binaries


def _decoder_step(model, batch, length):
    ids = jax.ShapeDtypeStruct((batch, length), jnp.int32)
    variables = nn.unbox(jax.eval_shape(model.init, jax.random.key(0), ids))
    logits = jax.eval_shape(model.apply, variables, ids)

    def step(variables, ids, cotangent):
        return with_gradients(lambda variables: model.apply(variables, ids))(variables, cotangent)

    return step, (variables, ids, logits), "sm90"


def test_a_gated_decoders_step_on_a_split_mesh_takes_every_norms_launch():
    """Decoder, embedding and site norms all launch on sharded rows."""
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.generation import Choice
    from dew.nn.sharding import placing

    model = _loaded("qwen4-exp-tiny").model.clone(dtype=jnp.bfloat16)
    step = _decoder_step(model, 2, 16)
    rows = PartitionSpec("data")
    with (nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)),
          generation.chosen(rms_norm="rime"), generation.routes() as taken):
        lowered_for(*step, Expected((("data", 2),), (None, rows, rows), frozenset()))
    norms = [(route.site, route.kernel) for route in taken if route.choice == Choice.RMS_NORM]
    assert norms and all(kernel == "rime" for _, kernel in norms), norms


@attending("reference")
@pytest.mark.parametrize("residual_in_fp32", [False, True], ids=["bf16 residual", "fp32 residual"])
def test_a_gated_sites_narrowed_read_is_as_exact_as_its_projections_own_calls(residual_in_fp32):
    """Compare the narrowed read with calling its projections separately in both residual dtypes."""
    from dew.nn.dense import pre_call_capture

    loaded = _loaded("qwen4-exp-tiny")
    model = loaded.model.clone(dtype=jnp.bfloat16, residual_in_fp32=residual_in_fp32)

    def captured(module, method) -> bool:
        return module.name == "input_mix_weight_up" and method == "__call__"

    def logits(model, *, capture: bool):
        def run(variables, ids):
            if not capture:
                return {"logits": model.apply(variables, ids)}
            return {"logits": model.apply(variables, ids, mutable=["intermediates"],
                                          capture_intermediates=captured)[0]}
        return jax.jit(run)

    def read_dtypes(capture: bool) -> set[str]:
        # The sites' reads kept by a filter deciding on a module's kind and method before its call
        # (`dense.pre_call_capture`), which leaves an up projection it keeps not to its own call alone.
        @pre_call_capture
        def kept(module, method) -> bool:
            site = isinstance(module, GatedResidual) and method == "__call__"
            return site or (capture and captured(module, method))

        def run(variables, ids):
            return model.apply(variables, ids, mutable=["intermediates"], capture_intermediates=kept)[1]

        reads = jax.tree.leaves(jax.eval_shape(run, *_drawn(loaded)(0)),
                                is_leaf=lambda leaf: isinstance(leaf, GatedRead))
        return {str(leaf.read.dtype) for leaf in reads if isinstance(leaf, GatedRead)}

    narrowed = read_dtypes(capture=False)
    assert narrowed == read_dtypes(capture=True) == {"float32" if residual_in_fp32 else "bfloat16"}, narrowed
    assert_as_exact(logits(model, capture=False), dew_path(logits(model, capture=True)), _drawn(loaded),
                    "a gated site's narrowed read", seeds=8,
                    truth_fn=logits(loaded.model.clone(dtype=jnp.float64), capture=False))


RELEASED_MTP = (
    "fc_embedding.weight", "fc_hidden.weight", "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
    *(f"hyper_connection_mixer.{name}.weight" for name in ("hc_norm", "input_mix_weight_down",
                                                          "input_mix_weight_up")),
    *(f"layers.0.{site}_hyper_connection.{name}.weight" for site in ("attn", "mlp")
      for name in ("block_inject_weight", "hc_norm", "input_mix_weight_down", "input_mix_weight_up")),
    "layers.0.mlp.experts.down_proj", "layers.0.mlp.experts.gate_up_proj", "layers.0.mlp.gate.weight",
    *(f"layers.0.mlp.shared_expert.{name}.weight" for name in ("down_proj", "gate_proj", "up_proj")),
    "layers.0.mlp.shared_expert_gate.weight",
    *(f"layers.0.self_attn.{name}.weight" for name in (
        "indexer.index_qk_proj", "indexer.k_layernorm", "indexer.q_layernorm", "k_norm", "k_proj", "o_proj",
        "q_norm", "q_proj", "v_proj")))
"""The release's prediction layer's tensors below `mtp.`, all 31 (Qwen/Qwen3.8-Flash-Next's
`model.safetensors.index.json`)."""


@pytest.mark.parametrize(("trunk", "kind"), [(None, "full_attention"), (None, "linear_attention"),
                                             ("linear_attention", "full_attention")],
                         ids=["the release's", "a delta net depth", "a full attention depth over delta nets"])
def test_a_qwen4_exp_prediction_layer_saves_as_the_release_holds_it_and_reads_back(tmp_path, trunk, kind):
    """Qwen4-Exp's prediction layer, drawn beside the fixture's trunk (one depth over its streams, its gated
    head and grouped hidden norm, no final norm: `MTPBlock`), saved in the family's layout holds the
    release's prediction tensors (`RELEASED_MTP`) and nothing else below `mtp.`, and read back is the same
    decoder, every weight its own exactly, its depth drafting a speculative decode that emits the greedy walk
    (row 17290: the release's prediction layer was left unread); a depth of the delta net's kind
    (`mtp_layer_type`) reads back as its own (its review: the depth's `layer_types` were left unwritten), a
    full attention depth over a trunk of delta nets alone reads back as its own (its next review: it was left
    unstated, which over delta nets alone builds their kind), and a load keeping no depth reads the release
    as the trunk alone (`prediction_depths=0`: the nested count was left at one)."""
    from safetensors import safe_open

    from dew.sampling import Sample, Sampling, Speculative, generate

    loaded = _loaded("qwen4-exp-tiny")
    # The fixture's hybrid trunk, its weights the release's, or a trunk of one kind, drawn whole.
    layers = loaded.model.layer_types if trunk is None else (trunk,) * loaded.model.num_layers
    model = loaded.model.clone(num_nextn_predict_layers=1, layer_types=layers,
                               mtp_hyper_connections=loaded.model.hyper_connections,
                               mtp_layer_type=None if (trunk, kind) == (None, "full_attention") else kind)
    ids = jnp.asarray(np.random.default_rng(17290).integers(0, model.vocab_size, (2, 12)), jnp.int32)
    drawn = nn.unbox(jax.jit(model.init)(jax.random.key(0), ids))
    held_weights = loaded.variables if trunk is None else {}
    variables = {**drawn, **held_weights, "params": {**drawn["params"], **held_weights.get("params", {})}}
    PretrainedDecoder.from_model(model, variables).save(tmp_path / "saved")
    held = set()
    for shard in (tmp_path / "saved").glob("*.safetensors"):
        with safe_open(shard, "np") as tensors:
            names = list(tensors.keys())
            held.update(name.removeprefix("mtp.") for name in names if name.startswith("mtp."))
    back = Pretrained.load(tmp_path / "saved", dtype="float32")
    assert_restores(model, variables, back)
    if (trunk, kind) == (None, "full_attention"):
        assert sorted(held) == sorted(RELEASED_MTP)
        alone = Pretrained.load(tmp_path / "saved", dtype="float32", prediction_depths=0).model
        assert alone == model.clone(num_nextn_predict_layers=0, mtp_hyper_connections=None)

    # Its depth drafts a speculative decode, which at zero temperature emits the greedy walk.
    walked, speculated = (generate(back.model, back.variables, ids, 6, key=jax.random.key(0),
                                   sampling=Sampling(temperature=0, strategy=strategy))
                          for strategy in (Sample(), Speculative(block=3)))
    np.testing.assert_array_equal(np.asarray(speculated.tokens), np.asarray(walked.tokens))


def test_a_looped_qwen4_exp_model_exports_its_reads_and_router_deltas_and_reads_back(tmp_path):
    """A looped Qwen4-Exp model (`ResidualReads(TimeReads)` and per-pass router deltas) serves its reads'
    leaves, its routers' deltas and its delta nets' state scalars at fp32 among bf16 weights (`_served`, as a
    checkpoint stored at bf16 holds them), saves its loop as `loopres_config` with its `model.loop_*` leaves
    and each router's `layers.*.mlp.gate.pass_delta`, `[knots, experts, hidden]` as vLLM's gate holds it, and
    reads back as the same model, its logits bit for bit at two passes and at four."""
    import json

    from safetensors import safe_open

    from dew.inference.rollouts import _published, _served
    from dew.nn.pass_rules import ResidualReads, TimeReads

    loaded = _loaded("qwen4-exp-tiny")
    rule = ResidualReads(block_size=1, read_at=TimeReads(knots=2, anchor_shift=True), previous_weight=0.0,
                         adapter_rank=4, memory_lanes=1, identity_keys=True, core_read=True)
    loop = Loop(steps=4, layers=(1, 3), step_norm=False, sampler="exp", router_deltas=True, rule=rule)
    model = loaded.model.clone(loop=loop)
    ids = jnp.asarray(np.random.default_rng(17291).integers(0, model.vocab_size, (2, 10)), jnp.int32)
    drawn = nn.unbox(jax.jit(model.init)(jax.random.key(1), ids))
    rng = np.random.default_rng(17292)

    def moved(path, leaf):
        keys = tuple(str(getattr(key, "key", key)) for key in path)
        if (len(keys) > 1 and keys[1].startswith("loop_")) or keys[-1] in ("pass_delta", "A_log", "dt_bias"):
            return jnp.asarray(rng.normal(0.0, 0.05, leaf.shape), leaf.dtype)
        return leaf

    variables = jax.tree_util.tree_map_with_path(moved, drawn)
    served = _served(variables, jnp.bfloat16)
    held = {"loop": 0, "delta": 0, "kernel": 0}
    for path, leaf in jax.tree_util.tree_leaves_with_path(served["params"]):
        keys = tuple(str(getattr(key, "key", key)) for key in path)
        if keys[0].startswith("loop_"):
            assert leaf.dtype == jnp.float32, keys
            held["loop"] += 1
        elif keys[-1] == "pass_delta":
            assert leaf.dtype == jnp.float32, keys
            held["delta"] += 1
        elif keys[-1] == "kernel":
            assert leaf.dtype == jnp.bfloat16, keys
            held["kernel"] += 1
    assert held["loop"] > 0 and held["delta"] == 2 and held["kernel"] > 0, held

    saved = tmp_path / "looped_qwen4"
    release = PretrainedDecoder.from_model(model, variables)
    release.save(saved)
    pushed = _published(release, variables, jnp.dtype("bfloat16")).export()
    expected = release.export(served)
    recurrent = [name for name in expected if name.endswith((".A_log", ".dt_bias"))]
    assert recurrent
    for name in recurrent:
        actual = np.asarray(pushed[name])
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, np.asarray(expected[name]), err_msg=name)
    config = json.loads((saved / "config.json").read_text(encoding="utf-8"))["loopres_config"]
    assert (config["loop_start"], config["loop_end"], config["router_deltas"], config["sampler"]) == (
        1, 3, True, "exp")
    names, deltas = set(), {}
    for shard in saved.glob("*.safetensors"):
        with safe_open(shard, "np") as tensors:
            held = list(tensors.keys())
            names.update(held)
            deltas.update({name: tensors.get_tensor(name).shape for name in held
                           if name.endswith(".mlp.gate.pass_delta")})
    assert any(name.startswith("model.loop_") for name in names), sorted(names)
    assert deltas == {f"model.layers.{layer}.mlp.gate.pass_delta": (2, 4, 64) for layer in (1, 2)}, deltas

    from dew.interop import loop_release

    original = dict(jax.tree_util.tree_leaves_with_path(variables["params"]))
    with jax.transfer_guard_host_to_device("disallow_explicit"):
        for weights in (False, True):
            narrow = Pretrained.load(saved, param_dtype="bfloat16", weights=weights, on_host=True)
            restored = dict(jax.tree_util.tree_leaves_with_path(narrow.variables["params"]))
            for path, leaf in original.items():
                if loop_release.own(tuple(str(getattr(key, "key", key)) for key in path)):
                    assert restored[path].dtype == np.float32
                    if weights:
                        np.testing.assert_array_equal(restored[path], leaf, err_msg=str(path))

    back = Pretrained.load(saved, dtype="float32")
    assert back.model == model
    for passes in (2, 4):
        np.testing.assert_array_equal(np.asarray(back.model.apply(back.variables, ids, loop_passes=passes)),
                                      np.asarray(model.apply(variables, ids, loop_passes=passes)))
