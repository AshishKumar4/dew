"""mHC's streams over a range of layers (`HyperConnections.hc_layers`), composed with what reads them.

A range is entered at its first layer as the stack enters its streams (`enter_streams`) and left at its
last by the head the stack's end would collapse them by (`leave_streams`), or, where the stack ends in
the range and no loop runs it again, by the stack's own collapse (`HyperConnections.ends_stack`). So a
range spanning the stack computes what streams over the whole stack do, whatever reads them: engram
layers, DSpark's targets, V4's prediction depths, a learned head and Single-Pass mHC. Each released
fixture's whole-stack decoder is the reference arm, check 1 against it in float64.
"""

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
from reference_error import assert_as_exact, dew_path, with_gradients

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


@pytest.mark.parametrize("one_stream", [False, True], ids=["fixture", "one stream"])
def test_a_gated_decoders_sites_each_read_their_normed_streams_in_one_product(one_stream):
    """Down and injection projections read the normalized streams in one product, even for one stream."""
    from dew.nn import programs

    loaded = _loaded("qwen4-exp-tiny")
    model = loaded.model.clone(dtype=jnp.bfloat16)
    ids = np.random.default_rng(16709).integers(0, model.vocab_size, (2, 16)).astype(np.int32)
    variables = loaded.variables
    if one_stream:
        model = model.clone(hyper_connections=dataclasses.replace(model.hyper_connections, hc_mult=1))
        variables = jax.eval_shape(model.init, jax.random.key(0), ids)
    streams = model.hyper_connections.hc_mult
    with generation.chosen(layer_scan="plain"):
        closed = jax.make_jaxpr(lambda variables: model.apply(variables, ids))(variables)

    products = []
    for equation in programs.equations(closed.jaxpr):
        if equation.primitive is jax.lax.dot_general_p:
            (axes, _), _ = equation.params["dimension_numbers"]
            shape = programs.shape_of(equation.invars[0])
            if math.prod(shape[i] for i in axes) == streams * model.emb_features:
                products.append(programs.shape_of(equation.outvars[0]))
    rank = model.hyper_connections.hc_lowrank
    assert rank is not None
    joined = [written for written in products if written[-1:] == (rank + streams,)]
    alone = [written for written in products if written[-1:] == (streams,)]
    # One stream's inject is one column, as other products of one column are (a shared expert's gate): its
    # join is read in their place.
    assert joined and (streams == 1 or not alone), (joined, alone)
    if not one_stream:
        # Capturing the individual injection projection must still observe every site.
        _, state = model.apply(variables, ids, mutable=["intermediates"], capture_intermediates=(
            lambda module, method: module.name == "block_inject_weight" and method == "__call__"))
        sites = [path for path in variables["params"]["layers_0"] if path.endswith("_hc")]
        assert len(jax.tree.leaves(state["intermediates"])) == model.num_layers * len(sites) > 0


def test_a_gated_sites_norm_and_narrowed_read_launch_on_each_shards_rows():
    """Split and whole gated reads use the same norm and projection launches in both directions."""
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.sharding import placing

    model = _loaded("qwen4-exp-tiny").model
    hc, width = model.hyper_connections.hc_mult, model.emb_features
    site = GatedResidual(model.hyper_connections, width, dtype=jnp.bfloat16)
    streams = jax.ShapeDtypeStruct((2, 8, hc, width), jnp.bfloat16)
    variables = nn.unbox(jax.eval_shape(site.init, jax.random.key(0), streams))

    def read(variables, streams):
        gated = site.apply(variables, streams)
        assert isinstance(gated, GatedRead)
        return gated.read

    specs = (variables, streams, jax.ShapeDtypeStruct((2, 8, width), jnp.bfloat16))
    rows = PartitionSpec("data")

    def launches(placed: Expected | None) -> list[str]:
        with (nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1)),
              generation.chosen(rms_norm="rime")):
            calls = kernel_calls(lowered_for(with_gradients(read), specs, "sm90", placed), unrun=True)
        return sorted(call.name for call in calls)

    whole = launches(None)
    assert {"row_norm_fwd", "row_norm_bwd", "gemm"} <= set(whole), whole
    assert launches(Expected((("data", 2),), (None, rows, rows), frozenset())) == whole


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


def test_an_mhc_sites_read_and_its_norm_run_as_one_launch_over_the_streams():
    from kernel_compile import lowered_for

    from dew.nn.backbones.causal_transformer import CausalTransformer

    streams, batch, length = 4, 2, 8
    model = CausalTransformer(vocab_size=32, emb_features=64, num_layers=1, num_heads=2, head_dim=32,
                              mlp_features=128, max_seq_len=length, dtype="bfloat16",
                              hyper_connections=HyperConnections(hc_mult=streams))
    calls = kernel_calls(lowered_for(*_decoder_step(model, batch, length)), unrun=True)
    mhc_calls = [call for call in calls if (batch * length, streams) in call.operands]
    assert {call.name for call in mhc_calls} == {"mhc_collapsed_norm", "mhc_stream_mix"}, sorted(
        call.name for call in calls)
    collapsing = [call for call in mhc_calls if call.name == "mhc_collapsed_norm"]
    directions = {any(shape[-1] == streams * model.emb_features for shape, _ in call.signature[1])
                  for call in collapsing}
    assert directions == {False, True}, collapsing


@pytest.mark.parametrize("groups", [1, 2])
def test_a_collapsed_norm_reads_streams_of_any_leading_rank(groups):
    """Flattening the leading row axes preserves both the collapsed read and its grouped norm."""
    from dew.nn.norms import RMSNorm

    norm = RMSNorm(implementation="xla", groups=groups)
    rng = np.random.default_rng(16916)
    streams = jnp.asarray(rng.normal(size=(2, 3, 4, 8)), jnp.float32)
    pre = jnp.asarray(rng.normal(size=(2, 3, 4)), jnp.float32)
    variables = norm.init(jax.random.key(0), streams[..., 0, :])
    whole = norm.apply(variables, streams, pre, method=RMSNorm.collapsed)
    flat = norm.apply(variables, streams.reshape(6, 4, 8), pre.reshape(6, 4), method=RMSNorm.collapsed)
    for held, flattened in zip(whole, flat, strict=True):
        np.testing.assert_array_equal(np.asarray(held).reshape(6, 8), np.asarray(flattened))


def test_an_unweighted_norm_differentiates_forward_through_the_chosen_kernel():
    """The unweighted RMS JVP runs one fused forward and its tangent in XLA."""
    from kernel_compile import lowered_for

    from dew.nn.norms import unweighted_rmsnorm
    from dew.nn.sharding import RESIDUAL

    rows = jax.ShapeDtypeStruct((2, 8, 4 * 64), jnp.float32)

    def tangent(rows, direction):
        return jax.jvp(lambda rows: unweighted_rmsnorm(rows, 1e-6, axes=RESIDUAL), (rows,), (direction,))

    specs = (rows, rows)
    with generation.chosen(rms_norm="rime"):
        names = [call.name for call in kernel_calls(lowered_for(tangent, specs, "sm90"), unrun=True)]
    assert "row_norm_fwd" in names, names


@pytest.mark.parametrize("target", ["sm90", "sm103"])
def test_a_sites_mixes_write_no_fp32_copy_of_its_streams_rows(target):
    """A site's mixes of its bf16 streams and their reverse, compiled for an H100 and a B300 at JAX's default
    precision, a run's, hold no fp32 buffer the size of the streams: their cotangent is formed and rounded in
    one launch, its norm's share in the launch's epilogue (`hyper_connections.stream_mixes`). The lane's
    'highest' asks IEEE fp32 products, which no tensor core multiplies and XLA's route forms whole."""
    from cold_compiles import uncached
    from kernel_compile import lowered_for

    from dew.nn.hyper_connections import stream_mixes
    from dew.training.live_buffers import assignment_of

    batch, length, hc, width = 2, 64, 4, 256
    streams = jax.ShapeDtypeStruct((batch, length, hc, width), jnp.bfloat16)
    fn = jax.ShapeDtypeStruct((24, hc * width), jnp.float32)
    cotangent = jax.ShapeDtypeStruct((batch, length, 24), jnp.float32)

    def step(streams, fn, cotangent):
        mixes, pull = jax.vjp(lambda streams, fn: stream_mixes(streams, fn, 1e-6), streams, fn)
        return mixes, pull(cotangent)

    with uncached(), jax.default_matmul_precision("default"):
        compiled = lowered_for(step, (streams, fn, cotangent), target).compile()
    intervals = assignment_of(compiled).intervals()
    assert intervals is not None
    rows = batch * length * hc * width
    wide = [(interval.instruction, interval.shape) for interval in intervals
            if interval.dtype == "f32" and math.prod(interval.shape) == rows]
    assert wide == []


@pytest.mark.mesh(devices=2)
def test_a_sites_mixes_of_streams_split_along_their_features_are_each_tokens_whole_mixes():
    """A site's mixes (`stream_mixes`) of bf16 streams whose features an Explicit tensor axis of two splits
    (`P(None, None, None, 'tensor')`, a tensor-sharded residual's) are placed on the streams' token axes
    alone, each token's mixes whole: never on the split of the features their product contracts, which a
    head of four mixes could not tile over eight devices."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.hyper_connections import stream_mixes

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    streams = jax.device_put(jnp.ones((2, 3, 4, 16), jnp.bfloat16),
                             NamedSharding(mesh, PartitionSpec(None, None, None, "tensor")))
    fn = jax.device_put(jnp.ones((24, 64), jnp.float32), NamedSharding(mesh, PartitionSpec()))
    mixes = jax.jit(lambda streams, fn: stream_mixes(streams, fn, 1e-6))(streams, fn)
    assert all(entry is None for entry in jax.typeof(mixes).sharding.spec), jax.typeof(mixes).sharding


def test_a_bf16_decoders_gated_head_reads_in_bf16_as_its_layers_sites_do():
    """With fp32 master weights the head still reads bf16 streams in both whole and looped decoders."""
    loaded = Pretrained.load(FIXTURES / "qwen4-exp-tiny", dtype="bfloat16")
    whole = loaded.model.clone(dspark=None)
    looped = _spanning(whole).clone(loop=Loop(1, step_norm=False))

    def master(leaf):
        # Each float weight held in fp32, as a run's masters are, the decoder computing in bf16 over them.
        held = jnp.asarray(leaf)
        return held.astype(jnp.float32) if jnp.issubdtype(held.dtype, jnp.floating) else held

    masters = jax.tree.map(master, loaded.variables)
    ids = np.zeros((2, 16), np.int32)
    def read_dtypes(model, variables) -> dict[str, set]:
        # The dtype each gated site's read takes, the head's apart from the layers'.
        sites: dict[str, set] = {"head": set(), "layers": set()}

        def read(next_fun, args, kwargs, context):
            out = next_fun(*args, **kwargs)
            if isinstance(context.module, GatedResidual) and context.method_name == "__call__":
                sites["head" if context.module.name == "hc_head" else "layers"].add(str(out[0].dtype))
            return out

        with nn.intercept_methods(read):
            jax.eval_shape(model.apply, variables, ids)
        return sites

    for model, variables in ((whole, masters), (looped, _head_moved(whole, masters))):
        assert read_dtypes(model, variables) == {"head": {"bfloat16"}, "layers": {"bfloat16"}}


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


@pytest.mark.parametrize(("kind", "indexer"), [("sliding_attention", {}),
                                              ("full_attention", {"indexer_kv_heads": 2})],
                         ids=["a kind no layer of the family is",
                              "a full attention depth of two indexer heads"])
def test_a_qwen4_exp_release_refuses_a_prediction_layer_its_layers_could_not_be(kind, indexer):
    """A Qwen4-Exp release config over delta nets alone whose prediction layer (`mtp.layer_types`) is of a
    kind no layer of the family is, or of full attention, whose QSA indexer the release states with two key
    heads, is refused as such a layer is (`translate_config`; row 17290's review: the family checked its
    layers' kinds and its indexer against the trunk's layers alone, and the depth fell back to the default
    mixer, or kept an indexer its QSA depth does not run)."""
    import json

    from dew.interop.hf_decoders import translate_config

    config = json.loads((FIXTURES / "qwen4-exp-tiny" / "config.json").read_text())
    config |= {"layer_types": ["linear_attention"] * len(config["layer_types"]), "mtp_num_hidden_layers": 1,
               "mtp": {"hybrid": True, "layer_types": [kind], "mtp_use_hidden_state_from_layer": None,
                       "num_hidden_layers": 1}, **indexer}
    with pytest.raises(ValueError):
        translate_config(config)


@pytest.mark.parametrize(("trunk", "kind"), [("qwen_sparse_attention", "linear_attention"),
                                             ("linear_attention", "full_attention")],
                         ids=["a delta net depth over full attention",
                              "a full attention depth over delta nets"])
def test_a_qwen4_exp_release_of_one_layer_kind_reads_its_prediction_layer_of_the_other(trunk, kind):
    """A Qwen4-Exp release config whose layers are of one kind and whose prediction layer is of the other
    (`mtp.layer_types`) reads its depth as that kind, its mixer the kind's as the release states it
    (`translate_config`): a delta net's beside full attention alone, a full attention's beside delta nets
    alone (row 17290's review: the depth's kind was read after the kinds' mixers, which read no field of a
    kind no layer held, and a full attention depth was left unstated, which over delta nets alone builds
    their kind)."""
    import json

    from dew.interop.hf_decoders import translate_config

    config = json.loads((FIXTURES / "qwen4-exp-tiny" / "config.json").read_text())
    config |= {"layer_types": [trunk] * len(config["layer_types"]), "mtp_num_hidden_layers": 1,
               "mtp": {"hybrid": True, "layer_types": [kind], "mtp_use_hidden_state_from_layer": None,
                       "num_hidden_layers": 1}}
    fields = translate_config(config)
    assert fields["mtp_layer_type"] == kind
    mixer = {"linear_attention": "gated_delta_net", "full_attention": "qsa_attention"}[kind]
    assert fields["kinds"][kind]["mixer"]["class"] == mixer


def test_a_qwen4_exp_trunk_of_no_prediction_layer_saves_whatever_its_depths_norm_states(tmp_path):
    """A Qwen4-Exp trunk of no prediction layer saves and loads back whichever value its depth's final-norm
    field holds: on, as a trunk saved before the field existed holds it, or off, as the release states it.
    With no depth that field computes nothing, so an export reading it back off refuses no trunk."""
    loaded = _loaded("qwen4-exp-tiny")
    assert loaded.model.num_nextn_predict_layers == 0
    for normed in (True, False):
        PretrainedDecoder.from_model(loaded.model.clone(mtp_final_norm=normed), loaded.variables).save(
            tmp_path / str(normed))
        back = Pretrained.load(tmp_path / str(normed), dtype="float32")
        assert back.model == loaded.model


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
