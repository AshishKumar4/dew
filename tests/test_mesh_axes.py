"""Sequence, tensor and stage mesh axes: placement, batches, and loss equality.

The mesh carries six axes; parameters distinguish fsdp, expert and tensor,
the batch's sequence dimension rides sequence, which holds the state with
fsdp, and the layer stack's pipeline stages ride stage. Widths stay on fsdp unless a run's rules
redirect them onto tensor, so the default mesh places as the three-axis one
did. A fit on each of the sim-mesh topologies trains the same losses:
sharding moves values, never changes them.
"""


import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from model_support import TINY_DECODER
from token_support import repeated_token_batch

from dew.distributed.batches import shard_batch
from dew.mesh import TENSOR_AXIS
from dew.nn.sharding import Link
from dew.objectives.lm import LMObjective
from dew.registry import models
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

# Needs the eight simulated CPU devices conftest configures; the GPU lane skips it.
pytestmark = pytest.mark.mesh

VOCAB = 64
# Training batches carry seq_len + 1 columns for the one-token shift, so the
# 17 columns of a 16-token model never split over a sequence axis of two: the
# batch stays whole over it, and the attention claims the axis for the
# model's 16 tokens itself (tests/test_sequence_parallel.py). The striped
# order needs a length that is a multiple of twice the shard count.
SEQ_LEN = 16
BATCH = 8
TINY_SHARD = 256


def tiny(**overrides):
    return models.build("causal_transformer", **{"vocab_size": VOCAB, **TINY_DECODER, "num_kv_heads": 2,
                                                 **overrides})


def test_fsdp_beside_tensor_computes_each_matmul_of_the_step_once():
    """Two fsdp shards beside two tensor shards split every matmul of the
    step, so their devices together compute one device's FLOPs, the same count. With the
    mlp's and o_proj's widths split over fsdp and tensor at once, the
    residual width left whole, GSPMD gathered a block's activations over
    fsdp and repeated those products on both devices of each pair: 1.21
    times one device's matmul FLOPs on layout_parity's dense decoder."""
    def flops(mesh: MeshSpec, devices) -> float:
        return step_flops(tiny(), mesh, devices, layout=Layout(min_shard=TINY_SHARD))

    one = flops(MeshSpec(), jax.devices()[:1])
    assert flops(MeshSpec(fsdp=2, tensor=2), jax.devices()[:4]) == one


def step_flops(model, mesh: MeshSpec, devices, *, layout: Layout, links=None) -> float:
    """The compiled training step's matmul FLOPs over all `devices` of `mesh`, `model` trained as a
    language model under `layout` (and `links`, where given)."""
    from dew.telemetry.instrumentation import compiled_flops

    trainer = Trainer(LMObjective(model, SEQ_LEN), optax.adam(1e-3), key=jax.random.key(0), mesh=mesh,
                      advanced=TrainerAdvanced(layout=layout, links=links), checkpoints=None, tracker=None)
    trainer.device_mesh = mesh.build(devices)
    state, _, _ = trainer.place()
    trainer.compile(state, shard_batch(trainer.device_mesh, next(token_batches())))
    assert trainer.executable is not None
    counted = compiled_flops(trainer.executable)
    assert counted is not None
    return counted * len(devices)


def test_tensor_parallelism_computes_latent_attentions_down_projections_once():
    """Multi-head latent attention compresses the residual into a query
    latent and a key-value latent before the head-split up-projections. The
    tensor axis splits the heads, not those latents, so every tensor shard
    computed both down-projections over every token: at DeepSeek-V3's shape
    (hidden 7168, latents 1536 and 512 + 64, 4096 tokens) 13.3% more work a
    device than an even split under tensor=8, 5.7% under tensor=4. Four
    tensor shards compute one device's matmul FLOPs. (The latents' kernels
    ride fsdp, so with no fsdp axis they stay whole on every device: a sixth
    of this toy's weights, a thousandth of V3's.)"""
    model = models.build(
        "causal_transformer", vocab_size=VOCAB, emb_features=64, num_layers=1, num_heads=4,
        mlp_features=64, max_seq_len=SEQ_LEN,
        mixer={"class": "mla", "fields": {"q_lora_rank": 48, "kv_lora_rank": 32, "qk_nope_head_dim": 16,
               "qk_rope_head_dim": 8, "v_head_dim": 16}})

    def flops(mesh: MeshSpec, devices) -> float:
        # A CPU's peak is not in the table, so the run states a link fast enough to spread over.
        return step_flops(model, mesh, devices, layout=Layout(min_shard=TINY_SHARD, tolerance=1.0),
                          links={TENSOR_AXIS: Link(1e15, 1e12)})

    one = flops(MeshSpec(), jax.devices()[:1])
    assert flops(MeshSpec(tensor=4), jax.devices()[:4]) == one


def token_batches():
    return repeated_token_batch(VOCAB, BATCH, SEQ_LEN + 1)


@pytest.mark.parametrize(("axes", "experts", "split"), [
    ({"fsdp": 8}, 8, ("fsdp", None, None)), ({"fsdp": 8}, 4, (None, "fsdp", None)),
    ({"expert": 2, "fsdp": 4}, 8, (("expert", "fsdp"), None, None)),
    ({"expert": 2, "fsdp": 4}, 4, ("expert", "fsdp", None))],
    ids=["fsdp", "fsdp-undivided", "expert-fsdp", "expert-fsdp-undivided"])
def test_an_expert_bank_splits_its_experts_over_fsdp_where_no_expert_axis_does(axes, experts, split):
    """A mixture's expert bank (`[experts, embed, mlp]`) is split over its experts: by the expert axis and
    fsdp together where they divide them, else by either, each device holding its experts whole (Muon then
    iterates each where it lies, and a gather over fsdp gathers the leading dimension), and over its width
    where fsdp does not divide the experts (`DEFAULT_RULES`)."""
    from dew.mesh import logical_spec

    mesh = jax.sharding.AbstractMesh(tuple(axes.values()), tuple(axes))
    spec = logical_spec(("exp", "embed", "mlp"), (experts, 64, 128), mesh=mesh)
    assert tuple(spec) + (None,) * (3 - len(spec)) == split, spec


@pytest.mark.mesh(devices=4)
def test_a_per_shard_maps_side_operand_given_whole_takes_its_cotangent_whole_on_a_mixed_mesh():
    """On a mesh of an Auto axis beside an Explicit one, a per-shard map (`sharding.on_shards`) splitting a
    side operand's rows over the Explicit axis though it is given whole places it so first (`manual_map`),
    and its cotangent leaves the map whole, as its type is: d(sum(x * side))/d(side) is `x` (a collapsed
    norm's gradient over its tensor axis refused a cotangent split against its operand's replicated type)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.nn.sharding import on_shards

    mesh = jax.make_mesh((2, 2), ("data", TENSOR_AXIS), axis_types=(AxisType.Auto, AxisType.Explicit),
                         devices=jax.devices()[:4])
    spec = P(None, TENSOR_AXIS)
    x = jnp.arange(32, dtype=jnp.float32).reshape(2, 4, 4) / 7
    side = jnp.linspace(-1, 1, 32, dtype=jnp.float32).reshape(2, 4, 4)

    def loss(x, side):
        return jnp.sum(on_shards(lambda x, side: x * side, spec, (x, side)))

    with jax.set_mesh(mesh):
        x = jax.device_put(x, NamedSharding(mesh, spec))
        side = jax.device_put(side, NamedSharding(mesh, P()))
        d_x, d_side = jax.jit(jax.grad(loss, argnums=(0, 1)))(x, side)
    assert all(entry is None for entry in jax.typeof(d_side).sharding.spec), jax.typeof(d_side)
    np.testing.assert_array_equal(np.asarray(d_side), np.asarray(x))
    np.testing.assert_array_equal(np.asarray(d_x), np.asarray(side))


@pytest.mark.mesh(devices=8)
def test_a_map_over_the_expert_axis_keeps_a_banks_tensor_split_it_leaves_alone():
    """On a mesh of an Auto data axis beside Explicit expert and tensor ones, the operands a map holding the
    data and expert axes manual takes under its spec `P(expert)` (`sharding.placed_for_map`, an expert
    dispatch's): a bank at `P(expert, None, tensor)` keeps its tensor split, which the map leaves alone, and
    a whole one takes the map's expert split alone, each holding its values (row 17176's review: the spec's
    partitions replaced the bank's whole placement, gathering it across tensor before every dispatch)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.mesh import DATA_AXIS, EXPERT_AXIS
    from dew.nn.sharding import placed_for_map

    mesh = jax.make_mesh((2, 2, 2), (DATA_AXIS, EXPERT_AXIS, TENSOR_AXIS),
                         axis_types=(AxisType.Auto, AxisType.Explicit, AxisType.Explicit),
                         devices=jax.devices()[:8])
    bank = jnp.arange(4 * 8 * 8, dtype=jnp.float32).reshape(4, 8, 8)
    with jax.set_mesh(mesh):
        split = jax.device_put(bank, NamedSharding(mesh, P(EXPERT_AXIS, None, TENSOR_AXIS)))
        whole = jax.device_put(bank, NamedSharding(mesh, P()))
        placed = jax.jit(lambda split, whole: placed_for_map(
            (P(EXPERT_AXIS), P(EXPERT_AXIS)), (split, whole), {DATA_AXIS, EXPERT_AXIS}))(split, whole)
    assert placed[0].sharding.shard_shape(bank.shape) == (2, 8, 4), placed[0].sharding
    assert placed[1].sharding.shard_shape(bank.shape) == (2, 8, 8), placed[1].sharding
    for each in placed:
        np.testing.assert_array_equal(np.asarray(each), np.asarray(bank))


@pytest.mark.mesh(devices=4)
def test_a_combined_expert_dispatch_on_a_mixed_mesh_takes_its_initial_terms_cotangent_whole():
    """On a mesh of an Auto data axis beside an Explicit expert one, a combined expert dispatch over the
    tokens where they lie (`moe.expert_dispatch`, `dispatch="global"`), its tokens split over both axes and
    its sums' initial term given whole, places every operand as its map takes it (`sharding.placed_for_map`,
    as `manual_map` does): the initial term's cotangent leaves whole, as its type is, and every gradient is
    the dispatch's off the mesh, bit for bit, its values small integers and halves whose every product and
    sum float32 holds exactly (its map took the whole term against the tokens' split spec, placing only on a
    mesh whose every manual axis is Explicit, and returned a cotangent split against its type)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.mesh import DATA_AXIS, EXPERT_AXIS
    from dew.nn.moe import expert_dispatch

    rng = np.random.default_rng(17176)
    x = jnp.asarray(rng.integers(-3, 4, (8, 16)), jnp.float32)
    scale = jnp.asarray(rng.integers(-2, 3, (4, 16)), jnp.float32)
    weights = jnp.asarray(rng.choice([0.25, 0.5, 1.0], (8, 2)), jnp.float32)
    initial = jnp.asarray(rng.integers(-3, 4, (8, 16)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-2, 3, (8, 16)), jnp.float32)
    ids = jnp.asarray(np.stack([rng.permutation(4)[:2] for _ in range(8)]), jnp.int32)

    def project(rows, sizes, experts, scale):
        return rows * scale[experts], ()

    def loss(x, scale, weights, initial, ids):
        out, _ = expert_dispatch(project, x, ids, scale, (("exp", "embed"),), num_experts=4,
                                 dispatch="global", output_dtype=x.dtype, input_weights=weights,
                                 combined=True, initial=initial)
        return jnp.sum(out * cotangent)

    step = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))
    want = step(x, scale, weights, initial, ids)
    mesh = jax.make_mesh((2, 2), (DATA_AXIS, EXPERT_AXIS), axis_types=(AxisType.Auto, AxisType.Explicit),
                         devices=jax.devices()[:4])
    rows = NamedSharding(mesh, P((DATA_AXIS, EXPERT_AXIS)))
    with jax.set_mesh(mesh):
        given = (jax.device_put(x, rows), jax.device_put(scale, NamedSharding(mesh, P(EXPERT_AXIS))),
                 jax.device_put(weights, rows), jax.device_put(initial, NamedSharding(mesh, P())),
                 jax.device_put(ids, rows))
        got = step(*given)
    assert all(entry is None for entry in jax.typeof(got[3]).sharding.spec), jax.typeof(got[3])
    for name, one, other in zip(("x", "scale", "weights", "initial"), got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(one), np.asarray(other), err_msg=name)


def test_a_module_rimes_plugin_compiles_states_the_links_the_run_measured_along_its_mesh_axes(monkeypatch):
    """A retained lowering can compile for different links. Read what JAX actually hands the compiler,
    past both its module cache and Dew's executable cache. The CPU stands in for the plugin."""
    import contextlib

    from jax._src import compiler
    from jax.extend.mlir import ir
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels import compiling, options
    from dew.nn.sharding import measured_links

    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("fsdp", TENSOR_AXIS))
    rows = jax.ShapeDtypeStruct((8, 8), jnp.float32, sharding=NamedSharding(mesh, PartitionSpec("fsdp")))
    values = jax.device_put(np.ones(rows.shape, rows.dtype), rows.sharding)
    meshed = jax.jit(lambda each: each * 2).lower(rows)
    alone = jax.jit(lambda each: each * 2).lower(jax.ShapeDtypeStruct((8,), jnp.float32))
    links = {TENSOR_AXIS: Link(9e11, 1e12), "fsdp": Link(None, 1e12), "expert": Link(4e11, 1e12)}
    compile_program = compiler.compile_or_get_cached
    seen = {}

    def read(backend, computation, *args, **kwargs):
        attributes = computation.operation.attributes
        rates = ir.DictAttr(attributes[compiling.RIME_LINKS]) if compiling.RIME_LINKS in attributes else ()
        executable = compile_program(backend, computation, *args, **kwargs)
        seen[executable] = {entry.name: ir.FloatAttr(entry.attr).value for entry in rates}
        return executable

    def build(program, measured, expected):
        with measured_links(measured):
            digest = options.program_digest(program)
            executable = compiling.xla_compiled(program, None)
        assert seen[executable.runtime_executable()] == expected
        return digest, executable

    monkeypatch.setattr(compiler, "compile_or_get_cached", read)
    with compiling.compiled_once():
        build(meshed, links, {})
        monkeypatch.setattr(jax.Device, "platform", "rime_cuda")
        original = build(meshed, {}, {})
        build(alone, links, {})
        tensor = build(meshed, links, {TENSOR_AXIS: 9e11})
        fsdp = build(meshed, {"fsdp": Link(2e11, 1e12)}, {"fsdp": 2e11})
        assert len({original[0], tensor[0], fsdp[0]}) == 3
        assert build(meshed, {}, {}) == original
        assert build(meshed, {TENSOR_AXIS: links[TENSOR_AXIS]}, {TENSOR_AXIS: 9e11}) == tensor

    run = options.owned_program(jnp.sum)
    scopes = [(links, {TENSOR_AXIS: 9e11}), ({"fsdp": Link(2e11, 1e12)}, {"fsdp": 2e11}), ({}, {})]

    def staged():
        for scope, _ in scopes:
            with measured_links(scope):
                run(rows)

    calls, = options.compiled_passes([staged])
    fetched = options.Fetched(run)
    used = []

    def observe(_, executable, *args):
        used.append(executable)
        return contextlib.nullcontext()

    for (scope, rates), call in zip(scopes, calls, strict=True):
        assert seen[call.executable.runtime_executable()] == rates
        with measured_links(scope), options.running(observe):
            fetched(values)
        assert used.pop() is call.executable
