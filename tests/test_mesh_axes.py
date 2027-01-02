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
from dew.training import Layout, MeshSpec, Trainer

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
    from dew.telemetry.instrumentation import step_flops as executable_flops

    trainer = Trainer(LMObjective(model, SEQ_LEN), optax.adam(1e-3), key=jax.random.key(0), mesh=mesh,
                      layout=layout, links=links, checkpoints=None, tracker=None)
    trainer.device_mesh = mesh.build(devices)
    state, _, _ = trainer.place()
    trainer.compile(state, shard_batch(trainer.device_mesh, next(token_batches())))
    assert trainer.executable is not None
    counted = executable_flops(trainer.executable)
    assert counted is not None
    return counted.hardware * len(devices)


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
