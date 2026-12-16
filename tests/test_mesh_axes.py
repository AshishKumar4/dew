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
from flax import linen as nn
from model_support import TINY_DECODER
from sharded import assert_sharded
from token_support import repeated_token_batch, write_token_corpus

from dew.distributed.batches import shard_batch
from dew.mesh import TENSOR_AXIS
from dew.nn.sharding import Link, boxed
from dew.objectives.base import Step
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


DELTA = {"class": "gated_delta_net", "fields": {
    "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 8,
    "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4}}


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


LENGTH = 20
"""One row a device of 20 positions, as a long run puts one."""


def stepped(mesh: MeshSpec, devices: int, **hybrid):
    """One SGD step of an untied tiny decoder on `mesh` over `devices`
    devices: its parameters' shardings, the compiled step's HLO, and the
    loss and trained parameters, the parameters on their stored layers
    (`Trainer.stored`: a one-stage scan's step holds its runs stacked). SGD
    moves each parameter by its gradient alone, where adam's normalized step
    turns a near-zero gradient's last bits into a visible move."""
    batch = {"text": np.random.default_rng(0).integers(0, VOCAB, (2, LENGTH + 1)).astype(np.int32)}
    model = tiny(max_seq_len=LENGTH, tie_embeddings=False, **hybrid)
    trainer = Trainer(LMObjective(model, LENGTH), optax.sgd(1e-2), key=jax.random.key(0), mesh=mesh,
                      advanced=TrainerAdvanced(layout=Layout(min_shard=TINY_SHARD)), checkpoints=None,
                      tracker=None)
    trainer.device_mesh = mesh.build(jax.devices()[:devices])
    state, _, _ = trainer.place()
    placed = shard_batch(trainer.device_mesh, batch)
    trained, loss, *_ = trainer.compile(state, placed)(state, placed)
    stored = trainer.stored(trained).variables["params"]
    return (jax.tree.map(lambda leaf: leaf.sharding, stored), trainer.executable.as_text(),
            jax.device_get((loss, stored)))


def token_windows(directory):
    """Eight-row batches of windows over a token file, a stream fit
    checkpoints and resumes."""
    from dew.data import Loading, presets
    from dew.data.compile import compile
    from dew.data.sources.tokens import TokenFiles

    tokens = np.arange(400) * 7 % VOCAB
    corpus = write_token_corpus(directory, tokens, tokens, vocab_size=VOCAB)
    train = TokenFiles(corpus.train).shuffle(7).repeat().pipe(presets.token_windows, seq_len=LENGTH,
                                                               stride=1, batch=8)
    held = TokenFiles(corpus.val).pipe(presets.token_windows, seq_len=LENGTH, stride=1, batch=8, records=32)
    return compile(train, validation=held, read="memory", seed=7,
                   loading=Loading(workers=0, threads=1, read_buffer=1))


class Named(nn.Module):
    """A two-layer map whose trainable second layer is named as the frozen collection is."""

    @nn.compact
    def __call__(self, x):
        from dew.batch import FROZEN
        from dew.nn.dense import Dense

        return Dense(16, name=FROZEN)(jax.nn.relu(Dense(64, name="hidden")(x)))


def token_batches():
    return repeated_token_batch(VOCAB, BATCH, SEQ_LEN + 1)


def one_step(spec):
    """One step's loss and gradients under `spec`: the parameters one seed
    initialises, placed by the default rules, and one batch of the fixture.

    The step is the trainer's inner call without the optimizer: what the
    default rules place is the only thing `spec` changes between two runs of
    it, so a gradient that moved means the collectives GSPMD derived from the
    tensor axis are not the ones the rules meant.
    """
    mesh = spec.build()
    objective = LMObjective(tiny(), SEQ_LEN)
    initial = nn.unbox(objective.init(jax.random.key(0)))
    with boxed(objective.parameter_axes):
        placed = jax.device_put(initial, Layout(min_shard=TINY_SHARD).shardings(mesh, initial))
    assert_sharded(placed["params"], mesh)
    batch = shard_batch(mesh, next(token_batches()))

    @jax.jit
    def step(trainable):
        def loss_fn(inner):
            return objective.scalar_loss({**placed, "params": inner}, batch,
                               Step(step=jnp.zeros((), jnp.int32),
                                    key=jax.random.key(1), ema=None))

        return jax.value_and_grad(loss_fn, has_aux=True)(trainable)

    with jax.set_mesh(mesh):
        (loss, _), grads = step(placed["params"])
    return float(loss), grads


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
