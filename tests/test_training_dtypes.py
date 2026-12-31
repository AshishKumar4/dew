"""Training and checkpoint precision against native Linen/Optax updates."""
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import raw_leaf
from flax import linen as nn, struct

from dew.checkpoints import Checkpoints
from dew.nn.blocks import TokenEmbedding
from dew.nn.kernels import generation
from dew.nn.numerics import DTYPE_PRESETS, Dtypes, Numerics
from dew.objectives import Aux, EMASpec, Objective, Ratio
from dew.training import Trainer


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("vocab", [1, 5])
def test_token_lookup_preserves_linen_forward_and_parameter_layout(dtype, vocab):
    model = TokenEmbedding(vocab, 3, dtype=dtype)
    reference = nn.Embed(vocab, 3, dtype=dtype)
    ids = jnp.asarray([[0, 0, vocab - 1]], jnp.int32)
    variables = nn.unbox(reference.init(jax.random.key(4), ids))
    native = nn.unbox(model.init(jax.random.key(4), ids))
    assert jax.tree.structure(native) == jax.tree.structure(variables)
    for actual, expected in zip(jax.tree.leaves(native), jax.tree.leaves(variables), strict=True):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(model.apply(variables, ids), reference.apply(variables, ids))
    query = jnp.asarray([[0.3, -0.2, 0.1]], dtype)
    np.testing.assert_array_equal(model.apply(variables, query, method=model.attend),
                                  reference.apply(variables, query, method=reference.attend))


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_repeated_token_gradients_accumulate_in_master_precision(dtype):
    model = TokenEmbedding(3, 2, dtype=dtype)
    ids = jnp.asarray([0, 0, 0, 0, 1], jnp.int32)
    small = 2.0 ** (-8 if dtype == jnp.bfloat16 else -11)
    cotangent = jnp.asarray([[1, -1], [small, -small], [small, -small], [-1, 1], [2, 3]], dtype)
    variables = nn.unbox(model.init(jax.random.key(5), ids))

    def loss(parameters):
        outputs = model.apply({"params": parameters}, ids)
        return jnp.sum(outputs.astype(jnp.float32) * cotangent.astype(jnp.float32))

    gradient = jax.jit(jax.grad(loss))(variables["params"])["embedding"]
    expected = np.zeros((3, 2), np.float32)
    np.add.at(expected, np.asarray(ids), np.asarray(cotangent, np.float32))
    assert gradient.dtype == jnp.float32
    np.testing.assert_array_equal(gradient, expected)


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("shape, vocab, apart", [((2, 4, 1), 256, False), ((2, 4, 1), 64, True),
                                                 ((2, 2, 2), 64, True), ((4, 2, 1), 64, False)])
def test_a_split_lookup_moves_its_rows_not_its_table_where_they_outweigh_twice_its_shard(shape, vocab, apart):
    """A lookup over rows split over data and fsdp, its vocabulary over fsdp and tensor (row 16021): where the
    rows' bytes are under twice a device's shard of the table (a 256-row table's over fsdp 4; any over
    fsdp 2), every device gathers every row for the gradient and sums nothing; past that (a 64-row table's
    over four shards, fsdp 4 or fsdp 2 by tensor 2), the rows move over the vocabulary's axes alone: the
    lookup takes them from each device's shard with no gather of a float (the table's or the rows'), and the
    gradient scatters each data replica's own into its shards, summed over data. Either way the rows equal
    the whole take's, a negative id's its row counted from the table's end (row 16038; a normal draw's table
    holds no negative zero, the one value the sum over shards turns, to a positive zero), and the table's
    gradient is every token's cotangent added to its row: small integers, whose sums are exact in float32 in
    any order."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from sharded import collective_axes

    from dew.mesh import DEFAULT_RULES
    from dew.nn.blocks import table_rows

    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(shape), ("data", "fsdp", "tensor"))
    rng = np.random.default_rng(vocab)
    table = rng.standard_normal((vocab, 32)).astype(np.float32)
    ids = rng.integers(0, vocab, (8, 8)).astype(np.int32)
    ids[0, 0] = -1
    cotangent = rng.integers(-4, 5, (8, 8, 32)).astype(np.float32)

    def loss(table, ids, cotangent):
        return jnp.sum(table_rows(table, ids, jnp.bfloat16).astype(jnp.float32) * cotangent)

    batch = PartitionSpec(("data", "fsdp"))
    specs = (PartitionSpec(("fsdp", "tensor")), batch, batch)
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        placed = [jax.device_put(value, NamedSharding(mesh, spec))
                  for value, spec in zip((table, ids, cotangent), specs, strict=True)]
        lookup = jax.jit(functools.partial(table_rows, dtype=jnp.bfloat16)).lower(*placed[:2]).compile()
        rows = lookup(*placed[:2])
        step = jax.jit(jax.grad(loss), out_shardings=placed[0].sharding).lower(*placed).compile()
        gradient = step(*placed)
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(jnp.asarray(table)[ids].astype(jnp.bfloat16)))
    expected = np.zeros_like(table)
    np.add.at(expected, ids, cotangent)
    np.testing.assert_array_equal(gradient, expected)
    if apart:
        assert not [axes for op, axes in collective_axes(lookup, mesh, values=True) if op == "all-gather"]
    gathered = [axes for op, axes in collective_axes(step, mesh, values=True) if op == "all-gather"]
    assert any("data" in axes for axes in gathered) != apart, collective_axes(step, mesh, values=True)


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("vocab, ids, table_dtype, dtype", [
    (256, np.arange(-128, 128, dtype=np.int8).reshape(16, 16), np.float32, jnp.bfloat16),
    (4, np.array(-1, np.int32), jnp.bfloat16, jnp.float32)], ids=["int8", "scalar"])
def test_a_lookup_at_its_threshold_takes_narrow_and_scalar_ids_as_the_whole_take(vocab, ids, table_dtype,
                                                                                  dtype):
    """A lookup whose rows weigh twice a device's shard of its table over fsdp 4: int8 ids of a 256-row table,
    each of its rows read once, its negatives counted from the table's end in a dtype that holds them (row
    16042: an int8 -1 plus 256 wrapped); and one scalar id of a 4-row bfloat16 table read in float32, whose
    one row splits over nothing (row 16043). The rows are the whole take's and the table's gradient every
    id's cotangent added to its row: small integers, exact in any order."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn.blocks import table_rows

    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("data", "fsdp"))
    rng = np.random.default_rng(vocab)
    table = np.asarray(jnp.asarray(rng.standard_normal((vocab, 16)), table_dtype))
    cotangent = rng.integers(-4, 5, (*ids.shape, 16)).astype(np.float32)

    def loss(table, ids, cotangent):
        return jnp.sum(table_rows(table, ids, dtype).astype(jnp.float32) * cotangent)

    rows_spec = PartitionSpec(("data", "fsdp")) if ids.ndim else PartitionSpec()
    specs = (PartitionSpec("fsdp"), rows_spec, rows_spec)
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        placed = [jax.device_put(value, NamedSharding(mesh, spec))
                  for value, spec in zip((table, ids, cotangent), specs, strict=True)]
        rows = jax.jit(functools.partial(table_rows, dtype=dtype))(*placed[:2])
        gradient = jax.jit(jax.grad(loss), out_shardings=placed[0].sharding)(*placed)
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(jnp.asarray(table)[ids].astype(dtype)))
    expected = np.zeros(table.shape, np.float32)
    np.add.at(expected, ids.astype(np.int64), cotangent)
    np.testing.assert_array_equal(np.asarray(gradient, np.float32), expected)


@pytest.mark.mesh(devices=8)
def test_a_lookup_whose_width_and_rows_share_an_axis_takes_its_rows_whole():
    """A lookup past the threshold whose rules split the table's width over the data axis its rows split too
    (vocab on fsdp, embed on data, rows on data and fsdp; row 16039): one array places no axis twice, so its
    rows are taken as GSPMD takes them, every row its width whole and the whole take's, a negative id's its
    row from the table's end, and the gradient every token's cotangent added to its row."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.nn.blocks import table_rows

    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("data", "fsdp"))
    rules = (("vocab", "fsdp"), ("embed", "data"), ("activation_batch", ("data", "fsdp")))
    rng = np.random.default_rng(16039)
    table = rng.standard_normal((64, 32)).astype(np.float32)
    ids = rng.integers(0, 64, (8, 8)).astype(np.int32)
    ids[0, 0] = -1
    cotangent = rng.integers(-4, 5, (8, 8, 32)).astype(np.float32)

    def loss(table, ids, cotangent):
        return jnp.sum(table_rows(table, ids, jnp.bfloat16).astype(jnp.float32) * cotangent)

    batch = PartitionSpec(("data", "fsdp"))
    specs = (PartitionSpec("fsdp", "data"), batch, batch)
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        placed = [jax.device_put(value, NamedSharding(mesh, spec))
                  for value, spec in zip((table, ids, cotangent), specs, strict=True)]
        rows = jax.jit(functools.partial(table_rows, dtype=jnp.bfloat16))(*placed[:2])
        gradient = jax.jit(jax.grad(loss), out_shardings=placed[0].sharding)(*placed)
    assert rows.shape == (8, 8, 32)
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(jnp.asarray(table)[ids].astype(jnp.bfloat16)))
    expected = np.zeros_like(table)
    np.add.at(expected, ids, cotangent)
    np.testing.assert_array_equal(gradient, expected)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_token_lookup_takes_forward_mode_and_nested_derivatives(dtype):
    """The lookup under `jax.jvp` and `jax.linearize` with respect to its table takes the gather's own
    tangent, bit for bit, where its custom VJP alone refused forward mode (row 1869, audit NN-06), and forward
    over reverse is the gather's own; its gradient still accumulates in the table's dtype (the test above)."""
    model = TokenEmbedding(5, 3, dtype=dtype)
    ids = jnp.asarray([[0, 4, 4, 2]], jnp.int32)
    table = nn.unbox(model.init(jax.random.key(6), ids))["params"]["embedding"]
    direction = jax.random.normal(jax.random.key(7), table.shape, table.dtype)

    def lookup(table):
        return model.apply({"params": {"embedding": table}}, ids)

    def gathered(table):
        return table[ids].astype(dtype)

    found = jax.jit(lambda t: jax.jvp(lookup, (t,), (direction,)))(table)
    want = jax.jit(lambda t: jax.jvp(gathered, (t,), (direction,)))(table)
    jax.tree.map(np.testing.assert_array_equal, found, want)
    linearized = jax.jit(lambda t: jax.linearize(lookup, t)[1](direction))(table)
    np.testing.assert_array_equal(linearized, want[1])

    def nested(fn):
        def loss(table):
            return jnp.sum(fn(table).astype(jnp.float32) ** 2)

        return jax.jit(lambda t: jax.jvp(jax.grad(loss), (t,), (direction,))[1])(table)

    # Both scatter-add the rows in the table's dtype, in the ids' order.
    np.testing.assert_array_equal(nested(lookup), nested(gathered))


@pytest.mark.parametrize("vocab, padding_idx", [(5, 0), (5, 4), (5, -1), (5, -5), (1, 0), (1, -1)])
def test_a_padding_rows_lookups_train_it_no_more_than_torchs(vocab, padding_idx):
    """`padding_idx` leaves the row its id names untrained by every lookup of it, as torch's
    `nn.Embedding(padding_idx=...)` does, a negative id counted from the table's end and a table of
    one row alike: the gradient under a drawn cotangent of small integers is torch's to the bit, each
    row the sum of its lookups' cotangents, exact in float32 in any order. An id outside the table is
    refused."""
    import torch

    ids = np.asarray([[0, vocab - 1, 0], [vocab - 1, 0, vocab - 1]])
    cotangent = np.random.default_rng(7).integers(-8, 8, (*ids.shape, 3)).astype(np.float32)
    model = TokenEmbedding(vocab, 3, padding_idx=padding_idx)
    variables = nn.unbox(model.init(jax.random.key(4), jnp.asarray(ids, jnp.int32)))

    def loss(parameters):
        return jnp.sum(model.apply({"params": parameters}, jnp.asarray(ids, jnp.int32)) * cotangent)

    ours = jax.grad(loss)(variables["params"])["embedding"]
    reference = torch.nn.Embedding(vocab, 3, padding_idx=padding_idx)
    with torch.no_grad():
        reference.weight.copy_(torch.from_numpy(np.asarray(variables["params"]["embedding"])))
    (reference(torch.from_numpy(ids)) * torch.from_numpy(cotangent)).sum().backward()
    np.testing.assert_array_equal(np.asarray(ours), reference.weight.grad.numpy())
    assert not np.any(np.asarray(ours)[padding_idx])
    with pytest.raises(ValueError):
        TokenEmbedding(vocab, 3, padding_idx=vocab).init(jax.random.key(4), jnp.asarray(ids, jnp.int32))


@pytest.mark.parametrize("family", ["clip-token", "clip-position", "clip-vision", "siglip",
                                    "gemma3n", "decision", "joint"])
def test_family_embedding_gradients_sum_repeated_ids_in_master_precision(family):
    """Each family's own configured table receives a cancelling sequence of repeated-ID
    cotangents. Its fp32 master retains contributions lost by accumulation in bf16."""
    from dew.decision.head import DecisionHead, JointSchemaHead
    from dew.nn.text_encoders import CLIPTextTransformer, CLIPVisionTransformer
    from dew.nn.vision.gemma3n import Gemma3nProjector
    from dew.nn.vision.siglip import SiglipVision

    dtype = jnp.bfloat16
    clip = CLIPTextTransformer(vocab_size=3, hidden_size=2, num_layers=0, num_heads=1,
                               max_position_embeddings=3, dtype=dtype)
    choices = {
        "clip-token": (clip, lambda module, ids: module.token_embedding(ids), "token_embedding"),
        "clip-position": (clip, lambda module, ids: module.position_embedding(ids), "position_embedding"),
        "clip-vision": (CLIPVisionTransformer(hidden_size=2, num_layers=0, num_heads=1,
                                             image_size=2, patch_size=1, dtype=dtype),
                        lambda module, ids: module.trunk.position_table(ids), "position_table"),
        "siglip": (SiglipVision(hidden_size=2, num_layers=0, num_heads=1,
                                image_size=2, patch_size=1).build().clone(dtype=dtype),
                   lambda module, ids: module.position_table(ids), "position_table"),
        "gemma3n": (Gemma3nProjector(2, 2, vocab_size=3, dtype=dtype),
                    lambda module, ids: module.embedding(ids), "embedding"),
        "decision": (DecisionHead(2, layers=0, dtype=dtype),
                     lambda module, ids: module.type_embedding(ids), "type_embedding"),
        "joint": (JointSchemaHead(2, width=2, heads=1, layers=0, routing_layers=0, dtype=dtype),
                  lambda module, ids: module.type_embedding(ids), "type_embedding"),
    }
    model, lookup, name = choices[family]
    ids = jnp.asarray([0, 0, 0, 0, 1], jnp.int32)
    cotangent = jnp.asarray([[1, -1], [2**-8, -2**-8], [2**-8, -2**-8], [-1, 1], [2, 3]], dtype)
    variables = nn.unbox(model.init(jax.random.key(5), ids, method=lookup))

    def loss(params):
        outputs = model.apply({"params": params}, ids, method=lookup)
        return jnp.sum(outputs.astype(jnp.float32) * cotangent.astype(jnp.float32))

    gradient = jax.jit(jax.grad(loss))(variables["params"])[name]["embedding"]
    expected = np.zeros(gradient.shape, np.float32)
    np.add.at(expected, np.asarray(ids), np.asarray(cotangent, np.float32))
    assert gradient.dtype == jnp.float32
    np.testing.assert_array_equal(gradient, expected)


@struct.dataclass
class Moments:
    errors: Ratio
    predictions: jax.Array
    rows: jax.Array


class MixedDense(nn.Module):
    output_dtype: jax.typing.DTypeLike

    @nn.compact
    def __call__(self, x):
        hidden = nn.Dense(3, param_dtype=jnp.bfloat16)(x)
        return nn.Dense(1, param_dtype=self.output_dtype)(jnp.tanh(hidden))


class DenseObjective(Objective):
    def __init__(self, parameter_kind, loss_kind):
        self.loss_kind = loss_kind
        self.compute_dtype = jnp.float64 if "64" in parameter_kind else jnp.float32
        self.model = (MixedDense(self.compute_dtype) if parameter_kind.startswith("mixed") else
                      nn.Dense(1, param_dtype=jnp.float64 if parameter_kind == "float64" else jnp.bfloat16))

    def fresh_variables(self, key, held):
        return nn.unbox(self.model.init(key, jnp.ones((1, 2), self.compute_dtype)))

    def reference_loss(self, params, batch):
        prediction = self.model.apply({"params": params}, batch["x"])
        value = jnp.mean((prediction - batch["y"]) ** 2)
        return value + .125 * jnp.mean(prediction) ** 2 if self.loss_kind == "composite" else value

    def loss(self, variables, batch, step):
        prediction = self.model.apply(variables, batch["x"])
        errors = (prediction - batch["y"]) ** 2
        if self.loss_kind == "scalar":
            return jnp.mean(errors), Aux({})
        result = Ratio(jnp.sum(errors), jnp.asarray(errors.size, jnp.int32))
        if self.loss_kind == "mean":
            return result, Aux({})
        return Moments(result, jnp.sum(prediction), jnp.asarray(prediction.size, jnp.int32)), Aux({})

    def reduce_loss(self, stats):
        if isinstance(stats, Moments):
            value, active = stats.errors.mean()
            return value + .125 * (stats.predictions / stats.rows) ** 2, active
        return super().reduce_loss(stats)


def compare(actual, expected, *, exact=False, tolerance=2e-6):
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        got, want = raw_leaf(got), raw_leaf(want)
        assert got.dtype == want.dtype
        if exact or got.dtype == jnp.bfloat16:
            np.testing.assert_array_equal(got, want)
        else:
            np.testing.assert_allclose(got, want, rtol=tolerance, atol=tolerance * .1)


# XLA's TPU backend rewrites a program's 64-bit types into pairs of 32-bit
# ones: its float64 is no IEEE double, and the rewrite has no case for
# ragged_dot, which a routed mixture runs.
ON_TPU = jax.default_backend() == "tpu"


def assert_resumed(checkpoints, build, batch, remaining, expected):
    """Resume the first update's checkpoint and compare every state leaf after the full run."""
    checkpoints.wait()
    trainer = build()
    state, _, _ = trainer.place()
    step = trainer.compile(state, batch)
    for _ in range(remaining):
        state, *_ = step(state, batch)
    compare(state, expected, exact=True)


def exercise_updates_and_resume(
    tmp_path, parameter_kind, loss_kind, k, *, scaled=False, ema_decay=None
):
    objective = DenseObjective(parameter_kind, loss_kind)
    if ON_TPU and "64" in parameter_kind:
        with pytest.raises(ValueError):
            Trainer(objective, optax.adam(.01), key=jax.random.PRNGKey(17)).place()
        return
    if ema_decay is not None:
        objective.ema = EMASpec(optax.constant_schedule(ema_decay))
    optimizer = optax.adam(.01)
    checkpoints = Checkpoints(str(tmp_path / "run"))
    def trainer():
        return Trainer(objective, optimizer, key=jax.random.PRNGKey(17), accumulation=k,
                       numerics=Numerics(loss_scaling="dynamic") if scaled else None, checkpoints=checkpoints)
    train = trainer()
    state, _, _ = train.place()
    expected_params, expected_opt, expected_ema = state.variables["params"], state.opt_state, state.ema
    dtype = objective.compute_dtype
    x = jnp.array([[1.1234567890123, 2.2345678901234], [2.3456789012345, -1.4567890123456]], dtype)
    y = jnp.array([[.01234567890123], [1.2345678901234]], dtype)
    batch = {"x": jnp.tile(x, (jax.device_count(), 1)), "y": jnp.tile(y, (jax.device_count(), 1))}
    step = train.compile(state, batch)
    tolerance = 2e-13 if parameter_kind == "float64" else 2e-6
    # Compile the independent Linen loss and native Optax update together, as a
    # real training loop does. Eager Adam rounds every bf16 intermediate; GPU
    # fusion need not, so eager parameter bits are not the compiled contract.
    @jax.jit
    def reference_update(params, opt_state, batch):
        loss, grads = jax.value_and_grad(objective.reference_loss)(params, batch)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return loss, optax.apply_updates(params, updates), opt_state

    for window in range(2):
        expected_loss, expected_params, expected_opt = reference_update(expected_params, expected_opt, batch)
        if expected_ema is not None:
            def average(old, new):
                work = np.float64 if old.dtype == jnp.float64 or new.dtype == jnp.float64 else np.float32
                weight = np.asarray(ema_decay, work)
                value = weight * np.asarray(old, work) + (np.asarray(1, work) - weight) * np.asarray(
                    new, work
                )
                return value.astype(old.dtype)
            expected_ema = jax.tree.map(average, expected_ema, {"params": expected_params})
        for micro in range(k):
            state, loss, _, finite, accepted, _ = step(state, batch)
            assert bool(finite) and bool(accepted)
            if window == 0 and micro == k - 1:
                checkpoints.save(k, state, None, {"loss": float(loss)})
            if micro < k - 1 and state.accumulation.gradient is not None:
                for gradient, parameter in zip(jax.tree.leaves(state.accumulation.gradient),
                                                jax.tree.leaves(state.variables["params"]), strict=True):
                    assert gradient.dtype == jnp.promote_types(parameter.dtype, jnp.float32)
        np.testing.assert_allclose(loss, expected_loss, rtol=tolerance, atol=tolerance * .1)
        compare(state.variables["params"], expected_params, tolerance=tolerance)
        compare(state.opt_state, expected_opt, tolerance=tolerance)
        compare(state.ema, expected_ema, tolerance=tolerance)
    assert int(state.updates) == 2
    assert_resumed(checkpoints, trainer, batch, k, state)


@pytest.mark.parametrize("parameter_kind,loss_kind,k", [
    ("bfloat16", "scalar", 1),
    ("bfloat16", "scalar", 2),
    ("bfloat16", "mean", 1),
    ("bfloat16", "mean", 2),
    ("mixed", "mean", 2),
    ("mixed", "composite", 2),
])
def test_adam_native_parameter_dtypes_survive_updates_and_checkpoints(tmp_path, parameter_kind, loss_kind, k):
    exercise_updates_and_resume(tmp_path, parameter_kind, loss_kind, k)


@pytest.mark.parametrize("parameter_kind,loss_kind,k", [
    ("float64", "scalar", 1),
    ("float64", "mean", 2),
    ("float64", "composite", 2),
    ("mixed64", "composite", 2),
])
def test_float64_statistics_and_updates_preserve_requested_precision(tmp_path, parameter_kind, loss_kind, k):
    with jax.enable_x64():
        total, mass = 1 + 2. ** -40, 3 + 2. ** -35
        reduced, _ = Ratio(jnp.array(total, jnp.float64), jnp.array(mass, jnp.float64)).mean()
        np.testing.assert_allclose(reduced, total / mass, rtol=0, atol=1e-15)
        exercise_updates_and_resume(tmp_path, parameter_kind, loss_kind, k)


@pytest.mark.parametrize("parameter_kind", ["bfloat16", "float64"])
def test_scaled_native_gradients_preserve_update_and_restart(tmp_path, parameter_kind):
    with jax.enable_x64():
        exercise_updates_and_resume(tmp_path, parameter_kind, "composite", 2, scaled=True)


@pytest.mark.parametrize("seq_aux", [False, True])
def test_router_reductions_preserve_float64_scores(seq_aux):
    from dew.nn.router_losses import global_router_loss, sequence_router_losses
    from dew.objectives.routing import router_moments

    def balance_loss(scores, indices):
        if seq_aux:
            return jnp.mean(sequence_router_losses(scores, indices, .2))
        return global_router_loss(router_moments(scores, indices, {}), .2)

    with jax.enable_x64():
        values = np.array([[[.8 + 2.**-35, .2 - 2.**-35], [.65, .35], [.6, .4]],
                           [[.9, .1], [.15, .85], [.2, .8]]], np.float64)
        indices = np.argmax(values, axis=-1)[..., None]
        counts = np.eye(2)[indices[..., 0]].sum(axis=1)
        if seq_aux:
            coefficients = .2 * 2 * counts[:, None, :] / (2 * 3**2)
        else:
            coefficients = .2 * 2 * counts.sum(axis=0) / 6**2
        expected_gradient = np.broadcast_to(coefficients, values.shape)
        expected = np.sum(values * expected_gradient)
        loss, gradient = jax.value_and_grad(
            lambda scores: balance_loss(scores, jnp.asarray(indices)))(jnp.asarray(values))
        np.testing.assert_allclose(loss, expected, rtol=0, atol=1e-15)
        np.testing.assert_allclose(gradient, expected_gradient, rtol=0, atol=1e-15)


def test_optimizer_dtype_overflow_backs_off_and_drops_its_window():
    class Cancellation(Objective):
        def fresh_variables(self, key, held):
            return {"params": {"w": jnp.array(0., jnp.float16)}}
        def loss(self, variables, batch, step):
            value = variables["params"]["w"].astype(jnp.float32)
            first = batch["first"]
            left_mass = jnp.where(first, 100., 1.)
            right_mass = jnp.where(first, 1., 100.)
            left = Ratio(value * jnp.where(first, 60000., -50000.) * left_mass, left_mass)
            right = Ratio(value * jnp.where(first, -50000., 60000.) * right_mass, right_mass)
            return (left, right), Aux({})
        def reduce_loss(self, stats):
            left, active_left = stats[0].mean()
            right, active_right = stats[1].mean()
            return left + right, active_left | active_right

    trainer = Trainer(Cancellation(), optax.sgd(.01), key=jax.random.PRNGKey(2),
                      accumulation=2, numerics=Numerics(loss_scaling="dynamic"))
    initial = trainer.initial_state()
    initial = dataclasses.replace(initial, scale=dataclasses.replace(initial.scale, scale=jnp.array(1.)))
    batch = {"first": jnp.ones((), dtype=bool)}
    step = trainer.compile(initial, batch)
    prefix, _, _, _, accepted, _ = step(initial, batch)
    assert bool(accepted)
    # The step consumes the state, so the prefix is read before the rejected step.
    prefix_params = jax.tree.map(np.asarray, prefix.variables)
    # Each finalized contribution fits fp16; their fp32 sum does not. The rejection drops the window,
    # its accepted first microbatch with it (`dropped_window`).
    rejected, loss, _, finite, accepted, _ = step(prefix, {"first": jnp.zeros((), dtype=bool)})
    assert bool(finite) and float(loss) == 0 and not bool(accepted)
    assert int(rejected.step) == 2 and int(rejected.microstep) == 0 and int(rejected.updates) == 0
    assert float(rejected.scale.scale) == .5
    assert all(not np.any(np.asarray(leaf)) for leaf in rejected.accumulation.statistics)
    compare(rejected.variables, prefix_params, exact=True)


class Fitted(Objective):
    """A regression of `model`, the one module it trains."""

    def __init__(self, model):
        self.model = model

    def fresh_variables(self, key, held):
        return nn.unbox(self.model.init(key, jnp.ones((1, 2), jnp.float32)))

    def loss(self, variables, batch, step):
        prediction = self.model.apply(variables, batch["x"]).astype(jnp.float32)
        return jnp.mean((prediction - batch["y"]) ** 2), Aux({})


def numerics_reader(traced: list):
    """A dense model computing in its `dtype` whose every trace records the numerics it runs under."""

    class Read(nn.Module):
        dtype: jax.typing.DTypeLike | None

        @nn.compact
        def __call__(self, x):
            traced.append(generation.numerics())
            return nn.Dense(1, dtype=self.dtype)(x)
    return Read


@pytest.mark.parametrize("preset", ["16-mixed", "bf16-true"])
def test_a_trainer_given_numerics_traces_draws_and_scales_under_them(preset):
    """A Python trainer given a run's numerics (`Trainer(numerics=)`) applies each of them, as a run
    config's does: its programs, the state's draw and the step's, trace under their products, forms and
    outputs; the parameters it draws fresh are stored in their `dtypes.params`; and a float16 compute scales
    the loss, a bf16 one not (`loss_scaling` "auto")."""
    numerics = Numerics(DTYPE_PRESETS[preset], matmul="highest", forms="accurate")
    traced = []
    trainer = Trainer(Fitted(numerics_reader(traced)(numerics.dtypes.compute)), optax.sgd(.1),
                      key=jax.random.key(0), numerics=numerics)
    state = trainer.initial_state()
    assert (state.scale is not None) == (preset == "16-mixed")
    assert {leaf.dtype for leaf in jax.tree.leaves(state.variables["params"])} == {
        jnp.dtype(numerics.dtypes.params)}
    drawn = len(traced)
    rows = 2 * jax.device_count()
    trainer.compile(state, {"x": jnp.ones((rows, 2), jnp.float32), "y": jnp.zeros((rows, 1), jnp.float32)})
    assert 0 < drawn < len(traced) and all(seen == numerics for seen in traced)


def test_numerics_store_every_fresh_parameter_where_one_module_states_its_storage_and_another_none():
    """Under `bf16-true`, two trained modules computing in bf16, one stating its storage as bf16 and one (a
    wrapper) stating none, its layer drawing float32: every fresh parameter is stored in bf16, the
    numerics' storage applied where a module's own is unknown (review of row 11935)."""
    from dew.objectives.base import ProgramModule

    numerics = Numerics(DTYPE_PRESETS["bf16-true"])
    stated = nn.Dense(1, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)
    read = numerics_reader([])(jnp.bfloat16)

    class Two(Fitted):
        def __init__(self):
            self.model, self.other = stated, read

        def program_key(self):
            return (ProgramModule(self.model, None, trained=True),
                    ProgramModule(self.other, None, trained=True))

        def fresh_variables(self, key, held):
            x = jnp.ones((1, 2), jnp.float32)
            first, second = jax.random.split(key)
            return {"params": {"model": nn.unbox(self.model.init(first, x))["params"],
                               "other": nn.unbox(self.other.init(second, x))["params"]}}

        def loss(self, variables, batch, step):
            params = variables["params"]
            prediction = (jnp.asarray(self.model.apply({"params": params["model"]}, batch["x"]))
                          + jnp.asarray(self.other.apply({"params": params["other"]}, batch["x"])))
            prediction = prediction.astype(jnp.float32)
            return jnp.mean((prediction - batch["y"]) ** 2), Aux({})

    state = Trainer(Two(), optax.sgd(.1), key=jax.random.key(0),
                    numerics=numerics).initial_state()
    assert {leaf.dtype for leaf in jax.tree.leaves(state.variables["params"])} == {jnp.dtype(jnp.bfloat16)}


def test_a_step_compiled_ahead_traces_under_its_trainers_numerics():
    """A trainer's step compiled ahead from Python (`compile_ahead`) for compile-only GPUs traces its start
    and its step under the trainer's numerics, as its fit does (`trainer_scope`)."""
    from test_compile_ahead import gpus

    from dew.training import MeshSpec
    from dew.training.ahead import compile_ahead

    numerics = Numerics(DTYPE_PRESETS["bf16-true"], matmul="highest", forms="accurate")
    traced = []
    trainer = Trainer(Fitted(numerics_reader(traced)(numerics.dtypes.compute)), optax.sgd(.1),
                      key=jax.random.key(0), mesh=MeshSpec().build(gpus("sm90")),
                      numerics=numerics)
    compile_ahead(trainer, {"x": jnp.ones((8, 2), jnp.float32), "y": jnp.zeros((8, 1), jnp.float32)})
    assert traced and all(seen == numerics for seen in traced)


def test_a_trainer_reads_numerics_at_the_compute_its_model_states():
    """Numerics are read at the compute dtype the modules a trainer trains state as their own, a field of
    the model no trainer sets (`numerics_read`, as a run config's model stating its dtype wins): a float32
    model under `16-mixed` draws and traces under float32 numerics, its loss unscaled. A model stating none
    (Flax's None), or a wrapper stating none whatever its branches state, runs at the numerics' own float16,
    its loss scaled. Neither is refused, as both were while `param_dtype` and `dynamic_scale` stood beside
    the numerics, which now state them alone."""
    numerics = Numerics(DTYPE_PRESETS["16-mixed"])
    traced = []
    read = numerics_reader(traced)
    wide = Trainer(Fitted(read(jnp.float32)), optax.sgd(.1), key=jax.random.key(0), numerics=numerics)
    assert wide.initial_state().scale is None and not wide.dynamic_scale
    assert traced and all(seen == dataclasses.replace(numerics, dtypes=dataclasses.replace(
        numerics.dtypes, compute="float32")) for seen in traced)

    class Branches(nn.Module):
        """A wrapper of two branches, one stating float16 and one inferring its compute."""

        first: nn.Module
        second: nn.Module

        def __call__(self, x):
            return self.first(x) + self.second(x)

    class Compact(nn.Module):
        """A wrapper stating no dtype whose float16 layer its body alone builds."""

        @nn.compact
        def __call__(self, x):
            return nn.Dense(1, dtype=jnp.float16)(x)

    for model in (read(None), Branches(nn.Dense(1, dtype=jnp.float16), nn.Dense(1)), Compact()):
        trainer = Trainer(Fitted(model), optax.sgd(.1), key=jax.random.key(0), numerics=numerics)
        assert trainer.dynamic_scale and trainer.numerics == numerics
        assert trainer.initial_state().scale is not None


def test_numerics_over_a_backbone_and_a_head_stating_none_run_as_given_and_store_what_they_draw():
    """A backbone stating float32 compute and bfloat16 storage beside a head stating no compute (a decision
    objective's), so no one compute is established over them: the programs run under the numerics as given
    (as a run config's checkpoints record its precision), the loss scaled at the compute the stating backbone
    states, float32 under `16-mixed` (none), and every fresh parameter stored as the numerics state, float32,
    the backbone's own bfloat16 among them, as where its compute is established (`numerics_read`)."""
    numerics = Numerics(DTYPE_PRESETS["16-mixed"])
    objective = _decided(nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.bfloat16), numerics_reader([])(None))
    trainer = Trainer(objective, optax.sgd(.1), key=jax.random.key(0), numerics=numerics)
    assert trainer.numerics == numerics and not trainer.dynamic_scale
    state = trainer.initial_state()
    assert state.scale is None
    assert {leaf.dtype for leaf in jax.tree.leaves(state.variables["params"])} == {jnp.dtype(jnp.float32)}


def test_a_compute_named_by_an_alias_is_read_as_its_dtype():
    """Numerics naming their compute by an alias (`'f4'`) of the dtype the model states compute in it named
    as JAX names it, float32, which a checkpoint records; and numerics a trainer runs as given, alias and
    all, resume a checkpoint recording the dtype canonically (`numerics_differs`): both name one dtype."""
    from dew.registry import to_record
    from dew.training.distributed import trainer_scope
    from dew.training.startup import numerics_differs

    aliased, read = Numerics(Dtypes(compute="f4")), numerics_reader([])
    stated = Trainer(Fitted(read(jnp.float32)), optax.sgd(.1), key=jax.random.key(0), numerics=aliased)
    assert stated.numerics.dtypes.compute == "float32"
    given = Trainer(Fitted(read(None)), optax.sgd(.1), key=jax.random.key(0), numerics=aliased)
    recorded = to_record(Numerics(Dtypes(compute="float32")), Numerics)
    with trainer_scope(given):
        assert numerics_differs({"numerics": recorded}) == []


def _decided(backbone: nn.Module, head: nn.Module, held=None) -> Objective:
    """A regression of `backbone` and `head` summed, both trained, `backbone`'s parameters loaded where
    `held` holds them (a decision objective's backbone beside its head)."""
    from dew.objectives.base import ProgramModule

    class Decided(Fitted):
        def __init__(self):
            self.model, self.other = backbone, head

        def program_key(self):
            return (ProgramModule(self.model, None, trained=True),
                    ProgramModule(self.other, None, trained=True))

        def held_variables(self):
            return held

        def fresh_variables(self, key, given):
            drawn = nn.unbox(self.model.init(key, jnp.ones((1, 2), jnp.float32)))
            return {"params": {"model": drawn["params"]}}

        def complete_variables(self, key, tree):
            # The head drawn beside the backbone, held or drawn, as a decision objective draws its head.
            head = nn.unbox(self.other.init(jax.random.fold_in(key, 1), jnp.ones((1, 2), jnp.float32)))
            return {**tree, "params": {**tree["params"], "head": head["params"]}}

        def loss(self, variables, batch, step):
            params = variables["params"]
            model = jnp.asarray(self.model.apply({"params": params["model"]}, batch["x"]), jnp.float32)
            head = jnp.asarray(self.other.apply({"params": params["head"]}, batch["x"]), jnp.float32)
            prediction = model + head
            return jnp.mean((prediction - batch["y"]) ** 2), Aux({})

    return Decided()


def test_a_run_records_dtypes_resolve_its_numerics_where_its_modules_establish_no_compute():
    """What a run config's record states of its model's dtypes (`Stated`, `Trainer`'s `_stated`), read where
    the modules it trains establish no one compute, as its trainer read them before its numerics reached it
    (`RunConfig.built`): a float16 backbone beside an explicit float32 head under bf16-mixed scales its loss
    at the record's float16, where the modules' disagreement leaves the numerics' bf16, which scales none;
    and a record stating its parameters' storage (float32) under bf16-true keeps a fresh head as its module
    draws it and widens a loaded bfloat16 backbone to float32 masters, where the numerics alone store both
    in bfloat16. The numerics the programs run under, and a checkpoint records, are the run's either way."""
    from dew.training.run_numerics import Stated

    read = numerics_reader([])
    half, mixed = _decided(nn.Dense(1, dtype=jnp.float16), read(jnp.float32)), Numerics()
    alone = Trainer(half, optax.sgd(.1), key=jax.random.key(0), numerics=mixed)
    recorded = Trainer(half, optax.sgd(.1), key=jax.random.key(0), numerics=mixed,
                       _stated=Stated("float16", stored=False))
    assert not alone.dynamic_scale and alone.initial_state().scale is None
    assert recorded.dynamic_scale and recorded.numerics == mixed
    assert recorded.initial_state().scale is not None

    backbone = nn.Dense(1, dtype=jnp.float32)
    narrow = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.bfloat16),
                          nn.unbox(backbone.init(jax.random.key(1), jnp.ones((1, 2), jnp.float32)))["params"])
    stored = _decided(backbone, read(None), {"params": {"model": narrow}})
    true = Numerics(DTYPE_PRESETS["bf16-true"])

    def kept(trainer) -> tuple[set, set]:
        params = trainer.initial_state().variables["params"]
        return ({leaf.dtype for leaf in jax.tree.leaves(params["model"])},
                {leaf.dtype for leaf in jax.tree.leaves(params["head"])})

    wide, half_width = {jnp.dtype(jnp.float32)}, {jnp.dtype(jnp.bfloat16)}
    assert kept(Trainer(stored, optax.sgd(.1), key=jax.random.key(0), numerics=true,
                        _stated=Stated("float32", stored=True))) == (wide, wide)
    assert kept(Trainer(stored, optax.sgd(.1), key=jax.random.key(0), numerics=true)) == (
        half_width, half_width)


def test_a_resume_narrowing_a_decoders_masters_is_refused_and_one_storing_them_as_trained_resumes(tmp_path):
    """A decoder trained in float32 masters under bf16-true, as a run config's record keeps them (`Stated`, a
    storage its numerics never state), its layers stacked into a run as it trains and saved layer by layer,
    every other parameter saved in bfloat16: a trainer handed those numerics alone stores them all in
    bfloat16, and its resume, which would narrow the layers' masters as it read them, is refused past the
    stages' layers (`_refuse_narrowed`); the run's own reading resumes them exactly as saved, the rest
    widened whole."""
    from test_host_training import decoder, tokens

    from dew.objectives.lm import LMObjective
    from dew.training.run_numerics import Stated

    objective = LMObjective(decoder(), 8, head_chunks=1)
    checkpoints, true = Checkpoints(str(tmp_path / "run")), Numerics(DTYPE_PRESETS["bf16-true"])

    def built(stated: Stated | None = None) -> Trainer:
        return Trainer(objective, optax.sgd(.1), key=jax.random.key(0), numerics=true,
                       checkpoints=checkpoints, _stated=stated)

    def outside(path, leaf):
        # A layer's masters as trained, every other parameter narrow: only the layers' would narrow.
        return leaf if "layers" in jax.tree_util.keystr(path) else leaf.astype(jnp.bfloat16)

    kept = Stated("float32", stored=True)
    trainer = built(kept)
    state, _, _ = trainer.place()
    batch = tokens()
    state, *_ = trainer.compile(state, batch)(state, batch)
    assert {leaf.dtype for leaf in jax.tree.leaves(state.variables["params"])} == {jnp.dtype(jnp.float32)}
    params = jax.tree_util.tree_map_with_path(outside, state.variables["params"])
    checkpoints.save(1, dataclasses.replace(state, variables={**state.variables, "params": params}))
    checkpoints.wait()
    with pytest.raises(ValueError):
        built().place()
    resumed, _, _ = built(kept).place()
    assert int(resumed.step) == 1
    widened = jax.tree.map(lambda leaf: leaf.astype(jnp.float32), params)
    compare(resumed.variables["params"], widened, exact=True)


@pytest.mark.parametrize("decay", [0.5, 0.999, 0.9999])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_an_ema_leaf_the_step_left_alone_keeps_its_average_bit_for_bit(dtype, decay):
    """`ema_update` of a leaf whose live value is its average returns that average bit for bit, at any
    decay, however its program fuses the update: a parameter no gradient moved keeps its EMA as it was."""
    from dew.averaging import ema_update

    average = jnp.asarray(np.random.default_rng(0).standard_normal(4096), dtype)
    kept = jax.jit(ema_update)({"w": average}, {"w": average}, decay)["w"]
    assert kept.dtype == average.dtype and np.array_equal(np.asarray(kept), np.asarray(average))


def test_an_ema_of_a_leaf_the_step_left_alone_is_nan_at_a_nan_decay():
    """`ema_update` at a NaN decay returns NaN, a leaf the step left as it was among them, as the weighted
    sum does: the resulting state's finiteness check sees the bad decay, rather than a select that keeps the
    leaf hiding it."""
    from dew.averaging import ema_update

    leaf = jnp.asarray([1.0, -2.0], jnp.float32)
    updated = jax.jit(ema_update)({"w": leaf}, {"w": leaf}, jnp.float32(np.nan))["w"]
    assert np.isnan(np.asarray(updated)).all()


@pytest.mark.parametrize("parameter_kind", ["bfloat16", "mixed", "float64", "mixed64"])
def test_ema_storage_dtype_and_precision_survive_real_updates_and_restart(tmp_path, parameter_kind):
    with jax.enable_x64():
        exercise_updates_and_resume(tmp_path, parameter_kind, "mean", 2,
                                    ema_decay=jnp.array(.5, jnp.float32))


@pytest.mark.skipif(ON_TPU, reason="XLA's TPU rewrite of 64-bit types has no case for ragged_dot")
@pytest.mark.parametrize("bias_dtype", [jnp.bfloat16, jnp.float32, jnp.float64])
def test_x64_router_bias_storage_survives_updates_and_restart(tmp_path, bias_dtype):
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives import Step
    from dew.objectives.lm import LMObjective
    from dew.objectives.routing import ExpertBalance
    with jax.enable_x64():
        model = CausalTransformer(vocab_size=8, emb_features=8, num_layers=1,
                                  num_heads=2, mlp_features=16, max_seq_len=8,
                                  mixture={"experts": 2, "top_k": 1, "bias": True})
        initial = nn.unbox(model.init(jax.random.PRNGKey(1), jnp.ones((1, 4), jnp.int32)))
        initial["moe"] = jax.tree.map(lambda x: x.astype(bias_dtype), initial["moe"])
        objective = LMObjective(model, 4, variables=initial, head_chunks=1,
                                balance=ExpertBalance(balance_rate=.02, aux_loss_alpha=.1, seq_aux=False))
        checkpoints = Checkpoints(str(tmp_path / "router"))
        def build():
            return Trainer(objective, optax.sgd(.01), key=jax.random.PRNGKey(2),
                           accumulation=2, checkpoints=checkpoints)
        trainer = build()
        state, _, _ = trainer.place()
        batch = {"text": jnp.ones((jax.device_count(), 5), jnp.int32)}
        _, aux = objective.loss(state.variables, batch, Step(state.microstep, state.key, state.variables))
        counts = jax.tree.map(np.asarray, aux.effects)
        assert all(x.dtype == np.int64 for x in jax.tree.leaves(counts))
        def expected_bias(bias, count):
            total = sum(int(x) for x in count)
            direction = np.array([np.sign(total - count.size * int(x)) for x in count])
            return (np.asarray(bias, np.float64) + .02 * direction).astype(bias.dtype)
        expected = jax.tree.map(expected_bias, state.variables["moe"], counts)
        step = trainer.compile(state, batch)
        actual = state
        for _ in range(2):
            actual, *_ = step(actual, batch)
        compare(actual.variables["moe"], expected, exact=True)
        checkpoints.save(2, actual, None, {"loss": 0.})
        for _ in range(2):
            actual, *_ = step(actual, batch)
        assert_resumed(checkpoints, build, batch, 2, actual)


def test_a_run_trains_a_bf16_release_in_float32_masters_unless_it_states_its_own():
    """A source loaded as bfloat16 (`param_dtype`, as a release's own storage reads) trains float32 masters,
    its every trainable leaf widened (`dew.state.drawn_in`, as MaxText's `weight_dtype`): a checkpoint's
    narrower storage says how it is read, not what a run trains in, and bfloat16 masters lose updates below
    their resolution. A run whose numerics store bfloat16 parameters trains in it. An adapter's
    frozen base stays as stored, its factors float32 (public change, 2026-12-03: a loaded base stayed as
    stored)."""
    from pathlib import Path

    from dew.batch import FROZEN
    from dew.interop.pretrained import Pretrained
    from dew.lora import LoRA
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, MeshSpec

    loaded = Pretrained.load(Path(__file__).parent / "fixtures" / "hf" / "llama-tiny", dtype="bfloat16",
                             param_dtype="bfloat16")
    floating = {leaf.dtype for leaf in jax.tree.leaves(loaded.variables["params"])
                if jnp.issubdtype(leaf.dtype, jnp.floating)}
    assert floating == {jnp.dtype(jnp.bfloat16)}, floating

    def started(model, variables, **settings):
        objective = LMObjective(model, 8, variables=variables, ema_decay=None)
        return Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), mesh=MeshSpec(),
                       layout=Layout(min_shard=2**30), **settings).initial_state()

    def stored(tree):
        return {leaf.dtype for leaf in jax.tree.leaves(tree) if jnp.issubdtype(leaf.dtype, jnp.floating)}

    unstated = started(loaded.model, loaded.variables)
    assert stored(unstated.variables["params"]) == {jnp.dtype(jnp.float32)}
    assert stored(unstated.opt_state) == {jnp.dtype(jnp.float32)}
    stated = started(loaded.model, loaded.variables, numerics=Numerics(Dtypes(params="bfloat16")))
    assert stored(stated.variables["params"]) == {jnp.dtype(jnp.bfloat16)}
    # A store a one-stage scanned run handed on (`StackView.stage_form`, its layers stacked by stage) is
    # loaded alike, read on its stored layers (`stored_layers`): every leaf of it widened too.
    from dew.nn.backbones.layer_names import stacked_rows
    from dew.nn.kernels import generation

    params = loaded.variables["params"]
    with generation.chosen(layer_scan="scanned"):
        (site,) = loaded.model.stage_sites({"params": params}, 1)
    staged = {**loaded.variables, "params": site.view.stage_form("params", dict(params), stacked_rows)}
    assert "stages" in staged["params"]
    assert stored(started(loaded.model, staged).variables["params"]) == {jnp.dtype(jnp.float32)}

    adapter = LoRA(rank=2, modules=("q_proj",)).apply(loaded.model, loaded.variables, key=0,
                                                      layouts=loaded.layouts)
    adapted = started(adapter.model, adapter.variables)
    assert stored(adapted.variables[FROZEN]) == {jnp.dtype(jnp.bfloat16)}
    assert stored(adapted.variables["params"]) == {jnp.dtype(jnp.float32)}
