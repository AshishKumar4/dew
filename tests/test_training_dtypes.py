"""Training and checkpoint precision against native Linen/Optax updates."""
import dataclasses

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


@pytest.mark.parametrize("parameter_kind", ["bfloat16", "mixed", "float64", "mixed64"])
def test_ema_storage_dtype_and_precision_survive_real_updates_and_restart(tmp_path, parameter_kind):
    with jax.enable_x64():
        exercise_updates_and_resume(tmp_path, parameter_kind, "mean", 2,
                                    ema_decay=jnp.array(.5, jnp.float32))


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
