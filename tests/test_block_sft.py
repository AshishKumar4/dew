"""Google's actual full-response DiffusionGemma SFT as a committed numerical reference.

Both canvases are evaluated. Row zero selects its second, two-token canvas;
row one selects its first, three-token canvas. Encoder target supports also
differ. The self-conditioning draw enables row zero and disables row one.
"""

import math
from dataclasses import replace
from pathlib import Path

import grain.python as grain
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from diffusion_support import moved_weights, objective_gradient
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from model_support import attending
from reference_error import assert_computes_the_oracle, widened
from safetensors.numpy import load_file

from dew import Trainer
from dew.checkpoints import Checkpoints
from dew.data.dataset import Loader
from dew.interop import Pretrained
from dew.interop.diffusion_gemma import translate_weights
from dew.objectives.base import Step
from dew.objectives.diffusion.block import BlockDiffusionObjective
from dew.optim import scale_by_qk_clip
from dew.training import MeshSpec, TrainerAdvanced
from dew.training.transaction import example_fields

FIXTURE = Path(__file__).resolve().parent / "fixtures/hf/diffusion-gemma-sft"
REFERENCES = FIXTURE / "reference"


@pytest.fixture(scope="module")
@attending("xla")
def source():
    return loaded_source()


def loaded_source():
    """The SFT fixture's model, batch, the reference's own draws on a step, and its recorded values."""
    loaded = Pretrained.load(FIXTURE, dtype="float32", max_seq_len=32)
    with np.load(FIXTURE / "reference.npz") as arrays:
        reference = {name: arrays[name] for name in arrays.files}
    batch = {"text": reference["tokens"], "canvas_mask": reference["canvas_mask"],
             "encoder_target_mask": reference["encoder_target_mask"]}
    # The step reads the reference's own draws by name (`Step.tape`): each row's corrupted canvas, the
    # canvas it scores and whether it conditions on its first pass, which row zero does and row one not.
    rows, length = reference["noisy"].shape[:2]
    selected = reference["selected_mask"][..., 0].reshape(rows, 2, length // 2).any(-1).argmax(-1)
    tape = {"noised input": jnp.asarray(reference["noisy"][..., 0]), "canvas": jnp.asarray(selected),
            "self conditioning": jnp.asarray([True, False])}
    step = Step(step=jnp.asarray(0, jnp.int32), key=jax.random.wrap_key_data(reference["step_key"]), ema=None,
                tape=tape)
    return loaded, batch, step, reference


def objective(loaded, *, variables=None, **kwargs):
    values = loaded.variables if variables is None else variables
    return BlockDiffusionObjective(loaded.model, prompt_length=4, num_canvases=2,
                                   variables=values, **kwargs)


def reference_variables(loaded, name):
    values, _ = translate_weights(load_file(str(REFERENCES / name)), loaded.config)
    return nn.unbox(objective(loaded, variables=values).init(jax.random.key(0)))


def trainer_update(obj, batch, run_key, optimizer, advanced: TrainerAdvanced | None = None):
    """The trainer's first step under `optimizer` (and `advanced`'s options) of a variables tree on one
    device, compiled once over batches of `batch`'s shapes (`stepped`, its stepped state), the step's draws
    (`example_fields`) and the trainer. One device holds the comparison to the trainer's composition
    of the update; its layouts are the parallelism matrix's."""
    trainer = Trainer(obj, optimizer, key=run_key, split=1, advanced=advanced)
    trainer.device_mesh = MeshSpec().build(jax.devices()[:1])
    initial = trainer.initial_state()
    step = Step(jnp.asarray(0, jnp.int32), jax.random.fold_in(initial.key, 0), None,
                **example_fields(initial, 0, 1, batch))
    run = trainer.compile(jax.tree.map(jnp.copy, initial), batch)
    # One program copies a tree, so an example's copies are one dispatch, not one a leaf.
    copied = jax.jit(lambda tree: jax.tree.map(jnp.copy, tree))

    def stepped(values, rows=batch):
        # The step consumes its state: it steps copies.
        state = copied(initial).replace(variables=copied(values))
        state, *_ = run(state, rows)
        return state

    return stepped, step, trainer


UPDATE_ROWS = 8
"""Rows of each drawn text batch (`varied`)."""


def varied(batch, rows: int):
    """`batches(seed)` of `rows` rows of `batch`'s layouts, tiled, each real token (not the pad, 0)
    drawn afresh from the fixture's 32-token vocabulary at every seed, the masks the layouts' own: each
    draw's update then averages over conditioning of its own. Over the fixture's one batch, four
    weight draws of 320 carried 83 to 97% of each arm's pooled error at the attention leaves, the same
    draws in both arms, and its truth moved smoothly with the weights there, about 500 times their
    relative noise, as at the other draws (ledger 1546)."""
    tiled = jax.tree.map(lambda value: np.concatenate([np.asarray(value)] * (rows // len(value)), axis=0),
                         batch)

    def drawn(seed):
        tokens = np.asarray(tiled["text"])
        fresh = np.random.default_rng([seed, rows]).integers(1, 32, tokens.shape, dtype=tokens.dtype)
        return {**tiled, "text": np.where(tokens != 0, fresh, tokens)}

    return drawn


def assert_the_objectives_gradient(twin, batch, run_key, variables, batches):
    """The trainer's update is the objective's gradient at the step's draws, over drawn weights and over
    batches of `batch`'s shapes `batches(seed)` draws: the two run in float64, the step over `twin` (the
    objective over its model in float64), the gradient its step takes, which sgd with a momentum of zero
    keeps as its trace, within float64's rounding of the objective's own (`assert_computes_the_oracle`),
    where any difference of function (a draw, a mask, a scale the step takes otherwise) moves it by orders
    more; and the step's weights sgd(1)'s rule of that trace to the bit. Its float32 rounding is the
    step's own, which the transactions' check-1 witnesses hold."""
    with jax.enable_x64(new_val=True):
        stepped, step, _ = trainer_update(twin, widened(batch), run_key, optax.sgd(1.0, momentum=0.0),
                                          TrainerAdvanced(param_dtype="float64"))
        weights = moved_weights(widened(variables))
        gradient = jax.jit(lambda values, rows: objective_gradient(twin, values, rows, step))
        for seed in range(GRADIENT_DRAWS):
            (values,), drawn = weights(seed), widened(batches(seed))
            state = stepped(values, drawn)
            trace = jax.tree.map(np.asarray, optax.tree_utils.tree_get(state.opt_state, "trace"))
            truth = jax.tree.map(np.asarray, gradient(values, drawn))
            leaves = zip(jax.tree_util.tree_leaves_with_path(trace), jax.tree.leaves(truth), strict=True)
            for (path, taken), true in leaves:
                assert_computes_the_oracle(taken, true, f"the update at {jax.tree_util.keystr(path)}",
                                           roundings=GRADIENT_ROUNDINGS)
            assert_tree_equal(jax.tree.map(np.asarray, state.variables["params"]),
                              jax.tree.map(lambda before, gradient: np.asarray(before) - gradient,
                                           values["params"], trace))


GRADIENT_DRAWS = 4
"""The drawn weights and batches the trainer's float64 update is held to the objective's at: one function
or another is decided at the first, a difference of function orders past float64's rounding."""

GRADIENT_ROUNDINGS = 4096
"""The longest chain of float64 roundings a gradient leaf of the fixture's model goes through, generously:
its sums over tokens, features and layers."""


def assert_tree_equal(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for (path, left), right in zip(jax.tree_util.tree_leaves_with_path(actual), jax.tree.leaves(expected),
                                   strict=True):
        np.testing.assert_array_equal(left, np.asarray(right), err_msg=jax.tree_util.keystr(path))


def dataset(batch):
    rows = next(iter(batch.values())).shape[0]
    records = [{name: value[row] for name, value in batch.items()} for row in range(rows)]
    stream = grain.MapDataset.source(records).repeat().to_iter_dataset().batch(rows, drop_remainder=True)
    return Loader(train=lambda partition: iter(stream), val=None, records=rows, batch=rows)


def text_run(source):
    """The text SFT run's objective, its batch tiled to a multiple of the devices, its data, key and drawn
    start."""
    loaded, original_batch, _, reference = source
    rows = math.lcm(2, jax.device_count())
    batch = jax.tree.map(lambda value: np.concatenate([value] * (rows // 2), axis=0), original_batch)
    obj = objective(loaded)
    variables = jax.tree.map(jnp.asarray, nn.unbox(obj.init(jax.random.key(0))))
    return obj, batch, dataset(batch), jax.random.key(int(reference["run_seed"])), variables


@attending("xla")
def test_a_text_sft_trainers_gradient_is_the_objectives(source):
    """The text SFT trainer's update is the objective's gradient at the step's draws over drawn weights and
    batches (`varied`), both over the loaded fixture's float64 twin (`assert_the_objectives_gradient`)."""
    _, batch, _, run_key, variables = text_run(source)
    with jax.enable_x64(new_val=True):
        wide = objective(Pretrained.load(FIXTURE, dtype="float64", max_seq_len=32))
    assert_the_objectives_gradient(wide, batch, run_key, variables, varied(batch, UPDATE_ROWS))


@attending("xla")
def test_real_trainer_update_and_checkpoint_resume(source, tmp_path):
    loaded = source[0]
    obj, _, data, run_key, _ = text_run(source)
    trainer = Trainer(obj, optax.sgd(0.001), key=run_key, checkpoints=Checkpoints(str(tmp_path / "run")))
    updated = trainer.fit(data, steps=1, checkpoint_every=1, log_every=1)
    # Google's dense text-only model: transformers' DiffusionGemmaForBlockDiffusion
    # builds experts and a vision tower, so no published implementation reads
    # this layout, and the export is refused rather than written.
    with pytest.raises(ValueError):
        replace(loaded, model=obj.model).save(tmp_path / "published", variables=updated.variables)
    assert not (tmp_path / "published").exists()

    resumed = Trainer(obj, optax.sgd(0.001), key=run_key,
                      checkpoints=Checkpoints(str(tmp_path / "run"))).fit(
                          data, steps=2, checkpoint_every=1, log_every=1)
    direct = Trainer(obj, optax.sgd(0.001), key=run_key).fit(data, steps=2, log_every=1)
    assert_tree_equal(resumed.variables, direct.variables)
    assert int(resumed.updates) == 2


def merged(passes):
    """The union by module path of several passes' `qk` trees, in NumPy: a path more than one pass sowed
    holds each pass's calls after the last's, which the clip reads at their largest (row 7909), and a path
    one pass sowed holds what it sowed."""
    found: dict[tuple, tuple] = {}
    for tree in passes:
        for path, sown in flatten_dict(tree).items():
            found[path] = (*found.get(path, ()), *(np.asarray(call) for call in sown))
    return unflatten_dict(found)


def peaks(tree):
    """The per-layer `[rows, heads]` maxima of a `qk` tree, past the layers' geometry scalars."""
    return [leaf for leaf in jax.tree.leaves(tree) if leaf.ndim == 2]


def qk_clip(limit):
    """sgd(0) then `limit`'s QK-Clip: the step's own update is zero, so what it moves is the clip alone."""
    return optax.chain(optax.sgd(0.0), scale_by_qk_clip(limit))
