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
from diffusion_support import as_a_step, float64_gradient, moved_weights, objective_gradient
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from model_support import attending
from reference_error import as_given, assert_as_exact, stacked_on_host
from safetensors.numpy import load_file

from dew import Trainer
from dew.checkpoints import Checkpoints
from dew.data.dataset import Loader
from dew.interop import Pretrained
from dew.interop.diffusion_gemma import translate_weights
from dew.objectives.base import Step
from dew.objectives.diffusion.block import BlockDiffusionObjective
from dew.optim import scale_by_qk_clip
from dew.training import MeshSpec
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


def trainer_update(obj, batch, run_key, optimizer):
    """The trainer's first step under `optimizer` of a variables tree on one device, compiled once
    over batches of `batch`'s shapes (`stepped`, its stepped state), the step's draws
    (`example_fields`) and the trainer. One device holds the comparison to the trainer's composition
    of the update; its layouts are the parallelism matrix's."""
    trainer = Trainer(obj, optimizer, key=run_key, split=1)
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


UPDATE_SEEDS = {"text": 512, "image": 512}
"""Check 1's declared seeds for the trainer's gradient of each SFT model, sized paired (`seeds_for` with
the trainer's step as `dew_fn`). Over draws of `STACKED` examples under FP32 sums the text model's sized at
512 (sf-size-2469k at d6d809517, 762 s on one core), and the image model's at 512 too, passing whole
(sf-size-2469l at a95158863, 4463 s on one core), drawn as armada's map tasks and judged pooled
(`reference_error.DRAWS`, ledger 2469). Before those, the text model's, over drawn batches (`varied`),
was the most of three platforms': its two arms took bitwise the same gradient at every draw on JAX 0.11's
and 0.12's CPU and on an A100, and each sized it at 8 (run-tests sf-1546v-paired-main-c464b5df0 and
sf-1546v-paired-jax012-f65f56d57, node receipts SF-1546v-a100). Its error is heavy-tailed, alike in
both arms: four draws of 320 held at most 72% of a leaf's pooled error on 0.11, 87% on 0.12 and 86% on
the A100 (sf-1546v-tail-main-c464b5df0, sf-1546v-tail-jax012-f65f56d57), so the reference against
itself does not resolve within 4096 seeds and the paired count is the site's (ledger 1546)."""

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


STACKED = 32
"""The examples each draw of the trainer's gradient stacks (`stacked`), each its own weights and batch: a
norm's scale or a layer's scalar sums its gradient over every token, one value an example, whose error
is one Gaussian a draw, its log squared error spread pi / sqrt(2) wide, so two arms' ratio of it is a
Cauchy no count of draws within MOST_SEEDS resolves (ledger 2469: 2.17 to 2.31 measured,
tmp/Gate/sizing/noise-2469.json). Stacked, every leaf holds a row an example, its error a draw's mean
of them, paired example by example (`assert_as_exact`'s `examples`), each draw's median spread inside
the gate's 0.40. Each example keeps the site's geometry, its rows and shapes."""


def stacked(fn, *, given: bool = False):
    """`fn(values, rows)` over a draw's stacked examples (`STACKED`): each example's leaves stacked as rows
    of one, as the gate reads a draw. A `given` arm stays one the gate runs as given (`as_given`)."""
    @as_given
    def each(examples):
        return stacked_on_host([fn(*example) for example in examples])

    return as_given(each) if given else each


def assert_the_objectives_gradient(obj, twin, batch, run_key, variables, seeds: int, batches=None):
    """The trainer's update is the objective's at the step's draws (check 1), over draws of `STACKED`
    examples each. The gradient its step takes, which sgd with a momentum of zero keeps as its trace, is on
    par with the objective's own over drawn weights, and over drawn batches of `batch`'s shapes where
    `batches(seed)` draws them, `twin`, the objective over its model in float64, at the same draws the
    truth; they are two programs, which round otherwise, the objective's compiled with the step's compiler
    options (`as_a_step`). The gradients are compared as they are, not through an update applied to the
    weights, whose rounding at the weights' magnitude would swamp theirs; at each draw the step's weights
    are then sgd(1)'s rule of that trace to the bit, the weights less the trace in float32, so the update
    applies the gradient it holds. The run's own path takes it too
    (`assert_the_runs_path_takes_the_trainers_update`)."""
    drawn = (lambda seed: batch) if batches is None else batches
    stepped, step, trainer = trainer_update(obj, drawn(0), run_key, optax.sgd(1.0, momentum=0.0))
    weights = moved_weights(variables)

    def draw(seed):
        return (tuple((*weights(seed * STACKED + index), drawn(seed * STACKED + index))
                      for index in range(STACKED)),)

    def trace(state):
        return jax.tree.map(np.asarray, optax.tree_utils.tree_get(state.opt_state, "trace"))

    @as_given
    def trained(examples):
        states = [stepped(values, rows) for values, rows in examples]
        # sgd(1)'s rule to the bit at each draw's first example: every example steps through the one
        # compiled program, so each draw checks it once.
        (values, _), state = examples[0], states[0]
        rule = jax.tree.map(lambda before, gradient: (np.asarray(before) - gradient).astype(np.float32),
                            values["params"], trace(state))
        assert_tree_equal(jax.tree.map(np.asarray, state.variables["params"]), rule)
        return stacked_on_host([trace(state) for state in states])

    gradient = as_a_step(trainer, variables, drawn(0),
                         lambda values, rows: objective_gradient(obj, values, rows, step))
    # The producer marks its options-bearing jit as given, so the gate never nests it (row 1800).
    assert gradient.as_given
    assert_as_exact(trained, stacked(gradient, given=True), draw, "trainer update",
                    seeds=seeds, truth_fn=stacked(float64_gradient(twin, step)), examples=True)


def assert_the_runs_path_takes_the_trainers_update(obj, batch, data, run_key, variables):
    """The run's own path, its loader, plan and marked rows, takes the trainer's own update on one
    device, to the bit: the same program on the same values."""
    taken, _, _ = trainer_update(obj, batch, run_key, optax.sgd(0.001))
    solo = Trainer(obj, optax.sgd(0.001), key=run_key)
    solo.device_mesh = MeshSpec().build(jax.devices()[:1])
    assert_tree_equal(solo.fit(data, steps=1, log_every=1).variables["params"],
                      jax.tree.map(np.asarray, taken(variables).variables["params"]))


def assert_tree_equal(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for (path, left), right in zip(jax.tree_util.tree_leaves_with_path(actual), jax.tree.leaves(expected),
                                   strict=True):
        np.testing.assert_array_equal(left, np.asarray(right), err_msg=jax.tree_util.keystr(path))


def assert_tree_close(actual, expected, tolerance):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(left, right, atol=tolerance, rtol=0)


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
@pytest.mark.check1_shards(seeds=512, per_task=80)
def test_a_text_sft_trainers_gradient_is_the_objectives(source):
    """The text SFT trainer's gradient is the objective's at the step's draws over drawn batches
    (`varied`), the float64 twin of the loaded fixture the truth (`assert_the_objectives_gradient`)."""
    obj, batch, _, run_key, variables = text_run(source)
    with jax.enable_x64(new_val=True):
        wide = objective(Pretrained.load(FIXTURE, dtype="float64", max_seq_len=32))
    assert_the_objectives_gradient(obj, wide, batch, run_key, variables, UPDATE_SEEDS["text"],
                                   batches=varied(batch, UPDATE_ROWS))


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
    assert_tree_close(resumed.variables, direct.variables, 0)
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
