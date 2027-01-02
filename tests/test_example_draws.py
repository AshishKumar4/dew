"""Each example's draws are its own (`dew.objectives.base.Step.sample`): keyed by its place among the
update's examples, which the trainer's batches carry (`dew.training.distributed.marked`), so a record
draws alike however the update is split, pooled or read by several processes, and roles the update
gives a count of its examples go by place too."""

import jax
import jax.numpy as jnp
import numpy as np
from reference_error import as_given, assert_as_exact, dew_path

from dew.diffusion import presets
from dew.inputs import CharTable, Condition, Field, InputSpec
from dew.nn.backbones import SimpleDiT
from dew.objectives.base import Step
from dew.objectives.diffusion.few_step import MeanFlowObjective, ShortcutObjective

UPDATE = jax.random.key(11)


def few_step(kind, **fields):
    model = SimpleDiT(patch_size=2, emb_features=16, num_layers=1, num_heads=2, mlp_ratio=1, interval=True)
    inputs = InputSpec(Field("image", (4, 4, 3)),
                       {"textcontext": Condition(CharTable.from_pretrained("char_table"))})
    if kind == "meanflow":
        return MeanFlowObjective(model, presets.MeanFlow()(), inputs, ema_decay=None,
                                 unconditional_prob=0.5, **fields)
    return ShortcutObjective(model, presets.Shortcut()(), inputs, ema_decay=None, sections=4,
                             bootstrap_every=4, unconditional_prob=0.5, **fields)


HALVES_ROWS, HALVES_SEEDS = 32, 128
"""Check 1's declared seeds for MeanFlow's update read as two halves of 32 rows, sized by `seeds_for`
on armada. A shortcut model's loss is not held so: its float32 total against float64, compared with
itself over disjoint seeds, resolves no ratio within 512 seeds at 8, 32 or 64 rows; its targets are,
each example's a unit (`SHORTCUT_SEEDS`)."""


def halves_case(kind):
    """A few-step objective of `kind`, its float64 twin, a batch of HALVES_ROWS images and captions,
    and the draw of its weights check 1 reads: each seed's normal weights, 0.3 a unit."""
    import copy

    objective = few_step(kind)
    twin = copy.copy(objective)
    twin.substitute([objective.model.clone(dtype=jnp.float64)])
    initial = objective.init(jax.random.PRNGKey(0))
    leaves, tree = jax.tree.flatten(initial["params"])
    images = jax.random.randint(jax.random.PRNGKey(1), (HALVES_ROWS, 4, 4, 3), 0, 256)
    batch = {"image": np.asarray(images, np.uint8),
             **objective.inputs.tokenize([str(row) for row in range(HALVES_ROWS)])}

    def draw(seed):
        keys = jax.random.split(jax.random.PRNGKey(seed), len(leaves))
        return ({**initial, "params": jax.tree.unflatten(tree, [
            0.3 * jax.random.normal(key, leaf.shape) for key, leaf in zip(keys, leaves, strict=True)])},)

    return objective, twin, batch, draw


def test_a_meanflow_update_read_as_halves_is_on_par_with_its_whole_batch():
    """The halves' summed losses, each example at its own draws and role, are on par with the whole
    batch's over drawn weights (check 1), its float64 replay the truth: the outcome the recorded draws
    and roles above feed."""
    from float64_replay import float64_replay

    objective, _, batch, draw = halves_case("meanflow")
    rows = HALVES_ROWS

    def summed(objective, part: slice):
        step = Step(jnp.asarray(0), jax.random.key(2), None, example_key=UPDATE,
                    example_index=jnp.asarray(np.arange(rows)[part], jnp.int32), example_count=rows)
        rows_of = jax.tree.map(lambda value: value[part], batch)
        return jax.jit(lambda variables: objective.loss(variables, rows_of, step)[0].total)

    first, second = summed(objective, slice(0, rows // 2)), summed(objective, slice(rows // 2, rows))

    @as_given
    def halves(variables):
        return np.asarray(first(variables)) + np.asarray(second(variables))

    # The truth is the whole batch's update replayed in float64 (`float64_replay`): its noise and times the
    # same draws' bits, each computed from them in float64, which a float64 twin would draw otherwise; its
    # replay compiled once, which eager took 106 of the test's 122 s over its seeds (row 11723).
    whole = summed(objective, slice(0, rows))
    assert_as_exact(halves, dew_path(whole), draw, "meanflow halves", seeds=HALVES_SEEDS,
                    truth_fn=float64_replay(whole, compiled=True))




def test_a_shortcut_update_read_as_halves_runs_its_teacher_over_its_bootstrapping_rows_alone():
    """A shortcut model's update of 32 examples, its first 8 bootstrapping (one in `bootstrap_every`, 4),
    read as halves: the teacher takes its two half steps over the first half's 8 such rows alone, and none
    over the second half, which holds none of them, where each half ran both over all its 16 rows."""
    from flax import linen as nn

    objective = few_step("shortcut")
    variables = objective.init(jax.random.PRNGKey(0))
    rows = HALVES_ROWS
    images = jax.random.randint(jax.random.PRNGKey(1), (rows, 4, 4, 3), 0, 256)
    batch = {"image": np.asarray(images, np.uint8),
             **objective.inputs.tokenize([str(row) for row in range(rows)])}
    passes = []

    def counted(next_fun, args, kwargs, context):
        root = context.method_name == "__call__" and context.module.scope.path == ()
        if root and isinstance(context.module, SimpleDiT):
            width = args[0].shape[0]
            jax.debug.callback(lambda: passes.append(width))
        return next_fun(*args, **kwargs)

    def read(part: slice) -> list[int]:
        step = Step(jnp.asarray(0), jax.random.key(2), None, example_key=UPDATE,
                    example_index=jnp.asarray(np.arange(rows)[part], jnp.int32), example_count=rows)
        rows_of = jax.tree.map(lambda value: value[part], batch)
        passes.clear()
        with nn.intercept_methods(counted):
            total = jax.jit(lambda variables: objective.loss(variables, rows_of, step)[0].total)(variables)
            jax.block_until_ready(total)
        return sorted(passes)

    assert read(slice(0, rows // 2)) == [8, 8, 16]
    assert read(slice(rows // 2, rows)) == [16]
