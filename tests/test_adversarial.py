"""LADD with ADD's distillation term: StyleGAN-T's head, one step against
the papers' equations on StyleGAN-T's heads (`tools/ladd_reference.py`),
each side's gradient from its own loss, and a run config over a saved
teacher."""

import dataclasses
import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from diffusion_stubs import batch_for
from diffusion_support import TanhLayer, images_of, saved_after_one_step
from flax import linen as nn
from model_support import attending
from reference_error import assert_as_exact, dew_path
from tool_support import run_from

from dew.config import ObjectiveConfig, TrainerConfig
from dew.config.diffusion import DiffusionRunConfig
from dew.diffusion.presets import Flow
from dew.inputs import TextCondition
from dew.nn.backbones import SimpleDiT
from dew.objectives.base import TEACHER, Step
from dew.objectives.diffusion import AdversarialDistillationObjective
from dew.objectives.diffusion.adversarial import Head
from dew.objectives.diffusion.objective import DISCRIMINATOR, SPECTRAL, DiffusionObjective
from dew.registry import ModelConfig
from dew.sampling import Consistency, Euler

HEAD = np.load(Path(__file__).resolve().parent / "fixtures" / "stylegan_t" / "head.npz")


def test_a_teachers_tokens_lie_on_the_images_own_patch_grid():
    """LADD reads a teacher's tokens on the image's patch grid, row by row: a 16x36 latent at patch 2 is
    8 rows of 18, where its 144 tokens were laid 12x12; a square image's grid stays square, and tokens no
    grid of square patches holds are refused."""
    from dew.objectives.diffusion.adversarial import patch_grid

    assert patch_grid((2, 16, 36, 4), 144) == (8, 18)
    assert patch_grid((2, 16, 16, 4), 64) == (8, 8)
    with pytest.raises(ValueError):
        patch_grid((2, 16, 36, 4), 100)


def test_a_consistency_walk_calls_its_student_at_the_steps_it_runs_alone():
    """rCM's backward simulation calls the student once a step it runs (`live`) and once for its sample,
    none at a step it does not, where every step ran it and discarded what it made."""
    from dew.objectives.diffusion.consistency import backward_simulation

    calls = []

    def student(x, t):
        jax.debug.callback(lambda: calls.append(1))
        return 0.5 * x + t[:, None]

    x_T = jax.random.normal(jax.random.key(0), (2, 3))
    times = jnp.asarray([[1.0, 0.5], [0.7, 0.9], [0.2, 0.1]])
    noises = jax.random.normal(jax.random.key(1), (3, 2, 3))
    walked = jax.jit(backward_simulation, static_argnums=0)(student, x_T, times, noises,
                                                            jnp.asarray([True, False, False]))
    jax.effects_barrier()
    assert len(calls) == 2 and walked.shape == x_T.shape


def test_a_one_step_consistency_distillation_trains_its_student_on_its_prediction_from_noise():
    """rCM's distillation at one simulation step (`max_simulation_steps=1`), its student trained every step:
    its DMD2 sample the student's prediction from noise alone, no draw walked, a finite loss and gradient
    where the walk read the first of the no draws it had."""
    from objective_cases import with_teacher

    objective, batch = with_teacher("rcm", max_simulation_steps=1, student_update_freq=1)
    variables = objective.initializer(jax.random.key(0))
    step = Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(7), ema=None)

    def loss(params):
        return objective.scalar_loss({**variables, "params": params}, batch, step)[0]

    value, grads = jax.jit(jax.value_and_grad(loss))(variables["params"])
    assert np.isfinite(value) and all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(grads))


def test_a_head_is_stylegan_ts_at_grid_height_one():
    """StyleGAN-T's DiscHead in training mode (tools/stylegan_t_reference.py)
    on 16 sequences of 12 tokens: LADD's 2D head over a grid of height one,
    with a (1, 9) kernel, from the same weights and spectral-norm vectors.
    Both run in float64, so the gap is a few roundings of O(1) logits."""
    with jax.enable_x64(new_val=True):
        def layer(name, *fields):
            return {field: jnp.asarray(HEAD[f"{name}.{field}"]) for field in fields}

        conv, norm = ("kernel", "bias"), ("weight", "bias")
        condition_width = HEAD["c"].shape[-1]
        params = {"block_0": {"conv": layer("main.0.0", *conv), "norm": layer("main.0.1", *norm)},
                  "block_1": {"conv": layer("main.1.fn.0", *conv), "norm": layer("main.1.fn.1", *norm)},
                  "cls": layer("cls", *conv),
                  "cmapper_weight": jnp.asarray(HEAD["cmapper.weight"]) * np.sqrt(condition_width),
                  "cmapper_bias": jnp.asarray(HEAD["cmapper.bias"])}
        spectral = {"block_0": {"conv": {"u": jnp.asarray(HEAD["main.0.0.u"])}},
                    "block_1": {"conv": {"u": jnp.asarray(HEAD["main.1.fn.0.u"])}},
                    "cls": {"u": jnp.asarray(HEAD["cls.u"])}}
        logits, updated = Head(kernel_size=(1, 9)).apply(
            {"params": params, SPECTRAL: spectral}, jnp.asarray(HEAD["x"]), jnp.asarray(HEAD["c"]),
            update=True, batch={}, mutable=[SPECTRAL])
        np.testing.assert_allclose(np.asarray(logits), HEAD["logits"], rtol=1e-10, atol=1e-12)
        assert not np.allclose(np.asarray(updated[SPECTRAL]["cls"]["u"]), HEAD["cls.u"])


@functools.cache
def generator():
    """tools/ladd_reference.py, whose seeded draw the recorded inputs are drawn again by, loaded as a
    script from its directory."""
    with run_from("ladd_reference", "tools") as module:
        return module


class Tokens(nn.Module):
    """`tools/ladd_reference.py`'s stand-in velocity network at Dew's model
    time (t times 1000): the sample as one token plus the time, two layers
    whose tokens the heads read, and a head back."""

    width: int

    @nn.compact
    def __call__(self, x, time):
        b = x.shape[0]
        flat = x.reshape(b, 1, -1)
        tokens = (flat @ self.param("embed", nn.initializers.zeros, (flat.shape[-1], self.width))
                  + (time / 1000).reshape(-1, 1, 1)
                  * self.param("time", nn.initializers.zeros, (self.width,)))
        layer_b = TanhLayer(name="layer_b")(TanhLayer(name="layer_a")(tokens))
        head = self.param("head", nn.initializers.zeros, (self.width, flat.shape[-1]))
        return (layer_b @ head).reshape(x.shape)


def ladd_step(dtype, inputs):
    """Dew's LADD objective at `dtype` on a seed's inputs (tools/ladd_reference.py's `draw`): the objective,
    its variables, the student's and the heads' parameters, the batch and the step reading the oracle's
    draws."""
    from dew.inputs import Field, InputSpec

    reference = generator()
    settings = reference.SETTINGS

    def tree(prefix):
        return jax.tree.map(lambda value: jnp.asarray(value, dtype), reference.nested(inputs, prefix))

    # Pixels at the step's precision, as a float64 run's are (`unit_range`).
    pixels = jnp.asarray(inputs["pixels"], dtype)
    layers = {name: {"kernel": tree("teacher")[name]} for name in ("layer_a", "layer_b")}
    task = AdversarialDistillationObjective(
        Tokens(settings["width"]), Flow()(), InputSpec(Field("image", pixels.shape[1:])),
        feature_layers=settings["layers"], student_times=settings["student_times"],
        renoise_times=tuple(settings["renoise_times"]), distillation_weight=settings["distillation_weight"],
        r1_weight=settings["r1_weight"], cmap_dim=settings["cmap_dim"], kernel_size=(1, 1),
        variables={TEACHER: {"params": tree("teacher") | layers}}, time_features=settings["time_features"],
        ema_decay=None)
    variables = {**task.init(jax.random.PRNGKey(0)), SPECTRAL: tree("initial")}
    student = tree("student") | {name: {"kernel": tree("student")[name]} for name in ("layer_a", "layer_b")}
    # The step reads the oracle's own draws (`Step.tape`): each row's student time, its noise, its
    # renoising level and noise.
    tape = {"student times": inputs["draws/indices"], "noise": jnp.asarray(inputs["draws/noise"], dtype),
            "renoise times": jnp.asarray(inputs["draws/level"], dtype),
            "renoise": jnp.asarray(inputs["draws/renoise"], dtype)}
    step = Step(step=jnp.asarray(0), key=jax.random.key(0), ema=None, tape=tape)
    return task, variables, {**student, DISCRIMINATOR: tree("heads")}, {"image": pixels}, step


def one_step(dtype, inputs) -> dict[str, jax.Array]:
    """Dew's LADD step at `dtype` on a seed's inputs (tools/ladd_reference.py's `draw`), what check 1
    judges of it (the generator's `judged`): its loss, every gradient and the kept `u`s."""
    from flax.traverse_util import flatten_dict

    reference = generator()
    task, variables, params, batch, step = ladd_step(dtype, inputs)

    def loss(params):
        return task.scalar_loss({**variables, "params": params}, batch, step)

    (value, aux), gradient = jax.value_and_grad(loss, has_aux=True)(params)
    flat = {"loss": value, **{f"grad/student/{name}": leaf["kernel"] if name.startswith("layer") else leaf
                              for name, leaf in gradient.items() if name != DISCRIMINATOR}}
    for prefix, held in (("grad/heads", gradient[DISCRIMINATOR]), ("spectral", aux.variables[SPECTRAL])):
        flat |= {f"{prefix}/{key}": leaf for key, leaf in flatten_dict(held, sep="/").items()}
    return reference.judged(flat, jnp.concatenate)


@pytest.fixture(scope="module")
@attending("xla")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("ladd")
    teacher = DiffusionRunConfig(
        model=ModelConfig(functools.partial(SimpleDiT, patch_size=2, emb_features=16,
                                            num_layers=2, num_heads=2, dtype="float32")),
        data=images_of("tfds://oxford_flowers102", 4), preset=Flow(), val_metrics=(),
        trainer=TrainerConfig(checkpoint_dir=str(root)),
        text=TextCondition(encoder="char_table", checkpoint="char_table"),
        objective=ObjectiveConfig(functools.partial(DiffusionObjective, solver=Euler(),
                                                    guidance=None, steps=2, ema_decay=None)))
    _, _, batch = saved_after_one_step(teacher, lambda task: batch_for(task, 4), root / "teacher", 1e-2,
                                       key=0)
    student = dataclasses.replace(teacher, teacher_run=str(root / "teacher"),
                                  objective=ObjectiveConfig(
                                      functools.partial(AdversarialDistillationObjective,
                                                        feature_layers=["dit_block_0", "dit_block_1"],
                                                        cmap_dim=8, kernel_size=[3, 3], solver=Consistency(),
                                                        steps=2, ema_decay=None)))
    return student, batch


def sided(task, variables, batch, step, names):
    """The gradient of `task`'s whole loss (`names` None) or of its parts `names` alone, each at the weight
    the whole gives it (R1's `r1_weight`), over `variables`' parameters."""
    def loss(tree):
        total, aux = task.loss({**variables, "params": tree}, batch, step)
        if names is None:
            return total.total
        return sum(aux.metrics[key] * (task.r1_weight if key == "r1" else 1) for key in names) * total.mass
    return jax.grad(loss)(variables["params"])


CRITIC, STUDENT = ("discriminator", "r1"), ("generator", "distillation")
"""The heads' losses and the student's, the whole loss their sum."""


@attending("xla")
def test_each_side_trains_on_its_own_loss_and_validation_advances_no_spectral_statistics(runs):
    """The heads take no gradient from the student's losses and the student none from the heads', exactly,
    and the heads' a nonzero one from theirs; the teacher is not a parameter (a configured run's
    objective). Its validation loss reads the heads' spectral statistics and advances none, where its
    training loss advances them: one task built and drawn for both."""
    config, batch = runs
    task = config.build()
    assert isinstance(task, AdversarialDistillationObjective)
    variables = task.init(jax.random.key(1))
    assert TEACHER not in variables["params"]
    step = Step(jnp.asarray(0), jax.random.key(2), None)
    _, aux = task.validation_loss(variables, batch, step)
    _, trained = task.loss(variables, batch, step)
    # The heads' spectral norms enter the discriminator's hinge; the total hides them, the generator's
    # hinge on the same scores cancelling the discriminator's fake term wherever both are linear.
    assert aux.metrics["discriminator"] != trained.metrics["discriminator"]
    assert aux.variables is None
    assert any(not np.array_equal(before, after) for before, after in zip(
        jax.tree.leaves(variables[SPECTRAL]), jax.tree.leaves(trained.variables[SPECTRAL]), strict=True))
    # One program a part, not each of the model's operations dispatched alone (332 compiles, row 7664).
    critic, student = (jax.jit(functools.partial(sided, task, names=names))(variables, batch, step)
                       for names in (CRITIC, STUDENT))
    assert all(not np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(student[DISCRIMINATOR]))
    for name in critic:
        if name != DISCRIMINATOR:
            assert all(not np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(critic[name]))
    assert float(sum(jnp.abs(leaf).sum() for leaf in jax.tree.leaves(critic[DISCRIMINATOR]))) > 0

SIDED_SEEDS = 8
"""Check 1's declared seeds for the whole loss's gradient against each side's, sized paired by `seeds_for`
on armada."""


def test_each_sides_gradient_is_the_whole_losss_there():
    """The whole loss's gradient in the heads' parameters on par with the heads' losses' alone, and in the
    student's with the student's losses' alone (check 1, the whole loss in float64 the truth), on the LADD
    step's drawn inputs (`ladd_step`): two programs summing one gradient, the other side's terms exactly
    zero (`test_each_side_trains_on_its_own_loss_and_validation_advances_no_spectral_statistics`)."""
    def split(gradient):
        return {"heads": gradient[DISCRIMINATOR],
                "student": {name: leaf for name, leaf in gradient.items() if name != DISCRIMINATOR}}

    def whole(dtype):
        def run(inputs):
            task, variables, params, batch, step = ladd_step(dtype, inputs)
            return split(sided(task, {**variables, "params": params}, batch, step, None))
        return run

    def sides(inputs):
        task, variables, params, batch, step = ladd_step(jnp.float32, inputs)
        held = {**variables, "params": params}
        heads, student = (split(sided(task, held, batch, step, names)) for names in (CRITIC, STUDENT))
        return {"heads": heads["heads"], "student": student["student"]}

    # An invariance claim: the reference is Dew's own loss summed by side (`dew_path`), the arm the whole
    # loss, no reference written apart from Dew to compile as written.
    assert_as_exact(jax.jit(whole(jnp.float32)), dew_path(jax.jit(sides)),
                    lambda seed: (generator().draw(seed),),
                    "the whole loss's gradient against each side's", seeds=SIDED_SEEDS,
                    truth_fn=whole(jnp.float64))
