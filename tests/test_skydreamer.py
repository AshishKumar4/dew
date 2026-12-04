"""SkyDreamer's race (`dew.rl.skydreamer`) held to the paper written out in float64 NumPy: the race's rewards
and ends over drawn flights on each track (Eq 1-2, Sec II-C), the frames of gates passed by, its starts
(Table III), the flight plan (Eq 12), the commands its actions are and their latency; the fisheye lens's
resampling (`dew.rl.hyperlux`); a world model reading proprioceptive entries beside its image; the
policy-mean smoothness term (Eq 11); and the recipe's chunk scheduling (`tools/skydreamer_race.py`)."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from dew.objectives.rl.dreamer import DreamerV3Objective, WorldModel


def axes_of(heading: float) -> tuple[np.ndarray, np.ndarray]:
    heading = math.radians(heading)
    return (np.asarray([math.cos(heading), math.sin(heading), 0.0]),
            np.asarray([-math.sin(heading), math.cos(heading), 0.0]))


def test_a_world_model_reads_its_proprioceptive_entries_beside_its_image():
    """A world model reading proprioceptive entries beside its image sets apart, in its posterior's
    log-probabilities, a drone's two steps that see the same image and differ in its plan alone, where one
    reading the image alone holds them alike; its agent acts on such steps, and its loss over windows of them,
    the posterior scanned over each, is finite."""
    from dew.objectives.base import Step

    proprio = (("rates", 3), ("plan", 5))
    shared = {"image": (16, 16, 3), "reads": "image", "deter": 32, "hidden": 8, "stoch": 4, "classes": 4,
              "units": 16, "conv_depth": 4}
    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, (16, 16, 3))
    seen = {"image": jnp.asarray(np.stack([image, image]), jnp.uint8),
            "rates": jnp.asarray([[0.1, 0.2, 0.3]] * 2), "plan": jnp.asarray([[0.0] * 5, [1.0] * 5])}
    step = {"observation": seen, "reward": jnp.zeros(2), "first": jnp.ones(2, bool),
            "last": jnp.zeros(2, bool), "terminal": jnp.zeros(2, bool)}
    windows = {"observation": {"image": jnp.asarray(rng.integers(0, 255, (2, 6, 16, 16, 3)), jnp.uint8),
                               "rates": jnp.asarray(rng.normal(size=(2, 6, 3))),
                               "plan": jnp.asarray(rng.normal(size=(2, 6, 5)))},
               "action": jnp.asarray(rng.uniform(-1, 1, (2, 6, 4))),
               "reward": jnp.asarray(rng.normal(size=(2, 6))),
               "first": jnp.zeros((2, 6), bool), "last": jnp.zeros((2, 6), bool),
               "terminal": jnp.zeros((2, 6), bool)}
    for reading, apart in ((proprio, True), ((), False)):
        objective = DreamerV3Objective(WorldModel(0, 4, proprio=reading, **shared), imagination=3)
        variables = objective.init(jax.random.key(0))
        bound = objective.model.bind(variables)
        # The first drone's row over two runs of the batch, its plan alone changed (the drones' plans
        # swapped): one program, shape and row position, where two rows of one batch may round apart on an
        # AVX2 host.
        posterior = [np.asarray(bound.posterior(jnp.zeros((2, 32)), bound.embed(bound.seen(observation))))[0]
                     for observation in (seen, {**seen, "plan": seen["plan"][::-1]})]
        assert (not np.array_equal(*posterior)) == apart
        acted, _, _ = objective.greedy(variables, step, jax.random.key(1), objective.memory(2))
        assert np.isfinite(np.asarray(acted)).all() and np.asarray(acted).shape == (2, 4)
        if reading:
            step_of = Step(jnp.zeros((), jnp.int32), jax.random.key(2), None)
            ratio, _ = objective.loss(variables, windows, step_of)
            assert np.isfinite(float(ratio.total))
