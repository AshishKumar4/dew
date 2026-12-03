"""DiLoCo (row 876): replica groups each training an inner copy of the model, every few updates averaged
into the outer model by an outer optimizer. What is asserted is the algorithm's arithmetic against an
independent float64 reference, its limits (one replica, one inner update), where the replicas and their
rows live, and that a resumed run restores each replica exactly."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optax
from affine_run import BATCH, FEATURES, Counting, dataset
from flax import linen as nn

from dew.objectives.base import Aux, EMASpec, Objective, Ratio, Weighted
from dew.training import Checkpoints, DiLoCo, Layout, MeshSpec, Trainer, TrainerAdvanced

RATE, OUTER_RATE, MOMENTUM = 0.05, 0.7, 0.9


class Affine64(nn.Module):
    @nn.compact
    def __call__(self, x):
        return nn.Dense(2, dtype=jnp.float64, param_dtype=jnp.float64)(x.astype(jnp.float64))


class Regression64(Objective):
    """Squared error of a float64 affine map against `2 * x[:, :2]`; `noisy`, its inputs perturbed by the
    step's draw, so a step's key shows in its gradient; `scaled`, its error times a batch scalar;
    `weighted`, its error a `Weighted` of one term, statistics a window replays rather than pools;
    `rowwise`, its statistics each row's error and count, which add over a window and its own reduction
    divides; `drawn`, beside them the update's draws of a value an example (`Step.sample_update`), one an
    example of the whole update, which its reduction leaves aside."""

    def __init__(self, *, noisy: bool = False, scaled: bool = False, weighted: bool = False,
                 rowwise: bool = False, drawn: bool = False):
        self.model, self.noisy, self.scaled, self.weighted = Affine64(), noisy, scaled, weighted
        self.rowwise, self.drawn = rowwise or drawn, drawn

    def reduce_loss(self, stats):
        if self.rowwise:
            return jnp.sum(stats[0]) / jnp.sum(stats[1]), jnp.asarray(a=True)
        return super().reduce_loss(stats)

    def fresh_variables(self, key, held):
        return self.model.init(key, jnp.zeros((1, FEATURES)))

    def loss(self, variables, batch, step):
        x = batch["x"]
        if self.noisy:
            x = x + 0.1 * jax.random.normal(step.key, x.shape, x.dtype)
        squares = (self.model.apply(variables, x) - batch["y"]) ** 2
        if self.rowwise:
            count = jnp.ones(squares.shape[:1], squares.dtype)
            if not self.drawn:
                return (jnp.mean(squares, axis=-1), count), Aux({})
            update = step.sample_update("weight", jax.random.uniform, (), dtype=squares.dtype,
                                        rows=squares.shape[0])
            return (jnp.mean(squares, axis=-1), count, update), Aux({})
        if self.weighted:
            term = Ratio(jnp.sum(squares), jnp.asarray(squares.size, squares.dtype))
            return Weighted((term,), (1.0,)), Aux({})
        return jnp.mean(squares) * (batch["weight"] if self.scaled else 1.0), Aux({})


def trainer(replicas: int, *, diloco: DiLoCo | None = None, optimizer=None, path=None, objective=None,
            advanced=None, **options) -> Trainer:
    return Trainer(Regression64() if objective is None else objective, optax.sgd(RATE) if optimizer is None
                   else optimizer, key=jax.random.key(0),
                   advanced=dataclasses.replace(advanced or TrainerAdvanced(), layout=Layout(min_shard=1,
                                                                                             tolerance=1.0),
                                                diloco=diloco),
                   mesh=MeshSpec(diloco=replicas).build(jax.devices()[:replicas]),
                   checkpoints=None if path is None else Checkpoints(str(path)), **options)


def params(tree) -> np.ndarray:
    """A Dense's kernel and bias as one float64 vector, in that order."""
    dense = tree["Dense_0"]
    return np.concatenate([np.ravel(np.asarray(dense[name], np.float64)) for name in ("kernel", "bias")])


def reference(initial: dict, steps: int, replicas: int, every: int, inner_momentum: float,
              accumulation: int = 1) -> np.ndarray:
    """DiLoCo in NumPy float64 (Douillard et al., 2023, Algorithm 1): each replica takes `every` steps of
    SGD with momentum on its contiguous share of each batch's rows from the outer parameters, the outer
    gradient is the outer parameters less the replicas' mean, and the outer step is Nesterov SGD; with
    `accumulation`, each inner update the mean of that many steps' gradients, and `every` counts updates."""
    kernel, bias = np.asarray(initial["kernel"], np.float64), np.asarray(initial["bias"], np.float64)
    outer = np.concatenate([kernel.ravel(), bias.ravel()])
    outer_momentum = np.zeros_like(outer)
    inner = [outer.copy() for _ in range(replicas)]
    inner_velocity = [np.zeros_like(outer) for _ in range(replicas)]
    source = Counting()
    pooled = [np.zeros_like(outer) for _ in range(replicas)]
    for step in range(steps):
        batch = next(source)
        x, y = batch["x"].astype(np.float64), batch["y"].astype(np.float64)
        share = BATCH // replicas
        for replica in range(replicas):
            rows = slice(replica * share, (replica + 1) * share)
            w = inner[replica][:FEATURES * 2].reshape(FEATURES, 2)
            b = inner[replica][FEATURES * 2:]
            residual = x[rows] @ w + b - y[rows]
            scale = 2 / residual.size
            pooled[replica] += np.concatenate([(scale * x[rows].T @ residual).ravel(),
                                               scale * residual.sum(0)])
            if (step + 1) % accumulation:
                continue
            gradient, pooled[replica] = pooled[replica] / accumulation, np.zeros_like(outer)
            inner_velocity[replica] = inner_momentum * inner_velocity[replica] + gradient
            inner[replica] = inner[replica] - RATE * inner_velocity[replica]
        if (step + 1) % (every * accumulation) == 0:
            delta = outer - np.mean(inner, axis=0)
            outer_momentum = MOMENTUM * outer_momentum + delta
            outer = outer - OUTER_RATE * (delta + MOMENTUM * outer_momentum)
            inner = [outer.copy() for _ in range(replicas)]
    return outer


def test_a_single_replica_diloco_run_between_syncs_trains_as_a_plain_run():
    """One replica between syncs takes the plain run's steps, its draws among them: its inner parameters
    and optimizer state after three steps of a loss its key perturbs, no sync among them, are the plain
    run's to the bit."""
    with jax.enable_x64(new_val=True):
        noisy = Regression64(noisy=True)
        diloco = trainer(1, diloco=DiLoCo(every=8), optimizer=optax.adam(RATE), objective=noisy).fit(
            dataset(), steps=3)
        plain = trainer(1, optimizer=optax.adam(RATE), objective=Regression64(noisy=True)).fit(dataset(),
                                                                                              steps=3)
    for field in ("variables", "opt_state"):
        for mine, theirs in zip(jax.tree.leaves(getattr(diloco.inner, field)),
                                jax.tree.leaves(getattr(plain, field)), strict=True):
            np.testing.assert_array_equal(np.asarray(mine)[0], np.asarray(theirs), err_msg=field)


class Tabled(Objective):
    """A regression whose `count` collection moves every step, beside a `constants` table no step moves,
    with an EMA of its weights."""

    def __init__(self):
        self.ema = EMASpec(decay=optax.constant_schedule(0.5))

    def fresh_variables(self, key, held):
        return {"params": {"w": jnp.zeros((FEATURES,))}, "count": {"n": jnp.zeros(())},
                "constants": {"table": jnp.arange(1000.0)}}

    def loss(self, variables, batch, step):
        error = jnp.square(batch["x"] @ variables["params"]["w"] - batch["y"][:, 0])
        return (Ratio(jnp.sum(error), jnp.asarray(error.size, jnp.float32)),
                Aux(metrics={}, variables={"count": {"n": variables["count"]["n"] + 1}}))


