"""High-precision scientific ML: Fourier feature pyramids, Gauss-Newton steps and float64 runs.

A pyramid level reads its grid by the trigonometric interpolant of beignet's Eq. 5 and its derivative is
that interpolant's spectral derivative (Eq. 8), each on par with the same sums in NumPy from their float64
evaluation (check 1). A `Residuals` objective with a damping states the damped Gauss-Newton step as its
gradient, in the primal form where the residuals outnumber the parameters and the dual form where they do
not, each on par with NumPy's solve of the same normal equations, and the trainer takes that step whole.
A float64 run keeps float64 through its parameters, optimizer state, loss and checkpoints.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from reference_error import as_given, assert_as_exact

from dew.data import Memory
from dew.gauss_newton import gauss_newton
from dew.objectives.base import Step
from dew.objectives.residuals import Residuals
from dew.training import Layout, Trainer

LAYOUT = Layout(min_shard=1, tolerance=1.0)


SIZED: dict[str, int] = {
    "pyramid level values": 8, "pyramid level slopes": 8, "pyramid at its grid points": 64,
    "gauss-newton 64x8": 128, "gauss-newton 8x64": 256,
    **{f"masked gauss-newton {shape} damping {damping}": 256
       for shape in ("64x8", "8x64") for damping in (0.0, 0.001)},
    "grouped gauss-newton gauss_newton": 256,
    "configured whole gauss-newton step clip 0.0": 128, "configured whole gauss-newton step clip 0.05": 128,
    "configured gauss-newton": 8,
    "accumulated gauss-newton dual": 8, "accumulated gauss-newton primal": 256,
    "accumulated gauss-newton short-microbatches": 128,
}
"""Each site's declared check-1 seeds, by its label: `seeds_for` as each site calls it (paired where it
judges Dew's arm against a reference of its own), on armada's CPU (mc-sizing at dde08fb8d, 11-12), the largest
where a second sizing of a site read more (the accumulated primal update: 256 at 0aed05577, eg-sized2)."""


class Line(nn.Module):
    """A linear map of `features` inputs to one output, with a bias where `bias`, its weights stored in
    `param_dtype`."""

    features: int
    param_dtype: jnp.dtype = jnp.float32
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        return nn.Dense(1, use_bias=self.bias, kernel_init=nn.initializers.zeros, dtype=self.param_dtype,
                        param_dtype=self.param_dtype)(x)[..., 0]


class LeastSquares(Residuals):
    """The residuals of a line through the batch's rows, `x @ w - y` (`+ b` where it has a `bias`), one a
    row."""

    def __init__(self, features: int, param_dtype=jnp.float32, bias: bool = False):
        self.model = self.bind_model(Line(features, param_dtype, bias))
        self.features = features

    def fresh_variables(self, key, held):
        return self.model.init(key, jnp.zeros((1, self.features)))

    def residuals(self, variables, batch, step: Step):
        return (self.model.apply(variables, batch["x"]) - batch["y"])[:, None]


def least_squares_draw(rows: int, features: int, stream: int):
    """A draw of `rows` rows of `features` unit normals and their targets, from `stream`'s seeds."""
    def draw(seed):
        generator = np.random.default_rng([stream, rows, seed])
        return (generator.normal(size=(rows, features)).astype(np.float32),
                generator.normal(size=rows).astype(np.float32))
    return draw


def solved(x: np.ndarray, y: np.ndarray, damping: float) -> np.ndarray:
    """The damped Gauss-Newton step of the residuals `x @ 0 - y` in NumPy at x's own dtype: the normal
    equations' solve where the rows outnumber the features, the Gram form's otherwise."""
    residual = -y
    if x.shape[0] >= x.shape[1]:
        normal = x.T @ x + x.dtype.type(damping) * np.eye(x.shape[1], dtype=x.dtype)
        return np.linalg.solve(normal, x.T @ residual)
    gram = x @ x.T + x.dtype.type(damping) * np.eye(x.shape[0], dtype=x.dtype)
    return x.T @ np.linalg.solve(gram, residual)


def gauss_newton_arm(rows: int, features: int, accumulation: int, optimizer=None, bias: bool = False):
    """One update of a least-squares objective of damping 1e-3 (by `optimizer` where given), from zero
    weights, of a draw's `rows` rows read in `accumulation` microbatches of an accumulation window: its
    weights after it, its bias last where it has one."""
    trainer = Trainer(LeastSquares(features, bias=bias), optimizer or gauss_newton(damping=1e-3), key=0,
                      layout=LAYOUT, accumulation=accumulation)
    template = jax.tree.map(jnp.copy, trainer.initial_state())
    compiled = []

    @as_given
    def stepped(x, y):
        # The step donates its state: each draw steps a copy of the untouched template.
        state = jax.tree.map(jnp.copy, template)
        parts = [{"x": part_x, "y": part_y} for part_x, part_y in
                 zip(np.split(x, accumulation), np.split(y, accumulation), strict=True)]
        if not compiled:
            compiled.append(trainer.compile(state, parts[0]))
        for part in parts:
            state, *_ = compiled[0](state, part)
        assert int(state.updates) == 1
        weights = state.variables["params"]["Dense_0"]
        return np.concatenate([np.asarray(weights["kernel"])[:, 0], np.asarray(weights.get("bias", []))])

    return stepped


def test_a_gauss_newton_step_an_earlier_dew_capped_twice_resumes_as_its_solver_state(tmp_path):
    """A Gauss-Newton run whose config sets a clip caps its solve's direction alone (`OptimConfig.build`),
    its optimizer's state the solver's own; a step an earlier Dew wrote of it, which led that state with a
    second cap of the gradient the solve never read (`optax.chain(clip, solver)`, whose state holds
    nothing), restores through the run's template (`_legacy.Migration.led`), its state as the step holds
    it, and steps on (the Pass-1 audit's double cap)."""
    import optax

    from dew.checkpoints import Checkpoints
    from dew.optim import GaussNewton, OptimConfig

    trainer = Trainer(LeastSquares(8), OptimConfig(optimizer=GaussNewton(damping=1e-3), clip=0.05).build(4),
                      key=0, layout=LAYOUT)
    x, y = least_squares_draw(64, 8, 0x6E)(0)
    batch = {"x": x, "y": y}
    state = trainer.initial_state()
    step = trainer.compile(state, batch)
    state, *_ = step(state, batch)
    earlier = dataclasses.replace(state, opt_state=(optax.EmptyState(), state.opt_state))
    template = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding),
                            state)
    with Checkpoints(str(tmp_path / "run")) as checkpoints:
        checkpoints.save(1, earlier)
        checkpoints.wait()
        restored, _ = checkpoints.restore(template)
    assert jax.tree.structure(restored.opt_state) == jax.tree.structure(state.opt_state)
    for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(restored.opt_state),
                                 jax.tree.leaves(state.opt_state), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=jax.tree_util.keystr(path))
    stepped, *_ = step(restored, batch)
    assert int(stepped.updates) == 2


@pytest.mark.parametrize("clip", [0.0, 0.05])
def test_a_run_that_names_gauss_newton_and_sets_no_rate_takes_its_whole_damped_step(clip, tmp_path):
    """A run whose command line names Gauss-Newton by its record and its damping 1e-3, setting no
    learning rate: its rate is Gauss-Newton's own, the whole step (1.0, recorded as the config's), so its
    optimizer steps the damped solve's step from zero, on par with NumPy's float32 solve from its float64
    solve (check 1), with `clip_grads` set that step capped to the clip's norm; and the run's own path
    (`RunConfig.train`) trains the least-squares objective one step with it (rows 3359, 3360)."""
    from dew.config import RunConfig, TrainerConfig
    from dew.data.pipeline import Pipeline
    from dew.gauss_newton import solves_equations

    flags = ["optim.optimizer:gauss-newton", "--optim.optimizer.damping", "1e-3", "--optim.clip", str(clip)]
    trainer = TrainerConfig(steps=1, checkpoint_final=False, checkpoint_dir=str(tmp_path),
                            eval_every=None, checkpoint_every=None)
    config = dataclasses.replace(RunConfig.cli(flags), trainer=trainer)
    assert config.optim.lr == 1.0
    rows, features = 64, 8
    draw = least_squares_draw(rows, features, 0x6E)

    def capped(step):
        norm = np.linalg.norm(step)
        return step if not clip or norm <= clip else step * (clip / norm)

    numpy = as_given(lambda x, y: capped(-solved(x, y, 1e-3)).astype(x.dtype))
    exact = as_given(lambda x, y: capped(-solved(x.astype(np.float64), y.astype(np.float64), 1e-3)))
    configured = gauss_newton_arm(rows, features, 1, config.optim.build(1))
    label = f"configured whole gauss-newton step clip {clip}"
    assert_as_exact(configured, numpy, draw, label, truth_fn=exact,
                    seeds=SIZED[label])
    x, y = draw(0)
    state = config.train(LeastSquares(features), Pipeline(Memory({"x": x, "y": y})).batch(rows), name="run")
    assert int(state.updates) == 1 and solves_equations(state.opt_state)
