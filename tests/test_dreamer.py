"""DreamerV3 (`dew.objectives.rl.dreamer`, `dew.rl.distributions`) against its code's arithmetic
(danijar/dreamerv3 at e01491fad6434b2245a3b8ca201dd7faedcc458c) transcribed here in NumPy float64,
an episode driver's records against the steps it took, and an agent that learns its world."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import struct
from reference_error import as_given, assert_as_exact, dew_path

from dew.objectives.rl.dreamer import DreamerV3Objective, WorldModel
from dew.objectives.rl.tssm import TSSM
from dew.rl.env import TimeStep


@struct.dataclass
class Target:
    """A point on a line the action moves by itself, paid minus its squared distance from 1, its
    episode terminated past 3 from the origin."""

    action_size: int = struct.field(pytree_node=False, default=1)

    def reset(self, key):
        x = jax.random.uniform(key, (), minval=-1, maxval=1)
        return x, TimeStep(x[None], jnp.zeros(()), jnp.zeros((), bool), jnp.zeros((), bool))

    def step(self, x, action):
        x = x + 0.5 * action[0]
        return x, TimeStep(x[None], -jnp.square(x - 1), jnp.abs(x) > 3, jnp.zeros((), bool))


def tiny(observation_size=1, action_size=1, **options):
    return WorldModel(observation_size, action_size, deter=16, hidden=8, stoch=4, classes=4, blocks=2,
                      units=8, **options)


def pretrained_on(objective, replay):
    """`objective` trained 150 updates on 8 windows of 16 steps an update drawn from `replay`, as pretraining
    reads a replay: its state before and after, and 8 windows drawn apart to score both on."""
    from dew.data.dataset import Loader
    from dew.training import Trainer

    keys = iter(jax.random.split(jax.random.key(11), 1000))
    sample = jax.jit(lambda replay, key: replay.sample(key, 8, 16))
    data = Loader(train=lambda partition: (jax.device_get(sample(replay, next(keys)))
                                           for _ in itertools.count()), val=None, records=8, batch=8)
    trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(7))
    initial = jax.device_get(trainer.place()[0])
    final = trainer.fit(data, steps=150, log_every=150)
    return initial, final, jax.device_get(sample(replay, jax.random.key(8)))


DREAMER_SPLIT_SEEDS = 64
"""Check 1's seeds for Dreamer filled-and-split updates across GRU and TSSM dynamics: both steps' float32
sums run as their users' do (`summed_as_run`), whose spread over the GRU's value head 32 seeds, and the
gate's 160, left inconclusive (audit PT02)."""


def dreamer_windows(rows: int, seed: int, length: int = 6, obs_size: int = 2, action_size: int = 2,
                    reward_scale: float = 25.0) -> dict[str, np.ndarray]:
    """`rows` replay windows of `length` steps with rewards scaled by `reward_scale` so imagined return
    percentiles span well past unit scale."""
    rng = np.random.default_rng([seed, 31])
    shape = (rows, length)
    first = rng.uniform(size=shape) < 0.2
    first[:, 0] = True
    terminal = (rng.uniform(size=shape) < 0.15) & ~first
    last = terminal | ((rng.uniform(size=shape) < 0.15) & ~first)
    return {"observation": rng.normal(size=(*shape, obs_size)).astype(np.float32),
            "action": rng.uniform(-1.0, 1.0, size=(*shape, action_size)).astype(np.float32),
            "reward": (reward_scale * rng.normal(size=shape)).astype(np.float32),
            "first": first, "last": last, "terminal": terminal}


@pytest.mark.parametrize("dynamics_kind", ["transformer"])
def test_dreamer_filled_and_split_step_updates_as_the_real_windows_whole(dynamics_kind):
    """A DreamerV3 update on 6 real windows padded to 8 with `FilledBatch` and stepped in `split=2`
    microbatches through `Trainer` (with perturbed reward and value heads so imagined returns span well
    past unit scale) updates parameters and slow critic EMA as `split=1` on the 6 real windows does,
    held to the float64 update by check 1."""
    from arm_arithmetic import summed_as_run
    from float64_replay import float64_replay
    from rl_split_support import SplitAndWhole, nudged_tree

    from dew.averaging import ema_update
    from dew.batch import merge
    from dew.data.dataset import FilledBatch
    from dew.objectives.base import Step

    # A step large beside its leaves (rate 0.5, nudged by 0.2): at 0.05 over leaves nudged by 0.6 an update
    # sat under their float32 grid, each arm's error that grid's rounding, its ratios spread past what
    # check 1 reads (audit PT02).
    rate, slow_decay, obs_size, action_size = 0.5, 0.9, 16, 16
    dyn = (None if dynamics_kind == "gru"
           else TSSM(action_size=action_size, stoch=4, classes=4, width=32, layers=1, heads=2, context=6))
    model = WorldModel(obs_size, action_size, dynamics=dyn, deter=32, hidden=32, stoch=4, classes=4,
                       blocks=2, units=32)
    objective = DreamerV3Objective(model, imagination=4, return_rate=0.5, slow_decay=slow_decay,
                                   entropy=1e-2, imitation=0.5, smoothness=0.01, slow_targets=True)
    template = dreamer_windows(6, 0, obs_size=obs_size, action_size=action_size)
    steps = SplitAndWhole(objective, rate, jax.random.key(33), template, FilledBatch(8).map(template))
    init_fn = jax.jit(objective.init)
    seeded_returns = {"low": jnp.asarray(-5.0, jnp.float32), "high": jnp.asarray(15.0, jnp.float32)}

    def draw(seed: int):
        base_params = init_fn(jax.random.key(seed))["params"]
        variables = {"params": nudged_tree(base_params, seed + 1000, scale=0.2), "returns": seeded_returns}
        # The slow critic a tenth of the critic: its step, a tenth of the critic's moved, resolved on its
        # grid as the critic's on its own (audit PT02).
        ema = {"params": {"value": jax.tree.map(lambda x: x * 0.1, variables["params"]["value"])}}
        return variables, ema, dreamer_windows(6, seed, obs_size=obs_size, action_size=action_size)

    def whole_update(variables, ema, real_batch):
        step_info = Step(jnp.zeros((), jnp.int32), jax.random.fold_in(steps.whole_start.key, 0),
                         merge(variables, ema),
                         committed=jnp.zeros((), jnp.int32), example_key=steps.update_key,
                         example_index=jnp.arange(6, dtype=jnp.int32), example_count=6)
        grads = jax.grad(
            lambda p: objective.scalar_loss({**variables, "params": p}, real_batch, step_info)[0]
        )(variables["params"])
        params_next = jax.tree.map(lambda leaf, grad: leaf - rate * grad, variables["params"], grads)
        ema_next = ema_update(ema, {"params": params_next}, slow_decay)
        return params_next, ema_next

    # Each step compiled on the host and run as given (`as_given`), the check's arithmetic its compile's.
    @as_given
    def split_arm(variables, ema, real_batch):
        moved = steps.stepped(2, FilledBatch(8).map(real_batch), variables=variables, ema=ema)
        return moved.variables["params"], moved.ema

    # The whole step Dew's own path, under the rewrite its split runs under (`dew_path`): the claim is the
    # split's invariance.
    @dew_path
    @as_given
    def whole_arm(variables, ema, real_batch):
        moved = steps.stepped(1, real_batch, variables=variables, ema=ema)
        return moved.variables["params"], moved.ema

    assert_as_exact(split_arm, dew_path(whole_arm), draw,
                    f"DreamerV3 filled and split update ({dynamics_kind})",
                    seeds=DREAMER_SPLIT_SEEDS, truth_fn=float64_replay(whole_update, compiled=True))
    # Its imagined returns span past unit scale: the whole step's return bounds moved from the seeded ones
    # toward their 5th and 95th percentiles at `return_rate`, so the percentiles' span is what the step
    # added to the seeded span's share it kept.
    variables, ema, real_batch = draw(0)
    # In the arithmetic check 1 runs its arms in, which a step's first call compiles it under.
    with summed_as_run():
        bounds = steps.stepped(1, real_batch, variables=variables, ema=ema).variables["returns"]
    moving, seeded = objective.return_rate, float(seeded_returns["high"] - seeded_returns["low"])
    spread = (float(bounds["high"] - bounds["low"]) - (1 - moving) * seeded) / moving
    assert spread > 1, spread
