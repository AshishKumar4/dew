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
from test_env_rollout import kept_as_left

from dew.objectives.rl.dreamer import DreamerRollout, DreamerV3Objective, WorldModel
from dew.objectives.rl.tssm import TSSM
from dew.rl.distributions import symexp, twohot_bins, twohot_loss, twohot_mean
from dew.rl.env import Batched, TimeLimit, TimeStep
from dew.training import TrainerAdvanced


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


@struct.dataclass
class Seen:
    """`Target` seen as a 16-pixel-square image, a bright column where the point is on [-3, 3], beside the
    point's position, privileged (`state`)."""

    action_size: int = struct.field(pytree_node=False, default=1)

    @staticmethod
    def image(x):
        column = jnp.clip(jnp.round((x + 3) / 6 * 15), 0, 15).astype(jnp.int32)
        row = (jnp.arange(16) == column).astype(jnp.uint8) * 255
        return jnp.broadcast_to(row[None, :, None], (16, 16, 1))

    def reset(self, key):
        x, step = Target().reset(key)
        return x, step.replace(observation={"image": self.image(x), "state": step.observation})

    def step(self, x, action):
        x, step = Target().step(x, action)
        return x, step.replace(observation={"image": self.image(x), "state": step.observation})


def tiny(observation_size=1, action_size=1, **options):
    return WorldModel(observation_size, action_size, deter=16, hidden=8, stoch=4, classes=4, blocks=2,
                      units=8, **options)


def transformer():
    return TSSM(action_size=1, stoch=4, classes=4, width=16, layers=1, heads=2, context=16)


class HostTarget:
    """`Target`'s walks, eight of them cut after 20 steps, simulated on the host in NumPy as a simulator
    outside JAX simulates them, restarting the episodes it is told to (`dew.rl.simulator.Simulator`)."""

    action_size, count = 1, 8

    def reset(self, seed: int) -> np.ndarray:
        self.rng = np.random.default_rng(seed)
        self.x, self.steps = self.rng.uniform(-1, 1, self.count).astype(np.float32), np.zeros(self.count, int)
        return self.x[:, None].copy()

    def step(self, action) -> TimeStep:
        self.x = (self.x + 0.5 * np.from_dlpack(action)[:, 0]).astype(np.float32)
        self.steps += 1
        terminated = np.abs(self.x) > 3
        truncated = ~terminated & (self.steps >= 20)
        return TimeStep(self.x[:, None].copy(), -np.square(self.x - 1), terminated, truncated)

    def restart(self, mask) -> np.ndarray:
        mask = np.asarray(mask)
        self.x = np.where(mask, self.rng.uniform(-1, 1, self.count), self.x).astype(np.float32)
        self.steps = np.where(mask, 0, self.steps)
        return self.x[:, None].copy()

    def branch(self):
        """A cooldown branch's steps, after which the targets stand as the run left them (`kept_as_left`)."""
        return kept_as_left(self)


def walks(walk):
    """Eight of `walk`'s episodes cut after 20 steps, batched."""
    return lambda: Batched(TimeLimit(walk(), episode_length=20), 8)


AGENTS = {"gru": (walks(Target), lambda: tiny()), "gru-simulator": (HostTarget, lambda: tiny()),
          "transformer": (walks(Target), lambda: tiny(dynamics=transformer())),
          "transformer-pixels": (walks(Seen), lambda: tiny(0, image=(16, 16, 1), conv_depth=2,
                                                           reads="image", auxiliary=(("state", 1, 8),),
                                                           dynamics=transformer()))}
"""Each agent's environments and world model: the block GRU's and TransDreamer's dynamics over the walk's
position, the GRU's again over the walks simulated on the host, and TransDreamer's over the walk seen as
pixels alone, its position predicted from the latent by an auxiliary head."""


def demonstrations(count: int, length: int, seed: int) -> list[dict]:
    """`count` target walks of `length` steps each, a scripted pilot steering toward 1, recorded in the
    agent's convention: each row's observation, the reward that came with it, and the action taken at
    it."""
    rng = np.random.default_rng(seed)
    episodes = []
    for _ in range(count):
        x, rows = rng.uniform(-1, 1), {"observation": [], "action": [], "reward": []}
        reward = 0.0
        for _ in range(length):
            action = float(np.clip(2 * (1 - x), -1, 1))
            rows["observation"].append([x])
            rows["action"].append([action])
            rows["reward"].append(reward)
            x = x + 0.5 * action
            reward = -(x - 1) ** 2
        episodes.append({name: np.asarray(value, np.float32) for name, value in rows.items()})
    return episodes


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


def dreamer_fit(directory, objective, rollout, steps, **options):
    """A Dreamer run of `steps` updates over `rollout`, checkpointed every update to `directory`."""
    from dew.checkpoints import Checkpoints, Keep
    from dew.config.env import idle
    from dew.training import Trainer

    data = idle()
    checkpoints = None if directory is None else Checkpoints(str(directory), keep=Keep(latest=8))
    trainer = Trainer(objective, options.pop("optimizer", optax.adam(1e-3)), key=jax.random.key(7),
                      advanced=TrainerAdvanced(rollout=rollout), checkpoints=checkpoints)
    return trainer.fit(data, steps=steps, log_every=1, checkpoint_every=None if directory is None else 1,
                       **options)


def test_an_equal_objective_built_anew_counts_its_update_from_the_first_ones_trace():
    """An objective built anew, equal to one whose update's work was traced (`traced_update_flops`), as a
    refit or a resume in the same process builds it, reads that count and traces nothing, where one of
    other settings traces its own (row 3873: each of a resumed run's fits traced its loss twice more)."""
    from dew.telemetry.compiles import Compiles

    rng = np.random.default_rng(3)
    windows = {"observation": jnp.asarray(rng.normal(size=(2, 5, 1)), jnp.float32),
               "action": jnp.asarray(rng.uniform(-1, 1, (2, 5, 1)), jnp.float32),
               "reward": jnp.asarray(rng.normal(size=(2, 5)), jnp.float32),
               "first": jnp.zeros((2, 5), bool).at[:, 0].set(True), "last": jnp.zeros((2, 5), bool),
               "terminal": jnp.zeros((2, 5), bool)}
    counted = DreamerV3Objective(tiny(), imagination=3).training_flops(None, windows)
    with Compiles(None) as again:
        assert DreamerV3Objective(tiny(), imagination=3).training_flops(None, windows) == counted
    assert [program for program in again.programs if program.kind == "traced"] == []
    with Compiles(None) as other:
        DreamerV3Objective(tiny(), imagination=4).training_flops(None, windows)
    assert any(program.kind == "traced" for program in other.programs)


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

    assert_as_exact(split_arm, whole_arm, draw, f"DreamerV3 filled and split update ({dynamics_kind})",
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


def test_even_twohot_bins_space_supports_evenly_and_dreamer_validates_bounds_and_compiles_once():
    """Even `twohot_bins` counts >= 4 mirror evenly spaced negative coordinates without duplicating zero;
    `DreamerV3Objective` and `DreamerRollout` validate silent-wrong bounds, `episodes_return` supports
    `greedy=True`, and dynamic-length `_stepped` compiles zero extra rollout programs when `due` varies."""
    from dew.objectives.rl.dreamer import demonstration_replay, episodes_return
    from dew.telemetry.compiles import Compiles
    from dew.training import Trainer

    for count, limit, coords in ((2, 3.0, (-3.0, 3.0)),
                                 (4, 3.0, (-3.0, -1.0, 1.0, 3.0)),
                                 (6, 5.0, (-5.0, -3.0, -1.0, 1.0, 3.0, 5.0))):
        bins = twohot_bins(count, limit=limit)
        expected = np.asarray([float(symexp(jnp.float32(c))) for c in coords], np.float32)
        np.testing.assert_array_equal(np.asarray(bins), expected)
        np.testing.assert_array_equal(np.asarray(bins), -np.asarray(bins)[::-1])
        assert bool(np.all(np.diff(np.asarray(bins)) > 0))
    four_obj = DreamerV3Objective(WorldModel(1, 2, bins=4, deter=16, hidden=8, stoch=4, classes=4, units=8),
                                  imagination=2)
    vars_four = four_obj.init(jax.random.key(0))
    peaked_logits = jnp.asarray([[50.0, -50.0, -50.0, -50.0],
                                 [-50.0, 0.0, 0.0, -50.0],
                                 [-50.0, -50.0, -50.0, 50.0]], jnp.float32)
    decoded = twohot_mean(peaked_logits, four_obj.bins)
    expected_means = np.asarray([float(four_obj.bins[0]), 0.0, float(four_obj.bins[3])], np.float32)
    np.testing.assert_array_equal(np.asarray(decoded), expected_means)
    assert bool(jnp.all(jnp.isfinite(twohot_loss(peaked_logits, decoded, four_obj.bins))))
    for bad_kwargs in ({"slow_decay": 1.5}, {"return_rate": 0.0}):
        with pytest.raises(ValueError):
            DreamerV3Objective(tiny(), **bad_kwargs)
    env = Batched(TimeLimit(Target(), episode_length=20), 4)
    short_replay = demonstration_replay([{"observation": np.zeros((3, 1), np.float32),
                                          "action": np.zeros((3, 1), np.float32),
                                          "reward": np.zeros(3, np.float32)}])
    with pytest.raises(ValueError):
        DreamerRollout(DreamerV3Objective(tiny()), env, replay=short_replay, batch=4, length=8)
    greedy_ret = episodes_return(four_obj, Batched(TimeLimit(Target(2), episode_length=6), 2), vars_four,
                                 jax.random.key(3), 6, greedy=True)
    assert np.isfinite(greedy_ret)

    # Non-multiple prefill (12 = 8 + 4) and alternating due (4*8 / 24 = 1.333 -> 1 or 2 steps/env):
    # dynamic `fori_loop` compiles 1 prefill rollout and 1 live rollout across updates.
    rollout = DreamerRollout(four_obj, Batched(TimeLimit(Target(2), episode_length=20), 4), capacity=64,
                             batch=4, length=8, train_ratio=24.0, prefill=12)
    trainer = Trainer(four_obj, optax.adam(1e-3), key=jax.random.key(0),
                      advanced=TrainerAdvanced(rollout=rollout),
                      checkpoints=None, tracker=None)
    state = trainer.initial_state()
    rollout(state, {}, jax.random.key(1), objective=four_obj)
    rollout(state.replace(updates=jnp.int32(1)), {}, jax.random.key(2), objective=four_obj)
    # The calls' states and keys made first: the window counts the rollout's compiles, not the test's own
    # arithmetic's (each operation compiled where nothing before it ran it eagerly).
    calls = [(state.replace(updates=jnp.int32(u)), jax.random.fold_in(jax.random.key(3), u))
             for u in range(2, 6)]
    with Compiles(None) as midrun:
        for at, key in calls:
            rollout(at, {}, key, objective=four_obj)
    assert midrun.count == 0
