"""Injected optimizer rates and restoring a QK-Clip written before it tracked pooled maxima."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from dew.optim_schedules import learning_rate
from dew.training import TrainerAdvanced


def test_only_the_outermost_injected_rate_is_reported_per_group():
    """A rate on a wrapper masks its children, while a wrapper setting momentum exposes their rate."""
    injected = optax.inject_hyperparams(optax.sgd)
    params = jnp.ones(3)

    def pair(learning_rate):
        return optax.chain(injected(learning_rate * 2), injected(learning_rate / 2))

    def single(momentum):
        return injected(0.125, momentum=momentum)

    rate = optax.inject_hyperparams(pair)(0.5)
    momentum = optax.inject_hyperparams(single)(0.9)
    np.testing.assert_array_equal(learning_rate(rate.init(params)), 0.5)
    np.testing.assert_array_equal(learning_rate(momentum.init(params)), 0.125)
    assert learning_rate(optax.chain(rate, momentum).init(params)) is None
    assert learning_rate(pair(0.5).init(params)) is None
    assert learning_rate(optax.sgd(0.5).init(params)) is None


class UnpooledClip(NamedTuple):
    """A QK-Clip state as Dew held it before its pooled maxima: the updates it took part in and its
    rescales, the fields a checkpoint of then holds."""

    steps: jax.Array
    rescales: dict


def unpooled_clip(tau: float) -> optax.GradientTransformationExtraArgs:
    """A transform whose state is a QK-Clip state of the form before its pooled maxima (`UnpooledClip`),
    stepping aside: what a run saved before them held."""
    from dew.optim import _rescales

    return optax.GradientTransformationExtraArgs(
        lambda params: UnpooledClip(jnp.zeros([], jnp.int32), _rescales(params, None, tau, None)),
        lambda updates, state, params=None, **extra: (updates, state))


@pytest.mark.parametrize("groups", [None, 2], ids=["one copy", "diloco"])
def test_a_run_saved_before_the_clip_pooled_its_maxima_resumes_and_steps_on(tmp_path, groups):
    """A checkpoint whose QK-Clip state holds no pooled maxima, as one saved before the state held them,
    restores into a run of this Dew through the translation at the restore boundary
    (`dew.checkpoints._clip_pooled_unsaved`: no microstep held back, zero) and steps on, its clip taking
    part in the update it resumes with: a run's own, and a DiLoCo run's groups' inner one under its outer
    SGD, whose resume was refused, its inner pooled maxima missing (the morning audit of 2026-11-17,
    PRODUCT-AM-02)."""
    from dew.checkpoints import Checkpoints
    from dew.data import Memory
    from dew.data.pipeline import Pipeline
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.optim import scale_by_qk_clip
    from dew.training import Trainer

    model = CausalTransformer(vocab_size=13, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                              mlp_features=32, max_seq_len=12, dtype="float32", qk_norm=False)
    rows = 2 * jax.device_count()
    text = (np.arange(rows * 8, dtype=np.int32) % 13).reshape(rows, 8)
    data = Pipeline(Memory({"text": text})).repeat().batch(rows)

    def fit(clip, steps):
        from dew.training import DiLoCo, MeshSpec

        checkpoints = Checkpoints(str(tmp_path))
        chain = optax.named_chain(("sgd", optax.sgd(1e-2)), ("z_clip", clip))
        grouped = {} if groups is None else {"mesh": MeshSpec(diloco=groups).build(jax.devices()[:groups]),
                                             "advanced": TrainerAdvanced(diloco=DiLoCo(every=2))}
        state = Trainer(LMObjective(model, seq_len=7), chain, key=jax.random.key(0), checkpoints=checkpoints,
                        **grouped).fit(data, steps=steps, checkpoint_every=1)
        checkpoints.wait()
        return state

    fit(unpooled_clip(100.0), 1)
    resumed = fit(scale_by_qk_clip(100.0), 2)
    clip = (resumed.opt_state if groups is None else resumed.inner.opt_state)["z_clip"]
    assert int(resumed.step) == 2 and np.all(np.asarray(clip.steps) == 1)
    assert all(np.all(np.asarray(pooled) == 0) for pooled in clip.pooled.values())
