"""I-JEPA and V-JEPA: masking, shapes, the objective, collapse telemetry, and
the objective through the general trainer."""


import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import dataset
from recording import RecordingTracker
from reference_error import as_given, assert_as_exact, widened

from dew.inputs import Field
from dew.nn.backbones.jepa import JepaPredictor
from dew.objectives.base import Step
from dew.objectives.jepa import (
    JepaEncoder,
    JepaObjective,
    JepaVideoEncoder,
    MultiBlockMask,
    representation_health,
)
from dew.training import MeshSpec, Trainer

RES = 32
PATCH = 4
GRID = (RES // PATCH, RES // PATCH)
FRAMES = 3


@pytest.fixture
def mask():
    return MultiBlockMask.for_grid(GRID, num_targets=4, scale=(0.15, 0.2))


def make_encoder(**kwargs):
    return JepaEncoder(patch_size=PATCH, emb_features=32, num_layers=2, num_heads=2,
                       mlp_ratio=2, **kwargs)


def make_predictor(**kwargs):
    return JepaPredictor(grid=GRID, emb_features=32, predictor_features=16,
                         num_layers=1, num_heads=2, mlp_ratio=2, **kwargs)


def images(seed=0, batch=4):
    return jnp.asarray(np.random.RandomState(seed).uniform(0, 255, (batch, RES, RES, 3)))


def videos(seed=0, batch=2):
    return jnp.asarray(
        np.random.RandomState(seed).uniform(0, 255, (batch, FRAMES, RES, RES, 3)))


SEEDS = {'image token index': 8, 'video token index': 8, 'image predictor': 16, 'video predictor': 8,
         'adapted features': 8, 'JEPA loss init': 256, 'JEPA loss trainer': 256}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` (on armada)."""


# --- masking ---------------------------------------------------------------


def test_a_mask_grid_takes_the_most_shaped_target_area_that_leaves_a_context():
    """Six targets on an 8x8 grid, scale (0.125, 0.25), aspect (0.5, 2): the area of 12 tokens, two shapes
    at the range's midpoint, leaves no context (72 of 64 tokens), so the grid takes the area of 8 (2x4,
    4x2), which leaves 16 tokens, rather than refusing a configuration a feasible area serves."""
    mask = MultiBlockMask.for_grid((8, 8), num_targets=6, scale=(0.125, 0.25), aspect=(0.5, 2.0))
    assert (mask.block_area, mask.num_context, set(mask.block_shapes)) == (8, 16, {(2, 4), (4, 2)})
    with pytest.raises(ValueError):
        MultiBlockMask.for_grid((8, 8), num_targets=8, scale=(0.125, 0.25), aspect=(0.5, 2.0))


# --- the encoders and the predictor ----------------------------------------


# --- the objective ---------------------------------------------------------


def test_a_video_objective_steps_on_an_explicit_data_axis(mask):
    """Each row's masks are its example's own draws, placed as the row is: under an Explicit data axis
    (`MeshSpec.explicit`) the video encoder repeats each row's token indices over its frames where
    the row lives, and the step trains to a finite loss."""
    objective = JepaObjective(
        JepaVideoEncoder(patch_size=PATCH, emb_features=32, num_layers=1, num_heads=2, mlp_ratio=2),
        make_predictor(factorized=True), mask, sample=Field("video", (FRAMES, RES, RES, 3)))
    rows = jax.device_count()

    def batches():
        while True:
            yield {"video": np.asarray(videos(batch=rows), np.float32)}

    trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), mesh=MeshSpec(explicit=("data",)))
    tracker = trainer.tracker = RecordingTracker()
    state = trainer.fit(dataset(batches, batch=rows), steps=1, log_every=1)
    assert int(state.step) == 1
    losses = [entry["train/loss"] for _, entry in tracker.scalars if "train/loss" in entry]
    assert losses and all(np.isfinite(loss) for loss in losses)


# --- collapse telemetry ----------------------------------------------------

def health_in(z, dtype):
    """`representation_health`'s two statistics in numpy at `dtype`: the
    mean per-dimension population std, and the RMS off-diagonal entry of the
    unbiased covariance."""
    z = np.asarray(z, dtype)
    centered = z - z.mean(axis=0)
    cov = centered.T @ centered / (len(z) - 1)
    off = cov[~np.eye(z.shape[1], dtype=bool)]
    return np.asarray([z.std(axis=0).mean(), np.sqrt(np.mean(off ** 2))])


HEALTH_SEEDS = 512
"""Check 1's declared seeds for the health statistics, sized by `seeds_for` (on armada)."""


def redundant_embeddings(seed: int) -> tuple[np.ndarray]:
    """32 embeddings of 16 dimensions, half of them a small perturbation of the other half."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(32, 8))
    return (np.concatenate([base, base + 0.1 * rng.normal(size=(32, 8))], axis=1).astype(np.float32),)


def test_representation_health_counts_no_row_filling_a_batch():
    """A batch's collapse measures over its real rows (`Objective.real_rows`), a repeat filling it marked
    out (`VALID_ROWS`), are those of its real rows alone, whatever the filler holds (a NaN too), to check 1's
    gates against numpy's float64 statistics of the real rows (the 2026-11-26 audit, where the filler's rows
    moved both); the moments count the real rows exactly, a part of filler alone none, and microbatches of
    filler alone pooled before the real rows read as the real rows do."""
    from dew.objectives.base import Moments

    def filled(z):
        """`z`'s first 24 rows, then 8 rows of NaN filler marked out."""
        return np.concatenate([z[:24], np.full((8, z.shape[1]), np.nan, np.float32)])

    def marked(z):
        health = representation_health(jnp.asarray(z), jnp.arange(32) < 24)
        return jnp.stack([health[name].mean()[0] for name in ("repr_std", "repr_cov_offdiag")])

    def pooled(z):
        empty = representation_health(jnp.asarray(z[24:]), jnp.zeros(8, bool))
        alone = representation_health(jnp.asarray(z[:24]))
        return jnp.stack([Moments.pooled([empty[name], empty[name], alone[name]]).mean()[0]
                          for name in ("repr_std", "repr_cov_offdiag")])

    def draw(seed):
        return (filled(redundant_embeddings(seed)[0]),)

    truth = as_given(lambda z: health_in(z[:24], z.dtype))
    assert_as_exact(jax.jit(marked), truth, draw, "representation health over marked rows",
                    seeds=HEALTH_SEEDS)
    assert_as_exact(jax.jit(pooled), truth, draw, "representation health pooled past filler",
                    seeds=HEALTH_SEEDS)
    (z,) = draw(0)
    counted = representation_health(jnp.asarray(z), jnp.arange(32) < 24)
    empty = representation_health(jnp.asarray(z[24:]), jnp.zeros(8, bool))
    for name in ("repr_std", "repr_cov_offdiag"):
        assert int(counted[name].count.sum()) == 24 and int(empty[name].count.sum()) == 0, name
    # An empty part beside one real row of a magnitude whose square overflows, either order: the row's
    # spread, zero, where the empty part's center left an infinite correction weighed by none.
    large = representation_health(jnp.full((1, z.shape[1]), 2.0 ** 70, jnp.float32))
    for name in ("repr_std", "repr_cov_offdiag"):
        for parts in ([empty[name], large[name]], [large[name], empty[name]]):
            assert float(Moments.pooled(parts).mean()[0]) == 0.0, name


# --- EMA target encoder ----------------------------------------------------


def image_batches(batch=8):
    while True:
        yield {"image": np.asarray(images(batch=batch), np.uint8),
               "label": np.arange(batch) % 4}


def test_an_adapted_pretrained_encoder_trains_its_factors_over_one_frozen_base(mask):
    """A pretrained encoder adapted by `LoRA.apply` starts JEPA from its own
    weights: its factors and the predictor train, its base comes back
    bitwise, and the target encoder is the average of the factors over that
    same frozen base, which evaluation reads. A step that clips by the
    attention's logit maxima reads both towers' (row 1608's JEPA gap)."""
    from dew.batch import FROZEN
    from dew.inputs import unit_range
    from dew.lora import LoRA

    encoder = make_encoder()
    pretrained = encoder.init(jax.random.key(5), jnp.ones((1, RES, RES, 3)),
                              jnp.arange(mask.num_context, dtype=jnp.int32)[None])
    adapter = LoRA(rank=2, modules=("up_proj",)).apply(encoder, pretrained, key=0)
    objective = JepaObjective(adapter.model, make_predictor(), mask, sample=Field("image", (RES, RES, 3)),
                              encoder_variables=adapter.variables, momentum=(0.5, 0.5), momentum_steps=1)
    trainer = Trainer(objective, optax.adam(1e-2), key=jax.random.key(0))
    initial = jax.tree.map(np.asarray, trainer.initial_state().variables)

    state = trainer.fit(dataset(image_batches, batch=8), steps=3, log_every=3)

    factors = state.variables["params"]["context_encoder"]
    assert factors and all(path[-1].key in ("lora_A", "lora_B")
                           for path, _ in jax.tree_util.tree_leaves_with_path(factors))
    for before, after in zip(jax.tree.leaves(pretrained["params"]),
                             jax.tree.leaves(state.variables[FROZEN]["context_encoder"]), strict=True):
        np.testing.assert_array_equal(np.asarray(before), np.asarray(after))
    assert any(not np.array_equal(before, after) for before, after in zip(
        jax.tree.leaves(initial["params"]["predictor"]),
        jax.tree.leaves(state.variables["params"]["predictor"]), strict=True))
    assert set(state.ema["params"]) == {"context_encoder"}
    lagging = state.ema["params"]["context_encoder"]
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(lagging), jax.tree.leaves(factors),
                                                       strict=True))

    step = Step(step=jnp.asarray(0), key=jax.random.key(1), ema=state.averaged)
    target = {"params": lagging, FROZEN: state.variables[FROZEN]["context_encoder"]}

    def evaluated(pixels):
        return objective.evaluate(state.variables, {"image": pixels, "label": jnp.zeros((4,), jnp.int32)},
                                  step).features

    def pooled(dtype=None):
        """The target encoder's tokens of each image, averaged, computing at `dtype` on its weights
        widened to it."""
        apply = jax.jit((objective.encoder if dtype is None else objective.encoder.clone(dtype=dtype)).apply)
        def run(pixels):
            return jnp.mean(apply(target if dtype is None else widened(target), unit_range(pixels)), axis=1)
        return run

    assert_as_exact(evaluated, pooled(), lambda seed: (images(seed),), "adapted features",
                    seeds=SEEDS['adapted features'], truth_fn=pooled(jnp.float64))
    # A step whose optimizer clips by the attention's logit maxima reads each tower's under the name its
    # weights lie under (`Step.observed_by`), as it reads their activations and amax histories.
    clipping = Step(step=jnp.asarray(0), key=jax.random.key(1), ema=state.averaged, qk_stats=True)
    _, aux = objective.loss(state.variables, {"image": images(0)}, clipping)
    assert aux.qk_stats is not None and set(aux.qk_stats) == {"context_encoder", "predictor"}, aux.qk_stats


# --- probes ----------------------------------------------------------------


def test_a_jepa_run_keeping_its_target_on_the_host_trains_draws_and_scores_through_it(mask):
    """A JEPA run keeping its average, the target encoder, in the host's memory (`Layout(host=("ema",))`)
    reads that target wherever a program on the devices does: its step's target branch (`Step.ema`, which
    the step's traces take as shapes alone, `snapshot_shapes`, and its realization fetches), a rollout whose
    policy encodes each batch through it (`rollout.on_devices`, the host leaves copied into device memory),
    and each validation pass (`Evaluator.evicted`); the run trains on, every pass scored."""
    import itertools

    from dew.batch import part
    from dew.inputs import unit_range
    from dew.objectives.jepa.objective import CONTEXT_ENCODER
    from dew.training import Layout
    from dew.training.transaction import with_ema

    encoded = []

    def rollout(policy, batch, key, *, objective):
        target = part(with_ema(policy.variables, policy.ema), CONTEXT_ENCODER)
        features = objective.encode(target, unit_range(batch["image"]))
        encoded.append(bool(jnp.all(jnp.isfinite(features))))
        return batch

    objective = JepaObjective(make_encoder(), make_predictor(), mask, sample=Field("image", (RES, RES, 3)),
                              momentum=(0.5, 0.5), momentum_steps=1)
    tracker = RecordingTracker()
    trainer = Trainer(objective, optax.adam(1e-2), key=jax.random.key(0), tracker=tracker,
                      layout=Layout(host=("ema",)), rollout=rollout)
    state = trainer.fit(dataset(image_batches, val=lambda: itertools.islice(image_batches(), 2), batch=8),
                        steps=2, log_every=1, eval_every=1)
    scored = [step for step, scalars in tracker.scalars if "val/loss" in scalars]
    failures = [step for step, scalars in tracker.scalars if "evaluation/failures" in scalars]
    assert int(state.step) == 2 and not failures and {1, 2} <= set(scored), (scored, failures)
    assert encoded == [True, True], encoded
