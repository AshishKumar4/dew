"""Generation by a language model whose continuum level steps in context (row 9066): its decode steps the
level as its training forward steps it (`dew.objectives.lm.adaptation.InContextDecoder`), a row's next
token read through the level its training forward gives that slot, and a saved run's task steps it alike.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import dataset
from block_support import model as kinded, wrapped
from model_support import attending
from reference_error import assert_as_exact, dew_path
from test_chunk_adaptation import LENGTH, LEVEL, VOCAB, _replayed, decoder, drawn_variables

from dew.batch import BLOCKS_FIELD, VALIDITY_FIELD
from dew.data.chat import Role
from dew.inference.tasks import TextGeneration
from dew.interop import Pretrained
from dew.lora import LoRA
from dew.nn.inputs import ModelInputs
from dew.nn.mixers import AttentionMixer
from dew.objectives.lm import LMObjective, Samples
from dew.objectives.lm.adaptation import ChunkAdaptation, InContextDecoder
from dew.sampling import Sampling
from dew.sampling.strategies import Beam, Speculative
from dew.sampling.text import decode_ops, generate, prefill_state
from dew.training import Checkpoints, Trainer

ROWS = 2
PROMPT = 5
PAD = 7
"""The padding id the padded case's objective names, which its draws hold among their real tokens."""
PREFIX = 3
MASK = np.ones((ROWS, LENGTH), bool)
MASK[0, 3] = False
MASK[1, :2] = False
"""Every draw's real slots: a hole inside the first row's prompt, which no target crosses, and the second
row's first two slots padding, as a padded prompt's are."""


def plain(dtype):
    """The test decoder (`test_chunk_adaptation.decoder`), one level on its final states."""
    return decoder(LEVEL, dtype=dtype)


def chained(dtype):
    """The test decoder with a chain of two levels."""
    return decoder((LEVEL, LEVEL), dtype=dtype)


def adapted(dtype):
    """The test decoder under a LoRA adapter on its queries, which its trunk computes under the adapter's
    interceptor (`dew.lora`), its factors drawn with every other leaf."""
    base = plain(jnp.float32)
    model = LoRA(rank=2, modules=("q_proj",)).apply(
        base, base.init(jax.random.key(0), jnp.zeros((1, LENGTH), jnp.int32)), key=0).model
    return model.clone(dtype=dtype)


def prefixed(dtype):
    """A decoder whose attention reads a prefix run's blocks whole, its level on its final states, under a
    multimodal wrapper, which holds it as a field under its own name (`block_support.wrapped`)."""
    text = kinded(full_attention={"mixer": AttentionMixer(bidirectional_blocks=True)})
    return wrapped(text.clone(continuum=LEVEL, dtype=dtype))


CASES = {"one level": (plain, 3, None, None), "a chain": (chained, (2, 4), None, None),
         "padding ids": (plain, 3, PAD, None), "an adapter": (adapted, 3, None, None),
         "a prefix under a wrapper": (prefixed, 3, None, PREFIX)}
"""Each decode case: its model at a dtype, its adaptation's window, its objective's padding id, and its
prefix run."""


def objective_of(case: str, dtype=jnp.float32) -> LMObjective:
    """The case's objective over its model at `dtype`, its level stepped at rate 0.1."""
    build, window, pad_id, prefix = CASES[case]
    return LMObjective(build(dtype), LENGTH - 1, adaptation=ChunkAdaptation(window=window, rate=0.1),
                       pad_id=pad_id, prefix=prefix)


def drawn(seed: int, case: str):
    """A seed's variables (`drawn_variables`) and token rows, real where `MASK` holds; the padded case's
    rows hold its padding id among their real tokens, in the prompt and past it."""
    model = objective_of(case).model
    rng = np.random.default_rng([9066, seed])
    tokens = rng.integers(0, VOCAB, (ROWS, LENGTH)).astype(np.int32)
    if CASES[case][2] is not None:
        tokens[:, [2, 8]] = PAD
    return drawn_variables(seed, model, scale=0.5), tokens, MASK.copy()


PHI3 = Path(__file__).parent / "fixtures" / "hf" / "phi3-tiny"

CROSSING_SEEDS = 128
STEPS = 7
"""The crossing's decode steps past its four prompt ids: states of four to ten ids, the switch past eight."""
"""Check 1's declared seeds for a decode across LongRoPE's switch against the training forward, sized
paired by `seeds_for` on armada (15cda97a5)."""


@attending("reference")
def test_a_decode_across_longrope_rebuilds_its_levels_with_its_cache():
    """Phi-3's LongRoPE switches its factors past its original context, where a generation rebuilds a
    crossing row's cache from its history (`cache_rebuild_position`): four ids prefilled and five more
    fed one at a time through the adapting decoder's cache, its prompt prefilled for its last slot's logits
    alone (`Selective`), each step's logits on par with the training forward's at the ids so far (check 1,
    the truth in float64): the steps before the switch at eight ids and the two past it, where its levels
    rebuilt with the trunk's cache read the factors the whole history reads (row 9066). A prompt's blocks,
    which a rebuild's replay of its ids would not carry, and a hole between its real tokens, which the
    replay closes, are refused there."""
    loaded = Pretrained.load(PHI3, dtype="float32", max_seq_len=48)
    adaptation = ChunkAdaptation(window=3, rate=0.1)
    model = loaded.model.clone(continuum=LEVEL)
    objective = LMObjective(model, 9, adaptation=adaptation)
    wide = LMObjective(model.clone(dtype=jnp.float64), 9, adaptation=adaptation)
    decoding = InContextDecoder(model, adaptation)
    assert decoding.cache_rebuild_position == model.cache_rebuild_position is not None

    def walk(variables, ids):
        ops = decode_ops(decoding, variables, 0, 0)
        state, _ = prefill_state(decoding, variables, ModelInputs(ids[:, :4]), ops)
        steps = {}
        for step in range(STEPS):
            steps[f"step {step}"] = state.logits
            state = ops.advance(state, ids[:, 4 + step], jnp.ones(ROWS, bool))
        return steps

    def forward(objective):
        def run(variables, ids):
            return {f"step {step}": objective.token_scores(variables, ids[:, :5 + step],
                                                           logits=True).logits[:, -1]
                    for step in range(STEPS)}
        return run

    def draw(seed):
        rng = np.random.default_rng([9066, 3, seed])
        ids = rng.integers(0, model.vocab_size, (ROWS, 5 + STEPS)).astype(np.int32)
        return drawn_variables(seed, model, scale=0.5), ids

    assert model.cache_rebuild_position == 8
    assert_as_exact(walk, dew_path(forward(objective)), draw, "a decode across LongRoPE's switch",
                    seeds=CROSSING_SEEDS, truth_fn=forward(wide))
    variables, ids = draw(0)
    blocked = ModelInputs(jnp.asarray(ids[:, :4]), {BLOCKS_FIELD: jnp.ones((ROWS, 4), jnp.int32)})
    with pytest.raises(ValueError):
        prefill_state(decoding, variables, blocked, decode_ops(decoding, variables, 0, 0))
    hole = jnp.asarray([[True, False, True, True]] * ROWS)
    holed = ModelInputs(jnp.asarray(ids[:, :4]), {VALIDITY_FIELD: hole})
    with pytest.raises(ValueError):
        generate(decoding, variables, holed, 2, key=jax.random.key(0))


@attending("xla")
def test_an_adapting_run_draws_what_its_saved_task_draws(tmp_path):
    """A run that carries its chain's levels, its windows and rates a level each and a padding id among its
    targets: its policy (`LMObjective.policy`) and the task its saved run loads (`TextGeneration.from_run`)
    draw the same tokens at the same likelihoods, bit for bit, the restored task stepping the levels the
    run carried to it as the live policy does (row 9066)."""
    adaptation = ChunkAdaptation(window=(2, 4), rate=(0.1, 0.05), carry="run")
    objective = LMObjective(chained(jnp.float32), LENGTH, adaptation=adaptation, pad_id=0)
    trainer = Trainer(objective, optax.adam(3e-3), key=jax.random.key(0),
                      checkpoints=Checkpoints(str(tmp_path / "run")))
    trained_run = trainer.fit(dataset(_replayed), steps=2, log_every=1, checkpoint_every=2)
    live = objective.policy(trained_run.variables, sampling=Sampling(temperature=0.7))
    saved = TextGeneration.from_run(str(tmp_path / "run"))
    assert isinstance(saved.model, InContextDecoder)
    assert (saved.model.adaptation, saved.model.pad_id) == (adaptation, 0)
    prompt = np.random.default_rng(3).integers(0, VOCAB, (ROWS, PROMPT)).tolist()
    ran, again = live(prompt, 7, key=0).host(), saved(prompt, 7, key=0, sampling=live.sampling).host()
    for field in ("tokens", "lengths", "raw_log_probs", "behavior_log_probs"):
        np.testing.assert_array_equal(np.asarray(getattr(ran, field)), np.asarray(getattr(again, field)))


@attending("xla")
def test_what_an_adapting_decoder_cannot_draw_is_refused():
    """A strategy that reads tokens it then rejects or reorders (a speculative block's, a beam's) draws
    past what an adapting decoder's cache rewinds, through a task or the sampler alike; a damped or
    stacked adaptation decodes none, a packed request steps no row's level by one document, and an
    objective with either, or whose loss scores one role's targets, steps its level where no generation
    can, so it records no task: each refused, naming why (ValueError)."""
    model = InContextDecoder(plain(jnp.float32), ChunkAdaptation(window=3))
    variables = drawn_variables(0)
    prompt = jnp.zeros((ROWS, PROMPT), jnp.int32)
    for strategy in (Beam(width=2), Speculative()):
        with pytest.raises(ValueError):
            TextGeneration(model, variables, sampling=Sampling(strategy=strategy))
        with pytest.raises(ValueError):
            generate(model, variables, ModelInputs(prompt), 4, key=jax.random.key(0),
                     sampling=Sampling(strategy=strategy))
    for adaptation in (ChunkAdaptation(damped=True), ChunkAdaptation(layers=(0,))):
        with pytest.raises(ValueError):
            InContextDecoder(plain(jnp.float32), adaptation)
    cache = model.apply(variables, ROWS, method="init_cache", mutable=["cache"])[1]["cache"]
    with pytest.raises(ValueError):
        model.apply({**variables, "cache": cache}, prompt, decode=True, mutable=["cache"],
                    segment_ids=jnp.asarray([[1, 1, 2, 2, 2]] * ROWS))
    for undrawn in (LMObjective(plain(jnp.float32), LENGTH, adaptation=ChunkAdaptation(damped=True)),
                    LMObjective(plain(jnp.float32), LENGTH, adaptation=ChunkAdaptation(layers=(0,))),
                    LMObjective(plain(jnp.float32), LENGTH, adaptation=ChunkAdaptation(window=3),
                                loss_role=Role.ASSISTANT)):
        assert undrawn.task_settings() is None
        with pytest.raises(ValueError):
            undrawn.policy(variables)
    with pytest.raises(ValueError):
        LMObjective(plain(jnp.float32), LENGTH, adaptation=ChunkAdaptation(window=3),
                    loss_role=Role.ASSISTANT, samples=Samples([1, 2], 2))
