"""Transforms and criteria against their reference implementations.

The oracles are the Transformers 5.16.1 processors and criteria in
`transformers/generation/logits_process.py` and `stopping_criteria.py`, run on
CPU in float32, one call per row over that row's unpadded token ids. Dew reads
a padded buffer with a validity mask instead, so every case here pads its rows
on different sides: a transform that read the buffer instead of the row's own
history disagrees immediately.

Frequency and presence penalties have no Transformers processor. Their oracle
is vLLM's own `apply_penalties` (`vllm/model_executor/layers/utils.py` at
v0.30.0), run as published by tools/vllm_penalty_reference.py.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from reference_error import recording
from transformers.generation.logits_process import EncoderRepetitionPenaltyLogitsProcessor

from dew.sampling import decoding
from dew.sampling.decoding import StepState

VOCAB = 17
PROMPT = 5
BUDGET = 4


def rows(prompts, drawn, sides=("left", "right")):
    """A `StepState` whose rows hold their own unpadded history.

    Prompts pad on alternating sides and the draw slots above `step` stay
    invalid, so nothing but the row's real tokens may reach a transform.
    """
    count = len(prompts)
    tokens = np.zeros((count, PROMPT + BUDGET), np.int32)
    valid = np.zeros((count, PROMPT + BUDGET), bool)
    step = np.zeros(count, np.int32)
    for row, (prompt, drew) in enumerate(zip(prompts, drawn, strict=True)):
        start = PROMPT - len(prompt) if sides[row % len(sides)] == "left" else 0
        tokens[row, start:start + len(prompt)] = prompt
        valid[row, start:start + len(prompt)] = True
        tokens[row, PROMPT:PROMPT + len(drew)] = drew
        valid[row, PROMPT:PROMPT + len(drew)] = True
        step[row] = len(drew)
        # Slots the row has not drawn yet hold a token outside the history, so
        # a transform reading the buffer instead of the mask would penalize it.
        tokens[row, PROMPT + len(drew):] = VOCAB - 1 - row
    return StepState(tokens=jnp.asarray(tokens), valid=jnp.asarray(valid),
                     step=jnp.asarray(step), active=jnp.ones(count, bool),
                     keys=jax.random.split(jax.random.key(0), count), prompt_width=PROMPT)


def histories(prompts, drawn):
    return [list(prompt) + list(drew) for prompt, drew in zip(prompts, drawn, strict=True)]


def logits_of(count, seed=0):
    return jnp.asarray(np.asarray(jax.random.normal(jax.random.key(seed), (count, VOCAB)),
                                  np.float32))


def reference(processor, ids, logits):
    """One Transformers call per row, over that row's unpadded ids."""
    out = []
    for row, history in enumerate(ids):
        scores = torch.tensor(np.asarray(logits)[row:row + 1].copy())
        result = processor(torch.tensor([history], dtype=torch.long), scores)
        out.append(result.detach().numpy()[0])
    return np.stack(out)


def applied(native, state, logits):
    """The transform through the same composition `generate` compiles."""
    return np.asarray(jax.jit(decoding.chain((native,)))(state, logits))


def agrees(native, processor, prompts, drawn, seed=0, tolerance=1e-7):
    logits = logits_of(len(prompts), seed)
    got = applied(native, rows(prompts, drawn), logits)
    want = reference(processor, histories(prompts, drawn), logits)
    kept = np.isfinite(want)
    np.testing.assert_array_equal(np.isfinite(got), kept)
    largest = float(np.max(np.abs(np.where(kept, got, 0.0) - np.where(kept, want, 0.0))))
    assert largest <= tolerance, f"largest difference {largest:g} above {tolerance:g}"
    return largest


PROMPTS = [[3, 3, 9, 1], [7, 2, 5, 2, 7]]
DRAWN = [[9, 1, 3], [2]]


@pytest.mark.parametrize("penalty", [0.7, 1.5])
def test_prompt_repetition_penalty_reads_only_the_prompt(penalty):
    logits = logits_of(len(PROMPTS))
    state = rows(PROMPTS, DRAWN)
    got = applied(decoding.PromptRepetitionPenalty(penalty), state, logits)
    want = np.stack([
        EncoderRepetitionPenaltyLogitsProcessor(
            penalty, torch.tensor([prompt], dtype=torch.long))(
                torch.tensor([prompt], dtype=torch.long),
                torch.tensor(np.asarray(logits)[row:row + 1].copy())).numpy()[0]
        for row, prompt in enumerate(PROMPTS)])
    # Each score one float32 product or quotient by the inverted penalty, the reference's own operation
    # on the same values, or left as it is: the same numbers bit for bit.
    np.testing.assert_array_equal(got, want)


PENALTIES = recording(Path(__file__).resolve().parent / "fixtures" / "decoding" / "penalties.npz")


def _in_turn(logits, k: int, p: float):
    """`logits` filtered by `TopK` of `k` and then `TopP` of `p`, each as it filters alone."""
    kept = decoding.TopK(k)(None, logits).astype(jnp.float32)
    return decoding.TopP.apply(1.0 - p, None, kept)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("tied", [False, True], ids=["drawn", "tied"])
def test_a_top_k_followed_by_a_top_p_filters_as_one_as_the_two_filter_in_turn(tied, dtype):
    """A chain whose top-k a top-p follows (`decoding.LogitsChain`, `top_k_top_p_kept`) keeps every entry the
    two keep in turn (`TopK` then `TopP`'s sort of the whole row), bit for bit, its entries their own and
    every other filtered: over drawn rows, and over rows of few values, ties at the `k`th kept by top-k and
    the tail's ties left out from the lowest index, at a top-k past the row's width and a top-p of one among
    the choices; no sort of the row (row 17288: the top-p sorted every entry, the `k` kept and every
    filtered one)."""
    rng = np.random.default_rng(17288)
    width = 97
    drawn = rng.integers(-3, 4, (64, width)) if tied else rng.normal(scale=2.0, size=(64, width))
    logits = jnp.asarray(drawn, dtype)
    for k in (1, 4, 13, width + 3):
        for p in (0.15, 0.6, 0.93, 1.0):
            chained = decoding.chain((decoding.TopK(k), decoding.as_pytree(decoding.TopP(p))))
            got = np.asarray(jax.jit(chained)(None, logits))
            want = np.asarray(jax.jit(_in_turn, static_argnums=(1, 2))(logits, k, p))
            np.testing.assert_array_equal(got, want, err_msg=f"k {k}, p {p}")
            assert np.isfinite(got).any(axis=-1).all()


@pytest.mark.mesh(devices=4)
def test_a_top_k_followed_by_a_top_p_over_rows_a_mesh_splits_runs_each_row_on_its_own_device():
    """A chain whose top-k a top-p follows (`top_k_top_p_kept`) over rows an Explicit axis splits, as a served
    batch's logits lie, filters each row where it lies: its program holds no collective, and it keeps what the
    two keep in turn off the mesh (row 17288)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.telemetry import hlo

    rng = np.random.default_rng(17289)
    logits = jnp.asarray(rng.normal(scale=2.0, size=(8, 211)), jnp.float32)
    chained = decoding.chain((decoding.TopK(9), decoding.as_pytree(decoding.TopP(0.8))))
    mesh = jax.make_mesh((4,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:4])
    with jax.set_mesh(mesh):
        rows = jax.device_put(logits, NamedSharding(mesh, P("data")))
        step = jax.jit(lambda logits: chained(None, logits))
        compiled = step.lower(rows).compile()
        got = step(rows)
    collectives = {"all-gather", "all-reduce", "all-to-all", "collective-permute", "reduce-scatter"}
    held = [each.opcode for module in hlo.compiled_modules(compiled) for each in hlo.instructions(module)
            if each.opcode.removesuffix("-start") in collectives]
    assert not held, held
    np.testing.assert_array_equal(np.asarray(got), np.asarray(_in_turn(logits, 9, 0.8)))

