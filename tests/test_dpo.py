"""DPO: the preference loss against TRL, and the objective around it.

`preference_logsigmoid_terms`, averaged over pairs as `DPOObjective` does,
must match TRL 1.12's DPO path with the defaults (`sigmoid` loss,
`reverse_kl`): the reference is tests/fixtures/rl/dpo.npz, which
tools/parity_dpo.py writes by running TRL's own `DPOTrainer._compute_loss`
on fixed logits. `DPOObjective` composes that term with the
chunked head's per-token log-probabilities over windows of packed pairs, reading the reference from the
frozen `step.ema`, and `presets.preferences` packs the windows it trains on, a pair's shared prompt once.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact, recording
from rl_support import TinyHead

from dew.data import Loading, Memory, presets
from dew.data.compile import compile
from dew.data.preferences import IDS_KEY, pair_windows, window_shape, windows
from dew.objectives.base import Step
from dew.objectives.rl import DPOObjective
from dew.training import TrainerAdvanced

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "rl" / "dpo.npz"
VOCAB = 8
PAIRS = 2
WIDTH = 6


@pytest.fixture(scope="module")
def reference():
    return recording(FIXTURE)


# --- the objective -------------------------------------------------------------

def pairs(seed=0):
    """Two pairs of full-length rows, `[PAIRS, 2, WIDTH]`, ids and completion masks, a shared prompt of two
    ids under the mask."""
    rng = np.random.RandomState(seed)
    ids = rng.randint(0, VOCAB, (PAIRS, 2, WIDTH)).astype(np.int32)
    ids[:, 1, :2] = ids[:, 0, :2]
    mask = np.ones((PAIRS, 2, WIDTH), np.int32)
    mask[:, :, :2] = 0
    mask[0, 1, 4:] = 0
    return ids, mask


def pair_batch(seed=0):
    """`pairs(seed)` as the windows a DPO run trains on."""
    return pair_windows(*pairs(seed))


def test_a_misbuilt_objective_is_refused():
    with pytest.raises(ValueError):
        DPOObjective(TinyHead(vocab_size=VOCAB), WIDTH - 1, beta=0.0)


# --- the source ------------------------------------------------------------------


PAIR = {"chosen": [1, 2, 3, 4], "rejected": [1, 2, 5],
        "chosen_mask": [0, 0, 1, 1], "rejected_mask": [0, 0, 1]}


def test_a_preference_dataset_trains_as_the_preference_config_does():
    """`Trainer.fit` compiles a Dataset with the objective's own stages.
    DPO adds none, so one step over the windows `preferences.windows` packs of the pairs moves the policy
    exactly as one step over the same pairs through the preferences preset."""
    import optax
    from bank_support import identical

    from dew.training import Layout, Trainer

    held = [PAIR] * 8

    def trained(data):
        trainer = Trainer(DPOObjective(TinyHead(vocab_size=8), 3), optax.sgd(0.1), key=jax.random.key(0),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
        return trainer.fit(data, steps=1).variables

    # The preset's windows, as wide as its `seq_len` lays them (`window_shape`).
    laid = windows(held, 4, inputs=window_shape(4)[0])
    rows = [{key: value[at] for key, value in laid.items()} for at in range(len(laid[IDS_KEY]))]
    identical(trained(Memory(rows).batch(len(rows))),
              trained(compile(Memory(held).pipe(presets.preferences, seq_len=4, batch=len(rows)),
                              read="memory", loading=Loading(workers=0))))


@pytest.mark.parametrize("share", [True, False], ids=["shared", "whole"])
@pytest.mark.parametrize("kind", ["attention", "gated delta net hybrid", "one document a row"])
def test_packed_pairs_train_as_each_pair_a_row(kind, share):
    """Pairs packed into windows (`preferences.windows`: several pairs a window, a pair's shared prompt once
    where `share`; a user's model that reads one document a row one half a window, `segments=1`) give the
    DPO loss, its rewards and the gradient in every parameter that each pair laid out a row, its halves
    scored apart, gives (check 1, over drawn weights and references, float64 truth): each half's completion
    scored from its own predecessors, a half's first token from the shared prompt's last, each pair's sums
    reduced by its number across the batch (`pair_numbers`)."""
    from model_support import TINY_DECODER, float64_twin
    from optim_support import in_float64

    from dew.batch import coordinates
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm.objective import LMObjective
    from dew.rl.surrogate import preference_logsigmoid_terms

    half = 7
    segments = 1 if kind == "one document a row" else None
    if kind == "one document a row":
        from capability_modules import TokenModel as UserTokens

        model = UserTokens(vocab_size=VOCAB)
    elif kind == "attention":
        model = CausalTransformer(vocab_size=VOCAB, **{**TINY_DECODER, "max_seq_len": 2 * half},
                                  dtype="float32")
    else:
        model = CausalTransformer(
            vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, head_dim=8, mlp_features=32,
            max_seq_len=2 * half, dtype="float32", layer_types=("linear_attention", "full_attention"),
            kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": {
                "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 8,
                "linear_value_head_dim": 8}}}})
    rng = np.random.default_rng(5)
    rows = []
    for index in range(5):
        prompt = rng.integers(1, VOCAB, 2 + index % 3).tolist()
        chosen = prompt + rng.integers(1, VOCAB, 1 + index % 2).tolist()
        rejected = prompt + rng.integers(1, VOCAB, 2).tolist()
        rows.append({"chosen": chosen, "rejected": rejected,
                     "chosen_mask": [0] * len(prompt) + [1] * (len(chosen) - len(prompt)),
                     "rejected_mask": [0] * len(prompt) + [1] * (len(rejected) - len(prompt))})
    # A pair of default masks, every token a completion's: no prompt shared, each half's first token
    # scored from nothing and so counted in neither arm.
    rows.append({"chosen": rng.integers(1, VOCAB, 4).tolist(),
                 "rejected": rng.integers(1, VOCAB, 3).tolist()})
    rows[-1].update({"chosen_mask": [1] * 4, "rejected_mask": [1] * 3})
    pairs = 1 if segments == 1 else 3
    laid = windows(rows, half, share=share, segments=segments, pairs_a_window=pairs)
    assert laid[IDS_KEY].shape[0] < len(rows) or segments == 1
    objective = DPOObjective(model, half - 1, beta=0.5, segments=segments, pairs=pairs)
    ids = np.zeros((2 * len(rows), half), np.int32)
    marks = np.zeros((2 * len(rows), half), np.float32)
    for index, row in enumerate(rows):
        for side, name in enumerate(("chosen", "rejected")):
            ids[side * len(rows) + index, :len(row[name])] = row[name]
            marks[side * len(rows) + index, :len(row[name])] = row[f"{name}_mask"]
    held = coordinates(valid=jnp.asarray(ids > 0), right_padded=True)

    def packed(objective):
        def run(params, reference):
            step = Step(step=jnp.asarray(0), key=jax.random.key(1), ema=reference)
            (loss, aux), grads = jax.value_and_grad(objective.scalar_loss, has_aux=True)(params, laid, step)
            return {"loss": loss, "chosen": aux.metrics["rewards/chosen"], "grads": grads}
        return jax.jit(run)

    def each_row(model):
        scorer = LMObjective(model, half - 1)

        def run(params, reference):
            def loss(params):
                policy, frozen = (-scorer.token_scores(tree, ids, coordinates=held).losses
                                  for tree in (params, reference))
                shifted = jnp.asarray(marks[:, 1:])
                halves = [jnp.split(values, 2) for values in (policy, frozen)]
                terms, (chosen, _) = preference_logsigmoid_terms(
                    halves[0][0], halves[0][1], halves[1][0], halves[1][1], *jnp.split(shifted, 2), 0.5)
                return jnp.mean(terms), jnp.mean(chosen)
            (value, chosen), grads = jax.value_and_grad(loss, has_aux=True)(params)
            return {"loss": value, "chosen": chosen, "grads": grads}
        return jax.jit(run)

    # A user's module states no dtype of its own: its truth is the reference arm over the float64 draws,
    # its scores and rewards in a float64 run's output dtype (`in_float64`) where the run's are float32.
    truth_fn = in_float64(each_row(model)) if segments == 1 else each_row(float64_twin(model))

    initialized = jax.jit(objective.init)

    def draw(seed):
        # The reference another draw of the same model's weights.
        return initialized(jax.random.key(seed)), initialized(jax.random.fold_in(jax.random.key(seed), 1))

    assert_as_exact(packed(objective), each_row(model), draw, f"DPO over packed pairs, {kind}",
                    seeds=48, truth_fn=truth_fn)
