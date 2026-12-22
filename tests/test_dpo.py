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
from reference_error import assert_as_exact, dew_path, recording
from rl_support import TinyHead

from dew.data import Loading, Memory, presets
from dew.data.compile import compile
from dew.data.preferences import IDS_KEY, window_shape, windows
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


DPO_VALUE_HEADS = 8
"""The packed-pairs hybrid's delta nets' value heads: eight. At two their few-element leaves (A_log and
dt_bias, a head's one each) held a per-draw error of a handful of roundings, heavy-tailed on AMD hosts past
what more draws resolve; more heads pool it."""
DPO_SEEDS = 512
"""Check 1's declared draws of the packed pairs against each pair a row, sized by `seeds_for` paired on an
AMD host, the most a host asked."""


@pytest.mark.parametrize("share", [True, False], ids=["shared", "whole"])
def test_packed_pairs_train_as_each_pair_a_row(share):
    """Pairs packed into windows (`preferences.windows`: several pairs a window, a pair's shared prompt once
    where `share`) give a gated delta net hybrid's DPO loss, its rewards and the gradient in every parameter
    that each pair laid out a row, its halves scored apart, gives (check 1, over drawn weights and
    references, float64 truth): each half's completion scored from its own predecessors, a half's first
    token from the shared prompt's last, each pair's sums reduced by its number across the batch."""
    from model_support import float64_twin

    from dew.layout import coordinates
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.lm.objective import LMObjective
    from dew.rl.surrogate import preference_logsigmoid_terms

    half = 7
    model = CausalTransformer(
        vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, head_dim=8, mlp_features=32,
        max_seq_len=2 * half, dtype="float32", layer_types=("linear_attention", "full_attention"),
        kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": {
            "linear_num_key_heads": 2, "linear_num_value_heads": DPO_VALUE_HEADS, "linear_key_head_dim": 8,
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
    pairs = 3
    laid = windows(rows, half, share=share, pairs_a_window=pairs)
    assert laid[IDS_KEY].shape[0] < len(rows)
    objective = DPOObjective(model, half - 1, beta=0.5, pairs=pairs)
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
    truth_fn = each_row(float64_twin(model))

    initialized = jax.jit(objective.init)

    def draw(seed):
        # The reference another draw of the same model's weights.
        return initialized(jax.random.key(seed)), initialized(jax.random.fold_in(jax.random.key(seed), 1))

    assert_as_exact(packed(objective), each_row(model), draw, "DPO over packed pairs, gated delta net hybrid",
                    seeds=DPO_SEEDS, truth_fn=truth_fn)


@pytest.mark.mesh(devices=4)
def test_packed_shared_prefix_dpo_and_ppo_critic_run_on_explicit_sequence_mesh():
    """Row 18806: packed shared-prefix `DPOObjective` (on Explicit `sequence=2` AND 4-device Explicit
    `fsdp=2 x sequence=2` with `VALID_ROWS`, `ExpertBalance`, and `Watched`) and packed shared-prompt
    `PPOObjective` (both `values` critic AND full `score_centering=True` + `ExpertBalance` loss on `W=10`
    Explicit `sequence=2`) execute end-to-end with exact forward/gradient parity."""
    import optax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from model_support import float64_twin
    from reference_error import as_given

    from dew.distributed.batches import shard_batch
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.rl import PPOObjective
    from dew.objectives.rl.ppo import ValueHead
    from dew.objectives.rl.sessions import Call, Session, Status, pack
    from dew.training import Layout, MeshSpec, Trainer

    mesh = MeshSpec(sequence=2, explicit=("sequence",)).build(jax.devices()[:2])
    rep_sh = NamedSharding(mesh, P())
    # Packed shared-prefix DPO windows: 6 unique tokens/pair -> `inputs=4, finals=2, W=6` (even, split on
    # `sequence=2`, while `tokens[:, 1:]` and `predecessors[:, 1:]` have odd width 5).
    held = [
        {"chosen": [1, 2, 3, 4], "rejected": [1, 2, 5, 6],
         "chosen_mask": [0, 0, 1, 1], "rejected_mask": [0, 0, 1, 1]},
        {"chosen": [2, 3, 4, 5], "rejected": [2, 3, 6, 7],
         "chosen_mask": [0, 0, 1, 1], "rejected_mask": [0, 0, 1, 1]},
    ]
    laid = windows(held, 6, share=True, pairs_a_window=1)
    assert laid[IDS_KEY].shape[-1] == 6
    rows = [{key: value[at] for key, value in laid.items()} for at in range(len(laid[IDS_KEY]))]
    model = CausalTransformer(vocab_size=VOCAB, emb_features=32, num_layers=1, num_heads=2, head_dim=16,
                              mlp_features=64, max_seq_len=12, dtype="float32")
    obj = DPOObjective(model, 4, beta=0.5, pairs=1)
    seq_trainer = Trainer(obj, optax.sgd(0.1), mesh=mesh, key=jax.random.key(18806),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
    seq_state = seq_trainer.fit(Memory(rows).batch(len(rows)), steps=1)
    assert int(seq_state.step) == 1
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(seq_state.variables))

    def dpo_vg(objective, batch):
        def run(params, ref):
            step = Step(step=jnp.asarray(0), key=jax.random.key(1), ema=ref)
            (loss, _), grads = jax.value_and_grad(objective.scalar_loss, has_aux=True)(params, batch, step)
            return loss, grads
        return jax.jit(run)

    sh_dpo_batch = shard_batch(mesh, laid)
    run_dpo_sh = dpo_vg(obj, sh_dpo_batch)
    run_dpo_ref = dpo_vg(obj, laid)
    run_dpo_truth = dpo_vg(DPOObjective(float64_twin(model), 4, beta=0.5, pairs=1), laid)

    def dpo_sharded(params, ref):
        p_sh = jax.tree.map(lambda x: jax.device_put(x, rep_sh), params)
        r_sh = jax.tree.map(lambda x: jax.device_put(x, rep_sh), ref)
        with jax.set_mesh(mesh):
            loss, grads = run_dpo_sh(p_sh, r_sh)
        return jax.device_put(loss, jax.devices()[0]), jax.tree.map(
            lambda g: jax.device_put(g, jax.devices()[0]), grads)

    init_dpo = jax.jit(obj.init)
    assert_as_exact(
        as_given(dpo_sharded), dew_path(run_dpo_ref),
        lambda seed: (init_dpo(jax.random.key(seed)), init_dpo(jax.random.key(seed + 100))),
        "packed shared-prefix DPO on explicit sequence=2", seeds=DPO_SEEDS, truth_fn=run_dpo_truth)

    # Packed shared-prompt PPO critic on Explicit `sequence=2`: `W=9`, critic inputs `W - 1 = 8` (multiple
    # of 4 -> sequence-parallel `values` gathered by `_predicted` and aligned by `onto_ids`).
    calls = (
        Call((1, 2), (3, 4), (-0.5, -0.6), "stop", 0),
        Call((1, 2), (5, 6), (-0.4, -0.7), "stop", 0),
        Call((2, 3), (4, 5), (-0.3, -0.8), "stop", 0),
        Call((2, 3), (6, 7), (-0.6, -0.5), "stop", 0),
    )
    sessions = [
        Session("t", "g0", 0, 0, (calls[0],), Status.COMPLETED, 1.0),
        Session("t", "g0", 0, 1, (calls[1],), Status.COMPLETED, -1.0),
        Session("t", "g1", 0, 2, (calls[2],), Status.COMPLETED, 0.5),
        Session("t", "g1", 0, 3, (calls[3],), Status.COMPLETED, -0.5),
    ]
    packed_rl = pack(sessions, 9, rows=2, share=True)
    ppo = PPOObjective(model, 8, critic=ValueHead(model))
    ppo_f64 = PPOObjective(float64_twin(model), 8, critic=ValueHead(float64_twin(model)))
    init_ppo = jax.jit(ppo.init)

    def ppo_vg(objective, batch):
        return jax.jit(lambda v: jax.value_and_grad(lambda tree: jnp.sum(objective.values(tree, batch)))(v))

    sh_rl_batch = shard_batch(mesh, packed_rl)
    run_ppo_sh = ppo_vg(ppo, sh_rl_batch)
    run_ppo_ref = ppo_vg(ppo, packed_rl)
    run_ppo_truth = ppo_vg(ppo_f64, packed_rl)

    def ppo_sharded(variables):
        v_sh = jax.tree.map(lambda x: jax.device_put(x, rep_sh), variables)
        with jax.set_mesh(mesh):
            total, grads = run_ppo_sh(v_sh)
        return jax.device_put(total, jax.devices()[0]), jax.tree.map(
            lambda g: jax.device_put(g, jax.devices()[0]), grads)

    assert_as_exact(
        as_given(ppo_sharded), dew_path(run_ppo_ref),
        lambda seed: (init_ppo(jax.random.key(seed)),),
        "packed shared-prompt PPO critic on explicit sequence=2", seeds=16, truth_fn=run_ppo_truth)
    _check_packed_ppo_loss_and_fsdp_sequence_dpo(mesh)


def _check_packed_ppo_loss_and_fsdp_sequence_dpo(seq_mesh) -> None:
    """Row 18806: full packed `PPOObjective(..., score_centering=True, balance=ExpertBalance(...)).loss` on
    `W=10` Explicit `sequence=2` (odd `W - 1 = 9` targets/heads/router queries) and packed `DPOObjective`
    with `VALID_ROWS` repeat row, `ExpertBalance`, and `Watched` on 4-device Explicit `fsdp=2 x sequence=2`
    both match their unsharded references in forward and backward."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.distributed.batches import shard_batch
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.objectives.rl import PPOObjective
    from dew.objectives.rl.ppo import OLD_VALUES_KEY, RETURNS_KEY, ValueHead
    from dew.objectives.rl.sessions import (
        HEAD_IDS_KEY,
        HEAD_LOG_PROBS_KEY,
        SUPPORT_COLUMNS_KEY,
        SUPPORT_KEY,
        Call,
        Session,
        Status,
        pack,
    )
    from dew.objectives.routing import ExpertBalance

    def assert_vg_near(got_v, got_g, ref_v, ref_g, label: str) -> None:
        assert_rows_near(np.asarray([[got_v]], np.float64), np.asarray([[ref_v]], np.float64),
                         f"{label} loss", scaled=1e-5)
        for got, ref in zip(jax.tree.leaves(got_g), jax.tree.leaves(ref_g), strict=True):
            g, r = np.asarray(got, np.float64), np.asarray(ref, np.float64)
            assert_rows_near(g.reshape(-1, g.shape[-1]), r.reshape(-1, r.shape[-1]),
                             f"{label} grad", scaled=1e-5)

    moe = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                            mlp_features=32, max_seq_len=16, dtype="float32",
                            mixture={"experts": 2, "top_k": 1, "bias": True})
    # 1. Full packed PPO loss with score centering + ExpertBalance at W=10 on Explicit `sequence=2` (uses
    #    a linear-attention MoE decoder so `W - 1 = 9` is valid while `(2, 10)` batch columns are genuinely
    #    sequence-sharded `P(None, "sequence")`).
    gdn_moe = CausalTransformer(
        vocab_size=VOCAB, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
        mlp_features=32, max_seq_len=16, dtype="float32",
        layer_types=("linear_attention",),
        kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": {
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4}}}},
        mixture={"experts": 2, "top_k": 1, "bias": True})
    calls = (
        Call((1, 2), (3, 4, 5), (-0.5, -0.6, -0.4), "stop", 0, support=((3, 4), (4, 5), (5, 6))),
        Call((1, 2), (6, 7, 3), (-0.4, -0.7, -0.5), "stop", 0, support=((6, 7), (7, 1), (3, 4))),
        Call((2, 3), (4, 5, 6), (-0.3, -0.8, -0.6), "stop", 0, support=((4, 5), (5, 6), (6, 7))),
        Call((2, 3), (7, 1, 4), (-0.6, -0.5, -0.3), "stop", 0, support=((7, 1), (1, 2), (4, 5))),
    )
    sessions = [
        Session("t", "g0", 0, 0, (calls[0],), Status.COMPLETED, 1.0),
        Session("t", "g0", 0, 1, (calls[1],), Status.COMPLETED, -1.0),
        Session("t", "g1", 0, 2, (calls[2],), Status.COMPLETED, 0.5),
        Session("t", "g1", 0, 3, (calls[3],), Status.COMPLETED, -0.5),
    ]
    ppo_batch = pack(sessions, 10, rows=2, share=True, support_capacity=16)
    assert ppo_batch[IDS_KEY].shape == (2, 10)
    assert ppo_batch[SUPPORT_KEY].shape == (2, 16)
    ppo_batch = {
        **ppo_batch,
        HEAD_IDS_KEY: np.broadcast_to(np.asarray([1, 2, 3, 4], np.int32), (2, 10, 4)).copy(),
        HEAD_LOG_PROBS_KEY: np.full((2, 10, 4), -np.log(4.0), np.float32),
        RETURNS_KEY: np.linspace(-0.5, 0.5, 20, dtype=np.float32).reshape(2, 10),
        OLD_VALUES_KEY: np.linspace(0.2, -0.2, 20, dtype=np.float32).reshape(2, 10),
    }
    ppo = PPOObjective(gdn_moe, 9, critic=ValueHead(gdn_moe), score_centering=True,
                       balance=ExpertBalance(1e-2, aux_loss_alpha=1e-2, router_z_loss=1e-2))
    ppo_vars = ppo.init(jax.random.key(188061))
    seq_rep = NamedSharding(seq_mesh, P())
    sh_ppo_batch = shard_batch(seq_mesh, ppo_batch)
    assert isinstance(sh_ppo_batch[IDS_KEY].sharding, NamedSharding)
    assert sh_ppo_batch[IDS_KEY].sharding.spec == P(None, "sequence")
    assert isinstance(sh_ppo_batch[SUPPORT_COLUMNS_KEY].sharding, NamedSharding)
    assert sh_ppo_batch[SUPPORT_COLUMNS_KEY].sharding.spec == P(None, "sequence")
    sh_ppo_vars = jax.tree.map(lambda x: jax.device_put(x, seq_rep), ppo_vars)

    def ppo_loss_vg(objective, batch):
        return jax.jit(jax.value_and_grad(
            lambda v: objective.scalar_loss(v, batch, Step(step=jnp.asarray(0), key=jax.random.key(2),
                                                           ema=None))[0]))

    ref_pv, ref_pg = ppo_loss_vg(ppo, ppo_batch)(ppo_vars)
    with jax.set_mesh(seq_mesh):
        got_pv, got_pg = ppo_loss_vg(ppo, sh_ppo_batch)(sh_ppo_vars)
    assert_vg_near(got_pv, got_pg, ref_pv, ref_pg, "packed W=10 PPO centered+support+balance")
    _check_fsdp_sequence_dpo_and_cross_axis_moments(seq_mesh, moe, assert_vg_near)


def _check_fsdp_sequence_dpo_and_cross_axis_moments(seq_mesh, moe, assert_vg_near) -> None:
    """Row 18806: packed `DPOObjective` with `VALID_ROWS`, `ExpertBalance`, and `Watched` on Explicit
    `fsdp=2 x sequence=2`, plus `sequence_router_moments` under cross-axis `P(None, "sequence", None)` vs
    `P("sequence", None)` placement (zero duplicate mesh axis in `sum_sequence`)."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.batch import VALID_ROWS
    from dew.distributed.batches import shard_batch
    from dew.nn.inspection import Watched
    from dew.nn.moe import sequence_router_moments
    from dew.objectives.routing import ExpertBalance
    from dew.training import MeshSpec

    fsdp_seq = MeshSpec(fsdp=2, sequence=2, explicit=("fsdp", "sequence")).build(jax.devices()[:4])
    fs_rep = NamedSharding(fsdp_seq, P())
    held4 = [
        {"chosen": [1, 2, 3, 4], "rejected": [1, 2, 5, 6],
         "chosen_mask": [0, 0, 1, 1], "rejected_mask": [0, 0, 1, 1]},
        {"chosen": [2, 3, 4, 5], "rejected": [2, 3, 6, 7],
         "chosen_mask": [0, 0, 1, 1], "rejected_mask": [0, 0, 1, 1]},
        {"chosen": [3, 4, 5, 6], "rejected": [3, 4, 7, 1],
         "chosen_mask": [0, 0, 1, 1], "rejected_mask": [0, 0, 1, 1]},
        {"chosen": [4, 5, 6, 7], "rejected": [4, 5, 1, 2],
         "chosen_mask": [0, 0, 1, 1], "rejected_mask": [0, 0, 1, 1]},
    ]
    dpo4_batch = {**windows(held4, 6, share=True, pairs_a_window=1),
                  VALID_ROWS: np.asarray([1, 1, 1, 0], np.int32)}
    dpo_moe = DPOObjective(moe, 4, beta=0.5, pairs=1,
                           balance=ExpertBalance(1e-2, aux_loss_alpha=1e-2, router_z_loss=1e-2))
    dpo_p = dpo_moe.init(jax.random.key(188062))
    dpo_r = dpo_moe.init(jax.random.key(188063))
    sh_dpo4 = shard_batch(fsdp_seq, dpo4_batch)
    sh_p, sh_r = (jax.tree.map(lambda x: jax.device_put(x, fs_rep), tree) for tree in (dpo_p, dpo_r))

    def dpo_loss_vg(objective, batch):
        return jax.jit(jax.value_and_grad(
            lambda p, r: objective.scalar_loss(
                p, batch, Step(step=jnp.asarray(0), key=jax.random.key(3), ema=r,
                               watched=Watched(modules=("*",))))[0]))

    ref_dv, ref_dg = dpo_loss_vg(dpo_moe, dpo4_batch)(dpo_p, dpo_r)
    with jax.set_mesh(fsdp_seq):
        got_dv, got_dg = dpo_loss_vg(dpo_moe, sh_dpo4)(sh_p, sh_r)
    assert_vg_near(got_dv, got_dg, ref_dv, ref_dg, "packed FSDP x sequence DPO VALID_ROWS+balance+watched")

    # Row 18992: row-local pair reductions keep `_halves` outputs sharded on Explicit `fsdp` (and combine
    # only compact `[R_local, pairs]` partials across `sequence=2`) for both multi-pair packed and
    # `segments=1` halved batches without gathering token-scale tensors across `fsdp` or `sequence`.
    from dew.objectives.rl.preference import _halves
    from dew.telemetry.instrumentation import hlo_instructions

    packed2_batch = windows(held4 * 2, 12, share=True, pairs_a_window=2, count=4, inputs=10)
    sh_p2 = shard_batch(fsdp_seq, packed2_batch)
    dpo_p2 = DPOObjective(moe, 10, beta=0.5, pairs=2)
    ref_p2v, ref_p2g = dpo_loss_vg(dpo_p2, packed2_batch)(dpo_p, dpo_r)
    with jax.set_mesh(fsdp_seq):
        got_p2v, got_p2g = dpo_loss_vg(dpo_p2, sh_p2)(sh_p, sh_r)
        # Target width = `14` (divisible by `sequence=2`): pass genuinely sequence-sharded values
        # `P("fsdp", "sequence")` and verify compiled fwd+bwd collectives stay pair-scale (`<= 2 * pairs`),
        # never gathering token-width arrays (`width >= 14`).
        packed2_h = windows(held4 * 2, 12, share=True, pairs_a_window=2, count=4, inputs=11)
        sh_p2_h = shard_batch(fsdp_seq, packed2_h)
        seq_spec = NamedSharding(fsdp_seq, P("fsdp", "sequence"))
        tgt_w = sh_p2_h[IDS_KEY].shape[1] - 1
        assert tgt_w % 2 == 0 and tgt_w >= 8, tgt_w
        vals_sh = jax.device_put(jnp.ones((4, tgt_w), jnp.float32), seq_spec)
        sh_p2_seq = {k: (jax.device_put(v, seq_spec) if isinstance(v, jax.Array) and v.ndim == 2
                         and v.shape[1] == tgt_w else v) for k, v in sh_p2_h.items()}
        def halves_fn(v, b):
            return _halves(v, b, jnp.ones_like(v), halved=False, pairs=2)
        c_sh, r_sh, w_sh = jax.jit(halves_fn)(vals_sh, sh_p2_seq)
        halves_vg = jax.jit(jax.value_and_grad(lambda v, b: jnp.sum(halves_fn(v, b)[0]
                                                                    + halves_fn(v, b)[1])))
        halves_exe = halves_vg.lower(vals_sh, sh_p2_seq).compile()
    assert c_sh.sharding.spec == P("fsdp", None) and r_sh.sharding.spec == P("fsdp", None)
    assert w_sh.sharding.spec == P("fsdp", None)
    pair_comms = [i for i in hlo_instructions(halves_exe).values()
                  if i.op in ("all-reduce", "all-gather", "reduce-scatter")]
    assert pair_comms and all(max(i.dims or (0,)) <= 4 for i in pair_comms), pair_comms
    assert_vg_near(got_p2v, got_p2g, ref_p2v, ref_p2g, "packed 2-pair FSDP x sequence DPO row-local")

    for width in (5, 9):
        halved_batch = {**windows(held4, width, segments=1, count=4),
                        VALID_ROWS: np.asarray([1, 1, 1, 0], np.int32)}
        sh_hb = shard_batch(fsdp_seq, halved_batch)
        dpo_h = DPOObjective(moe, width - 1, beta=0.5, segments=1)
        ref_hv, ref_hg = dpo_loss_vg(dpo_h, halved_batch)(dpo_p, dpo_r)
        with jax.set_mesh(fsdp_seq):
            got_hv, got_hg = dpo_loss_vg(dpo_h, sh_hb)(sh_p, sh_r)
        assert_vg_near(got_hv, got_hg, ref_hv, ref_hg,
                       f"halved segments=1 W={width} FSDP x sequence DPO row-local")

    rm_rng = np.random.default_rng(188063)
    rm_scores = jnp.asarray(rm_rng.normal(size=(4, 8, 2)) * 0.3, jnp.float32)
    rm_idx = jnp.asarray(rm_rng.integers(0, 2, size=(4, 8, 1)), jnp.int32)
    rm_valid = jnp.asarray(rm_rng.integers(0, 2, size=(4, 8)), bool)
    ref_rv, ref_rg = jax.jit(jax.value_and_grad(
        lambda s: jnp.sum(sequence_router_moments(s, rm_idx, rm_valid).scores)))(rm_scores)
    with jax.set_mesh(seq_mesh):
        sh_s = jax.device_put(rm_scores, NamedSharding(seq_mesh, P(None, "sequence", None)))
        sh_i = jax.device_put(rm_idx, NamedSharding(seq_mesh, P(None, "sequence", None)))
        sh_v = jax.device_put(rm_valid, NamedSharding(seq_mesh, P("sequence", None)))
        got_rv, got_rg = jax.jit(jax.value_and_grad(
            lambda s: jnp.sum(sequence_router_moments(s, sh_i, sh_v).scores)))(sh_s)
    assert_vg_near(got_rv, (got_rg,), ref_rv, (ref_rg,), "cross-axis sequence_router_moments")
