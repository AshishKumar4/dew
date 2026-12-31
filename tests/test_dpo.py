"""DPO: the preference loss (arXiv:2305.18290, equation 7) over windows of packed pairs, a pair's shared
prompt once, its reference read from the frozen `step.ema`; and the windows the preset packs, on one device
and over a split sequence, where a PPO objective over packed calls lies too."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from bank_support import identical
from jax.sharding import NamedSharding, PartitionSpec as P
from model_support import float64_twin
from placement_parity import layouts_agree, x64
from reference_error import assert_as_exact, assert_rows_near
from rl_support import TinyHead

from dew.batch import VALID_ROWS
from dew.data import Loading, Memory, presets
from dew.data.compile import compile
from dew.data.preferences import IDS_KEY, window_shape, windows
from dew.distributed.batches import shard_batch
from dew.layout import coordinates
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.inspection import Watched
from dew.nn.router_losses import sequence_router_moments
from dew.objectives.base import Step
from dew.objectives.lm.objective import LMObjective
from dew.objectives.rl import DPOObjective, PPOObjective
from dew.objectives.rl.ppo import OLD_VALUES_KEY, RETURNS_KEY, ValueHead
from dew.objectives.rl.preference import _halves
from dew.objectives.rl.sessions import HEAD_IDS_KEY, HEAD_LOG_PROBS_KEY, Call, Session, Status, pack
from dew.objectives.routing import ExpertBalance
from dew.telemetry.instrumentation import hlo_instructions
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

VOCAB = 8
PAIR = {"chosen": [1, 2, 3, 4], "rejected": [1, 2, 5],
        "chosen_mask": [0, 0, 1, 1], "rejected_mask": [0, 0, 1]}


def pair(prompt, chosen, rejected) -> dict[str, list[int]]:
    """A preference pair: each half `prompt` and its completion, which alone it scores."""
    halves = {"chosen": [*prompt, *chosen], "rejected": [*prompt, *rejected]}
    return {**halves, **{f"{name}_mask": [0] * len(prompt) + [1] * (len(half) - len(prompt))
                         for name, half in halves.items()}}


def test_a_preference_dataset_trains_as_the_preference_config_does():
    """`Trainer.fit` compiles a Dataset with the objective's own stages. DPO adds none, so one step over the
    windows `preferences.windows` packs of the pairs moves the policy exactly as one step over the same pairs
    through the preferences preset."""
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


def delta_net(value_heads: int) -> dict:
    """A gated delta net's `kinds` of `value_heads` heads."""
    return {"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": {
        "linear_num_key_heads": 2, "linear_num_value_heads": value_heads, "linear_key_head_dim": 8,
        "linear_value_head_dim": 8}}}}


DPO_VALUE_HEADS = 8
"""The packed-pairs hybrid's delta nets' value heads: eight. At two their few-element leaves (A_log and
dt_bias, a head's one each) held a per-draw error of a handful of roundings, heavy-tailed on AMD hosts past
what more draws resolve; more heads pool it."""
DPO_SEEDS = 512
"""Check 1's declared draws of the packed pairs against each pair a row, sized by `seeds_for` paired on an
AMD host, the most a host asked."""


@pytest.mark.parametrize("share", [True, False], ids=["shared", "whole"])
def test_packed_pairs_train_as_each_pair_a_row(share):
    """Pairs packed into windows (several pairs a window, a pair's shared prompt once where `share`) give a
    gated delta net hybrid's DPO loss, its rewards and the gradient in every parameter that the loss written
    out over each pair laid out a row, its halves scored apart, gives (check 1, over drawn weights and
    references, float64 truth): each half's completion scored from its own predecessors, a half's first token
    from the shared prompt's last, each pair's sums reduced by its number across the batch."""
    half, beta = 7, 0.5
    model = CausalTransformer(
        vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, head_dim=8, mlp_features=32,
        max_seq_len=2 * half, dtype="float32", layer_types=("linear_attention", "full_attention"),
        kinds=delta_net(DPO_VALUE_HEADS))
    rng = np.random.default_rng(5)

    def drawn(count: int) -> list[int]:
        return rng.integers(1, VOCAB, count).tolist()

    # The last pair's masks score every token: no prompt shared, each half's first token scored from nothing
    # and so counted in neither arm.
    rows = [pair(drawn(2 + index % 3), drawn(1 + index % 2), drawn(2)) for index in range(5)]
    rows.append(pair([], drawn(4), drawn(3)))
    laid = windows(rows, half, share=share, pairs_a_window=3)
    assert laid[IDS_KEY].shape[0] < len(rows)
    objective = DPOObjective(model, half - 1, beta=beta, pairs=3)
    ids, scored = np.zeros((2, 2 * len(rows), half), np.int32)
    for at, (name, row) in enumerate((name, row) for name in ("chosen", "rejected") for row in rows):
        ids[at, :len(row[name])], scored[at, :len(row[name])] = row[name], row[f"{name}_mask"]
    held = coordinates(valid=jnp.asarray(ids > 0), right_padded=True)

    @jax.jit
    def packed(params, reference):
        step = Step(step=jnp.asarray(0), key=jax.random.key(1), ema=reference)
        (loss, aux), grads = jax.value_and_grad(objective.scalar_loss, has_aux=True)(params, laid, step)
        return {"loss": loss, "chosen": aux.metrics["rewards/chosen"], "grads": grads}

    def each_row(model):
        scorer = LMObjective(model, half - 1)

        def loss(params, reference):
            policy, frozen = (jnp.where(scored[:, 1:] != 0, -scorer.token_scores(
                tree, ids, coordinates=held).losses, 0.0).sum(axis=1) for tree in (params, reference))
            chosen, rejected = jnp.split(beta * (policy - frozen), 2)
            return jnp.mean(-jax.nn.log_sigmoid(chosen - rejected)), jnp.mean(chosen)

        def run(params, reference):
            (value, chosen), grads = jax.value_and_grad(loss, has_aux=True)(params, reference)
            return {"loss": value, "chosen": chosen, "grads": grads}
        return jax.jit(run)

    initialized = jax.jit(objective.init)

    def draw(seed):
        # The reference another draw of the same model's weights.
        return initialized(jax.random.key(seed)), initialized(jax.random.fold_in(jax.random.key(seed), 1))

    # A user's module states no dtype of its own: its truth is the reference arm over the float64 draws,
    # its scores and rewards in a float64 run's output dtype (`in_float64`) where the run's are float32.
    assert_as_exact(packed, each_row(model), draw, "DPO over packed pairs, gated delta net hybrid",
                    seeds=DPO_SEEDS, truth_fn=each_row(float64_twin(model)))


# --- over a split sequence ------------------------------------------------------

PAIRS = [pair((at, at + 1), (at + 2, at + 3), ((at + 4) % 7 + 1, (at + 5) % 7 + 1)) for at in (1, 2, 3, 4)]
"""Four pairs of a shared prompt of two ids and two completions of two."""


def split_sequence(rows: int) -> jax.sharding.Mesh:
    """An Explicit mesh of `rows` by two positions."""
    axes = {"fsdp": rows, "sequence": 2} if rows > 1 else {"sequence": 2}
    return MeshSpec(**axes, explicit=tuple(axes)).build(jax.devices()[:2 * rows])


def calls(columns: int, **capacity) -> dict[str, np.ndarray]:
    """Four sessions of two prompts, each prompt shared by two, packed two rows of `columns`, each sampled
    id's support recorded where a `support_capacity` holds it."""
    sampled = (((3, 4, 5), (6, 7, 3)), ((4, 5, 6), (7, 1, 4)))
    sessions = []
    for group, pair_of in enumerate(sampled):
        for tokens in pair_of:
            support = {"support": tuple((token, token % 7 + 1) for token in tokens)} if capacity else {}
            call = Call((1 + group, 2 + group), tokens, (-0.5, -0.6, -0.4), "stop", 0, **support)
            sessions.append(Session("t", f"g{group}", 0, len(sessions), (call,), Status.COMPLETED,
                                    1.0 - len(sessions) / 2))
    return pack(sessions, columns, rows=2, share=True, **capacity)


def centered_calls() -> dict[str, np.ndarray]:
    batch, shape = calls(10, support_capacity=16), (2, 10)
    ramp = np.linspace(-0.5, 0.5, 20, dtype=np.float32).reshape(shape)
    return {**batch, HEAD_IDS_KEY: np.tile(np.int32([1, 2, 3, 4]), (*shape, 1)),
            HEAD_LOG_PROBS_KEY: np.full((*shape, 4), -np.log(4.0), np.float32),
            RETURNS_KEY: ramp, OLD_VALUES_KEY: -0.4 * ramp}


BALANCE = ExpertBalance(1e-2, aux_loss_alpha=1e-2, router_z_loss=1e-2)
MIXTURE = {"experts": 2, "top_k": 1, "bias": True}


def decoder(wide: bool = False, **settings) -> CausalTransformer:
    model = CausalTransformer(**{"vocab_size": VOCAB, "emb_features": 16, "num_layers": 1, "num_heads": 2,
                                 "head_dim": 8, "mlp_features": 32, "max_seq_len": 16, "dtype": "float32",
                                 **settings})
    return float64_twin(model) if wide else model


def dpo(inputs: int, wide: bool = False, *, moe: bool = True, **settings) -> DPOObjective:
    return DPOObjective(decoder(wide, mixture=MIXTURE if moe else None), inputs, beta=0.5, **settings)


def ppo(inputs: int, wide: bool = False, *, settings=None, **model) -> PPOObjective:
    actor = decoder(wide, **model)
    return PPOObjective(actor, inputs, critic=ValueHead(actor), **(settings or {}))


FILLED = {VALID_ROWS: np.asarray([1, 1, 1, 0], np.int32)}
SPLIT = {
    # Six ids a pair: an even window, its targets and predecessors an odd five.
    "a pair a window": (1, lambda wide: dpo(4, wide, moe=False, pairs=1),
                        lambda: windows(PAIRS[:2], 6, share=True, pairs_a_window=1), DPO_SEEDS),
    # A window of nine, the critic's eight inputs split.
    "a critic over shared prompts": (1, lambda wide: ppo(8, wide), lambda: calls(9), 16),
    # A window of ten, its nine targets, sampler's heads and router's queries odd.
    "a balanced actor and critic centering their scores": (
        1, lambda wide: ppo(9, wide, settings={"score_centering": True, "balance": BALANCE}, mixture=MIXTURE,
                            layer_types=("linear_attention",), kinds=delta_net(2)), centered_calls, None),
    "rows split too, one of them filler, balanced and watched": (
        2, lambda wide: dpo(4, wide, pairs=1, balance=BALANCE),
        lambda: {**windows(PAIRS, 6, share=True, pairs_a_window=1), **FILLED}, None),
    "rows split too, two pairs a window": (
        2, lambda wide: dpo(10, wide, pairs=2),
        lambda: windows(PAIRS * 2, 12, share=True, pairs_a_window=2, count=4, inputs=10), None),
    **{f"rows split too, a half a window of {width}": (
        2, lambda wide, width=width: dpo(width - 1, wide, segments=1),
        lambda width=width: {**windows(PAIRS, width, segments=1, count=4), **FILLED}, None)
       for width in (5, 9)},
}
"""Each packed batch over a split sequence (row 18806): its mesh's rows, its objective in float32 or its
float64 twin, its batch, and check 1's declared draws, or None where its one draw is held near."""


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("case", SPLIT)
def test_a_packed_preference_or_rollout_batch_trains_over_a_split_sequence_as_on_one_device(case):
    """The loss (a critic's values, summed) and its gradient in every parameter, over the batch as a run
    splits it."""
    rows, build, batch_of, seeds = SPLIT[case]
    mesh, batch, objective = split_sequence(rows), batch_of(), build(wide=False)
    split = shard_batch(mesh, batch)
    assert split[IDS_KEY].shape[-1] % 2 or "sequence" in split[IDS_KEY].sharding.spec

    def loss(objective, params, reference, batch):
        if case == "a critic over shared prompts":
            return jnp.sum(objective.values(params, batch))
        step = Step(step=jnp.asarray(0), key=jax.random.key(3), ema=reference,
                    watched=Watched(modules=("*",)) if "watched" in case else None)
        return objective.scalar_loss(params, batch, step)[0]

    gradients = {wide: jax.jit(jax.value_and_grad(functools.partial(loss, built)))
                 for wide, built in ((False, objective), (True, build(wide=True)))}

    def run(layout, params, reference):
        if layout is None:
            return gradients[x64()](params, reference, batch)
        with jax.set_mesh(layout):
            return gradients[x64()](*jax.device_put((params, reference), NamedSharding(layout, P())), split)

    initialized = jax.jit(objective.init)

    def draw(seed):
        return initialized(jax.random.key(seed)), initialized(jax.random.key(seed + 100))

    if seeds is not None:
        layouts_agree(run, draw, case, mesh, None, seeds=seeds)
        return
    for got, held in zip(*(jax.tree.leaves(run(layout, *draw(0))) for layout in (mesh, None)), strict=True):
        got, held = (np.asarray(side, np.float64).reshape(-1, side.shape[-1] if side.ndim else 1)
                     for side in (got, held))
        assert_rows_near(got, held, case, scaled=1e-5)


@pytest.mark.mesh(devices=4)
def test_a_pairs_halves_are_summed_where_their_rows_lie():
    """Each pair's scores are reduced on its row's own devices, which exchange a number a pair and never a
    row's tokens (row 18992)."""
    mesh = split_sequence(2)
    batch = shard_batch(mesh, windows(PAIRS * 2, 12, share=True, pairs_a_window=2, count=4, inputs=11))
    spread = NamedSharding(mesh, P("fsdp", "sequence"))
    width = batch[IDS_KEY].shape[1] - 1
    assert width % 2 == 0 and width > 4, width
    values = jax.device_put(jnp.ones((4, width), jnp.float32), spread)
    batch = {name: jax.device_put(value, spread) if value.ndim == 2 and value.shape[1] == width else value
             for name, value in batch.items()}

    def halves(values, batch):
        return _halves(values, batch, jnp.ones_like(values), halved=False, pairs=2)

    with jax.set_mesh(mesh):
        sums = jax.jit(halves)(values, batch)
        compiled = jax.jit(jax.value_and_grad(lambda values, batch: sum(
            map(jnp.sum, halves(values, batch)[:2])))).lower(values, batch).compile()
    assert all(side.sharding.spec == P("fsdp", None) for side in sums)
    moved = [instruction.dims or (0,) for instruction in hlo_instructions(compiled).values()
             if instruction.op in ("all-reduce", "all-gather", "reduce-scatter")]
    assert moved and all(max(dims) <= 4 for dims in moved), moved


@pytest.mark.mesh(devices=2)
def test_a_routers_moments_over_a_split_sequence_read_rows_split_otherwise():
    """A router's moments of scores split by position, beside a mask split by row, sum over the sequence
    once, in value and gradient."""
    rng = np.random.default_rng(188063)
    scores = jnp.asarray(rng.normal(size=(4, 8, 2)) * 0.3, jnp.float32)
    chosen, valid = rng.integers(0, 2, (4, 8, 1)).astype(np.int32), rng.integers(0, 2, (4, 8)).astype(bool)
    moments = jax.jit(jax.value_and_grad(
        lambda scores, chosen, valid: jnp.sum(sequence_router_moments(scores, chosen, valid).scores)))
    value, gradient = moments(scores, chosen, valid)
    mesh = split_sequence(1)
    with jax.set_mesh(mesh):
        got, pulled = moments(*(jax.device_put(side, NamedSharding(mesh, spec)) for side, spec in (
            (scores, P(None, "sequence")), (chosen, P(None, "sequence")), (valid, P("sequence")))))
    assert_rows_near(np.asarray([[got]]), np.asarray([[value]]), "a split router's moments", scaled=1e-5)
    for got_rows, held in zip(np.asarray(pulled), np.asarray(gradient), strict=True):
        assert_rows_near(got_rows, held, "a split router's moments' gradient", scaled=1e-5)
