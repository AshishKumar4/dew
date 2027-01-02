"""A looped model's pass count drawn per microbatch from a bounded law
(`dew.training.phase_passes.SampledPasses`, row 7660)."""


import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from reference_error import assert_as_exact, dew_path
from test_pass_weights import PASS_SEEDS, looped

from dew.batch import LOOP_PASSES
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.objectives.base import Step
from dew.objectives.lm.objective import LMObjective
from dew.training.phase_passes import SampledPasses

DRAWS = 2_500
"""The microbatches a seed's key draws a law's counts at."""

SEEDS = 8
"""The keys a law's shares are read over (`sampling_gate.assert_draws_as_declared`)."""


CAP = 3
"""The cap of the trainer cells' law, the passes their tiny looped decoder holds
(`test_pass_weights.looped`)."""

TRAINED = SampledPasses(mean=2.0, dispersion=0.5, cap=CAP)
"""The trainer cells' law."""


def token_draw(seed: int = 2) -> np.ndarray:
    """Two rows a device of 17 tokens, int32, on the host: a run handed them places them as it steps,
    compiling nothing of its own to make them."""
    rows = jax.device_count() * 2
    return np.random.default_rng(seed).integers(0, 256, (rows, 17), dtype=np.int32)


def token_batch(seed: int = 2) -> dict:
    """`token_draw` on the default device."""
    return {"text": jnp.asarray(token_draw(seed))}


def words(key) -> tuple[int, ...]:
    """A key's words, as a draw reads them."""
    return tuple(int(word) for word in np.asarray(jax.random.key_data(key)).ravel())


def counted_gradient(objective, batch):
    """The loss and gradient of `objective` over `batch`, one batch, run at the count the call gives its rows
    (`LOOP_PASSES`, a traced input), or at its model's own where it gives None."""
    def run(variables, passes=None):
        given = batch if passes is None else {**batch, LOOP_PASSES: passes}

        def loss(params):
            return objective.scalar_loss({**variables, "params": params}, given,
                                         Step(jnp.asarray(0), jax.random.key(0), None))[0]
        return jax.value_and_grad(loss)(variables["params"])
    return run


def test_a_sampled_runs_step_trains_a_batch_holding_its_count_at_that_count():
    """A run drawing its pass count per microbatch steps a batch that already holds its rows' count
    (`LOOP_PASSES`, a rollout's drawn at the run's count for its step, `dew.training.rollout.PassDrawing`) at
    that count, whatever the step draws for its microbatches: every call's loss the same, at one pass, while
    the calls draw other counts (row 17291: the drawing step dealt its own draws over the rollout's)."""
    from dew.training import Layout, Trainer
    from dew.training.compiler import DrawingStep

    model = looped()
    sampled = SampledPasses(2.0, 0.5, model.loop.steps)
    trainer = Trainer(LMObjective(model, 16), optax.sgd(0.0), key=jax.random.key(0),
                      layout=Layout(min_shard=1, tolerance=1.0),
                      sampled_passes=sampled)
    state, _, _ = trainer.place()
    batch = token_batch()
    step = trainer.compile(state, batch)
    assert isinstance(step, DrawingStep)
    held = {**batch, LOOP_PASSES: np.ones(batch["text"].shape[0], np.int32)}
    losses, drawn = [], []
    for _ in range(4):
        # The step donates its state, its weights unmoved at a rate of zero.
        state, loss, *_ = step(state, held)
        losses.append(float(loss))
        drawn.extend(step.counts)
    assert set(drawn) != {1}, drawn
    assert len(set(losses)) == 1, (losses, drawn)
    _check_exit_coda_rng_keys_across_drivers()


def test_a_state_the_host_holds_steps_at_the_count_its_batch_holds_as_a_resident_one():
    """A run drawing its pass count per microbatch whose state the host holds (`Layout(host=("variables",))`)
    draws its counts and steps a batch holding its rows' count at that count, as one whose devices hold its
    state does: the same loss at every call while the calls draw other counts. Such a run was refused as its
    layout was set."""
    from dew.training import Layout, Trainer
    from dew.training.compiler import DrawingStep

    model = looped()
    trainer = Trainer(LMObjective(model, 16), optax.sgd(0.0), key=jax.random.key(0),
                      layout=Layout(host=("variables",), min_shard=1, tolerance=1.0),
                      sampled_passes=SampledPasses(2.0, 0.5, model.loop.steps))
    state, _, _ = trainer.place()
    batch = token_batch()
    step = trainer.compile(state, batch)
    assert isinstance(step, DrawingStep)
    held = {**batch, LOOP_PASSES: np.ones(batch["text"].shape[0], np.int32)}
    losses, drawn = [], []
    for _ in range(4):
        state, loss, *_ = step(state, held)
        losses.append(float(loss))
        drawn.extend(step.counts)
    assert set(drawn) != {1}, drawn
    assert len(set(losses)) == 1, (losses, drawn)


def _check_exit_coda_rng_keys_across_drivers() -> None:
    """Row 17710: a looped decoder with deterministic attention layers in the loop block and a stochastic
    `InContextMemoryMixer` dropout head in the exit coda neither crashes in `traced_once` (`InvalidRngError`)
    under fixed-count training nor splits RNG keys apart across fixed vs traced-count drivers."""
    from flax import linen as nn

    from dew.nn.backbones.layer_plan import LayerKind
    from dew.nn.memory import InContextMemory, Objective
    from dew.nn.mixers.memory import InContextMemoryMixer

    class _DropoutMemory(nn.Module):
        dtype: jnp.dtype | None = None

        @nn.compact
        def __call__(self, x):
            return nn.Dense(x.shape[-1], use_bias=False)(nn.Dropout(rate=0.25, deterministic=False)(x))

    mem_mixer = InContextMemoryMixer(
        InContextMemory(network=_DropoutMemory(), heads=2, head_features=4, chunk=4,
                        objective=Objective("dot")))
    loop = Loop(8, layers=(0, 6), remat=True, exits=True, backprop_steps=1)
    model = CausalTransformer(
        vocab_size=32, emb_features=32, num_layers=7, num_heads=2, mlp_features=64, max_seq_len=16,
        loop=loop, dtype="float32", dropout_rate=0.0, attention_dropout_rate=0.0,
        layer_types=("attention",) * 6 + ("memory",), kinds={"memory": LayerKind(mixer=mem_mixer)})
    ids = jnp.asarray(np.random.default_rng(17710).integers(0, 32, (2, 8)), jnp.int32)
    tree = nn.unbox(model.init(jax.random.key(0), ids))
    cot = jnp.asarray(np.random.default_rng(17711).normal(size=(2, 8, 32)), jnp.float32)

    def step(passes, key_seed: int):
        extra = {} if passes is None else {"loop_passes": jnp.int32(passes)}

        def loss(params):
            out, sown = model.apply({**tree, "params": params}, ids, train=True, mutable=["exits"],
                                    rngs={"dropout": jax.random.key(key_seed)}, **extra)
            exit_states = jnp.stack(sown["exits"]["states"])
            return jnp.sum(out * cot) + 0.1 * jnp.sum(exit_states ** 2), (out, exit_states)

        return jax.jit(jax.value_and_grad(loss, has_aux=True))(tree["params"])

    (val_f, (out_f, ex_f)), grad_f = step(None, 42)
    (val_c, (out_c, ex_c)), grad_c = step(8, 42)
    (_, (out_other, _)), _ = step(None, 99)
    from reference_error import assert_rows_near

    assert not np.array_equal(np.asarray(out_f), np.asarray(out_other))
    assert_rows_near(np.asarray([[val_f]]), np.asarray([[val_c]]), "dropout val", scaled=1e-5)
    assert_rows_near(np.asarray(out_f).reshape(-1, out_f.shape[-1]),
                     np.asarray(out_c).reshape(-1, out_c.shape[-1]), "dropout out", scaled=1e-5)
    assert_rows_near(np.asarray(ex_f).reshape(-1, ex_f.shape[-1]),
                     np.asarray(ex_c).reshape(-1, ex_c.shape[-1]), "dropout exits", scaled=1e-5)
    for gf, gc in zip(jax.tree.leaves(grad_f), jax.tree.leaves(grad_c), strict=True):
        a, b = np.asarray(gf), np.asarray(gc)
        assert_rows_near(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), "dropout grad",
                         scaled=1e-5)

    # A dropout-enabled LoRA adapter targeting an exit-coda projection on a dropout-free loop block must
    # preserve native Linen scan RNG splitting (`pass_rngs is None`) for exact resume compatibility.
    from dew.lora import LoRA
    from dew.nn.backbones import looping

    plain_model = CausalTransformer(
        vocab_size=32, emb_features=32, num_layers=7, num_heads=2, mlp_features=64, max_seq_len=16,
        loop=loop, dtype="float32", dropout_rate=0.0, attention_dropout_rate=0.0)
    plain_tree = nn.unbox(plain_model.init(jax.random.key(0), ids))
    adapted = LoRA(rank=2, modules=("q_proj",), dropout=0.2).apply(plain_model, plain_tree, key=0)
    seen_pass_rngs: list[object] = []
    orig_opened = looping._Passes.opened

    def _spy_opened(self, module, x, passes=None):
        out = orig_opened(self, module, x, passes)
        seen_pass_rngs.append(self.pass_rngs)
        return out

    looping._Passes.opened = _spy_opened
    try:
        adapted.model.apply(adapted.variables, ids, train=True, rngs={"dropout": jax.random.key(7)})
    finally:
        looping._Passes.opened = orig_opened
    assert seen_pass_rngs == [None], seen_pass_rngs


DISCRETE = SampledPasses(cap=4, law="discrete", choices=(1, 2, 4), weights=(0.5, 0.25, 0.25))
"""A discrete law over a loop of 4 passes: one, two or four, never three (row 17375)."""


def test_a_discrete_pass_law_draws_each_choice_at_its_weight_and_no_other_count():
    """A discrete law draws each of its choices at its weight over their sum, as a fair sampler would over
    `SEEDS` keys of `DRAWS` microbatches each, and never a count it names no weight for (row 17375)."""
    from sampling_gate import assert_draws_as_declared

    def counts_of(seed: int) -> list[int]:
        drawn = [DISCRETE.count([0, seed], position) for position in range(DRAWS)]
        assert set(drawn) <= set(DISCRETE.choices), sorted(set(drawn))
        return [drawn.count(choice) for choice in DISCRETE.choices]

    chances = np.asarray(DISCRETE.weights) / sum(DISCRETE.weights)
    assert_draws_as_declared(counts_of, chances, "a discrete pass law", seeds=SEEDS)


def test_a_checkpoint_resumes_only_as_its_run_counted_its_passes(tmp_path, monkeypatch):
    """A looped decoder's run at its fixed count of passes resumed drawing its count per microbatch by a
    discrete law, and one drawing it resumed at its fixed count: each is another computation, which a resume
    refuses, where a run resumed as it ran resumes (row 17412: the fixed run's record named no law, and a
    resume drawing one differed on no key both records held); and the drawing run, its steps split in two
    microbatches, resumed by a trainer of another key draws the counts it drew, so it ends where its run
    uninterrupted ends, bit for bit (row 17696: the resumed run drew them under its own trainer's key); and
    that trainer placing a checkpoint an earlier Dew wrote, which records no key, after it draws under its
    own again for that state, and still under the first's for the first's (its review: a placement kept the
    last one's key; row 17806: a placement rebound the state another placed)."""
    import itertools

    from dew.data.dataset import Loader, replayed
    from dew.training import Checkpoints, Trainer
    from dew.training.compiler import DrawingStep

    batch = token_batch()
    data = Loader(replayed(lambda partition: itertools.repeat(batch)), None, batch=batch["text"].shape[0],
                  records=None)
    law = SampledPasses(cap=CAP, law="discrete", choices=(1, CAP), weights=(1.0, 1.0))
    model, optimizer = looped(steps=CAP), optax.sgd(0.1)

    def trainer(name: str, sampled: SampledPasses | None, key: int = 0) -> Trainer:
        return Trainer(LMObjective(model, 16), optimizer, key=jax.random.key(key), split=2,
                       checkpoints=Checkpoints(str(tmp_path / name)),
                       sampled_passes=sampled)

    for name, written, resumed in (("fixed", None, law), ("drawn", law, None)):
        trainer(name, written).fit(data, steps=1, checkpoint_every=1, log_every=100)
        with pytest.raises(ValueError):
            trainer(name, resumed).fit(data, steps=2, resume="require", log_every=100)
    assert int(trainer("fixed", None).fit(data, steps=2, resume="require", log_every=100).step) == 2
    whole = trainer("whole", law).fit(data, steps=4, log_every=100)
    resuming = trainer("drawn", law, key=7)
    resumed_apart = resuming.fit(data, steps=4, resume="require", log_every=100)
    jax.tree.map(np.testing.assert_array_equal, jax.device_get(resumed_apart.variables),
                 jax.device_get(whole.variables))
    from dew.training.phase_passes import PhasePasses

    with monkeypatch.context() as patched:
        patched.setattr(PhasePasses, "drawn_record", lambda self, words: {})
        trainer("earlier", law).fit(data, steps=1, checkpoint_every=1, log_every=100)
    placing = trainer("drawn", law, key=7)
    placed = {}
    for directory in ("drawn", "earlier"):
        placing.checkpoints = Checkpoints(str(tmp_path / directory))
        placed[directory] = placing.place()[0]
    # Each placed state's step draws as its own placement bound it, and so does the step of the state it
    # steps to, the two runs' one run key binding neither to the other's (row 17806: a second placement's
    # key was drawn under by the first's state).
    held = {**batch, LOOP_PASSES: np.ones(batch["text"].shape[0], np.int32)}
    # The state a fit returns draws on as its run drew, its resumed checkpoint's key's.
    returned = resuming.compile(resumed_apart, batch)
    assert isinstance(returned, DrawingStep)
    first = [law.count(words(jax.random.key(0)), position) for position in range(16)]
    assert [returned.draw(position) for position in range(16)] == first
    for directory, key in (("drawn", 0), ("earlier", 7)):
        expected = [law.count(words(jax.random.key(key)), position) for position in range(16)]
        step = placing.compile(placed[directory], batch)
        assert isinstance(step, DrawingStep)
        stepped = step(placed[directory], held)[0]
        again = placing.compile(stepped, batch)
        assert isinstance(again, DrawingStep)
        for each in (step, again):
            assert [each.draw(position) for position in range(16)] == expected, directory


def test_a_cooldown_its_resume_runs_first_draws_as_its_run_drew(tmp_path, monkeypatch):
    """A run drawing its looped model's pass count per microbatch, preempted inside a cooldown branch (the
    branch pending at its saved step), resumed by a trainer of another key: the branch, run before the run's
    own step compiles, draws as the run drew, and so does the run after it, which lands where the run nobody
    stopped lands, bit for bit (row 17806's review: a branch's step drew under no key, and the run took it
    after)."""
    import itertools
    import signal

    import dew.training.trainer as fitting
    from dew.data.dataset import Loader, replayed
    from dew.training import Checkpoints, Cooldowns, Trainer
    from dew.training.runtime import Preempted, PreemptionNotice

    batch = token_batch()
    law = SampledPasses(cap=CAP, law="discrete", choices=(1, CAP), weights=(1.0, 1.0))

    def fit(name: str, key: int):
        # A cooldown scales the rate its optimizer's state holds, and scores its branch on a validation split.
        rated = optax.inject_hyperparams(optax.sgd)(learning_rate=0.1)
        trainer = Trainer(LMObjective(looped(steps=CAP), 16), rated, key=jax.random.key(key), split=2,
                          checkpoints=Checkpoints(str(tmp_path / name)),
                          sampled_passes=law)
        data = Loader(replayed(lambda partition: itertools.repeat(batch)),
                      lambda partition: iter([batch] * 2), batch=batch["text"].shape[0], records=None)
        return trainer.fit(data, steps=4, log_every=100, checkpoint_every=1, eval_every=100,
                           cooldowns=Cooldowns(at=(2,), length=2))

    checks = itertools.count(1)

    class Noticed(PreemptionNotice):
        def reached(self) -> bool:
            # Steps 1 and 2 check first; the third check is the branch's after its first step.
            if next(checks) == 3:
                signal.raise_signal(signal.SIGTERM)
            return super().reached()

    whole = fit("whole", 0)
    with monkeypatch.context() as patched, pytest.raises(Preempted):
        patched.setattr(fitting, "PreemptionNotice", Noticed)
        fit("cut", 0)
    assert Checkpoints(str(tmp_path / "cut")).cooldown(2) is not None
    resumed = fit("cut", 7)
    assert Checkpoints(str(tmp_path / "cut")).cooldown(2) is None
    jax.tree.map(np.testing.assert_array_equal, jax.device_get(resumed.variables),
                 jax.device_get(whole.variables))


CONTEXT_CONDITIONING = 8
"""The weighed check's declared seeds for the context-encoding decision (`seeds_for(..., conditioning=True)`
on the fleet): its cross-attention's one-element gates (alpha_cross_attn, alpha_dense), beside the embedding
and a norm's scale, left the unweighted check undecided at its `PASS_SEEDS` and at 512 seeds over larger
inputs alike (a gate's single number spreads one draw's ratio; the gate's own hint, fewer shared factors),
where each element weighed by the reference's own rounding there decides at 8."""


@pytest.mark.parametrize("count", [3])
def test_a_decision_heads_cap_program_whose_backbone_encodes_its_context_runs_both_passes_at_the_count(count):
    """A decision run whose backbone encodes each row's context in a pass of its own (`context_encoder=
    "backbone"`), read by cross-attention before its first layer, drawing its pass count per microbatch:
    the context's pass and the answering pass both run the backbone's loop at the drawn count
    (`BackboneCall.loop_passes`), so its loss and every gradient are on par from float64 with the decision
    over the backbone of that count's own (`with_passes`, whose both passes run its count; check 1). A
    context encoded at the cap beside an answer at the count is another model's, which this holds apart."""
    from decision_support import decision_rows
    from test_decision_context import QUESTION, ROWS

    from dew.data import ByteTokenizer
    from dew.data.dataset import DataPartition
    from dew.decision import DecisionObjective, Example, Specials
    from dew.nn.cross_attention import CrossAttention

    def objective(over):
        return DecisionObjective(over, tokenizer=ByteTokenizer(), specials=Specials(None, 10, 0, "\x00", 255),
                                 context_encoder="backbone")

    model = looped(steps=CAP).clone(max_seq_len=512, cross_attention=CrossAttention((0,), 32))
    fixed = model.with_passes(count)
    capped = objective(model)
    rows = [Example(text, QUESTION, {"pick": label}, context=note) for text, label, note in ROWS[:4]]
    batch = next(decision_rows(rows, 2, objective=capped.data()).train(DataPartition()))
    passes = jnp.full((len(batch["labels"]),), count, jnp.int32)

    initialized = jax.jit(capped.init)

    def draw(seed):
        # Its tree unboxed, as a step holds it, which the context's pass reads leaf by leaf.
        return flax.linen.unbox(initialized(jax.random.key(seed))), passes

    def own(variables, _):
        return counted_gradient(objective(fixed), batch)(variables)

    def own_in_float64(variables, _):
        # The fixed-count backbone in the truth's own precision.
        return counted_gradient(objective(fixed.clone(dtype=jnp.float64)), batch)(variables)

    # Each count's own model is Dew's (`dew_path`): an invariance claim, held against it compiled alike.
    assert_as_exact(jax.jit(counted_gradient(capped, batch)), dew_path(jax.jit(own)), draw,
                    f"a context-encoding decision at {count} passes", seeds=PASS_SEEDS,
                    truth_fn=jax.jit(own_in_float64), conditioning=CONTEXT_CONDITIONING)
