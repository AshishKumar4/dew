"""Language modelling: the shifted cross entropy, what evaluation produces,
and the objective through the general trainer.

The model here is a small causal stack that honors the backbone's contract
(int32 ids in, float32 logits out, a `train` flag for dropout, the head split
off behind `hidden_states` and `output_table`) and `dew.sampling.text.generate`
is recorded, not run, so what is under test is the objective: that the
loss is the cross entropy of the shifted sequence, that padding is excluded
only when a pad id is named, that a pass is scored per token, and that the
trainer drives it on both a data-parallel and an FSDP mesh. The real
sampler runs in test_lm_recipe.
"""


import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import dataset
from flax import linen as nn
from lm_support import token_batch_of
from model_support import attending
from recording import RecordingTracker
from reference_error import as_given, assert_as_exact, assert_computes_the_oracle, summed_as_run, widened

from dew.batch import TEXT_KEY
from dew.data.chat import ROLES_KEY, Role
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.backbones.decoder_stack import Loop
from dew.objectives.base import Step
from dew.objectives.lm import LMObjective, Perplexity, ProbabilityWeights
from dew.objectives.routing import ExpertBalance
from dew.training import Checkpoints, Layout, MeshSpec, Trainer, TrainerAdvanced

# Needs the eight simulated CPU devices conftest configures; the GPU lane skips it.
pytestmark = pytest.mark.mesh


VOCAB = 8
SEQ = 16
BATCH = 8
# The test model's parameters are far below the production shard threshold, so
# the threshold is lowered; at the production value "FSDP on" would replicate
# everything.
TINY = 64


def tiny_decoder(**options):
    """The native decoder at test size: two layers of 16 features in float32,
    attention through XLA so the CPU runs the same kernel everywhere."""
    return CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, head_dim=8,
                             mlp_features=32, max_seq_len=64, dtype="float32",
                             **options)


def make_objective(seq=SEQ, model=None, **kwargs):
    return LMObjective(model or tiny_decoder(), seq, **kwargs)


def step_at(index=0, key=1, ema=None):
    return Step(step=jnp.asarray(index), key=jax.random.key(key), ema=ema)


def token_batch(batch=4, seq=SEQ, seed=0):
    return token_batch_of(VOCAB, seq, batch, seed)


def cycle_batches(batch=BATCH, seq=SEQ, seed=0):
    """Rows counting upwards mod the vocabulary from a random offset.

    Every target is the input token plus one, so a model that learns to read
    the token in front of it drives the loss to zero, while one that only
    learns the marginal distribution sits at log(VOCAB).
    """
    rs = np.random.RandomState(seed)
    positions = np.arange(seq + 1)[None, :]
    while True:
        offsets = rs.randint(0, VOCAB, (batch, 1))
        yield {TEXT_KEY: ((offsets + positions) % VOCAB).astype(np.int32)}


# --- the loss --------------------------------------------------------------


class NativeLanguageModel(nn.Module):
    """A Linen language model as one writes it with no Dew contract in mind: its `__call__` gives the
    sequence's logits, and it names no `logits` method."""

    causal: bool = True

    @nn.compact
    def __call__(self, tokens, **_):
        return nn.Dense(VOCAB, dtype=jnp.float32)(nn.Embed(VOCAB, 8)(tokens))


class AliasedLanguageModel(NativeLanguageModel):
    """`NativeLanguageModel` with the method that only forwards to its call, which the objective required."""

    def logits(self, tokens, **fields):
        return self(tokens, **fields)


@attending("xla")
def test_a_native_models_call_is_scored_with_no_method_that_forwards_to_it():
    """A model whose `__call__` gives its logits and which names no `logits` is scored by its own forward
    (`forward_method`), as a caller of `apply` reads it: the objective's loss over it and its gradient are
    the ones the same model with a `logits` that only forwards to `__call__` gives, bit for bit, where the
    objective refused it without that method (row 171)."""
    from dew.nn.protocols import forward_method

    native, aliased = NativeLanguageModel(), AliasedLanguageModel()
    assert forward_method(native, "logits") == forward_method(native, "hidden_states") == "__call__"
    assert forward_method(aliased, "logits") == "logits"
    batch = token_batch()
    scored = []
    for model in (native, aliased):
        objective = make_objective(model=model, ema_decay=None, token_accuracy=False)
        params = objective.init(jax.random.key(0))
        def loss(params, objective=objective):
            return objective.scalar_loss(params, batch, step_at())[0]

        scored.append(jax.jit(jax.value_and_grad(loss))(params))
    for native_leaf, aliased_leaf in zip(*map(jax.tree.leaves, scored), strict=True):
        np.testing.assert_array_equal(np.asarray(native_leaf), np.asarray(aliased_leaf))


@attending("xla")
def test_a_padded_target_the_head_gives_no_mass_adds_nothing_to_the_loss_or_its_gradient():
    """A head that never predicts the pad id (its bias -inf there) gives a padded target an infinite
    loss, at weight 0: the loss, its gradient and the perplexity metric over the counted targets are
    each bit for bit those of the same head at a bias so low its pad column's probability is 0 too,
    where an infinite loss times its zero weight would make every one NaN (row 1481)."""
    pad_id = 0
    objective = make_objective(pad_id=pad_id, model=tiny_decoder(head_bias=True))
    params = nn.unbox(objective.init(jax.random.key(0)))
    batch = token_batch(seed=3)
    assert (np.asarray(batch[TEXT_KEY])[:, 1:] == pad_id).any(), "this batch has no padding to skip"

    def scored(floor):
        bias = params["params"]["head_bias"].at[pad_id].set(floor)
        held = {**params, "params": {**params["params"], "head_bias": bias}}
        scalar = jax.value_and_grad(objective.scalar_loss, has_aux=True)
        (loss, aux), gradient = scalar(held, batch, step_at())
        scores = objective.evaluate(held, batch, step_at())
        return loss, aux.metrics["ce"], gradient, Perplexity()(scores, batch)

    masked, finite = scored(-jnp.inf), scored(-1e30)
    assert np.isfinite(float(finite[0]))
    for got, want in zip(jax.tree.leaves(masked), jax.tree.leaves(finite), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


# --- what the trainer needs ------------------------------------------------


def make_trainer(tmp_path=None, fsdp=1, learning_rate=3e-3, tracker=None, **objective_kwargs):
    return Trainer(
        make_objective(**objective_kwargs),
        optax.adam(learning_rate),
        key=jax.random.key(0),
        mesh=MeshSpec(fsdp=fsdp),
        advanced=TrainerAdvanced(layout=Layout(min_shard=TINY)),
        checkpoints=None if tmp_path is None else Checkpoints(str(tmp_path / "lm")),
        tracker=tracker,
    )


# --- evaluation ------------------------------------------------------------


# --- perplexity ------------------------------------------------------------


PASS_SEEDS = 8
"""Check 1's declared seeds for the validation pass's scores against evaluation of the weights the step
left (`seeds_for`, paired: both arms score one state's forward)."""


class ScoresRead(Perplexity):
    """Perplexity, keeping each artifact the loop hands it: the pass's own per-target scores."""

    name = "scores read"

    def __init__(self):
        self.read = []

    def __call__(self, artifact, batch, /):
        self.read.append(jax.tree.map(np.asarray, artifact))
        return super().__call__(artifact, batch)


@attending("xla")
def test_the_validation_pass_scores_perplexity_per_token_and_logs_it():
    """Objective artifacts through the trainer's loop and into the metric:
    two batches of different padding weigh by their counted targets. The
    loop logs the perplexity of its pass's own per-target scores, the
    metric's float64 sums of them exactly; those scores are evaluation's
    (`test_evaluation_scores_every_target_of_the_batch`), and the metric's
    weighing is `test_perplexity_weighs_every_batch_by_its_counted_targets`'s."""
    padded = {TEXT_KEY: jnp.asarray(np.where(np.arange(SEQ + 1) < 9, token_batch(BATCH)[TEXT_KEY], 0))}
    batches = [token_batch(BATCH, seed=1), padded]
    tracker = RecordingTracker()
    trainer = make_trainer(pad_id=0, tracker=tracker)
    read = ScoresRead()
    trainer.fit(dataset(cycle_batches, val=lambda: iter(batches)), steps=1, log_every=1, eval_every=1,
                metrics=(Perplexity(), read))
    logged = [s["val/perplexity"] for _, s in tracker.scalars if "val/perplexity" in s]
    assert len(read.read) == len(batches)
    counted = sum(float(np.sum(scores.weights)) for scores in read.read)
    assert 0 < counted < 2 * BATCH * SEQ
    metric = Perplexity()
    totals = [metric(scores, batch) for scores, batch in zip(read.read, batches, strict=True)]
    assert logged == [metric.finalize(metric.merge(*totals))]

    # The pass reads the weights the step left: over drawn validation batches, its per-target scores on
    # par with evaluation of the state the run returns (check 1), the truth that evaluation on the
    # state in float64. Each run starts from the trainer's own initial state and steps on the same
    # batch, so its state is the first run's, exactly.
    def run(val):
        scores = ScoresRead()
        state = trainer.fit(dataset(cycle_batches, val=lambda: iter(val)), steps=1, log_every=1,
                            eval_every=1, metrics=(scores,))
        return jax.device_get(state.variables), scores.read

    # The first run in the arithmetic check 1 runs its arms in (`summed_as_run`: a user's fp32 sums), so each
    # later run, an arm's, leaves its state exactly.
    with summed_as_run():
        variables, _ = run(batches)

    def passed(given, tokens):
        after, (scores,) = run([{TEXT_KEY: tokens}])
        jax.tree.map(np.testing.assert_array_equal, after, given)
        return scores.losses * scores.weights

    def evaluated(of):
        def scores(variables, tokens):
            scored = of.evaluate(variables, {TEXT_KEY: tokens}, step_at())
            return scored.losses * scored.weights
        return scores

    wide = make_objective(model=tiny_decoder().clone(dtype=jnp.float64), pad_id=0)
    assert_as_exact(as_given(passed), evaluated(trainer.objective),
                    lambda seed: (variables, token_batch(BATCH, seed=seed + 2)[TEXT_KEY]),
                    "the pass's scores", seeds=PASS_SEEDS, truth_fn=evaluated(wide))


# --- packed batches --------------------------------------------------------


# --- loss_role: SFT on the chat data path --------------------------------------


def assistant_batch(every=2, batch=4, seq=SEQ, seed=0):
    """token_batch with a roles column marking every `every`-th target."""
    batch_dict = token_batch(batch=batch, seq=seq, seed=seed)
    roles = np.zeros((batch, seq + 1), np.int8)
    roles[:, 1::every] = Role.ASSISTANT
    batch_dict[ROLES_KEY] = jnp.asarray(roles)
    return batch_dict


@attending("xla")
def test_a_loss_role_run_stepped_on_a_batch_without_roles_is_refused():
    """A run whose objective counts the assistant's targets alone (`loss_role`), trained on a batch the chat
    data path did not lay out (no roles column), is refused by its trainer's step, a ValueError, where it
    would count every target as the assistant's (row 6120)."""
    trainer = Trainer(make_objective(loss_role=Role.ASSISTANT), optax.sgd(0.1), key=jax.random.key(0))
    state = trainer.initial_state()
    # The same rows with their roles compile its step: only the column's absence is refused, as it traces.
    laid = assistant_batch(batch=BATCH)
    trainer.compile(state, laid)
    batch = {name: value for name, value in laid.items() if name != ROLES_KEY}
    with pytest.raises(ValueError):
        trainer.compile(state, batch)


# --- z-loss: PaLM's log-partition penalty ---------------------------------


Z_TERM_SEEDS = 256
"""Check 1's declared seeds for the z loss and its term, each a scalar of a token batch, sized by
`seeds_for` paired with the objective on the CPU."""


@attending("xla")
def test_z_loss_adds_the_squared_log_partition_of_the_counted_targets():
    """`z_loss * log(Z)^2` per counted target, masked and averaged with the
    cross entropy, as MaxText's `cross_entropy_with_logits` and
    `train.py` sum it (tools/distillation_reference.py:z_loss_reference): the
    loss and its z term on par with the oracle's own float32 run on the
    float32 logits from the oracle on the float64 forward's over drawn token
    batches (check 1), and zero keeps the loss the plain cross entropy to the
    bit."""
    from tools.distillation_reference import z_loss_reference

    pad_id, coefficient = 0, 1e-2
    plain = make_objective(pad_id=pad_id)
    with_z = make_objective(pad_id=pad_id, z_loss=coefficient)
    params = nn.unbox(plain.init(jax.random.key(0)))

    def draw(seed):
        return (np.asarray(token_batch(seed=seed)[TEXT_KEY]),)

    # Each of the 256 draws through one compiled program, not op by op: applied eagerly, the draws' forwards
    # took 209 s of the case's 220 on armada (row 12910).
    @jax.jit
    def objective(tokens):
        loss, aux = with_z.scalar_loss(params, {TEXT_KEY: tokens}, step_at())
        return {"loss": jnp.atleast_1d(loss), "z term": jnp.atleast_1d(aux.metrics["z_loss"])}

    narrow = jax.jit(plain.model.apply)
    wide = jax.jit(plain.model.clone(dtype=jnp.float64).apply)

    def oracle(dtype):
        """The oracle on the model's logits in `dtype`, its float32 run on the float32 ones."""
        def run(tokens):
            tokens = np.asarray(tokens)
            ids = jnp.asarray(tokens[:, :-1], jnp.int32)
            weights = (tokens[:, 1:] != pad_id).astype(np.float64)
            if dtype == np.float32:
                logits = np.asarray(narrow(params, ids))
                loss, z_term, _ = z_loss_reference(logits, tokens[:, 1:], weights, coefficient,
                                                   dtype=np.float32)
            else:
                logits = np.asarray(wide(widened(params), ids))
                loss, z_term, _ = z_loss_reference(logits, tokens[:, 1:], weights, coefficient)
            return {"loss": np.atleast_1d(np.float64(loss)), "z term": np.atleast_1d(np.float64(z_term))}
        return as_given(run)

    assert_as_exact(objective, oracle(np.float32), draw, "the z loss", seeds=Z_TERM_SEEDS,
                    truth_fn=oracle(np.float64))
    batch = token_batch()
    loss, aux = with_z.scalar_loss(params, batch, step_at())
    without, plain_aux = plain.scalar_loss(params, batch, step_at())

    # The term leaves the cross entropy the plain objective's, which is the padded targets' own
    # (`test_padded_targets_are_left_out_of_the_average`), and adds to the loss.
    np.testing.assert_array_equal(aux.metrics["ce"], plain_aux.metrics["ce"])
    assert "z_loss" not in plain_aux.metrics
    assert loss != without, "the term made no difference to check"


WEIGHED_DRAWS = 2
"""The drawn batches a probability-weighted loss is held to its formula at: one function or another is
decided at the first, a difference of function orders past float64's rounding."""

WEIGHED_ROUNDINGS = 4096
"""The longest chain of float64 roundings a gradient leaf of the test decoder goes through, generously: its
sums over tokens, features, the vocabulary and layers."""


@pytest.mark.parametrize("head", ["whole", "tiled", "fused"])
@pytest.mark.parametrize("weighting", [ProbabilityWeights(), ProbabilityWeights(floor=0.1, normalized=True)],
                         ids=["paper", "floored-normalized"])
def test_a_probability_weighted_loss_and_its_gradient_are_dynamic_fine_tunings(head, weighting):
    """An LM loss weighing each target's cross entropy by its probability (`ProbabilityWeights`, dynamic
    fine-tuning's `-sg(p) log p`, at least its floor, over the targets' count or, normalized, their weights
    summed) computes its loss and gradient as that formula over the float64 twin's logits, the weights held
    still, whatever head scores it: the whole logits, a tiled head, and a fused head that takes its gradient
    in its forward; beside a z-loss it leaves unweighted, its `ce` the unweighted cross entropy; normalized,
    a looped decoder's loss of its first pass alone that pass's own, its mass that pass's; and in a
    distillation it weighs the student's own loss alone, the KL over the student's targets as it was (row
    17658; its reviews: the mass was the last pass's, and a normalized student's moved the KL's, a routed
    one's whose balance trains its routers' biases alone too)."""
    from dew.objectives import DistillationObjective

    def twin(layers: int) -> CausalTransformer:
        # The test decoder in float64.
        return CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=layers, num_heads=2,
                                 head_dim=8, mlp_features=32, max_seq_len=64, dtype="float64")

    pad_id, coefficient = 0, 1e-2
    tile = None if head == "whole" else (8, 4)
    with jax.enable_x64(new_val=True):
        def objectives(decoder: CausalTransformer, **balance) -> tuple[LMObjective, LMObjective]:
            unweighed, weighs = (make_objective(model=decoder, pad_id=pad_id, z_loss=coefficient,
                                                head_tile=tile, token_weights=given, **balance)
                                 for given in (None, weighting))
            if head == "tiled":
                unweighed.head_fused = weighs.head_fused = False
            return unweighed, weighs

        model = twin(2)
        plain, weighed = objectives(model)
        params = widened(nn.unbox(weighed.init(jax.random.key(0))))

        def formula(params, tokens):
            targets = tokens[:, 1:]
            logits = model.apply(params, tokens[:, :-1])
            log_p = jnp.take_along_axis(jax.nn.log_softmax(logits), targets[..., None], axis=-1)[..., 0]
            counted = (targets != pad_id).astype(jnp.float64)
            held = jnp.maximum(jax.lax.stop_gradient(jnp.exp(log_p)), weighting.floor)
            mass = jnp.sum(counted * held) if weighting.normalized else jnp.sum(counted)
            z_term = coefficient * jnp.sum(counted * jnp.square(jax.nn.logsumexp(logits, axis=-1)))
            ce = jnp.sum(counted * -log_p) / jnp.sum(counted)
            return (jnp.sum(counted * held * -log_p) + z_term) / jax.lax.stop_gradient(mass), ce

        def dew(params, tokens):
            loss, aux = weighed.scalar_loss(params, {TEXT_KEY: tokens}, step_at())
            return loss, aux.metrics["ce"]

        for seed in range(WEIGHED_DRAWS):
            tokens = jnp.asarray(token_batch(seed=seed)[TEXT_KEY])
            (loss, ce), gradient = jax.value_and_grad(dew, has_aux=True)(params, tokens)
            (true_loss, true_ce), true_gradient = jax.value_and_grad(formula, has_aux=True)(params, tokens)
            for name, taken, true in (("loss", loss, true_loss), ("ce", ce, true_ce)):
                assert_computes_the_oracle(np.asarray(taken), np.asarray(true), f"the weighted {name}",
                                           roundings=WEIGHED_ROUNDINGS)
            for (path, taken), true in zip(jax.tree_util.tree_leaves_with_path(gradient),
                                           jax.tree.leaves(true_gradient), strict=True):
                assert_computes_the_oracle(np.asarray(taken), np.asarray(true),
                                           f"the gradient at {jax.tree_util.keystr(path)}",
                                           roundings=WEIGHED_ROUNDINGS)
        if head != "whole":
            return
        tokens = jnp.asarray(token_batch(seed=0)[TEXT_KEY])
        if weighting.normalized:
            # A looped decoder's loss of its first pass alone is the first pass's own, its mass that pass's.
            looped = model.clone(loop=Loop(2, layers=(0, 1)))
            first, alone = (make_objective(model=each, pad_id=pad_id, token_weights=weighting, **given)
                            for each, given in ((looped, {"pass_weights": (1.0, 0.0)}),
                                                (looped.with_passes(1), {})))
            held = widened(nn.unbox(first.init(jax.random.key(0))))
            taken, true = (np.asarray(each.scalar_loss(held, {TEXT_KEY: tokens}, step_at())[0])
                           for each in (first, alone))
            assert_computes_the_oracle(taken, true, "the first pass's loss alone",
                                       roundings=WEIGHED_ROUNDINGS)
        # A distillation's loss moves by its student's own loss's move at its share, its teacher's term over
        # the student's targets alike: normalized, with all of the share on the teacher, by none.
        teacher_model = twin(1)
        teacher = make_objective(model=teacher_model, variables=widened(nn.unbox(
            make_objective(model=teacher_model).init(jax.random.key(1)))))
        alpha = 1.0 if weighting.normalized else 0.25

        def distills(unweighed: LMObjective, weighs: LMObjective) -> None:
            distilled = {name: DistillationObjective(student, teacher, alpha=alpha)
                         for name, student in (("plain", unweighed), ("weighed", weighs))}
            joint = widened(nn.unbox(distilled["weighed"].init(jax.random.key(0))))

            def loss(name: str, params):
                return distilled[name].scalar_loss(params, {TEXT_KEY: tokens}, step_at())[0]

            def moved(params):
                # Normalized, all of the share on the teacher: the weighed one's loss, the plain one's.
                return loss("weighed", params) - (0 if weighting.normalized else loss("plain", params))

            def student_moved(params):
                if weighting.normalized:
                    return loss("plain", params)
                student = distilled["weighed"].student_variables(params)
                return (1 - alpha) * (weighs.scalar_loss(student, {TEXT_KEY: tokens}, step_at())[0]
                                      - unweighed.scalar_loss(student, {TEXT_KEY: tokens}, step_at())[0])

            (taken, gradient), (true, true_gradient) = (jax.value_and_grad(each)(joint)
                                                        for each in (moved, student_moved))
            assert_computes_the_oracle(np.asarray(taken), np.asarray(true), "the distillation's move",
                                       roundings=WEIGHED_ROUNDINGS)
            # The student's parameters, which its loss trains (the frozen teacher's sum to the same twice).
            student_gradient, true_student = (distilled["weighed"].student_variables(each)
                                              for each in (gradient, true_gradient))
            for (path, step), true_step in zip(jax.tree_util.tree_leaves_with_path(student_gradient),
                                               jax.tree.leaves(true_student), strict=True):
                assert_computes_the_oracle(np.asarray(step), np.asarray(true_step),
                                           f"the distillation's move at {jax.tree_util.keystr(path)}",
                                           roundings=WEIGHED_ROUNDINGS)

        distills(plain, weighed)
        if weighting.normalized:
            # A routed student whose balance trains its routers' biases alone, its statistics a bare ratio.
            distills(*objectives(model.clone(mixture=Mixture(experts=2, top_k=1, bias=True)),
                                 balance=ExpertBalance(balance_rate=0.05)))


def test_a_decoder_whose_cache_outgrew_its_learned_positions_admits_rows_its_table_covers():
    """A learned position table of eight places resized to a sixteen-slot cache keeps its eight rows
    (`with_cache_capacity`), so the run admits rows of eight inputs and refuses a stage's rows of
    twelve, which would read past the table, where it took the cache's sixteen before (row 1982)."""
    model = CausalTransformer(vocab_size=16, emb_features=8, num_layers=1, num_heads=2, mlp_features=16,
                              max_seq_len=8, position_embedding="learned").with_cache_capacity(16)
    objective = LMObjective(model, 8)
    objective.inputs.check({TEXT_KEY: np.zeros((2, 9), np.int32)})
    with pytest.raises(ValueError):
        objective.inputs.check({TEXT_KEY: np.zeros((2, 13), np.int32)})


def test_the_token_batch_key_is_one_of_dew_batch_s_exports():
    """The key a token batch packs its ids under (`TEXT_KEY`) lives in `dew.batch` beside the other
    batch keys, and a star import of the module gives it, as its API reference lists it (row 2065)."""
    names: dict = {}
    exec("from dew.batch import *", names)
    assert names.get("TEXT_KEY") == "text"


