"""Test-time training over the task loss: a continuum level stepped in context (Nested Learning,
arXiv 2512.24695, section 7.1, equation 71; `dew.objectives.lm.adaptation`, `dew.nn.continuum`).

Each claim is held to a literal reading of equation 71, a Python loop over each document's windows
that steps the level by `rate` times its window's summed weighted gradient, written here apart from
the scan, on par with it by check 1 against its own float64 run."""

import functools
import json
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Replaying
from flax import linen as nn
from flax.core import freeze
from model_support import attending
from reference_error import assert_as_exact, assert_rows_near, with_gradients

from dew.batch import TEXT_KEY
from dew.inference.tasks import TextGeneration
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.continuum import ContinuumLevel
from dew.objectives.lm import LMObjective, ProbabilityWeights
from dew.objectives.lm.adaptation import (
    _WIDTH,
    ChunkAdaptation,
    _gathered,
    _joined,
    _slot_terms,
    _step_rate,
    adapted_scores,
)
from dew.objectives.lm.objective import ADAPTATION_WEIGHTED
from dew.training import Checkpoints, MeshSpec, Trainer

VOCAB = 16
FEATURES = 8
LENGTH = 12
ROWS = 64
LEVEL = ContinuumLevel(hidden=4)

ADAPTATION_SEEDS = {(1, 0.5, 0.25, None): 8, (3, 0.5, 0.25, None): 8, (3, 0.5, 0.25, 0.1): 8,
                    (3, 0.1, 0.5, None): 8, (3, 0.0, 0.5, None): 8, (32, 0.5, 0.5, None): 8}
"""Check 1's declared seeds for the scan against equation 71's literal loop at each window, rate, scale and
probability's floor, sized paired by `seeds_for` on armada, the most any layout took."""


GRADIENT_SEEDS = {("padded", 3, 0.5, 0.25, None): 16, ("padded", 3, 0.5, 0.25, 0.1): 16}
"""Check 1's declared seeds for the outer gradient through the windows' steps where a site compares it: padded
rows at a stable rate, sized paired by `seeds_for` on armada."""


def decoder(continuum: ContinuumLevel | None = LEVEL, **options) -> CausalTransformer:
    """A test-size decoder in float32, its continuum level on its final states."""
    return CausalTransformer(vocab_size=VOCAB, emb_features=FEATURES, num_layers=1, num_heads=2, head_dim=4,
                             mlp_features=16, max_seq_len=32, continuum=continuum,
                             **options)


MODEL = decoder()


def site(dew, reference, drawn, label: str, seeds: int) -> None:
    """Check 1 of Dew's arm against the literal loop's at a site, both jitted and held to the loop's float64
    truth, which keeps the derivative a saturated target's log-softmax cancels (`reference(truth=True)`,
    `equation_71`'s `truth`)."""
    assert_as_exact(jax.jit(dew), jax.jit(reference(truth=False)), drawn, label, seeds=seeds,
                    truth_fn=jax.jit(reference(truth=True)))


@functools.cache
def variable_shapes(model: CausalTransformer):
    """`model`'s variables' shapes, traced once a model: a site's every draw reads them
    (`drawn_variables`)."""
    return jax.eval_shape(lambda: nn.unbox(model.init(jax.random.key(0), jnp.zeros((1, LENGTH), jnp.int32))))


def drawn_variables(seed: int, model: CausalTransformer = MODEL, scale: float = 0.5):
    """`model`'s variables drawn at `scale` N(0, 1), its level's `up` among them, so the level moves
    the states from its first window."""
    rng = np.random.default_rng(seed)
    return jax.tree.map(lambda leaf: (scale * rng.standard_normal(leaf.shape)).astype(np.float32),
                        variable_shapes(model))


def equation_71(model, variables, hidden, targets, weights, fields, adaptation: ChunkAdaptation, *,
                truth: bool = False, floor: float | None = None):
    """Equation 71 read literally for a level, or each level of a chain (`dew.nn.continuum`), token by token
    along each row: a run of a document's real tokens starts every level from its start; at the first real
    token of a level's next window that level steps by its rate times the summed gradient of its window's
    weighted next-token losses, each token's gradient in each level taken where it read every level; and each
    token reads every level as its own windows left it, through the chain in its order. A slot is real where
    the mask marks it and its document is not 0, as every reader of rows takes it; a padding slot reads the
    levels open at it and weighs nothing. With a `floor`, each token's weight is its own times its target's
    probability there, at least `floor`, a constant of the step. A damped chain (`ChunkAdaptation.damped`)
    steps each level at the rate its bound takes over its window, the bound's constants the step's: its
    arithmetic is `_step_rate`'s, which the loop calls on the window's own terms as it gathers them.

    With `truth`, each token's loss is written log(1 + sum over the other tokens of exp(their logit less the
    target's)), whose derivative at the target is minus the others' probabilities summed: the float64 truth
    check 1 holds both arms to (`truthful`). The log-softmax's derivative there, p_y - 1, cancels in any
    precision once the others' probabilities sum below half an ulp of 1 (logits of a target 40 above the
    rest, as 0.5 N(0, 1) weights draw), and gives an exact 0 where the derivative is about 4e-17."""
    chained = isinstance(model.continuum, tuple)
    start = model.in_context_level(variables) if chained else {"level_0": model.in_context_level(variables)}
    names = sorted(start, key=lambda name: int(name.rsplit("_", 1)[1]))
    parts = tuple(name for name in ("down", "up") if not adaptation.select or name in adaptation.select)
    windows, rates = adaptation.windows(len(names)), adaptation.rates(len(names))
    rows, length = targets.shape
    valid, documents = fields.get("attention_mask"), fields.get("segment_ids")
    real = jnp.ones((rows, length), bool) if valid is None else jnp.asarray(valid, bool)
    if documents is not None:
        real = real & (jnp.asarray(documents) != 0)
    documents = (jnp.zeros((rows, length), jnp.int32) if documents is None
                 else jnp.asarray(documents, jnp.int32))

    def at_levels(levels):
        return model.with_in_context_level(variables, levels if chained else levels["level_0"])

    def token_loss(levels, state, target):
        held = at_levels(levels)
        logits = model.apply(variables, model.apply(held, state[None], method="continuum_states"),
                             method="head_logits")[0]
        if truth:
            others = jnp.where(jnp.arange(logits.shape[-1]) == target, 0, logits - logits[target])
            return jax.nn.logsumexp(others)
        return -jax.nn.log_softmax(logits)[target]

    def choose(condition, first, second):
        return jax.tree.map(lambda one, other: jnp.where(condition, one, other), first, second)

    zeros = jax.tree.map(jnp.zeros_like, start)
    if adaptation.damped:
        # The head's bounds and each level's activation bounds, read once at the chain's start.
        passed, read = hidden, []
        for at in range(len(names)):
            held = at_levels(start)
            read.append(model.apply(held, passed, parts, at, at > 0, method="level_terms"))
            passed = model.apply(held, passed, at, method="continuum_states")
        head = jax.lax.stop_gradient(model.apply(variables, passed, method="head_bounds"))
        read = [jax.lax.stop_gradient(level) for level in read]

    def token_terms(levels, state, weight):
        """The token's terms for each level at the levels it read (`_slot_terms`), `[levels, _WIDTH]`."""
        held = at_levels(levels)
        passed, each = state[None, None], []
        for at in range(len(names)):
            each.append(model.apply(held, passed, parts, at, at > 0, method="level_terms"))
            passed = model.apply(held, passed, at, method="continuum_states")
        spread = model.apply(variables, passed, method="head_bounds").spread
        return jnp.stack([terms[0, 0] for terms in _slot_terms(each, spread, weight[None, None])])

    def step_level(at, level, summed, energy):
        if not adaptation.damped:
            return jax.tree.map(lambda leaf, grad: leaf - rates[at] * grad, level, summed)
        rate = _step_rate(rates[at], parts, head, read[at], energy[None],
                          {part: {"kernel": summed[part]["kernel"][None]} for part in parts})[0]
        return {name: {**part, "kernel": part["kernel"] - rate * summed[name]["kernel"]}
                if name in parts else part for name, part in level.items()}

    def token(carry, slot):
        levels, summed, energies, count, opened, document, begun = carry
        state, target, weight, here_real, here = slot
        new_run = here_real & (~begun | (here != document))
        levels, summed = choose(new_run, start, levels), choose(new_run, zeros, summed)
        energies = choose(new_run, empty, energies)
        count, opened = jnp.where(new_run, 0, count), jnp.where(new_run, -1, opened)
        document, begun = jnp.where(new_run, here, document), begun | new_run
        windows_now = jnp.asarray([count // window for window in windows])
        moved = here_real & (windows_now != opened) & (opened >= 0)
        levels = {name: choose(moved[at], step_level(at, levels[name], summed[name], energies[at]),
                               levels[name]) for at, name in enumerate(names)}
        summed = {name: choose(moved[at], zeros[name], summed[name]) for at, name in enumerate(names)}
        energies = jnp.where(moved[:, None], empty, energies)
        opened = jnp.where(here_real, windows_now, opened)
        loss, pull = jax.vjp(lambda at: token_loss(at, state, target), levels)
        weighed = jnp.where(here_real, weight, 0).astype(loss.dtype)
        if floor is not None:
            weighed = weighed * jax.lax.stop_gradient(jnp.maximum(jnp.exp(-loss), floor))
        (gradient,) = pull(weighed)
        summed = jax.tree.map(jnp.add, summed, gradient)
        if adaptation.damped:
            # The token's terms join each level's window, gathered as the scan gathers a slot's.
            terms = token_terms(levels, state, weighed)
            energies = jnp.stack([_joined(energies[at][None], _gathered(here_real[None, None],
                                                                        terms[at][None, None]))[0]
                                  for at in range(len(names))])
        return (levels, summed, energies, count + here_real, opened, document, begun), loss

    empty = jnp.stack([_gathered(jnp.zeros((1, 1), bool), jnp.zeros((1, 1, _WIDTH), hidden.dtype))[0]]
                      * len(names))

    def row_losses(row_hidden, row_targets, row_weights, row_real, row_documents):
        first = (start, zeros, empty, jnp.int32(0), jnp.full((len(names),), -1, jnp.int32), jnp.int32(0),
                 jnp.zeros((), bool))
        _, losses = jax.lax.scan(token, first, (row_hidden, row_targets, row_weights, row_real,
                                                row_documents))
        return losses

    return jax.vmap(row_losses)(hidden, targets, weights, real, documents)


LAYOUTS = ("documents", "packed", "padded")
"""One document a row; rows packed with documents of one to seven tokens, a document's number used
again after another's; and those rows with padding inside documents and after them, marked by a
validity mask and document 0."""


def fields_of(kind: str, rows: int = ROWS) -> dict[str, np.ndarray]:
    """The rows' token fields for a layout of `LAYOUTS`."""
    if kind == "documents":
        return {}
    rng = np.random.default_rng(0)
    held = []
    for _ in range(rows):
        lengths = []
        while sum(lengths) < LENGTH:
            lengths.append(int(rng.integers(1, 8)))
        held.append(np.repeat(np.arange(len(lengths)) % 2 + 1, lengths)[:LENGTH])
    documents = np.asarray(held, np.int32)
    if kind == "packed":
        return {"segment_ids": documents}
    valid = np.ones_like(documents, bool)
    valid[:, -2:] = False
    valid[np.arange(rows), rng.integers(1, LENGTH - 2, rows)] = False
    padded = np.where(valid, documents, 0)
    return {"segment_ids": padded, "attention_mask": valid}


def draw(seed: int, rows: int = ROWS, scale: float = 0.5):
    """A draw's variables at `scale`, final states, targets and weights over `rows` rows, two weights
    zero."""
    rng = np.random.default_rng(seed)
    weights = rng.uniform(0.5, 1.5, (rows, LENGTH)).astype(np.float32)
    weights[0, 3] = weights[5, 0] = 0.0
    states = rng.standard_normal((rows, LENGTH, FEATURES)).astype(np.float32)
    return (drawn_variables(seed, scale=scale), states,
            rng.integers(0, VOCAB, (rows, LENGTH)).astype(np.int32), weights)


@attending("xla")
# Each setting once, each layout at two of them.
@pytest.mark.parametrize(("window", "rate", "scale", "floor", "kind"), [
    (3, 0.5, 0.25, None, "padded"), (3, 0.5, 0.25, 0.1, "padded"), (1, 0.5, 0.25, None, "documents"),
    (3, 0.1, 0.5, None, "documents"), (3, 0.0, 0.5, None, "packed"), (32, 0.5, 0.5, None, "packed")],
    ids=["3-0.5-0.25-None-padded", "3-0.5-0.25-0.1-padded", "1-0.5-0.25-None-documents",
         "3-0.1-0.5-None-documents", "3-0.0-0.5-None-packed", "32-0.5-0.5-None-packed"])
def test_the_scan_steps_the_level_as_equation_71(kind, window, rate, scale, floor):
    """Each target's loss is equation 71's, its window read at the level stepped by every window of its run
    before it, on par with the literal loop (check 1), at a window of one token (online SGD), of three and of
    more than the row (the level as trained), at rates of a half, a tenth and zero, over weights drawn at a
    quarter, where a half's step does not diverge, and at a half where the rate or the window keeps it from
    diverging, its targets weighed by their probability (`ProbabilityWeights`) at a `floor`: one document a
    row, packed rows whose runs each start from the level's start, a number reused after another document's
    starting a run of its own, and padded rows whose padding reads the open window and splits no run."""
    fields = {name: jnp.asarray(value) for name, value in fields_of(kind).items()}
    adaptation = ChunkAdaptation(window=window, rate=rate)

    def dew(variables, hidden, targets, weights):
        return adapted_scores(MODEL, variables, hidden, targets, weights, fields, adaptation, predict=False,
                              logits=False, probability=None if floor is None else ProbabilityWeights(floor)
                              ).losses

    def reference(truth):
        return lambda variables, hidden, targets, weights: equation_71(
            MODEL, variables, hidden, targets, weights, fields, adaptation, truth=truth, floor=floor)

    label = f"equation 71 over {kind} at a window of {window}, rate {rate}, scale {scale}, floor {floor}"
    site(dew, reference, lambda seed: draw(seed, scale=scale), label,
         ADAPTATION_SEEDS[window, rate, scale, floor])
    if (seeds := GRADIENT_SEEDS.get((kind, window, rate, scale, floor))) is not None:
        # The outer gradient through the windows' steps, the meta-gradient a run trains by, against the
        # literal loop's, over a stable rate's draws.
        def gradient(scored):
            def taken(variables, hidden, targets, weights, cotangent):
                return with_gradients(lambda variables, hidden: jnp.sum(
                    weights * scored(variables, hidden, targets, weights)))(variables, hidden, cotangent)
            return taken

        site(gradient(dew), lambda truth: gradient(reference(truth)),
             lambda seed: (*draw(seed, scale=scale), np.float32(1.0)), f"the outer gradient, {label}", seeds)


CHAIN = (ContinuumLevel(hidden=4), ContinuumLevel(hidden=6, activation="gelu_pytorch_tanh"))
"""A two-level chain (`dew.nn.continuum.continuum_chain`), its levels of different widths and activations,
so a level read in another's place shows."""

CHAINED = decoder(continuum=CHAIN)


DAMPED_CHAIN_SEEDS = 8
"""Check 1's declared seeds for a damped chain's site (`test_a_damped_chain_steps_each_level_as_the_literal_
loop`)."""


@attending("xla")
@pytest.mark.parametrize("kind", LAYOUTS)
def test_a_damped_chain_steps_each_level_as_the_literal_loop(kind):
    """A damped chain (`ChunkAdaptation.damped`) steps each level at the rate its window's bound takes,
    the bound read through the levels after it (`LevelTerms.jacobian`, `bend`) at the states and versions
    each token read, each target's loss on par with the literal loop's (`equation_71`, check 1), at a rate
    whose plain step overshoots, over every layout."""
    fields = {name: jnp.asarray(value) for name, value in fields_of(kind).items()}
    adaptation = ChunkAdaptation(window=(3, 6), rate=(5.0, 2.0), damped=True)

    def dew(variables, hidden, targets, weights):
        return adapted_scores(CHAINED, variables, hidden, targets, weights, fields, adaptation,
                              predict=False, logits=False).losses

    def reference(truth):
        return lambda variables, hidden, targets, weights: equation_71(
            CHAINED, variables, hidden, targets, weights, fields, adaptation, truth=truth)

    def chained_draw(seed: int):
        _, hidden, targets, weights = draw(seed, scale=0.5)
        return drawn_variables(seed, CHAINED, scale=0.5), hidden, targets, weights

    site(dew, reference, chained_draw, f"a damped chain over {kind}", DAMPED_CHAIN_SEEDS)


def _replayed():
    """The batch for each step of a run, its position the stream's checkpointed state."""
    return Replaying(lambda position: {TEXT_KEY: np.random.default_rng(position).integers(
        0, VOCAB, (8, LENGTH + 1)).astype(np.int32)})


@attending("xla")
@pytest.mark.parametrize("select", [(), ("up",)], ids=["every-part", "up"])
@pytest.mark.parametrize("rate", [0.0, 0.5])
def test_a_frozen_tree_steps_as_its_dict_does(select, rate):
    """Variables held as a `FrozenDict`, as a loaded or restored tree may be, step and score as the same
    variables as a dict do, bit for bit, whatever parts step: the scan's trees keep the level's own
    container, where a mask built as a dict beside a frozen level refused the tree map."""
    objective = LMObjective(MODEL, LENGTH, adaptation=ChunkAdaptation(window=3, rate=rate, select=select))
    variables = drawn_variables(0, scale=0.25)
    tokens = np.random.default_rng(0).integers(0, VOCAB, (ROWS, LENGTH + 1)).astype(np.int32)
    held = objective.token_scores(variables, tokens).losses
    frozen = objective.token_scores(freeze(variables), tokens).losses
    np.testing.assert_array_equal(np.asarray(frozen), np.asarray(held))


@attending("xla")
def test_a_run_steps_its_level_by_its_losss_weights_and_resumes_a_step_as_it_stepped(tmp_path):
    """A loss weighing its targets by their probability steps its levels in context by the same weights, a
    decoder's own blocks as well as a level past them, and so does the decoder it samples by and the one its
    saved task draws by. A step's record says whether they did, and a resume steps them as it says, its later
    saves too; one that does not say is refused, whatever its inference declaration holds."""
    adaptation, tokens = ChunkAdaptation(window=3, rate=0.5), _replayed().batch_at(7)[TEXT_KEY]
    variables = drawn_variables(3, scale=0.35)

    def objective(weighted: bool, model=MODEL, adaptation=adaptation) -> LMObjective:
        return LMObjective(model, LENGTH, adaptation=adaptation, ema_decay=None,
                           token_weights=ProbabilityWeights(0.1) if weighted else None)

    def stepped(objective) -> np.ndarray:
        return np.asarray(objective.policy(variables).model.apply(variables, tokens[:, :-1]))

    blocks, own = decoder(continuum=None), drawn_variables(3, decoder(continuum=None), scale=0.35)
    by_block = ChunkAdaptation(window=3, rate=0.5, layers=(0,))
    weighed, plain = (objective(weighted, blocks, by_block).token_scores(own, tokens).losses
                      for weighted in (True, False))
    assert not np.array_equal(weighed[:, 3:], plain[:, 3:])
    logits = {weighted: stepped(objective(weighted)) for weighted in (True, False)}
    assert not np.array_equal(logits[True][:, 3:], logits[False][:, 3:])
    trained = objective(weighted=True)
    task = TextGeneration.from_settings(MODEL, variables, trained.task_settings(), processor=None)
    np.testing.assert_array_equal(task.model.apply(variables, tokens[:, :-1]), logits[True])
    assert_rows_near(trained.token_scores(variables, tokens, logits=True).logits.reshape(-1, VOCAB),
                     logits[True].reshape(-1, VOCAB), "a decoder stepped as its loss steps", scaled=1e-5)

    def trainer(directory) -> Trainer:
        return Trainer(trained, optax.sgd(1e-3), mesh=MeshSpec().build(jax.devices()[:1]),
                       checkpoints=Checkpoints(str(tmp_path / directory)))

    trainer("run").fit({TEXT_KEY: tokens}, steps=1, log_every=100, checkpoint_every=1)

    def resumed(name: str, weighted: bool | None) -> Trainer:
        """A trainer of the run's step, its record stating `weighted`, or nothing."""
        shutil.copytree(tmp_path / "run", tmp_path / name)
        path = tmp_path / name / "1" / "_CHECKPOINT_METADATA"
        held = json.loads(path.read_text())
        step = held["custom_metadata"]["training"]
        assert step.pop(ADAPTATION_WEIGHTED) is True
        if weighted is not None:
            step[ADAPTATION_WEIGHTED] = weighted
        path.write_text(json.dumps(held))
        run = trainer(name)
        run.place()
        return run

    for name, weighted in (("weighted", True), ("unweighted", False)):
        run = resumed(name, weighted)
        np.testing.assert_array_equal(stepped(run.objective), logits[weighted])
        run.fit({TEXT_KEY: tokens}, steps=2, log_every=100, checkpoint_every=1, resume="latest")
        assert Checkpoints(str(tmp_path / name)).training(2)[ADAPTATION_WEIGHTED] is weighted
    with pytest.raises(ValueError):
        resumed("unstated", None)
