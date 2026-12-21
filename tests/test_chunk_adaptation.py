"""Test-time training over the task loss: a continuum level stepped in context (Nested Learning,
arXiv 2512.24695, section 7.1, equation 71; `dew.objectives.lm.adaptation`, `dew.nn.continuum`).

Each claim is held to a literal reading of equation 71, a Python loop over each document's windows
that steps the level by `rate` times its window's summed weighted gradient, written here apart from
the scan, on par with it by check 1 against its own float64 run."""

import functools
from pathlib import Path

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Replaying
from flax import linen as nn
from model_support import attending
from reference_error import assert_as_exact, assert_computes_the_oracle, widened, with_gradients

from dew.batch import TEXT_KEY
from dew.nn.activations import _SLOPES, HIDDEN_ACT
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.continuum import ContinuumLevel
from dew.objectives.lm import LMObjective
from dew.objectives.lm.adaptation import ChunkAdaptation, adapted_scores
from dew.training import Checkpoints, Trainer

VOCAB = 16
FEATURES = 8
LENGTH = 12
ROWS = 64
LEVEL = ContinuumLevel(hidden=4)
FIXTURES = Path(__file__).parent / "fixtures" / "hf"

ADAPTATION_SEEDS = {(1, 0.5, 0.25): 8, (3, 0.5, 0.5): 128, (3, 0.5, 0.25): 8, (3, 0.1, 0.5): 8,
                    (3, 0.0, 0.5): 8, (32, 0.5, 0.5): 8}
"""Check 1's declared seeds for the scan against equation 71's literal loop at each window, rate and
scale, sized paired by `seeds_for` on armada, the most any layout took."""


GRADIENT_SEEDS = {("padded", 3, 0.5, 0.25): 16}
"""Check 1's declared seeds for the outer gradient through the windows' steps where a site compares it
(`scan_as_equation_71`): padded rows at a stable rate, sized paired by `seeds_for` on armada."""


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


def literal_damped_rate(params, adaptation: ChunkAdaptation, parts: list[str], level, summed, energy):
    """A damped window's rate as `equation_71` writes it for the test decoder's affine head tied to its
    embeddings E: Ls = |E|^2 / 2 and Gs = sqrt 2 |E| (Frobenius norms), SiLU's derivative bounds p1, p2,
    the window's weighted sums `energy` of |x|^2, |f|^2, |f| |x| and |x|, |U| at the window's own `level`
    and D's reach along a step of rate d, `summed` the window's gradient; settled toward the fixed point
    of d -> rate / (1 + rate L(d)) from T(rate), four rounds of T(T(d)), a constant of the step."""
    table = jax.lax.stop_gradient(jnp.sum(jnp.square(params["embed_tokens"]["embedding"])))
    curvature, slope = table / 2, jnp.sqrt(2 * table)
    p1, p2 = _SLOPES[HIDDEN_ACT[LEVEL.activation]]
    squares, inputs, crossed, lengths = energy
    rate = adaptation.rate
    # The window steps from its own level, `up`'s norm there.
    output = jax.lax.stop_gradient(jnp.sqrt(jnp.sum(jnp.square(level["up"]["kernel"]))))

    def curvature_along(length):
        def reach(name):
            return length * jnp.sqrt(jnp.sum(jnp.square(summed[name]["kernel"])))

        spread = reach("down") if "down" in parts else 0.0
        norm = output + (reach("up") if "up" in parts else 0.0)
        stretch = (norm ** 2 * p1 ** 2 * squares if "down" in parts else 0.0) + (
            inputs + 2 * p1 * spread * crossed + p1 ** 2 * spread ** 2 * squares if "up" in parts else 0.0)
        bend = (norm * p2 * squares if "down" in parts else 0.0) + (
            p1 * lengths if parts == ["down", "up"] else 0.0)
        return jax.lax.stop_gradient(curvature * stretch + slope * bend)

    def settled(length):
        return rate / (1 + rate * curvature_along(length))

    damped = settled(rate)
    for _ in range(4):
        damped = settled(settled(damped))
    return jax.lax.stop_gradient(damped)


def equation_71(model, variables, hidden, targets, weights, fields, adaptation: ChunkAdaptation, *,
                truth: bool = False, finals: bool = False):
    """Equation 71 read literally, token by token along each row: a run of a document's real tokens
    starts from the level's start; each real token reads its window's level, and at the first real
    token of the run's next window the level steps by `rate` times the summed gradient of the window's
    weighted next-token losses; a padding slot reads the level open at it and weighs nothing. A slot is
    real where the mask marks it and its document is not 0, as every reader of rows takes it. The losses
    are each token's log-softmax, apart from Dew's own cross entropy. A damped step steps its parts'
    kernels (`up`'s, `down`'s or both) at the rate `literal_damped_rate` writes from the window's terms at
    its own level.

    A level a run carries (`ChunkAdaptation.carry`, "run") starts at the trained level plus the carried
    collection's, and runs through the row's documents in turn: a run is the row's real tokens. With
    `finals`, each row's level at its end, its open window's step applied, is returned beside the losses.

    With `truth`, each token's loss is written log(1 + sum over the other tokens of exp(their logit less
    the target's)), whose derivative at the target is minus the others' probabilities summed: the
    float64 truth check 1 holds both arms to (`truthful`). The log-softmax's derivative there, p_y - 1,
    cancels in any precision once the others' probabilities sum below half an ulp of 1 (logits of a
    target 40 above the rest, as 0.5 N(0, 1) weights draw), and gives an exact 0 where the derivative
    is about 4e-17."""
    params = variables["params"]
    start = params["continuum"]
    carries = adaptation.carry == "run"
    if carries:
        start = jax.tree.map(jnp.add, start, variables["carried"])
    rows, length = targets.shape
    valid = fields.get("attention_mask")
    documents = fields.get("segment_ids")
    real = (jnp.ones((rows, length), bool) if valid is None else jnp.asarray(valid, bool))
    if documents is not None:
        real = real & (jnp.asarray(documents) != 0)
    documents = (jnp.zeros((rows, length), jnp.int32) if documents is None or carries
                 else jnp.asarray(documents, jnp.int32))

    def token_loss(level, state, target):
        held = {**variables, "params": {**params, "continuum": level}}
        logits = model.apply(variables, model.apply(held, state[None], method="continuum_states"),
                             method="head_logits")[0]
        if truth:
            others = jnp.where(jnp.arange(logits.shape[-1]) == target, 0, logits - logits[target])
            return jax.nn.logsumexp(others)
        return -jax.nn.log_softmax(logits)[target]

    def choose(condition, first, second):
        return jax.tree.map(lambda one, other: jnp.where(condition, one, other), first, second)

    parts = [name for name in ("down", "up") if not adaptation.select or name in adaptation.select]

    def stepped(level, summed, energy):
        if adaptation.damped:
            rate = literal_damped_rate(params, adaptation, parts, level, summed, energy)
            return {name: {**part, "kernel": part["kernel"] - rate * summed[name]["kernel"]}
                    if name in parts else part for name, part in level.items()}
        return {name: jax.tree.map(lambda leaf, grad: leaf - adaptation.rate * grad, part, summed[name])
                if not adaptation.select or name in adaptation.select else part
                for name, part in level.items()}

    zeros = jax.tree.map(jnp.zeros_like, start)

    def token(carry, slot):
        level, summed, energy, count, opened, document, begun = carry
        state, target, weight, here_real, here = slot
        new_run = here_real & (~begun | (here != document))
        level, summed = choose(new_run, start, level), choose(new_run, zeros, summed)
        energy = jnp.where(new_run, 0, energy)
        count, opened = jnp.where(new_run, 0, count), jnp.where(new_run, 0, opened)
        document, begun = jnp.where(new_run, here, document), begun | new_run
        moved = here_real & (count // adaptation.window != opened)
        level = choose(moved, stepped(level, summed, energy), level)
        summed, energy = choose(moved, zeros, summed), jnp.where(moved, 0, energy)
        opened = jnp.where(moved, count // adaptation.window, opened)
        loss, pull = jax.vjp(lambda at: token_loss(at, state, target), level)
        weighed = jnp.where(here_real, weight, 0).astype(loss.dtype)
        (gradient,) = pull(weighed)
        summed = jax.tree.map(jnp.add, summed, gradient)
        # The token's terms at the level it read, its window's.
        inputs = jax.lax.stop_gradient(jax.nn.silu(state @ level["down"]["kernel"]))
        squares, fed = jnp.sum(jnp.square(state)), jnp.sum(jnp.square(inputs))
        terms = jnp.stack([squares, fed, jnp.sqrt(fed * squares), jnp.sqrt(squares)])
        energy = energy + weighed * jax.lax.stop_gradient(terms)
        return (level, summed, energy, count + here_real, opened, document, begun), loss

    def row_losses(row_hidden, row_targets, row_weights, row_real, row_documents):
        first = (start, zeros, jnp.zeros((4,), hidden.dtype), jnp.int32(0), jnp.int32(-1), jnp.int32(0),
                 jnp.zeros((), bool))
        (level, summed, energy, *_), losses = jax.lax.scan(
            token, first, (row_hidden, row_targets, row_weights, row_real, row_documents))
        return (losses, stepped(level, summed, energy)) if finals else losses

    return jax.vmap(row_losses)(hidden, targets, weights, real, documents)


LAYOUTS = ("documents", "packed", "padded")
"""One document a row; rows packed with documents of one to seven tokens, a document's number used
again after another's; and those rows with padding inside documents and after them, marked by a
validity mask and document 0."""


def fields_of(kind: str, rows: int = ROWS) -> dict[str, np.ndarray]:
    """The rows' token fields for a layout of `LAYOUTS`, or for the padded rows marked by document 0
    alone (`segment_padded`) or by an all-true mask beside it (`unmarked_mask`)."""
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
    if kind == "segment_padded":
        return {"segment_ids": padded}
    if kind == "unmarked_mask":
        return {"segment_ids": padded, "attention_mask": np.ones_like(valid)}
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
@pytest.mark.parametrize("kind", LAYOUTS)
@pytest.mark.parametrize(("window", "rate", "scale"), [
    (1, 0.5, 0.25), (3, 0.5, 0.25), (3, 0.1, 0.5), (3, 0.0, 0.5), (32, 0.5, 0.5)])
def test_the_scan_steps_the_level_as_equation_71(kind, window, rate, scale):
    """Each target's loss is equation 71's (`scan_as_equation_71`) at a window of one token (online SGD),
    of three, of more than the row (the level as trained), at rates of a half, a tenth and zero, over
    weights drawn at a quarter, where a half's step does not diverge, and at a half where the rate or the
    window keeps it from diverging."""
    scan_as_equation_71(kind, window, rate, scale)


def scan_as_equation_71(kind: str, window: int, rate: float, scale: float) -> None:
    """Each target's loss is equation 71's: its window read at the level stepped by every window of
    its run before it, on par with the literal loop (check 1); one document a row, packed rows whose runs
    each start from the level's start, a number reused after another document's starting a run of its
    own, and padded rows whose padding reads the open window and splits no run."""
    fields = {name: jnp.asarray(value) for name, value in fields_of(kind).items()}
    adaptation = ChunkAdaptation(window=window, rate=rate)

    def dew(variables, hidden, targets, weights):
        return adapted_scores(MODEL, variables, hidden, targets, weights, fields, adaptation,
                              predict=False, logits=False).losses

    def reference(truth):
        return lambda variables, hidden, targets, weights: equation_71(
            MODEL, variables, hidden, targets, weights, fields, adaptation, truth=truth)

    site(dew, reference, lambda seed: draw(seed, scale=scale),
         f"equation 71 over {kind} at a window of {window}, rate {rate}, scale {scale}",
         ADAPTATION_SEEDS[window, rate, scale])
    if (seeds := GRADIENT_SEEDS.get((kind, window, rate, scale))) is not None:
        # The outer gradient through the windows' steps, the meta-gradient a run trains by, against the
        # literal loop's, over a stable rate's draws.
        def summed(scored):
            return lambda variables, hidden, targets, weights: jnp.sum(
                weights * scored(variables, hidden, targets, weights))

        def gradient(fn):
            def taken(variables, hidden, targets, weights, cotangent):
                return with_gradients(lambda variables, hidden: fn(variables, hidden, targets, weights))(
                    variables, hidden, cotangent)
            return taken

        site(gradient(summed(dew)), lambda truth: gradient(summed(reference(truth))),
             lambda seed: (*draw(seed, scale=scale), np.float32(1.0)),
             f"the outer gradient over {kind} at a window of {window}, rate {rate}, scale {scale}", seeds)


CHAIN = (ContinuumLevel(hidden=4), ContinuumLevel(hidden=6, activation="gelu_pytorch_tanh"))
"""A two-level chain (`dew.nn.continuum.continuum_chain`), its levels of different widths and activations,
so a level read in another's place shows."""

CHAINED = decoder(continuum=CHAIN)


DAMPED_CHAIN_SEEDS = 8
"""Check 1's declared seeds for a damped chain's site (`test_a_damped_chain_steps_each_level_as_the_literal_
loop`)."""


def chain_loop(model, variables, hidden, targets, weights, fields, adaptation: ChunkAdaptation, *,
               truth: bool = False):
    """Equation 71 read literally for each level of a chain (`dew.nn.continuum`), token by token along
    each row: a run of a document's real tokens starts every level from its start; at the first real
    token of a level's next window that level steps by its rate times the summed gradient of its window's
    weighted next-token losses, each token's gradient in each level taken where it read every level, and
    each token reads every level as its own windows left it, through the chain in its order. With
    `truth`, the losses are `equation_71`'s float64 truth. A damped chain (`ChunkAdaptation.damped`)
    steps each level at the rate its bound takes over its window (`chain_rate`), each token's terms read
    where it read every level, the bound's constants the step's.

    The loop is written apart from Dew's scan; the damped rate's arithmetic is `_step_rate`'s, a constant
    of the step, which the literal loop calls on the window's own terms as it gathers them."""
    from dew.objectives.lm.adaptation import _WIDTH, _gathered, _joined, _slot_terms, _step_rate

    start = model.in_context_level(variables)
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

    def token_loss(levels, state, target):
        held = model.with_in_context_level(variables, levels)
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
            held = model.with_in_context_level(variables, start)
            read.append(model.apply(held, passed, parts, at, at > 0, method="level_terms"))
            passed = model.apply(held, passed, at, method="continuum_states")
        head = jax.lax.stop_gradient(model.apply(variables, passed, method="head_bounds"))
        read = [jax.lax.stop_gradient(level) for level in read]

    def token_terms(levels, state, weight):
        """The token's terms for each level at the levels it read (`_slot_terms`), `[levels, _WIDTH]`."""
        held = model.with_in_context_level(variables, levels)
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


@attending("xla")
@pytest.mark.parametrize("kind", LAYOUTS)
def test_a_damped_chain_steps_each_level_as_the_literal_loop(kind):
    """A damped chain (`ChunkAdaptation.damped`) steps each level at the rate its window's bound takes,
    the bound read through the levels after it (`LevelTerms.jacobian`, `bend`) at the states and versions
    each token read, each target's loss on par with the literal loop's (`chain_loop`, check 1), at a rate
    whose plain step overshoots, over every layout."""
    fields = {name: jnp.asarray(value) for name, value in fields_of(kind).items()}
    adaptation = ChunkAdaptation(window=(3, 6), rate=(5.0, 2.0), damped=True)

    def dew(variables, hidden, targets, weights):
        return adapted_scores(CHAINED, variables, hidden, targets, weights, fields, adaptation,
                              predict=False, logits=False).losses

    def reference(truth):
        return lambda variables, hidden, targets, weights: chain_loop(
            CHAINED, variables, hidden, targets, weights, fields, adaptation, truth=truth)

    def chained_draw(seed: int):
        _, hidden, targets, weights = draw(seed, scale=0.5)
        return drawn_variables(seed, CHAINED, scale=0.5), hidden, targets, weights

    site(dew, reference, chained_draw, f"a damped chain over {kind}", DAMPED_CHAIN_SEEDS)


def _replayed():
    """The batch for each step of a run, its position the stream's checkpointed state."""
    return Replaying(lambda position: {TEXT_KEY: np.random.default_rng(position).integers(
        0, VOCAB, (8, LENGTH + 1)).astype(np.int32)})


def _checkpointed(objective, directory):
    """A trainer of `objective` checkpointing under `directory`."""
    return Trainer(objective, optax.adam(3e-3), key=jax.random.key(0),
                   checkpoints=Checkpoints(str(directory)))


def _steep(variables):
    """`variables` whose tied head's Gram has the ones direction and a leading one orthogonal to it as exact
    eigenvectors: 8 a (u_0 - u_1) / sqrt(2), u_k the k-th basis vector, beside 0.01 b ones / sqrt(F), its
    vocabulary vectors a and b orthogonal, so a power iteration from the ones vector stays on the small
    eigenvalue (the first review's P1)."""
    rng = np.random.default_rng(1)
    leading = np.zeros(FEATURES)
    leading[0], leading[1] = 2 ** -0.5, -(2 ** -0.5)
    a = rng.standard_normal(VOCAB)
    b = rng.standard_normal(VOCAB)
    b -= (a @ b) / (a @ a) * a
    steep = 8.0 * np.outer(a, leading) + 0.01 * np.outer(b, np.full(FEATURES, FEATURES ** -0.5))
    table = {"embedding": steep.astype(np.float32)}
    return {**variables, "params": {**variables["params"], "embed_tokens": table}}


def _scaled(variables, scale: float = 0.37):
    """`variables` with each checkpoint input quantizer's scale at `scale`, a positive one, where a draw
    holds N(0, 1) values."""
    from dew.quantization import QUANTIZATION

    return {**variables, QUANTIZATION: jax.tree.map(lambda leaf: np.full_like(leaf, scale),
                                                    variables[QUANTIZATION])}


def _checkpoint(site: str, **options) -> CausalTransformer:
    """The test decoder built with `options`, computing under a checkpoint's FP8 quantizer of `site`'s
    input."""
    from dew.quantization import InputQuantization

    return InputQuantization(format="modelopt", sites=((site, "fp8"),)).apply(decoder(**options))


MOVES = 1e-6
"""The least fraction of the optimal stable step, 1 / L for L the window loss's largest curvature, a
damped step takes at every head and part (`test_a_damped_rate_holds_below_one_over_its_windows_curvature_
along_its_step`): a requirement, that the step moves the level. Where the bound read the plain step's reach
and a head transform's norm at its epsilon, these draws' steps took 5e-14 to 3e-9 of it with both parts
stepping, and 2e-10 to 7e-9 under the transform (main 62a555f17, armada job 20261102181903-215d5dc6); its
own fixed point and the window's states take 5.5e-6 to 2.2e-2 (fix/t67a-review, job
20261102182705-facdb322)."""


@attending("xla")
@pytest.mark.parametrize("select", [(), ("up",)], ids=["every-part", "up"])
@pytest.mark.parametrize("rate", [0.0, 0.5])
def test_a_frozen_tree_steps_as_its_dict_does(select, rate):
    """Variables held as a `FrozenDict`, as a loaded or restored tree may be, step and score as the same
    variables as a dict do, bit for bit, whatever parts step: the scan's trees keep the level's own
    container, where a mask built as a dict beside a frozen level refused the tree map."""
    from flax.core import freeze

    objective = LMObjective(MODEL, LENGTH, adaptation=ChunkAdaptation(window=3, rate=rate, select=select))
    variables = drawn_variables(0, scale=0.25)
    tokens = np.random.default_rng(0).integers(0, VOCAB, (ROWS, LENGTH + 1)).astype(np.int32)
    held = objective.token_scores(variables, tokens).losses
    frozen = objective.token_scores(freeze(variables), tokens).losses
    np.testing.assert_array_equal(np.asarray(frozen), np.asarray(held))


def assert_probability_weighted_matches_explicit(objective: LMObjective, unweighted: LMObjective,
                                                 variables, tokens, window: int, explicit_fn,
                                                 label: str, *, roundings: int = 10_000):
    """Hold a probability-weighted adapted objective's loss, later-window logits, and gradients in
    float64 to its direct weighted-step reference, and check that weighting moves those logits."""
    from dew.objectives.base import Step

    step = Step(jnp.asarray(0), jax.random.key(0), None)

    def dew_loss(params):
        stats, _, pred = objective.predict(params, {TEXT_KEY: tokens}, step, train=True, logits=True)
        loss, _ = objective.reduce_loss(stats)
        assert pred.logits is not None
        return loss, pred.logits[:, window:]

    (got_loss, got_logits1), got_grad = jax.value_and_grad(dew_loss, has_aux=True)(variables)
    (exp_loss, exp_logits1), exp_grad = jax.value_and_grad(explicit_fn, has_aux=True)(variables)
    plain_logits1 = unweighted.token_scores(variables, tokens, logits=True).logits[:, window:]
    assert not np.array_equal(np.asarray(got_logits1), np.asarray(plain_logits1))
    assert_computes_the_oracle(np.asarray(got_logits1), np.asarray(exp_logits1),
                               f"{label} logits", roundings=roundings)
    assert_computes_the_oracle(np.asarray(got_loss), np.asarray(exp_loss),
                               f"{label} loss", roundings=roundings)
    for (path, g_got), g_exp in zip(jax.tree_util.tree_leaves_with_path(got_grad),
                                    jax.tree.leaves(exp_grad), strict=True):
        assert_computes_the_oracle(np.asarray(g_got), np.asarray(g_exp),
                                   f"{label} gradient at {jax.tree_util.keystr(path)}",
                                   roundings=roundings)
    return exp_logits1


@attending("xla")
def test_probability_weighted_chunk_adaptation_matches_explicit_weighted_update(tmp_path):
    """A probability-weighted language-model objective with `ChunkAdaptation` applies the same detached
    probability weight inside the continuum level's inner update as the outer loss, and persists that
    weighting into `InContextDecoder`."""
    from dew.inference.tasks import TextGeneration
    from dew.objectives.lm.chunked import ProbabilityWeights, logits_cross_entropy

    window, seq_len, rate = 3, 6, 0.5
    weighing = ProbabilityWeights(floor=0.1)
    adaptation = ChunkAdaptation(window=window, rate=rate)
    with jax.enable_x64(new_val=True):
        wide_model = MODEL.clone(dtype=jnp.float64)
        objective = LMObjective(wide_model, seq_len, adaptation=adaptation, token_weights=weighing,
                                ema_decay=None)
        unweighted = LMObjective(wide_model, seq_len, adaptation=adaptation, ema_decay=None)
        variables = widened(drawn_variables(3, scale=0.35))
        tokens = jnp.asarray(np.random.default_rng(7).integers(0, VOCAB, (2, seq_len + 1), dtype=np.int32))

        def explicit_second_window(params):
            hidden = wide_model.apply(params, tokens[:, :-1], method="hidden_states")
            targets = tokens[:, 1:]
            start = wide_model.in_context_level(params)
            assert start is not None

            def window0_weighted_loss(level_per_row):
                def row_loss(level, h, tgt):
                    held = wide_model.with_in_context_level(params, level)
                    passed = wide_model.apply(held, h[None], method="continuum_states")
                    logits = wide_model.apply(held, passed, method="head_logits")[0]
                    ce, _, _ = logits_cross_entropy(logits, tgt, predict=False)
                    return jnp.sum(weighing.held(ce) * ce)
                return jnp.sum(jax.vmap(row_loss)(level_per_row, hidden[:, :window], targets[:, :window]))

            batched = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (2, *leaf.shape)), start)
            grad0 = jax.grad(window0_weighted_loss)(batched)
            stepped = jax.tree.map(lambda p, g: p - rate * g, batched, grad0)

            def row_logits(level, h):
                held = wide_model.with_in_context_level(params, level)
                passed = wide_model.apply(held, h[None], method="continuum_states")
                return wide_model.apply(held, passed, method="head_logits")[0]

            logits0 = jax.vmap(row_logits)(batched, hidden[:, :window])
            logits1 = jax.vmap(row_logits)(stepped, hidden[:, window:])
            all_logits = jnp.concatenate([logits0, logits1], axis=1)
            ce, _, _ = logits_cross_entropy(all_logits, targets, predict=False)
            return jnp.sum(weighing.held(ce) * ce) / ce.size, logits1

        exp_logits1 = assert_probability_weighted_matches_explicit(
            objective, unweighted, variables, tokens, window, explicit_second_window,
            "probability-weighted chunk adaptation",
        )
        settings = objective.task_settings()
        assert settings is not None
        built = TextGeneration.from_settings(wide_model, variables, settings, processor=None)
        decoded_logits = built.model.apply(variables, tokens[:, :-1])
        assert_computes_the_oracle(np.asarray(decoded_logits[:, window:]), np.asarray(exp_logits1),
                                   "InContextDecoder weighted logits", roundings=10_000)
        live_logits = objective.policy(variables).model.apply(variables, tokens[:, :-1])
        unweighted_policy_logits = unweighted.policy(variables).model.apply(variables, tokens[:, :-1])
        np.testing.assert_array_equal(np.asarray(live_logits), np.asarray(decoded_logits))
        assert not np.array_equal(np.asarray(live_logits[:, window:]),
                                  np.asarray(unweighted_policy_logits[:, window:]))

        # Row 18771: real on-disk checkpoint resume distinguishes pre-weighting checkpoints (`InContext`
        # without `token_weights`), weighted c6edd-era checkpoints (`InContext` carrying `token_weights`
        # without `ADAPTATION_WEIGHTED`), ambiguous markerless undrawn checkpoints (refused), and new
        # explicit-marker checkpoints.
    _check_adaptation_checkpoint_provenance(tmp_path, seq_len, adaptation, weighing)


def _check_adaptation_checkpoint_provenance(tmp_path, seq_len: int, adaptation, weighing) -> None:
    """Row 18771: real on-disk Orbax checkpoint provenance checks for `ChunkAdaptation` +
    `ProbabilityWeights` across pre-weighting, c6edd-era markerless weighted, ambiguous undrawn, and
    explicit-marker checkpoints."""
    import json
    import shutil

    from dew.objectives.lm.objective import ADAPTATION_WEIGHTED
    from dew.training import MeshSpec

    mesh = MeshSpec().build(jax.devices()[:1])
    obj = LMObjective(MODEL, seq_len, adaptation=adaptation, token_weights=weighing, ema_decay=None)
    unweighted_obj = LMObjective(MODEL, seq_len, adaptation=adaptation, ema_decay=None)
    f32_vars = drawn_variables(3, scale=0.35)
    f32_tokens = jnp.asarray(np.random.default_rng(7).integers(0, VOCAB, (2, seq_len + 1), dtype=np.int32))
    weighted_logits = obj.policy(f32_vars).model.apply(f32_vars, f32_tokens[:, :-1])
    unweighted_logits = unweighted_obj.policy(f32_vars).model.apply(f32_vars, f32_tokens[:, :-1])
    assert not np.array_equal(np.asarray(weighted_logits), np.asarray(unweighted_logits))
    sample = {TEXT_KEY: np.asarray(f32_tokens, np.int32)}

    base_dir, meta = _save_one_step_meta(tmp_path / "era3", obj, sample, mesh)
    assert meta["custom_metadata"]["training"][ADAPTATION_WEIGHTED] is True
    assert meta["custom_metadata"]["artifact"]["adaptation"]["token_weights"] is not None

    # 1. Real c6edd-era markerless weighted checkpoint: `training` lacks `ADAPTATION_WEIGHTED`, while
    # `artifact["adaptation"]` carries `token_weights` -> resumes WITH weighted inner adaptation intact.
    c6edd_trainer = _clone_and_place(
        base_dir, tmp_path / "c6edd_weighted", obj, mesh,
        lambda custom: custom["training"].pop(ADAPTATION_WEIGHTED))
    assert isinstance(c6edd_trainer.objective, LMObjective)
    assert c6edd_trainer.objective.training_record()[ADAPTATION_WEIGHTED] is True
    c6edd_logits = c6edd_trainer.objective.policy(f32_vars).model.apply(f32_vars, f32_tokens[:, :-1])
    np.testing.assert_array_equal(np.asarray(c6edd_logits), np.asarray(weighted_logits))

    # 2. Real pre-weighting checkpoint: `training` lacks `ADAPTATION_WEIGHTED` AND `artifact["adaptation"]`
    # lacks `token_weights` -> resumes with legacy unweighted inner adaptation preserved across re-saves.
    legacy_dir = tmp_path / "pre_weighting"
    shutil.copytree(base_dir, legacy_dir)
    legacy_meta = json.loads((legacy_dir / "1" / "_CHECKPOINT_METADATA").read_text())
    legacy_meta["custom_metadata"]["training"].pop(ADAPTATION_WEIGHTED)
    legacy_meta["custom_metadata"]["artifact"]["adaptation"].pop("token_weights", None)
    (legacy_dir / "1" / "_CHECKPOINT_METADATA").write_text(json.dumps(legacy_meta))
    legacy_trainer = Trainer(obj, optax.sgd(1e-3), mesh=mesh, checkpoints=Checkpoints(str(legacy_dir)))
    legacy_trainer.fit(sample, steps=2, log_every=100, checkpoint_every=1, resume="latest")
    assert legacy_trainer.checkpoints is not None
    legacy_trainer.checkpoints.wait()
    assert isinstance(legacy_trainer.objective, LMObjective)
    assert legacy_trainer.objective.training_record()[ADAPTATION_WEIGHTED] is False
    legacy_logits = legacy_trainer.objective.policy(f32_vars).model.apply(f32_vars, f32_tokens[:, :-1])
    np.testing.assert_array_equal(np.asarray(legacy_logits), np.asarray(unweighted_logits))
    step2_meta = json.loads((legacy_dir / "2" / "_CHECKPOINT_METADATA").read_text())
    assert step2_meta["custom_metadata"]["training"][ADAPTATION_WEIGHTED] is False
    assert step2_meta["custom_metadata"]["artifact"]["adaptation"].get("token_weights") is None

    _check_train_only_adaptation_provenance(
        tmp_path, base_dir, MODEL, seq_len, adaptation, weighing, obj, sample, mesh)


def _save_one_step_meta(ckpt_dir, objective, data, mesh):
    import json

    import optax

    from dew.checkpoints import Checkpoints
    from dew.training import Trainer

    trainer = Trainer(objective, optax.sgd(1e-3), mesh=mesh, checkpoints=Checkpoints(str(ckpt_dir)))
    trainer.fit(data, steps=1, log_every=100, checkpoint_every=1)
    assert trainer.checkpoints is not None
    trainer.checkpoints.wait()
    return ckpt_dir, json.loads((ckpt_dir / "1" / "_CHECKPOINT_METADATA").read_text())


def _clone_and_place(src_dir, dst_dir, objective, mesh, mutate, *, place: bool = True):
    import json
    import shutil

    import optax

    from dew.checkpoints import Checkpoints
    from dew.training import Trainer

    shutil.copytree(src_dir, dst_dir)
    meta_path = dst_dir / "1" / "_CHECKPOINT_METADATA"
    meta = json.loads(meta_path.read_text())
    mutate(meta["custom_metadata"])
    meta_path.write_text(json.dumps(meta))
    trainer = Trainer(objective, optax.sgd(1e-3), mesh=mesh, checkpoints=Checkpoints(str(dst_dir)))
    if place:
        trainer.place()
    return trainer


def _check_train_only_adaptation_provenance(
    tmp_path, base_dir, model, seq_len: int, adaptation, weights, obj, sample, mesh,
) -> None:
    """Row 18849: modern training-only checkpoints (e.g. `loss_role=Role.ASSISTANT`, where `artifact` holds no
    `InContext`) save `ADAPTATION_WEIGHTED` directly and resume cleanly; markerless training-only checkpoints
    never guess from Git ancestry (even when `environment["revision"]` carries a commit hash or `clean=False`)
    and refuse exact resume until explicitly bound via generation-bound `bind_adaptation_weighted`."""
    import optax

    from dew.checkpoints import Checkpoints
    from dew.checkpoints._step_records import bind_adaptation_weighted
    from dew.data.chat import ROLES_KEY, Role
    from dew.objectives.lm import objective as lm_obj
    from dew.training import Trainer

    weighted_key = lm_obj.ADAPTATION_WEIGHTED
    role_obj = lm_obj.LMObjective(model, seq_len, pad_id=0, adaptation=adaptation, token_weights=weights,
                                  loss_role=Role.ASSISTANT)
    role_sample = {**sample, ROLES_KEY: np.full(sample[TEXT_KEY].shape, Role.ASSISTANT.value, np.int32)}
    role_dir, role_meta = _save_one_step_meta(tmp_path / "train_only_role", role_obj, role_sample, mesh)
    assert role_meta["custom_metadata"]["artifact"] is None or "adaptation" not in (
        role_meta["custom_metadata"]["artifact"] or {})
    assert role_meta["custom_metadata"]["training"][weighted_key] is True
    # Modern training-only checkpoint resumes cleanly with no inference artifact.
    modern_role = Trainer(role_obj, optax.sgd(1e-3), mesh=mesh, checkpoints=Checkpoints(str(role_dir)))
    modern_role.place()
    assert modern_role.objective.training_record()[weighted_key] is True

    # Row 18947: markerless training-only checkpoints from verified clean published revisions resolve
    # directly (weighted `c6edd9628db3` -> True, pre-weighting `155e95badca4` -> False).
    clean_weighted = _clone_and_place(
        role_dir, tmp_path / "train_only_clean_weighted", role_obj, mesh,
        lambda custom: (
            custom["training"].pop(weighted_key),
            custom.__setitem__("environment", {
                "revision": "c6edd9628db3deb8659f9e37f4a1a22e3b662c0c", "clean": True})))
    assert clean_weighted.objective.training_record()[weighted_key] is True

    clean_unweighted = _clone_and_place(
        role_dir, tmp_path / "train_only_clean_unweighted", role_obj, mesh,
        lambda custom: (
            custom["training"].pop(weighted_key),
            custom.__setitem__("environment", {
                "revision": "155e95badca45e8922a2e47de73a6941f62341ba", "clean": True})))
    assert clean_unweighted.objective.training_record()[weighted_key] is False

    # Dirty, unknown, or unversioned markerless checkpoints still refuse until explicitly bound.
    dirty_dir = tmp_path / "train_only_markerless_dirty"
    dirty_trainer = _clone_and_place(
        role_dir, dirty_dir, role_obj, mesh,
        lambda custom: (custom["training"].pop(weighted_key),
                        custom.__setitem__("environment", {
                            "revision": "c6edd9628db3deb8659f9e37f4a1a22e3b662c0c", "clean": False})),
        place=False)
    with pytest.raises(ValueError):
        dirty_trainer.place()
    bind_adaptation_weighted(str(dirty_dir), 1, weighted=True)
    bound_true = Trainer(role_obj, optax.sgd(1e-3), mesh=mesh, checkpoints=Checkpoints(str(dirty_dir)))
    bound_true.place()
    assert bound_true.objective.training_record()[weighted_key] is True

    ambig_dir = tmp_path / "ambiguous_undrawn"
    ambig_trainer = _clone_and_place(
        base_dir, ambig_dir, obj, mesh,
        lambda custom: (custom["training"].pop(weighted_key),
                        custom.__setitem__("artifact", None),
                        custom.__setitem__("environment", {"revision": "unversioned"})),
        place=False)
    with pytest.raises(ValueError):
        ambig_trainer.place()
    bind_adaptation_weighted(str(ambig_dir), 1, weighted=False)
    migrated_trainer = Trainer(obj, optax.sgd(1e-3), mesh=mesh, checkpoints=Checkpoints(str(ambig_dir)))
    migrated_trainer.place()
    assert migrated_trainer.objective.training_record()[weighted_key] is False

    marked_trainer = _clone_and_place(
        base_dir, tmp_path / "marked_undrawn", obj, mesh,
        lambda custom: custom.__setitem__("artifact", None))
    assert marked_trainer.objective.training_record()[weighted_key] is True
    _check_local_and_coexisting_generation_bindings(tmp_path, role_dir, role_obj, role_sample, mesh,
                                                    weighted_key)


def _check_local_and_coexisting_generation_bindings(
    tmp_path, role_dir, role_obj, role_sample, mesh, weighted_key: str,
) -> None:
    """Row 18849: attest legacy headers without `save` by `commit_timestamp_nsecs` (never descriptive
    metadata), and preserve coexisting durable/local `(step, generation)` bindings across local tier loss."""
    import json
    import shutil

    from dew.checkpoints import Checkpoints
    from dew.checkpoints._step_records import bind_adaptation_weighted
    from dew.training import Trainer

    pers_dir, local_dir = tmp_path / "local_pers", tmp_path / "local_tier"
    shutil.copytree(role_dir, pers_dir)
    writer_ckpts = Checkpoints(str(pers_dir), local_directory=str(local_dir), local_every=1)
    Trainer(role_obj, optax.sgd(1e-3), mesh=mesh, checkpoints=writer_ckpts).fit(
        role_sample, steps=2, checkpoint_every=10)
    writer_ckpts.wait()
    local_step = local_dir / "process0" / "2"
    meta_path = local_step / "_CHECKPOINT_METADATA"
    local_meta = json.loads(meta_path.read_text())
    local_meta["custom_metadata"]["training"].pop(weighted_key)
    local_meta["custom_metadata"].pop("save", None)
    meta_path.write_text(json.dumps(local_meta))
    tiered = Checkpoints(str(pers_dir), local_directory=str(local_dir), local_every=1)
    assert tiered.latest == 2
    with pytest.raises(ValueError):
        Trainer(role_obj, optax.sgd(1e-3), mesh=mesh, checkpoints=tiered).place()
    tiered.bind_adaptation_weighted(2, weighted=True)
    resumed_local = Trainer(role_obj, optax.sgd(1e-3), mesh=mesh, checkpoints=tiered)
    resumed_local.place()
    assert resumed_local.objective.training_record()[weighted_key] is True
    # Mutating only `commit_timestamp_nsecs` with identical descriptive metadata invalidates the binding.
    local_meta["commit_timestamp_nsecs"] = int(local_meta["commit_timestamp_nsecs"]) + 1
    meta_path.write_text(json.dumps(local_meta))
    with pytest.raises(ValueError):
        Trainer(role_obj, optax.sgd(1e-3), mesh=mesh,
                checkpoints=Checkpoints(str(pers_dir), local_directory=str(local_dir),
                                        local_every=1)).place()

    # Coexisting durable and local markerless checkpoints at step 2 with distinct save IDs: binding local
    # must NOT erase durable's binding when the local tier is subsequently lost.
    co_pers, co_local = tmp_path / "co_pers", tmp_path / "co_local"
    co_ckpts = Checkpoints(str(co_pers), local_directory=str(co_local), local_every=1)
    Trainer(role_obj, optax.sgd(1e-3), mesh=mesh, checkpoints=co_ckpts).fit(
        role_sample, steps=2, checkpoint_every=2)
    co_ckpts.wait()
    for path, save_id in ((co_pers / "2", "durable-gen-2"), (co_local / "process0" / "2", "local-gen-2")):
        mp = path / "_CHECKPOINT_METADATA"
        meta = json.loads(mp.read_text())
        meta["custom_metadata"]["save"] = save_id
        meta["custom_metadata"]["training"].pop(weighted_key, None)
        mp.write_text(json.dumps(meta))
    bind_adaptation_weighted(str(co_pers), 2, weighted=True)
    co_tiered = Checkpoints(str(co_pers), local_directory=str(co_local), local_every=1)
    co_tiered.bind_adaptation_weighted(2, weighted=False)
    tr_loc = Trainer(role_obj, optax.sgd(1e-3), mesh=mesh, checkpoints=co_tiered)
    tr_loc.place()
    assert tr_loc.objective.training_record()[weighted_key] is False
    shutil.rmtree(co_local)
    tr_dur = Trainer(role_obj, optax.sgd(1e-3), mesh=mesh, checkpoints=Checkpoints(str(co_pers)))
    tr_dur.place()
    assert tr_dur.objective.training_record()[weighted_key] is True
    _check_multiproc_local_adaptation_provenance(tmp_path, pers_dir, local_dir, local_meta, weighted_key)


def _check_multiproc_local_adaptation_provenance(tmp_path, pers_dir, local_dir, base_meta,
                                                 weighted_key: str) -> None:
    """Row 18849: markerless local checkpoints lacking save IDs agree on one canonical pool-wide holder
    timestamp across all ranks — both when all replicas survive (distinct per-rank Orbax timestamps)
    and when recovering from surviving holders after rank 0 loses its copy."""
    import json
    import shutil

    from dew.checkpoints import Checkpoints, _step_records as sr

    mp_pers, mp_local = tmp_path / "mp_pers", tmp_path / "mp_local"
    shutil.copytree(pers_dir, mp_pers)
    r0_ns = int(base_meta["commit_timestamp_nsecs"])
    timestamps = {0: r0_ns, 1: r0_ns + 777, 2: r0_ns + 999}
    for rank, ts in timestamps.items():
        dst = mp_local / f"process{rank}" / "2"
        shutil.copytree(local_dir / "process0" / "2", dst)
        meta_file = dst / "_CHECKPOINT_METADATA"
        meta = json.loads(meta_file.read_text())
        meta["commit_timestamp_nsecs"] = ts
        meta_file.write_text(json.dumps(meta))

    # Case 1: all replicas present (`pool_size=3`, distinct per-rank Orbax commit timestamps).
    # Bind once at migration time: every verified holder timestamp is bound (row 19020).
    ckpts_all = Checkpoints(str(mp_pers), local_directory=str(mp_local), local_every=1)
    all_ts = [timestamps[0], timestamps[1], timestamps[2]]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sr, "pool_size", lambda: 3)
        mp.setattr(jax, "process_index", lambda: 0)
        mp.setattr(Checkpoints, "_local_latest", lambda self, pinned=None: 2)
        mp.setattr(sr, "from_every_process", lambda val: all_ts if val == r0_ns else [val, val, val])
        ckpts_all.bind_adaptation_weighted(2, weighted=True)
    # Row 19091: explicit `weighted` binding cannot override save-owned `artifact['adaptation']` evidence.
    from dew.objectives.lm.adaptation import InContext
    from dew.objectives.lm.objective import ProbabilityWeights, with_adaptation_provenance
    from dew.registry import to_record

    save_owned_art = {"adaptation": to_record(
        InContext(ChunkAdaptation(), token_weights=ProbabilityWeights(floor=0.1)), InContext)}
    markerless_tr = {"adaptation": {"levels": 1}, "token_weights": {"floor": 0.1}}
    assert with_adaptation_provenance(markerless_tr, save_owned_art, weighted=True)[weighted_key] is True
    with pytest.raises(ValueError, match="conflicts with save-owned"):
        with_adaptation_provenance(markerless_tr, save_owned_art, weighted=False)
    for rank in (0, 1, 2):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sr, "pool_size", lambda: 3)
            mp.setattr(jax, "process_index", lambda r=rank: r)
            mp.setattr(Checkpoints, "_local_latest", lambda self, pinned=None: 2)
            mp.setattr(sr, "from_every_process",
                       lambda val: [r0_ns, None, None] if val in (r0_ns, None) else [val, val, val])
            mp.setattr(sr, "agreed", lambda _what, fn: fn())
            mp.setattr(sr, "agreed_same", lambda _what, fn: fn())
            ckpts_rk = Checkpoints(str(mp_pers), local_directory=str(mp_local), local_every=1)
            assert sr.selected_generation(ckpts_rk, 2)[1] == r0_ns
            assert ckpts_rk.training(2)[weighted_key] is True
            with sr.selecting(ckpts_rk):
                assert sr.selected_generation(ckpts_rk, 2)[1] == r0_ns
                assert ckpts_rk.training(2)[weighted_key] is True

    # Case 2 (row 19020): delete rank 0's local copy WITHOUT rebinding; surviving ranks `{1, 2}`
    # recover via rank 1's timestamp (`+777`), which was bound alongside rank 0 at migration time.
    _check_multiproc_local_holder_recovery(mp_pers, mp_local, timestamps, weighted_key)


def _check_multiproc_local_holder_recovery(mp_pers, mp_local, timestamps, weighted_key: str) -> None:
    """Row 19020: deleting rank 0's local copy preserves provenance via surviving bound holders, while an
    unbound replacement generation is still refused."""
    import json
    import shutil
    from types import SimpleNamespace

    from dew.checkpoints import Checkpoints, _step_records as sr

    r0_ns, r1_ns = timestamps[0], timestamps[1]
    shutil.rmtree(mp_local / "process0")
    r1_meta = json.loads((mp_local / "process1" / "2" / "_CHECKPOINT_METADATA").read_text())
    r1_custom = r1_meta["custom_metadata"]

    def fake_from_holder(self, holders, read):
        assert min(holders) == 1
        if jax.process_index() == 1:
            return read()
        if read.__name__ == "held":
            return {"custom": r1_custom, "commit": r1_ns}
        return r1_ns

    for rank in (0, 1, 2):
        rec = SimpleNamespace(step=2, holders=frozenset({1, 2}), lost=(rank == 0))
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(sr, "pool_size", lambda: 3)
            mp.setattr(jax, "process_index", lambda r=rank: r)
            mp.setattr(Checkpoints, "_local_latest", lambda self, pinned=None: 2)
            mp.setattr(Checkpoints, "_recovering", lambda self, s, _r=rec: _r if s == 2 else None)
            mp.setattr(Checkpoints, "_from_holder", fake_from_holder)
            mp.setattr(Checkpoints, "_step_metadata",
                       lambda self, s, local=False: SimpleNamespace(custom_metadata=r1_custom))
            mp.setattr(sr, "agreed", lambda _what, fn: fn())
            mp.setattr(sr, "agreed_same", lambda _what, fn: fn())
            mp.setattr(sr, "from_every_process", lambda val: [None, None, None])
            ck = Checkpoints(str(mp_pers), local_directory=str(mp_local), local_every=1)
            assert sr.selected_generation(ck, 2)[1] == r1_ns
            assert ck.training(2)[weighted_key] is True
            with sr.selecting(ck):
                assert sr.selected_generation(ck, 2)[1] == r1_ns
                assert ck.training(2)[weighted_key] is True

    # Case 3: an unbound replacement local generation (`+55555`) is still refused.
    fresh_ns = r0_ns + 55555
    fresh_meta = mp_local / "process1" / "2" / "_CHECKPOINT_METADATA"
    meta_obj = json.loads(fresh_meta.read_text())
    meta_obj["commit_timestamp_nsecs"] = fresh_ns
    fresh_meta.write_text(json.dumps(meta_obj))
    rec_fresh = SimpleNamespace(step=2, holders=frozenset({1, 2}), lost=False)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sr, "pool_size", lambda: 3)
        mp.setattr(jax, "process_index", lambda: 1)
        mp.setattr(Checkpoints, "_local_latest", lambda self, pinned=None: 2)
        mp.setattr(Checkpoints, "_recovering", lambda self, s: rec_fresh if s == 2 else None)
        mp.setattr(Checkpoints, "_from_holder",
                   lambda self, holders, read: read() if jax.process_index() == 1 else fresh_ns)
        mp.setattr(Checkpoints, "_step_metadata",
                   lambda self, s, local=False: SimpleNamespace(custom_metadata=r1_custom))
        mp.setattr(sr, "agreed", lambda _what, fn: fn())
        mp.setattr(sr, "agreed_same", lambda _what, fn: fn())
        mp.setattr(sr, "from_every_process", lambda val: [None, fresh_ns, timestamps[2]])
        ck_fresh = Checkpoints(str(mp_pers), local_directory=str(mp_local), local_every=1)
        assert sr.selected_generation(ck_fresh, 2)[1] == fresh_ns
        assert sr.bound_adaptation_weighted(
            str(mp_pers), 2, sr.adaptation_generation_id(r1_custom, fresh_ns)) is None
        assert weighted_key not in ck_fresh.training(2)


def _qwix(pattern: str, calibration: str = "absmax", bwd_qtype: str | None = None, **options
          ) -> CausalTransformer:
    """The test decoder built with `options`, its products at modules `pattern` selects trained in int8
    (Qwix's quantization) under the weight `calibration`, their backward quantized to `bwd_qtype`."""
    from dew.quantization import Quantization

    return Quantization(patterns=(pattern,), calibration=calibration, bwd_qtype=bwd_qtype).apply(
        decoder(**options))


ROUNDED = {
    "checkpoint-lm_head": (lambda: _checkpoint("lm_head", tie_embeddings=False), ("up",), True),
    "checkpoint-head_dense": (lambda: _checkpoint("head_dense", head_transform="gelu"), ("up",), True),
    "checkpoint-trunk": (lambda: _checkpoint("layers_0/self_attn/q_proj", tie_embeddings=False), (), False),
    "checkpoint-up-up": (lambda: _checkpoint("continuum/up"), ("up",), False),
    "checkpoint-up-down": (lambda: _checkpoint("continuum/up"), ("down",), False),
    "checkpoint-up-both": (lambda: _checkpoint("continuum/up"), (), False),
    "checkpoint-down-both": (lambda: _checkpoint("continuum/down"), (), False),
    "qwix-everything": (lambda: _qwix(".*", head_transform="gelu"), (), False),
    "qwix-lm_head": (lambda: _qwix("lm_head", tie_embeddings=False), ("up",), False),
    "qwix-tied": (lambda: _qwix("^$"), ("up",), False),
    "qwix-lookup": (lambda: _qwix("embed_tokens"), ("up",), False),
    "qwix-up-up": (lambda: _qwix("continuum/up"), ("up",), False),
    "qwix-down-up": (lambda: _qwix("continuum/down"), ("up",), False),
    "qwix-down-down": (lambda: _qwix("continuum/down"), ("down",), False),
    "qwix-clipped": (lambda: _qwix("continuum/up", "absmax,0.8"), ("up",), False),
    "qwix-rms": (lambda: _qwix("continuum/up", "rms,3"), ("up",), True),
    "qwix-backward": (lambda: _qwix("continuum/up", bwd_qtype="int8"), ("up",), True),

}
"""Models whose head or level rounds a product, the parts a damped step steps through them, and whether
it is refused (`test_a_damped_step_bounds_what_rounds_where_it_steps`)."""
