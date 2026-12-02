"""Test-time training over the task loss: a continuum level stepped in context (Nested Learning,
arXiv 2512.24695, section 7.1, equation 71; `dew.objectives.lm.adaptation`, `dew.nn.continuum`).

Each claim is held to a literal reading of equation 71, a Python loop over each document's windows
that steps the level by `rate` times its window's summed weighted gradient, written here apart from
the scan, on par with it by check 1 against its own float64 run."""

import functools
import math
from pathlib import Path

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Replaying, dataset
from flax import linen as nn
from map_judge import drawing, judged_in_its_body
from model_support import attending
from reference_error import as_given, assert_as_exact, over_windows, widened, windows, with_gradients

from dew.batch import TEXT_KEY
from dew.nn.activations import _SLOPES, HIDDEN_ACT
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.continuum import ContinuumLevel
from dew.nn.ngpt import NGPT
from dew.objectives.lm import LMObjective, Samples
from dew.objectives.lm.adaptation import CARRIED, ChunkAdaptation, adapted_scores
from dew.parity import MOST_SEEDS, GateFailure, Inconclusive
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

SELECTED_SEEDS = 8
"""Check 1's declared seeds for a level whose `up` alone steps, sized paired by `seeds_for` on armada."""

GRADIENT_SEEDS = {("documents", 0.1, 0.5): 16, ("packed", 0.1, 0.5): 256, ("padded", 0.1, 0.5): 32,
                  ("documents", 0.5, 0.25): 16, ("packed", 0.5, 0.25): 32, ("padded", 0.5, 0.25): 16}
"""Check 1's declared seeds for the outer gradient through the windows' steps over each layout and
rate, sized paired by `seeds_for` on armada."""

LEVEL_SEEDS = 128
"""Check 1's declared seeds for the gradient through the level against its formula, sized paired by
`seeds_for` on armada."""

OBJECTIVE_SEEDS = 8
"""Check 1's declared seeds for a level that never steps against the plain objective (`seeds_for`)."""


def decoder(continuum: ContinuumLevel | None = LEVEL, **options) -> CausalTransformer:
    """A test-size decoder in float32, its continuum level on its final states."""
    return CausalTransformer(vocab_size=VOCAB, emb_features=FEATURES, num_layers=1, num_heads=2, head_dim=4,
                             mlp_features=16, max_seq_len=32, continuum=continuum,
                             **options)


MODEL = decoder()


CORNER_WINDOWS = {2: 8, 3: 8}
"""The draws a seed pools (`windows`) where the inner step diverges, 0.5 N(0, 1) weights stepped by a
half, by window. Over 8 seeds of 64 rows its median row's rate times curvature is 4 to 8 at a window of
three, past gradient descent's 2 (the configurations below it peak at 1.64), and a row's rounding grows
by up to 10^4 over its windows, so one draw's error is too heavy-tailed for its paired ratio to narrow
within 512 seeds: each seed pools this many independent draws. The corner's one-token window (growth
to 10^13 over eleven steps) and its outer gradient do not narrow by pooling (at 128 draws a seed the
documents gradient's interval still spans [0.45, 1.95] around a ratio below 1): their error is the
amplified rows'. Over packed and padded rows check 1 decides them unweighted by their typical draw (the
pooled ratio ruled by the few draws both arms amplify alike); over one document a row, whose draws' log
ratios spread 0.61 (the forward) and 0.85 (the gradient's continuum kernel) past the 0.4 that rule reads,
each element's error is weighed by the loop's own rounding there (`assert_as_exact`'s `conditioning`,
`CORNER_SEEDS`; row 4813)."""


CORNER_SEEDS = {("forward", "documents"): 256, ("gradient", "documents"): 32,
                ("forward", "packed"): 256, ("forward", "padded"): 256, ("gradient", "padded"): 32}
"""Check 1's declared seeds for the corner's weighed check (`conditioning`), where its unweighted check leaves
it undecided at MOST_SEEDS: one document a row (row 4813), and from JAX 0.12.1 packed rows' forward and
padded rows' forward and gradient too, whose unweighted check had passed over its 2560 seeds (armada
2026-11-22, their typical draws' ratios 1.01 to 1.05 over the first 512) and left them Inconclusive there
(train 1533: XLA:CPU's arithmetic and JAX's normal draws moved), a layout's counts its documents': the
one-token window's forward, one draw a seed, sized paired by `seeds_for` with `conditioning`, its heavy
elements judged apart, on armada (job 20261103023911-6644f0e9), and the outer gradient through windows of
three, `CORNER_WINDOWS` draws a seed (job 20261102191535-92e11e67). Each corner site's unweighted check,
whose sizing never resolves, declares MOST_SEEDS, the cap, and spends it with its REDRAW stage before the
weighed check decides, where it has one. CI runs each check's draws as map tasks of its own
(`check1_shards`), sized at about 120 s each by what they took on armada (jobs 20261103070212-f64ea8ad and
20261103073640-ff8aecf0), a site a layout (`forward_corner`, `gradient_corner`): the forward's unweighted
check about 7 s and a draw 0.012 s, its weighed 25 s and a draw 0.3 s; the gradient's unweighted 16 s and a
draw 0.06 s, its weighed 70 s and a draw 1 s."""


def corner(rate: float, scale: float, window: int, damped: bool = False) -> bool:
    """Whether a site's inner step diverges (`CORNER_WINDOWS`): an undamped step of a half over weights
    drawn at a half, in a window shorter than the row. A damped step does not (`ChunkAdaptation.damped`)."""
    return (rate, scale) == (0.5, 0.5) and window < LENGTH and not damped


def pooled(dew, reference, drawn, rate: float, scale: float, window: int, damped: bool = False):
    """The site's arms, jitted, its draw and its truth: Dew's, the literal loop's (`reference(truth=False)`)
    and the loop's float64 truth, which keeps the derivative a saturated target's log-softmax cancels
    (`reference(truth=True)`, `equation_71`'s `truth`); one draw a seed, or where its step diverges (`corner`)
    its window's `CORNER_WINDOWS` independent draws a seed, each arm run window by window
    (`over_windows`)."""
    arms = jax.jit(dew), jax.jit(reference(truth=False)), jax.jit(reference(truth=True))
    if not corner(rate, scale, window, damped):
        return arms[0], arms[1], drawn, arms[2]
    dew, literal, truth = (over_windows(arm) for arm in arms)
    return dew, literal, windows(drawn, CORNER_WINDOWS[window]), truth


def site(dew, reference, drawn, rate: float, scale: float, window: int, label: str, seeds: int, *,
         damped: bool = False, conditioning: int | None = None) -> None:
    """Check 1 of Dew's arm against the literal loop's at a site, both held to the loop's float64 truth
    (`pooled`), and where it stays undecided each element's error weighed by the loop's own rounding there
    over `conditioning` seeds (`assert_as_exact`'s)."""
    dew, literal, drawn, truth = pooled(dew, reference, drawn, rate, scale, window, damped)
    assert_as_exact(dew, literal, drawn, label, seeds=seeds, truth_fn=truth, conditioning=conditioning)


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


def forward_corner(kind: str) -> None:
    """At the corner over `kind`'s layout, 0.5 N(0, 1) weights stepped by a half every token, where gradient
    descent diverges and a row's rounding grows by 10^13 over eleven steps (`CORNER_WINDOWS`), each target's
    loss is on par with the literal loop's (check 1), unweighted, and where that check stays undecided (a
    layout `CORNER_SEEDS` names), each element's error weighed by the loop's own rounding there
    (`conditioning`, ledger 1714). A test a layout, as `gradient_corner`'s: a map task sets up its own
    layout's programs alone, and records only that layout's units."""
    fields = {name: jnp.asarray(value) for name, value in fields_of(kind).items()}
    adaptation = ChunkAdaptation(window=1, rate=0.5)

    def dew(variables, hidden, targets, weights):
        return adapted_scores(MODEL, variables, hidden, targets, weights, fields, adaptation,
                              predict=False, logits=False).losses

    def reference(truth):
        return jax.jit(lambda variables, hidden, targets, weights: equation_71(
            MODEL, variables, hidden, targets, weights, fields, adaptation, truth=truth))

    assert_as_exact(jax.jit(dew), reference(truth=False), draw,
                    f"the one-token window at the corner over {kind}", seeds=MOST_SEEDS,
                    truth_fn=reference(truth=True), conditioning=CORNER_SEEDS.get(("forward", kind)))


@attending("xla")
@pytest.mark.check1_shards(seeds=512, per_task=2048, conditioning=256, conditioning_per_task=256)
def test_the_one_token_window_where_the_inner_step_diverges_is_on_par_weighed_over_documents():
    """`forward_corner` over one document a row."""
    forward_corner("documents")


@attending("xla")
@pytest.mark.check1_shards(seeds=512, per_task=2048, conditioning=256, conditioning_per_task=256)
def test_the_one_token_window_where_the_inner_step_diverges_is_on_par_over_packed_rows():
    """`forward_corner` over rows packed with documents."""
    forward_corner("packed")


@attending("xla")
@pytest.mark.check1_shards(seeds=512, per_task=2048, conditioning=256, conditioning_per_task=256)
def test_the_one_token_window_where_the_inner_step_diverges_is_on_par_over_padded_rows():
    """`forward_corner` over packed rows padded inside documents and after them."""
    forward_corner("padded")


def gradient_corner(kind: str) -> None:
    """The outer loss's gradient through the windows' steps at the corner over `kind`'s layout, 0.5 N(0, 1)
    weights stepped by a half every three tokens (`CORNER_WINDOWS`), on par with the literal loop's (check
    1), unweighted, and where that check stays undecided (a layout `CORNER_SEEDS` names), each element's
    error weighed by the loop's own rounding there (`conditioning`, ledger 1714), `CORNER_WINDOWS` draws a
    seed. A test a layout: its weighed check's tapped program compiles in about 70 s a layout, so
    CI's map tasks of one layout each hold about 120 s (`check1_shards`)."""
    fields = {name: jnp.asarray(value) for name, value in fields_of(kind).items()}
    adaptation = ChunkAdaptation(window=3, rate=0.5)

    def gradient_draw(seed):
        variables, hidden, targets, weights = draw(seed)
        return variables, hidden, targets, weights, np.float32(1.0)

    def reference(truth):
        return differentiated(weighted_loss(fields, adaptation, truth=truth))

    site(differentiated(weighted_loss(fields, adaptation)), reference, gradient_draw, 0.5, 0.5, 3,
         f"the outer gradient at the corner over {kind}", MOST_SEEDS,
         conditioning=CORNER_SEEDS.get(("gradient", kind)))


@attending("xla")
@pytest.mark.check1_shards(seeds=512, per_task=768, conditioning=32, conditioning_per_task=20)
def test_the_outer_gradient_where_the_inner_step_diverges_is_on_par_weighed_over_documents():
    """`gradient_corner` over one document a row."""
    gradient_corner("documents")


@attending("xla")
@pytest.mark.check1_shards(seeds=512, per_task=768)
def test_the_outer_gradient_where_the_inner_step_diverges_is_on_par_over_packed_rows():
    """`gradient_corner` over rows packed with documents."""
    gradient_corner("packed")


@attending("xla")
@pytest.mark.check1_shards(seeds=512, per_task=768, conditioning=32, conditioning_per_task=20)
def test_the_outer_gradient_where_the_inner_step_diverges_is_on_par_over_padded_rows():
    """`gradient_corner` over packed rows padded inside documents and after them."""
    gradient_corner("padded")


def corner_failure(dew, label: str) -> GateFailure | None:
    """The failure the one-token corner's public flow decides for `dew` against the literal loop: its own
    budgets, MOST_SEEDS unweighted and its weighed seeds (`CORNER_SEEDS`, `conditioning`), structured
    findings, never Inconclusive; None in a map task of a site CI shards (`check1_shards`), whose judge
    decides it."""
    adaptation = ChunkAdaptation(window=1, rate=0.5)

    def reference(truth):
        return jax.jit(lambda variables, hidden, targets, weights: equation_71(
            MODEL, variables, hidden, targets, weights, {}, adaptation, truth=truth))

    def judged():
        assert_as_exact(dew, reference(truth=False), draw, label, seeds=MOST_SEEDS,
                        truth_fn=reference(truth=True), conditioning=CORNER_SEEDS["forward", "documents"])

    if drawing():
        # A map task records its draws, judging nothing; its judge runs this body, which pools them and
        # decides the failure it expects (`judged_in_its_body`).
        judged_in_its_body(label)
        judged()
        return None
    with pytest.raises(GateFailure) as raised:
        judged()
    assert not isinstance(raised.value, Inconclusive) and raised.value.findings
    return raised.value


@attending("xla")
def test_the_weighed_corner_holds_no_rate_a_thousandth_off():
    """The weighed corner has teeth: Dew's one-token window stepped at a rate 2^-10 past the loop's fails the
    corner's public flow (`corner_failure`) decided."""
    off = ChunkAdaptation(window=1, rate=0.5 * (1 + 2 ** -10))

    def dew(variables, hidden, targets, weights):
        return adapted_scores(MODEL, variables, hidden, targets, weights, {}, off, predict=False,
                              logits=False).losses

    corner_failure(jax.jit(dew), "a rate off at the corner")


@attending("xla")
@pytest.mark.check1_shards(seeds=512, per_task=2048, conditioning=256, conditioning_per_task=256)
def test_the_weighed_corner_fails_an_error_past_parity():
    """An arm whose every error is 1.6 times the literal loop's, the loop's own result moved 0.6 of its error
    further from float64, fails the corner's public flow decided (`corner_failure`): past PARITY, never
    held on par. CI draws it as the corner's own site is drawn, its weighed seeds in map tasks of their own
    (`check1_shards`), where its 120 s in one task passed the group target (row 3828)."""
    adaptation = ChunkAdaptation(window=1, rate=0.5)
    loop, exact = (jax.jit(lambda *arguments, truth=truth: equation_71(MODEL, *arguments, {}, adaptation,
                                                                          truth=truth))
                   for truth in (False, True))

    def dew(variables, hidden, targets, weights):
        run = np.asarray(loop(variables, hidden, targets, weights), np.float64)
        with jax.enable_x64(new_val=True):
            truth = np.asarray(exact(*widened((variables, hidden, targets, weights))))
        return (run + 0.6 * (run - truth)).astype(np.float32)

    corner_failure(as_given(dew), "an error 1.6 times the loop's at the corner")


@attending("xla")
@pytest.mark.parametrize("kind", LAYOUTS)
@pytest.mark.check1_shards(seeds=128, per_task=128)
def test_the_scan_steps_the_level_as_equation_71_where_the_inner_step_diverges(kind):
    """Each target's loss is equation 71's (`scan_as_equation_71`) at the corner, a window of three at a
    rate of a half over weights drawn at a half, where the inner step diverges (`CORNER_WINDOWS`), its 128
    seeds drawn by CI's map tasks (`check1_shards`)."""
    scan_as_equation_71(kind, 3, 0.5, 0.5)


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

    site(dew, reference, lambda seed: draw(seed, scale=scale), rate, scale, window,
         f"equation 71 over {kind} at a window of {window}, rate {rate}, scale {scale}",
         ADAPTATION_SEEDS[window, rate, scale])


CHAIN = (ContinuumLevel(hidden=4), ContinuumLevel(hidden=6, activation="gelu_pytorch_tanh"))
"""A two-level chain (`dew.nn.continuum.continuum_chain`), its levels of different widths and activations,
so a level read in another's place shows."""

CHAINED = decoder(continuum=CHAIN)

CHAIN_SEEDS = {(1, 3): 8, (3, 6): 8, (6, 2): 8}
"""Check 1's declared seeds for a chain's sites, by its levels' windows."""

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
@pytest.mark.parametrize("windows", sorted(CHAIN_SEEDS), ids=lambda windows: "-".join(map(str, windows)))
def test_a_chain_steps_each_level_as_equation_71_at_its_own_window(kind, windows):
    """A chain's levels each step at their own window and rate (`ChunkAdaptation`'s per-level window and
    rate, Nested Learning's multi-frequency memory, section 7.1), each target's loss on par with the
    literal loop of every level (`chain_loop`, check 1): a faster level before a slower one, a slower
    before a faster (6, 2), and a one-token level; over one document a row, packed rows and padded rows."""
    fields = {name: jnp.asarray(value) for name, value in fields_of(kind).items()}
    adaptation = ChunkAdaptation(window=windows, rate=(0.1, 0.05))

    def dew(variables, hidden, targets, weights):
        return adapted_scores(CHAINED, variables, hidden, targets, weights, fields, adaptation,
                              predict=False, logits=False).losses

    def reference(truth):
        return lambda variables, hidden, targets, weights: chain_loop(
            CHAINED, variables, hidden, targets, weights, fields, adaptation, truth=truth)

    def chained_draw(seed: int):
        _, hidden, targets, weights = draw(seed)
        return drawn_variables(seed, CHAINED, scale=0.25), hidden, targets, weights

    site(dew, reference, chained_draw, 0.1, 0.25, min(windows),
         f"a chain at windows {windows} over {kind}", CHAIN_SEEDS[windows])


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

    site(dew, reference, chained_draw, 5.0, 0.5, 3, f"a damped chain over {kind}", DAMPED_CHAIN_SEEDS,
         damped=True)


@attending("xla")
@pytest.mark.parametrize("index", [0, 1])
def test_a_chain_levels_damped_rate_holds_below_one_over_its_curvature(index):
    """A damped chain level's rate times the largest curvature of its window's loss in its kernels,
    through every level after it and the head, is at most 1 (`_step_rate`), at its window's start and at
    the level its step reaches, and the plain step at its rate overshoots: the first level's bound reads
    the second's Jacobian and second derivative, the last's the head's alone."""
    from dew.objectives.lm.adaptation import _gathered, _slot_terms, _step_rate

    _, hidden, targets, weights = draw(0, scale=0.5)
    variables = drawn_variables(0, CHAINED, scale=0.5)
    start = CHAINED.in_context_level(variables)
    names = sorted(start)
    rate, parts = 50.0, ("down", "up")
    states, picked, weighed = hidden[:1, 0:3], targets[:1, 0:3], weights[:1, 0:3]

    def loss(kernels, states, weighed, variables):
        level = start[names[index]]
        stepped = {**start, names[index]: {**level, **{part: {**level[part], "kernel": kernel}
                                                      for part, kernel in kernels.items()}}}
        held = CHAINED.with_in_context_level(variables, stepped)
        logits = CHAINED.apply(variables, CHAINED.apply(held, states, method="continuum_states"),
                               method="head_logits")[0]
        chosen = jnp.take_along_axis(jax.nn.log_softmax(logits), picked[0, :, None], axis=-1)[:, 0]
        return -jnp.sum(weighed[0] * chosen)

    passed, read = states, []
    for at in range(len(names)):
        read.append(CHAINED.apply(variables, passed, parts, at, at > 0, method="level_terms"))
        passed = CHAINED.apply(variables, passed, at, method="continuum_states")
    head = CHAINED.apply(variables, passed, method="head_bounds")
    gathered = _gathered(jnp.ones(states.shape[:2], bool), _slot_terms(read, head.spread, weighed)[index])
    kernels = {part: start[names[index]][part]["kernel"] for part in parts}
    gradient = jax.grad(loss)(kernels, states, weighed, variables)
    damped = float(_step_rate(rate, parts, head, read[index], gathered,
                              {part: {"kernel": gradient[part][None]} for part in parts})[0])
    reached = {part: kernels[part] - damped * gradient[part] for part in parts}

    largest = [largest_curvature(loss, at, (states, weighed, variables)) for at in (kernels, reached)]
    assert all(damped * value <= 1 for value in largest), (index, damped, largest)
    assert rate * largest[0] > 2 and damped * largest[0] >= MOVES, (index, damped * largest[0])


@attending("xla")
def test_a_damped_chain_refuses_a_level_after_whose_curvature_no_number_bounds():
    """A damped chain bounds a level's loss's curvature through the levels after it, so a level after the
    first under ReLU, whose second derivative is a point mass, is refused (ValueError)."""
    chain = decoder(continuum=(ContinuumLevel(hidden=4), ContinuumLevel(hidden=4, activation="relu")))
    objective = LMObjective(chain, LENGTH, adaptation=ChunkAdaptation(window=(2, 4), select=("up",),
                                                                      damped=True))
    tokens = np.random.default_rng(0).integers(0, VOCAB, (2, LENGTH + 1)).astype(np.int32)
    with pytest.raises(ValueError):
        objective.token_scores(objective.init(jax.random.key(0)), tokens)


@attending("xla")
@pytest.mark.parametrize("adaptation", [ChunkAdaptation(window=3, rate=0.5, select=("up",)),
                                        ChunkAdaptation(window=3, rate=5.0, damped=True)],
                         ids=["selected", "damped"])
def test_a_chain_of_one_level_steps_as_the_level_alone(adaptation):
    """A chain of one level (`continuum=(level,)`, its level in `continuum_0`) scores each target as the
    same level held alone does, bit for bit: its steps selected or damped alike."""
    chained = decoder(continuum=(LEVEL,))
    variables = drawn_variables(0, chained)
    params = {name: value for name, value in variables["params"].items() if name != "continuum_0"}
    alone = {**variables, "params": {**params, "continuum": variables["params"]["continuum_0"]["continuum"]}}
    tokens = np.random.default_rng(0).integers(0, VOCAB, (2, LENGTH + 1)).astype(np.int32)
    scored = [LMObjective(model, LENGTH, adaptation=adaptation).token_scores(held, tokens).losses
              for model, held in ((chained, variables), (MODEL, alone))]
    np.testing.assert_array_equal(np.asarray(scored[0]), np.asarray(scored[1]))


@attending("xla")
def test_a_damped_step_carries_its_terms_in_its_states_precision():
    """A damped step carries its window's terms as its states hold them: a float64 model's in float64,
    and a float32 model's in float32 though x64 is on, its losses finite in each."""
    fields = {name: jnp.asarray(value) for name, value in fields_of("packed").items()}
    adaptation = ChunkAdaptation(window=3, rate=5.0, damped=True)
    with jax.enable_x64(new_val=True):
        for model, dtype in ((MODEL.clone(dtype=jnp.float64), jnp.float64), (MODEL, jnp.float32)):
            drawn = draw(0, scale=0.5)
            variables, hidden, targets, weights = widened(drawn) if dtype == jnp.float64 else drawn
            losses = adapted_scores(model, variables, hidden, targets, weights, fields, adaptation,
                                    predict=False, logits=False).losses
            assert losses.dtype == dtype and np.all(np.isfinite(np.asarray(losses))), dtype


@attending("xla")
def test_a_damped_step_through_a_relu_head_transform_is_refused():
    """A damped step bounds the head's curvature through its transform's activation, and a ReLU's second
    derivative is a point mass, so a damped step under a ReLU head transform is refused (ValueError)."""
    objective = LMObjective(decoder(head_transform="relu"), LENGTH,
                            adaptation=ChunkAdaptation(select=("up",), damped=True))
    tokens = np.random.default_rng(0).integers(0, VOCAB, (2, LENGTH + 1)).astype(np.int32)
    with pytest.raises(ValueError):
        objective.token_scores(objective.init(jax.random.key(0)), tokens)


@attending("xla")
def test_a_chains_levels_count_as_head_work():
    """A chain's levels (`continuum_0`, `continuum_1`) count as head work in a decoder's matrix usage, as
    one level's `continuum` does: read on every head read, its own and each prediction depth's."""
    from dew.nn.backbones.decoder_counts import matrix_usage, prediction_matrix_usage

    lengths = np.asarray([LENGTH, LENGTH])
    for scope in ("continuum", "continuum_0", "continuum_1"):
        path = ("params", scope, "continuum", "up", "kernel")
        assert np.all(matrix_usage(CHAINED, path, lengths, logits=True) == lengths), scope
        assert not np.any(matrix_usage(CHAINED, path, lengths, logits=False)), scope
        assert prediction_matrix_usage(CHAINED, path, lengths, [(lengths, lengths)]).size, scope


@attending("xla")
def test_a_chain_starts_as_the_plain_head_and_steps_nothing_at_rate_zero():
    """A chain's levels start as the identity, so its logits are the model's without them, and a chain
    stepped at rate zero scores the targets as the level-free model does, bit for bit."""
    variables = CHAINED.init(jax.random.key(0), jnp.zeros((1, LENGTH), jnp.int32))
    plain = decoder(continuum=None)
    tokens = np.random.default_rng(0).integers(0, VOCAB, (2, LENGTH)).astype(np.int32)
    trunk = {**variables, "params": {name: value for name, value in variables["params"].items()
                                      if not name.startswith("continuum_")}}
    np.testing.assert_array_equal(np.asarray(CHAINED.apply(variables, tokens)),
                                  np.asarray(plain.apply(trunk, tokens)))
    stepped = LMObjective(CHAINED, LENGTH, adaptation=ChunkAdaptation(window=(2, 4), rate=0.0))
    still = LMObjective(CHAINED, LENGTH)
    rows = np.random.default_rng(1).integers(0, VOCAB, (2, LENGTH + 1)).astype(np.int32)
    np.testing.assert_array_equal(np.asarray(stepped.token_scores(variables, rows).losses),
                                  np.asarray(still.token_scores(variables, rows).losses))


@attending("xla")
def test_a_chain_names_one_window_and_rate_a_level_its_windows_nested():
    """A chain's windows, ordered, each divide the next (a slower level steps on a faster one's
    boundary), and one window or rate a level, or one for all: else refused (ValueError)."""
    with pytest.raises(ValueError):
        ChunkAdaptation(window=(2, 3))
    tokens = np.random.default_rng(0).integers(0, VOCAB, (2, LENGTH + 1)).astype(np.int32)
    for adaptation in (ChunkAdaptation(window=(2, 4, 8)), ChunkAdaptation(window=2, rate=(0.1, 0.1, 0.1))):
        objective = LMObjective(CHAINED, LENGTH, adaptation=adaptation)
        with pytest.raises(ValueError):
            objective.token_scores(objective.init(jax.random.key(0)), tokens)


CARRY_SEEDS = 8
"""Check 1's declared seeds for a carried level's windows and its rows' mean step, each a draw."""


def carried_draw(seed: int):
    """A draw (`draw`) whose variables carry a level moved by 0.1 N(0, 1) (`CARRIED`)."""
    variables, hidden, targets, weights = draw(seed)
    rng = np.random.default_rng(seed + 1_000)
    carried = jax.tree.map(lambda leaf: (0.1 * rng.standard_normal(leaf.shape)).astype(np.float32),
                           variables["params"]["continuum"])
    return {**variables, CARRIED: carried}, hidden, targets, weights


@attending("xla")
@pytest.mark.parametrize("kind", LAYOUTS)
def test_a_carried_level_steps_through_a_rows_documents_as_equation_71_reads_them(kind):
    """A level the run carries (`carry="run"`) starts at the trained level plus what is carried, and
    each row's documents step it in turn, a packed row's second document reading the level its first
    left: each loss on par with the literal loop's (check 1), over every layout, at a window of three
    and a rate of a tenth."""
    fields = {name: jnp.asarray(value) for name, value in fields_of(kind).items()}
    adaptation = ChunkAdaptation(window=3, rate=0.1, carry="run")

    def dew(variables, hidden, targets, weights):
        return adapted_scores(MODEL, variables, hidden, targets, weights, fields, adaptation,
                              predict=False, logits=False).losses

    def reference(truth):
        return lambda variables, hidden, targets, weights: equation_71(
            MODEL, variables, hidden, targets, weights, fields, adaptation, truth=truth)

    site(dew, reference, carried_draw, 0.1, 0.5, 3, f"a carried level over {kind}", CARRY_SEEDS)


@attending("xla")
@pytest.mark.parametrize("kind", LAYOUTS)
def test_an_update_carries_its_rows_mean_step_of_the_level(kind):
    """What an update carries on (`_carried_update`) is what was carried plus the mean, over the rows
    whose targets weigh anything, of how far each row's windows moved the level, its last window's step
    applied: on par with the literal loop's rows' final levels (check 1), over every layout."""
    from dew.objectives.lm.adaptation import _carried_update

    fields = {name: jnp.asarray(value) for name, value in fields_of(kind).items()}
    adaptation = ChunkAdaptation(window=3, rate=0.1, carry="run")

    def dew(variables, hidden, targets, weights):
        moved = adapted_scores(MODEL, variables, hidden, targets, weights, fields, adaptation,
                               predict=False, logits=False).moved
        return _carried_update(variables[CARRIED], moved)

    def reference(truth):
        def carried(variables, hidden, targets, weights):
            _, finals = equation_71(MODEL, variables, hidden, targets, weights, fields, adaptation,
                                    truth=truth, finals=True)
            start = jax.tree.map(jnp.add, variables["params"]["continuum"], variables[CARRIED])
            counted = jnp.sum(weights, axis=1) > 0
            return jax.tree.map(lambda held, final, began: held + jnp.sum(jnp.where(
                counted.reshape(-1, *[1] * (began.ndim)), final - began, 0), axis=0) / jnp.sum(counted),
                variables[CARRIED], finals, start)
        return carried

    site(dew, reference, carried_draw, 0.1, 0.5, 3, f"a carried level's update over {kind}", CARRY_SEEDS)


@attending("xla")
@pytest.mark.parametrize("frozen", ["level", "down"])
def test_a_run_carries_a_level_whose_leaves_are_frozen(frozen):
    """A run that carries its level starts with nothing carried in the level's whole tree, its frozen
    leaves among it (`thaw`), and scores through it: the whole level frozen, or its `down` alone, the
    variables keeping their split."""
    from dew.batch import FROZEN

    objective = LMObjective(MODEL, LENGTH, adaptation=ChunkAdaptation(window=3, rate=0.1, carry="run"))
    tree = MODEL.init(jax.random.key(0), jnp.zeros((1, LENGTH), jnp.int32))
    level = dict(tree["params"]["continuum"])
    if frozen == "level":
        params = {name: value for name, value in tree["params"].items() if name != "continuum"}
        cold = {"continuum": level}
    else:
        cold = {"continuum": {"down": level.pop("down")}}
        params = {**tree["params"], "continuum": level}
    split = {**tree, "params": params, FROZEN: cold}
    completed = objective.complete_variables(jax.random.key(0), split)
    assert jax.tree.structure(completed[CARRIED]) == jax.tree.structure(tree["params"]["continuum"])
    assert all(not np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(completed[CARRIED]))
    assert completed[FROZEN] == split[FROZEN]
    tokens = np.random.default_rng(0).integers(0, VOCAB, (2, LENGTH + 1)).astype(np.int32)
    assert np.all(np.isfinite(np.asarray(objective.token_scores(completed, tokens).losses)))


def _replayed():
    """The batch for each step of a run, its position the stream's checkpointed state."""
    return Replaying(lambda position: {TEXT_KEY: np.random.default_rng(position).integers(
        0, VOCAB, (8, LENGTH + 1)).astype(np.int32)})


def _checkpointed(objective, directory):
    """A trainer of `objective` checkpointing under `directory`."""
    return Trainer(objective, optax.adam(3e-3), key=jax.random.key(0),
                   checkpoints=Checkpoints(str(directory)))


@attending("xla")
def test_a_run_that_carries_its_level_resumes_what_it_carried_bit_for_bit(tmp_path):
    """A run that carries its level (`carry="run"`) starts with nothing carried, carries its rows' steps
    from its first update, and a run resumed from its checkpoint ends where the uninterrupted one does,
    bit for bit, what it carried among its state."""
    objective = LMObjective(MODEL, LENGTH, adaptation=ChunkAdaptation(window=3, rate=0.1, carry="run"))

    def trainer(directory):
        return _checkpointed(objective, directory)

    start = objective.init(jax.random.key(0))
    assert all(not np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(start[CARRIED]))
    whole = trainer(tmp_path / "whole").fit(dataset(_replayed), steps=4, log_every=1, checkpoint_every=2)
    trainer(tmp_path / "halves").fit(dataset(_replayed), steps=2, log_every=1, checkpoint_every=2)
    resumed = trainer(tmp_path / "halves").fit(dataset(_replayed), steps=4, log_every=1, checkpoint_every=2)
    assert any(np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(whole.variables[CARRIED]))
    for ran, again in zip(jax.tree.leaves(whole.variables), jax.tree.leaves(resumed.variables), strict=True):
        np.testing.assert_array_equal(np.asarray(ran), np.asarray(again))


PADDING_SEEDS = 8
"""Check 1's declared seeds for padding marked by document 0 alone or beside an all-true mask,
sized paired by `seeds_for` on armada."""


@attending("xla")
@pytest.mark.parametrize("kind", ["segment_padded", "unmarked_mask"])
def test_padding_steps_alike_however_it_is_marked(kind):
    """Padding marked by document 0 alone, or by document 0 beside a mask that marks every slot,
    is padding as a mask's is (`real_slots`): each loss is equation 71's over the real slots alone,
    on par with the literal loop (check 1)."""
    fields = {name: jnp.asarray(value) for name, value in fields_of(kind).items()}
    adaptation = ChunkAdaptation(window=3, rate=0.5)

    def dew(variables, hidden, targets, weights):
        return adapted_scores(MODEL, variables, hidden, targets, weights, fields, adaptation,
                              predict=False, logits=False).losses

    def reference(truth):
        return lambda variables, hidden, targets, weights: equation_71(
            MODEL, variables, hidden, targets, weights, fields, adaptation, truth=truth)

    site(dew, reference, draw, 0.5, 0.5, 3, f"padding marked as {kind}", PADDING_SEEDS)


@attending("xla")
def test_only_the_selected_parts_step():
    """A selection steps those parts of the level and holds the rest at their trained values: with
    `up` alone stepping, each loss is equation 71's with `down` fixed (check 1)."""
    adaptation = ChunkAdaptation(window=2, rate=0.5, select=("up",))

    def dew(variables, hidden, targets, weights):
        return adapted_scores(MODEL, variables, hidden, targets, weights, {}, adaptation,
                              predict=False, logits=False).losses

    def reference(truth):
        return lambda variables, hidden, targets, weights: equation_71(
            MODEL, variables, hidden, targets, weights, {}, adaptation, truth=truth)

    site(dew, reference, draw, 0.5, 0.5, 2, "up alone stepping", SELECTED_SEEDS)


DAMPED_SEEDS = {(1, 0.5): 8, (3, 0.5): 8, (3, 0.1): 8}
"""Check 1's declared seeds for a damped step at each window and rate, one draw a seed, sized paired by
`seeds_for` on armada, the most any layout took."""


@attending("xla")
@pytest.mark.parametrize("parts", [("up",), ("down",), ("down", "up")], ids=["up", "down", "both"])
@pytest.mark.parametrize("kind", LAYOUTS)
@pytest.mark.parametrize(("window", "rate"), [(1, 0.5), (3, 0.5), (3, 0.1)])
def test_a_damped_step_is_equation_71s_at_its_bounded_rate(kind, window, rate, parts):
    """`up`, `down` or both stepped at rate / (1 + rate L), L the bound on its window's curvature along the
    step (`ChunkAdaptation.damped`): each loss on par with the literal loop's at the same rate (check 1),
    over weights drawn at a half, at a rate of a half, where an undamped step diverges and its sites pool
    draws (`CORNER_WINDOWS`), here one draw a seed, and at a tenth; one token a window and three, over
    every layout."""
    fields = {name: jnp.asarray(value) for name, value in fields_of(kind).items()}
    adaptation = ChunkAdaptation(window=window, rate=rate, select=parts, damped=True)

    def dew(variables, hidden, targets, weights):
        return adapted_scores(MODEL, variables, hidden, targets, weights, fields, adaptation,
                              predict=False, logits=False).losses

    def reference(truth):
        return lambda variables, hidden, targets, weights: equation_71(
            MODEL, variables, hidden, targets, weights, fields, adaptation, truth=truth)

    site(dew, reference, draw, rate, 0.5, window, f"a damped step of {'+'.join(parts)} over {kind} at a "
         f"window of {window}, rate {rate}", DAMPED_SEEDS[window, rate], damped=True)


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


DAMPED_HEADS = {"steep": (MODEL, _steep), "softcap": (decoder(final_logit_softcap=2.0), None),
                "transform": (decoder(head_transform="gelu"), None),
                "quantized": (_checkpoint("continuum/down"), _scaled)}
"""Heads a damped step bounds: the steep tied head (`_steep`), a logit softcap of 2 and a GELU head
transform, each with its variables' transform where it has one; and the level's `down` reading its
input through a checkpoint's FP8 quantizer, its states rounded (`_checkpoint`)."""


MOVES = 1e-6
"""The least fraction of the optimal stable step, 1 / L for L the window loss's largest curvature, a
damped step takes at every head and part (`test_a_damped_rate_holds_below_one_over_its_windows_curvature_
along_its_step`): a requirement, that the step moves the level. Where the bound read the plain step's reach
and a head transform's norm at its epsilon, these draws' steps took 5e-14 to 3e-9 of it with both parts
stepping, and 2e-10 to 7e-9 under the transform (main 62a555f17, armada job 20261102181903-215d5dc6); its
own fixed point and the window's states take 5.5e-6 to 2.2e-2 (fix/t67a-review, job
20261102182705-facdb322)."""


@attending("xla")
@pytest.mark.parametrize("parts", [("up",), ("down",), ("down", "up")], ids=["up", "down", "both"])
@pytest.mark.parametrize("head", sorted(DAMPED_HEADS))
def test_a_damped_rate_holds_below_one_over_its_windows_curvature_along_its_step(head, parts):
    """A damped step's rate times the largest curvature, of either sign, of its window's loss in the
    kernels it steps is at most 1 (`ChunkAdaptation.damped`), at the level's start and at the level its
    step reaches, for each of `up`, `down` and both and for an affine head whose leading direction the
    ones vector is orthogonal to, a logit softcap, a head transform and a level whose `down` reads its
    input quantized, at a rate whose plain step is far past 2 over that curvature: the step never
    overshoots. It moves the level: at least `MOVES` of the optimal stable step at every head. The
    curvature is the loss's float64 Hessian at those float32 kernels."""
    from dew.objectives.lm.adaptation import _gathered, _slot_terms, _step_rate

    model, transform = DAMPED_HEADS[head]
    _, hidden, targets, weights = draw(0, scale=0.5)
    variables = drawn_variables(0, model)
    variables = variables if transform is None else transform(variables)
    window, rate = slice(0, 3), 50.0
    level = variables["params"]["continuum"]
    states, picked, weighed = hidden[:1, window], targets[:1, window], weights[:1, window]

    def loss(kernels, variables, states, weighed):
        level = variables["params"]["continuum"]
        stepped = {**level, **{part: {**level[part], "kernel": kernel} for part, kernel in kernels.items()}}
        held = model.with_in_context_level(variables, stepped)
        logits = model.apply(variables, model.apply(held, states, method="continuum_states"),
                             method="head_logits")[0]
        chosen = jnp.take_along_axis(jax.nn.log_softmax(logits), picked[0, :, None], axis=-1)[:, 0]
        return -jnp.sum(weighed[0] * chosen)

    kernels = {part: level[part]["kernel"] for part in parts}
    gradient = jax.grad(loss)(kernels, variables, states, weighed)
    # The window's terms at the level it steps from, as the scan reads them (`_slot_terms`).
    terms = model.apply(variables, states, parts, method="level_terms")
    head = model.apply(variables, model.apply(variables, states, method="continuum_states"),
                       method="head_bounds")
    (slots,) = _slot_terms([terms], head.spread, weighed)
    gathered = _gathered(jnp.ones(slots.shape[:2], bool), slots)
    damped = float(_step_rate(rate, parts, head, terms, gathered,
                             {part: {"kernel": gradient[part][None]} for part in parts})[0])
    reached = {part: kernels[part] - damped * gradient[part] for part in parts}

    largest = [largest_curvature(loss, at, (variables, states, weighed)) for at in (kernels, reached)]
    assert all(damped * curvature <= 1 for curvature in largest), (head, parts, damped, largest)
    assert rate * largest[0] > 2
    assert damped * largest[0] >= MOVES, (head, parts, damped * largest[0])


@attending("xla")
def test_a_zero_heads_damped_step_is_finite():
    """A zero head's curvature and slope are zero, and its damped step's losses are finite."""
    variables, hidden, targets, weights = draw(0, scale=0.5)
    zero = {**variables, "params": {**variables["params"],
                                    "embed_tokens": {"embedding": np.zeros((VOCAB, FEATURES), np.float32)}}}
    head = MODEL.apply(zero, hidden, method="head_bounds")
    assert [float(bound) for bound in (head.curvature, head.slope)] == [0.0, 0.0]
    zeroed = adapted_scores(MODEL, zero, hidden, targets, weights, {},
                            ChunkAdaptation(window=3, rate=0.5, select=("up",), damped=True),
                            predict=False, logits=False).losses
    assert np.all(np.isfinite(np.asarray(zeroed)))


def test_a_damped_step_steps_its_parts_kernels_alone_an_adapters_factors_held():
    """A damped step steps its selected parts' kernels and nothing beside them (both `down` and `up`
    where it selects none): an adapter's factors on them (LoRA's `lora_A` and `lora_B`) hold, which its
    bound takes as the level's; an undamped selection of `up` steps every leaf of it."""
    from dew.objectives.lm.adaptation import _stepped_mask

    adapter = {"lora_A": np.zeros((2, 1)), "lora_B": np.zeros((1, 2))}
    level = {"down": {"kernel": np.zeros((2, 2)), **adapter}, "up": {"kernel": np.zeros((2, 2)), **adapter}}
    held = {"lora_A": False, "lora_B": False}
    damped = _stepped_mask(level, ChunkAdaptation(select=("up",), damped=True))
    assert damped == {"down": {"kernel": False, **held}, "up": {"kernel": True, **held}}
    both = _stepped_mask(level, ChunkAdaptation(damped=True))
    assert both == {"down": {"kernel": True, **held}, "up": {"kernel": True, **held}}
    plain = _stepped_mask(level, ChunkAdaptation(select=("up",)))
    assert plain == {"down": {"kernel": False, **held},
                     "up": {"kernel": True, "lora_A": True, "lora_B": True}}


def weighted_loss(fields, adaptation: ChunkAdaptation, *, truth: bool | None = None):
    """The rows' weighted losses through the adapted level as a function of a draw: Dew's
    (`adapted_scores`), or the literal loop's where `truth` is given (`equation_71`)."""
    def loss(variables, hidden, targets, weights):
        losses = (adapted_scores(MODEL, variables, hidden, targets, weights, fields, adaptation,
                                 predict=False, logits=False).losses if truth is None else
                  equation_71(MODEL, variables, hidden, targets, weights, fields, adaptation, truth=truth))
        return jnp.sum(weights * losses)
    return loss


def differentiated(fn):
    """`fn` of a draw differentiated in its variables and states under a cotangent (`with_gradients`)."""
    return lambda variables, hidden, targets, weights, cotangent: with_gradients(
        lambda variables, hidden: fn(variables, hidden, targets, weights))(variables, hidden, cotangent)


def largest_curvature(loss, kernels, given: tuple) -> float:
    """The largest |eigenvalue| of `loss(kernels, *given)`'s float64 Hessian in `kernels`, at float32
    `kernels` and `given` widened."""
    with jax.enable_x64(new_val=True):
        point, unflatten = jax.flatten_util.ravel_pytree(widened(kernels))
        wide = widened(given)
        hessian = np.asarray(jax.hessian(lambda vector: loss(unflatten(vector), *wide))(point))
    return float(np.abs(np.linalg.eigvalsh((hessian + hessian.T) / 2)).max())


DAMPED_GRADIENT_SEEDS = {("documents", "up"): 32, ("packed", "up"): 128, ("padded", "up"): 64,
                         ("documents", "both"): 32, ("packed", "both"): 64, ("padded", "both"): 64}
"""Check 1's declared seeds for the outer gradient through damped steps at the corner, of `up` or of both
parts, one draw a seed, sized paired by `seeds_for` on armada."""


@attending("xla")
@pytest.mark.parametrize("kind", LAYOUTS)
@pytest.mark.parametrize(("rate", "scale", "damped"),
                         [(0.1, 0.5, None), (0.5, 0.25, None), (0.5, 0.5, "up"), (0.5, 0.5, "both")],
                         ids=["tenth", "half", "damped-corner", "damped-corner-both"])
def test_training_differentiates_through_every_step(kind, rate, scale, damped):
    """The outer loss's gradient flows through each window's step to the level's start, the head
    and the states: the gradient of the weighted losses, second order through the steps, on par with
    the literal loop's (check 1), over each layout and at rates of a tenth and a half, the half over
    weights where its step is stable (the divergent corner's gradient awaits the gate, `CORNER_WINDOWS`),
    and at the corner itself through damped steps of `up` and of both parts, their rates constants of
    the step, one draw a seed: the contract the undamped corner leaves open (ledger 1714)."""
    fields = {name: jnp.asarray(value) for name, value in fields_of(kind).items()}
    adaptation = (ChunkAdaptation(window=3, rate=rate) if damped is None else
                  ChunkAdaptation(window=3, rate=rate, select=("up",) if damped == "up" else (), damped=True))

    def gradient_draw(seed):
        variables, hidden, targets, weights = draw(seed, scale=scale)
        return variables, hidden, targets, weights, np.float32(1.0)

    dew = weighted_loss(fields, adaptation)

    def reference(truth):
        return differentiated(weighted_loss(fields, adaptation, truth=truth))

    seeds = GRADIENT_SEEDS[kind, rate, scale] if damped is None else DAMPED_GRADIENT_SEEDS[kind, damped]
    label = {None: "", "up": "damped ", "both": "jointly damped "}[damped]
    site(differentiated(dew), reference, gradient_draw, rate, scale, 3,
         f"the gradient through the windows' {label}steps over {kind}, rate {rate}, scale {scale}", seeds,
         damped=damped is not None)


@attending("xla")
def test_a_level_at_its_start_is_the_identity():
    """A decoder gains its continuum level as the identity: `up` starts at zero, so its logits are
    the same decoder's without the level, bit for bit, and its head reads no table (`output_table`),
    the level standing before it."""
    plain = decoder(None)
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, VOCAB, (2, LENGTH)), jnp.int32)
    variables = nn.unbox(MODEL.init(jax.random.key(3), tokens))
    without = {**variables, "params": {name: part for name, part in variables["params"].items()
                                       if name != "continuum"}}
    np.testing.assert_array_equal(np.asarray(MODEL.apply(variables, tokens)),
                                  np.asarray(plain.apply(without, tokens)))
    assert MODEL.apply(variables, method="output_table") is None
    assert plain.apply(without, method="output_table") is not None


@attending("xla")
def test_the_gradient_through_the_level_is_its_formula():
    """The level is `x + up(silu(down(x)))` on the final states before the head: the logits and
    their gradients for every variable, the level's among them, on par with that formula written
    over the decoder without it (check 1)."""
    plain = decoder(None)
    tokens = jnp.asarray(np.random.default_rng(1).integers(0, VOCAB, (2, LENGTH)), jnp.int32)

    def level_draw(seed):
        return drawn_variables(seed), np.random.default_rng(seed).standard_normal(
            (2, LENGTH, VOCAB)).astype(np.float32)

    def dew(variables):
        return MODEL.apply(variables, tokens)

    def formula(variables):
        level = variables["params"]["continuum"]
        without = {**variables, "params": {name: part for name, part in variables["params"].items()
                                           if name != "continuum"}}
        states = plain.apply(without, tokens, method="hidden_states")
        read = states + jax.nn.silu(states @ level["down"]["kernel"]) @ level["up"]["kernel"]
        return plain.apply(without, read, method="logits_from_hidden")

    assert_as_exact(jax.jit(with_gradients(dew)), jax.jit(with_gradients(formula)), level_draw,
                    "the gradient through the level", seeds=LEVEL_SEEDS)


@attending("xla")
def test_a_level_that_never_steps_scores_as_the_plain_objective():
    """At rate zero the level never moves, so the adapted objective's per-token losses are the
    plain objective's over the same decoder, its level read as trained, on par (check 1): the scan
    and its windows add nothing but their order."""
    adapted = LMObjective(MODEL, LENGTH, adaptation=ChunkAdaptation(window=3, rate=0.0))
    plain = LMObjective(MODEL, LENGTH)

    def objective_draw(seed):
        rng = np.random.default_rng(seed)
        return drawn_variables(seed), rng.integers(0, VOCAB, (ROWS, LENGTH + 1)).astype(np.int32)

    def scored(objective):
        return lambda variables, tokens: objective.token_scores(variables, tokens).losses

    assert_as_exact(jax.jit(scored(adapted)), jax.jit(scored(plain)), objective_draw,
                    "a level that never steps", seeds=OBJECTIVE_SEEDS)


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


@attending("xla")
def test_a_run_trains_the_level_and_resumes_as_it_ran(tmp_path):
    """A run of the adapted objective trains through the Trainer, the level's start among its
    parameters, and a run resumed from its checkpoint ends where the uninterrupted one does, bit for
    bit: the loss reads the batch and the variables alone."""
    objective = LMObjective(MODEL, LENGTH, adaptation=ChunkAdaptation(window=3, rate=0.1))

    def trainer(directory):
        return _checkpointed(objective, directory)

    whole = trainer(tmp_path / "whole").fit(dataset(_replayed), steps=4, log_every=1, checkpoint_every=2)
    trainer(tmp_path / "halves").fit(dataset(_replayed), steps=2, log_every=1, checkpoint_every=2)
    resumed = trainer(tmp_path / "halves").fit(dataset(_replayed), steps=4, log_every=1,
                                               checkpoint_every=2)
    start = nn.unbox(objective.init(jax.random.key(0)))["params"]["continuum"]
    assert not np.array_equal(np.asarray(whole.variables["params"]["continuum"]["up"]["kernel"]),
                              np.asarray(start["up"]["kernel"]))
    for ran, again in zip(jax.tree.leaves(whole.variables), jax.tree.leaves(resumed.variables), strict=True):
        np.testing.assert_array_equal(np.asarray(ran), np.asarray(again))


@pytest.mark.parametrize("act", sorted(_SLOPES, key=lambda function: function.__name__),
                         ids=lambda function: function.__name__)
def test_each_activations_slopes_bound_its_derivatives(act):
    """Each activation's `_SLOPES` bound its |act'| and |act''| over the reals: each is its float64 maximum
    over [-40, 40] on a grid of step 2e-5, past which every one is flat, plus half the step times the
    next derivative's maximum there (every real lies within half a step of the grid), rounded up at the
    seventh decimal; a ReLU's act'' is a point mass, no number (None)."""
    step = 2e-5
    with jax.enable_x64(new_val=True):
        grid = jnp.linspace(-40.0, 40.0, round(80 / step) + 1, dtype=jnp.float64)
        first, second, third = (float(jnp.abs(jax.vmap(derivative)(grid)).max()) for derivative in (
            jax.grad(act), jax.grad(jax.grad(act)), jax.grad(jax.grad(jax.grad(act)))))

    def bound(peak: float, next_peak: float) -> float:
        return math.ceil((peak + step / 2 * next_peak) * 10 ** 7) / 10 ** 7

    p1, p2 = _SLOPES[act]
    assert p1 == bound(first, second)
    if p2 is None:
        assert act is jax.nn.relu
    else:
        assert p2 == bound(second, third)


@attending("xla")
def test_what_the_adaptation_cannot_serve_is_refused():
    """An adaptation needs a level to step, takes a window of a token or more and a rate of zero or
    more, and steps parts the level has. A damped one, whose bounds read the whole sequence, decodes
    none, so its objective takes no previews (ValueError); an undamped one's generation steps the level
    as its forward does (tests/test_in_context_generation.py)."""
    with pytest.raises(ValueError):
        LMObjective(decoder(None), LENGTH, adaptation=ChunkAdaptation())
    with pytest.raises(ValueError):
        ChunkAdaptation(window=0)
    with pytest.raises(ValueError):
        ChunkAdaptation(rate=-1.0)
    with pytest.raises(ValueError):
        LMObjective(MODEL, LENGTH, adaptation=ChunkAdaptation(damped=True),
                    samples=Samples(prompt=[1, 2], max_new_tokens=2))
    objective = LMObjective(MODEL, LENGTH, adaptation=ChunkAdaptation(select=("sideways",)))
    variables = nn.unbox(objective.init(jax.random.key(0)))
    with pytest.raises(ValueError):
        objective.token_scores(variables, jnp.zeros((1, LENGTH + 1), jnp.int32))
    # A damped step of `down` bounds its curvature through its activation's act'', which a ReLU's point
    # mass at zero leaves unbounded: refused there, and its `up` alone steps.
    relu = decoder(ContinuumLevel(hidden=4, activation="relu"))
    for parts, refused in ((("down",), True), (("up",), False)):
        objective = LMObjective(relu, LENGTH, adaptation=ChunkAdaptation(select=parts, damped=True))
        tokens = jnp.zeros((1, LENGTH + 1), jnp.int32)
        variables = nn.unbox(objective.init(jax.random.key(0)))
        if refused:
            with pytest.raises(ValueError):
                objective.token_scores(variables, tokens)
        else:
            assert np.all(np.isfinite(np.asarray(objective.token_scores(variables, tokens).losses)))
    with pytest.raises(ValueError):
        decoder(ngpt=NGPT(std=0.02, alpha=0.05))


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


@attending("xla")
@pytest.mark.parametrize("case", sorted(ROUNDED))
def test_a_damped_step_bounds_what_rounds_where_it_steps(case):
    """A damped step's bounds read each map's operands as its rounding leaves them. A head map that
    rounds its input through a method interceptor (a checkpoint's quantizer of `lm_head`'s or of a
    transform's `head_dense`'s input) makes the head piecewise constant in its states: refused
    (ValueError), as is a weight calibration of Qwix's whose clip no bound reads (`rms,3`), a Qwix rule
    that rounds the backward, whose gradient a step follows (`bwd_qtype`). The rest
    runs, finite: a trunk module's quantizer; a level map's checkpoint quantizer, its rounded input read
    exactly; and Qwix's quantization of every product, of the head's, the tied table's in the model's
    own scope (`^$`), the embedding's lookup alone, the level's either map, and under a clipped absmax,
    each operand's norm grown as its rounding can grow it (`rounding_growth`), a step following Qwix's
    straight-through gradient."""
    build, parts, refused = ROUNDED[case]
    objective = LMObjective(build(), LENGTH, adaptation=ChunkAdaptation(select=parts, damped=True))
    variables = nn.unbox(objective.init(jax.random.key(0)))
    # A checkpoint's quantizer reads the scale its variables hold, positive.
    variables = _scaled(variables) if case.startswith("checkpoint") else variables
    tokens = np.random.default_rng(0).integers(0, VOCAB, (2, LENGTH + 1)).astype(np.int32)
    if refused:
        with pytest.raises(ValueError):
            objective.token_scores(variables, tokens)
    else:
        assert np.all(np.isfinite(np.asarray(objective.token_scores(variables, tokens).losses)))


@attending("xla")
def test_a_step_of_down_through_an_up_in_frozen_fp8_beside_its_quantizer_is_refused():
    """A step of `down` through an `up` that multiplies in frozen FP8 beside a checkpoint's quantizer of
    its input is refused (ValueError): the bound reads the quantizer's rounding, not the frozen product's,
    whose forward and gradient matrices round apart."""
    from flax import traverse_util

    from dew.quantization import QUANTIZATION, InputQuantization

    record = InputQuantization(format="modelopt", sites=(("continuum/up", "fp8"),),
                               frozen_fp8=("continuum/up",), measured_on="sm90")
    objective = LMObjective(record.apply(decoder()), LENGTH,
                            adaptation=ChunkAdaptation(select=("down",), damped=True))
    variables = _scaled(nn.unbox(objective.init(jax.random.key(0))))
    codes = traverse_util.flatten_dict(record.packed(variables["params"]))
    params = {path: leaf for path, leaf in traverse_util.flatten_dict(variables["params"]).items()
              if path != ("continuum", "up", "kernel")}
    scales = traverse_util.flatten_dict(variables[QUANTIZATION])
    frozen = {**variables, "params": traverse_util.unflatten_dict(params),
              QUANTIZATION: traverse_util.unflatten_dict({**scales, **codes})}
    tokens = np.random.default_rng(0).integers(0, VOCAB, (2, LENGTH + 1)).astype(np.int32)
    with pytest.raises(ValueError):
        objective.token_scores(frozen, tokens)


@attending("xla")
@pytest.mark.parametrize(("dtype", "calibration", "grown"), [
    ("float16", "absmax", 2.0), ("float32", "absmax", 1 + math.sqrt(4) / 255),
    ("float32", "absmax,1e-20", 2.0)])
def test_qwixs_unit_scale_bounds_an_operands_growth_by_two(dtype, calibration, grown):
    """Qwix takes a scale below sqrt of its dtype's least normal number as 1, where a value at least half
    the format's least step rounds to as much as twice itself (`rounding_growth`): a float16 level's
    `up` kernel grows by 2 in its damped step's terms, as a float32 one's does under a clip of 1e-20,
    and a float32 one's by Qwix's int8 step alone otherwise; each at least what Qwix's own rounding of the
    drawn kernel grows its columns' norm to."""
    import qwix

    _, hidden, _, _ = draw(0, scale=0.5)
    model = _qwix("continuum/up", calibration, dtype=jnp.dtype(dtype))
    variables = drawn_variables(0, model)
    terms = model.apply(variables, hidden.astype(dtype), ("up",), method="level_terms")
    assert terms.up_growth == grown
    # Qwix's own rounding of the kernel `up` multiplies by, each output column its channel.
    kernel = jnp.asarray(variables["params"]["continuum"]["up"]["kernel"], dtype)
    rounded = qwix.dequantize(qwix.quantize(kernel, jnp.int8, channelwise_axes=(1,),
                                            calibration_method=calibration))
    after, before = (np.linalg.norm(np.asarray(part, np.float64), axis=0) for part in (rounded, kernel))
    assert np.all(after <= grown * before), (after / before, grown)


@attending("xla")
def test_a_damped_steps_bound_grows_each_operand_as_qwixs_rounding_can():
    """Under Qwix's int8 quantization of the level's `up`, a damped step's terms grow its input's norm and
    its kernel's by 1 + sqrt(g) c / 255, g the contraction (the level's 4 hidden units) and c the weight
    calibration's clip (`rounding_growth`): each slot's |f|^2 grows, the kernel's growth stated beside
    it."""
    _, hidden, _, _ = draw(0, scale=0.5)
    plain = MODEL.apply(drawn_variables(0), hidden, ("up",), method="level_terms")
    for calibration, clip in (("absmax", 1.0), ("absmax,0.8", 0.8)):
        model = _qwix("continuum/up", calibration)
        rounded = model.apply(drawn_variables(0, model), hidden, ("up",), method="level_terms")
        assert rounded.up_growth == 1 + math.sqrt(4) * clip / 255 and plain.up_growth == 1.0
        assert np.all(np.asarray(rounded.inputs) > np.asarray(plain.inputs))


@attending("xla")
def test_a_damped_steps_terms_read_the_inputs_its_maps_multiply():
    """A damped step's terms read x and f as the level's maps multiply them (`level_terms`): a
    checkpoint's quantizer of `down`'s input at a scale that rounds every state to zero zeroes each
    state's |x|^2, and one of `up`'s each slot's |f|^2, where the unquantized level's are positive."""
    _, hidden, _, _ = draw(0, scale=0.5)
    for site, term in (("continuum/down", "squares"), ("continuum/up", "inputs")):
        model = _checkpoint(site)
        plain = getattr(MODEL.apply(drawn_variables(0), hidden, ("up",), method="level_terms"), term)
        rounded = getattr(model.apply(_scaled(drawn_variables(0, model), 1e30), hidden, ("up",),
                                      method="level_terms"), term)
        assert np.all(np.asarray(plain) > 0), site
        assert not np.any(np.asarray(rounded)), site


@attending("xla")
def test_a_run_config_states_a_damped_adaptation_and_reads_it_back():
    """A run's record states a damped adaptation of a decoder with a continuum level (`LMRunConfig`, its
    model's `continuum` and its objective's `adaptation`): `run.json` reads back as the record that wrote
    it, and the objective it builds steps the level damped, its losses finite (1925)."""
    import json

    from dew.config import ModelConfig, ObjectiveConfig, RunConfig
    from dew.config.lm import LMRunConfig

    adaptation = ChunkAdaptation(window=3, rate=0.5, damped=True)
    config = LMRunConfig(
        model=ModelConfig(functools.partial(CausalTransformer, vocab_size=VOCAB,
                                            emb_features=FEATURES, num_layers=1, num_heads=2, head_dim=4,
                                            mlp_features=16, max_seq_len=32, continuum=LEVEL)),
        objective=ObjectiveConfig(functools.partial(LMObjective, adaptation=adaptation)))
    read = RunConfig.read(json.loads(json.dumps(config.record())))
    assert read.record() == config.record()
    objective = read.objective.build(model=read.model.build(), seq_len=LENGTH)
    assert objective.adaptation == adaptation
    tokens = np.random.default_rng(0).integers(0, VOCAB, (2, LENGTH + 1)).astype(np.int32)
    assert np.all(np.isfinite(np.asarray(objective.token_scores(nn.unbox(objective.init(jax.random.key(0))),
                                                                tokens).losses)))


@attending("reference")
def test_a_level_has_no_transformers_counterpart_so_export_refuses_it():
    """A continuum level is no field of any transformers config, so a decoder with one exports no
    config that reads back as it (ValueError), where the same decoder without it exports."""
    from dew.interop import Pretrained
    from dew.interop.hf_decoders import export_config

    loaded = Pretrained.load(FIXTURES / "llama-tiny", dtype="float32")
    export_config(loaded.model)
    with pytest.raises(ValueError):
        export_config(loaded.model.clone(continuum=LEVEL))
