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
from map_judge import drawing, judged_in_its_body
from model_support import attending
from reference_error import as_given, assert_as_exact, over_windows, widened, windows, with_gradients

from dew.batch import TEXT_KEY
from dew.nn.activations import _SLOPES, HIDDEN_ACT
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.continuum import ContinuumLevel
from dew.objectives.lm import LMObjective
from dew.objectives.lm.adaptation import ChunkAdaptation, adapted_scores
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


GRADIENT_SEEDS = {("documents", 0.1, 0.5): 16, ("packed", 0.1, 0.5): 256, ("padded", 0.1, 0.5): 32,
                  ("documents", 0.5, 0.25): 16, ("packed", 0.5, 0.25): 32, ("padded", 0.5, 0.25): 16}
"""Check 1's declared seeds for the outer gradient through the windows' steps over each layout and
rate, sized paired by `seeds_for` on armada."""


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

    site(dew, reference, chained_draw, 5.0, 0.5, 3, f"a damped chain over {kind}", DAMPED_CHAIN_SEEDS,
         damped=True)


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
