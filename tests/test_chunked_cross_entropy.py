"""The chunked language-model head: the same numbers, no full logits tensor.

The loss this replaces built the whole `[tokens, vocab]` logits tensor, then
read it for the logsumexp, the target logit, the top-1 prediction and again
for the softmax gradient. These tests hold the replacement to the code it
replaced: its losses, log partitions and gradients on par with the whole
logits' from float64 over each site's declared seeds (check 1,
tests/reference_error.py), and its top-1 prediction exactly.

The backward recomputes tiles rather than taping the logits, so the later
sections run it against that same full-vocabulary pass on shapes whose last
token tile and last column tile are both short, and on a Gemma-sized
vocabulary. The two reductions run in different orders, so nothing there is
exact but the predictions, an excluded column's zero gradient, and a float64
head's float64 arithmetic.
"""

import math

import jax
import jax.extend
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import optax
import pytest
from arm_store import ShapedAlike
from confident_support import log_softmax
from reference_error import as_given, assert_as_exact, with_gradients
from residual_orders import order
from sharded import collectives

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.precision import capped_logits, rounded_to, scaled_logits
from dew.nn.protocols import OutputTable
from dew.objectives.lm.chunked import chunked_cross_entropy


def true_logits(table, states, dtype):
    """`table`'s logits of `states` (`OutputTable.logits`) for a float64 truth: the states through its
    input quantizer, taken as exact, and the rest in float64; under bf16 compute, which multiplies bf16
    operands and rounds the logits to bf16 (`head_product`), the exact product of the bf16 operands
    rounded to bf16 once, as each head's one product (`bf16_product`) is, its own order aside. Called
    where x64 is enabled."""
    with jax.enable_x64(new_val=False):
        read = np.asarray(table.states(jnp.asarray(states, dtype)))
    operands = [np.asarray(value, np.float64) for value in (read, table.matrix)]
    if dtype == jnp.bfloat16:
        operands = [np.asarray(value.astype(ml_dtypes.bfloat16), np.float64) for value in operands]
    product = jnp.einsum('...d,vd->...v' if table.vocab_major else '...d,dv->...v', *operands)
    if dtype == jnp.bfloat16:
        product = jnp.asarray(np.asarray(product).astype(ml_dtypes.bfloat16), jnp.float64)
    wide = [None if value is None else jnp.asarray(value, jnp.float64) for value in (table.scale, table.bias)]
    return capped_logits(scaled_logits(product, *wide), table.softcap)


def pulled(fn, count: int = 2, *, has_aux: bool = False):
    """`fn` as `run(*arguments, cotangent)`: its output and the gradients of its first `count`
    arguments under the cotangent the draw passes last (`with_gradients`), the rest (targets, weights)
    held as given. Where `has_aux`, `fn` returns its differentiated output and values beside it that
    carry no gradient (a fused head's per-token terms), which `run` returns after."""
    def run(*arguments):
        *arguments, cotangent = arguments
        held = arguments[count:]
        pulled_back = with_gradients(lambda *taken: fn(*taken, *held), has_aux=has_aux)(
            *arguments[:count], cotangent)
        return (pulled_back[:-1], pulled_back[-1]) if has_aux else pulled_back
    return run


def with_cotangent(draw, fn, *, has_aux: bool = False):
    """`draw` with a cotangent for `fn`'s differentiated output on the drawn terms appended (`pulled`):
    standard normal in each output's dtype, from the seed."""
    def drawn(seed):
        terms = draw(seed)
        shapes = jax.eval_shape(fn, *terms)
        rng = np.random.default_rng([0xC07, seed])
        cotangent = jax.tree.map(lambda leaf: jnp.asarray(rng.standard_normal(leaf.shape), leaf.dtype),
                                 shapes[0] if has_aux else shapes)
        return (*terms, cotangent)
    return drawn


def under(precision: str, run):
    """`run` under the matmul precision `precision`."""
    def held(*arguments):
        with jax.default_matmul_precision(precision):
            return run(*arguments)
    return held


def true_losses(table, states, targets, dtype):
    """The float64 cross entropy of `table`'s logits of `states` (`true_logits`) against `targets`."""
    return optax.softmax_cross_entropy_with_integer_labels(true_logits(table, states, dtype), targets)


def columns(vocab: int, seed: int = 0):
    """A per-token scale about 1 and a bias about 0, fp32, as a head's columns hold them past its product."""
    scale, bias = jax.random.split(jax.random.fold_in(jax.random.key(4), seed))
    return (jnp.exp(jax.random.normal(scale, (vocab,), jnp.float32) / 3),
            jax.random.normal(bias, (vocab,), jnp.float32) / 17)


SEEDS = {'bias': 128, 'fused': 512, 'quantized': 64, 'scale and bias': 128, 'vocabulary split': 512,
         'column orders': 32, 'split bias': 32, 'quantized split': 32, 'backbone states': 16, 'backbone': 128,
         'small vocabulary': 128, 'small vocabulary training': 128, 'bounded': 32, 'saturated': 256,
         'excluded': 32, 'token tiles': 16, 'both outputs': 64, 'gemma': 256, 'bf16 cotangent': 256,
         'whole logits': 512, 'projected head': 64, 'projected fused head': 256}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` on each platform the site
runs on, the most any of its cases took: on armada, and paired (Dew's arm as `dew_fn`) on an A100 under
JAX 0.12 for 'bf16 cotangent', 256 at the first tile, and for 'gemma', which runs on a GPU alone, 256 at
softcap 30."""


@pytest.mark.parametrize('dtype', [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize('tile', [None, (3, 11)], ids=['whole', 'tiled'])
def test_the_scale_and_bias_gradients_match_full_logits_under_the_float64_rule(dtype, tile):
    """The per-token scale's and the bias's gradients of the tiled head and of
    the whole-logits head, each taken past the product's rounding, on par with
    the full logits' own over drawn heads and columns (check 1)."""
    # Sums exact in any order: a tile's product is then the whole product on
    # any device, as the oracle takes it, where an fp32 sum's last bit, which
    # a GPU's tile shape picks, can move a bf16 logit a whole bf16 step.
    def draw(seed):
        states, matrix, targets = inputs(vocab=37, features=16, tokens=(2, 5), dtype=dtype, seed=seed)
        # Keep the affine logits exact too: dot products are multiples of 1/64, the column terms
        # multiples of 1/256, so disabling CPU fusion cannot add a rounding before the softmax.
        scale, bias = (jnp.round(term * 256) / 256 for term in columns(37, seed))
        return (scale, bias, *eighths(states, matrix), targets)

    def full(scale, bias, states, matrix, targets):
        logits = OutputTable(matrix, vocab_major=False, bias=bias, scale=scale).logits(states)
        return optax.softmax_cross_entropy_with_integer_labels(logits, targets).mean()

    def bounded(scale, bias, states, matrix, targets):
        return chunked_cross_entropy(
            states, OutputTable(matrix, vocab_major=False, bias=bias, scale=scale), targets, 4, tile=tile
        )[0].mean()

    def truth(scale, bias, states, matrix, targets):
        # For bf16 the rounded product is exact input to the affine head: the
        # truth isolates its fp32 scale, bias and softmax gradient (`true_logits`).
        head = OutputTable(matrix, vocab_major=False, bias=bias, scale=scale)
        return true_losses(head, states, targets, dtype).mean()

    assert_as_exact(jax.jit(under('default', pulled(bounded))), jax.jit(under('default', pulled(full))),
                    with_cotangent(draw, full), f'{dtype} vocabulary gradient', seeds=SEEDS['scale and bias'],
                    truth_fn=as_given(pulled(truth)))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize('tile', [None, (2, 64)], ids=['whole', 'tiled'])
def test_a_vocabulary_split_head_takes_every_gradient_under_the_float64_rule(tile):
    """Split over the vocabulary on a mesh, the head's loss and its gradients
    for the states, the head, the per-token scale and the bias are as close to
    float64 as one device's whole logits over drawn heads and columns (check 1),
    and no collective carries an array the head's size: each device's columns,
    scale and bias stay in its shard."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.training import MeshSpec

    def draw(seed):
        states, matrix, targets = inputs(vocab=512, features=16, tokens=(4, 5), seed=seed)
        return (*eighths(states, matrix), *columns(512, seed), targets)

    def loss(states, matrix, scale, bias, targets):
        head = OutputTable(matrix, vocab_major=False, bias=bias, scale=scale)
        losses, _, log_z = chunked_cross_entropy(states, head, targets, 4, tile=tile)
        return jnp.sum(losses + 1e-2 * jnp.square(log_z))

    def whole(states, matrix, scale, bias, targets):
        logits = OutputTable(matrix, vocab_major=False, bias=bias, scale=scale).logits(states)
        log_z = jax.nn.logsumexp(logits, axis=-1)
        losses = log_z - jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
        return jnp.sum(losses + 1e-2 * jnp.square(log_z))

    gradient = jax.jit(pulled(loss, 4))
    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
    # The cotangent, a scalar's, is every device's.
    specs = (P('fsdp'), P(None, 'fsdp'), P('fsdp'), P('fsdp'), P(), P())
    drawn = with_cotangent(draw, whole)

    @as_given
    def split(*terms):
        with jax.set_mesh(mesh), jax.default_matmul_precision('highest'):
            placed = [jax.device_put(term, NamedSharding(mesh, spec)) for term, spec in
                      zip(terms, specs, strict=True)]
            return jax.tree.map(np.asarray, gradient(*placed))

    assert_as_exact(split, under('highest', pulled(whole, 4)), drawn, 'vocabulary-split head',
                    seeds=SEEDS['vocabulary split'])
    terms = drawn(0)
    matrix = terms[1]
    with jax.set_mesh(mesh), jax.default_matmul_precision('highest'):
        placed = [jax.device_put(term, NamedSharding(mesh, spec))
                  for term, spec in zip(terms, specs, strict=True)]
        program = gradient.lower(*placed).compile().as_text()
    moved = [math.prod(shape) for _, shapes in collectives(program) for shape in shapes]
    assert moved and max(moved) < matrix.size // 2, moved


def column_order_case():
    """A head over 512 columns ordered by its columns, as its check-1 site
    (`test_a_heads_terms_and_gradients_are_as_exact_as_logsumexps_over_its_column_orders`) and that site's
    null runs (tools/gate_null_runs.py) take it: the draw of an order, its columns permuted and its
    targets relabelled, with one cotangent for every order (so the orbit moves only the order of the
    sums) and the inverse relabelling last; the scoring of a head's terms through it, each token's loss and
    log Z and the gradients for the states, the head, the scale and the bias under the cotangent, at the
    highest matmul precision; and the reference so scored, the whole logits' (`scaled_whole_head`)."""
    states, matrix, targets = inputs(vocab=512, features=16, tokens=(4, 5))
    states, matrix = eighths(states, matrix)
    scale, bias = columns(512)
    rng = np.random.default_rng(29)
    cotangent = tuple(jnp.asarray(rng.standard_normal(targets.shape), jnp.float32) for _ in range(2))

    def draw(seed):
        columns_in = order(512, seed)
        relabel = np.argsort(columns_in)
        return (states, matrix[:, columns_in], scale[columns_in], bias[columns_in], relabel[targets],
                cotangent, relabel)

    def scored(head):
        return under('highest', pulled(head, 4))

    return draw, scored, scored(scaled_whole_head)


def scaled_whole_head(states, matrix, scale, bias, targets):
    """Each token's loss and log Z from the whole logits of a head with a per-token scale and bias
    (`jax.nn.logsumexp`), the reference a tiled head's terms are held to."""
    logits = OutputTable(matrix, vocab_major=False, bias=bias, scale=scale).logits(states)
    log_z = jax.nn.logsumexp(logits, axis=-1)
    return log_z - jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0], log_z


@pytest.mark.parametrize('tile', [None, (2, 64)], ids=['whole', 'tiled'])
def test_a_heads_terms_and_gradients_are_as_exact_as_logsumexps_over_its_column_orders(tile):
    """One device's head over 512 columns: each token's loss and log Z, and the gradients of a loss
    of both for the states, the head, the scale and the bias, are on par with `jax.nn.logsumexp`'s
    whole logits' from float64 over the orders of its columns (check 1 over the orbit: the targets
    relabelled, which reorders every row's sum of exponentials and moves no value). A row summed in
    one loop of XLA's CPU reduction with a combine of its own, and a share divided out and then
    scaled, held the whole head's state gradient 3.9 times as far."""
    ordered, scored, reference = column_order_case()

    def draw(seed):
        return ordered(seed)[:-1]

    def terms(states, matrix, scale, bias, targets):
        head = OutputTable(matrix, vocab_major=False, bias=bias, scale=scale)
        losses, _, log_z = chunked_cross_entropy(states, head, targets, 4, tile=tile)
        return losses, log_z

    assert_as_exact(jax.jit(scored(terms)), jax.jit(reference), draw, f'{tile} column orders',
                    seeds=SEEDS['column orders'])


def reference(hidden, head, targets, softcap=None):
    """The full-vocabulary path: one big logits tensor, optax's cross entropy.
    bf16 states are bf16 compute, which multiplies the head rounded to bf16
    and rounds the logits to bf16, as torch autocast does."""
    bf16 = hidden.dtype == jnp.bfloat16
    if bf16:
        head = head.astype(jnp.bfloat16).astype(jnp.float32)
    logits = jnp.einsum('...d,dv->...v', hidden.astype(jnp.float32), head,
                        precision=jax.lax.Precision.HIGHEST)
    if bf16:
        logits = rounded_to(logits, jnp.bfloat16)
    if softcap is not None:
        cap = jnp.asarray(softcap, jnp.float32)
        logits = cap * jnp.tanh(logits / cap)
    return (optax.softmax_cross_entropy_with_integer_labels(logits, targets),
            jnp.argmax(logits, axis=-1))


def inputs(vocab=97, features=24, tokens=(4, 5), dtype=jnp.float32, seed=0):
    keys = jax.random.split(jax.random.PRNGKey(seed), 3)
    return (jax.random.normal(keys[0], (*tokens, features), dtype),
            jax.random.normal(keys[1], (features, vocab), jnp.float32),
            jax.random.randint(keys[2], tokens, 0, vocab))


def eighths(*values):
    """`values` rounded to multiples of 1/8. Every product of two is a
    multiple of 1/64 and every sum of a few dozen is exact in fp32 in any
    order, so two products of them give the same logits, and the same bf16
    rounding of them, whatever order each sums in."""
    return tuple((jnp.round(value.astype(jnp.float32) * 8) / 8).astype(value.dtype) for value in values)


# --- the mutations, each one a loss that would still train ------------------

# --- against the real backbone ---------------------------------------------

def head_matrix(model, variables):
    """The `[features, vocab]` matrix `model`'s head contracts (`output_table`)."""
    table = model.apply(variables, method="output_table")
    return table.matrix.T if table.vocab_major else table.matrix


# --- the chunk arithmetic itself -------------------------------------------


# --- the bounded backward --------------------------------------------------

# 2,053 columns in 2,048-column tiles and 131 tokens in 128-token tiles both
# leave a short last tile, so a dropped ragged end shows up as a missing
# gradient rather than as a shape error.
RAGGED = (128, 2048)
BOUNDED_FEATURES = 64
"""The bounded backward's features, the terms each of its logits sums."""
RAGGED_VOCAB, RAGGED_TOKENS = 2053, 131


def oracle(hidden, head, targets, softcap=None, precision=None):
    """The full-vocabulary losses and log partitions, one big logits tensor."""
    logits = OutputTable(head, vocab_major=False, softcap=softcap, precision=precision).logits(hidden)
    log_z = jax.nn.logsumexp(logits, axis=-1)
    picked = jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    return log_z - picked, log_z


@pytest.mark.parametrize("loss_weight, z_weight", [(1., 0.), (0., 1.), (1., .7)])
@pytest.mark.parametrize("softcap", [None, 30.])
def test_the_bounded_backward_matches_the_full_vocabulary_pass(
        loss_weight, z_weight, softcap):
    """Both outputs, and their gradients, on par with the pass that holds all the logits over drawn
    heads (check 1); its top-1 the full pass's, and neither short tile's gradient dropped."""
    precision = jax.lax.Precision.HIGHEST

    def draw(seed):
        # 64 features, a head's row of terms each logit sums: each draw's error averages over them, where
        # 7 left the z-loss's head gradient heavy-tailed across draws on an H100 (row 1725).
        return inputs(vocab=RAGGED_VOCAB, features=BOUNDED_FEATURES, tokens=(1, RAGGED_TOKENS), seed=seed)

    def full(states, matrix, targets):
        losses, log_z = oracle(states, matrix, targets, softcap, precision)
        return loss_weight * losses + z_weight * jnp.square(log_z), (losses, log_z)

    def tiled(states, matrix, targets):
        losses, _, log_z = chunked_cross_entropy(
            states,
            OutputTable(matrix, vocab_major=False, softcap=softcap, precision=precision),
            targets,
            4,
            tile=RAGGED,
        )
        return loss_weight * losses + z_weight * jnp.square(log_z), (losses, log_z)

    drawn = with_cotangent(draw, full, has_aux=True)
    assert_as_exact(jax.jit(pulled(tiled, has_aux=True)), jax.jit(pulled(full, has_aux=True)), drawn,
                    f"{loss_weight} {z_weight} {softcap} bounded", seeds=SEEDS["bounded"])
    hidden, head, targets, cotangent = drawn(0)
    _, predicted, _ = chunked_cross_entropy(
        hidden,
        OutputTable(head, vocab_major=False, softcap=softcap, precision=precision),
        targets,
        4,
        tile=RAGGED,
    )
    _, expected_top1 = reference(hidden, head, targets, softcap=softcap)
    np.testing.assert_array_equal(predicted, expected_top1)
    (_, d_hidden, d_head), _ = pulled(tiled, has_aux=True)(hidden, head, targets, cotangent)
    assert jnp.abs(d_head[:, RAGGED[1]:]).max() > 0, "the short column tile was dropped"
    assert jnp.abs(d_hidden[:, RAGGED[0]:]).max() > 0, "the short token tile was dropped"


@pytest.mark.parametrize("tile", [RAGGED, None], ids=["tiled", "whole"])
@pytest.mark.parametrize("excluded", [0, 41, RAGGED_VOCAB - 1], ids=["first", "inside", "last"])
def test_an_excluded_column_takes_no_mass_in_the_loss_the_prediction_or_the_gradient(tile, excluded):
    """The excluded column leaves the partition and the prediction, in
    whichever tile holds it: the losses, log partitions and both gradients
    are on par with the full pass's with that column's logits at -inf over
    drawn heads (check 1), the predictions are its, and the excluded head
    column receives no gradient."""
    precision = jax.lax.Precision.HIGHEST

    def draw(seed):
        hidden, head, targets = inputs(vocab=RAGGED_VOCAB, features=7, tokens=(1, RAGGED_TOKENS), seed=seed)
        # The excluded column scores highest everywhere, so a prediction that kept it would show.
        return (hidden, head.at[:, excluded].set(jnp.abs(head).max(axis=1) * 4),
                jnp.where(targets == excluded, (excluded + 1) % RAGGED_VOCAB, targets))

    def full(states, matrix, targets):
        logits = OutputTable(matrix, vocab_major=False, precision=precision).logits(states)
        logits = logits.at[..., excluded].set(-jnp.inf)
        log_z = jax.nn.logsumexp(logits, axis=-1)
        losses = log_z - jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
        return (losses, log_z), jnp.argmax(logits, axis=-1)

    def chunked_pass(states, matrix, targets):
        losses, predicted, log_z = chunked_cross_entropy(
            states,
            OutputTable(matrix, vocab_major=False, precision=precision),
            targets,
            4,
            tile=tile,
            excluded=excluded,
        )
        return (losses, log_z), predicted

    def held(loss):
        # Each token's loss and log Z, and the gradients of a loss of both; the top-1 apart.
        return pulled(lambda *terms: loss(*terms)[0])

    drawn = with_cotangent(draw, lambda *terms: full(*terms)[0])
    assert_as_exact(jax.jit(held(chunked_pass)), jax.jit(held(full)), drawn, f"{tile} {excluded} excluded",
                    seeds=SEEDS["excluded"])
    terms = drawn(0)
    _, _, d_head = jax.jit(held(chunked_pass))(*terms)
    predicted = chunked_pass(*terms[:-1])[1]
    np.testing.assert_array_equal(predicted, full(*terms[:-1])[1])
    assert not jnp.any(predicted == excluded)
    assert jnp.all(d_head[:, excluded] == 0)


# --- a production vocabulary --------------------------------------------------

# Gemma's 262,144 columns. What changes with the width is the length of the
# reductions: the partition sums 262,144 exponentials and the hidden
# gradient 262,144 products.
GEMMA_VOCAB = 262_144
BOUNDARIES = jnp.asarray([0, 65535, 65536, 131071, 131072, 196608, 262143], jnp.int32)
"""Targets on each side of the 16-chunk head's chunk boundaries, and at its first and last columns."""


TILE = (1024, 8192)
"""The tiled head's tile on the Gemma-sized vocabulary: 1024 tokens by 8192 columns."""


# A Gemma-sized vocabulary's float64 truth over the seeds its softcapped cases need is numeric work at
# model size, a GPU's: on a CPU each case takes about eleven minutes.
CHUNKS = (4, 16)
"""The chunk counts the Gemma-sized head is held at, each its own kernels' launches."""


def a_gemma_sized_vocabulary_is_as_exact_as_the_whole_logits(softcap):
    """Losses, log partitions and the gradients of both the states and the head of a weighted loss,
    chunked at each of `CHUNKS`, on par with the full-vocabulary pass's from float64 over drawn heads and
    targets, the first seven on the chunks' boundaries (check 1): one check of every chunking at once,
    so each draw's whole-vocabulary pass and its float64 truth are computed once for all of them. The
    head's logits have a standard deviation of 3, so the partition is carried by a few hundred columns
    scattered over every chunk rather than by all of them equally or by one."""
    tokens, features = 32, 64

    def draw(seed):
        keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(7), seed), 4)
        targets = jax.random.randint(keys[2], (tokens,), 0, GEMMA_VOCAB).at[:len(BOUNDARIES)].set(BOUNDARIES)
        return (jax.random.normal(keys[0], (tokens, features), jnp.float32),
                3 / np.sqrt(features) * jax.random.normal(keys[1], (features, GEMMA_VOCAB), jnp.float32),
                targets, jax.random.uniform(keys[3], (tokens,), jnp.float32, 0.5, 1.5))

    def scored(chunks):
        def loss(states, matrix, targets, weights):
            if chunks is None:
                losses, log_z = oracle(states, matrix, targets, softcap)
            else:
                losses, _, log_z = chunked_cross_entropy(
                    states, OutputTable(matrix, vocab_major=False, softcap=softcap), targets, chunks,
                    tile=TILE)
            return jnp.sum(weights * losses), (losses, log_z)
        return loss

    def each(run):
        # The whole pass is the same for every chunking: computed once, read at each one's leaves.
        def ran(*arguments):
            outputs = run(*arguments)
            return dict.fromkeys(CHUNKS, outputs)
        return ran

    # The weights are the loss's; its cotangent, a scalar's, the draw's.
    assert_as_exact(jax.jit(lambda *arguments: {count: pulled(scored(count), has_aux=True)(*arguments)
                                                for count in CHUNKS}),
                    jax.jit(each(pulled(scored(None), has_aux=True))),
                    ShapedAlike(with_cotangent(draw, scored(None), has_aux=True)),
                    f"{softcap} gemma vocabulary", seeds=SEEDS["gemma"])


@as_given
def softmax(rows: np.ndarray) -> np.ndarray:
    """NumPy's softmax over the last axis, in the rows' own dtype (`log_softmax`)."""
    return np.exp(log_softmax(rows))


PROJECTED = CausalTransformer(vocab_size=97, emb_features=32, num_layers=1, num_heads=2, mlp_features=32,
                              max_seq_len=8, embedding_features=16, qk_norm=False)
"""A decoder whose embedding has a width of its own (OPT-350m's `word_embed_proj_dim`): its final states
reach the vocabulary matrix through `project_out` (`OutputTable.projection`)."""


@pytest.mark.parametrize("tile", [None, (512, 1024)], ids=["whole", "tiled"])
def test_on_an_h100_a_heads_state_gradient_is_one_sum_its_vocabulary_tiles_update_in_place(tile):
    """On an H100, a head's state gradient over its vocabulary's tiles is one fp32 running sum each tile
    updates where it lies (`chunked._token_sum`): its compiled backward copies nothing as large, where its
    three forms, stacked anew each tile, were copied whole every vocabulary tile (an sm103 step's 6 GB
    four times a step)."""
    from kernel_compile import lowered_for

    from dew.telemetry.instrumentation import hlo_instructions

    tokens, features, vocab = 2048, 512, 4 * 8192

    def loss(states, matrix, targets):
        head = OutputTable(matrix, vocab_major=True)
        losses, _, _ = chunked_cross_entropy(states, head, targets, 4, tile=tile)
        return losses.sum()

    arguments = (jax.ShapeDtypeStruct((1, tokens, features), jnp.float32),
                 jax.ShapeDtypeStruct((vocab, features), jnp.float32),
                 jax.ShapeDtypeStruct((1, tokens), jnp.int32))
    compiled = lowered_for(jax.grad(loss), arguments, "sm90").compile()
    copied = [math.prod(instruction.dims) * 4 for instruction in hlo_instructions(compiled).values()
              if instruction.op == "copy" and instruction.element == "f32"]
    assert max(copied, default=0) < tokens * features * 4, copied
    if tile is not None:
        _check_sm103_fsdp_untied_bf16_narrow_head_vjp()


def _check_sm103_fsdp_untied_bf16_narrow_head_vjp() -> None:
    """Row 18904: untied FP32-master / BF16-compute FSDP head gathers in BF16 and streams the narrow BF16
    table directly through forward/backward without widening `[V, D]` to FP32, while preserving FP32
    `d_table` accumulation and FP32 `reduce-scatter` across whole, tiled, and fused heads."""
    from flax import linen as nn
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from kernel_compile import compiling_for
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.objectives.lm.chunked import fused_head_loss
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import MeshSpec

    vocab, features, tokens = 1024, 512, 8192
    gpu_mesh = MeshSpec(fsdp=4).build(compile_only_gpus("sm103", 4))
    abs_states = jax.ShapeDtypeStruct((4, tokens // 4, features), jnp.bfloat16,
                                      sharding=NamedSharding(gpu_mesh, P("fsdp", None, None)))
    abs_table = jax.ShapeDtypeStruct((vocab, features), jnp.float32,
                                     sharding=NamedSharding(gpu_mesh, P("fsdp", None)))
    abs_targets = jax.ShapeDtypeStruct((4, tokens // 4), jnp.int32,
                                       sharding=NamedSharding(gpu_mesh, P("fsdp", None)))
    abs_weights = jax.ShapeDtypeStruct((4, tokens // 4), jnp.float32,
                                       sharding=NamedSharding(gpu_mesh, P("fsdp", None)))

    def head_loss(mode: str):
        def fn(states, master, targets, weights):
            head = OutputTable(master, vocab_major=True, compute=jnp.bfloat16)
            if mode == "fused":
                total, _ = fused_head_loss(states, head, targets, weights, tile=(64, 512))
                return total
            tile = None if mode == "whole" else (64, 512)
            losses, _, _ = chunked_cross_entropy(states, head, targets, 4, tile=tile)
            return jnp.sum(losses * weights)
        return fn

    out_shardings = (NamedSharding(gpu_mesh, P()), (abs_states.sharding, abs_table.sharding))
    with (jax.default_matmul_precision("default"), compiling_for("sm103", gpu_mesh),
          nn.logical_axis_rules(DEFAULT_RULES)):
        for mode in ("whole", "tiled", "fused"):
            exe = jax.jit(jax.value_and_grad(head_loss(mode), argnums=(0, 1)),
                          out_shardings=out_shardings).lower(
                abs_states, abs_table, abs_targets, abs_weights).compile()
            insts = list(hlo_instructions(exe).items())
            # Zero full-table FP32 `all-gather` or `convert` widening `[vocab, features]` to f32.
            full_f32_widen = [
                (inst.op, inst.element, inst.dims) for name, inst in insts
                if inst.op in ("all-gather", "all-gather-done", "convert", "fusion")
                and inst.element == "f32" and tuple(inst.dims) == (vocab, features)
                and ("convert" in name or inst.op in ("all-gather", "all-gather-done"))
            ]
            assert not full_f32_widen, (mode, full_f32_widen)
            assert any(inst.op in ("all-gather", "all-gather-done") and inst.element == "bf16"
                       and tuple(inst.dims) == (vocab, features) for _, inst in insts), mode
            assert any(inst.op in ("reduce-scatter", "reduce-scatter-done") and inst.element == "f32"
                       and tuple(inst.dims) == (vocab // 4, features) for _, inst in insts), mode

    # Numerical forward + backward parity on 4-device CPU FSDP vs single-device reference, at a run's default
    # precision: at the CPU lane's 'highest' a head multiplies in fp32 and gathers no bf16 table. At 64 tokens
    # a row the states outweigh the bf16 table, so each device gathers it and scatters its fp32 gradient, by a
    # rule each head has of its own; at 16 the table outweighs them, and the whole and tiled heads score its
    # split columns. A fused head always gathers.
    rng = np.random.default_rng(18904)
    t_np = jnp.asarray(rng.normal(size=(128, 32)) * 0.25, jnp.float32)
    cpu_mesh = Mesh(np.asarray(jax.devices()[:4]), ("fsdp",))
    for mode, length in (("whole", 64), ("tiled", 64), ("fused", 64), ("whole", 16), ("tiled", 16)):
        s_np = jnp.asarray(rng.normal(size=(4, length, 32)) * 0.25, jnp.bfloat16)
        y_np = jnp.asarray(rng.integers(0, 128, size=(4, length)), jnp.int32)
        w_np = jnp.asarray(rng.uniform(0.5, 1.5, size=(4, length)), jnp.float32)
        fn = head_loss(mode)
        with jax.default_matmul_precision("default"):
            ref_v, (ref_ds, ref_dt) = jax.jit(jax.value_and_grad(fn, argnums=(0, 1)))(s_np, t_np, y_np, w_np)
        with (jax.default_matmul_precision("default"), jax.set_mesh(cpu_mesh),
              nn.logical_axis_rules(DEFAULT_RULES)):
            s_sh = jax.device_put(s_np, NamedSharding(cpu_mesh, P("fsdp", None, None)))
            t_sh = jax.device_put(t_np, NamedSharding(cpu_mesh, P("fsdp", None)))
            y_sh = jax.device_put(y_np, NamedSharding(cpu_mesh, P("fsdp", None)))
            w_sh = jax.device_put(w_np, NamedSharding(cpu_mesh, P("fsdp", None)))
            from jax.core import ShapedArray

            from dew.nn import programs as _programs

            traced_eqs = list(_programs.equations(
                jax.make_jaxpr(jax.value_and_grad(fn, argnums=(0, 1)))(s_sh, t_sh, y_sh, w_sh).jaxpr))
            # Where each device gathers the table: its bf16 table whole, its fp32 gradient scattered.
            gathered = (any(
                eq.primitive.name == "all_gather"
                and isinstance(eq.invars[0].aval, ShapedArray)
                and eq.invars[0].aval.dtype == jnp.bfloat16
                and isinstance(eq.outvars[0].aval, ShapedArray)
                and tuple(eq.outvars[0].aval.shape) == (128, 32)
                for eq in traced_eqs
            ), any(
                eq.primitive.name == "reduce_scatter"
                and isinstance(eq.invars[0].aval, ShapedArray)
                and eq.invars[0].aval.dtype == jnp.float32
                and isinstance(eq.outvars[0].aval, ShapedArray)
                and tuple(eq.outvars[0].aval.shape) == (32, 32)
                for eq in traced_eqs
            ))
            assert gathered == ((True, True) if length == 64 or mode == "fused" else (False, False)), (
                mode, length, gathered)
            got_v, (got_ds, got_dt) = jax.jit(jax.value_and_grad(fn, argnums=(0, 1)))(
                s_sh, t_sh, y_sh, w_sh)
        assert_rows_near(np.asarray([[got_v]], np.float64), np.asarray([[ref_v]], np.float64),
                         f"narrow head {mode} {length} val", scaled=1e-4)
        assert_rows_near(np.asarray(got_ds, np.float64).reshape(-1, 32),
                         np.asarray(ref_ds, np.float64).reshape(-1, 32),
                         f"narrow head {mode} {length} d_states", scaled=2e-2)
        assert_rows_near(np.asarray(got_dt, np.float64), np.asarray(ref_dt, np.float64),
                         f"narrow head {mode} {length} d_table", scaled=1e-4)
