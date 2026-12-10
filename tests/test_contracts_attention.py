"""Float-range and nested-derivative contracts of attention's seams: the fused attention call in forward
mode, its kernels' reverse rules, the paged decode kernel, a head's sinks (ledger 2641; the harness is
tests/contract_support.py)."""

import functools

import jax
import jax.numpy as jnp
import pytest
from arm_arithmetic import ahead_on_the_host
from attention_oracle import plain_merged
from contract_support import (
    EDGES,
    INTERPRETED_REMAT,
    ORDER_SETS,
    REVERSE_ONLY,
    SCALES,
    assert_drawn_contract,
    normal_draw,
)
from reference_error import FEWEST_SEEDS

from dew.nn import attention, kv_cache
from dew.nn.kernels import generation
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra as algebra,
    attention_parallax,
    attention_quantized,
    merged,
)
from dew.nn.kernels.templates.narrowing import narrowing_settled
from dew.nn.sharding import manual_map


def plain_attention(query, key, value):
    """Softmax attention as its formula reads, `[B, S, H, D]` each: every query's logits over every key at
    the width's inverse root, their softmax's weights on the values (none of Dew's attention code)."""
    logits = jnp.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5
    return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(logits, axis=-1), value)


def attention_inputs(salt: int, shape: tuple):
    """One `assert_drawn_contract` builder of a query, key and value of `shape`, their directions at `scale`
    and an output cotangent, `salt` and the two after it keeping its streams apart."""
    def inputs(seed: int, scale: float) -> tuple:
        return (normal_draw([salt, seed], shape, shape, shape, scale=scale),
                normal_draw([salt + 1, seed], shape, shape, shape, scale=scale),
                normal_draw([salt + 2, seed], shape)[0])

    return inputs


@pytest.mark.parametrize(("implementation", "taken"),
                         [("tpu", None), *(("template", taken) for taken in ORDER_SETS)])
def test_a_fused_attention_kernel_holds_every_order(implementation, taken):
    """The template's route (`attention_route._attend`) and splash (`splash._attention`, interpreted off a
    TPU), each differentiated at every order (`derivatives.linear_tangent`, row 2654): every order runs
    (forward mode, reverse mode, higher orders, remat, nested jit, scanned), finite wherever float64 is a
    normal float32 and the plain attention formula is, at queries, keys and values whose products near
    float32's ends; the template's over an order set a case (`ORDER_SETS`: every order in one case held its
    task's resident peak past armada's 10 GiB). Every edge in one case, one function across them, so each
    order's programs are traced and compiled once and every edge runs them
    (`contract_support._mesh_program`; a test's end releases them past its memory budget, conftest.py)."""
    def fused(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, implementation=implementation)

    shape = (1, 128, 2, 64) if implementation == "tpu" else (1, 32, 2, 16)
    for edge, scale in EDGES.items():
        assert_drawn_contract(fused, attention_inputs(2657, shape), scale,
                              f"{implementation} attention {edge}", truth_fn=plain_attention,
                              plain_fn=plain_attention, taking=None if taken is None else ORDER_SETS[taken])


def test_the_paged_decode_kernel_holds_every_order(edge: str | None = None, kernel: str = "gpu_paged"):
    """`kv_cache.gpu_paged` (the Pallas paged decode kernel's value), interpreted off a GPU, and
    `kv_cache.template_paged` (the attention template's decode's, at its pages of 64 keys, on an H100 in the
    GPU flow, tests/test_gpu_attention_kernels.py: Mosaic GPU's interpreter runs its kernel through ordered
    callbacks, which no rematerialization differentiates), the gathered attention's derivatives through
    `derivatives.linear_tangent`: every order runs in the query, the key and value pages and the sinks, finite
    wherever float64 is a normal float32 and the plain formula, one query a row over its row's first `lengths`
    keys gathered from its pages with the sinks in the softmax, is. Runs every edge in one call when `edge`
    is None so each order compiles once across edges."""
    page = 16 if kernel == "gpu_paged" else 64
    # Made on the host: a GPU tier prepare's compile-only GPU computes nothing.
    with ahead_on_the_host(wherever=True):
        table = jnp.asarray([[2, 0], [0, 3]], jnp.int32)
        lengths = jnp.asarray([page + 5, 2 * page], jnp.int32)
    shapes = ((2, 4, 64), (2, 4, page, 64), (2, 4, page, 64), (4,))

    def inputs(seed: int, scale: float) -> tuple:
        # The query, pages and sinks, their directions and the output's cotangent; the template's decode
        # takes 16-bit operands, a bf16 cache's step.
        primals = normal_draw([2660, seed], *shapes, scale=scale)
        direction = normal_draw([2661, seed], *shapes, scale=scale)
        (cotangent,) = normal_draw([2662, seed], shapes[0])
        if kernel == "template_paged":
            # Rounded on the host, as drawn.
            with ahead_on_the_host(wherever=True):
                primals, direction = ((*(x.astype(jnp.bfloat16) for x in drawn[:3]), drawn[3])
                                      for drawn in (primals, direction))
                cotangent = cotangent.astype(jnp.bfloat16)
        return primals, direction, cotangent

    def paged(query, key, value, sinks):
        # Launched per shard as a decode step launches it (`kv_cache.decode_specs`): a kernel takes no axis
        # the partitioner holds.
        def local(query, key, value, lengths, table, sinks):
            return getattr(kv_cache, kernel)(None)(query, key, value, table, lengths, None, sinks)

        specs, out = kv_cache.decode_specs(query.shape, paged=True, sinks=True)
        return manual_map(local, specs, out)(query, key, value, lengths, table, sinks)

    def plain(query, key, value, sinks):
        # Each row's pages in its table's order, `[rows, keys, key heads, D]`, each key head read by two
        # query heads.
        keys, values = (jnp.repeat(jnp.moveaxis(pool[:, table], 0, 3).reshape(2, 2 * page, 2, 64), 2, axis=2)
                        for pool in (key, value))
        logits = jnp.einsum("rhd,rkhd->rhk", query, keys) * 64 ** -0.5
        logits = jnp.where(jnp.arange(keys.shape[1]) < lengths[:, None, None], logits, -jnp.inf)
        sunk = jnp.broadcast_to(sinks[None, :, None], (2, 4, 1))
        weights = jax.nn.softmax(jnp.concatenate([logits, sunk], axis=-1), axis=-1)[..., :-1]
        return jnp.einsum("rhk,rkhd->rhd", weights, values)

    # Declared seed count so prepared GPU-tier runs (`test_gpu_attention_kernels.py`'s `template_paged` cell)
    # never call `seeds_for` under `COMPILED` (row 9656).
    for edge_name in (EDGES if edge is None else (edge,)):
        assert_drawn_contract(paged, inputs, SCALES[edge_name],
                              f"the paged decode kernel {edge_name} {kernel}",
                              truth_fn=plain, plain_fn=plain, seeds=8)


_ORDER_LIST = tuple(ORDER_SETS)
_ORDER_PAIRS = [_ORDER_LIST[i:i + 2] for i in range(0, len(_ORDER_LIST), 2)]


@pytest.mark.parametrize("taken_pair", _ORDER_PAIRS, ids=["+".join(pair) for pair in _ORDER_PAIRS])
def test_a_padded_merges_derivatives_are_the_laws(taken_pair):
    """`merged.merged_padded` (a split decode step's slices merged where its launch wrote them; its value one
    launch on a GPU, its tangent the law's path's, a custom JVP): every order runs, finite wherever float64
    is a normal float32 and the plain merge (`attention_oracle.plain_merged`, independent of the law) is, at
    padded outputs and maxima near float32's ends, two slices' totals drawn positive, the plain merge its
    truth; paired order sets share `plain_merged` and tracing caches while staying well under the cap."""
    spec = algebra.finished_form(algebra.Forward("full", 3, ids=False, scale=1.0, natural=True))

    def inputs(seed: int, scale: float) -> tuple:
        # Two slices' padded outputs (three rows of which two are queries, 12 columns of which 8 are its
        # width) and maxima at `scale`, totals drawn positive, their directions and a cotangent.
        padded, maxima, totals = normal_draw([7124, seed], (1, 2, 3, 1, 12), (1, 1, 2, 3), (1, 1, 2, 3),
                                             scale=scale)
        direction = normal_draw([7125, seed], (1, 2, 3, 1, 12), (1, 2, 1, 2, 3), scale=scale)
        (cotangent,) = normal_draw([7126, seed], (1, 2, 1, 8))
        return (padded, jnp.stack([maxima, jnp.abs(totals)], axis=1)), direction, cotangent

    def merge(padded, stacked):
        return merged.merged_padded(spec, padded, stacked, queries=2, width=8).acc

    plain = functools.partial(plain_merged, rate=1.0, queries=2, width=8)
    taking = tuple(order for taken in taken_pair for order in ORDER_SETS[taken])
    for edge, scale in EDGES.items():
        assert_drawn_contract(merge, inputs, scale, f"a padded merge {edge} ({'+'.join(taken_pair)})",
                              truth_fn=plain, plain_fn=plain, seeds=FEWEST_SEEDS, taking=taking)


# The interpreter's remat orders apart: no CPU takes them (`INTERPRETED_REMAT`).
_SPARSE_ORDERS = tuple(taken for taken, orders in ORDER_SETS.items() if set(orders) - set(INTERPRETED_REMAT))
_SPARSE_PAIRS = [_SPARSE_ORDERS[i:i + 2] for i in range(0, len(_SPARSE_ORDERS), 2)]


@pytest.mark.parametrize("taken_pair", _SPARSE_PAIRS, ids=["+".join(pair) for pair in _SPARSE_PAIRS])
def test_the_sparse_latent_kernel_holds_every_order(taken_pair):
    """`sparse_selection.templated_context` (the attention template's decode over each query's selected
    latents, its value, interpreted off a GPU), the blocked XLA path's derivatives through
    `derivatives.linear_tangent`: every order runs in the absorbed queries, the rope queries, the latents and
    the rope heads, finite wherever float64 is a normal float32 and the plain formula, each query's softmax
    over its selected latents and rope heads, is; a slot naming no key reads nothing. Paired order sets share
    tracing and plain-reference compiles across edges."""
    from dew.nn import sparse_selection

    shapes = ((1, 3, 2, 32), (1, 3, 2, 32), (1, 3, 32), (1, 3, 32))
    selected = jnp.asarray([[[0, -1], [1, 0], [2, 0]]], jnp.int32)
    scale = 64 ** -0.5

    def inputs(seed, size: float) -> tuple:
        # The operands, their directions and the context's cotangent from `seed`, bf16: the template's
        # decode reads 16-bit latents.
        primals, direction = (tuple(x.astype(jnp.bfloat16)
                                    for x in normal_draw([tag, seed], *shapes, scale=size))
                              for tag in (9023, 9024))
        (cotangent,) = normal_draw([9025, seed], (1, 3, 2, 32))
        return primals, direction, cotangent.astype(jnp.bfloat16)

    def sparse(absorbed, query_rot, latent, rot):
        return sparse_selection.templated_context(scale, None, 4)(absorbed, query_rot, latent, rot,
                                                                  selected)

    def plain(absorbed, query_rot, latent, rot):
        at = jnp.maximum(selected, 0)
        keys, rots = (jax.vmap(lambda rows, where: rows[where])(table, at) for table in (latent, rot))
        logits = (jnp.einsum("bqhr,bqkr->bqhk", absorbed, keys)
                  + jnp.einsum("bqhp,bqkp->bqhk", query_rot, rots)) * scale
        logits = jnp.where(selected[:, :, None, :] >= 0, logits, -jnp.inf)
        return jnp.einsum("bqhk,bqkr->bqhr", jax.nn.softmax(logits, axis=-1), keys)

    taking = tuple(order for taken in taken_pair for order in ORDER_SETS[taken])
    with generation.assumed("sm80"):
        for edge, size in EDGES.items():
            assert_drawn_contract(sparse, inputs, size,
                                  f"the sparse latent kernel {edge} ({'+'.join(taken_pair)})",
                                  truth_fn=plain, plain_fn=plain, seeds=8, taking=taking)


def plain_parallax(query, second, key, second_key, value):
    """Parallax written plainly (`attention_parallax`'s docstring): the softmax's weights each taken by
    `1 + c - t`, `t` the second products, `c` their mean under the weights."""
    logits = jnp.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5
    weights = jax.nn.softmax(logits, axis=-1)
    seconds = jnp.einsum("bqhd,bkhd->bhqk", second, second_key)
    mean = jnp.sum(weights * seconds, axis=-1, keepdims=True)
    return jnp.einsum("bhqk,bkhd->bqhd", weights * (1 + mean - seconds), value)


def test_parallax_holds_every_order():
    """Parallax (`attention_parallax.attend`: its forward and first derivative its key tiles' walks, every
    higher order its reference's in XLA): every order runs, finite wherever float64 is a normal float32 and
    the plain formula is, at queries, keys and values whose products near float32's ends."""
    shape = (1, 16, 2, 16)
    spans = template.spans(16, 16, 1)

    def inputs(seed: int, scale: float) -> tuple:
        return (normal_draw([13690, seed], *(shape,) * 5, scale=scale),
                normal_draw([13691, seed], *(shape,) * 5, scale=scale),
                normal_draw([13692, seed], shape)[0])

    def parallax(query, second, key, second_key, value):
        return attention_parallax.attend(query, second, key, second_key, value, spans)

    for edge, scale in EDGES.items():
        assert_drawn_contract(parallax, inputs, scale, f"parallax {edge}", truth_fn=plain_parallax,
                              plain_fn=plain_parallax)


def plain_scores(query, key):
    """jax.nn's form written plainly: the queries' products with the keys, then 1/sqrt(D)."""
    return jnp.einsum("bqd,bkd->bqk", query, key) * query.shape[-1] ** -0.5


def test_a_fused_attention_call_in_forward_mode_holds_every_order():
    """`attention.forward_differentiable` (a fused call under `forward_mode_attention`: the template's value,
    the reference path's tangent, a custom JVP): every order runs, finite wherever float64 is a normal
    float32 and the plain attention formula is, at queries, keys and values whose products near float32's
    ends."""
    def fused(query, key, value):
        return attention.forward_differentiable(
            lambda q, k, v: attention.scaled_dot_product_attention(q, k, v, implementation="template"),
            lambda q, k, v: attention.scaled_dot_product_attention(q, k, v, implementation="reference"),
            query, key, value)

    for edge, scale in EDGES.items():
        assert_drawn_contract(fused, attention_inputs(2654, (1, 16, 2, 16)), scale,
                              f"a fused call in forward mode {edge}", truth_fn=plain_attention,
                              plain_fn=plain_attention)


def test_a_heads_sinks_hold_every_order():
    """`template.sinks`' spread of each head's sink over its batch rows and queries (reverse mode one
    compensated sum, row 4524): every order runs, finite wherever float64 is a normal float32 and the plain
    broadcast is."""
    def inputs(seed: int, scale: float) -> tuple:
        return (normal_draw([4524, seed], (3,), scale=scale),
                normal_draw([4525, seed], (3,), scale=scale),
                normal_draw([4526, seed], (2, 3, 5))[0])

    def plain(values):
        return jnp.broadcast_to(values[None, :, None], (2, 3, 5))

    def sinks(values):
        return template.sinks(values, 2, 5, 4).m

    for edge, scale in EDGES.items():
        assert_drawn_contract(sinks, inputs, scale, f"a head's sinks {edge}", plain_fn=plain)


def test_a_quantized_attention_holds_its_reverse_orders():
    """A quantized model's attention on the template (`attention_quantized.attend`, row 4858), a reverse-only
    custom derivative: its primal and its straight-through reverse derivative run, finite wherever float64
    is a normal float32 and the plain attention formula is, at queries, keys and values whose products near
    float32's ends, over a causal call. Its other orders do not run (`REVERSE_ONLY`)."""
    spans = template.spans(32, 32, 1, causal=True)

    def plain(query, key, value):
        causal = jnp.tril(jnp.ones((32, 32), bool))
        logits = jnp.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5
        return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(jnp.where(causal, logits, -jnp.inf), axis=-1),
                          value)

    def quantized(query, key, value):
        return attention_quantized.attend(query, key, value, spans, template.Hooks())

    for edge, scale in EDGES.items():
        assert_drawn_contract(quantized, attention_inputs(4858, (1, 32, 2, 16)), scale,
                              f"quantized attention {edge}", truth_fn=plain, plain_fn=plain,
                              without=REVERSE_ONLY)


def test_the_narrowing_settle_holds_every_order():
    """`narrowing.narrowing_settled` (a surrogate whose derivative is its quotient's on every entry): every
    order finite wherever float64 is a normal float32 and the plain quotient is, the quotient's own, over
    drawn fp32 quotients of sums over a divisor of 3/2 as an fp16 output narrows them."""
    divisor = jnp.full((9,), 1.5, jnp.float32)

    def settled(out):
        return narrowing_settled(out, out * divisor, divisor, jnp.float16)

    def plain(out):
        return out

    def inputs(seed, scale):
        """A seed's quotients and their direction at `scale`, and its cotangent."""
        (out, along, cotangent) = normal_draw(seed, (9,), (9,), (9,), scale=scale)
        return (out,), (along,), cotangent

    for edge, scale in EDGES.items():
        assert_drawn_contract(settled, inputs, scale, f"the narrowing settle {edge}", truth_fn=plain,
                              plain_fn=plain)


def test_a_giant_heads_clip_holds_every_order():
    """A head's clip (`attention_terms.clipped`, its giant heads' declared tangent rule `_giant`) holds every
    derivative order finite against float64 truth and the plain formula `x * min(t / (|x| + eps), 1)`
    across float32's exponent edges (`EDGES`), heads past the bound where the plain formula's squares
    overflow among them (row 13137)."""
    from contract_support import assert_contract

    from dew.nn.attention_terms import clipped

    def plain(x):
        return x * jnp.minimum(8.0 / (jnp.sqrt(jnp.sum(jnp.square(x), axis=-1, keepdims=True)) + 1e-6), 1)

    def clip(x):
        # One function across the edges, so each order's programs compile once and every edge runs them
        # (`contract_support._mesh_program`, held by function: a lambda an edge traced and compiled anew).
        return clipped(x, 8.0, 1e-6)

    x, direction, cotangent = normal_draw(13137, (4, 8), (4, 8), (4, 8))
    for edge, scale in {**EDGES, "past the bound": 2.0 ** 64}.items():
        assert_contract(clip, (x * scale,), (direction * scale,), cotangent, f"a head's clip {edge}",
                        plain_fn=plain)


def test_jax_nns_range_safe_form_holds_every_order():
    """jax.nn's form range-safe as the template takes it (`attention.range_safe`, the reference path's and
    MSA's teacher's logits: the query's power of two before its products, a declared tangent at the whole
    scale): every order runs, finite wherever float64 is a normal float32 and the plain formula is, at
    queries and keys whose products near float32's ends."""
    from dew.nn.attention import reference_scores

    shape = (1, 8, 16)

    def inputs(seed: int, scale: float) -> tuple:
        return (normal_draw([13731, seed], shape, shape, scale=scale),
                normal_draw([13732, seed], shape, shape, scale=scale),
                normal_draw([13733, seed], (1, 8, 8))[0])

    def scores(query, key):
        return reference_scores(query, key, "bqd,bkd->bqk", scale_logits=True)

    for edge, scale in EDGES.items():
        assert_drawn_contract(scores, inputs, scale, f"jax.nn's range-safe form {edge}",
                              truth_fn=plain_scores, plain_fn=plain_scores)

    # First- and fixed-direction second-order forward derivatives match jax.nn's sum-before-scale grouping
    # bit for bit where finite (non-power-of-two scale 1 / sqrt(32)), while an extreme second-order tangent
    # whose first-order primal was finite still meets the range-safe rule instead of differentiating the raw
    # arm into -inf.
    from dew.nn.attention import scored

    def unguarded(query, key):
        return scored("bqd,bkd->bqk", query, key, precision=None, dtype=query.dtype, scale_logits=True,
                      safe=False)

    q, k = normal_draw([14102, 0], (1, 8, 32), (1, 8, 32))
    dq, dk = normal_draw([14102, 1], (1, 8, 32), (1, 8, 32))
    tq, tk = normal_draw([14102, 2], (1, 8, 32), (1, 8, 32))
    assert bool(jnp.array_equal(
        jax.jit(lambda a, b, da, db: jax.jvp(scores, (a, b), (da, db))[1])(q, k, dq, dk),
        jax.jit(lambda a, b, da, db: jax.jvp(unguarded, (a, b), (da, db))[1])(q, k, dq, dk)))
    assert bool(jnp.array_equal(
        jax.jit(lambda a, b, da, db, ta, tb: jax.jvp(
            lambda x, y: jax.jvp(scores, (x, y), (da, db))[1],
            (a, b), (ta, tb))[1])(q, k, dq, dk, tq, tk),
        jax.jit(lambda a, b, da, db, ta, tb: jax.jvp(
            lambda x, y: jax.jvp(unguarded, (x, y), (da, db))[1],
            (a, b), (ta, tb))[1])(q, k, dq, dk, tq, tk)))
    # Reverse over forward through the bilinear surrogate matches the unguarded form on finite draws.
    (ct,) = normal_draw([14102, 3], (1, 8, 8))
    grad_safe = jax.jit(jax.grad(
        lambda a, b: jnp.sum(jax.jvp(scores, (a, b), (dq, dk))[1] * ct), argnums=(0, 1)))(q, k)
    grad_plain = jax.jit(jax.grad(
        lambda a, b: jnp.sum(jax.jvp(unguarded, (a, b), (dq, dk))[1] * ct), argnums=(0, 1)))(q, k)
    assert all(bool(jnp.array_equal(a, b)) for a, b in zip(grad_safe, grad_plain, strict=True))
    # Extreme second order: finite first-order tangent (-2^125) moved along query 2^127 against key tangent
    # -4 at width 16 (scale 1/4) gives -2^127 (finite), not -inf.
    zeros = jnp.zeros((1, 1, 16), jnp.float32)
    eq = jnp.full((1, 1, 16), 2.0 ** 125, jnp.float32)
    ek = jnp.ones((1, 1, 16), jnp.float32)
    edk = jnp.concatenate([jnp.full((1, 1, 1), -4.0, jnp.float32), jnp.zeros((1, 1, 15), jnp.float32)],
                          axis=-1)
    etq = jnp.concatenate([jnp.full((1, 1, 1), 2.0 ** 127, jnp.float32), jnp.zeros((1, 1, 15), jnp.float32)],
                          axis=-1)
    second = jax.jvp(lambda a, b: jax.jvp(scores, (a, b), (zeros, edk))[1], (eq, ek), (etq, zeros))[1]
    assert bool(jnp.array_equal(second, jnp.full((1, 1, 1), -(2.0 ** 127), jnp.float32)))
