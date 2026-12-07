"""Compile-point region recognition (`dew.algebra.recognize`, docs/design/algebra.md §2), split out of
`tests/test_algebra_fusion.py` so each file prepares well under the GPU tier's train bound (row 12643):
plain-program attention, norms, SwiGLU recognition, barrier refusals, and unwritten-region reporting."""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_algebra_fusion import ran

from dew.nn.kernels import generation


def jax_attention(*, causal: bool):
    """jax.nn's attention as a plain program writes it (its XLA form)."""
    def attend(q, k, v):
        return jax.nn.dot_product_attention(q, k, v, is_causal=causal, implementation="xla")
    return attend


def flax_attention(*, causal: bool, wide: bool = True):
    """Flax's attention as a Flax model writes it, its causal mask built from the rows, its softmax in
    float32 where `wide` (`force_fp32_for_softmax`, the kernels' arithmetic) and Flax's default, the
    operands' dtype, else."""
    from flax import linen as nn

    def attend(q, k, v):
        mask = nn.make_causal_mask(jnp.ones(q.shape[:2])) if causal else None
        return nn.dot_product_attention(q, k, v, mask=mask, force_fp32_for_softmax=wide)
    return attend


SPELLINGS = {"jax.nn causal, grouped": (jax_attention(causal=True), 2, True),
             "jax.nn, grouped": (jax_attention(causal=False), 2, False)}
"""Each plain program's attention, its key heads over 4 query heads, and whether it is causal."""

FLAX_SPELLINGS = {"softmax in bfloat16": False, "probabilities in float32": True}
"""Flax's attention, its softmax in its operands' bfloat16 (Flax's default) or in float32
(`force_fp32_for_softmax`), each different arithmetic from Dew's call: the one a softmax no kernel of Dew's
takes, the other the float32 probabilities carried into the value product unrounded (row 4860)."""


def _routes(choice: str, trace) -> list[str]:
    """The kernels the routes of `choice` that `trace()` reports name."""
    with generation.routes() as found:
        trace()
    return [route.kernel for route in found if route.choice == choice]


@pytest.mark.parametrize("spelling", list(SPELLINGS))
def test_a_plain_programs_attention_runs_dews_kernel_through_dew_jit(spelling):
    """A plain JAX or Flax program's softmax attention (`dew.algebra.recognize`) compiled through
    `dew.jit` on an H100 runs the kernels Dew's own attention call routes to (`scaled_dot_product_attention`,
    or the template a call names), where the program as written runs XLA's; on this host, its output and
    gradients under the template (its portable mainloop) on par with the program as written (check 1)."""
    from attention_oracle import attention_on_par, kept
    from contract_support import normal_drawn

    import dew
    from dew.algebra.recognize import KEPT
    from dew.nn.attention import scaled_dot_product_attention

    attend, key_heads, causal = SPELLINGS[spelling]
    shapes = (jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.bfloat16),
              *(jax.ShapeDtypeStruct((2, 128, key_heads, 64), jnp.bfloat16),) * 2)
    recognized = dew.jit(attend)

    def own(q, k, v):
        return scaled_dot_product_attention(q, k, v, scale_logits=True, causal=causal)

    with generation.assumed("sm90"):
        assert not _routes("attention", lambda: jax.jit(attend).trace(*shapes))
        expected = {kernel for kernel in _routes("attention", lambda: jax.jit(own).trace(*shapes))
                    if kernel not in KEPT}
        assert expected and set(_routes("attention", lambda: recognized.trace(*shapes))) == expected
        with generation.chosen(attention="template"):
            assert "template" in _routes("attention", lambda: recognized.trace(*shapes))
    q = (1, 16, 4, 32)
    kv = (1, 16, key_heads, 32)
    draw = normal_drawn(37, q, kv, kv, q, dtype=jnp.bfloat16)
    with generation.chosen(attention="template"):
        attention_on_par(recognized, attend, draw, f"dew.jit {spelling}", keep=kept(16, 16, causal=causal))


def input_mask(q, k):
    """A mask drawn from the queries, `[B, H, Q, K]`: each query row keeps every key where its first entry is
    positive, none else."""
    rows = (q[..., :1] > 0).transpose(0, 2, 1, 3)
    return jnp.broadcast_to(rows, (q.shape[0], q.shape[2], q.shape[1], k.shape[1]))


def input_bias(q, k):
    """A bias drawn from the queries, `[B, H, Q, K]`: a query row's first entry over every key."""
    rows = (q[..., 0] * 0.25).transpose(0, 2, 1)[..., None]
    return jnp.broadcast_to(rows, (q.shape[0], q.shape[2], q.shape[1], k.shape[1])).astype(q.dtype)


def _wide(x):
    """The dtype a plain program computes `x`'s logits or statistics in: float32 over bfloat16 or float32
    operands, as its author writes it, and the operands' own where they are wider, so the program run on
    float64 operands is its float64 truth and no second fp32 run."""
    return jnp.promote_types(x.dtype, jnp.float32)


SOFTCAP = 50.0


def softcapped_attention(q, k, v):
    """Gemma 2's attention as a plain program writes it: scaled logits softcapped at 50, causal."""
    logits = jnp.einsum("bqhd,bkhd->bhqk", q, k, preferred_element_type=_wide(q)) * q.shape[-1] ** -0.5
    logits = SOFTCAP * jnp.tanh(logits / SOFTCAP)
    causal = jnp.tril(jnp.ones((q.shape[1], k.shape[1]), bool))
    weights = jax.nn.softmax(jnp.where(causal, logits, -jnp.inf), axis=-1).astype(v.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, v)


JAX_FILL = -0.7 * float(jnp.finfo(jnp.float32).max)
"""jax.nn's fill for masked logits (its `_get_large_negative` at float32)."""


def keyed_mask(q, k):
    """`input_mask` with every query row keeping its first key: no row wholly masked."""
    return input_mask(q, k).at[..., 0].set(True)


def masked_attention(mask):
    """Attention written out over `mask(q, k)`, its masked logits -inf: a row the mask leaves no key is
    NaN."""
    def attend(q, k, v):
        logits = jnp.einsum("bqhd,bkhd->bhqk", q, k, preferred_element_type=_wide(q)) * q.shape[-1] ** -0.5
        weights = jax.nn.softmax(jnp.where(mask(q, k), logits, -jnp.inf), axis=-1).astype(v.dtype)
        return jnp.einsum("bhqk,bkhd->bqhd", weights, v)
    return attend


def jax_nn_written(*, mask=None, bias=None, scale=1, causal=False, window=None):
    """`jax.nn.dot_product_attention` under those arguments, written out at its operands' width: its logits
    scaled (`scale` times the default), biased, then filled with jax.nn's large negative (`JAX_FILL`)
    wherever the mask of the inputs, causality or a local window of `window` keys back drops a key. jax.nn's
    own runs its softmax in float32 whatever its operands' (`_dot_product_attention_core`), so on float64
    operands it is a second fp32 run and no truth of itself; this is the function it computes."""
    def attend(q, k, v):
        logits = jnp.einsum("bqhd,bkhd->bhqk", q, k, preferred_element_type=_wide(q))
        logits = logits * q.shape[-1] ** -0.5 * scale
        if bias is not None:
            logits = logits + bias(q, k)
        kept = jnp.ones(logits.shape, bool) if mask is None else mask(q, k)
        rows, keys = jnp.arange(q.shape[1])[:, None], jnp.arange(k.shape[1])[None, :]
        if causal:
            kept &= keys <= rows
        if window is not None:
            kept &= rows <= keys + window
        weights = jax.nn.softmax(jnp.where(kept, logits, JAX_FILL), axis=-1).astype(v.dtype)
        return jnp.einsum("bhqk,bkhd->bqhd", weights, v)
    return attend


WINDOW = 16
"""The causal window's keys a query sees, itself among them (jax.nn's lookback of WINDOW - 1): one width its
program, Dew's call and the oracle's keep set read."""

FORMS = {
    "a mask of its inputs": (
        lambda q, k, v: jax.nn.dot_product_attention(q, k, v, mask=input_mask(q, k), implementation="xla"),
        lambda q, k, v: {"mask": input_mask(q, k), "mask_fill": JAX_FILL}, jax_nn_written(mask=input_mask),
        frozenset()),
    "a mask of its inputs filled with -inf": (
        masked_attention(keyed_mask), lambda q, k, v: {"mask": keyed_mask(q, k), "mask_fill": -jnp.inf},
        masked_attention(keyed_mask), frozenset()),
    "a bias of its inputs": (
        lambda q, k, v: jax.nn.dot_product_attention(q, k, v, bias=input_bias(q, k), implementation="xla"),
        lambda q, k, v: {"bias": input_bias(q, k)}, jax_nn_written(bias=input_bias),
        frozenset({"template", "inference"})),
    "twice the default scale": (
        lambda q, k, v: jax.nn.dot_product_attention(q, k, v, scale=2 * q.shape[-1] ** -0.5,
                                                     implementation="xla"),
        None, jax_nn_written(scale=2), frozenset()),
    "a causal window": (
        lambda q, k, v: jax.nn.dot_product_attention(q, k, v, is_causal=True,
                                                     local_window_size=(WINDOW - 1, 0), implementation="xla"),
        lambda q, k, v: {"causal": True, "sliding_window": WINDOW, "mask_fill": JAX_FILL},
        jax_nn_written(causal=True, window=WINDOW - 1), None),
    "a softcap": (softcapped_attention,
                  lambda q, k, v: {"causal": True, "softcap": SOFTCAP, "mask_fill": -jnp.inf},
                  softcapped_attention, None),
}
"""Each plain program's attention under a form beside the default scale and a causal mask, the arguments
Dew's own attention takes for it, its fill the program's (None where no call of Dew's computes it: a scale
other than the default is another constant, which the compile point keeps as written), the program whose
run on float64 operands is its truth (itself where it is written at its operands' width, jax.nn's written
out, `jax_nn_written`, where it is jax.nn's), and the kernels of Dew's own (none of `recognize.KEPT`) that
read each row of the form's call as its program does, None where every one does. The masks leave rows
partly masked (a window, causality, -inf's mask) and wholly masked (jax.nn's mask, uniform rows under its
finite fill); a row -inf masks wholly is NaN, as written, which check 1 does not compare. A mask of the
inputs can hide a row wholly: the program reads it as its fill makes it (jax.nn's finite fill, its values'
mean; -inf, NaN), the template's masked walk, FlashAttention and cuDNN zero. A bias of the inputs can put
-inf on a row's every key, NaN as written: the template reads it NaN (row 14116), and so the inference
route, its forward the template's and its derivatives xla's softmax op for op; FlashAttention and cuDNN
zero. A causal window or causality over as many queries as keys hides no row, every key a row sees a finite
logit."""


@pytest.mark.parametrize("form", list(FORMS))
def test_a_plain_programs_attention_under_each_form_runs_the_kernel_dews_own_call_takes(form):
    """A plain program's attention under a mask (filled as jax.nn fills it, or with -inf) or a bias it draws
    from its inputs, a causal window or a softcap, compiled through `dew.jit` on an H100, runs the kernel
    Dew's own attention call under those arguments routes to where that reads each row as the program does
    (`FORMS`' keepers; none where it is XLA's or reads a row of no mass otherwise), and under a scale no
    call of Dew's takes runs as written, XLA's; on this host, under the template, its output and gradients on
    par with the program as written (check 1)."""
    from attention_oracle import attention_on_par, kept
    from contract_support import normal_drawn

    import dew
    from dew.algebra.recognize import KEPT
    from dew.nn.attention import scaled_dot_product_attention

    attend, arguments, exact, keepers = FORMS[form]
    shapes = (jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.bfloat16),) * 3
    recognized = dew.jit(attend)

    def own(q, k, v):
        return scaled_dot_product_attention(q, k, v, scale_logits=True, **arguments(q, k, v))

    with generation.assumed("sm90"):
        assert not _routes("attention", lambda: jax.jit(attend).trace(*shapes))
        expected = [] if arguments is None else [kernel for kernel in _routes(
            "attention", lambda: jax.jit(own).trace(*shapes))
            if kernel not in KEPT and (keepers is None or kernel in keepers)]
        assert set(_routes("attention", lambda: recognized.trace(*shapes))) == set(expected)
    drawn = (1, 32 if form == "a causal window" else 16, 1, 32)
    draw = normal_drawn(41, *(drawn,) * 4, dtype=jnp.bfloat16)
    # The draw's rows by its declared shape, no draw computed: a GPU tier part's prepare computes nothing on
    # its compile-only device (testing.md, GPU landing).
    queries = keys = drawn[1]
    # Size the structured masks' singleton rows by the terms the fast backward subtracts (dP and D),
    # not by the written softmax's already-cancelled gradient. The causal window's finite fill contributes
    # no weight on these draws.
    if form == "a softcap":
        oracle = {"keep": kept(queries, keys, causal=True), "softcap": SOFTCAP}
    elif form == "a causal window":
        oracle = {"keep": kept(queries, keys, causal=True, sliding_window=WINDOW)}
    else:
        oracle = {"truth": lambda *x: exact(*(a.astype(jnp.float64) for a in x))}
    with generation.chosen(attention="template"):
        attention_on_par(recognized, attend, draw, f"dew.jit {form}", **oracle)

def massless_bias(q, k):
    """`input_bias` with its first query's row -inf at every key: an unmasked row of no mass."""
    return input_bias(q, k).at[:, :, 0, :].set(-jnp.inf)


def biased_without_mass(q, k, v):
    """jax.nn's attention under `massless_bias`, unmasked: its first query's rows read NaN, as written."""
    return jax.nn.dot_product_attention(q, k, v, bias=massless_bias(q, k), implementation="xla")


def test_a_plain_programs_row_of_no_mass_reads_as_written_under_the_pass():
    """A plain program's attention whose bias is -inf on every key of a row, unmasked (`biased_without_mass`):
    on an H100 whose call names the template, which reads such a row NaN as the program does (row 14116),
    `dew.jit` writes it as Dew's call, and on this host computes NaN exactly where the program does."""
    from contract_support import normal_drawn

    import dew

    shapes = (jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.bfloat16),) * 3
    with generation.assumed("sm90"), generation.chosen(attention="template"):
        assert "template" in _routes("attention", lambda: dew.jit(biased_without_mass).trace(*shapes))
    q, k, v = normal_drawn(43, *((2, 64, 4, 32),) * 3, dtype=jnp.bfloat16)(0)
    written = np.isnan(np.asarray(biased_without_mass(q, k, v), np.float32))
    with generation.chosen(attention="template"):
        rewritten = np.isnan(np.asarray(dew.jit(biased_without_mass)(q, k, v), np.float32))
    assert written[:, 0].all() and not written[:, 1:].any()
    np.testing.assert_array_equal(rewritten, written)


def windowed_without_fill(q, k, v):
    """A causal window of WINDOW keys written out over the queries and keys as they come (each query `i` the
    keys `i - WINDOW < j <= i`), its hidden logits -inf: a row its window passes every key of NaN, as
    written."""
    logits = jnp.einsum("bqhd,bkhd->bhqk", q, k, preferred_element_type=_wide(q)) * q.shape[-1] ** -0.5
    rows, keys = jnp.arange(q.shape[1])[:, None], jnp.arange(k.shape[1])[None, :]
    weights = jax.nn.softmax(jnp.where((keys <= rows) & (rows < keys + WINDOW), logits, -jnp.inf),
                             axis=-1).astype(v.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, v)


@pytest.mark.parametrize(("queries", "taken"), [(65, True), (79, True), (80, False), (96, False)])
def test_a_window_over_more_queries_than_keys_runs_the_template_where_every_row_sees_a_key(queries, taken):
    """`windowed_without_fill` over 64 keys, traced with a compile-only H100 the default device (a prepare's
    trace, where no array can be placed) and the template named: up to 79 queries (the last, 78, seeing keys
    63 and none past) take the template, and on this host its output and gradients are on par with the
    program as written (check 1, the keys each query keeps); from 80, whose rows past 78 see no key and read
    NaN as written where the template's read zero, they run as written, NaN exactly where the program is."""
    from attention_oracle import attention_on_par, kept
    from contract_support import normal_drawn

    import dew

    keys, width = 64, 32
    q_shape, kv_shape = (1, queries, 1, width), (1, keys, 1, width)
    shapes = tuple(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in (q_shape, kv_shape, kv_shape))
    recognized = dew.jit(windowed_without_fill)
    (gpu,) = generation.compile_only_gpus("sm90", 1)
    with jax.default_device(gpu), generation.chosen(attention="template"):
        routes = _routes("attention", lambda: recognized.trace(*shapes))
    assert ("template" in routes) == taken
    if taken:
        draw = normal_drawn(47, q_shape, kv_shape, kv_shape, q_shape, dtype=jnp.bfloat16)
        with generation.chosen(attention="template"):
            attention_on_par(recognized, windowed_without_fill, draw,
                             f"dew.jit {queries} queries' window", keep=kept(queries, keys, causal=True,
                                                                              sliding_window=WINDOW))
        return
    q, k, v = normal_drawn(47, q_shape, kv_shape, kv_shape, dtype=jnp.bfloat16)(0)
    written = np.isnan(np.asarray(windowed_without_fill(q, k, v), np.float32))
    with generation.chosen(attention="template"):
        rewritten = np.isnan(np.asarray(recognized(q, k, v), np.float32))
    assert written[:, keys + WINDOW - 1:].all() and not written[:, :keys + WINDOW - 1].any()
    np.testing.assert_array_equal(rewritten, written)


def _kernels_taken(trace) -> list[str]:
    """The attention kernels `trace()` writes calls of: its routes', or the GPU's this host refuses to write
    (`Unlowerable`); none where the program runs as written."""
    from dew.nn.kernels.selection import Unlowerable

    try:
        return _routes("attention", trace)
    except Unlowerable as unlowered:
        return [unlowered.kernel]


@pytest.mark.parametrize(("form", "queries"), [("unmasked", 64), ("a causal window", 72)])
def test_a_plain_programs_attention_differentiated_forward_takes_no_reverse_only_kernel(form, queries):
    """`jax.jvp` of one retained `dew.jit(program)` over 64 keys, traced for any H100 whose call names cuDNN
    (`generation.assumed`'s portable target, where cuDNN does not lower), which defines its reverse-mode
    derivative alone (`attention_kernels.reverse_only`): the program is rewritten as it traces, a forward-mode
    derivative taken past it, so cuDNN takes no call of it and its JVP traces as the program's as written does
    (train 1515's P8-F1; 72 queries over a causal window the rectangular case), before and after the same jit
    is traced under `forward_mode_attention`, where Dew's call supplies cuDNN's JVP and takes it, and at its
    compile point (`trace`), past which nothing differentiates; and of a `dew.jit` around a `jax.jit` of the
    program its own compile point's program shares, after that compile point."""
    import dew
    from dew.nn.attention import forward_mode_attention

    program = unbiased if form == "unmasked" else FORMS[form][0]
    shapes = (jax.ShapeDtypeStruct((2, queries, 4, 64), jnp.bfloat16),
              *(jax.ShapeDtypeStruct((2, 64, 4, 64), jnp.bfloat16),) * 2)

    def forward_of(jitted):
        def traced():
            return jax.make_jaxpr(lambda q, k, v: jax.jvp(jitted, (q, k, v), (q, k, v)))(*shapes)
        return traced

    with generation.assumed("sm90", portable=True), generation.chosen(attention="cudnn"):
        held = dew.jit(program)
        taken = [_kernels_taken(forward_of(held))]
        with forward_mode_attention():
            taken.append(_kernels_taken(forward_of(held)))
        taken += [_kernels_taken(forward_of(held)), _kernels_taken(lambda: held.trace(*shapes)),
                  _kernels_taken(forward_of(held))]
        inner = jax.jit(program)
        shared = dew.jit(lambda q, k, v: inner(q, k, v))
        taken += [_kernels_taken(lambda: shared.trace(*shapes)), _kernels_taken(forward_of(shared))]
    assert taken == [[], ["cudnn"], [], ["cudnn"], [], ["cudnn"], []]


def a_plain_programs_forward_mode_attention_on_cudnn_is_on_par() -> None:
    """On this GPU, its calls naming cuDNN: `jax.jvp` of a retained `dew.jit(unbiased)` in both orders, and of
    a `dew.jit` around a `jax.jit(unbiased)` whose compile point's program ran first, outside
    `forward_mode_attention` (the program as written, cuDNN taking none of it) and inside it (cuDNN's value,
    the reference's JVP): its primal and tangent on par with the written program's JVP (check 1; train 1515's
    P8-F1, cuDNN loading on no CPU host)."""
    from contract_support import normal_drawn
    from reference_error import assert_as_exact

    import dew
    from dew.nn.attention import forward_mode_attention
    from dew.parity import FEWEST_SEEDS

    draw = normal_drawn(1515, *((2, 64, 4, 64),) * 6, dtype=jnp.bfloat16)

    def written(q, k, v, dq, dk, dv):
        return jax.jvp(unbiased, (q, k, v), (dq, dk, dv))

    def truth(*arrays):
        # jax.nn's softmax runs in float32 whatever its operands': the function written out at float64.
        wide = [array.astype(jnp.float64) for array in arrays]
        return jax.jvp(jax_nn_written(), tuple(wide[:3]), tuple(wide[3:]))

    inner = jax.jit(unbiased)
    shared = dew.jit(lambda q, k, v: inner(q, k, v))
    with generation.chosen(attention="cudnn"):
        shared(*draw(0)[:3])
        for case, held, orders in (("outside then in", dew.jit(unbiased), (False, True)),
                                   ("in then outside", dew.jit(unbiased), (True, False)),
                                   ("shared inner jit", shared, (False, True))):
            def run(q, k, v, dq, dk, dv, held=held):
                return jax.jvp(held, (q, k, v), (dq, dk, dv))

            for supplied in orders:
                with forward_mode_attention() if supplied else contextlib.nullcontext():
                    routes = _routes("attention", lambda run=run: jax.jit(run).trace(*draw(0)))
                    assert ("cudnn" in routes) == supplied, routes
                    assert_as_exact(
                        jax.jit(run), written, draw,
                        f"dew.jit's jvp ({case}) {'in' if supplied else 'outside'} forward mode",
                        seeds=FEWEST_SEEDS, truth_fn=truth)


def unbiased(q, k, v):
    """jax.nn's attention, unmasked and unbiased: no row of no mass on any route."""
    return jax.nn.dot_product_attention(q, k, v, implementation="xla")


def test_a_plain_programs_attention_compiled_for_cudnn_is_written_where_cudnn_keeps_its_rows():
    """Plain programs traced for any H100 whose call names cuDNN (`generation.assumed`'s portable target, on
    which cuDNN does not lower, whatever library this host holds), on this host: `biased_without_mass`, whose
    row of no mass cuDNN reads 0 where the program reads NaN, is left as written, XLA's
    (`attention_kernels.keeps_reference_rows`), where probing its kernel refused the whole compile; and
    `unbiased`, whose rows cuDNN reads as the program does, is written as Dew's call, whose compile here
    refuses as the GPU's own cuDNN program (`Unlowerable`, row 4616)."""
    import dew
    from dew.nn.kernels.selection import Unlowerable

    shapes = (jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.bfloat16),) * 3
    with generation.assumed("sm90", portable=True), generation.chosen(attention="cudnn"):
        assert not _routes("attention", lambda: dew.jit(biased_without_mass).trace(*shapes))
        with pytest.raises(Unlowerable):
            dew.jit(unbiased).trace(*shapes)


def a_plain_programs_row_of_no_mass_is_left_off_cudnn() -> None:
    """On this GPU, `biased_without_mass` under a call naming cuDNN: Dew's own biased call takes cuDNN, whose
    row of no mass reads a number where the program reads NaN, and `dew.jit` leaves the program as written
    (`attention_kernels.keeps_reference_rows`), NaN exactly where it is (row 14116;
    tests/test_gpu_attention.py's fused routes' cell, cuDNN loading on no CPU host)."""
    from contract_support import normal_drawn

    import dew
    from dew.nn.attention import scaled_dot_product_attention

    def own(q, k, v):
        return scaled_dot_product_attention(q, k, v, scale_logits=True, bias=massless_bias(q, k))

    q, k, v = normal_drawn(43, *((2, 64, 4, 32),) * 3, dtype=jnp.bfloat16)(0)
    written = np.isnan(np.asarray(biased_without_mass(q, k, v), np.float32))
    with generation.chosen(attention="cudnn"):
        assert "cudnn" in _routes("attention", lambda: jax.jit(own).trace(q, k, v))
        on_cudnn = np.asarray(jax.jit(own)(q, k, v), np.float32)
        assert not _routes("attention", lambda: dew.jit(biased_without_mass).trace(q, k, v))
        kept = np.isnan(np.asarray(dew.jit(biased_without_mass)(q, k, v), np.float32))
    assert np.isfinite(on_cudnn[:, 0]).all() and written[:, 0].all()
    np.testing.assert_array_equal(kept, written)


def written_out(*, fill=-jnp.inf, logits_cast=None, initial=-jnp.inf, other_rows=False, sum_cast=None,
                root=None):
    """Causal softmax attention as a program writes it out (its products as einsums, a causal where, the
    safe softmax), each keyword a way it computes something other than attention: a finite fill keeping the
    future keys' weight, logits truncated or narrowed through `logits_cast`, a maximum's initial value above
    the logits, each row divided by another row's sum (heads and rows swapped in its broadcast), the sum
    narrowed through `sum_cast` (to float16, where 65536 keys' sum overflows), the queries divided by a
    `root` near sqrt(D) but not it (Flax's division, its divisor another scale). Under a `root` it is
    Flax's attention as Flax writes it, its masked logits its dtype's least value before they widen."""
    def attend(q, k, v):
        if root is not None:
            # Flax's (`dot_product_attention_weights`): the queries divided before the product, no scale after
            # it, the logits in the operands' dtype masked there with its least value, then widened.
            s = jnp.einsum("bthd,bshd->bhts", q / jnp.float32(root).astype(q.dtype), k)
            s = jnp.where(jnp.tril(jnp.ones(s.shape[-2:], bool)), s, jnp.finfo(s.dtype).min)
            s = s.astype(_wide(s))
        else:
            s = jnp.einsum("bthd,bshd->bhts", q, k, preferred_element_type=_wide(q)) * q.shape[-1] ** -0.5
            if logits_cast is not None:
                s = s.astype(logits_cast).astype(_wide(q))
            s = jnp.where(jnp.tril(jnp.ones(s.shape[-2:], bool)), s, fill)
        e = jnp.exp(s - jax.lax.stop_gradient(jnp.max(s, -1, keepdims=True, initial=initial)))
        total = jnp.sum(e, -1)
        if sum_cast is not None:
            total = total.astype(sum_cast).astype(total.dtype)
        if other_rows:
            total = jax.lax.broadcast_in_dim(total, (*e.shape[:-1], 1), (0, 2, 1))
        else:
            total = total[..., None]
        return jnp.einsum("bhts,bshd->bthd", (e / total).astype(v.dtype), v)
    return attend


def test_a_programs_own_choice_by_the_platform_stays_as_written():
    """A plain program's attention whose weights pass through a choice by the platform it lowers for, which
    doubles them on CUDA alone, is no call of Dew's on an H100: its choice computes another function there,
    so the compile point keeps the program as written, XLA's, where the same attention without it runs Dew's
    kernel."""
    import dew

    def attend(doubled):
        def run(q, k, v):
            s = jnp.einsum("bthd,bshd->bhts", q, k, preferred_element_type=_wide(q)) * q.shape[-1] ** -0.5
            s = jnp.where(jnp.tril(jnp.ones(s.shape[-2:], bool)), s, -jnp.inf)
            weights = jax.nn.softmax(s, axis=-1)
            if doubled:
                weights = jax.lax.platform_dependent(weights, cuda=lambda w: 2 * w, default=lambda w: w)
            return jnp.einsum("bhts,bshd->bthd", weights.astype(v.dtype), v)
        return run

    shapes = (jax.ShapeDtypeStruct((1, 16, 16, 32), jnp.bfloat16),) * 3
    with generation.assumed("sm90"):
        assert _routes("attention", lambda: dew.jit(attend(doubled=False)).trace(*shapes))
        assert not _routes("attention", lambda: dew.jit(attend(doubled=True)).trace(*shapes))


@pytest.mark.mesh(devices=2)
def test_a_plain_programs_masked_attention_compiles_under_a_sequence_axis():
    """A plain program's causal attention, its masked logits filled, compiled through `dew.jit` on a mesh
    that splits the sequence, where Dew's call takes no fill (its exchanges weigh a masked key nothing):
    no candidate the call refuses is tried, and the program computes as written."""
    import dew
    from dew.training import MeshSpec

    attend = written_out()
    mesh = MeshSpec(sequence=2).build(jax.devices()[:2])
    q, k, v = (jax.random.normal(key, (1, 16, 4, 32), jnp.float32)
               for key in jax.random.split(jax.random.key(7), 3))
    with jax.set_mesh(mesh):
        ours, written = dew.jit(attend)(q, k, v), jax.jit(attend)(q, k, v)
    np.testing.assert_array_equal(np.asarray(ours), np.asarray(written))


@pytest.mark.parametrize(("variant", "options"), [("attention", {}), ("finite fill", {"fill": 0.0}),
                                                  ("a fill of NaN", {"fill": jnp.nan}),
                                                  ("truncated logits", {"logits_cast": jnp.int32}),
                                                  ("initial above", {"initial": 1e30}),
                                                  ("another row's sum", {"other_rows": True}),
                                                  ("logits narrowed", {"logits_cast": jnp.float16}),
                                                  ("sum narrowed", {"sum_cast": jnp.float16}),
                                                  ("attention by a root", {"root": 32 ** 0.5}),
                                                  ("attention by a root", {"root": 32 ** 0.5,
                                                                           "dtype": jnp.float32}),
                                                  ("a root near sqrt(D)", {"root": 32 ** 0.5 * 1.0005,
                                                                           "dtype": jnp.float32})])
def test_only_attention_written_out_is_rewritten_as_dews(variant, options):
    """Causal softmax attention written out runs Dew's kernel through `dew.jit` on an H100, scaled after its
    product or its queries divided by sqrt(D) before it (Flax's), its masked logits filled with -inf or a
    finite constant (Dew's call's `mask_fill`, the future keys weighed as that fill weighs them); written out
    with any step computing otherwise (a NaN fill, which no call of Dew's takes, truncated or narrowed logits,
    an initial maximum above the logits, a row normalized by another's sum, a sum narrowed past its range, a
    divisor near sqrt(D) but not it, in float32, where bfloat16 holds no value that near), it stays as
    written, XLA's."""
    import dew

    options = dict(options)
    shapes = (jax.ShapeDtypeStruct((1, 16, 16, 32), options.pop("dtype", jnp.bfloat16)),) * 3
    with generation.assumed("sm90"):
        routes = _routes("attention", lambda: dew.jit(written_out(**options)).trace(*shapes))
    assert bool(routes) == (variant in ("attention", "finite fill", "attention by a root")), routes


@pytest.mark.parametrize("order", [("xla", "template"), ("template", "xla")],
                         ids=["xla first", "template first"])
def test_a_bodys_attention_takes_each_scopes_kernel_choice(order):
    """Written-out attention inside a scanned body of a program held as a jaxpr, which every trace of it
    binds again as the same body, traced through `dew.jit` under one kernel choice and then another, in
    either order: each trace takes its own scope's choice, the template's kernel under
    `attention="template"` and none under `attention="xla"`, not the body the earlier scope rewrote."""
    from jax.extend.core import jaxpr_as_fun

    import dew

    attend = written_out()

    def layers(q, k, v):
        def one(carried, _):
            return attend(carried, k, v), None
        return jax.lax.scan(one, q, None, length=2)[0]

    shapes = (jax.ShapeDtypeStruct((1, 16, 16, 32), jnp.bfloat16),) * 3
    held = jaxpr_as_fun(jax.make_jaxpr(layers)(*shapes))
    with generation.assumed("sm90"):
        for choice in order:
            with dew.kernels.use(attention=choice):
                routes = _routes("attention", lambda: dew.jit(held).trace(*shapes))
            assert bool(routes) == (choice == "template"), (choice, routes)


def flax_rms(x, w):
    """Flax's RMSNorm as a Flax model applies it."""
    from flax import linen as nn

    return nn.RMSNorm(epsilon=1e-6, dtype=x.dtype).apply({"params": {"scale": w}}, x)


def widened_rms(x, w):
    """An RMSNorm as a plain program writes it: float32 statistics, the weight before the cast."""
    widened = x.astype(_wide(x))
    inverse = jax.lax.rsqrt(jnp.mean(widened * widened, axis=-1, keepdims=True) + 1e-6)
    return (widened * inverse * w).astype(x.dtype)


def offset_rms(x, w):
    """Gemma's RMSNorm: the normalized row cast first, then times one more than its weight."""
    widened = x.astype(_wide(x))
    normed = widened * jax.lax.rsqrt(jnp.mean(jnp.square(widened), axis=-1, keepdims=True) + 1e-6)
    return normed.astype(x.dtype) * (1 + w.astype(x.dtype))


def gated_product_of(a, b):
    """A gated MLP's product as a plain program writes Dew's (torch's) math: the activation in float32,
    rounded once to the gate's dtype, then times the up projection."""
    return jax.nn.silu(a.astype(_wide(a))).astype(a.dtype) * b


def dews_gated_product(a, b):
    """A gated MLP's product written with Dew's own silu (`activations.silu`: its sigmoid Dew's one logistic,
    a declared derivative over a span stating it), as Dew's layers write theirs (TSSM's, Mamba-3's gate)."""
    from dew.nn.activations import silu

    return silu(a) * b


def _norms_rewritten(fn, *operands):
    """`fn` with its norms written as the compile point writes them on an H100 (`_norms_written`), its first
    output, made where it is traced at `operands`' shapes: a program of it is stated by `fn`
    (`truths_ahead.arm_role`), where the written jaxpr's function holds JAX's token, which no statement
    holds."""
    shapes = [jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)) for x in operands]
    written, _ = _norms_written(fn, *shapes)
    return written(*operands)[0]


def _norms_written(fn, *shapes, families=None):
    """`fn` with each region the compile point takes on an H100 under `families` (`recognize.NORMS` by
    default) written as Dew's call (`recognize.recognized`), decided under the H100 and written on this
    host, whose calls run their portable arithmetic: what the compile point's rewrite computes, run here."""
    from jax.extend.core import jaxpr_as_fun

    from dew.algebra import fusion, recognize

    closed = jax.make_jaxpr(fn)(*shapes)
    with generation.assumed("sm90"):
        written = recognize.recognized(closed, fusion.Index(closed),
                                       recognize.NORMS if families is None else families)
    return jaxpr_as_fun(closed.replace(jaxpr=fusion._spliced(closed.jaxpr, written))), len(written)


def residual_rms(x, branch, w):
    """A pre-norm block's seam as a plain program writes it: the stream `x + branch`, its RMSNorm, and the
    stream read on after it."""
    stream = x + branch
    return widened_rms(stream, w) + stream


def gated_rms(x, gate, w):
    """Qwen3-Next's gated RMSNorm as a plain program writes it: fp32 statistics, the weight, then the gate's
    SiLU, cast once."""
    widened = x.astype(_wide(x))
    inverse = jax.lax.rsqrt(jnp.mean(widened * widened, axis=-1, keepdims=True) + 1e-6)
    return (widened * inverse * w.astype(_wide(w)) * jax.nn.silu(gate.astype(_wide(gate)))).astype(x.dtype)


def packed_swiglu(gate_up):
    """A packed gate|up projection's SwiGLU as a plain program writes Dew's math (`gated_product_of`): its
    two halves sliced out."""
    gate = gate_up[..., 0, :]
    return jax.nn.silu(gate.astype(_wide(gate))).astype(gate.dtype) * gate_up[..., 1, :]


def _own_norm(*, offset: bool, after_cast: bool):
    from dew.nn.norms import rms_normalized

    return lambda x, w: rms_normalized(x, w, 1e-6, x.dtype, scale_offset=offset, scale_after_cast=after_cast,
                                       fp32_statistics=True)


def _own_residual(x, branch, w):
    from dew.nn.norms import stream_rms_normalized

    stream, normed = stream_rms_normalized(x, branch, w, 1e-6, x.dtype, scale_offset=False,
                                           scale_after_cast=False, fp32_statistics=True)
    return normed + stream


def _own_gated(x, gate, w):
    from dew.nn.norms import gated_rms_normalized

    return gated_rms_normalized(x, gate, w, 1e-6, x.dtype, "silu")


def _own_swiglu(gate, up):
    from dew.nn.activations import gated_product

    return gated_product("swiglu")(gate, up)


def _own_packed(gate_up):
    from dew.nn.activations import packed_gated_product

    return packed_gated_product("swiglu")(gate_up)


ROWS, WEIGHT, PACKED = (256, 1024), (1024,), (256, 2, 1024)
NORM_FORMS = {
    "flax RMSNorm": (flax_rms, _own_norm(offset=False, after_cast=False), (ROWS, WEIGHT)),
    "plain RMSNorm": (widened_rms, _own_norm(offset=False, after_cast=False), (ROWS, WEIGHT)),
    "Gemma RMSNorm": (offset_rms, _own_norm(offset=True, after_cast=True), (ROWS, WEIGHT)),
    "residual RMSNorm": (residual_rms, _own_residual, (ROWS, ROWS, WEIGHT)),
    "gated RMSNorm": (gated_rms, _own_gated, (ROWS, ROWS, WEIGHT)),
    "SwiGLU": (gated_product_of, _own_swiglu, (ROWS, ROWS)),
    "SwiGLU of Dew's silu": (dews_gated_product, _own_swiglu, (ROWS, ROWS)),
    "packed SwiGLU": (packed_swiglu, _own_packed, (PACKED,)),
}
"""Each plain program's fused norm, Dew's own call of it, and its operands' shapes."""


@pytest.mark.parametrize("form", list(NORM_FORMS))
def test_a_plain_programs_norms_run_the_kernel_dews_own_call_takes(form):
    """A plain program's RMSNorm (Flax's, a plain one, Gemma's offset weight after the cast, a residual
    stream's read on after it, Qwen3-Next's gated one) or SwiGLU (two projections, its sigmoid Dew's one
    logistic too, which train 1026's review found no anchor read, or one packed one's halves), compiled
    through `dew.jit` on an H100, runs the kernel Dew's own call routes it to (none where
    that is XLA's arithmetic), where the program as written runs XLA's; on this host, its output and
    gradients on par with the program as written (check 1)."""
    from contract_support import normal_drawn
    from reference_error import assert_as_exact, with_gradients

    import dew

    program, own, sizes = NORM_FORMS[form]
    shapes = [jax.ShapeDtypeStruct(size, jnp.bfloat16) for size in sizes]

    def fused(trace) -> list[str]:
        with generation.routes() as found:
            trace()
        return [route.kernel for route in found if route.choice in ("rms_norm", "swiglu")
                and route.kernel != "xla"]

    with generation.assumed("sm90"):
        assert not fused(lambda: jax.jit(program).trace(*shapes))
        expected = set(fused(lambda: jax.jit(own).trace(*shapes)))
        assert set(fused(lambda: dew.jit(program).trace(*shapes))) == expected
    output = jax.eval_shape(program, *shapes).shape
    draw = normal_drawn(43, *sizes, output, dtype=jnp.bfloat16)
    _, found = _norms_written(program, *shapes)
    assert found == 1
    assert_as_exact(jax.jit(with_gradients(functools.partial(_norms_rewritten, program))),
                    jax.jit(with_gradients(program)),
                    draw, f"dew.jit {form}", seeds=8, truth_fn=with_gradients(
                        lambda *x: program(*(a.astype(jnp.float64) for a in x))))


def checkpointed_swiglu(a, b):
    """A SwiGLU whose sigmoid of the fp32-widened gate alone is checkpointed (`jax.checkpoint`): what the
    derivative saves is the user's choice at that boundary."""
    widened = a.astype(_wide(a))
    return (widened * jax.checkpoint(jax.nn.sigmoid)(widened)).astype(a.dtype) * b


def _rows_inverse(x):
    """Each row's inverse root mean square, fp32 `[rows]`, the feature axis reduced."""
    widened = x.astype(_wide(x))
    return jax.lax.rsqrt(jnp.sum(widened * widened, axis=-1) / x.shape[-1] + 1e-6)


def _named_silu(x):
    return jnp.tanh(x)


_named_silu.__name__ = "silu"


NEAR_NORMS = {
    "statistics in bfloat16, the widening dropped": lambda x, w: (
        x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6) * w.astype(x.dtype)),
    "the weight applied before the statistic": lambda x, w: (
        _rows_inverse(x * w.astype(x.dtype))[:, None] * x.astype(_wide(x))).astype(x.dtype),
    "a SwiGLU whose sigmoid rounds to bfloat16": lambda x, w: jax.nn.silu(x) * (x * w.astype(x.dtype)),
    "columns scaled by the rows' statistics":
        lambda x, w: (x.astype(_wide(x)) * _rows_inverse(x)[None, :]).astype(x.dtype),
    "a weight along the rows":
        lambda x, w: (x.astype(_wide(x)) * _rows_inverse(x)[:, None] * w[:, None]).astype(x.dtype),
    "a jit named silu that is tanh": lambda x, w: jax.jit(_named_silu)(x) * w.astype(x.dtype),
    "a zero mean multiplier": lambda x, w: (x.astype(_wide(x)) * jax.lax.rsqrt(
        jnp.sum(jnp.square(x.astype(_wide(x))), axis=-1, keepdims=True) * 0.0 + 1e-6)).astype(x.dtype),
    "its own sum as the weight": lambda x, w: (
        x.astype(_wide(x)) * _rows_inverse(x)[:, None]
        * jnp.sum(jnp.square(x.astype(_wide(x))), axis=-1)[None, :]).astype(x.dtype),
    "a weight rounded to bf16 before it weighs": lambda x, w: (
        x.astype(_wide(x)) * _rows_inverse(x)[:, None]
        * (w.astype(_wide(w)) * 1.001).astype(jnp.bfloat16).astype(_wide(w))).astype(x.dtype),
}
"""Programs a norm's recogniser reads almost as an RMSNorm or SwiGLU and computes otherwise (a square row,
so every axis has the feature axis's extent)."""


def _two_results(x):
    """Two rows of one shape from one nested program: one equation making both."""
    return jax.jit(lambda x: (x * 2, x * 3))(x)


def _norm_of(rows, w):
    widened = rows.astype(_wide(rows))
    return (widened * jax.lax.rsqrt(jnp.mean(widened * widened, axis=-1, keepdims=True) + 1e-6)
            * w.astype(_wide(w))).astype(rows.dtype)


def _first_normed(x, w):
    a, b = _two_results(x)
    return _norm_of(a, w), a, b


def _second_normed(x, w):
    a, b = _two_results(x)
    return _norm_of(b, w), a, b


def _divided_by(divisor):
    """A norm-shaped program whose statistic divides by `divisor`, a constant array it closes over: the host's
    (NumPy's), which a statement of the program states by its values alone, where JAX's is stated by its
    device too, the prepare's CPU and the run's GPU two programs (rows 10008, 10009: the run found no
    reference its prepare compiled)."""
    held = np.asarray([divisor], np.float32)

    def program(x, w):
        widened = x.astype(_wide(x))
        mean = jnp.sum(widened * widened, axis=-1, keepdims=True) / held
        return (widened * jax.lax.rsqrt(mean + 1e-6) * w.astype(_wide(w))).astype(x.dtype)
    return program


def _permuted_statistic(x, w):
    """A row normalized by the statistic of its elements read in another order."""
    swapped = jax.lax.reshape(x, x.shape, dimensions=(1, 0))
    widened, other = x.astype(_wide(x)), swapped.astype(_wide(swapped))
    inverse = jax.lax.rsqrt(jnp.mean(other * other, axis=-1, keepdims=True) + 1e-6)
    return (widened * inverse * w.astype(_wide(w))).astype(x.dtype)


def _stream_read_early(x, branch, w):
    """A residual stream another value reads before its norm does."""
    stream = x + branch
    early = jnp.sin(stream)
    return early, _norm_of(stream, w)


WRITTEN_AS_PROGRAMS = {
    "the first of two results normed": (_first_normed, 1),
    "the second of two results normed": (_second_normed, 1),
    "a statistic over the width": (_divided_by(256.0), 1),
    "a statistic over twice the width": (_divided_by(512.0), 0),
    "a statistic of the elements in another order": (_permuted_statistic, 0),
}
"""Programs the compile point writes, each with the norms it writes in it: the same structure apart only
in which result is normed or in a constant it closes over, each weighed for its own (row 4783's review)."""


@pytest.mark.parametrize("name", list(WRITTEN_AS_PROGRAMS))
def test_the_compile_point_writes_a_program_by_its_own_values(name):
    """Each program (`WRITTEN_AS_PROGRAMS`), written after the others in either order, writes the norms it
    holds and computes what it does as written, on par from float64 (check 1: the norm's call, a GPU's kernel
    summing in its own order, and the program as written are two programs XLA promises no common bits): a
    region is the call's only where the call computes the region's own arithmetic, a statistic over twice the
    width or of permuted elements written as the norm off by its whole factor."""
    from contract_support import normal_draw
    from reference_error import as_given, assert_as_exact

    from dew.parity import FEWEST_SEEDS

    shapes = (jax.ShapeDtypeStruct((256, 256), jnp.bfloat16), jax.ShapeDtypeStruct((256,), jnp.bfloat16))
    names = list(WRITTEN_AS_PROGRAMS)
    for other in (*names[names.index(name) + 1:], *names[:names.index(name)]):
        _norms_written(WRITTEN_AS_PROGRAMS[other][0], *shapes)
    program, norms = WRITTEN_AS_PROGRAMS[name]
    written, found = _norms_written(program, *shapes)
    assert found == norms
    assert_as_exact(as_given(lambda x, w: tuple(written(x, w))),
                    lambda x, w: tuple(jax.tree.leaves(program(x, w))),
                    lambda seed: normal_draw(seed, (256, 256), (256,), dtype=jnp.bfloat16),
                    f"the compile point's writing of {name}", seeds=FEWEST_SEEDS)


def test_a_stream_read_before_its_norm_computes_as_written():
    """A residual stream another value reads before its norm, compiled through the rewrite, computes as
    written, on par from float64 (check 1, two programs: the norm's call and the stream's sum as written):
    the stream's sum stays where its first reader needs it."""
    from contract_support import normal_draw
    from reference_error import as_given, assert_as_exact

    from dew.parity import FEWEST_SEEDS

    rows = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    shapes = (rows, rows, jax.ShapeDtypeStruct((256,), jnp.bfloat16))
    written, _ = _norms_written(_stream_read_early, *shapes)
    assert_as_exact(as_given(lambda x, branch, w: tuple(written(x, branch, w))), _stream_read_early,
                    lambda seed: normal_draw(seed, (256, 256), (256, 256), (256,), dtype=jnp.bfloat16),
                    "a stream read before its norm, written", seeds=FEWEST_SEEDS)


def test_a_norm_of_a_stopped_row_passes_no_gradient_to_it():
    """A norm of a row whose gradient the program stops, rewritten, passes the row no gradient, as written."""
    def program(x, w):
        return _norm_of(jax.lax.stop_gradient(x), w).astype(jnp.float32).sum()

    from contract_support import normal_draw

    x, w = normal_draw(4785, (256, 256), (256,), dtype=np.float32)
    grad = jax.grad(functools.partial(_norms_rewritten, program))
    assert not np.any(np.asarray(ran(grad, "a stopped row's gradient, its norm written", x, w)))


def test_a_gate_less_a_negative_zero_keeps_its_sign_as_written():
    """A SwiGLU whose gate is the program's `g - (-0.0)`, at a gate of -0.0, computes as written bit for
    bit: subtracting a negative zero makes a negative zero positive, which no rewrite drops."""
    def program(g, u):
        gate = g - jnp.asarray(-0.0, g.dtype)
        return gated_product_of(gate, u)

    g = np.full((256, 256), -0.0, jnp.bfloat16)
    u = np.ones((256, 256), jnp.bfloat16)
    np.testing.assert_array_equal(
        np.signbit(np.asarray(ran(functools.partial(_norms_rewritten, program), "the gate, its norm written",
                                  g, u))),
        np.signbit(np.asarray(ran(program, "the gate as written", g, u))))


@jax.custom_jvp
def _doubled_identity(x):
    return x


@_doubled_identity.defjvp
def _doubled_identity_tangent(primals, tangents):
    return primals[0], 2 * tangents[0]


def test_a_norm_of_a_row_under_its_own_derivative_rule_keeps_the_rule():
    """A norm of a row a nested program's own derivative rule makes (a jitted custom JVP doubling its
    tangent), rewritten, keeps that rule: the row's gradient twice the norm's own, as written."""
    def program(x, w):
        return _norm_of(jax.jit(_doubled_identity)(x), w).astype(jnp.float32)[0, 0]

    from contract_support import normal_draw

    x, w = normal_draw(4786, (256, 256), (256,), dtype=jnp.bfloat16)
    np.testing.assert_array_equal(
        np.asarray(ran(jax.grad(functools.partial(_norms_rewritten, program)),
                       "the row's gradient, its norm written", x, w)),
        np.asarray(ran(jax.grad(program), "the row's gradient as written", x, w)))


def test_a_norm_of_a_row_an_effect_reads_keeps_the_effect():
    """A norm of a row a nested program passes through a host callback, rewritten, keeps the callback: the
    program's effects are the program's as written, the callback's, which XLA runs as written. Nothing
    computes: a program holding a callback of this process's compiles for no compile-only GPU (a GPU tier
    part's prepare) and runs from no executable another process compiled."""
    from jax.experimental import io_callback

    def recorded(x):
        io_callback(lambda _: None, None, x)
        return x

    def program(x, w):
        return _norm_of(jax.jit(recorded)(x), w)

    x, w = np.ones((256, 256), jnp.bfloat16), np.ones((256,), jnp.bfloat16)
    written = jax.make_jaxpr(program)(x, w).effects
    assert written
    assert jax.make_jaxpr(functools.partial(_norms_rewritten, program))(x, w).effects == written


@pytest.mark.parametrize("program", list(NEAR_NORMS))
def test_a_plain_program_near_a_norm_computes_as_written(program):
    """A program whose arithmetic resembles an RMSNorm or SwiGLU without being one (the statistics or the
    weight laid along another axis, a nested program only named silu, a mean scaled by zero, the region's own
    sum read as its weight, a weight rounded by a cast the norm would drop, its statistics left in bfloat16,
    the weight applied to the row before its statistic, a SwiGLU rounding its sigmoid and each product to
    bfloat16 where Dew's rounds once after a float32 activation), compiled through `dew.jit` on an H100,
    computes what it does as written: its output and gradients on par with the program's (check 1),
    whatever of it the compile point writes as Dew's norm (an unweighted RMSNorm inside it, its product with
    another axis's weight left as written)."""
    from contract_support import normal_drawn
    from reference_error import assert_as_exact, with_gradients


    fn = NEAR_NORMS[program]
    draw = normal_drawn(47, (256, 256), (256,), (256, 256), dtype=jnp.bfloat16)
    assert_as_exact(jax.jit(with_gradients(functools.partial(_norms_rewritten, fn))),
                    jax.jit(with_gradients(fn)), draw,
                    f"dew.jit {program}", seeds=8,
                    truth_fn=with_gradients(lambda *x: fn(*(a.astype(jnp.float64) for a in x))))


@pytest.mark.parametrize("enclosing", ["jit", "grad"])
def test_a_norm_whose_epsilon_an_enclosing_trace_closes_over_compiles_through_dew_jit(enclosing):
    """A plain RMSNorm in `dew.jit` whose epsilon an enclosing `jax.jit` or `jax.grad` traces (a value with no
    number until it runs, which no fused call takes as its own) compiles on an H100, and on this host
    computes what the program as written computes, bitwise."""
    import dew

    def norm(x, w, epsilon):
        widened = x.astype(jnp.float32)
        inverse = jax.lax.rsqrt(jnp.mean(widened * widened, axis=-1, keepdims=True) + epsilon)
        return (widened * inverse * w).astype(x.dtype)

    x = np.random.default_rng(5).standard_normal(ROWS).astype(jnp.bfloat16)
    w = np.random.default_rng(6).standard_normal(WEIGHT).astype(jnp.bfloat16)

    def enclosed(compiled):
        """The enclosing program, its norm compiled by `compiled` over the epsilon it traces."""
        def normed(epsilon):
            return compiled(lambda x, w: norm(x, w, epsilon))(x, w)

        if enclosing == "jit":
            return jax.jit(normed)
        return jax.jit(jax.grad(lambda epsilon: normed(epsilon).astype(jnp.float32).sum()))

    through, written = enclosed(dew.jit), enclosed(jax.jit)
    epsilon = np.float32(1e-6)
    with generation.assumed("sm90"):
        through.trace(epsilon)
    np.testing.assert_array_equal(np.asarray(ran(through, "the norm through dew.jit", epsilon)),
                                  np.asarray(ran(written, "the norm as written", epsilon)))


def _held_logistic(x):
    """Dew's one logistic's value (`precision.logistic_value`), rounded once to `x`'s dtype."""
    from dew.nn.precision import logistic_value

    given = jnp.asarray(x)
    return logistic_value(given).astype(given.dtype)


def _no_tangent(primals, tangents):
    """A tangent of the logistic's own: none."""
    value = _held_logistic(primals[0])
    return value, jnp.zeros_like(value)


def held_logistics_swiglu(a, b):
    """A SwiGLU whose sigmoid states Dew's one logistic's operation (`Protected.computes`) but is declared
    with a rule of its own, no tangent: one a fused call written in its place would not keep (train 1026's
    F6 review: the primal alone read as Dew's logistic would have fused it)."""
    from dew.nn.derivative_kinds import Protected
    from dew.nn.derivatives import declared_tangent
    from dew.nn.precision import logistic_value

    held = declared_tangent(Protected(computes=logistic_value), _held_logistic, _no_tangent)
    work = a.astype(jnp.float32)
    return (work * held(work)).astype(a.dtype) * b


def batched_by_its_rule(a, b):
    """A SwiGLU whose SiLU carries a custom batching rule of its own (`jax.custom_batching.custom_vmap`),
    one a fused call written in its place would not keep."""
    from jax.custom_batching import custom_vmap

    silu = custom_vmap(jax.nn.silu)
    silu.def_vmap(lambda size, batched, x: (jax.nn.silu(x) + 1, batched[0]))
    return silu(a.astype(jnp.float32)).astype(a.dtype) * b


def swiglu_traced(program):
    """`program` over two bf16 operands traced through `dew.jit` on an assumed H100: its trace, and whether
    a SwiGLU in it runs Dew's fused kernel (`generation.routes`)."""
    import dew

    shapes = [jax.ShapeDtypeStruct(ROWS, jnp.bfloat16)] * 2
    with generation.assumed("sm90"), generation.routes() as found:
        made = dew.jit(program).trace(*shapes)
    return made, any(route.choice == "swiglu" and route.kernel != "xla" for route in found)


@pytest.mark.parametrize("barred", [checkpointed_swiglu, batched_by_its_rule, held_logistics_swiglu],
                         ids=["a checkpointed sigmoid", "an activation's own batching rule",
                              "a logistic declared with a rule of its own"])
def test_a_gated_product_across_a_barrier_is_never_fused(barred):
    """A SwiGLU across a barrier runs as written through `dew.jit` on an H100, where the same product
    without it runs Dew's fused kernel: a checkpoint (`checkpointed_swiglu`), whose boundary decides what
    its derivative saves (§6.2), its program keeping the checkpoint; an activation's own batching rule
    (`batched_by_its_rule`), and a logistic stating Dew's operation declared with a derivative of its own
    (`held_logistics_swiglu`), which a fused call written in its place would not keep."""
    from jax.extend.core import primitives

    from dew.nn.programs import equations

    _, fused = swiglu_traced(gated_product_of)
    made, crossed = swiglu_traced(barred)
    assert fused and not crossed
    if barred is checkpointed_swiglu:
        assert any(equation.primitive is primitives.remat_p for equation in equations(made.jaxpr.jaxpr))


def _l2norm(x):
    """Plain-JAX L2 normalization along the last axis in at least fp32 (no Dew imports)."""
    wide = x.astype(jnp.float64 if x.dtype == jnp.float64 else jnp.float32)
    denom = jnp.sum(jnp.square(wide), axis=-1, keepdims=True) + jnp.asarray(1e-6, wide.dtype)
    return (wide * jax.lax.rsqrt(denom)).astype(x.dtype)


def _gdn_step_math(state, qf, kf, vf, gt, bt, *, subtract: bool = True, flipped: bool = False):
    """Core token arithmetic of a plain-JAX gated delta rule step (no Dew imports or `swapaxes`)."""
    decay = jnp.exp(gt)[..., None]
    write = bt[..., None]
    scaled_k = (kf * decay)[..., :, None]
    retrieved = jnp.sum(state * scaled_k if flipped else scaled_k * state, axis=-2)
    corrected = vf - retrieved if subtract else vf + retrieved
    outer = (kf * write)[..., :, None] * corrected[..., None, :]
    out = (jnp.sum((qf * decay)[..., :, None] * state, axis=-2)
           + jnp.sum(qf[..., :, None] * outer, axis=-2))
    return state * decay[..., :, None] + outer, out


def _bounded_box(x, limit: float = 1.0):
    """Clamp `x` to `[-limit, limit]` in its own dtype so `terms.proven` proves a static finite bound."""
    return jax.lax.clamp(jnp.asarray(-limit, x.dtype), x, jnp.asarray(limit, x.dtype))


def _gdn_scan_natural(state, q, k, v, g, beta):
    """Plain-JAX `jax.lax.scan` gated delta rule written with natural `[K, V]` outer product, flipped
    `state * (k * decay)` order, L2-normalized Q/K, sigmoid `beta`, bf16-lossless bounded state, bounded V,
    and `minimum(g, 0.0)`."""
    s_in, v_in = _bounded_box(state, 0.125).astype(q.dtype).astype(jnp.float32), _bounded_box(v)
    q_n, k_n, neg_g, b_n = _l2norm(q), _l2norm(k), jnp.minimum(g, 0.0), jax.nn.sigmoid(beta)

    def step(s, xs):
        qt, kt, vt, gt, bt = xs
        next_s, out = _gdn_step_math(s, qt.astype(jnp.float32), kt.astype(jnp.float32),
                                     vt.astype(jnp.float32), gt, bt.astype(jnp.float32), flipped=True)
        return next_s, out.astype(vt.dtype)

    return jax.lax.scan(step, s_in, (q_n, k_n, v_in, neg_g, b_n))


def _gdn_scan_grouped_scaled(state, g, v, q, beta, k):
    """Plain-JAX `jax.lax.scan` gated delta rule with permuted operand order, grouped key/value heads
    (`Hv = 2 * Hk`), explicit query scaling `Dk ** -0.5`, L2-normalized Q/K, sigmoid `beta`, bf16-lossless
    bounded state, bounded V, and `-jax.nn.softplus(g)` nonpositive decay."""
    scale = 64.0 ** -0.5
    s_in, v_in = _bounded_box(state, 0.125).astype(q.dtype).astype(jnp.float32), _bounded_box(v)
    q_n, k_n, neg_g, b_n = _l2norm(q), _l2norm(k), -jax.nn.softplus(g), jax.nn.sigmoid(beta)

    def step(s, xs):
        gt, vt, qt, bt, kt = xs
        group = s.shape[1] // qt.shape[1]
        qf = jnp.repeat(qt.astype(jnp.float32) * scale, group, axis=1)
        kf = jnp.repeat(kt.astype(jnp.float32), group, axis=1)
        next_s, out = _gdn_step_math(s, qf, kf, vt.astype(jnp.float32), gt, bt.astype(jnp.float32))
        return next_s, out.astype(vt.dtype)

    return jax.lax.scan(step, s_in, (neg_g, v_in, q_n, b_n, k_n))


def _gdn_scan_f64_truth(state, q, k, v, g, beta, *, scale: float | None = None, softplus: bool = False):
    """Float64 token-by-token truth for the gated delta rule scan."""
    s_in, v_in = _bounded_box(state, 0.125), _bounded_box(v)
    q_n, k_n = _l2norm(q), _l2norm(k)
    neg_g = -jax.nn.softplus(g) if softplus else jnp.minimum(g, 0.0)
    b_n = jax.nn.sigmoid(beta)

    def step(s, xs):
        qt, kt, vt, gt, bt = xs
        group = s.shape[1] // qt.shape[1]
        qf = jnp.repeat(qt if scale is None else qt * scale, group, axis=1)
        kf = jnp.repeat(kt, group, axis=1)
        return _gdn_step_math(s, qf, kf, vt, gt, bt)

    return jax.lax.scan(step, s_in, (q_n, k_n, v_in, neg_g, b_n))


def _recurrence_rewritten(fn, *operands):
    """`fn` with its recognized recurrence scans lowered as on an H100 (`recognize.RECURRENCES`) and run on
    this host's portable math (same pattern as `_norms_rewritten`)."""
    from dew.algebra import recognize

    shapes = [jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)) for x in operands]
    built, found = _norms_written(fn, *shapes, families=recognize.RECURRENCES)
    assert found == 1
    return tuple(built(*operands))


@functools.cache
def recurrence_programs(fn):
    import dew

    return dew.jit(fn), jax.jit(fn), jax.jit(functools.partial(_recurrence_rewritten, fn))


def _gdn_make_step(batch: int, hv: int, *, subtract: bool = True, narrow_state: bool = False,
                   perturb_iota: bool = False):
    """Helper step body for barred/non-matching recurrence scan tests."""
    def step(s, xs):
        qt, kt, vt, gt, bt = xs
        if perturb_iota:
            iota = jax.lax.broadcasted_iota(jnp.float32, (batch, hv), 0)
            # Broadcast to a distinct rank so JAX's same-shape forwarding rule does not drop it.
            gt = gt - (iota - jax.lax.broadcast_in_dim(iota, (1, batch, hv), (2, 1))[0])
        next_s, out = _gdn_step_math(
            s.astype(jnp.float32) if narrow_state else s,
            qt.astype(jnp.float32), kt.astype(jnp.float32), vt.astype(jnp.float32),
            gt, bt.astype(jnp.float32), subtract=subtract)
        return (next_s.astype(s.dtype) if narrow_state else next_s), out.astype(vt.dtype)
    return step


def _gdn_make_scan(step_fn, *, clamp_g: bool = True, reverse: bool = False,
                   bound_inputs: bool = True, bound_state_v: bool = True, mixed_concat_g: bool = False):
    """Helper scan wrapper configuring decay/range/reverse variations for recurrence tests."""
    def run(state, q, k, v, g, beta):
        s_in, v_in = (
            (_bounded_box(state, 0.125).astype(q.dtype).astype(state.dtype), _bounded_box(v))
            if bound_state_v else (state, v))
        q_in, k_in, b_in = (
            (_l2norm(q), _l2norm(k), jax.nn.sigmoid(beta)) if bound_inputs else (q, k, beta))
        if mixed_concat_g:
            g_in = jnp.concatenate([jnp.minimum(g[:32], 0.0), g[32:]], axis=0)
        else:
            g_in = jnp.minimum(g, 0.0) if clamp_g else g
        return jax.lax.scan(step_fn, s_in, (q_in, k_in, v_in, g_in, b_in), reverse=reverse)

    return run


def test_recurrence_recognition_guards_range_tracers_tokens_and_training_vjp():
    """`RECURRENCES` preserves unbounded bf16 `Q=K=2^80, beta=2^-80` token scans (avoiding FLA `Q @ K^T`
    overflow), handles closed-over outer tracers without `TracerArrayConversionError`, skips effect-free
    token-carry scans, and leaves forward-only forced Mosaic training routes intact so `jax.vjp` succeeds."""
    import dew
    from dew.nn.numerics import Numerics

    seq, batch, hv, dk, dv = 64, 1, 2, 64, 64
    std_shapes = (
        jax.ShapeDtypeStruct((batch, hv, dk, dv), jnp.float32),
        jax.ShapeDtypeStruct((seq, batch, hv, dk), jnp.bfloat16),
        jax.ShapeDtypeStruct((seq, batch, hv, dk), jnp.bfloat16),
        jax.ShapeDtypeStruct((seq, batch, hv, dv), jnp.bfloat16),
        jax.ShapeDtypeStruct((seq, batch, hv), jnp.float32),
        jax.ShapeDtypeStruct((seq, batch, hv), jnp.bfloat16),
    )

    # 1. Unbounded bf16 one-hot Q=K=2^80, beta=2^-80 stays as token scan and produces exact finite 2^80.
    unbounded_scan = _gdn_make_scan(_gdn_make_step(batch, hv), bound_inputs=False)
    with generation.assumed("sm90"), generation.chosen(gated_delta_rule="fla"):
        assert not _routes("gated_delta_rule", lambda: dew.jit(unbounded_scan).trace(*std_shapes))
    q_big = jnp.zeros((seq, batch, hv, dk), jnp.bfloat16).at[0, :, :, 0].set(jnp.bfloat16(2.0 ** 80))
    k_big = jnp.zeros((seq, batch, hv, dk), jnp.bfloat16).at[0, :, :, 0].set(jnp.bfloat16(2.0 ** 80))
    v_one = jnp.ones((seq, batch, hv, dv), jnp.bfloat16)
    g_zero = jnp.zeros((seq, batch, hv), jnp.float32)
    b_tiny = jnp.full((seq, batch, hv), jnp.bfloat16(2.0 ** -80))
    s_zero = jnp.zeros((batch, hv, dk, dv), jnp.float32)
    _, out_big = dew.jit(unbounded_scan)(s_zero, q_big, k_big, v_one, g_zero, b_tiny)
    assert np.isfinite(np.asarray(out_big, np.float32)).all()
    assert float(out_big[0, 0, 0, 0]) == float(jnp.bfloat16(2.0 ** 80))

    # 2. Nested `dew.jit` closing over an outer tracer never raises `TracerArrayConversionError`.
    def outer_with_tracer(extra, state, q, k, v, g, beta):
        @dew.jit
        def inner(s, q_, k_, v_, g_, b_):
            fin, out = _gdn_scan_natural(s, q_, k_, v_, g_, b_)
            return fin, out + extra

        return inner(state, q, k, v, g, beta)

    with generation.assumed("sm90"):
        assert jax.jit(outer_with_tracer).trace(
            jax.ShapeDtypeStruct((), jnp.bfloat16), *std_shapes) is not None

    # 3. Effect-free token-carry scans with 3 scanned arrays compile cleanly without touching `AbstractToken`.
    def token_scan(a, b, c):
        _, ys = jax.lax.scan(lambda tok, xs: (jax.lax.after_all(tok), xs[0] + xs[1] + xs[2]),
                             jax.lax.create_token(), (a, b, c))
        return ys

    xs_tok = tuple(jnp.ones((4, 2), jnp.float32) for _ in range(3))
    with generation.assumed("sm90"):
        assert dew.jit(token_scan).trace(*xs_tok) is not None
    tok_ys = dew.jit(token_scan)(*xs_tok)
    np.testing.assert_array_equal(np.asarray(tok_ys), np.full((4, 2), 3.0, np.float32))

    # 4a. Under `Numerics(forms="accurate")`, an otherwise-eligible bf16 GDN scan stays as a plain scan.
    with generation.assumed("sm90"), generation.run_precision(Numerics(forms="accurate")):
        assert not _routes("gated_delta_rule", lambda: dew.jit(_gdn_scan_natural).trace(*std_shapes))

    # 4b. Under default numerics, bf16 per-key GLA (delta=False, write_gate=True) takes `mosaic_gpu` in
    # forward (`inter_dtype=fp32`) but raises `KernelRefused` in training VJP (`fast_backward_form` rejects
    # per-key without delta): verify forward eligibility + direct VJP refusal, then confirm `dew.jit` leaves
    # the scan intact so `jax.vjp` traces cleanly without hitting the accurate-mode skip.
    from dew.nn.kernels import recurrence, recurrence_chunk
    from dew.nn.kernels.selection import KernelRefused

    def bf16_per_key_gla_scan(state, q, k, v, g, beta):
        s_in, v_in = _bounded_box(state, 0.125), _bounded_box(v)
        q_n, k_n, neg_g, b_n = _l2norm(q), _l2norm(k), jnp.minimum(g, 0.0), jax.nn.sigmoid(beta)

        def step(s, xs):
            qt, kt, vt, gt, bt = xs
            qf, kf, vf, bf = (x.astype(jnp.float32) for x in (qt, kt, vt, bt))
            decay = jnp.exp(gt)
            outer = (kf * bf[..., None])[..., :, None] * vf[..., None, :]
            out = (jnp.sum((qf * decay)[..., :, None] * s, axis=-2)
                   + jnp.sum(qf[..., :, None] * outer, axis=-2))
            return s * decay[..., :, None] + outer, out.astype(vt.dtype)

        return jax.lax.scan(step, s_in, (q_n, k_n, v_in, neg_g, b_n))

    gla_hooks = recurrence.Hooks(decay="vector", delta=False, write_gate=True)

    def direct_gla(state, q, k, v, g, beta):
        out, final = recurrence_chunk.chunk(
            gla_hooks, recurrence_chunk.Chunk(
                state=state, query=jnp.swapaxes(q, 0, 1), key=jnp.swapaxes(k, 0, 1),
                value=jnp.swapaxes(v, 0, 1), log_decay=jnp.swapaxes(g, 0, 1),
                beta=jnp.swapaxes(beta, 0, 1)), dtype=jnp.bfloat16)
        return final, jnp.swapaxes(out, 0, 1)

    gla_shapes = (*std_shapes[:4], jax.ShapeDtypeStruct((seq, batch, hv, dk), jnp.float32), std_shapes[5])
    with generation.assumed("sm90"), generation.chosen(gated_delta_rule="mosaic_gpu"):
        assert set(_routes("gated_delta_rule", lambda: jax.eval_shape(direct_gla, *gla_shapes))) == {
            "mosaic_gpu"}
        with pytest.raises(KernelRefused):
            jax.eval_shape(
                lambda *a: (lambda p, pull: (p, pull(p)))(*jax.vjp(direct_gla, *a)), *gla_shapes)
        assert not _routes("gated_delta_rule", lambda: dew.jit(bf16_per_key_gla_scan).trace(*gla_shapes))
        vjp_out, vjp_grads = jax.eval_shape(
            lambda *a: (lambda p, pull: (p, pull(p)))(*jax.vjp(dew.jit(bf16_per_key_gla_scan), *a)),
            *gla_shapes)
        assert vjp_out[1].shape == (seq, batch, hv, dv) and len(vjp_grads) == len(gla_shapes)


def _scan_bf16_state_init(step):
    """Return a bounded GDN scan whose fp32 state initializer is losslessly widened from bf16."""
    def scan_fn(state, q, k, v, g, beta):
        s_in = _bounded_box(state, 0.125).astype(q.dtype).astype(jnp.float32)
        return jax.lax.scan(step, s_in, (_bounded_box(q, 0.125), _bounded_box(k, 0.125), _bounded_box(v),
                                         jnp.minimum(g, 0.0), jax.nn.sigmoid(beta)))
    return scan_fn


@jax.jit
def forced_fla_delta(state, q, k, v, g, beta):
    from dew.nn.kernels import recurrence, recurrence_chunk

    return recurrence_chunk.chunk(
        recurrence.Hooks(decay="scalar", delta=True),
        recurrence_chunk.Chunk(
            state=state, query=jnp.swapaxes(q, 0, 1), key=jnp.swapaxes(k, 0, 1),
            value=jnp.swapaxes(v, 0, 1), log_decay=jnp.swapaxes(g, 0, 1),
            beta=jnp.swapaxes(jax.nn.sigmoid(beta), 0, 1)), dtype=jnp.bfloat16)


def _assert_fla_cancel_preserved(scan_fn, state, q, k, v, g, beta, *, token_idx: int, expected: float,
                                 fla_expected: float = 0.0):
    """Assert direct forced FLA rounds `token_idx` to `fla_expected` while `dew.jit(scan_fn)` preserves
    exact cancellation matching `jax.jit(scan_fn)` bit-for-bit."""
    with generation.chosen(gated_delta_rule="fla"):
        fla_out, _ = forced_fla_delta(state, q, k, v, g, beta)
        assert float(np.asarray(fla_out, np.float32)[0, token_idx, 0, 0]) == fla_expected
        recognized, written, _ = recurrence_programs(scan_fn)
        ref_fin, ref_out = written(state, q, k, v, g, beta)
        got_fin, got_out = recognized(state, q, k, v, g, beta)
        np.testing.assert_array_equal(np.asarray(got_fin), np.asarray(ref_fin))
        np.testing.assert_array_equal(np.asarray(got_out, np.float32), np.asarray(ref_out, np.float32))
        assert float(np.asarray(got_out, np.float32)[token_idx, 0, 0, 0]) == expected


def test_a_region_traced_again_under_an_explicit_mesh_keeps_its_operands_shardings():
    """A program typed under an Explicit mesh and traced again at its operands' types
    (`normal_form.canonical`, as recognition reads a region: `forms.typed`, `forms.meshed`), under another
    context's mesh (a pass run under an Auto mesh), keeps each operand's sharding and its mesh: a dot whose
    batch axis one operand carries in and the program reshards the other to holds them alike, and a reshape
    of its product binds under the operands' mesh, where an operand traced again unsharded met the resharded
    one, and a typed one met the context's Auto mesh (a looped decoder's gathered block, every remat)."""
    from dew.algebra import normal_form
    from dew.algebra.forms import aval

    devices = jax.devices()[:2]
    explicit = jax.make_mesh((2,), ("fsdp",), (jax.sharding.AxisType.Explicit,), devices=devices)
    with jax.set_mesh(explicit):
        spec = jax.sharding.PartitionSpec("fsdp", None, None)
        placed = jax.sharding.NamedSharding(explicit, spec)
        left = jax.ShapeDtypeStruct((2, 4, 8), jnp.float32, sharding=placed)
        right = jax.ShapeDtypeStruct((2, 8, 3), jnp.float32, sharding=placed)
        closed = jax.make_jaxpr(lambda a, b: jnp.einsum(
            "bij,bjk->bik", a, jax.sharding.reshard(b, spec)).reshape(2, 12))(left, right)
    with jax.set_mesh(jax.make_mesh((2,), ("fsdp",), (jax.sharding.AxisType.Auto,), devices=devices)):
        found = normal_form.canonical(closed)
    assert [aval(var).sharding.spec for var in found.jaxpr.outvars] == [
        aval(var).sharding.spec for var in closed.jaxpr.outvars]


@pytest.mark.mesh(devices=2)
def test_a_recurrences_kernels_are_asked_apart_for_each_placement_of_its_operands():
    """A recurrence's kernel probes (`recognize._recurrence_kernels`) over operands of one shape and dtype
    on one Explicit mesh, replicated and split, in either order: each placement's probe traces its call at
    its own types (`forms.typed`), where a key of shapes and dtypes alone handed the second placement the
    first's probe, traced at the other's types (row 15820)."""
    from jax.core import ShapedArray
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.algebra import recognize
    from dew.algebra.forms import aval

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    placements = {"replicated": PartitionSpec(), "split": PartitionSpec(None, "data")}
    traced = []

    def call(*values):
        avals = [jax.typeof(value) for value in values]
        traced.append(tuple(aval.sharding.spec for aval in avals if isinstance(aval, ShapedArray)))
        return values[0]

    with jax.set_mesh(mesh):
        operands = {name: jax.make_jaxpr(lambda *values: values)(
            *(jax.ShapeDtypeStruct((8, 2, 4), jnp.float32, sharding=NamedSharding(mesh, spec))
              for _ in range(2))).jaxpr.invars for name, spec in placements.items()}
        for order in (("replicated", "split"), ("split", "replicated")):
            recognize._RECURRENCE_ROUTES.clear()
            traced.clear()
            for name in order:
                recognize._recurrence_kernels(call, operands[name], (), vjp=False)
            expected = [tuple(aval(var).sharding.spec for var in operands[name]) for name in order]
            assert traced == expected and expected[0] != expected[1], (order, traced)


@pytest.mark.mesh(devices=2)
def test_a_norm_over_rows_split_on_an_explicit_axis_is_reported_where_unwritten():
    """A plain program's RMSNorm over rows split on a mesh whose one axis is Explicit (a value's sharding its
    type), through `dew.jit` on an H100, traces: its normal form types each value it erases or lifts by that
    value's own sharding (`normal_form._erased`, `_lifted`: the whole result's spec on a value of another rank
    raised). Its region's call, traced over its inputs' shapes and dtypes, makes `bfloat16[256,1024]` beside
    the region's own `bfloat16[256@data,1024]`, so the region is not written and its route is reported
    refused (`fusion.UNWRITTEN`), where it was dropped with no report (row 10691). Typed whole there, a
    product region's replay contracted over the sharded axis with no output sharding, which JAX refuses."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    import dew
    from dew.algebra import fusion

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    program, _, (rows, weight) = NORM_FORMS["plain RMSNorm"]
    split, whole = NamedSharding(mesh, PartitionSpec("data")), NamedSharding(mesh, PartitionSpec())
    with jax.set_mesh(mesh), generation.assumed("sm90"), generation.routes() as found:
        dew.jit(program).trace(jax.ShapeDtypeStruct(rows, jnp.bfloat16, sharding=split),
                               jax.ShapeDtypeStruct(weight, jnp.bfloat16, sharding=whole))
    assert any(route.choice == "rms_norm" and route.refusal is not None
               and route.refusal.code == fusion.UNWRITTEN for route in found)


@pytest.mark.parametrize("taken", ["kernel", "xla"])
def test_a_region_whose_call_makes_other_types_is_reported_as_each_route_ran(taken):
    """A region the compile point writes (a norm Dew's kernel takes on an H100, `recognize.recognized`) whose
    written call makes other types than the region's own (`jax_core.typematch`: here its outputs widened to
    float32) is not written, its equations kept as traced, and every route its call took is reported: one
    to a kernel of Dew's as XLA's, refused for it (`fusion.UNWRITTEN`, row 10719: dropped with no report),
    and one its call took to XLA already as it ran, which reaches no other report (row 10879)."""
    from dew.algebra import fusion, recognize

    closed = jax.make_jaxpr(_norm_of)(jax.ShapeDtypeStruct((256, 256), jnp.bfloat16),
                                      jax.ShapeDtypeStruct((256,), jnp.bfloat16))
    with generation.assumed("sm90"):
        (region,) = recognize.recognized(closed, fusion.Index(closed), recognize.NORMS)

        def widened(*values):
            with generation.chosen(**({"rms_norm": "xla"} if taken == "xla" else {})):
                return jax.tree.map(lambda value: value.astype(jnp.float32), region.call(*values))

        with generation.routes() as found:
            spliced = fusion._spliced(closed.jaxpr, [region._replace(call=widened, key=(region.key, taken))])
    assert spliced is closed.jaxpr
    if taken == "xla":
        assert any(route.choice == "rms_norm" and route.kernel == "xla" for route in found)
    else:
        assert any(route.refusal is not None and route.refusal.code == fusion.UNWRITTEN for route in found)


@pytest.mark.parametrize("case", ["natural", "grouped_scaled"])
def test_a_plain_gated_delta_net_scan_runs_dews_recurrence_kernel_through_dew_jit(case):
    """A plain-JAX `jax.lax.scan` gated delta rule compiled through `dew.jit` on an assumed H100 lowers to
    Dew's chunked recurrence kernel (`RECURRENCES`, row 3450) across operand orders, grouped heads, query
    scales, and natural non-`swapaxes` outer products; under the interpreted template it matches Dew's own
    chunked call bit-for-bit, and its rewritten portable math holds check 1 against the plain scan."""
    from reference_error import assert_as_exact

    from dew.algebra.recognize import KEPT
    from dew.nn.kernels import recurrence, recurrence_chunk

    seq, batch, hk, hv, dk, dv = 64, 1, (2 if case == "natural" else 1), 2, 64, 64
    scale = None if case == "natural" else (64.0 ** -0.5)
    hooks = recurrence.Hooks(decay="scalar", delta=True, scale=scale)
    state_s = jax.ShapeDtypeStruct((batch, hv, dk, dv), jnp.float32)
    q_s = jax.ShapeDtypeStruct((seq, batch, hk, dk), jnp.bfloat16)
    k_s = jax.ShapeDtypeStruct((seq, batch, hk, dk), jnp.bfloat16)
    v_s = jax.ShapeDtypeStruct((seq, batch, hv, dv), jnp.bfloat16)
    g_s = jax.ShapeDtypeStruct((seq, batch, hv), jnp.float32)
    b_s = jax.ShapeDtypeStruct((seq, batch, hv), jnp.bfloat16)
    if case == "natural":
        fn, shapes = _gdn_scan_natural, (state_s, q_s, k_s, v_s, g_s, b_s)
    else:
        fn, shapes = _gdn_scan_grouped_scaled, (state_s, g_s, v_s, q_s, b_s, k_s)

    def own(state, q, k, v, g, beta):
        s_in, v_in = _bounded_box(state, 0.125).astype(q.dtype).astype(jnp.float32), _bounded_box(v)
        q_n, k_n, b_n = _l2norm(q), _l2norm(k), jax.nn.sigmoid(beta)
        neg_g = jnp.minimum(g, 0.0) if case == "natural" else -jax.nn.softplus(g)
        out, final = recurrence_chunk.chunk(
            hooks, recurrence_chunk.Chunk(
                state=s_in, query=jnp.swapaxes(q_n, 0, 1), key=jnp.swapaxes(k_n, 0, 1),
                value=jnp.swapaxes(v_in, 0, 1), log_decay=jnp.swapaxes(neg_g, 0, 1),
                beta=jnp.swapaxes(b_n, 0, 1)), dtype=jnp.bfloat16)
        return final, jnp.swapaxes(out, 0, 1)
    recognized, written, portable = recurrence_programs(fn)
    own = jax.jit(own)
    with generation.assumed("sm90"):
        assert not _routes("gated_delta_rule", lambda: written.trace(*shapes))
        expected = {kernel for kernel in _routes(
            "gated_delta_rule", lambda: own.trace(state_s, q_s, k_s, v_s, g_s, b_s)) if kernel not in KEPT}
        assert expected and set(_routes("gated_delta_rule", lambda: recognized.trace(*shapes))) == expected

    def draw(seed: int):
        rng = np.random.default_rng(101 + seed)
        state = jnp.asarray(rng.standard_normal((batch, hv, dk, dv)) * 0.02, jnp.bfloat16).astype(jnp.float32)
        q = jnp.asarray(rng.standard_normal((seq, batch, hk, dk)), jnp.bfloat16)
        k = jnp.asarray(rng.standard_normal((seq, batch, hk, dk)), jnp.bfloat16)
        v = jnp.asarray(rng.standard_normal((seq, batch, hv, dv)) * 0.2, jnp.bfloat16)
        g = jnp.asarray((rng.uniform(-1.0, -0.05, (seq, batch, hv)) if case == "natural"
                         else rng.uniform(-1.0, 1.0, (seq, batch, hv))).astype(np.float32))
        beta = jnp.asarray(rng.uniform(-2.5, 0.0, (seq, batch, hv)), jnp.bfloat16)
        return (state, q, k, v, g, beta) if case == "natural" else (state, g, v, q, beta, k)

    sample = draw(0)
    own_sample = sample if case == "natural" else (sample[0], sample[3], sample[5], sample[2], sample[1],
                                                   sample[4])
    with generation.chosen(gated_delta_rule="mosaic_gpu"):
        got_final, got_out = recognized(*sample)
        ref_final, ref_out = own(*own_sample)
    np.testing.assert_array_equal(np.asarray(got_final), np.asarray(ref_final))
    np.testing.assert_array_equal(np.asarray(got_out), np.asarray(ref_out))

    def truth(*args):
        if case == "natural":
            return _gdn_scan_f64_truth(*args, scale=scale, softplus=False)
        state, g, v, q, beta, k = args
        return _gdn_scan_f64_truth(state, q, k, v, g, beta, scale=scale, softplus=True)

    assert_as_exact(portable, written, draw,
                    f"dew.jit gated delta scan ({case})", seeds=8, truth_fn=truth)


def test_non_matching_or_barred_recurrence_scans_stay_as_written():
    """Reverse scans, narrow bf16 state carries, checkpointed step bodies, mismatched step arithmetic,
    unconstrained or partially concatenated decays, unbounded Q/K/beta ranges, fp32 write gates beside bf16
    operands, and transposed-iota perturbations never lower through `RECURRENCES`; deep diamond DAGs before
    transpose canonicalize in linear time."""
    import dew
    from dew.algebra import normal_form

    seq, batch, hv, dk, dv = 64, 2, 2, 64, 64
    state_f32 = jax.ShapeDtypeStruct((batch, hv, dk, dv), jnp.float32)
    state_bf16 = jax.ShapeDtypeStruct((batch, hv, dk, dv), jnp.bfloat16)
    q_s = jax.ShapeDtypeStruct((seq, batch, hv, dk), jnp.bfloat16)
    k_s = jax.ShapeDtypeStruct((seq, batch, hv, dk), jnp.bfloat16)
    v_s = jax.ShapeDtypeStruct((seq, batch, hv, dv), jnp.bfloat16)
    g_s = jax.ShapeDtypeStruct((seq, batch, hv), jnp.float32)
    b_bf16 = jax.ShapeDtypeStruct((seq, batch, hv), jnp.bfloat16)
    b_f32 = jax.ShapeDtypeStruct((seq, batch, hv), jnp.float32)
    std_shapes = (state_f32, q_s, k_s, v_s, g_s, b_bf16)
    cases = [
        (_gdn_make_scan(_gdn_make_step(batch, hv), reverse=True), std_shapes),
        (_gdn_make_scan(_gdn_make_step(batch, hv, narrow_state=True)),
         (state_bf16, q_s, k_s, v_s, g_s, b_bf16)),
        (_gdn_make_scan(jax.checkpoint(_gdn_make_step(batch, hv))), std_shapes),
        (_gdn_make_scan(_gdn_make_step(batch, hv, subtract=False)), std_shapes),
        (_gdn_make_scan(_gdn_make_step(batch, hv), clamp_g=False), std_shapes),
        (_gdn_make_scan(_gdn_make_step(batch, hv), mixed_concat_g=True), std_shapes),
        (_gdn_make_scan(_gdn_make_step(batch, hv), bound_inputs=False), std_shapes),
        (_gdn_scan_natural, (state_f32, q_s, k_s, v_s, g_s, b_f32)),
        (_gdn_make_scan(_gdn_make_step(batch, hv, perturb_iota=True)), std_shapes),
    ]
    with generation.assumed("sm90"):
        for fn, shapes in cases:
            assert not _routes("gated_delta_rule", lambda f=fn, s=shapes: dew.jit(f).trace(*s))

    # Deep shared diamond DAG before transpose stays linear in graph size under `normal_form.canonical`.
    def diamond_transpose(a, b):
        outer = a[:, None] * b[None, :]
        for _ in range(30):
            outer = jnp.sin(outer) + jnp.cos(outer)
        return jnp.swapaxes(outer, 0, 1)

    closed = jax.make_jaxpr(diamond_transpose)(jax.ShapeDtypeStruct((4,), jnp.float32),
                                               jax.ShapeDtypeStruct((4,), jnp.float32))
    canon = normal_form.canonical(closed)
    assert not any(eq_.primitive is jax.lax.transpose_p for eq_ in canon.jaxpr.eqns)
