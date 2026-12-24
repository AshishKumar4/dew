"""Compile-point region recognition (`dew.algebra.recognize`, docs/design/algebra.md §2): plain-program
attention, norms, SwiGLU and recurrences, barrier refusals, and unwritten-region reporting."""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_algebra_fusion import assert_gradients, ran

from dew.nn.kernels import generation


def jax_attention(*, causal: bool):
    """jax.nn's attention as a plain program writes it."""
    def attend(q, k, v):
        return jax.nn.dot_product_attention(q, k, v, is_causal=causal, implementation="xla")
    return attend


SPELLINGS = {"jax.nn causal, grouped": (jax_attention(causal=True), 2, True),
             "jax.nn, grouped": (jax_attention(causal=False), 2, False)}
"""Each plain program's attention, its key heads over 4 query heads, and whether it is causal."""


def _routes(choice, trace) -> list[str]:
    choices = (choice,) if isinstance(choice, str) else choice
    with generation.routes() as found:
        trace()
    return [route.kernel for route in found if route.choice in choices]


def _compare_routes(choice, source, recognized, own, shapes, *, reference_shapes=None, keepers=None):
    """The ordinary trace has no Dew call. The recognized one must use the eligible direct route."""
    from dew.algebra.recognize import KEPT

    def kernels(program, args):
        routes = set(_routes(choice, lambda: program.trace(*args)))
        return routes - {"xla"} if choice == ("rms_norm", "swiglu") else routes

    assert not kernels(source, shapes)
    expected = set() if own is None else kernels(own, reference_shapes or shapes) - KEPT
    if keepers is not None:
        expected.intersection_update(keepers)
    assert kernels(recognized, shapes) == expected
    return expected


def _attention_on_par(name, attend, arguments, keepers, *, heads, draw, **oracle):
    """Compare the compiled plain program to Dew's route, then check its outputs and gradients."""
    from attention_oracle import attention_on_par

    import dew
    from dew.nn.attention import scaled_dot_product_attention

    shapes = tuple(jax.ShapeDtypeStruct((2, 128, n, 64), jnp.bfloat16) for n in (4, heads, heads))
    recognized = dew.jit(attend)

    def own(q, k, v):
        return scaled_dot_product_attention(q, k, v, scale_logits=True, **arguments(q, k, v))

    with generation.assumed("sm90"):
        expected = _compare_routes("attention", jax.jit(attend), recognized,
                                   None if arguments is None else jax.jit(own), shapes, keepers=keepers)
        if heads != 4:
            assert expected
            with generation.chosen(attention="rime"):
                assert "rime" in _routes("attention", lambda: recognized.trace(*shapes))
    with generation.chosen(attention="rime"):
        attention_on_par(recognized, attend, draw, f"dew.jit {name}", **oracle)


@pytest.mark.parametrize("spelling", list(SPELLINGS))
def test_a_plain_programs_attention_runs_dews_kernel_through_dew_jit(spelling):
    from attention_oracle import kept
    from contract_support import normal_drawn

    attend, heads, causal = SPELLINGS[spelling]
    q, kv = (1, 16, 4, 32), (1, 16, heads, 32)
    _attention_on_par(spelling, attend, lambda *_: {"causal": causal}, None, heads=heads,
                      draw=normal_drawn(37, q, kv, kv, q, dtype=jnp.bfloat16),
                      keep=kept(16, 16, causal=causal))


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
    """float32 over bfloat16 or float32 operands, the operands' own where wider (float64 is its own truth)."""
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
    """`jax.nn.dot_product_attention` under those arguments written out at its operands' width (jax.nn's own
    runs its softmax in float32 whatever its operands', no float64 truth of itself)."""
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
        frozenset({"rime"})),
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
"""Each form's program, Dew's arguments for it (None where none computes it), its float64 truth, and the
kernels that read each row as it does (None: every one). A row -inf masks wholly is NaN as written; a
finite fill reads it as its values' mean; the template reads it NaN, FlashAttention and cuDNN zero."""


@pytest.mark.parametrize("form", list(FORMS))
def test_a_plain_programs_attention_under_each_form_runs_the_kernel_dews_own_call_takes(form):
    from attention_oracle import kept
    from contract_support import normal_drawn

    attend, arguments, exact, keepers = FORMS[form]
    length = 32 if form == "a causal window" else 16
    draw = normal_drawn(41, *((1, length, 1, 32),) * 4, dtype=jnp.bfloat16)
    # Size a singleton row by dP and D before cancellation in the reference's gradient.
    if form == "a softcap":
        oracle = {"keep": kept(length, length, causal=True), "softcap": SOFTCAP}
    elif form == "a causal window":
        oracle = {"keep": kept(length, length, causal=True, sliding_window=WINDOW)}
    else:
        oracle = {"truth": lambda *x: exact(*(a.astype(jnp.float64) for a in x))}
    _attention_on_par(form, attend, arguments, keepers, heads=4, draw=draw, **oracle)


def massless_bias(q, k):
    """`input_bias` with its first query's row -inf at every key: an unmasked row of no mass."""
    return input_bias(q, k).at[:, :, 0, :].set(-jnp.inf)


def biased_without_mass(q, k, v):
    """jax.nn's attention under `massless_bias`, unmasked: its first query's rows read NaN, as written."""
    return jax.nn.dot_product_attention(q, k, v, bias=massless_bias(q, k), implementation="xla")


def test_a_scan_transposed_from_a_reverse_one_reads_as_written_under_the_pass():
    """A scan JAX transposes from a reverse one declares its operands as one tree, no tuple of groups
    (`FTPyTree`): the pass reads its groups by their counts (`programs.scan_counts`), never a tuple's
    elements, and the pullback computes as written."""
    from dew import algebra

    def loss(carry, xs):
        final, ys = jax.lax.scan(lambda carry, x: (0.5 * carry + x, carry), carry, xs, reverse=True)
        return jnp.sum(final) + jnp.sum(ys * ys)

    stepped = jax.grad(loss, argnums=(0, 1))
    operands = (jnp.full((2,), 2.0, jnp.float32), jnp.arange(6.0, dtype=jnp.float32).reshape(3, 2))
    with generation.assumed("sm90"):
        made = jax.jit(algebra.rewritten(stepped, kernels=True))(*operands)
    for each, written in zip(made, jax.jit(stepped)(*operands), strict=True):
        np.testing.assert_array_equal(np.asarray(each), np.asarray(written))


def test_a_plain_programs_row_of_no_mass_reads_as_written_under_the_pass():
    """A row a bias makes -inf at every key is written as Dew's call on an H100 naming the template, and reads
    NaN exactly where the program does (row 14116)."""
    from contract_support import normal_drawn

    import dew

    shapes = (jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.bfloat16),) * 3
    with generation.assumed("sm90"), generation.chosen(attention="rime"):
        assert "rime" in _routes("attention", lambda: dew.jit(biased_without_mass).trace(*shapes))
    q, k, v = normal_drawn(43, *((2, 64, 4, 32),) * 3, dtype=jnp.bfloat16)(0)
    written = np.isnan(np.asarray(biased_without_mass(q, k, v), np.float32))
    with generation.chosen(attention="rime"):
        rewritten = np.isnan(np.asarray(dew.jit(biased_without_mass)(q, k, v), np.float32))
    assert written[:, 0].all() and not written[:, 1:].any()
    np.testing.assert_array_equal(rewritten, written)


def windowed_without_fill(q, k, v):
    """A causal window of WINDOW keys over the queries and keys as they come, its hidden logits -inf."""
    logits = jnp.einsum("bqhd,bkhd->bhqk", q, k, preferred_element_type=_wide(q)) * q.shape[-1] ** -0.5
    rows, keys = jnp.arange(q.shape[1])[:, None], jnp.arange(k.shape[1])[None, :]
    weights = jax.nn.softmax(jnp.where((keys <= rows) & (rows < keys + WINDOW), logits, -jnp.inf),
                             axis=-1).astype(v.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, v)


@pytest.mark.parametrize(("queries", "taken"), [(65, True), (79, True), (80, False), (96, False)])
def test_a_window_over_more_queries_than_keys_runs_the_template_where_every_row_sees_a_key(queries, taken):
    """For 64 keys on H100, up to 79 queries use the template and hold check 1. From 80,
    whose last rows see no key, the program runs as written, NaN exactly where it is."""
    from attention_oracle import attention_on_par, kept
    from contract_support import normal_drawn

    import dew

    keys, width = 64, 32
    q_shape, kv_shape = (1, queries, 1, width), (1, keys, 1, width)
    shapes = tuple(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in (q_shape, kv_shape, kv_shape))
    recognized = dew.jit(windowed_without_fill)
    (gpu,) = generation.compile_only_gpus("sm90", 1)
    with jax.default_device(gpu), generation.chosen(attention="rime"):
        routes = _routes("attention", lambda: recognized.trace(*shapes))
    assert ("rime" in routes) == taken
    if taken:
        draw = normal_drawn(47, q_shape, kv_shape, kv_shape, q_shape, dtype=jnp.bfloat16)
        with generation.chosen(attention="rime"):
            attention_on_par(recognized, windowed_without_fill, draw,
                             f"dew.jit {queries} queries' window", keep=kept(queries, keys, causal=True,
                                                                              sliding_window=WINDOW))
        return
    q, k, v = normal_drawn(47, q_shape, kv_shape, kv_shape, dtype=jnp.bfloat16)(0)
    written = np.isnan(np.asarray(windowed_without_fill(q, k, v), np.float32))
    with generation.chosen(attention="rime"):
        rewritten = np.isnan(np.asarray(recognized(q, k, v), np.float32))
    assert written[:, keys + WINDOW - 1:].all() and not written[:, :keys + WINDOW - 1].any()
    np.testing.assert_array_equal(rewritten, written)


def _kernels_taken(trace) -> list[str]:
    """The attention kernels `trace()` writes calls of, or the one this host refuses to write."""
    from dew.nn.kernels.selection import Unlowerable

    try:
        return _routes("attention", trace)
    except Unlowerable as unlowered:
        return [unlowered.kernel]


@pytest.mark.parametrize(("form", "queries"), [("unmasked", 64), ("a causal window", 72)])
def test_a_plain_programs_attention_differentiated_forward_takes_no_reverse_only_kernel(form, queries):
    """Forward AD over `dew.jit` targeting H100 with reverse-only cuDNN makes no cuDNN call
    of it outside `forward_mode_attention` and takes it inside, before and after the compile point, and of a
    `dew.jit` around the program's `jax.jit` after that compile point."""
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
    """On the cuDNN route, take `jax.jvp` of `dew.jit` in both orders around `forward_mode_attention`,
    and of a `dew.jit` around a `jax.jit`, on par with the written program's JVP (check 1)."""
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
    """For an H100 naming cuDNN: a row of no mass, which cuDNN reads 0, stays XLA's; `unbiased` is written as
    Dew's call, refused here as the GPU's own cuDNN program (row 4616)."""
    import dew
    from dew.nn.kernels.selection import Unlowerable

    shapes = (jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.bfloat16),) * 3
    with generation.assumed("sm90", portable=True), generation.chosen(attention="cudnn"):
        assert not _routes("attention", lambda: dew.jit(biased_without_mass).trace(*shapes))
        with pytest.raises(Unlowerable):
            dew.jit(unbiased).trace(*shapes)


def a_plain_programs_row_of_no_mass_is_left_off_cudnn() -> None:
    """On this GPU naming cuDNN: Dew's own biased call takes cuDNN, whose row of no mass reads a number, and
    `dew.jit` leaves the program as written, NaN where it is (row 14116)."""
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
    """Causal attention with a change to its meaning per keyword. A finite fill, logits
    rounded by `logits_cast`, an initial maximum above the logits, a different row's sum, the sum cast
    through `sum_cast`, or queries divided by `root` (Flax's form, its masked logits its dtype's least)."""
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
    """Attention whose weights a platform choice doubles on CUDA alone stays XLA's on an H100."""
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
    """Causal attention with filled masked logits on a mesh splitting the sequence, where Dew's call takes no
    fill, computes as written."""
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
    """Attention scaled after its product or by dividing queries by sqrt(D), filled with -inf or a
    finite constant, runs Dew's kernel on an H100 in bf16; any other step keeps it XLA's, as does an fp32
    call, which no kernel of Dew's takes there (XLA's measured faster, `attention_kernels.MEASURED`'s fp32
    cell, and Rime's plan admits none at this width)."""
    import dew

    options = dict(options)
    dtype = options.pop("dtype", jnp.bfloat16)
    shapes = (jax.ShapeDtypeStruct((1, 16, 16, 32), dtype),) * 3
    with generation.assumed("sm90"):
        routes = _routes("attention", lambda: dew.jit(written_out(**options)).trace(*shapes))
    taken = variant in ("attention", "finite fill", "attention by a root") and dtype != jnp.float32
    assert bool(routes) == taken, routes


@pytest.mark.parametrize("order", [("xla", "rime"), ("rime", "xla")],
                         ids=["xla first", "template first"])
def test_a_bodys_attention_takes_each_scopes_kernel_choice(order):
    """Attention in a scanned body of a held jaxpr takes each trace's own kernel choice, in either order."""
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
            assert bool(routes) == (choice == "rime"), (choice, routes)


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
    """Dew's (torch's) gated product: the activation in float32, rounded once, times the up projection."""
    return jax.nn.silu(a.astype(_wide(a))).astype(a.dtype) * b


def dews_gated_product(a, b):
    """A gated product with Dew's own silu (one logistic, a declared derivative)."""
    from dew.nn.activations import silu

    return silu(a) * b


def _norms_rewritten(fn, *operands):
    """`fn`'s first output with its norms written as the compile point writes them on an H100."""
    shapes = [jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)) for x in operands]
    written, _ = _norms_written(fn, *shapes)
    return written(*operands)[0]


def _norms_written(fn, *shapes, families=None):
    """`fn` with each H100 region selected under `families` (`recognize.NORMS`) written as
    Dew's call, run here on its portable arithmetic; and how many were written."""
    from jax.extend.core import jaxpr_as_fun

    from dew.algebra import fusion, recognize

    closed = jax.make_jaxpr(fn)(*shapes)
    with generation.assumed("sm90"):
        written = recognize.recognized(closed, fusion.Index(closed),
                                       recognize.NORMS if families is None else families)
    return jaxpr_as_fun(closed.replace(jaxpr=fusion._spliced(closed.jaxpr, written))), len(written)


def residual_rms(x, branch, w):
    """A pre-norm block's seam: the stream, its RMSNorm, and the stream read on after it."""
    stream = x + branch
    return widened_rms(stream, w) + stream


def gated_rms(x, gate, w):
    """Qwen3-Next's gated RMSNorm: fp32 statistics, the weight, then the gate's SiLU, cast once."""
    widened = x.astype(_wide(x))
    inverse = jax.lax.rsqrt(jnp.mean(widened * widened, axis=-1, keepdims=True) + 1e-6)
    return (widened * inverse * w.astype(_wide(w)) * jax.nn.silu(gate.astype(_wide(gate)))).astype(x.dtype)


def packed_swiglu(gate_up):
    """A packed gate|up projection's SwiGLU, its two halves sliced out."""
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
    """Each RMSNorm or SwiGLU through `dew.jit` takes the same H100 kernel as Dew's own call,
    and holds check 1 against the program as written."""
    import dew

    program, own, sizes = NORM_FORMS[form]
    shapes = [jax.ShapeDtypeStruct(size, jnp.bfloat16) for size in sizes]
    with generation.assumed("sm90"):
        taken = _compare_routes(("rms_norm", "swiglu"), jax.jit(program), dew.jit(program), jax.jit(own),
                                shapes)
    # Written where Dew's own call takes a kernel (a residual seam's stays XLA's, as its own call does).
    _norm_gradients(form, program, sizes, 43, recognized=bool(taken))


def _norm_gradients(name, program, sizes, seed, *, recognized=False):
    from contract_support import normal_drawn

    shapes = [jax.ShapeDtypeStruct(size, jnp.bfloat16) for size in sizes]
    written, found = _norms_written(program, *shapes)
    if recognized:
        assert found == 1
    draw = normal_drawn(seed, *sizes, jax.eval_shape(program, *shapes).shape, dtype=jnp.bfloat16)
    assert_gradients(f"dew.jit {name}", lambda *x: written(*x)[0], program, draw)


def checkpointed_swiglu(a, b):
    """A SwiGLU whose sigmoid alone is checkpointed: what its derivative saves is the user's choice."""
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
    """A norm-shaped program dividing by a host constant it closes over (rows 10008, 10009)."""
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


@pytest.mark.parametrize("name", list(WRITTEN_AS_PROGRAMS))
def test_the_compile_point_writes_a_program_by_its_own_values(name):
    """In either tracing order each program writes its own norms and holds check 1 (row
    4783): a statistic over twice the width or of permuted elements is no norm."""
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
    """A residual stream another value reads before its norm holds check 1 once its norm is written."""
    from contract_support import normal_draw
    from reference_error import as_given, assert_as_exact

    from dew.parity import FEWEST_SEEDS

    rows = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    shapes = (rows, rows, jax.ShapeDtypeStruct((256,), jnp.bfloat16))
    written, _ = _norms_written(_stream_read_early, *shapes)
    assert_as_exact(as_given(lambda x, branch, w: tuple(written(x, branch, w))), _stream_read_early,
                    lambda seed: normal_draw(seed, (256, 256), (256, 256), (256,), dtype=jnp.bfloat16),
                    "a stream read before its norm, written", seeds=FEWEST_SEEDS)


@jax.custom_jvp
def _doubled_identity(x):
    return x


@_doubled_identity.defjvp
def _doubled_identity_tangent(primals, tangents):
    return primals[0], 2 * tangents[0]


def _drawn_rows(seed: int, dtype):
    from contract_support import normal_draw

    return normal_draw(seed, (256, 256), (256,), dtype=dtype)


KEPT_AS_WRITTEN = {
    "a stopped row's gradient": (
        jax.grad, lambda x, w: _norm_of(jax.lax.stop_gradient(x), w).astype(jnp.float32).sum(),
        lambda: _drawn_rows(4785, np.float32)),
    "the sign of a gate less a negative zero": (
        lambda program: lambda *operands: jnp.signbit(program(*operands)),
        lambda g, u: gated_product_of(g - jnp.asarray(-0.0, g.dtype), u),
        lambda: (np.full((256, 256), -0.0, jnp.bfloat16), np.ones((256, 256), jnp.bfloat16))),
    "a row's gradient under its own derivative rule": (
        jax.grad, lambda x, w: _norm_of(jax.jit(_doubled_identity)(x), w).astype(jnp.float32)[0, 0],
        lambda: _drawn_rows(4786, jnp.bfloat16)),
}
"""Programs reading a norm or SwiGLU through what they state themselves (a transform, the program, its
operands): a stopped gradient, a gate less a negative zero at -0.0, and a custom JVP doubling its tangent."""


@pytest.mark.parametrize("case", list(KEPT_AS_WRITTEN))
def test_a_norm_read_through_the_programs_own_statement_computes_as_written(case):
    transform, program, drawn = KEPT_AS_WRITTEN[case]
    operands = drawn()
    np.testing.assert_array_equal(
        np.asarray(ran(transform(functools.partial(_norms_rewritten, program)), f"{case}, its norm written",
                       *operands)),
        np.asarray(ran(transform(program), f"{case} as written", *operands)))


def test_a_norm_of_a_row_an_effect_reads_keeps_the_effect():
    """A norm of a row a nested program passes through a host callback keeps the callback once rewritten."""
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


def _through_a_ref(value):
    """`value` held in a ref and read back (`jax.new_ref`): a ref's making and its read, stateful equations
    over a value of no array type, between the value and what reads it."""
    return jax.new_ref(value)[...]


READ_THROUGH_REFS = {
    "a norm's rows": (lambda x, w: _norm_of(_through_a_ref(x), w), ((256, 256), (256,))),
    "a norm's weight": (lambda x, w: _norm_of(x, _through_a_ref(w)), ((256, 256), (256,))),
    "a gated product's up projection": (lambda g, u: gated_product_of(g, _through_a_ref(u)),
                                        ((256, 256), (256, 256))),
}
"""An RMSNorm and a SwiGLU an operand of which the program reads back from a ref."""


@pytest.mark.parametrize("case", list(READ_THROUGH_REFS))
def test_a_norm_or_gated_product_read_back_from_a_ref_is_written_and_computes_as_written(case):
    """An RMSNorm's rows or weight, or a SwiGLU's up projection, read back from a ref: the search for the
    region's operands stops at the ref's read, a stateful equation over a ref, and takes the value read as
    the operand; the region is written and holds check 1."""
    from contract_support import normal_draw
    from reference_error import as_given, assert_as_exact

    from dew.parity import FEWEST_SEEDS

    program, extents = READ_THROUGH_REFS[case]
    shapes = (jax.ShapeDtypeStruct(extent, jnp.bfloat16) for extent in extents)
    written, found = _norms_written(program, *shapes)
    assert found == 1
    assert_as_exact(as_given(lambda *operands: tuple(written(*operands))),
                    lambda *operands: (program(*operands),),
                    lambda seed: normal_draw(seed, *extents, dtype=jnp.bfloat16), case, seeds=FEWEST_SEEDS)


@pytest.mark.parametrize("program", list(NEAR_NORMS))
def test_a_plain_program_near_a_norm_computes_as_written(program):
    """A program resembling an RMSNorm or SwiGLU without being one holds check 1 through the compile point."""
    _norm_gradients(program, NEAR_NORMS[program], ((256, 256), (256,)), 47)


@pytest.mark.parametrize("enclosing", ["jit", "grad"])
def test_a_norm_whose_epsilon_an_enclosing_trace_closes_over_compiles_through_dew_jit(enclosing):
    """An RMSNorm whose epsilon comes from an enclosing JIT or gradient runs on H100 and computes as
    written, bitwise."""
    import dew

    def norm(x, w, epsilon):
        widened = x.astype(jnp.float32)
        inverse = jax.lax.rsqrt(jnp.mean(widened * widened, axis=-1, keepdims=True) + epsilon)
        return (widened * inverse * w).astype(x.dtype)

    x = np.random.default_rng(5).standard_normal(ROWS).astype(jnp.bfloat16)
    w = np.random.default_rng(6).standard_normal(WEIGHT).astype(jnp.bfloat16)

    def enclosed(compiled):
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
    """A SwiGLU whose sigmoid states Dew's logistic but declares a rule of its own: no tangent."""
    from dew.nn.derivative_kinds import Protected
    from dew.nn.derivatives import declared_tangent
    from dew.nn.precision import logistic_value

    held = declared_tangent(Protected(computes=logistic_value), _held_logistic, _no_tangent)
    work = a.astype(jnp.float32)
    return (work * held(work)).astype(a.dtype) * b


def batched_by_its_rule(a, b):
    """A SwiGLU whose SiLU carries a batching rule of its own."""
    from jax.custom_batching import custom_vmap

    silu = custom_vmap(jax.nn.silu)
    silu.def_vmap(lambda size, batched, x: (jax.nn.silu(x) + 1, batched[0]))
    return silu(a.astype(jnp.float32)).astype(a.dtype) * b


def swiglu_traced(program):
    """`program` traced through `dew.jit` on an H100, and whether a SwiGLU in it runs Dew's fused kernel."""
    import dew

    shapes = [jax.ShapeDtypeStruct(ROWS, jnp.bfloat16)] * 2
    with generation.assumed("sm90"), generation.routes() as found:
        made = dew.jit(program).trace(*shapes)
    return made, any(route.choice == "swiglu" and route.kernel != "xla" for route in found)


@pytest.mark.parametrize("barred", [checkpointed_swiglu, batched_by_its_rule, held_logistics_swiglu],
                         ids=["a checkpointed sigmoid", "an activation's own batching rule",
                              "a logistic declared with a rule of its own"])
def test_a_gated_product_across_a_barrier_is_never_fused(barred):
    """SwiGLU across a checkpoint, a custom batch rule or a custom logistic runs as written
    on an H100, where the bare product runs Dew's fused kernel."""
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
    """A gated delta rule scan with a natural `[K, V]` outer product, flipped decay order, L2-normalized Q/K,
    sigmoid beta, a bf16-lossless bounded state, bounded V and `minimum(g, 0)`."""
    s_in, v_in = _bounded_box(state, 0.125).astype(q.dtype).astype(jnp.float32), _bounded_box(v)
    q_n, k_n, neg_g, b_n = _l2norm(q), _l2norm(k), jnp.minimum(g, 0.0), jax.nn.sigmoid(beta)

    def step(s, xs):
        qt, kt, vt, gt, bt = xs
        next_s, out = _gdn_step_math(s, qt.astype(jnp.float32), kt.astype(jnp.float32),
                                     vt.astype(jnp.float32), gt, bt.astype(jnp.float32), flipped=True)
        return next_s, out.astype(vt.dtype)

    return jax.lax.scan(step, s_in, (q_n, k_n, v_in, neg_g, b_n))


def _gdn_scan_grouped_scaled(state, g, v, q, beta, k):
    """As `_gdn_scan_natural` with permuted operands, grouped key heads, query scaling and `-softplus(g)`."""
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
    """`fn` with its recurrence scans written as on an H100 (`recognize.RECURRENCES`), run here."""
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
    """Unbounded bf16 `Q=K=2^80` scans stay token scans; closed-over tracers, effect-free token carries and
    accurate numerics trace; a forward-only per-key GLA route leaves `jax.vjp` of the scan as written; the
    scalar-decay GLA takes the TPU Pallas scan on a TPU at the compile point, and under `jax.vjp`, whose
    training kernel holds its fp32 state inexactly, stays as written."""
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

    def bf16_gla_scan(state, q, k, v, g, beta):
        s_in, v_in = _bounded_box(state, 0.125), _bounded_box(v)
        q_n, k_n, neg_g, b_n = _l2norm(q), _l2norm(k), jnp.minimum(g, 0.0), jax.nn.sigmoid(beta)

        def step(s, xs):
            qt, kt, vt, gt, bt = xs
            qf, kf, vf, bf = (x.astype(jnp.float32) for x in (qt, kt, vt, bt))
            # A decay a key's own (per key) or its head's, spread over the keys.
            decay = jnp.exp(gt) if gt.ndim == kt.ndim else jnp.exp(gt)[..., None]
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
        assert not _routes("gated_delta_rule", lambda: dew.jit(bf16_gla_scan).trace(*gla_shapes))
        vjp_out, vjp_grads = jax.eval_shape(
            lambda *a: (lambda p, pull: (p, pull(p)))(*jax.vjp(dew.jit(bf16_gla_scan), *a)),
            *gla_shapes)
        assert vjp_out[1].shape == (seq, batch, hv, dv) and len(vjp_grads) == len(gla_shapes)

    # 5. The scalar-decay GLA (Mamba-3's unrated scan) on a TPU takes the TPU Pallas scan, whose fp32 layout
    # its bounds are read in (`recognize._tpu_layout`), at the compile point, past every derivative: its
    # training's kernel, the template's (row 17160), holds an fp32 state in bf16 parts ending at 2^-133,
    # which no derivative there forms (row 17274); under one, its pullback's layout holds it as written.
    with generation.assumed("v5e"):
        assert "tpu" in _routes("gated_delta_rule", lambda: dew.jit(bf16_gla_scan).trace(*std_shapes))
        assert not _routes("gated_delta_rule", lambda: jax.eval_shape(
            lambda *a: jax.vjp(dew.jit(bf16_gla_scan), *a)[0], *std_shapes))


def test_a_region_traced_again_under_an_explicit_mesh_keeps_its_operands_shardings():
    """A program typed under an Explicit mesh and traced again under an Auto mesh (`normal_form.canonical`)
    keeps each operand's sharding."""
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
def test_a_region_whose_results_hold_an_axis_of_one_element_on_an_fsdp_mesh_computes_as_written():
    """A region over rows an Explicit FSDP axis of two splits, whose product and broadcast state their
    results' sharding (as a gathered loop's region does) and hold an axis of one element (a decode's one
    position): taken to its canonical form, which computes over those values with that axis erased
    (`normal_form._erased`), it computes the region's values on the same placement. Its stated spec kept its
    erased axis's entry, typed at the whole result's rank, and a two-GPU FSDP step's gathered loop raised in
    its recognition (row 19913)."""
    from jax.core import eval_jaxpr
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.algebra import normal_form

    mesh = jax.make_mesh((2,), ("fsdp",), (AxisType.Explicit,), devices=jax.devices()[:2])
    split = NamedSharding(mesh, PartitionSpec("fsdp", None, None))

    def region(rows, matrix):
        mixed = jnp.einsum("bsd,de->bse", rows, matrix, out_sharding=split)
        total = jnp.sum(mixed, axis=-1, keepdims=True)
        return jax.lax.broadcast_in_dim(total, mixed.shape, (0, 1, 2), out_sharding=split) * mixed

    generator = np.random.default_rng(19913)
    with jax.set_mesh(mesh):
        rows = jax.device_put(generator.standard_normal((4, 1, 8), np.float32), split)
        matrix = jax.device_put(generator.standard_normal((8, 3), np.float32),
                                NamedSharding(mesh, PartitionSpec()))
        closed = jax.make_jaxpr(region)(rows, matrix)
        found = normal_form.canonical(closed)
        written = jax.jit(region)(rows, matrix)
        computed = jax.jit(lambda a, b: eval_jaxpr(found.jaxpr, found.consts, a, b)[0])(rows, matrix)
    np.testing.assert_array_equal(np.asarray(computed), np.asarray(written))
    assert computed.sharding.spec == written.sharding.spec, (computed.sharding, written.sharding)


@pytest.mark.mesh(devices=2)
def test_a_regions_layouts_that_move_its_split_or_hold_partial_sums_beside_an_axis_of_one_element_keep_them():
    """A region on an Explicit FSDP axis of two whose broadcasts and reshape insert an axis of one element
    and state the rows' split moved to the features, and whose product over the split features states its
    partial sums (`unreduced`) at a result holding an axis of one element: taken to its canonical form
    (`normal_form._erased`, `_laid`, `_lifted`), each value is typed and computed as written. The canonical
    form laid each layout out as its operand was split, and erased the partial sums' statement with the
    axis's entry, so its values were typed on other placements (row 19913)."""
    from jax.core import eval_jaxpr
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.algebra import normal_form
    from dew.algebra.forms import aval

    mesh = jax.make_mesh((2,), ("fsdp",), (AxisType.Explicit,), devices=jax.devices()[:2])
    by_rows = NamedSharding(mesh, PartitionSpec("fsdp", None))
    by_features = NamedSharding(mesh, PartitionSpec(None, None, "fsdp"))

    def region(rows, features, matrix, split_matrix):
        mixed = jnp.einsum("td,de->te", rows, matrix, out_sharding=by_rows)
        spread = jax.lax.broadcast_in_dim(mixed, (4, 1, 8), (0, 2), out_sharding=by_features)
        raised = jax.lax.broadcast_in_dim(rows, (4, 1, 8), (0, 2), out_sharding=by_features)
        laid = jax.lax.reshape(rows, (4, 1, 8), out_sharding=by_features)
        partial = jnp.einsum("bsd,de->bse", features, split_matrix,
                             out_sharding=PartitionSpec(None, None, None, unreduced={"fsdp"}))
        return spread * raised, laid + spread, jax.sharding.reshard(partial, PartitionSpec()), partial

    generator = np.random.default_rng(19913)

    def drawn(shape, spec):
        return jax.device_put(generator.standard_normal(shape, np.float32), NamedSharding(mesh, spec))

    with jax.set_mesh(mesh):
        operands = (drawn((4, 8), PartitionSpec("fsdp", None)),
                    drawn((4, 1, 8), PartitionSpec(None, None, "fsdp")),
                    drawn((8, 8), PartitionSpec()), drawn((8, 8), PartitionSpec("fsdp", None)))
        closed = jax.make_jaxpr(region)(*operands)
        found = normal_form.canonical(closed)
        # The partial sums are typed alone: an array of a device's partial sums is no value to read.
        written = jax.jit(lambda *values: region(*values)[:3])(*operands)
        computed = jax.jit(lambda *values: eval_jaxpr(found.jaxpr, found.consts, *values)[:3])(*operands)
    assert [aval(var).sharding.spec for var in found.jaxpr.outvars] == [
        aval(var).sharding.spec for var in closed.jaxpr.outvars]
    for got, want in zip(computed, written, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.mesh(devices=2)
def test_a_recurrences_kernels_are_asked_apart_for_each_placement_of_its_operands():
    """Each placement's kernel probe traces its call at its own types, in either order (row 15820)."""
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
    """An RMSNorm over rows split on an Explicit axis is written and its route reported (row 10691)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    import dew
    from dew.algebra import fusion

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    program, _, (rows, weight) = NORM_FORMS["plain RMSNorm"]
    split, whole = NamedSharding(mesh, PartitionSpec("data")), NamedSharding(mesh, PartitionSpec())
    with jax.set_mesh(mesh), generation.assumed("sm90"), generation.routes() as found:
        dew.jit(program).trace(jax.ShapeDtypeStruct(rows, jnp.bfloat16, sharding=split),
                               jax.ShapeDtypeStruct(weight, jnp.bfloat16, sharding=whole))
    routes = [route.refusal for route in found if route.choice == "rms_norm"]
    assert routes and not any(refusal and refusal.code == fusion.UNWRITTEN for refusal in routes), routes


@pytest.mark.mesh(devices=2)
def test_attention_over_keys_resharded_onto_its_regions_mesh_is_written_at_them():
    """Keys and values typed on the step's Auto mesh and resharded onto the Explicit mesh a gathered region
    traces under (`explicit_over`) are bound as the region reads them, not read back past the reshard to
    values of the other mesh: the attention is written and its route reported (row 16568)."""
    from jax.sharding import PartitionSpec

    import dew
    from dew.algebra import fusion
    from dew.nn.sharding import explicit_over
    from dew.training import MeshSpec

    attend = written_out()

    def gathered(q, k, v):
        def region(q):
            rows = PartitionSpec(*jax.typeof(q).sharding.spec.partitions[:2])
            return attend(q, *(jax.sharding.reshard(each, rows) for each in (k, v)))
        return explicit_over(region, q)

    shapes = (jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.bfloat16),) * 3
    with (jax.set_mesh(MeshSpec(fsdp=2).build(jax.devices()[:2])), generation.assumed("sm90"),
          generation.routes() as found):
        dew.jit(gathered).trace(*shapes)
    routes = [route.refusal for route in found if route.choice == "attention"]
    assert routes and not any(refusal and refusal.code == fusion.UNWRITTEN for refusal in routes), routes


@pytest.mark.parametrize("taken", ["kernel", "xla"])
def test_a_region_whose_call_makes_other_types_is_reported_as_each_route_ran(taken):
    """A written call making other types than its region's is not written, and every route its call took is
    reported (rows 10719, 10879)."""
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
    """A plain gated delta scan takes the H100 chunked kernel through `dew.jit` (row 3450), bitwise
    Dew's own call interpreted, and its portable form holds check 1."""
    from reference_error import assert_as_exact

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
        assert _compare_routes("gated_delta_rule", written, recognized, own, shapes,
                               reference_shapes=(state_s, q_s, k_s, v_s, g_s, b_s))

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
    """Scans the recurrence recogniser must refuse stay as written; a deep diamond before a transpose
    canonicalizes in linear time."""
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
