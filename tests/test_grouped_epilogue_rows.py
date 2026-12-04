"""The visible grouped epilogue's domain is every logical output row, including the unrouted tail."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side

OPERANDS = ("accumulator", "expanded group side", "shared side", "unrouted tail", "tail reads first")
"""What an epilogue reads of the product: its accumulator, a side by group or shared, and the rows past
every group's."""

EPILOGUE_CELLS = [(target, route, operand) for i, operand in enumerate(OPERANDS)
                  for target, route in ((("sm90", "mosaic"), ("sm80", "triton")) if i % 2 == 0
                                        else (("sm90", "triton"), ("sm80", "mosaic")))]
"""Each operand twice, on each GPU and each route, the GPUs' routes by turns: every pair of a GPU, a route and
an operand meets in some cell (a covering of their pairs), 10 cells where their product took 20."""


@pytest.mark.parametrize(("target", "route", "operand"), EPILOGUE_CELLS,
                         ids=["-".join(cell) for cell in EPILOGUE_CELLS])
def test_a_grouped_epilogue_and_its_pullback_see_the_whole_product(target, route, operand):
    # Group 1 starts within the first row tile; the 73rd row is outside both groups, not padding in
    # a compiler tile. Its product is zero but the epilogue and its side's derivative still exist. On an
    # A100 too, whose launches plan an epilogue's reduction scratch on a tile: a whole-output epilogue is
    # handed off before any such plan traces it (row 15319).
    m = 73 if operand in ("unrouted tail", "tail reads first") else 72
    x = (1 + jnp.arange(m)[:, None] % 3 + jnp.arange(64)[None, :] % 3).astype(jnp.bfloat16)
    weights = jnp.stack([jnp.eye(64, dtype=x.dtype), 2 * jnp.eye(64, dtype=x.dtype)])
    sizes = jnp.array([7, 65], jnp.int32)
    shared = jnp.arange(64, dtype=jnp.float32) % 4 + 1
    factor = jnp.stack([shared, shared + 3]) if operand == "expanded group side" else shared

    def finish(v, s):
        if operand == "accumulator":
            return v + v[:1] + s
        if operand == "expanded group side":
            return v * s[:1]
        if operand == "shared side":
            return v + v[-1:] * s
        if operand == "tail reads first":
            return v + v[:1] * s
        return v + s

    axes = ("groups", "columns") if operand == "expanded group side" else ("columns",)

    def routed(a, b, side):
        return gemm.gemm(
            a,
            b,
            sizes,
            out_dtype=jnp.float32,
            epilogue=Hook(finish, (Side(side, axes),)),
            interpret_on_cpu=True,
        )

    def reference(a, b, side):
        acc = jnp.concatenate(
            [
                a[:7].astype(jnp.float32) @ b[0].astype(jnp.float32),
                a[7:72].astype(jnp.float32) @ b[1].astype(jnp.float32),
                jnp.zeros((m - 72, 64), jnp.float32),
            ]
        )
        s = side
        if operand == "expanded group side":
            s = side[(jnp.arange(m) >= 7).astype(jnp.int32)]
        return finish(acc, s)

    cot = jnp.zeros((m, 64), jnp.float32).at[-1].set((jnp.arange(64) % 3) - 1)
    want, grad = jax.vjp(reference, x, weights, factor)
    with generation.assumed(target), generation.chosen(grouped_matmul=route):
        out, back = jax.vjp(routed, x, weights, factor)
        gradients = back(cot)
    np.testing.assert_array_equal(out, want)
    for o, w in zip(gradients, grad(cot), strict=True):
        np.testing.assert_array_equal(o, w)


def test_a_bare_calls_exact_pin_never_reaches_a_handed_off_epilogues_call():
    """An exact pin taken for a bare grouped call's Triton launch, illegal on a Hopper (16-row tiles), never
    reaches the same call with an epilogue no fragment computes (`a + a[:1]`), which hands its whole output
    to XLA (row 15324: bound with no epilogue, it read the bare call's key and raised `Unpinnable`)."""
    import dataclasses

    from dew.nn.kernels import tuning

    x = jnp.ones((128, 128), jnp.bfloat16)
    w = jnp.ones((2, 128, 64), x.dtype)
    sizes = jnp.array([64, 64])

    def run(x, w, **hooked):
        return gemm.gemm(x, w, sizes, out_dtype=jnp.float32, interpret_on_cpu=True, **hooked)

    with generation.assumed('sm90'), generation.chosen(grouped_matmul='triton'):
        with tuning.seen() as emitted:
            jax.jit(run)(x, w)
        pins = {tuning._launch_key(obs.keyed): dataclasses.replace(obs.config, block_m=16) for obs in emitted}
        assert pins
        with tuning.pinned(pins):
            got = jax.jit(lambda x, w: run(x, w, epilogue=Hook(lambda a: a + a[:1])))(x, w)
    np.testing.assert_array_equal(np.asarray(got), np.full((128, 64), 256.0, np.float32))


def test_a_scaled_grouped_products_whole_output_epilogue_runs_on_its_sums():
    """A grouped blockwise FP8 product named to the template, its epilogue one no fragment computes
    (`a + a[:1]`): the epilogue takes its whole sums (row 15323: the template's scaled launch hands no
    epilogue off, and ran the bare product, 512 an entry)."""
    rows, depth, width, groups = 256, 512, 256, 4
    codes = jnp.ones((rows, depth), jnp.float8_e4m3fn)
    bank = jnp.ones((groups, width, depth), jnp.float8_e4m3fn)
    row_scales = jnp.ones((depth // 128, rows), jnp.float32)
    column_scales = jnp.ones((groups, depth // 128, width // 128), jnp.float32)

    def run(x, w):
        return gemm.blockwise_fp8_finished(x, w, jnp.full((groups,), rows // groups, jnp.int32), row_scales,
                                           column_scales, epilogue=Hook(lambda a: a + a[:1]),
                                           out_dtypes=(jnp.float32,), interpret_on_cpu=True)

    with generation.assumed('sm90'), generation.chosen(blockwise_fp8='mosaic'):
        (got,) = jax.jit(run)(codes, bank)
    np.testing.assert_array_equal(np.asarray(got), np.full((rows, width), 2.0 * depth, np.float32))


def test_two_hooks_of_one_call_shape_derive_apart():
    """Two grouped calls of the same operands, their epilogues `a + 1` and `2 a`: each launch's derivation
    reads its own restricted epilogue (`report.derivation_inputs`' identity), never one shared by their
    shapes (row 15311: an unbound hook's key shared a derivation, its scratch or tile the first hook's)."""
    from dew.nn.kernels import grouped_matmul
    from dew.nn.kernels.templates import report

    x = jnp.ones((128, 128), jnp.bfloat16)
    w = jnp.ones((2, 128, 64), x.dtype)
    sizes = jnp.array([64, 64])

    def identity_of(hook):
        def run(x, w):
            return gemm.gemm(x, w, sizes, epilogue=Hook(hook), out_dtype=jnp.float32, interpret_on_cpu=True)

        with grouped_matmul.weighed() as calls:
            jax.jit(run)(x, w)
        call, name = calls[0]
        op, bound = call.bound[name]
        return report.derivation_inputs(op, bound, call.target)[0]

    with generation.assumed('sm90'), generation.chosen(grouped_matmul='mosaic'):
        added, doubled = identity_of(lambda a: a + 1), identity_of(lambda a: 2 * a)
    assert added != doubled


def test_an_exact_pin_of_one_hooks_call_never_reaches_anothers():
    """Two grouped calls of the same operands, their epilogues `a + 1` and `2 a`: an exact pin taken for the
    first's launch, illegal for any hooked call (split depth), never refuses the second (row 15303: their
    unbound hooks keyed alike), and the first refuses it."""
    import dataclasses

    from dew.nn.kernels import grouped_matmul, tuning

    x = jnp.ones((128, 128), jnp.bfloat16)
    w = jnp.ones((2, 128, 64), x.dtype)
    sizes = jnp.array([64, 64])

    def run(x, w, hook):
        return gemm.gemm(x, w, sizes, epilogue=Hook(hook), out_dtype=jnp.float32, interpret_on_cpu=True)

    def first(x, w):
        return run(x, w, lambda a: a + 1)

    def second(x, w):
        return run(x, w, lambda a: 2 * a)

    with generation.assumed('sm90'), generation.chosen(grouped_matmul='mosaic'):
        with grouped_matmul.weighed() as calls, tuning.seen() as emitted:
            jax.jit(first)(x, w)
        call, name = calls[0]
        op, bound = call.bound[name]
        tile = dataclasses.replace(op.derived(bound, call.target), splits=2)
        pins = {tuning._launch_key(obs.keyed): tile for obs in emitted}
        with tuning.pinned(pins):
            got = jax.jit(second)(x, w)
            with pytest.raises(tuning.Unpinnable):
                jax.jit(first)(x, w)
    np.testing.assert_array_equal(np.asarray(got), np.full((128, 64), 256.0, np.float32))
