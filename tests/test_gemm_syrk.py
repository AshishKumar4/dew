"""Muon SYRK upper-triangle Gram (`symmetric_gram`) and fused symmetric polynomial epilogue
(`symmetric_polynomial`) on the shared Mosaic toolkit (row 11941)."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import lowers

from dew.nn.kernels import generation
from dew.nn.kernels.symmetric import symmetric_gram, symmetric_polynomial
from dew.nn.kernels.templates import refusals
from dew.nn.kernels.templates.gemm import syrk

pytestmark = pytest.mark.kernel


@lowers("sm90")
def test_unforced_syrk_skips_mosaic_certification_while_forced_certifies():
    """Default (unforced) ragged BF16 SYRK prefers XLA's dot (`syrk.measured`) and never certifies
    `MosaicSyrk`, while forced `syrk='mosaic'` certifies `MosaicSyrk` on the compile-only device (row
    11941)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import report

    x = jax.ShapeDtypeStruct((4, 150, 200), jnp.bfloat16)
    before_default = {id(c) for c in report.certifications()}
    with refusals.scope(), refusals.certifying(generation.compile_only_gpus("sm90")[0]):
        lowered_for(lambda operand: symmetric_gram(operand), (x,), "sm90")
    assert not [c for c in report.certifications()
                if id(c) not in before_default and c.op == type(syrk.MOSAIC_SYRK).__name__]

    before_forced = {id(c) for c in report.certifications()}
    with (refusals.scope(), refusals.certifying(generation.compile_only_gpus("sm90")[0]),
          generation.chosen(syrk="mosaic")):
        lowered_for(lambda operand: symmetric_gram(operand), (x,), "sm90")
    assert any(id(c) not in before_forced and c.op == type(syrk.MOSAIC_SYRK).__name__
               for c in report.certifications())


@pytest.mark.parametrize("other", ["mosaic", "cutlass"])
def test_naming_the_grouped_products_kernel_leaves_muons_symmetric_products_their_own(other):
    """`symmetric.SYRK` selects under its own choice, `syrk` (row 12485)."""
    x = jax.ShapeDtypeStruct((4, 128, 256), jnp.bfloat16)

    def routes_of(**named):
        with generation.assumed("sm90"), generation.chosen(**named), generation.routes() as found:
            jax.eval_shape(symmetric_gram, x)
            jax.eval_shape(lambda a: symmetric_polynomial(a, (3.4445, -4.7750, 2.0315)),
                           jax.ShapeDtypeStruct((4, 128, 128), jnp.bfloat16))
        return [(route.choice, route.kernel) for route in found if route.choice == "syrk"]

    default = routes_of()
    assert default and routes_of(grouped_matmul=other) == default
    # XLA's program of a small narrow stack's polynomial: one batched product, no loop over its matrices or
    # strips of their rows (`symmetric.CHUNKED_FROM`; row 16711: Muon's 5 x 256 x 256 stacks mapped a
    # matrix at a time, each cut into four strips), and a lone matrix's alike.
    from dew.nn.programs import equations

    for shape in ((5, 256, 256), (256, 256)):
        with generation.assumed("sm90"), generation.chosen(syrk="xla"):
            program = jax.make_jaxpr(lambda a: symmetric_polynomial(a, (3.4445, -4.7750, 2.0315)))(
                jax.ShapeDtypeStruct(shape, jnp.bfloat16))
        names = [equation.primitive.name for equation in equations(program.jaxpr, distinct=True)]
        assert names.count("dot_general") == 1 and not {"scan", "while"} & set(names), (shape, names)


@pytest.mark.parametrize("name", ["sm100", "sm103"])
def test_a_blackwells_whole_tile_grams_take_the_syrk_a_receipt_timed_ahead_short_of_a_wave_too(name):
    """On a B200 and a B300, where a B200's receipt timed Mosaic SYRK ahead of XLA's batched dot at every
    whole-tile bf16 Gram and polynomial it timed, a wave's or fewer (a 1024 x 2560 Gram's 20 multiprocessors
    of 148 at 0.81x its time), the unnamed selector takes the kernel at a 2560 x 9216 Gram and a 1024 x 2560
    one, and keeps XLA's at a hybrid step's two 640-wide Grams, no whole number of its tiles, which the
    receipt timed behind (`syrk.measured`: the shape rule, no table of generations)."""
    def routes(shape, *, transpose: bool):
        with generation.assumed(name), generation.routes() as found:
            jax.eval_shape(lambda a: symmetric_gram(a, transpose=transpose),
                           jax.ShapeDtypeStruct(shape, jnp.bfloat16))
        return [route.kernel for route in found if route.choice == "syrk"]

    assert routes((2560, 9216), transpose=False) == ["mosaic"]
    assert routes((1024, 2560), transpose=False) == ["mosaic"]
    assert routes((2, 2048, 640), transpose=True) == ["xla"]


@pytest.mark.parametrize("name", ["sm90", "sm103"])
def test_a_symmetric_product_no_receipt_timed_ahead_prefers_xlas_dot(name):
    """`symmetric.SYRK`'s preference: XLA's batched dot where the shape rule its receipts timed Mosaic SYRK
    ahead by admits no product (`syrk.measured`; a step's 640-wide Grams, no whole number of a tile, a
    ragged 150 x 200 one), the route taking the kernel it prefers; it was a refusal of the preferred launch,
    which an sm103 frontier step's Muon products failed its routes' gate by."""
    shapes = ((2, 2048, 640), (4, 150, 200))
    with generation.assumed(name), generation.routes() as found:
        for shape in shapes:
            jax.eval_shape(lambda a: symmetric_gram(a, transpose=True),
                           jax.ShapeDtypeStruct(shape, jnp.bfloat16))
    taken = [(route.kernel, route.preferred, route.refusal) for route in found if route.choice == "syrk"]
    assert taken == [("xla", "xla", None)] * len(shapes), taken


@pytest.mark.parametrize("named", [{}, {"syrk": "mosaic"}])
def test_an_empty_symmetric_product_is_xlas_zeros_named_or_not(named):
    """A Gram of no depth, unnamed or naming the kernel (`generation.chosen`), hands off to XLA's zeros
    (`symmetric.SYRK`'s `extent`): a launch of no steps would store its accumulators unwritten."""
    with generation.assumed("sm100"), generation.chosen(**named), generation.routes() as found:
        gram = symmetric_gram(jnp.ones((8, 0), jnp.bfloat16))
    assert [route.kernel for route in found if route.choice == "syrk"] == ["xla"]
    np.testing.assert_array_equal(np.asarray(gram, np.float32), np.zeros((8, 8), np.float32))
