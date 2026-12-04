"""Muon SYRK upper-triangle Gram (`symmetric_gram`) and fused symmetric polynomial epilogue
(`symmetric_polynomial`) on the shared Mosaic toolkit (row 11941)."""


import jax
import jax.numpy as jnp
import pytest
from generation_support import lowers

from dew.nn.kernels import generation
from dew.nn.kernels.symmetric import symmetric_gram, symmetric_polynomial
from dew.nn.kernels.templates.gemm import syrk

pytestmark = pytest.mark.kernel
SEEDS = 8


@lowers("sm90")
def test_unforced_syrk_skips_mosaic_certification_while_forced_certifies():
    """Default (unforced) ragged BF16 SYRK declines on `measured` before certifying `MosaicSyrk`, while forced
    `syrk='mosaic'` certifies `MosaicSyrk` on the compile-only device (row 11941)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import report

    x = jax.ShapeDtypeStruct((4, 150, 200), jnp.bfloat16)
    before_default = {id(c) for c in report.certifications()}
    with report.refusals(), report.certifying(generation.compile_only_gpus("sm90")[0]):
        lowered_for(lambda operand: symmetric_gram(operand), (x,), "sm90")
    assert not [c for c in report.certifications()
                if id(c) not in before_default and c.op == type(syrk.MOSAIC_SYRK).__name__]

    before_forced = {id(c) for c in report.certifications()}
    with (report.refusals(), report.certifying(generation.compile_only_gpus("sm90")[0]),
          generation.chosen(syrk="mosaic")):
        lowered_for(lambda operand: symmetric_gram(operand), (x,), "sm90")
    assert any(id(c) not in before_forced and c.op == type(syrk.MOSAIC_SYRK).__name__
               for c in report.certifications())


@pytest.mark.parametrize("other", ["mosaic", "cutlass", "triton"])
def test_naming_the_grouped_products_kernel_leaves_muons_symmetric_products_their_own(other):
    """Muon's symmetric Gram and Newton-Schulz polynomial (`symmetric.SYRK`) select under their own choice
    (`syrk`): naming the grouped products' kernel (`grouped_matmul`) routes no SYRK call to it nor refuses
    one, each symmetric product on an sm90's routes the default's, as `syrk` unnamed takes it (row 12485)."""
    x = jax.ShapeDtypeStruct((4, 128, 256), jnp.bfloat16)

    def routes_of(**named):
        with generation.assumed("sm90"), generation.chosen(**named), generation.routes() as found:
            jax.eval_shape(symmetric_gram, x)
            jax.eval_shape(lambda a: symmetric_polynomial(a, (3.4445, -4.7750, 2.0315)),
                           jax.ShapeDtypeStruct((4, 128, 128), jnp.bfloat16))
        return [(route.choice, route.kernel) for route in found if route.choice == "syrk"]

    default = routes_of()
    assert default and routes_of(grouped_matmul=other) == default


