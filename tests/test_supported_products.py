"""A product issued of its support's terms alone (`product.Support`, `Issuer.products`' `support`): the
doubling's merges (`recurrence_algebra.doubled`), whose supports hold every term the whole products sum,
issued on mma.sync of those terms alone, its instructions fewer and its outputs the whole products'."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, lowers
from kernel_compile import lowered_for

from dew.nn.kernels import generation, recurrence_algebra as algebra
from dew.nn.kernels.templates import bundles, product

SIZE = 64


def _summed(left, right, held=None):
    """`left @ right` in float32, each output's terms summed in one order, those `held` (`[M, N, K]`) does not
    hold dropped where given."""
    terms = np.asarray(left, np.float32)[:, None, :] * np.asarray(right, np.float32).T[None, :, :]
    return (terms if held is None else np.where(held, terms, np.float32(0))).sum(axis=2, dtype=np.float32)


def _whole(name, left, right):
    del name
    return _summed(left, right)


def _tf32_products(lowered, name: str) -> int:
    """The TF32 mma.sync instructions the Mosaic GPU kernel `name` begins in `lowered` issues."""
    import jax.experimental.mosaic.gpu as mgpu
    from jax.extend.mlir import ir

    from dew.nn.kernels.lowered import kernel_calls

    (kernel,) = [each for each in kernel_calls(lowered)
                 if each.kind == "mosaic_gpu" and each.name.startswith(name)]
    module = mgpu.deserialized(kernel.ir)
    found = []

    def counted(operation):
        if operation.name == "llvm.inline_asm":
            text = ir.StringAttr(operation.attributes["asm_string"]).value
            found.append("mma.sync" in text and ".tf32" in text)
        return ir.WalkResult.ADVANCE

    with module.context:
        module.operation.walk(counted)
    return sum(found)


def _products_of(target: str, support: product.Support | None):
    """A kernel of `target`'s family taking `lhs @ rhs` `[SIZE, SIZE]` fp32 (TF32) in shared memory, of
    `support`'s terms alone where given (`Issuer.products`'), its accumulator back in device memory."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn.kernels.templates import mosaic

    family = bundles.of(target, jnp.float32)
    tile = (SIZE, SIZE)

    def body(lhs_gmem, rhs_gmem, out_gmem, lhs, rhs, out):
        lhs[...] = lhs_gmem[...]
        rhs[...] = rhs_gmem[...]
        mosaic.synced(interpret=False)
        acc = family.products(family.zeros(tile), lhs, rhs, support=support)
        family.stored((acc,), (out_gmem,), smem=out)

    return jax.jit(plgpu.kernel(body, out_type=jax.ShapeDtypeStruct(tile, jnp.float32), num_threads=1,
                                thread_name="wg", scratch_types=[plgpu.SMEM(tile, jnp.float32)] * 3,
                                compiler_params=mosaic.compiler_params()))


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", [pytest.param(name, marks=lowers(name)) for name in ("sm80", "sm120")])
def test_a_product_of_a_support_issues_its_tiles_instructions_alone(target):
    """Lowered and compiled for an A100 and an RTX PRO 6000, a TF32 product of a doubling merge's support
    (`Issuer.products`' `support`) issues one instruction a tile `Support.tiles` gives a term, the whole
    product one a tile of its every tile (compiling catches Hopper-only TMA stores leaking into sm80, rows
    14029, 14263, 14321, 14328)."""
    support = algebra._merges_support(SIZE, 8)[0]
    rows, columns = bundles.of(target, jnp.float32).term_tile
    shapes = (jax.ShapeDtypeStruct((SIZE, SIZE), jnp.float32),) * 2
    count = {}
    for key, given in (("support", support), ("whole", None)):
        lowered = lowered_for(_products_of(target, given), shapes, target)
        count[key] = _tf32_products(lowered, "")
        lowered.compile()
    tiles = support.tiles(rows, columns, 8)
    assert count == {"support": int(tiles.sum()), "whole": tiles.size}, count


def a_product_of_its_support_is_the_whole_product_bit_for_bit():
    """On this GPU (an mma.sync part's, tests/test_gpu_recurrence.py's cell), each of the doubling's merges
    (`_merges_support`) issued of its support's terms alone (`Issuer.products`' `support`) is the whole
    product of the same operands, drawn finite in its support and zero outside it, bit for bit at every
    output it keeps up to a zero's sign: each instruction skipped held only zero terms (the toolkit's review
    of d345808b0)."""
    target = generation.gpu_target().generation
    draw = np.random.default_rng(0).standard_normal
    whole = _products_of(target, None)
    for width in (2, 4, 8, 16, 32):
        for support in algebra._merges_support(SIZE, width):
            lhs, rhs = (jnp.asarray(np.where(held, draw((SIZE, SIZE)), 0.0), jnp.float32)
                        for held in (support.left, support.right))
            found, expected = (np.asarray(each(lhs, rhs)) for each in (_products_of(target, support), whole))
            assert np.isfinite(expected).all()
            np.testing.assert_array_equal(np.where(support.kept, found, 0.0),
                                          np.where(support.kept, expected, 0.0), err_msg=str(width))
