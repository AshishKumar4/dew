"""A product issued of its support's terms alone (`product.Support`, `Issuer.products`' `support`): the
doubling's merges (`recurrence_algebra.doubled`), whose supports hold every term the whole products sum,
issued on mma.sync of those terms alone, its instructions fewer and its outputs the whole products'."""

import jax
import jax.numpy as jnp
import numpy as np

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
        out[...] = acc
        plgpu.commit_smem()
        plgpu.copy_smem_to_gmem(out, out_gmem)
        plgpu.wait_smem_to_gmem(0)

    return jax.jit(plgpu.kernel(body, out_type=jax.ShapeDtypeStruct(tile, jnp.float32), num_threads=1,
                                thread_name="wg", scratch_types=[plgpu.SMEM(tile, jnp.float32)] * 3,
                                compiler_params=mosaic.compiler_params()))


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
