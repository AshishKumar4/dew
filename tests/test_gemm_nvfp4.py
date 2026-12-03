"""The GEMM template's product of an NVFP4 matrix (`gemm.nvfp4_product`, row 3621): its weights' E2M1 codes
and E4M3 block scales decoded exactly (`NvFp4.decoded`, its codes in the staged order a stage decodes), the
deferred factor applied to the fp32 accumulator before the one rounding."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS
from low_precision_support import nvfp4

from dew.algebra import bits
from dew.nn.kernels import formats, gemm, generation


def nvfp4_bank(seed: int, groups: int, depth: int, width: int) -> tuple[formats.NvFp4, np.ndarray]:
    """A bank of `groups` NVFP4 matrices (`nvfp4`'s each, its own tensor scale, row 4516) as one
    `formats.NvFp4` (`[groups, depth, width]`), and its values."""
    matrices = [nvfp4(seed + group, depth, width, scale=2.0 ** -group) for group in range(groups)]
    codes = jnp.stack([matrix.codes() for matrix, _ in matrices])
    scales = jnp.stack([matrix.scales.T for matrix, _ in matrices])
    bank = formats.NvFp4.of(codes, scales,
                            jnp.asarray([2.0 ** -group for group in range(groups)], jnp.float32))
    return bank, np.stack([values for _, values in matrices])


@pytest.mark.parametrize("columned", [False, True], ids=["scale a matrix", "scale a column"])
def test_an_nvfp4_bank_of_no_experts_multiplies_no_rows(columned):
    """A bank of no experts (`[0, depth, width]`), its tensor scales `[0]` or one a column `[0, width]`
    (`NvFp4.columned`): its product of no rows is `[0, width]` and pulls back an empty gradient, each row
    taking its group's scale where there is none (`factored`'s `groups`; train 1403's review: the factor
    reshaped to `[0, -1]` raised)."""
    scale = jnp.zeros((0, 128) if columned else (0,), jnp.float32)
    bank = formats.NvFp4(jnp.zeros((0, 128, 64), jnp.uint32), jnp.zeros((0, 128, 32), jnp.float8_e4m3fn),
                         scale)
    assert bank.checked().columned == columned
    rows = jnp.zeros((0, 512), jnp.float32)
    with generation.chosen(nvfp4="xla"):
        out, pull = jax.vjp(lambda rows: gemm.nvfp4_product(rows, bank, jnp.zeros((0,), jnp.int32),
                                                            out_dtype=jnp.float32), rows)
        (grad,) = pull(jnp.zeros((0, 128), jnp.float32))
    assert out.shape == (0, 128) and grad.shape == (0, 512)


def test_packed_rows_supported_reads_bundle_fragment_name():
    """`packed.rows_supported` checks `family.name` prefix in `bits.NVFP4_BFLOAT16.fragments` (row 12038)."""
    from dew.nn.kernels.templates import bundles
    from dew.nn.kernels.templates.gemm import packed

    sm90_bundles = bundles.groups("sm90", jnp.bfloat16, stated=True)[0]
    assert all(packed.rows_supported(family) for family in sm90_bundles)
    assert not packed.rows_supported(bundles.of("sm80", jnp.bfloat16))


def _cancelling():
    """Codes +1 and -1 at input 0 (the cancellation the rescue tests share), unit block scales, and one
    token at input 0."""
    return (jnp.zeros((512, 128), jnp.float32).at[0, 0].set(1.0).at[0, 1].set(-1.0),
            jnp.ones((32, 128), jnp.float8_e4m3fn), jnp.zeros((1, 512), jnp.float32).at[0, 0].set(1.0))


@INTERPRETS
def test_an_nvfp4_products_input_gradient_cancels_past_fp32s_largest():
    """An NVFP4 product's input gradient where each cotangent times the matrix's factor (2**8 owed times a
    tensor scale of 2**110) passes fp32's largest, against codes +1 and -1 that cancel: 0, not inf - inf;
    a cotangent of 3 * 2**126 at a factor of 3 (a tensor scale of 3/256) against a +1 code of block scale
    one, 2**-8 decoded: 9 * 2**118, its product with the factor's significand moved, not overflowed (row
    1464's transpose, `factored`)."""
    codes, scales, _ = _cancelling()
    x = jnp.zeros((4, 512), jnp.float32).at[:, 0].set(1.0)
    matrix = formats.NvFp4.of(codes, scales, jnp.float32(2.0 ** 110))
    _, pull = jax.vjp(lambda rows: gemm.nvfp4_product(rows, matrix, out_dtype=jnp.float32), x)
    (d_x,) = pull(jnp.zeros((4, 128), jnp.float32).at[:2, :2].set(2.0 ** 20))
    np.testing.assert_array_equal(np.asarray(d_x), np.zeros((4, 512), np.float32))

    single = formats.NvFp4.of(jnp.zeros((512, 128), jnp.float32).at[0, 0].set(1.0), scales,
                              jnp.float32(3.0 / 256.0))
    _, pull = jax.vjp(lambda rows: gemm.nvfp4_product(rows, single, out_dtype=jnp.float32), x)
    (d_x,) = pull(jnp.zeros((4, 128), jnp.float32).at[0, 0].set(3.0 * 2.0 ** 126))
    want = np.zeros((4, 512), np.float32)
    want[0, 0] = 9.0 * 2.0 ** 118
    np.testing.assert_array_equal(np.asarray(d_x), want)


def test_a_staged_order_no_transposition_states_is_refused_its_portable_decode():
    """The portable decode undoes a staged order by transposing each group's words and codes
    (`formats._unstaging`), so a declaration that no such transposition states is refused at the depth it
    decodes, not decoded wrong: NVFP4's own order with words 0 and 1 of code 0 exchanged in the third group
    alone, which the first two groups' strides cannot show (the review of row 14097's respin)."""
    from dew.nn.kernels.templates.gemm import packed

    def exchanged(group, word, code):
        depth = packed.nvfp4_staged_depth(group, word, code)
        moved = (group == 2) & (code == 0) & (word < 2)
        return np.where(moved, depth + 1 - 2 * word, depth)

    with pytest.raises(ValueError):
        formats._unstaging(768, packed.NVFP4_GROUP, bits.E2M1.width, exchanged, "NVFP4")
