"""The visible grouped epilogue's domain is every logical output row, including the unrouted tail."""


import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook


def test_a_scaled_grouped_products_whole_output_epilogue_runs_on_its_sums():
    """A grouped blockwise FP8 product named to Rime, its epilogue one no element program says
    (`a + a[:1]`): the epilogue takes its whole sums (row 15323: the template's scaled launch hands no
    epilogue off, and ran the bare product, 512 an entry), the launch's fp32 sums through it in XLA a route
    of its own, which reports why (row 20262: it was logged alone)."""
    rows, depth, width, groups = 256, 512, 256, 4
    codes = jnp.ones((rows, depth), jnp.float8_e4m3fn)
    bank = jnp.ones((groups, width, depth), jnp.float8_e4m3fn)
    row_scales = jnp.ones((depth // 128, rows), jnp.float32)
    column_scales = jnp.ones((groups, depth // 128, width // 128), jnp.float32)

    def run(x, w):
        return gemm.blockwise_fp8_finished(x, w, jnp.full((groups,), rows // groups, jnp.int32), row_scales,
                                           column_scales, epilogue=Hook(lambda a: a + a[:1]),
                                           out_dtypes=(jnp.float32,))

    with generation.assumed('sm90'), generation.chosen(blockwise_fp8='rime'), generation.routes() as routes:
        (got,) = jax.jit(run)(codes, bank)
    np.testing.assert_array_equal(np.asarray(got), np.full((rows, width), 2.0 * depth, np.float32))
    (route,) = (route for route in routes if route.choice == generation.Choice.BLOCKWISE_FP8)
    assert (route.kernel, route.refusal.code, route.refusal.kind) == ('rime_sums', 'program', 'handoff'), (
        route)


