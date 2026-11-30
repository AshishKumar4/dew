import collections
import sys

import jax
import jax.numpy as jnp
import numpy as np

import test_contracts_gemm as gemm
from arm_forms import WITHOUT_YNN
from test_pin_cpu_probe import outline, signature


WITH_YNN = {'xla_cpu_experimental_ynn_fusion_type': 'LIBRARY_FUSION_TYPE_INDIVIDUAL_DOT'}


def test_ste_dot_path(monkeypatch):
    from dew.nn.kernels.formats import TernaryWeights
    from jax._src.pallas.mosaic_gpu.interpret import gpu_callbacks

    weights = TernaryWeights.of(gemm.normal_draw(1464, (256, 64))[0], scale=jnp.float32(.75))
    w = weights.unscaled(jnp.bfloat16)
    dx = gemm.normal_draw(1466, (64, 256))[0].astype(jnp.bfloat16)
    for tag, flags in (('default', {}), ('ynn', WITH_YNN), ('no-ynn', WITHOUT_YNN)):
        exe = jax.jit(lambda a, b: jax.lax.dot(a, b, preferred_element_type=jnp.float32),
                      compiler_options=flags).lower(dx, w).compile()
        outline(tag, exe)
        print('ORACLE', tag, signature(exe(dx, w) * .75), flush=True)

    windows = collections.Counter()
    real_matmul = np.matmul

    def tracked(a, b, *args, **kwargs):
        if sys._getframe(1).f_code.co_filename.endswith('gpu_callbacks.py'):
            windows[a.shape, a.strides, b.shape, b.strides] += 1
        return real_matmul(a, b, *args, **kwargs)

    monkeypatch.setattr(gpu_callbacks.np, 'matmul', tracked)
    real_check = np.testing.assert_array_equal

    def check(a, b, *args, **kwargs):
        frame = sys._getframe(1)
        if frame.f_code.co_name != 'test_a_ternary_weight_product_holds_every_order':
            return real_check(a, b, *args, **kwargs)
        route = frame.f_locals['kernel']
        print('MOSAIC', route, frame.f_lineno, signature(a), signature(b), np.count_nonzero(a != b),
              sorted(windows.items()), flush=True)
        windows.clear()

    monkeypatch.setattr(np.testing, 'assert_array_equal', check)
    gemm.test_a_ternary_weight_product_holds_every_order('normal')
