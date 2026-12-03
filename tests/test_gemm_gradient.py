"""The GEMM template's kernel gradient (`mosaic_gpu.tgmm`, dW = x^T dy) on each instruction family,
interpreted on the CPU: a dense call's stages read as loaded, and an exactly summed gradient's depth split."""


import pytest

pytestmark = pytest.mark.kernel


