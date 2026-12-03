"""A dense GEMM launch's tile against the waves its walk fills: where its derived tile, balanced for a full
wave, leaves multiprocessors idle, the launch prices the smaller tiles that fill them by their walk
(`grouped_matmul._Mosaic._filling`, `pricing.SplitWalk`)."""


import pytest

from dew.nn.kernels.templates.gemm import tiling

pytestmark = pytest.mark.kernel


SPLIT = tiling.Tiles(128, 256, 64, 4, 4, warpgroups=2, splits=2, family="wgmma")
"""The 128 x 256 tile Qwen3.5-4B's 2048 x 2560 x 1024 forward took on a GH200 before theme 38, its depth
split in two over the wave (M-NG-82u: 1.44x XLA's dot)."""


