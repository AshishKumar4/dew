"""Patch convolutions stored as matrices by a vision transformer."""

from dew.nn.vision.common import TowerBase
from dew.nn.vision.vit import ViTTower

PATCH_CONVOLUTION = "patch_embed.proj.weight"
"""Where the Qwen-style towers keep their patch map: a `[out, in, time, h, w]` convolution, or MoonViT's
`[out, in, h, w]`."""


def patch_convolution(tower: TowerBase) -> tuple[int, ...]:
    """Shape of the convolution before its input axes fold into the patch projection."""
    if not isinstance(tower, ViTTower):
        raise TypeError(f"{type(tower).__name__} states no patch convolution's geometry")
    layout = tower.layout()
    return (layout.hidden_size, layout.in_channels, layout.temporal_patch_size,
            layout.patch_size, layout.patch_size)


PATCH_SHAPES = {PATCH_CONVOLUTION: patch_convolution}

