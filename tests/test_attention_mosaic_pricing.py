"""The attention template's backward pricing its one launch and its two (`MosaicBackward.price_config`), which
its derivation takes the cheaper of (`MosaicBackward.derived`, row 12752), and the bytes each launch states
its device memory's (row 14206)."""


import pytest
from test_attention_mosaic import _backward_call

from dew.nn.kernels import generation

pytestmark = pytest.mark.kernel

CELLS = {
    # M-NA-13-a100 (9c25a2088): the two launches measured faster, the fused dQ adds throttled on the global
    # queue (M-NA-9-a100).
    ("sm80", "Llama 3.2 1B"): ((2, 4096, 32, 8), 64),
    ("sm80", "Qwen3.5 d256"): ((4, 4096, 8, 2), 256),
    # ET-A05AB3-h100: the fused launch measured faster.
    ("sm90", "Qwen3-8B"): ((1, 4096, 32, 8), 128),
    # The H100 training step a program certifies (tests/test_attention_mosaic_compile.py's), whose two
    # launches' dQ ptxas refused at 248 registers and 696 bytes of stack.
    ("sm90", "a certified step"): ((1, 1600, 4, 2), 128),
    # An RTX 3090, which states no rate of the fused launch's dQ adds
    # (`Architecture.global_reduction_requests_per_clock`).
    ("sm86", "Llama 3.2 1B"): ((2, 4096, 32, 8), 64),
}
"""Each cell's call (rows, tokens, query heads, key heads) and head width."""


def _priced(cell, target: generation.GpuTarget | None = None, under: str | None = None):
    """The plain bf16 causal fast backward at `cell` on its GPU (or `target`): its candidates, each one's
    price asked with `under`'s GPU in effect (the cell's where None), and its derived config."""
    name, _ = cell
    shape, width = CELLS[cell]
    with generation.assumed(target or name):
        target = generation.gpu_target()
        op, ba = _backward_call(shape, width, accurate=False)
        candidates = op.candidates(ba, target)
        derived = op.derived(ba, target)
    with generation.assumed(under or target):
        prices = [op.price_config(ba, config, target) for config in candidates]
    return op, ba, target, candidates, prices, derived


