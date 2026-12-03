"""The attention op's kernels' check-1 matrix (tests/kernel_matrix.py): a training step through the public
call on each kernel the op serves on par with the reference path.

Each cell runs `attention.scaled_dot_product_attention` as a model's layer does, its forward and its reverse
mode in one program, with its kernel named (`implementation`): FlashAttention's (`flash`), tokamax's Triton
kernel (`triton`), cuDNN's fused attention (`cudnn`) and the template (`template`) on a GPU, splash
(`tpu`) on a TPU; the template's forward beside xla's training (`inference`), and FlashAttention's forward
and cuDNN's beside the template's training (`flash_inference`, `cudnn_inference`), whose training steps are
xla's attention's and the template's, forward and derivatives, through their own seam
(`attention.forward_differentiable`'s `primal_alone`). The output and the gradients of the query, key and
value are held to the reference path's (check 1) with their float64 terms
(`attention_oracle.attention_terms`), as tests/attention_matrix.py holds the template's route, whose launch
forms that family pins.

What the op serves is read from its own selector (`attention_kernels.ATTENTION`): the step traced for its
shapes as the case's generation (a GPU's within an abstract mesh of one of its devices), a call the kernel's
requirements refuse raising `selection.KernelRefused`, and the route the selector reports the kernel named,
on the device its backend requirement names (`native`: a named `tpu` runs interpreted off a TPU, which is no
cell of this matrix).
"""

import contextlib
from typing import get_args

import jax
import jax.numpy as jnp
import numpy as np
from attention_matrix import DOCUMENTS, HEADS, LENGTH, SEEDS, operands
from kernel_matrix import head_shapes

from dew.nn import attention, attention_kernels
from dew.nn.kernels import generation

CHOICE = "attention"
"""The op the cells run (`attention_kernels.ATTENTION`), by its choice."""
REFERENCE = "reference"
"""The op's name for the reference path, every cell's other arm."""
NAMED = frozenset(get_args(attention.AttentionImpl))
"""The kernels a call names (`implementation`); any other runs chosen (`generation.chosen`)."""
"""The kernels the cells run under test, by their op's choice (row 4513): each cell asserts its routes take
its own."""


def _attended(case: dict[str, str], kernel: str):
    """`case`'s public call on `kernel`, a function of its query, key and value."""
    segments = None
    if case["mask"] == "documents":
        segments = jnp.asarray(np.repeat(np.arange(DOCUMENTS, dtype=np.int32), LENGTH // DOCUMENTS)[None])

    def attended(query, key, value):
        with contextlib.nullcontext() if kernel in NAMED else generation.chosen(**{CHOICE: kernel}):
            return attention.scaled_dot_product_attention(
                query, key, value, implementation=kernel if kernel in NAMED else "auto",
                causal=case["mask"] != "full", segment_ids=segments,
                max_segments=None if segments is None else DOCUMENTS)

    return attended


def _step(case: dict[str, str], kernel: str):
    """`case`'s training step through the public call on `kernel`: the output, and the gradients of
    `sum(out * dout)` of its query, key and value."""
    attended = _attended(case, kernel)

    def step(query, key, value, dout):
        out, pull = jax.vjp(attended, query, key, value)
        return (out, *pull(dout.astype(out.dtype)))

    return step


def _forward(case: dict[str, str], kernel: str):
    """`case`'s call on `kernel` no derivative is taken of, as `_step`'s operands: its output alone."""
    attended = _attended(case, kernel)

    def forward(query, key, value, dout):
        del dout
        return attended(query, key, value)

    return forward


def heads_shard(case: dict[str, str], kernel: str):
    """A per-shard cell (`sharded.Shard`) of `case` through the public call on `kernel` over its heads a
    two-device tensor axis splits, as the attention layer maps them (`attention.on_attention_shards`, under
    the default logical axis rules), against one device's from the reference path in float64, as the
    case's generation: its training step (the output and the gradients of the
    query, key and value), or, for the kernel of a call no derivative is taken of
    (`attention_kernels.INFERENCE`, whose differentiated call is xla's), its forward alone."""
    from flax import linen as nn
    from jax.sharding import PartitionSpec
    from sharded import Shard

    from dew.mesh import DEFAULT_RULES

    heads, kv_heads, width, dtype = head_shapes(case, HEADS)
    run = _forward if kernel == attention_kernels.INFERENCE.name else _step

    def specs(mesh) -> list:
        del mesh
        return [PartitionSpec(None, None, "tensor")] * 4

    return Shard(run(case, kernel), operands(width, heads, kv_heads, dtype), specs, run(case, REFERENCE),
                 SEEDS, "tensor", context=lambda: nn.logical_axis_rules(DEFAULT_RULES),
                 target=case["generation"])


