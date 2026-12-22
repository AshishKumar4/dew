"""The kernel each of Dew's ops runs.

Each op Dew dispatches (attention, decode, the dense and grouped products, the norms and gated products,
the recurrences' scans) picks its kernel for the call it gets: the kernels that take the call, in the op's
order, and the kernel its cell on this device declares measured fastest. Two surfaces override that pick,
one mechanism under both:

- `use(Kernels(attention="xla"))` or `use(attention="xla")`, a block: each call traced within it runs the
  kernel the block names for its op, whatever the op's pick or the call's own (nested blocks keep the
  outer block's other choices).
- `implementation=` on a layer or a call (`dew.nn.norms.RMSNorm(implementation="pallas")`,
  `dew.nn.attention.scaled_dot_product_attention(..., implementation="cudnn")`): that call's own kernel,
  which a block's choice for its op overrides.

A kernel named for a call it does not take raises `KernelRefused`, a `ValueError` naming the first
requirement the call fails (and every one it fails, `KernelRefused.refusals`), rather than running another
kernel in silence. `choices` are the ops a block
names; `dew.gpu_facts()` tells what the device issues.
"""

import contextlib
import dataclasses
from collections.abc import Iterator
from typing import Literal

from dew.nn.kernels.generation import CHOICES as choices, chosen
from dew.nn.kernels.selection import KernelRefused

__all__ = ["KernelRefused", "Kernels", "choices", "use"]


@dataclasses.dataclass(frozen=True)
class Kernels:
    """The kernel each op runs, one field an op (`choices`), its kernels the field's values: None leaves the
    op's pick for each call. A run's (`--diagnostics.kernels.attention xla`, a choice of its kernels) and a
    block's alike (`use(Kernels(attention="xla"))`), where a mapping of names held any string a parse never
    checked (api03)."""

    # The kernel choices, written by tools/kernel_choices.py from the selectors: edit none by hand.
    attention: Literal['cudnn', 'cudnn_inference', 'flash', 'flash_inference', 'inference', 'reference',
                       'template', 'tpu', 'triton', 'xla'] | None = None
    attention_mainloop: Literal['mosaic', 'portable', 'triton'] | None = None
    blockwise_fp8: Literal['mosaic', 'xla'] | None = None
    decode: Literal['cudnn', 'reference', 'template', 'xla'] | None = None
    delta_decode: Literal['fused', 'rime', 'step', 'xla'] | None = None
    delta_gates: Literal['apart', 'joined'] | None = None
    diagonal_scan: Literal['mosaic_gpu', 'xla'] | None = None
    gate_up: Literal['apart', 'joined'] | None = None
    gated_delta_rule: Literal['fla', 'mosaic_gpu', 'tpu', 'xla'] | None = None
    gated_mlp: Literal['apart', 'fused', 'wide'] | None = None
    # Keyword-only: a positional call of the fields before it keeps naming the ones it named.
    gated_read: Literal['pallas', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    gemm_epilogue: Literal['fused', 'xla'] | None = None
    gemm_prologue: Literal['fused', 'xla'] | None = None
    grouped_matmul: Literal['apart', 'cutlass', 'mosaic', 'rime', 'vector', 'xla'] | None = None
    indexer_scores: Literal['triton', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    layer_scan: Literal['plain', 'scanned'] | None = None
    linear_ce: Literal['mosaic', 'xla'] | None = None
    low_rank: Literal['fused', 'xla'] | None = None
    memory_blend: Literal['pallas', 'rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    memory_form: Literal['derived', 'form', 'general'] | None = dataclasses.field(default=None, kw_only=True)
    merge: Literal['mosaic', 'triton'] | None = dataclasses.field(default=None, kw_only=True)
    mx_quantize: Literal['pallas', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    mxfp8: Literal['mosaic', 'xla'] | None = None
    narrow_copies: Literal['off', 'on'] | None = None
    nvfp4: Literal['packed', 'xla'] | None = None
    nvfp4_block: Literal['mosaic', 'xla'] | None = None
    nvfp4_quantize: Literal['pallas', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    paged_decode: Literal['gathered', 'template', 'tpu', 'triton'] | None = None
    prologue_pullback: Literal['pallas', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    qkv: Literal['apart', 'joined'] | None = None
    rms_norm: Literal['pallas', 'rime', 'xla'] | None = None
    routed_sum: Literal['pallas', 'rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    router: Literal['fused', 'rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    selected_bits: Literal['triton', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    selective_scan: Literal['mosaic_gpu', 'xla'] | None = None
    short_conv: Literal['mosaic_gpu', 'rime', 'xla'] | None = None
    sinkhorn: Literal['pallas', 'rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    sparse_attention: Literal['template', 'xla'] | None = None
    ssd: Literal['mosaic_gpu', 'pallas', 'tpu', 'xla'] | None = None
    swiglu: Literal['pallas', 'rime', 'xla'] | None = None
    syrk: Literal['mosaic', 'xla'] | None = None
    top_k: Literal['mosaic', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    wkv4: Literal['mosaic_gpu', 'xla'] | None = None
    # End of the kernel choices.

    def named(self) -> dict[str, str]:
        """The ops it names and the kernel each runs, those it leaves to their picks omitted: the choices
        `Kernels` declares, a subclass's own fields (a retired choice it keeps among them) none of them."""
        return {field.name: kernel for field in dataclasses.fields(Kernels)
                if (kernel := vars(self)[field.name]) is not None}


@contextlib.contextmanager
def use(kernels: Kernels | None = None, /, **names: str) -> Iterator[None]:
    """Within the block, each op `kernels` names, and each op `names` names over it, runs that kernel
    (`dew.nn.kernels.generation.chosen`, every call traced within)."""
    with chosen(**{**(kernels.named() if kernels is not None else {}), **names}):
        yield
