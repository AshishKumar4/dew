"""The kernel each of Dew's ops runs.

Each op Dew dispatches (attention, decode, the dense and grouped products, the norms and gated products,
the recurrences' scans) picks its kernel for the call it gets: the kernels that take the call, in the op's
order, and the kernel its cell on this device declares measured fastest. Two surfaces override that pick,
one mechanism under both:

- `use(Kernels(attention="xla"))` or `use(attention="xla")`, a block: each call traced within it runs the
  kernel the block names for its op, whatever the op's pick or the call's own (nested blocks keep the
  outer block's other choices).
- `implementation=` on a layer or a call (`dew.nn.norms.RMSNorm(implementation="rime")`,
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
    attention: Literal['blockwise', 'cudnn', 'cudnn_inference', 'flash', 'flash_inference', 'reference',
                       'rime', 'tpu', 'triton', 'xla'] | None = None
    blockwise_fp8: Literal['rime', 'rime_sums', 'xla'] | None = None
    decode: Literal['blockwise', 'cudnn', 'reference', 'rime', 'xla'] | None = None
    delta_decode: Literal['fused', 'rime', 'xla'] | None = None
    delta_gates: Literal['apart', 'joined'] | None = None
    diagonal_scan: Literal['rime', 'xla'] | None = None
    gate_up: Literal['apart', 'joined'] | None = None
    gated_delta_rule: Literal['fla', 'rime', 'tpu', 'xla'] | None = None
    gated_mlp: Literal['adapted_fused', 'apart', 'fused'] | None = None
    # Keyword-only: a positional call of the fields before it keeps naming the ones it named.
    gated_read: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    gemm_epilogue: Literal['fused', 'xla'] | None = None
    grouped_matmul: Literal['apart', 'rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    indexer_scores: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    layer_scan: Literal['plain', 'scanned'] | None = dataclasses.field(default=None, kw_only=True)
    linear_ce: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    low_rank: Literal['fused', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    memory_blend: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    memory_form: Literal['derived', 'form', 'general'] | None = dataclasses.field(default=None, kw_only=True)
    mixed_sources: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    mx_quantize: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    mxfp8: Literal['rime', 'rime_sums', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    narrow_copies: Literal['off', 'on'] | None = dataclasses.field(default=None, kw_only=True)
    nvfp4: Literal['packed', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    nvfp4_block: Literal['rime', 'rime_sums', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    nvfp4_quantize: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    paged_decode: Literal['gathered', 'rime', 'tpu'] | None = dataclasses.field(default=None, kw_only=True)
    prologue_pullback: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    qkv: Literal['apart', 'joined'] | None = dataclasses.field(default=None, kw_only=True)
    rms_norm: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    routed_sum: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    router: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    selected_bits: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    selective_scan: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    short_conv: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    sinkhorn: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    sparse_attention: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    ssd: Literal['rime', 'tpu', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    stream_mix: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    swiglu: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    top_k: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
    wkv4: Literal['rime', 'xla'] | None = dataclasses.field(default=None, kw_only=True)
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
