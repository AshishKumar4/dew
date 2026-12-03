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

import generation_support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_matrix import DOCUMENTS, HEADS, LENGTH, SEEDS, _masked, operands, terms_of
from gpu_flow import cell
from jax.sharding import Mesh
from kernel_matrix import AXES, head_shapes
from reference_error import assert_as_exact

from dew.nn import attention, attention_kernels
from dew.nn.kernels import generation, selection

CHOICE = "attention"
"""The op the cells run (`attention_kernels.ATTENTION`), by its choice."""
REFERENCE = "reference"
"""The op's name for the reference path, every cell's other arm."""
CHOICES = frozenset({CHOICE})
"""The `generation.CHOICES` entries the cells run (tests/test_kernel_matrix.py's union, row 184)."""
KERNELS = {CHOICE: frozenset(AXES["attention_kernels"]["kernel"])}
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


def _spec(case: dict[str, str]) -> tuple:
    """`case`'s step's operands as shapes and dtypes: the query, key, value and output cotangent."""
    heads, kv_heads, width, dtype = head_shapes(case, HEADS)
    query = jax.ShapeDtypeStruct((1, LENGTH, heads, width), dtype)
    key = jax.ShapeDtypeStruct((1, LENGTH, kv_heads, width), dtype)
    return query, key, key, query


def native(kernel: str) -> bool:
    """Whether `kernel` runs on the device a generation is assumed for: its requirement of a backend
    (`attention_kernels.ATTENTION`'s, code 'backend', which reads the platform alone) holds, or it states
    none. A named kernel skips a measured requirement, so splash named off a TPU runs interpreted."""
    backend = [need for need in attention_kernels.ATTENTION.kernel(kernel).supports if need.code == "backend"]
    return all(need.check(None) is None for need in backend)


def supported(case: dict[str, str]) -> bool:
    """Whether the op serves `case` on its kernel (tests/kernel_matrix.py): on its generation's device
    (`native`), its training step, traced for its shapes as that generation (a GPU's within an abstract mesh
    of one of its devices) with the kernel named, is not refused by the kernel's requirements
    (`selection.KernelRefused`) and reports that kernel, or decides it where this host does not lower it for
    the GPU (`selection.Unlowerable`: cuDNN where it loads no cuDNN library), served there, its cell native
    alone."""
    with generation.assumed(case["generation"]):
        if not native(case["kernel"]):
            return False
    mesh = (generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), case["generation"])
            if case["generation"].startswith("sm") else None)
    refused = unlowered = None
    with generation.assumed(case["generation"]), generation.routes() as routes:
        try:
            if mesh is None:
                jax.eval_shape(_step(case, case["kernel"]), *_spec(case))
            else:
                with jax.sharding.use_abstract_mesh(mesh):
                    jax.eval_shape(_step(case, case["kernel"]), *_spec(case))
        except selection.KernelRefused as refusal:
            refused = refusal
        except selection.Unlowerable as error:
            unlowered = error
    kernels = {route.kernel for route in routes if route.choice == CHOICE}
    if unlowered is not None and unlowered.choice == CHOICE:
        kernels.add(unlowered.kernel)
    return refused is None and kernels == {case["kernel"]}


CASES = (
    ('sm90', 'flash', '64', 'mha', 'causal', 'bfloat16'),
    ('sm90', 'triton', '128', 'gqa-8-2', 'full', 'float32'),
    ('sm80', 'flash', '256', 'gqa-8-2', 'documents', 'float16'),
    ('v5e', 'template', '64', 'mha', 'documents', 'float32'),
    ('sm90', 'cudnn', '256', 'mha', 'documents', 'bfloat16'),
    ('sm90', 'flash_inference', '256', 'mha', 'full', 'bfloat16'),
    ('sm90', 'cudnn_inference', '256', 'mha', 'full', 'bfloat16'),
    ('v5e', 'tpu', '128', 'mha', 'documents', 'bfloat16'),
    ('sm80', 'cudnn', '64', 'mha', 'full', 'float16'),
    ('v5e', 'inference', '128', 'gqa-8-2', 'causal', 'bfloat16'),
    ('v5e', 'tpu', '256', 'mha', 'full', 'bfloat16'),
    ('sm90', 'flash_inference', '128', 'mha', 'documents', 'float16'),
    ('sm80', 'triton', '256', 'mha', 'causal', 'float32'),
    ('sm80', 'cudnn_inference', '64', 'gqa-8-2', 'documents', 'bfloat16'),
    ('sm90', 'template', '256', 'gqa-8-2', 'causal', 'float16'),
    ('sm90', 'cudnn', '128', 'gqa-8-2', 'causal', 'bfloat16'),
    ('sm90', 'inference', '64', 'mha', 'full', 'float16'),
    ('sm90', 'cudnn_inference', '128', 'mha', 'causal', 'float16'),
    ('sm80', 'template', '128', 'mha', 'full', 'bfloat16'),
    ('sm80', 'flash_inference', '64', 'gqa-8-2', 'causal', 'bfloat16'),
    ('sm80', 'inference', '256', 'mha', 'documents', 'float32'),
    ('v5e', 'tpu', '64', 'gqa-8-2', 'causal', 'float32'),
    ('sm90', 'flash', '128', 'mha', 'full', 'bfloat16'),
    ('sm90', 'triton', '64', 'mha', 'causal', 'bfloat16'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the op serves
(`kernel_matrix.covering("attention_kernels")`, regenerated where the axes or the op's support change)."""


@cell("attention_kernels", covers=lambda case: dict(zip(AXES["attention_kernels"], case, strict=True)))
@pytest.mark.parametrize("case", [pytest.param(case, marks=generation_support.pinned(case[0]))
    for case in CASES], ids="-".join)
def a_kernels_training_step_is_on_par(case: tuple[str, ...]) -> None:
    """The op's training step of `case` on its kernel, on its device, on par with the reference path's (check
    1), from the float64 terms. Its routes take the kernel named and the reference path alone."""
    named = dict(zip(AXES["attention_kernels"], case, strict=True))
    heads, kv_heads, width, dtype = head_shapes(named, HEADS)
    _, keep = _masked(named["mask"])
    with generation.routes() as routes:
        assert_as_exact(jax.jit(_step(named, named["kernel"])), jax.jit(_step(named, REFERENCE)),
                        operands(width, heads, kv_heads, dtype), "-".join(case), seeds=SEEDS,
                        terms=terms_of(keep, heads))
    recorded = {found.kernel for found in routes if found.choice == CHOICE}
    assert recorded == {named["kernel"], REFERENCE}, sorted(recorded)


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


def per_shard(choice: str, kernel: str) -> dict:
    """`kernel`'s per-shard cells (tests/test_per_shard.py): its first case (`CASES`) the kernel launches in
    (a full-attention one where it has one; for a call no derivative is taken of, one whose forward the
    template takes, `attention_kernels.template_infers`), as `heads_shard` runs it."""
    del choice
    cases = [dict(zip(AXES["attention_kernels"], case, strict=True)) for case in CASES if case[1] == kernel]
    if kernel == attention_kernels.INFERENCE.name:
        cases = [case for case in cases
                 if attention_kernels.template_infers(jnp.dtype(case["dtype"]), int(case["width"]),
                                                      case["mask"] != "full")]
    if not cases:
        return {}
    case = next((case for case in cases if case["heads"] == "mha"), cases[0])
    return {"tensor": heads_shard(case, kernel)}
