"""Public attention-op kernels Check-1 matrix: training-step parity across
generations, kernels (`flash`, `triton`, `cudnn`, `rime`, `tpu`, the split forwards), widths, heads, and
masks."""

import contextlib
import importlib
import os
from typing import get_args

import lane_environment
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import kept, traced_attention_terms
from jax.sharding import Mesh
from kernel_matrix import AXES, head_shapes, matrix_cell
from reference_error import assert_as_exact

from dew.nn import attention, attention_kernels
from dew.nn.kernels import generation, selection
from dew.nn.kernels.lowered import kernel_calls

CHOICE = "attention"
REFERENCE = "reference"
CHOICES = frozenset({CHOICE})
KERNELS = {CHOICE: frozenset(AXES["attention_kernels"]["kernel"])}
NAMED = frozenset(get_args(attention.AttentionImpl))
LENGTH = 1024
DOCUMENTS = 4
SEEDS = 8
HEADS = {"mha": (8, 8), "gqa-8-2": (8, 2)}
VENDOR = frozenset({"attention", "packed_attention"})
"""The kinds of kernel call a vendor's fused attention lowers to, cuDNN's or FlashAttention's
(`lowered.kernel_calls`), which reads them alike: whose each is, `_vendors` reads by the targets
FlashAttention's wheel registers."""


def _kept(mask: str) -> np.ndarray:
    """The keys each query sees under `mask`: every key, the causal ones, or the causal ones of its
    document (`DOCUMENTS` of equal length)."""
    segments = (np.repeat(np.arange(DOCUMENTS, dtype=np.int32), LENGTH // DOCUMENTS)[None]
                if mask == "documents" else None)
    return kept(LENGTH, LENGTH, causal=mask != "full", segment_ids=segments)


def _operands(width: int, heads: int, kv_heads: int, dtype):
    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 4)
        query, dout = (jax.random.normal(stream, (1, LENGTH, heads, width), dtype) for stream in streams[:2])
        key, value = (jax.random.normal(s, (1, LENGTH, kv_heads, width), dtype) for s in streams[2:])
        return query, key, value, dout

    return draw


def _terms(keep):
    def terms(query, key, value, dout):
        with jax.enable_x64(new_val=True):
            return tuple(traced_attention_terms(query, key, value, dout, keep)[:4])

    return terms


def _forward_terms(keep):
    """The output's terms alone (`_terms`), an undifferentiated call's."""
    terms = _terms(keep)
    return lambda query, key, value: terms(query, key, value, jnp.zeros_like(query))[0]


def _attended(case: dict[str, str], kernel: str):
    segments = (jnp.asarray(np.repeat(np.arange(DOCUMENTS, dtype=np.int32), LENGTH // DOCUMENTS)[None])
                if case["mask"] == "documents" else None)

    def attended(query, key, value):
        with contextlib.nullcontext() if kernel in NAMED else generation.chosen(**{CHOICE: kernel}):
            return attention.scaled_dot_product_attention(
                query, key, value, implementation=kernel if kernel in NAMED else "auto",
                causal=case["mask"] != "full", segment_ids=segments,
                max_segments=None if segments is None else DOCUMENTS)

    return attended


def _step(case: dict[str, str], kernel: str):
    attended = _attended(case, kernel)

    def step(query, key, value, dout):
        out, pull = jax.vjp(attended, query, key, value)
        return (out, *pull(dout.astype(out.dtype)))

    return step


def _spec(case: dict[str, str]) -> tuple:
    heads, kv_heads, width, dtype = head_shapes(case, HEADS)
    query = jax.ShapeDtypeStruct((1, LENGTH, heads, width), dtype)
    key = jax.ShapeDtypeStruct((1, LENGTH, kv_heads, width), dtype)
    return query, key, key, query


def native(kernel: str) -> bool:
    backend = [need for need in attention_kernels.ATTENTION.kernel(kernel).supports if need.code == "backend"]
    return all(need.check(None) is None for need in backend)


def supported(case: dict[str, str]) -> bool:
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
    ('v5e', 'rime', '64', 'mha', 'documents', 'float32'),
    ('sm80', 'cudnn', '64', 'mha', 'full', 'float16'),
    ('v5e', 'tpu', '128', 'gqa-8-2', 'causal', 'bfloat16'),
    ('sm90', 'flash_inference', '128', 'mha', 'documents', 'float16'),
    ('sm90', 'cudnn_inference', '256', 'mha', 'full', 'bfloat16'),
    ('sm80', 'triton', '256', 'mha', 'causal', 'float32'),
    ('sm80', 'cudnn', '128', 'gqa-8-2', 'documents', 'bfloat16'),
    ('sm80', 'cudnn_inference', '64', 'gqa-8-2', 'causal', 'float16'),
    ('v5e', 'rime', '256', 'gqa-8-2', 'full', 'bfloat16'),
    ('sm80', 'flash_inference', '64', 'gqa-8-2', 'causal', 'bfloat16'),
    ('sm90', 'rime', '128', 'mha', 'causal', 'float16'),
    ('v5e', 'tpu', '64', 'mha', 'full', 'float32'),
    ('sm90', 'cudnn', '256', 'mha', 'causal', 'bfloat16'),
    ('sm90', 'flash', '128', 'mha', 'full', 'bfloat16'),
    ('sm90', 'triton', '64', 'mha', 'causal', 'bfloat16'),
    ('sm90', 'flash_inference', '256', 'mha', 'full', 'bfloat16'),
    ('sm90', 'cudnn_inference', '128', 'mha', 'documents', 'bfloat16'),
    ('v5e', 'tpu', '256', 'mha', 'documents', 'bfloat16'),
    ('sm80', 'rime', '64', 'mha', 'causal', 'bfloat16'),
)


@contextlib.contextmanager
def _schedules(kernel: str):
    """The XLA flags `kernel`'s cell runs under: the lane's, but where its backward needs XLA's default
    schedules (FlashAttention's atomic sum of the query gradient, which `--xla_gpu_deterministic_ops` refuses:
    `attention_kernels.FLASH_BACKWARD`) those of a user's process, without that flag
    (`lane_environment.without_deterministic_ops`); every other kernel keeps the lane's ordered schedules."""
    with pytest.MonkeyPatch.context() as patch:
        if any(need.code == "deterministic" for need in attention_kernels.ATTENTION.kernel(kernel).supports):
            flags = os.environ.get("XLA_FLAGS", "")
            patch.setenv("XLA_FLAGS", lane_environment.without_deterministic_ops(flags))
        yield


@matrix_cell("attention_kernels", CASES)
def a_kernels_training_step_is_on_par(case: tuple[str, ...]) -> None:
    """A kernel's training step on par with XLA's attention from float64 truth, its route the kernel's; and a
    split route's undifferentiated call on its vendor's forward (`_forward_is_on_par`), which its training
    step, Rime's both ways, never runs."""
    named = dict(zip(AXES["attention_kernels"], case, strict=True))
    heads, kv_heads, width, dtype = head_shapes(named, HEADS)
    draw, keep, kernel = _operands(width, heads, kv_heads, dtype), _kept(named["mask"]), named["kernel"]
    with _schedules(kernel), generation.routes() as routes:
        assert_as_exact(jax.jit(_step(named, kernel)), jax.jit(_step(named, REFERENCE)), draw, "-".join(case),
                        seeds=SEEDS, terms=_terms(keep))
    recorded = {found.kernel for found in routes if found.choice == CHOICE}
    assert recorded == {kernel, REFERENCE}, sorted(recorded)
    if attention_kernels.primal_alone(kernel) is not None:
        _forward_is_on_par(named, "-".join(case), draw, keep)


def _vendors(calls) -> set[str]:
    """Whose launches `calls` make (a lowered program's kernel calls, `lowered.kernel_calls`: its custom calls
    and its `rime.*` composites alike): 'rime' for Rime's, a composite or its launch; 'flash' for a fused
    attention whose target FlashAttention's wheel registers (`dew_flash_attn.TARGETS`); 'cudnn' for any other
    fused attention (cuDNN's, the only other the kernel calls read as one)."""
    flash = importlib.import_module("dew_flash_attn").TARGETS
    found = set()
    for call in calls:
        if call.kind == "rime":
            found.add("rime")
        elif call.kind in VENDOR:
            found.add("flash" if call.name in flash else "cudnn")
    return found


def _forward_is_on_par(named: dict[str, str], label: str, draw, keep) -> None:
    """A split route's undifferentiated call (`attention_kernels.primal_alone`): lowered to its own vendor's
    fused attention alone, FlashAttention's or cuDNN's as the route names it, no other's and no Rime launch,
    and on par with XLA's attention from float64 truth."""
    import tier_wire

    vendor = attention_kernels.primal_alone(named["kernel"])[0]
    forward = jax.jit(_attended(named, named["kernel"]))
    if not tier_wire.preparing():
        calls = kernel_calls(forward.lower(*_spec(named)[:3]))
        assert _vendors(calls) == {vendor}, (vendor, [(call.kind, call.name) for call in calls])
    assert_as_exact(forward, jax.jit(_attended(named, REFERENCE)), lambda seed: draw(seed)[:3],
                    f"{label} undifferentiated", seeds=SEEDS, terms=_forward_terms(keep))


def heads_shard(case: dict[str, str], kernel: str):
    from flax import linen as nn
    from jax.sharding import PartitionSpec
    from sharded import Shard

    from dew.mesh import DEFAULT_RULES

    heads, kv_heads, width, dtype = head_shapes(case, HEADS)

    def specs(mesh) -> list:
        del mesh
        return [PartitionSpec(None, None, "tensor")] * 4

    return Shard(_step(case, kernel), _operands(width, heads, kv_heads, dtype), specs, _step(case, REFERENCE),
                 SEEDS, "tensor", context=lambda: nn.logical_axis_rules(DEFAULT_RULES),
                 target=case["generation"])


def per_shard(choice: str, kernel: str) -> dict:
    del choice
    cases = [dict(zip(AXES["attention_kernels"], case, strict=True)) for case in CASES if case[1] == kernel]
    if not cases:
        return {}
    case = next((c for c in cases if c["heads"] == "mha"), cases[0])
    return {"tensor": heads_shard(case, kernel)}
