"""Public attention-op kernels Check-1 matrix: training-step parity across
generations, kernels (`flash`, `triton`, `cudnn`, `rime`, `tpu`, the split forwards), widths, heads, and
masks."""

import contextlib
from typing import get_args

import jax
import jax.numpy as jnp
import numpy as np
from attention_oracle import kept, traced_attention_terms
from jax.sharding import Mesh
from kernel_matrix import AXES, head_shapes, matrix_cell
from reference_error import assert_as_exact

from dew.nn import attention, attention_kernels
from dew.nn.kernels import generation, selection

CHOICE = "attention"
REFERENCE = "reference"
CHOICES = frozenset({CHOICE})
KERNELS = {CHOICE: frozenset(AXES["attention_kernels"]["kernel"])}
NAMED = frozenset(get_args(attention.AttentionImpl))
LENGTH = 1024
DOCUMENTS = 4
SEEDS = 8
HEADS = {"mha": (8, 8), "gqa-8-2": (8, 2)}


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
    ('sm90', 'cudnn', '256', 'mha', 'documents', 'bfloat16'),
    ('sm90', 'flash_inference', '256', 'mha', 'full', 'bfloat16'),
    ('sm90', 'cudnn_inference', '256', 'mha', 'full', 'bfloat16'),
    ('v5e', 'tpu', '128', 'mha', 'documents', 'bfloat16'),
    ('sm80', 'cudnn', '64', 'mha', 'full', 'float16'),
    ('v5e', 'rime', '128', 'gqa-8-2', 'causal', 'bfloat16'),
    ('v5e', 'tpu', '256', 'mha', 'full', 'bfloat16'),
    ('sm90', 'flash_inference', '128', 'mha', 'documents', 'float16'),
    ('sm80', 'triton', '256', 'mha', 'causal', 'float32'),
    ('sm80', 'cudnn_inference', '64', 'gqa-8-2', 'documents', 'bfloat16'),
    ('sm90', 'rime', '256', 'gqa-8-2', 'causal', 'float16'),
    ('sm90', 'cudnn', '128', 'gqa-8-2', 'causal', 'bfloat16'),
    ('sm90', 'rime', '64', 'mha', 'full', 'float16'),
    ('sm90', 'cudnn_inference', '128', 'mha', 'causal', 'float16'),
    ('sm80', 'rime', '128', 'mha', 'full', 'bfloat16'),
    ('sm80', 'flash_inference', '64', 'gqa-8-2', 'causal', 'bfloat16'),
    ('sm80', 'rime', '256', 'mha', 'documents', 'float32'),
    ('v5e', 'tpu', '64', 'gqa-8-2', 'causal', 'float32'),
    ('sm90', 'flash', '128', 'mha', 'full', 'bfloat16'),
    ('sm90', 'triton', '64', 'mha', 'causal', 'bfloat16'),
)


@matrix_cell("attention_kernels", CASES)
def a_kernels_training_step_is_on_par(case: tuple[str, ...]) -> None:
    named = dict(zip(AXES["attention_kernels"], case, strict=True))
    heads, kv_heads, width, dtype = head_shapes(named, HEADS)
    with generation.routes() as routes:
        assert_as_exact(jax.jit(_step(named, named["kernel"])), jax.jit(_step(named, REFERENCE)),
                        _operands(width, heads, kv_heads, dtype), "-".join(case), seeds=SEEDS,
                        terms=_terms(_kept(named["mask"])))
    recorded = {found.kernel for found in routes if found.choice == CHOICE}
    assert recorded == {named["kernel"], REFERENCE}, sorted(recorded)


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
