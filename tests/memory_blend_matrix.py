"""The memory blend's check-1 matrix, one of the kernel families': a cross-pass memory's lanes mixed by each
token's Sinkhorn-normalized matrix and blended toward the pass's total at the lanes' rates
(`norm_swiglu.memory_blend`), forward and backward through the kernel on par with XLA's arithmetic from
float64, at a narrow width and a 2048-wide stream's.

The kernel under test is Rime's launch (`rime.mhc_stream_mix`), named where the cells run it: the cells'
`CHOICES` are `memory_blend`.
"""

import jax
import jax.numpy as jnp
import numpy as np
from kernel_matrix import AXES, matrix_cell, ran_alone, traced_routes
from reference_error import assert_as_exact, with_gradients

from dew.nn.hyper_connections import mix_streams
from dew.nn.kernels import generation, norm_swiglu, selection
from dew.nn.pass_rules import mixed_lanes as portable

LANES, ROWS = 4, (2, 37)
"""A memory's lanes or hyper-connection's streams and a call's rows: a step's batch and a ragged count of its
tokens."""
CHOICES = frozenset({"memory_blend", "stream_mix"})
"""The `generation.CHOICES` entries the cells run: each cell asserts that the routes it records run its op's
`rime` kernel and every other choice runs at XLA."""
KERNELS = {"memory_blend": frozenset({"rime"}), "stream_mix": frozenset({"rime"})}
"""The kernels under test of each choice the cells run: Rime's `rime.mhc_stream_mix` launches."""


def _entry(op: str, kernel: str, axes=None):
    """`op` as its caller takes it, its selector asked, `kernel` named."""
    if op == "stream_mix":
        def run_mix(post, comb, output, streams):
            with generation.chosen(stream_mix=kernel):
                return mix_streams(post, comb, output, streams, axes=axes)
        return run_mix

    def call(lanes, mixing, rate, total):
        with generation.chosen(memory_blend=kernel):
            chosen, plan = norm_swiglu.blend_kernel("auto", lanes, mixing, rate, total, axes=axes)
            if chosen == "rime":
                return norm_swiglu.memory_blend(lanes, mixing, rate, total, portable, plan=plan)
            return portable(lanes, mixing, rate, total)
    return call


def _specs(case: dict[str, str]) -> tuple:
    """`case`'s operands and the output's cotangent, abstract: lanes/streams and a branch of its dtype, an
    fp32 matrix and fp32 rates."""
    dtype, width = jnp.dtype(case["dtype"]), int(case["width"])
    if case["op"] == "stream_mix":
        streams = jax.ShapeDtypeStruct((*ROWS, LANES, width), dtype)
        return (jax.ShapeDtypeStruct((*ROWS, LANES), jnp.float32),
                jax.ShapeDtypeStruct((*ROWS, LANES, LANES), jnp.float32),
                jax.ShapeDtypeStruct((*ROWS, width), dtype), streams, streams)
    lanes = jax.ShapeDtypeStruct((LANES, *ROWS, width), dtype)
    return (lanes, jax.ShapeDtypeStruct((*ROWS, LANES, LANES), jnp.float32),
            jax.ShapeDtypeStruct((*ROWS, LANES), jnp.float32), jax.ShapeDtypeStruct((*ROWS, width), dtype),
            lanes)


def supported(case: dict[str, str]) -> bool:
    """Whether the route serves `case`, as its family's covering asks: traced for its shapes as its
    generation, the kernel named, reports `rime` for its op (a refusal, a call it does not serve)."""
    op = case["op"]
    try:
        routes = traced_routes(case["generation"], with_gradients(_entry(op, "rime")), *_specs(case))
    except selection.KernelRefused:
        return False
    return {route.kernel for route in routes if route.choice == op} == {"rime"}


CASES = (
    ('sm90', 'memory_blend', 'bfloat16', '64'),
    ('sm90', 'memory_blend', 'float32', '2048'),
    ('sm80', 'memory_blend', 'bfloat16', '2048'),
    ('sm80', 'memory_blend', 'float32', '64'),
    ('sm90', 'stream_mix', 'bfloat16', '2048'),
    ('sm90', 'stream_mix', 'float32', '64'),
    ('sm80', 'stream_mix', 'bfloat16', '64'),
    ('sm80', 'stream_mix', 'float32', '2048'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the route serves
(the matrices' covering of the family, regenerated where the axes or the route's support change)."""


def _drawn(case: dict[str, str]):
    specs = _specs(case)

    def draw(seed):
        rng = np.random.default_rng(seed)
        if case["op"] == "stream_mix":
            post_r, logits, out_r, st_r, cot_r = (rng.normal(size=spec.shape) for spec in specs)
            comb = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
            post = 2.0 / (1.0 + np.exp(-post_r))
            return tuple(value.astype(spec.dtype) for value, spec in
                         zip((post, comb, out_r, st_r, cot_r), specs, strict=True))
        lanes, logits, rate, total, cotangent = (rng.normal(size=spec.shape) for spec in specs)
        mixing = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
        rate = 1 / (1 + np.exp(-rate))
        return tuple(value.astype(spec.dtype) for value, spec in
                     zip((lanes, mixing, rate, total, cotangent), specs, strict=True))

    return draw


@matrix_cell("memory_blend", CASES)
def a_memory_blend_is_on_par(case: tuple[str, ...]) -> None:
    """The blend or stream mix of `case` on its GPU through the kernel, forward and backward, on par with
    XLA's arithmetic (check 1) from float64 truth."""
    combination = dict(zip(AXES["memory_blend"], case, strict=True))
    op = combination["op"]

    def truth(*operands):
        with jax.default_device(jax.devices("cpu")[0]):
            return with_gradients(_entry(op, "xla"))(*operands)

    with generation.routes() as routes:
        assert_as_exact(jax.jit(with_gradients(_entry(op, "rime"))),
                        jax.jit(with_gradients(_entry(op, "xla"))),
                        _drawn(combination), "-".join(case), seeds=32, truth_fn=truth)
    ran_alone(routes, (op, "rime"), {op})


def per_shard(choice: str, kernel: str) -> dict:
    """Per-shard cells (`sharded.Shard`, tests/test_per_shard.py) for `stream_mix` on each mesh axis
    `RESIDUAL` splits."""
    if choice != "stream_mix":
        return {}
    from flax import linen as nn
    from jax.sharding import AbstractMesh, PartitionSpec
    from sharded import Shard

    from dew.mesh import DEFAULT_RULES, MESH_AXES, logical_spec, mesh_axes
    from dew.nn.sharding import RESIDUAL

    case = {"generation": "sm90", "op": "stream_mix", "dtype": "bfloat16", "width": "64"}
    rows = (*ROWS, 64)
    splits = {
        axis: spec
        for axis in MESH_AXES
        if axis in mesh_axes(spec := logical_spec(
            RESIDUAL, rows, rules=DEFAULT_RULES,
            mesh=AbstractMesh(tuple(2 if name == axis else 1 for name in MESH_AXES), MESH_AXES)))
    }

    def cell(split: str) -> Shard:
        spec = splits[split]

        def placed(leaf) -> PartitionSpec:
            if leaf.ndim == len(rows):
                return PartitionSpec(*spec[:-1], None) if leaf.shape[-1] == LANES else spec
            return PartitionSpec(*spec[:-1], None, None if leaf.shape[-1] == LANES else spec[-1])

        def specs(mesh) -> list:
            del mesh
            return [jax.tree.map(placed, operand) for operand in _specs(case)]

        def truth(*operands):
            with jax.default_device(jax.devices("cpu")[0]):
                return with_gradients(_entry("stream_mix", "xla"))(*operands)

        return Shard(with_gradients(_entry("stream_mix", kernel, RESIDUAL)), _drawn(case), specs, truth,
                     32, split, context=lambda: nn.logical_axis_rules(DEFAULT_RULES))

    return {split: cell(split) for split in splits}
