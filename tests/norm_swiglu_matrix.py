"""The fused norms' and SiLU products' check-1 matrix (tests/kernel_matrix.py): a training step through the
public entry of each kernel on par with the same entry's XLA arithmetic.

Each cell runs an entry as a model's block does, the forward and its reverse mode in one program: the pre-norm
seam's plain, stream (`norms.stream_rms_normalized`, the residual stream and its norm), gated
(`norms.gated_rms_normalized`, Qwen3-Next's) or collapsed (`norms.collapsed_rms_normalized`, a
hyper-connection's read of its streams and the read's norm) RMS norm, or the SwiGLU product of a gate and an
up projection apart (`activations.gated_product`) or of one packed projection's two halves read in place
(`activations.packed_gated_product`). The output and the gradient of every differentiable operand
(`reference_error.with_gradients`, a drawn cotangent) are held to the same entry's with its choice named XLA
(`generation.chosen`, check 1), from the entry in float64 on the CPU, as tests/test_norm_swiglu.py holds the
kernels it calls itself. The kernels under test are each op's (`KERNEL`: the norms' and the gated read's
Pallas kernels, SwiGLU's Rime launch), named where the cells run them: the cells' `CHOICES` are `rms_norm`,
`swiglu` and the contiguous `gated_read`, a cell running its own op's and naming XLA for the rest.

What the route serves is read from the op's own selector (`norm_swiglu.NORM`, `SWIGLU`): the entry's training
step traced for its shapes as the case's generation within an abstract mesh of one of its devices, its op's
kernel named, a call the kernel's requirements refuse (a norm wider than its register tile) raising
`selection.KernelRefused`, and the route the selector reports that kernel's.
"""

import functools

import jax
import jax.numpy as jnp
from kernel_matrix import AXES, matrix_cell, ran_alone, traced_routes
from reference_error import assert_as_exact, with_gradients

from dew._rime import composites
from dew.nn import activations, norms
from dew.nn.kernels import gated_read, generation, selection

LEAD = (2, 64)
"""A call's leading axes, its rows: a step's batch and tokens."""
WIDTHS = {"narrow": 31, "ragged": 1000, "wide": 4096, "beyond": 16384}
"""The feature width of each value of the `width` axis: a row narrower than a warp, one no power of two
divides (the masked columns), one whole row of a program (4096), and one wider than a program's register tile,
which the norm walks a step of its columns at a time (row 820)."""
WAYS = 4
FORMS = {"rms_norm": ("plain", "stream", "gated", "collapsed"), "swiglu": ("apart", "packed"),
         "gated_read": ("contiguous",)}
"""The forms each op's entries take, by the `op` axis's value."""
EPSILON = 1e-5
WEIGHT = {"scale_offset": True, "scale_after_cast": True, "fp32_statistics": True}
"""The norm's weight and statistics as Gemma's: `1 + w` stored, its product rounded after the cast, the most
roundings a norm makes, the statistics in fp32."""
SEEDS = {"narrow": 32, "ragged": 32, "wide": 8, "beyond": 8}
"""Each width's declared draws for check 1 (`reference_error.seeds_for`, sized as tests/test_norm_swiglu.py's
`SEEDS` are: the fewest for which XLA compared with itself resolves the factor in every output and
gradient)."""
KERNEL = {"rms_norm": "pallas", "swiglu": "rime", "gated_read": "pallas"}
"""Each op's kernel under test, which the cells name where they run them: the norms' and the gated read's
Pallas kernels, SwiGLU's Rime launch (`rime.swiglu`)."""
REFERENCE = "xla"
"""The selectors' name for XLA's arithmetic, the reference path's route and the other op's in every cell."""
CHOICES = frozenset(FORMS)
"""The `generation.CHOICES` entries the cells run: each cell asserts that its routes run its op's kernel
(`KERNEL`) and that any other choice runs at XLA."""
KERNELS = {"rms_norm": frozenset({"pallas", "rime"}), "swiglu": frozenset({"rime"}),
           "gated_read": frozenset({"pallas"})}
"""The kernels under test of each choice the cells run: the norm's Pallas and Rime kernels, SwiGLU's Rime
launch and the gated read's Pallas kernel."""


def _entry(case: dict[str, str], output, axes=None):
    """`case`'s public entry as a function of its operands, its norm rounding to `output` (the products take
    their operands' dtype), naming its activations' logical `axes` where its layer does (`per_shard`): the
    weight is Gemma's, `1 + w` rounded after the cast, the most roundings a norm makes."""
    match case["form"]:
        case "plain":
            return lambda x, scale: norms.rms_normalized(x, scale, EPSILON, output, **WEIGHT, axes=axes)
        case "stream":
            return lambda x, branch, scale: norms.stream_rms_normalized(x, branch, scale, EPSILON, output,
                                                                        **WEIGHT, axes=axes)
        case "gated":
            return lambda x, gate, scale: norms.gated_rms_normalized(x, gate, scale, EPSILON, output, "silu",
                                                                     axes=axes)
        case "collapsed":
            # A hyper-connection's read: its weight `1 + w` multiplied before the cast, as its block's is.
            return lambda streams, pre, scale: norms.collapsed_rms_normalized(
                streams, pre, scale, EPSILON, output, scale_offset=True, scale_after_cast=False,
                fp32_statistics=True, axes=axes)
        case "apart":
            return activations.gated_product("swiglu", axes=axes)
        case "contiguous":
            from dew.nn.hyper_connections import _gated_read

            portable = functools.partial(_gated_read, WAYS)

            def read(up, streams):
                if gated_read.implementation(streams, WAYS, up.dtype, axes=axes) == KERNEL["gated_read"]:
                    return gated_read.read(up, streams, WAYS, portable, axes=axes)
                return portable(up, streams)

            return read
    return activations.packed_gated_product("swiglu", axes=axes)


def _named(case: dict[str, str], kernel: str) -> dict[str, str]:
    """The choices `case`'s cell names: its op's `kernel`, the other op's XLA."""
    return {**dict.fromkeys(CHOICES, REFERENCE), case["op"]: kernel}


def _call(case: dict[str, str], kernel: str, axes=None):
    """`case`'s entry through its op's selector named `kernel`, as a function of its operands, naming its
    activations' logical `axes` where given (`_entry`)."""
    entry = _entry(case, jnp.dtype(case["dtype"]), axes)

    def call(*operands):
        with generation.chosen(**_named(case, kernel)):
            return entry(*operands)

    return call


def _truth(case: dict[str, str]):
    """`case`'s entry in float64 through XLA, on the CPU: the cell's truth, on its operands widened."""
    entry = with_gradients(_entry(case, jnp.float64))

    def truth(*operands):
        with jax.default_device(jax.devices("cpu")[0]), generation.chosen(**_named(case, REFERENCE)):
            return entry(*operands)

    return truth


def _spec(case: dict[str, str]) -> tuple:
    """The shapes and dtypes of `case`'s operands then its cotangent, abstract: the rows, a residual branch or
    a gate beside them where the form has one (an fp32 stream's branch bf16, a `residual_in_fp32` model's
    block output), an fp32 weight where it has one, a packed projection's pair axis for the packed product;
    the stream's cotangent is a pair, one for the stream and one for its norm."""
    dtype, width = jnp.dtype(case["dtype"]), WIDTHS[case["width"]]
    rows = jax.ShapeDtypeStruct((*LEAD, width), dtype)
    scale = jax.ShapeDtypeStruct((width,), jnp.float32)
    match case["form"]:
        case "plain":
            return rows, scale, rows
        case "stream":
            branch = rows if dtype != jnp.float32 else jax.ShapeDtypeStruct(rows.shape, jnp.bfloat16)
            return rows, branch, scale, (rows, rows)
        case "gated":
            return rows, rows, scale, rows
        case "collapsed":
            # Its streams, each read at its weight, and the cotangent of the read and its norm.
            return (rows.update(shape=(*LEAD, WAYS, width)), jax.ShapeDtypeStruct((*LEAD, WAYS), jnp.float32),
                    scale, (rows, rows))
        case "contiguous":
            streams = rows.update(shape=(*LEAD, WAYS * width))
            return streams, streams, rows
        case "apart":
            # Mixed operands, their product promoted: an fp32 gate's up bf16, an fp16 gate's up fp32 (its
            # up's gradient the forward's rounded SiLU coefficient's).
            mixed = {jnp.dtype(jnp.float32): jnp.bfloat16, jnp.dtype(jnp.float16): jnp.float32}
            up = jax.ShapeDtypeStruct(rows.shape, mixed[dtype]) if dtype in mixed else rows
            return rows, up, jax.ShapeDtypeStruct(rows.shape, jnp.result_type(dtype, up.dtype))
    return jax.ShapeDtypeStruct((*LEAD, 2, width), dtype), rows


def _drawn(case: dict[str, str]):
    """A draw of `case`'s operands by seed: unit Gaussians in each one's dtype, a weight about 0.7."""
    def draw(seed: int):
        spec = _spec(case)
        leaves, tree = jax.tree.flatten(spec)
        keys = jax.random.split(jax.random.fold_in(jax.random.key(51), seed), len(leaves))
        drawn = [(0.7 + 0.2 * jax.random.normal(key, leaf.shape)).astype(leaf.dtype)
                 if leaf.dtype == jnp.float32 and leaf.shape == (WIDTHS[case["width"]],)
                 else jax.random.normal(key, leaf.shape).astype(leaf.dtype)
                 for key, leaf in zip(keys, leaves, strict=True)]
        return tuple(jax.tree.unflatten(tree, drawn))

    return draw


def supported(case: dict[str, str]) -> bool:
    """Whether the route serves `case` (tests/kernel_matrix.py): its op has the form (`FORMS`), and its
    entry's training step, traced for its shapes as its generation within an abstract mesh of one of its
    devices with the op's kernel named (`KERNEL`), is not refused by the kernel's requirements
    (`selection.KernelRefused`) and reports that kernel for the op."""
    if case["form"] not in FORMS[case["op"]]:
        return False
    kernel = KERNEL[case["op"]]
    try:
        routes = traced_routes(case["generation"], with_gradients(_call(case, kernel)), *_spec(case))
    except selection.KernelRefused:
        return False
    return {route.kernel for route in routes if route.choice == case["op"]} == {kernel}


# No SwiGLU case where this jaxlib lowers no Rime composite, its launch under test (an aarch64 host's).
CASES = tuple(case for case in (
    ('sm90', 'gated_read', 'contiguous', 'bfloat16', 'narrow'),
    ('sm80', 'gated_read', 'contiguous', 'float16', 'ragged'),
    ('sm90', 'gated_read', 'contiguous', 'float32', 'wide'),
    ('sm80', 'gated_read', 'contiguous', 'bfloat16', 'beyond'),
    ('sm90', 'rms_norm', 'plain', 'bfloat16', 'narrow'),
    ('sm90', 'swiglu', 'apart', 'float16', 'ragged'),
    ('sm80', 'rms_norm', 'stream', 'float16', 'wide'),
    ('sm80', 'swiglu', 'packed', 'bfloat16', 'beyond'),
    ('sm90', 'rms_norm', 'gated', 'float32', 'beyond'),
    ('sm80', 'swiglu', 'apart', 'float32', 'narrow'),
    ('sm90', 'swiglu', 'packed', 'float32', 'wide'),
    ('sm80', 'rms_norm', 'plain', 'float32', 'ragged'),
    ('sm90', 'rms_norm', 'stream', 'bfloat16', 'ragged'),
    ('sm80', 'rms_norm', 'gated', 'bfloat16', 'wide'),
    ('sm90', 'rms_norm', 'plain', 'float16', 'beyond'),
    ('sm90', 'rms_norm', 'gated', 'float16', 'narrow'),
    ('sm90', 'rms_norm', 'stream', 'float32', 'narrow'),
    ('sm90', 'swiglu', 'apart', 'bfloat16', 'wide'),
    ('sm90', 'swiglu', 'packed', 'float16', 'narrow'),
    ('sm90', 'rms_norm', 'plain', 'bfloat16', 'wide'),
    ('sm90', 'rms_norm', 'stream', 'bfloat16', 'beyond'),
    ('sm90', 'rms_norm', 'gated', 'bfloat16', 'ragged'),
    ('sm90', 'swiglu', 'apart', 'bfloat16', 'beyond'),
    ('sm90', 'swiglu', 'packed', 'bfloat16', 'ragged'),
    ('sm90', 'rms_norm', 'collapsed', 'bfloat16', 'narrow'),
    ('sm80', 'rms_norm', 'collapsed', 'float16', 'ragged'),
    ('sm90', 'rms_norm', 'collapsed', 'float32', 'wide'),
    ('sm80', 'rms_norm', 'collapsed', 'bfloat16', 'beyond'),
) if KERNEL[case[1]] != "rime" or composites.rime_composites_supported())
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the route serves
(`kernel_matrix.covering("norm_swiglu")`, regenerated where the axes or the route's support change)."""


@matrix_cell("norm_swiglu", CASES)
def a_fused_entrys_training_step_is_on_par(case: tuple[str, ...]) -> None:
    """The fused kernel's training step of `case` on its GPU on par with its entry's XLA arithmetic (check
    1): the output and the gradients of every operand, from the entry in float64. Its routes run its op's
    kernel (`KERNEL`) and every other choice at XLA (`CHOICES`)."""
    combination = dict(zip(AXES["norm_swiglu"], case, strict=True))
    kernel = KERNEL[combination["op"]]
    with generation.routes() as routes:
        assert_as_exact(jax.jit(with_gradients(_call(combination, kernel))),
                        jax.jit(with_gradients(_call(combination, REFERENCE))), _drawn(combination),
                        "-".join(case), seeds=SEEDS[combination["width"]], truth_fn=_truth(combination))
    ran_alone(routes, (combination["op"], kernel), {combination["op"]}, (REFERENCE,))


def per_shard(choice: str, kernel: str) -> dict:
    """`kernel`'s per-shard cells (`sharded.Shard`, tests/test_per_shard.py): each form of `choice`'s entry
    (`FORMS`) at a ragged width, called as its layer calls it, naming its activations' logical axes (a
    norm's the residual stream's, `sharding.RESIDUAL`; a product's the MLP's hidden ones,
    `sharding.MLP_HIDDEN`), over each mesh axis those axes are split on (`dew.mesh.logical_spec` under the
    default rules, a two-device mesh of that axis alone): every activation placed as that spec places the
    rows (a packed product's pair axis whole), a norm's weight whole."""
    from flax import linen as nn
    from jax.sharding import AbstractMesh, PartitionSpec
    from sharded import Shard

    from dew.mesh import DEFAULT_RULES, MESH_AXES, logical_spec
    from dew.nn.sharding import MLP_HIDDEN, RESIDUAL

    axes = MLP_HIDDEN if choice == "swiglu" else RESIDUAL
    rows = (*LEAD, WIDTHS["ragged"])

    def laid(split: str) -> PartitionSpec:
        mesh = AbstractMesh(tuple(2 if axis == split else 1 for axis in MESH_AXES), MESH_AXES)
        return logical_spec(axes, rows, rules=DEFAULT_RULES, mesh=mesh)

    def named(spec: PartitionSpec) -> set[str]:
        return {name for each in spec if each is not None
                for name in ((each,) if isinstance(each, str) else each)}

    splits = {split: laid(split) for split in MESH_AXES}
    splits = {split: spec for split, spec in splits.items() if split in named(spec)}

    def cell(form: str, split: str) -> Shard:
        case = {"generation": "sm90", "op": choice, "form": form, "dtype": "bfloat16", "width": "ragged"}
        spec = splits[split]

        def placed(leaf) -> PartitionSpec:
            if leaf.ndim == 1:
                return PartitionSpec()
            if leaf.ndim == len(rows) and leaf.shape[-1] == WAYS:
                # A read's weights, a stream each, whole along their streams.
                return PartitionSpec(*spec[:-1], None)
            # A packed product's pair axis, beside its hidden width, whole.
            return spec if leaf.ndim == len(rows) else PartitionSpec(*spec[:-1], None, spec[-1])

        def specs(mesh) -> list:
            del mesh
            return [jax.tree.map(placed, operand) for operand in _spec(case)]

        return Shard(with_gradients(_call(case, kernel, axes)), _drawn(case), specs, _truth(case),
                     SEEDS[case["width"]], split, context=lambda: nn.logical_axis_rules(DEFAULT_RULES))

    return {f"{form}-{split}": cell(form, split) for form in FORMS[choice] for split in splits}
