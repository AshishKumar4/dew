"""A served expert bank's product where a decode's run holds its stack whole
(`dew.nn.expert_parameters.Layered`): Qwix's codes of each expert's matrix under a scale a column
(`dew.quantization.Annotated`, a weight-only rule's, `dew.nn.expert_rules.served_bank`), which Rime's GEMM
reads at the layer's matrices where the stack holds them, each code times its column's scale rounded to the
compute dtype as Qwix's dequantization rounds it (`_read`), the products summed in fp32 as Qwix's weight-only
product sums them: a decode step reads each expert's codes a byte a weight where its scan cut the layer's bank
out of the stack and Qwix widened it into a bfloat16 copy, every layer, every step (row 1346). Elsewhere None,
the layer's bank cut out for Qwix's own product."""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
from flax.typing import Dtype

from dew.nn.kernels import generation, selection, xla_products
from dew.nn.kernels.axes import GROUPS
from dew.nn.kernels.grouped_rows import group_offsets
from dew.nn.sharding import launched_whole

SERVED_ROW = "row 1346"

CODES = (jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float8_e5m2))
"""The codes Rime's GEMM reads as its elements (`hooks::Dtype`'s): an int8 bank's, which it does not read
yet, is cut out a layer at a time."""


@functools.cache
def _read(scale: jnp.dtype, compute: jnp.dtype) -> str:
    """The program Rime's GEMM reads a served bank's codes through: each code (its lane, widened exactly)
    times its column's scale (a side over the bank's matrices and their columns) rounded to `compute`, as
    Qwix's dequantization multiplies them once its product promotes the scales
    (`quantization.quantized_in`): an exact fp32 product, rounded once to `compute`."""
    from dew._rime import hooks as rime_hooks

    tile = jax.ShapeDtypeStruct((rime_hooks.TILE[0], 1), scale)
    return rime_hooks.program(lambda code, held: code * held.astype(compute).astype(jnp.float32), 1,
                              [(tile, (GROUPS, 'rows'))], ('rows', 'depth'), jnp.float32, (compute,)).text


def _launch(rows: jax.Array, codes: jax.Array, scales: jax.Array, sizes: jax.Array, first: jax.Array, *,
            program: str) -> jax.Array:
    """`rows` times each group's matrix of `codes` (`[matrices, depth, width]`, a stack's every layer's) from
    matrix `first` on, read through `program` over `scales` (`[matrices, width]`), in fp32."""
    from dew._rime.composites import gemm as rime_gemm

    made = rime_gemm.grouped_gmm(rows, codes, group_offsets(sizes), scales,
                                 output_dtype=jnp.dtype(jnp.float32), b_layout='kn', prologue_b=program,
                                 first=first)
    assert isinstance(made, jax.Array), "an unpaired product has one output"
    return made


def _portable(rows: jax.Array, codes: jax.Array, scales: jax.Array, sizes: jax.Array, first: jax.Array, *,
              compute: jnp.dtype) -> jax.Array:
    """`_launch`'s value in XLA: the layer's matrices cut out, dequantized as Qwix dequantizes them."""
    groups = sizes.shape[0]
    held = jax.lax.dynamic_slice_in_dim(codes, first, groups)
    scaled = jax.lax.dynamic_slice_in_dim(scales, first, groups).astype(compute)
    return jax.lax.ragged_dot(rows, held.astype(compute) * scaled[:, None, :], sizes,
                              preferred_element_type=jnp.float32)


@dataclasses.dataclass(eq=False)
class ServedCase:
    """Facts deciding whether a served bank's product runs on Rime's GEMM reading its codes where they lie:
    the abstract operands `_launch` takes, the program reading them, and whether its launch reads them whole
    (`launched_whole`)."""

    operands: tuple[jax.ShapeDtypeStruct, ...]
    program: str
    whole: bool

    @functools.cached_property
    def rime(self) -> str | None:
        """Why Rime's GEMM does not read the codes where they lie (`composites.common.declined_here`), None
        where it does."""
        from dew._rime.composites import common as rime_common

        return rime_common.declined_here(functools.partial(_launch, program=self.program), *self.operands)


SERVED_BANK: selection.Op[ServedCase] = selection.Op(generation.Choice.GROUPED_MATMUL, (
    selection.Kernel[ServedCase]('rime', (
        selection.Requirement(
            'sharding', lambda case: case.whole,
            "a mesh axis or its operands' placement splits them: Qwix's product partitions them, which a "
            "launch reads whole", SERVED_ROW),
        selection.Requirement('rime', lambda case: case.rime is None, lambda case: str(case.rime),
                              SERVED_ROW),
    ), rime=True),
    selection.Kernel('xla', (), generic=True, portable=True)))
"""A served bank's product's selector (`served_product`), the grouped products' choice: Rime's GEMM reading
the codes where the stack holds them wherever it takes the call, else Qwix's product of the layer cut out."""


def served_product(rows: jax.Array, codes: jax.Array, scale: jax.Array, layer: jax.Array,
                   group_sizes: jax.Array, compute: Dtype, *, interpret_on_cpu: bool = False
                   ) -> jax.Array | None:
    """`rows` (`[rows, depth]`, in `compute`) times each group's matrix of a served stack's layer `layer`,
    `codes` (`[layers, experts, depth, width]`) under `scale` (`[layers, experts, 1, width]`, a column's
    each), in fp32: Qwix's weight-only product of the layer's matrices dequantized, read where the stack
    holds them (`SERVED_BANK`). None where its selector takes XLA's, or where Rime's GEMM reads no such
    bank: codes it reads no element of (`CODES`), scales other than a column's, or rows in another dtype than
    bfloat16."""
    layers, experts, depth, width = codes.shape
    if (jnp.dtype(compute) != jnp.dtype(jnp.bfloat16) or jnp.dtype(codes.dtype) not in CODES
            or scale.shape != (layers, experts, 1, width)):
        return None
    operands = (rows, codes.reshape(layers * experts, depth, width), scale.reshape(layers * experts, width),
                group_sizes.astype(jnp.int32), jnp.asarray(layer, jnp.int32) * experts)
    program = _read(jnp.dtype(scale.dtype), jnp.dtype(compute))
    with xla_products.interpreted_context(interpret_on_cpu):
        case = ServedCase(tuple(jax.ShapeDtypeStruct(each.shape, each.dtype) for each in operands), program,
                          launched_whole(rows, codes, scale))
        if selection.select(SERVED_BANK, case).kernel != 'rime':
            return None

    def kernel(*held: jax.Array, interpret: bool) -> jax.Array:
        del interpret  # Rime's composite lowers its decomposition where no GPU takes it
        return _launch(*held, program=program)

    with xla_products.interpreted_context(interpret_on_cpu):
        return xla_products.dispatched(kernel, functools.partial(_portable, compute=jnp.dtype(compute)),
                                       interpret_on_cpu, *operands)
