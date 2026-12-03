"""A consumer's register values staged into shared memory for its products to read
(`dew.nn.kernels.templates.mosaic.Family.staged`, `staged_together`): each value in its own buffer, an
mma.sync issuer's split-column stores bracketed by Mosaic GPU's own barriers in the order a reused buffer
needs, and a staged block fenced for asynchronous product readers alone (rows 5260, 13053)."""


import jax
import jax.numpy as jnp
import pytest
from jax.experimental.pallas import mosaic_gpu as plgpu

pytestmark = pytest.mark.kernel

INTERPRETED = plgpu.InterpretGPUParams()
"""Mosaic GPU's own interpreter, which models warpgroups, barriers and shared memory."""


def _accesses(call) -> str:
    """The typed module `call` lowers to for an A100, in program order, as its warpgroup barriers ('B',
    `nvvm.barrier`), shared-memory stores ('W') and shared-memory reads ('R', `ldmatrix` or a load)."""
    import jax.experimental.mosaic.gpu as mgpu
    from jax._src.lib.mlir import ir
    from jax._src.lib.mlir.dialects import llvm
    from jax.experimental.mosaic.gpu import utils as mgpu_utils
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls

    lowered = lowered_for(call, (jax.ShapeDtypeStruct((16, 64), jnp.float32),), "sm80")
    (kernel,) = [each for each in kernel_calls(lowered) if each.kind == "mosaic_gpu"]
    module = mgpu.deserialized(kernel.ir)
    found: list[str] = []

    def in_shared(value) -> bool:
        # A shared-memory ref, or an LLVM pointer into shared memory (`ldmatrix`'s).
        kind = value.type
        if isinstance(kind, ir.MemRefType):
            return mgpu_utils.is_smem_ref(kind)
        shared = mgpu_utils.WORKGROUP_NVPTX_ADDRESS_SPACE
        return isinstance(kind, llvm.PointerType) and kind.address_space == shared

    def visit(operation) -> ir.WalkResult:
        name = operation.name
        shared = any(in_shared(each) for each in operation.operands)
        if name == "nvvm.barrier":
            found.append("B")
        elif shared and name.endswith("store"):
            found.append("W")
        elif shared and (name.endswith("load") or name == "nvvm.ldmatrix"):
            found.append("R")
        return ir.WalkResult.ADVANCE

    with module.context:
        module.operation.walk(visit, ir.WalkOrder.PRE_ORDER)
    return "".join(found)


def _barriers(call) -> int:
    """The warpgroup barriers (`nvvm.barrier`) in the typed module `call` lowers to for an A100."""
    return _accesses(call).count("B")


