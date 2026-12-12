"""A GPU process's runtime-library calls (cuBLAS's, cuBLASLt's and cuDNN's), whose first run makes their
handles and workspaces outside XLA's pool (`runtime_started`, each probed by a program Dew compiles,
`runtime_probe`, its calls read off its module, `program_calls`), and the refusal of a cuBLAS that frees a
GPU's tensor memory twice (`refuse_unsafe_cublas`). Apart from `dew._devices`, which `import dew` runs:
these read Dew's kernels, its compile point and its telemetry, which the device facts a process starts from
never import."""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from dew._builds import CUDA_BUILDS, LEAST_CUBLAS_BESIDE_TENSOR_MEMORY, PACKAGE_INDEX
from dew._devices import _lowering_target, cublas_version, nvidia_gpus

if TYPE_CHECKING:
    import jax
    from jaxlib._jax import Device


def unsafe_cublas(devices: Sequence, selected: Callable[[], int | None], driver: str | None) -> str | None:
    """Why a process may not run its GPUs (`devices`, JAX's) under the cuBLAS it selected (`selected()`, its
    version: `cublas_version`), with what runs there; None where it may: any whose architecture holds tensor
    memory (`tmem_columns` of the family its compute capability names, `dew.nn.kernels.targets.architecture`,
    as its own target's is) is refused under a cuBLAS below 13.2
    (`dew._builds.LEAST_CUBLAS_BESIDE_TENSOR_MEMORY`). cuBLAS is asked only where a GPU holds tensor memory:
    a process of none never loads it here (an emulated device whose cuBLAS cannot start runs on)."""
    from dew.nn.kernels import targets

    def tensor_memory(device) -> bool:
        _, capability = _lowering_target(device)
        found = None if capability is None else targets.architecture("sm" + capability.replace(".", ""))
        return found is not None and bool(found.tmem_columns)

    holding = sorted({device.device_kind for device in devices
                      if device.platform == "gpu" and tensor_memory(device)})
    if not holding:
        return None
    major, minor = LEAST_CUBLAS_BESIDE_TENSOR_MEMORY
    cublas = selected()
    if cublas is None or cublas >= major * 10000 + minor * 100:
        return None
    driver_least = next(least for name, least, _, _ in CUDA_BUILDS if name == "cuda13")
    install = f'uv pip install --extra-index-url {PACKAGE_INDEX} "dewml[cuda13]"'
    found = f" (this one is {driver})" if driver else ""
    loaded = f"{cublas // 10000}.{cublas // 100 % 100}.{cublas % 100}"
    return (f"{', '.join(holding)} holds tensor memory, and this process selected cuBLAS {loaded}: below "
            f"{major}.{minor}, cuBLAS kernels free their tensor memory twice, which corrupts or hangs a "
            "kernel running beside one, as Dew's kernels on it do. Run JAX's cuda13 build, which needs an "
            f"NVIDIA driver of {driver_least} or newer{found}: {install}.")


class UnsafeCublas(RuntimeError):
    """A GPU holding tensor memory under a cuBLAS that frees it twice (`refuse_unsafe_cublas`)."""


def refuse_unsafe_cublas() -> None:
    """Stop a process whose JAX opened a GPU holding tensor memory under a cuBLAS below 13.2
    (`unsafe_cublas`), where a cuBLAS kernel can corrupt or strand the tensor memory of a kernel beside it.
    It reads the devices JAX opened, as `refuse_cpu_only_jax` does, and asks with it."""
    import jax

    devices = jax.devices()
    if not any(device.platform == "gpu" for device in devices):
        return
    listed = nvidia_gpus()
    refusal = unsafe_cublas(devices, cublas_version, listed[0] if listed else None)
    if refusal:
        raise UnsafeCublas(refusal)


RUNTIME_CALLS = ("__cublas$gemm", "__cublas$lt$matmul", "__cudnn$conv")
"""The library calls whose first run on a GPU makes the runtime's handles there (`runtime_started`): cuBLAS's,
cuBLASLt's and cuDNN's, each with its workspace."""

_MADE: dict[int, set[str]] = {}
"""Each GPU's library calls, by its JAX id, whose handles this process made (`runtime_started`)."""

class _Making(threading.local):
    """Whether this thread is making handles (`runtime_started`): its probes' own admissions
    (`dew.communicators.admit`) ask it again, which then returns."""

    on: bool = False


_MAKING = _Making()


RuntimeProbe = Callable[[str, "Device", str], tuple["jax.stages.Compiled", tuple["jax.Array", ...]]]
"""A program on a device that calls a library call (`RUNTIME_CALLS`) over operands of an element type (XLA's
name of it, `f32`), compiled, and its operands (`runtime_probe`)."""

PROBED_TYPES = ("bf16", "f32")
"""The element types a library call's probe tries where no program states its own (`runtime_started`): a
product XLA lowers to cuBLASLt's call in one and to cuBLAS's in another on some GPUs (a GH200's bfloat16
product is cuBLASLt's with it off)."""

_PROBE_DTYPES = {"bf16": "bfloat16", "f16": "float16", "f32": "float32", "f64": "float64", "s8": "int8"}
"""Each element type a probe takes, XLA's name of it to NumPy's (`runtime_probe`)."""

def runtime_call(target: str) -> str | None:
    """The library call (`RUNTIME_CALLS`) whose handle a custom call's `target` runs on: cuBLASLt's for each
    of its variants (an FP8 or MX product's, a grouped one's), cuBLAS's for each other cuBLAS call (a
    triangular solve's), cuDNN's for each cuDNN call (a convolution's every direction, a fused attention's,
    a norm's); None for any other target."""
    if target.startswith("__cublas$lt$"):
        return "__cublas$lt$matmul"
    if target.startswith("__cublas$"):
        return "__cublas$gemm"
    return "__cudnn$conv" if target.startswith("__cudnn$") else None


def program_calls(program: jax.stages.Compiled | str) -> dict[str, tuple[str, ...]]:
    """Each library call (`RUNTIME_CALLS`, by `runtime_call`) a compiled program (or a module's HLO text)
    makes, with the element types its calls read (each call's first operand's, as XLA's schema states it,
    by its HLO name), in the order they first appear: the types a probe of that call is tried in first
    (`runtime_started`). Read off the module's instructions as XLA holds them (`dew.telemetry.hlo`), every
    variant of a call's target and whatever its printed text omits."""
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import hlo_module

    module = hlo_module(program)
    if module is None:
        return {}
    names = hlo.pool().FindEnumTypeByName("xla.PrimitiveType").values_by_number
    found: dict[str, list[str]] = {}
    # An `xla.HloModuleProto`, a message class `hlo.pool` makes, which no static type names.
    proto: Any = hlo.module_proto(module)
    for computation in proto.computations:
        # Each instruction's result type by its id, within its computation, whatever order it is listed in.
        typed = {instruction.id: instruction.shape.element_type for instruction in computation.instructions}
        for instruction in computation.instructions:
            call = (runtime_call(instruction.custom_call_target) if instruction.opcode == "custom-call"
                    else None)
            if call is None:
                continue
            types = found.setdefault(call, [])
            element = typed.get(instruction.operand_ids[0]) if instruction.operand_ids else None
            name = names[element].name.lower() if element else ""
            if name and name not in types:
                types.append(name)
    return {call: tuple(types) for call, types in found.items()}


def _convolved(image, kernel):
    """`image` convolved by `kernel`, a cuDNN call on a GPU (`runtime_started`)."""
    import jax

    return jax.lax.conv(image, kernel, (1, 1), "SAME")


def _solved(left, right):
    """`right` solved against `left`'s lower triangle, cuBLAS's own call alone (`runtime_probe`): a product
    beside it may call cuBLASLt's, whose handle the probe was not asked to make (row 15997)."""
    import jax

    return jax.lax.linalg.triangular_solve(left, right, left_side=True, lower=True)


def runtime_probe(call: str, device: Device, element: str
                  ) -> tuple[jax.stages.Compiled, tuple[jax.Array, ...]]:
    """A program on `device` that calls `call` (`RUNTIME_CALLS`) over operands of `element` (XLA's name of
    their type, `PROBED_TYPES` or a program's own, `program_calls`), compiled through Dew's compile point,
    and the operands it runs on: a matrix product, XLA's Triton GEMMs off so it calls the library, cuBLASLt
    on for its own call and off for cuBLAS's (an int8 one summed in int32), cuBLAS's a triangular solve
    alone for a float type (cuBLAS's own call wherever a product is cuBLASLt's: a GH200's every product is,
    with it off, row 15870, where a step solving a triangular system calls cuBLAS); or a convolution. Which
    call XLA lowers each to is its own choice of the type and the GPU: a probe that calls none of `call`'s
    family (`runtime_call`), or another family beside it, is never run (`runtime_started`), as it would make
    none of its handle, or another's."""
    import contextlib

    import jax
    import jax.numpy as jnp

    from dew.nn.kernels.options import program

    if call == "__cudnn$conv":
        operands = (jax.device_put(jnp.ones((1, 8, 32, 32), jnp.float32), device),
                    jax.device_put(jnp.ones((8, 8, 3, 3), jnp.float32), device))
        return program(_convolved).compiled(*operands), operands
    dtype = jnp.dtype(_PROBE_DTYPES[element])
    options = {"xla_gpu_enable_triton_gemm": False,
               "xla_gpu_enable_cublaslt": call == "__cublas$lt$matmul"}
    summed = jnp.int32 if jnp.issubdtype(dtype, jnp.integer) else None
    # A wide type's product made in x64, which a program reading one runs under.
    with jax.enable_x64(new_val=True) if dtype.itemsize == 8 else contextlib.nullcontext():
        square = jax.device_put(jnp.ones((256, 256), dtype), device)
        product = functools.partial(jnp.matmul, preferred_element_type=summed)
        if call != "__cublas$gemm" or element not in ("f32", "f64"):
            return program(product, step=options).compiled(square, square), (square, square)
        return program(_solved, step=options).compiled(square, square), (square, square)


def runtime_started(devices: Sequence[Device],
                    calls: Callable[[], Mapping[str, Sequence[str]]] | None = None,
                    probe: RuntimeProbe = runtime_probe) -> dict[int, frozenset[str]]:
    """Make the GPU runtime's handles on each of `devices` that is a GPU of this process, for every library
    call (`RUNTIME_CALLS`) or those `calls()` names (a program's own, read only where one is not yet made,
    each with the element types its calls read, `program_calls`): cuBLAS's, cuBLASLt's and cuDNN's, each by a
    program of its own that calls it run once (`probe`), tried in the program's own types and then in
    `PROBED_TYPES` until one calls it alone, read before it runs, so no probe lowered to another call, to none
    or to one beside it runs (a cuBLASLt handle made where only cuBLAS's was asked, row 15997). The handles
    take their bytes outside XLA's pool from then on, so every later reading of a GPU's free memory
    (`gpu_free_bytes`) counts them.
    Each probe is settled as it completes, or as one never run (`dew.communicators.probed`): its admission
    charges no later one, the next probe's included, and the handle its run made is never measured as
    what loading it took. XLA makes the handles as a GPU's first program calling each runs: a step's
    first run, past the check that admitted it on what was free before them (`dew.communicators.admit`; row
    15870: a first run with too little free outside the pool refused cuBLASLt's). `ready_process` makes every
    one; each program's admission, the ones it calls (a process readied under a trace, an abstract initial
    state's, makes none: its arrays are tracers there). A call no probe of any type lowered to is made by
    none: each GPU's calls it asked and could not make are returned (empty where all were), which an
    admission holding a sizing refuses a program calling one for (`dew.communicators.admit`), and asked
    again at the next."""
    import jax
    from jax._src import core as jax_core

    from dew.communicators import probed

    if _MAKING.on or not jax_core.trace_state_clean():
        return {}
    gpus = [device for device in devices if device.platform == "gpu"
            and device.process_index == jax.process_index()
            and not set(RUNTIME_CALLS) <= _MADE.get(device.id, set())]
    if not gpus:
        return {}
    stated: Mapping[str, Sequence[str]] = dict.fromkeys(RUNTIME_CALLS, ()) if calls is None else calls()
    wanted = set(stated) & set(RUNTIME_CALLS)
    unmade: dict[int, frozenset[str]] = {}
    _MAKING.on = True
    try:
        # Each probe is one GPU's program, never its caller's: a caller compiling under a mesh of its own
        # (`jax.set_mesh`, a scoring server's) holds devices a program placed on one GPU does not match.
        with jax.set_mesh(None):
            for device in gpus:
                made = _MADE.setdefault(device.id, set())
                for call in sorted(wanted - made):
                    # The program's own types first, then the probes' (a convolution's one probe its own).
                    types = [each for each in dict.fromkeys((*stated[call], *PROBED_TYPES))
                             if each in _PROBE_DTYPES]
                    for element in types if call != "__cudnn$conv" else types[:1]:
                        compiled, operands = probe(call, device, element)
                        calling = set(program_calls(compiled)) == {call}
                        if calling:
                            jax.block_until_ready(compiled(*operands))
                        probed(compiled)
                        if calling:
                            made.add(call)
                            break
                if missing := frozenset(wanted - made):
                    unmade[device.id] = missing
    finally:
        _MAKING.on = False
    return unmade
