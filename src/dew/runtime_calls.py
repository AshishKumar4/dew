"""A GPU process's runtime-library calls (cuBLAS's, cuBLASLt's and cuDNN's), whose first run makes their
handles and workspaces outside XLA's pool (`runtime_started`, each probed by a program Dew compiles,
`runtime_probe`, its calls read off its module, `program_calls`), and the refusal of a cuBLAS that frees a
GPU's tensor memory twice (`refuse_unsafe_cublas`). Apart from `dew._devices`, which `import dew` runs:
these read Dew's kernels, its compile point and its telemetry, which the device facts a process starts from
never import."""

from __future__ import annotations

import contextlib
import functools
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from dew._builds import CUDA_BUILDS, LEAST_CUBLAS_BESIDE_TENSOR_MEMORY, PACKAGE_INDEX
from dew._devices import _lowering_target, cublas_version, nvidia_gpus

if TYPE_CHECKING:
    import jax
    import numpy as np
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

type Handed = Callable[[Sequence[Device]], Mapping[str, Callable[[], jax.stages.Compiled]]]
"""The probes a file of programs compiled ahead hands a process's GPUs, each loaded by its fingerprint on its
GPU (`hand_probes`)."""

_HANDED: list[Handed] = []
"""What files of programs compiled ahead hand this process of the runtime's probes (`hand_probes`)."""


def hand_probes(handed: Handed) -> None:
    """Take the probes `handed` names for a process's GPUs (each a loaded program, by its fingerprint on its
    GPU: `dew.nn.kernels.options.placed`) in place of compiling them (`runtime_started`): a file of programs
    compiled ahead hands the ones built with it (`dew.training.ahead.probes_handed`)."""
    _HANDED.append(handed)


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
    for computation in hlo.walk(module).computations:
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
    """Compile a library call on one GPU before admission. Force the requested product family
    through XLA. A floating-point triangular solve additionally covers ordinary cuBLAS on GPUs
    whose products always use Lt. The caller checks the actual family before dispatch. Its operands are
    the host's arrays put on the GPU, which compiles nothing (a broadcast made on the device compiled two
    programs a probe, in a run whose every program was compiled ahead), and its program one a run compiled
    ahead was handed where it was (`probes_compiled`; `dew.nn.kernels.options.taking`)."""
    import jax
    import numpy as np

    with _wide(element):
        operands = tuple(jax.device_put(np.ones(shape, dtype), device)
                         for shape, dtype in _operands(call, element))
        return _library_program(call, element, operands), operands


def probes_compiled(device: Device, calls: Mapping[str, Sequence[str]] | None = None) -> None:
    """Compile on `device` each probe `runtime_started` makes there for the library calls `calls` names with
    their operands' types (every one of `RUNTIME_CALLS` where None, as a process readies), each over its
    operands' shapes and run nowhere: what a build compiles ahead on a compile-only GPU of its target
    (`dew.nn.kernels.options.collecting`), so its run takes each probe's program in place of compiling it.
    Each call's types in `runtime_started`'s order, up to the first whose probe calls it alone."""
    import jax

    stated: Mapping[str, Sequence[str]] = dict.fromkeys(RUNTIME_CALLS, ()) if calls is None else calls
    placed = jax.sharding.SingleDeviceSharding(device)
    for call in sorted(set(stated) & set(RUNTIME_CALLS)):
        for element in _probe_types(call, stated[call]):
            with _wide(element):
                operands = tuple(jax.ShapeDtypeStruct(shape, dtype, sharding=placed)
                                 for shape, dtype in _operands(call, element))
                if set(program_calls(_library_program(call, element, operands))) == {call}:
                    break


def _probe_types(call: str, stated: Sequence[str]) -> list[str]:
    """The element types a probe of `call` tries, in order: the program's own types `stated` first, then
    the probes' (`PROBED_TYPES`), a convolution's one probe its first."""
    types = [each for each in dict.fromkeys((*stated, *PROBED_TYPES)) if each in _PROBE_DTYPES]
    return types if call != "__cudnn$conv" else types[:1]


def _operands(call: str, element: str) -> tuple[tuple[tuple[int, ...], np.dtype], ...]:
    """The shapes and dtypes of a probe's operands: a convolution's image and kernel, else two squares of
    `element`."""
    import jax.numpy as jnp

    if call == "__cudnn$conv":
        return ((1, 8, 32, 32), jnp.dtype("float32")), ((8, 8, 3, 3), jnp.dtype("float32"))
    return (((256, 256), jnp.dtype(_PROBE_DTYPES[element])),) * 2


def _wide(element: str) -> contextlib.AbstractContextManager:
    """Within the block, JAX's 64-bit types enabled where `element` is one, as its probe's operands are."""
    import jax
    import jax.numpy as jnp

    return (jax.enable_x64(new_val=True) if jnp.dtype(_PROBE_DTYPES[element]).itemsize == 8
            else contextlib.nullcontext())


def _library_program(call: str, element: str, operands: tuple) -> jax.stages.Compiled:
    """Lower the probe, its library call as the program states it, which Rime's rewriter in XLA
    (`options.RIME_REWRITER_PASS`) takes none of."""
    import jax.numpy as jnp

    from dew.nn.kernels.options import RIME_REWRITER_PASS, program, without_pass

    written = without_pass(None, RIME_REWRITER_PASS)

    if call == "__cudnn$conv":
        return program(_convolved, step=written).compiled(*operands)
    options = {**written, "xla_gpu_enable_triton_gemm": False,
               "xla_gpu_enable_cublaslt": call == "__cublas$lt$matmul"}
    if call == "__cublas$gemm" and element in ("f32", "f64"):
        return program(_solved, step=options).compiled(*operands)
    product = functools.partial(jnp.matmul, preferred_element_type=jnp.int32 if element == "s8" else None)
    return program(product, step=options).compiled(*operands)


def runtime_started(devices: Sequence[Device],
                    calls: Callable[[], Mapping[str, Sequence[str]]] | None = None,
                    probe: RuntimeProbe = runtime_probe) -> dict[int, frozenset[str]]:
    """Make each required library handle on the process's own GPUs before checking available memory.
    Probe the program's operand types first, then PROBED_TYPES. Run only a probe that actually
    calls the requested family and no other. Settle its charge even when its lowering is unsuitable.
    A sized pool rejects an unmade call before dispatch. Traces and probes never recurse."""
    import jax
    from jax._src import core as jax_core

    from dew.communicators import probed
    from dew.nn.kernels.options import taking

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
        # (`jax.set_mesh`, a scoring server's) holds devices a program placed on one GPU does not match. A
        # probe a file of programs compiled ahead handed (`hand_probes`) runs as that file built it.
        handed = {key: load for hands in _HANDED for key, load in hands(gpus).items()}
        with jax.set_mesh(None), taking(handed):
            for device in gpus:
                made = _MADE.setdefault(device.id, set())
                for call in sorted(wanted - made):
                    for element in _probe_types(call, stated[call]):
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
