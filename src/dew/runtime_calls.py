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
from collections.abc import Callable, Iterable, Mapping, Sequence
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
cuBLASLt's and cuDNN's (by its convolution's name, whichever cuDNN call makes it: `_probe`), each with its
workspace."""

_MADE: dict[int, set[str]] = {}
"""Each GPU's library calls, by its JAX id, whose handles this process made (`runtime_started`)."""

class _Making(threading.local):
    """Whether this thread is making handles (`runtime_started`): its probes' own admissions
    (`dew.communicators.admit`) ask it again, which then returns."""

    on: bool = False


_MAKING = _Making()

type Handed = Callable[["Device"], Mapping[str, Callable[[], "jax.stages.Compiled"]]]
"""The probes a file of programs compiled ahead holds, as one GPU takes them (`hand_probes`): each a load of a
program onto that GPU, by its fingerprint there (`dew.nn.kernels.options.placed`); none on a GPU of another
target, whose probes compile."""

_HANDED: list[Handed] = []
"""The runtime's probes the files of programs compiled ahead this process read handed it (`hand_probes`), held
until each of its GPUs holds every handle it readies (`_readied`), then let go."""

_CALLED: set[frozenset[str]] = set()
"""The library calls the programs of the files compiled ahead this process read call (`hand_probes`)."""


def hand_probes(handed: Handed, calls: Iterable[str] | None) -> None:
    """Take the probes `handed` loads onto each of this process's GPUs in place of compiling them
    (`runtime_started`) until every handle it readies is made, and ready those `calls` names, the library
    calls the file's programs make (every one where None, a file saved before it said them): a file of
    programs compiled ahead hands the ones built with it as it is read (`dew.training.ahead.probes_handed`),
    opening no backend, so a run reads its file before its process readies (`dew.config.RunConfig.run`, row
    20332)."""
    _HANDED.append(handed)
    _CALLED.add(frozenset(RUNTIME_CALLS if calls is None else calls))


def _readied() -> frozenset[str]:
    """The handles a process makes on each of its GPUs as it readies (`runtime_started` asked for no call in
    particular): those the programs of the files compiled ahead it was handed call (`hand_probes`), where it
    was handed any, so it makes none they never call (a decoder's, cuDNN's: row 20333); else every library
    call's. Any other a program calls is made as it is admitted (`dew.communicators.admit`)."""
    return frozenset().union(*_CALLED) if _CALLED else frozenset(RUNTIME_CALLS)


def _let_go() -> None:
    """Let the probes handed this process go (`_HANDED`) once each of its GPUs holds every handle it readies,
    whichever backend is its default: nothing asks for one again, and a file read past it hands none to
    keep."""
    from jax.extend.backend import backends

    if not _HANDED:
        return
    gpus = [device for backend in backends().values() for device in backend.local_devices()
            if device.platform == "gpu"]
    if all(_readied() <= _MADE.get(device.id, set()) for device in gpus):
        _HANDED.clear()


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


def _attended(query, key, value):
    """`query` attending `key` and `value` through cuDNN's fused attention, a cuDNN call on a GPU whose plan
    its compile serializes (`_probe`)."""
    import jax

    return jax.nn.dot_product_attention(query, key, value, implementation="cudnn")


def _solved(left, right):
    """`right` solved against `left`'s lower triangle, cuBLAS's own call alone (`runtime_probe`): a product
    beside it may call cuBLASLt's, whose handle the probe was not asked to make (row 15997)."""
    import jax

    return jax.lax.linalg.triangular_solve(left, right, left_side=True, lower=True)


def runtime_probe(call: str, device: Device, element: str
                  ) -> tuple[jax.stages.Compiled, tuple[jax.Array, ...]]:
    """Compile a library call on one GPU before admission (`_probe`). The caller checks the actual family
    before dispatch. Its operands are the host's arrays put on the GPU, which compiles nothing (a broadcast
    made on the device compiled two programs a probe, in a run whose every program was compiled ahead), and
    its program one a run compiled ahead was handed where it was (`probes_compiled`;
    `dew.nn.kernels.options.taking`)."""
    import jax
    import numpy as np

    function, shapes, options = _probe(call, element, device)
    with _wide(element):
        operands = tuple(jax.device_put(np.ones(shape, dtype), device) for shape, dtype in shapes)
        return _library_program(function, options, operands), operands


def probes_compiled(device: Device, calls: Mapping[str, Sequence[str]]) -> None:
    """Compile on `device` each probe `runtime_started` makes there for the library calls `calls` names with
    their operands' types (`program_calls`), each over its operands' shapes and run nowhere: what a build
    compiles ahead on a compile-only GPU of its target (`dew.nn.kernels.options.collecting`), so its run
    takes each probe's program in place of compiling it. Each call's types in `runtime_started`'s order, up
    to the first whose probe calls it alone."""
    import jax

    placed = jax.sharding.SingleDeviceSharding(device)
    for call in sorted(set(calls) & set(RUNTIME_CALLS)):
        for element in _probe_types(call, calls[call], device):
            function, shapes, options = _probe(call, element, device)
            with _wide(element):
                operands = tuple(jax.ShapeDtypeStruct(shape, dtype, sharding=placed)
                                 for shape, dtype in shapes)
                if set(program_calls(_library_program(function, options, operands))) == {call}:
                    break


def _probe_types(call: str, stated: Sequence[str], device: Device) -> list[str]:
    """The element types a probe of `call` on `device` tries, in order: the program's own types `stated`
    first, then the probes' (`PROBED_TYPES`); cuDNN's one probe in its own (`_probe`)."""
    if call == "__cudnn$conv":
        return ["bf16" if _attends(device) else "f32"]
    return [each for each in dict.fromkeys((*stated, *PROBED_TYPES)) if each in _PROBE_DTYPES]


CUDNN_DEVICELESS_LEAST = (9, 8)
"""The least cuDNN, by major and minor version, XLA plans a cuDNN call with where no device is
(`compiling.CUDNN_DEVICELESS`): an older one refuses each such plan ("Deviceless cuDNN compilation requires
cuDNN >= 9.8")."""


def _attends(device: Device) -> bool:
    """Whether a probe on `device` takes cuDNN's fused attention: a CUDA GPU of the compute capability it
    needs (`dew.nn.attention_kernels.CUDNN_ATTENTION_LEAST`), in a process whose CUDA plugin loads a cuDNN,
    which its trace reads (`dew._cache.cuda_libraries`), one that plans it with no device where `device` is a
    compile-only GPU (`CUDNN_DEVICELESS_LEAST`). Elsewhere a convolution probes, which a compile with no
    device leaves to run time, so a build keeps none of it (`compiling.left_at_run`)."""
    from dew import _cache
    from dew._devices import deviceless
    from dew.nn.attention_kernels import CUDNN_ATTENTION_LEAST

    _, capability = _lowering_target(device)
    cudnn = dict(_cache.cuda_libraries()).get("cudnn")
    return (capability is not None and tuple(map(int, capability.split("."))) >= CUDNN_ATTENTION_LEAST
            and cudnn is not None and divmod(cudnn, 100) >= (CUDNN_DEVICELESS_LEAST if deviceless(device)
                                                              else (0, 0)))


def _probe(call: str, element: str, device: Device
           ) -> tuple[Callable, tuple[tuple[tuple[int, ...], np.dtype], ...], dict]:
    """A probe of `call` on `device` over operands of `element` (XLA's name of a type): the function it
    compiles, its operands' shapes and dtypes and its options, its library call as the program states it,
    which Rime's rewriter in XLA (`options.RIME_REWRITER_PASS`) takes none of. cuDNN's handle is made by a
    fused attention where `device` takes one (`_attends`), whose compile builds and serializes its plan,
    one without its GPU among them (`compiling.CUDNN_DEVICELESS`); elsewhere by a convolution, whose
    algorithm a compile without its GPU leaves to run time (`compiling.left_at_run`, row 20333). A product
    forced through XLA to the family asked; a floating-point triangular solve cuBLAS's own call alone, a
    product beside it calling cuBLASLt's, whose handle the probe was not asked to make (row 15997)."""
    import jax.numpy as jnp

    from dew.nn.kernels.options import RIME_REWRITER_PASS, without_pass

    written = without_pass(None, RIME_REWRITER_PASS)
    if call == "__cudnn$conv":
        if _attends(device):
            return _attended, (((1, 16, 1, 64), jnp.dtype(jnp.bfloat16)),) * 3, written
        image, kernel = ((1, 8, 32, 32), jnp.dtype("float32")), ((8, 8, 3, 3), jnp.dtype("float32"))
        return _convolved, (image, kernel), written
    options = {**written, "xla_gpu_enable_triton_gemm": False,
               "xla_gpu_enable_cublaslt": call == "__cublas$lt$matmul"}
    squares = (((256, 256), jnp.dtype(_PROBE_DTYPES[element])),) * 2
    if call == "__cublas$gemm" and element in ("f32", "f64"):
        return _solved, squares, options
    product = functools.partial(jnp.matmul, preferred_element_type=jnp.int32 if element == "s8" else None)
    return product, squares, options


def _wide(element: str) -> contextlib.AbstractContextManager:
    """Within the block, JAX's 64-bit types enabled where `element` is one, as its probe's operands are."""
    import jax
    import jax.numpy as jnp

    return (jax.enable_x64(new_val=True) if jnp.dtype(_PROBE_DTYPES[element]).itemsize == 8
            else contextlib.nullcontext())


def _library_program(function: Callable, options: dict, operands: tuple) -> jax.stages.Compiled:
    """`function` compiled over `operands` under `options` at Dew's compile point (`_probe`)."""
    from dew.nn.kernels.options import program

    return program(function, step=options).compiled(*operands)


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
        _let_go()
        return {}
    stated: Mapping[str, Sequence[str]] = dict.fromkeys(_readied(), ()) if calls is None else calls()
    wanted = set(stated) & set(RUNTIME_CALLS)
    if not (gpus := [device for device in gpus if not wanted <= _MADE.get(device.id, set())]):
        _let_go()
        return {}
    unmade: dict[int, frozenset[str]] = {}
    _MAKING.on = True
    try:
        # Each probe is one GPU's program, never its caller's: a caller compiling under a mesh of its own
        # (`jax.set_mesh`, a scoring server's) holds devices a program placed on one GPU does not match. A
        # probe a file of programs compiled ahead handed for this GPU (`hand_probes`) runs as it was built.
        with jax.set_mesh(None):
            for device in gpus:
                made = _MADE.setdefault(device.id, set())
                with taking({key: load for each in tuple(_HANDED) for key, load in each(device).items()}):
                    for call in sorted(wanted - made):
                        for element in _probe_types(call, stated[call], device):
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
    _let_go()
    return unmade
