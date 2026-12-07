"""A process makes the GPU runtime's handles before a program calling the libraries is admitted on what its
GPUs have free outside XLA's pool (`dew._devices.runtime_started`, at `dew.training.runtime.ready_process` and
at each program's admission, `dew.communicators.admit`; row 15870), so the program's first run takes no more
room there than loading it."""

import json
import subprocess
import sys

import pytest

# A fresh process readied first under a trace (an abstract initial state's, whose arrays are tracers), then
# programs calling cuBLASLt, cuBLAS and cuDNN compiled through Dew's compile point, each first run; the calls
# each compiled program makes, and the GPU's bytes free outside XLA's pool before and after their first runs.
FIRST_RUN = """
import json
import jax
import jax.numpy as jnp
from dew._devices import gpu_free_bytes
from dew.nn.kernels.options import program
from dew.training.runtime import ready_process

jax.eval_shape(lambda: (ready_process(), jnp.zeros(()))[1])
device = jax.local_devices()[0]
rows = jax.device_put(jnp.ones((384, 640), jnp.bfloat16), device)
wide = jax.device_put(jnp.ones((384, 640), jnp.float32), device)
image = jax.device_put(jnp.ones((2, 4, 24, 24), jnp.float32), device)
kernel = jax.device_put(jnp.ones((4, 4, 5, 5), jnp.float32), device)
compiled = [program(lambda rows: rows @ rows.T, step={"xla_gpu_enable_triton_gemm": False,
                                                      "xla_gpu_enable_cublaslt": True}).compiled(rows),
            program(lambda rows: rows.T @ rows, step={"xla_gpu_enable_triton_gemm": False,
                                                      "xla_gpu_enable_cublaslt": False}).compiled(rows),
            program(lambda wide: wide.T @ wide, step={"xla_gpu_enable_triton_gemm": False,
                                                      "xla_gpu_enable_cublaslt": False}).compiled(wide),
            program(lambda image, kernel: jax.lax.conv(image, kernel, (1, 1), "SAME")).compiled(
                image, kernel)]
calls = sorted({call for each in compiled for call in ("__cublas$gemm", "__cublas$lt$matmul", "__cudnn$conv")
                 if call in each.as_text()})
before = gpu_free_bytes(device.local_hardware_id)
jax.block_until_ready([compiled[0](rows), compiled[1](rows), compiled[2](wide), compiled[3](image, kernel)])
print(json.dumps({"calls": calls, "before": before, "after": gpu_free_bytes(device.local_hardware_id)}))
"""


@pytest.mark.gpu(reason="the runtime's handles are a GPU's")
def test_a_programs_first_library_call_takes_no_more_room_than_loading_it():
    """In a process readied under a trace, whose arrays are tracers and which makes no handle there, programs
    of bfloat16 products with cuBLASLt on and off, of a float32 one with it off and of a convolution,
    admitted as Dew compiles them, calling cuBLASLt and cuDNN (and cuBLAS, where the GPU's XLA lowers a
    product to it), first run in no more bytes outside XLA's pool than a program's load is charged before
    any first run measured one (`dew.communicators.PROGRAM_FLOOR`, four programs here): their admissions,
    each probing a call in its own program's types (`program_calls`), made the handles and their
    workspaces, which the reading of free memory before the runs then counts (row 15870: a step's first run
    made cuBLASLt's handle past the check that admitted it, and failed)."""
    from dew.communicators import PROGRAM_FLOOR

    ran = subprocess.run([sys.executable, "-c", FIRST_RUN], capture_output=True, text=True, check=True)
    read = json.loads(ran.stdout.strip().splitlines()[-1])
    assert {"__cublas$lt$matmul", "__cudnn$conv"} <= set(read["calls"]), read
    assert read["before"] - read["after"] <= 4 * PROGRAM_FLOOR, read


# A fresh process, its cuBLASLt probe one that calls no library: a program calling cuBLASLt admitted with it,
# with no sizing held and with one.
REFUSED = """
import json
import jax
import jax.numpy as jnp
from dew import communicators
from dew._devices import runtime_started
from dew.communicators import Needs, RuntimeUnmade, Sizing, admit
from dew.nn.kernels.options import program

device = jax.local_devices()[0]

def missing(call, device, element):
    square = jax.device_put(jnp.ones((256, 256), jnp.bfloat16), device)
    return program(jnp.negative).compiled(square), (square,)

unmade = runtime_started([device], lambda: {"__cublas$lt$matmul": ("bf16",)}, missing)
rows = jax.device_put(jnp.ones((256, 512), jnp.bfloat16), device)
called = jax.jit(lambda rows: rows @ rows.T).lower(rows).compile(
    {"xla_gpu_enable_triton_gemm": False, "xla_gpu_enable_cublaslt": True})


def admitted():
    try:
        admit(called, probe=missing)
        return None
    except RuntimeUnmade as refusal:
        return {str(gpu): sorted(calls) for gpu, calls in refusal.unmade.items()}


alone = admitted()
gpu = communicators.ordinal(device)
roomy = Needs(collective={}, exchanged={}, permuted={}, connections={}, runtime={gpu: 0}, seconds=1.0)
communicators.hold(Sizing(roomy, 0.95, 0.9, {gpu: 0}, {gpu: 1 << 40}))
print(json.dumps({"unmade": {str(gpu): sorted(calls) for gpu, calls in unmade.items()}, "alone": alone,
                  "refused": admitted(), "device": device.id}))
"""


@pytest.mark.gpu(reason="the runtime's handles are a GPU's")
def test_a_program_calling_a_library_its_runtime_could_not_make_ahead_is_refused():
    """A process whose probe for cuBLASLt lowers to no library call cannot make cuBLASLt's handle ahead: it
    says so (`runtime_started` returns the call unmade), and a program calling cuBLASLt is refused at an
    admission holding a sizing (`RuntimeUnmade`) rather than admitted on room it reads before its first run
    makes the handle, so a missed probe never fails open (row 15870); a process holding none, whose
    admission reads no room, admits it, so a run sized by nothing is never refused there."""
    ran = subprocess.run([sys.executable, "-c", REFUSED], capture_output=True, text=True, check=True)
    read = json.loads(ran.stdout.strip().splitlines()[-1])
    unmade = {str(read["device"]): ["__cublas$lt$matmul"]}
    assert (read["unmade"], read["alone"], read["refused"]) == (unmade, None, unmade), read


def test_a_programs_library_calls_are_read_with_the_types_they_read():
    """A program's library calls (`program_calls`), read off its module's instructions as XLA holds them: each
    target's handle (`runtime_call`: a cuBLASLt call's every variant, an FP8 product's among them, a cuDNN
    convolution's, a triangular solve's cuBLAS's), with the element types its calls read in the order they
    first appear (each call's first
    operand's), the types a probe of the call is tried in first: a float32 product's cuBLAS call is probed
    in float32, whatever product the GPU's XLA lowers a bfloat16 one to (a bfloat16 probe can leave
    cuBLAS's handle unmade where a float32 program calls it); a kernel's own call none."""
    from dew._devices import program_calls

    module = """HloModule calls

ENTRY main {
  x = f32[8,16]{1,0} parameter(0)
  w = f32[16,4]{1,0} parameter(1)
  y = bf16[8,16]{1,0} parameter(2)
  v = bf16[16,4]{1,0} parameter(3)
  e = f8e4m3fn[8,16]{1,0} parameter(4)
  u = f8e4m3fn[16,4]{1,0} parameter(5)
  a = (f32[8,4]{1,0}, s8[1024]{0}) custom-call(x, w), custom_call_target="__cublas$gemm"
  b = (bf16[8,4]{1,0}, s8[1024]{0}) custom-call(y, v), custom_call_target="__cublas$lt$matmul"
  c = (bf16[8,4]{1,0}, s8[1024]{0}) custom-call(e, u), custom_call_target="__cublas$lt$matmul$f8"
  d = (f32[8,4]{1,0}, u8[0]{0}) custom-call(x, w), custom_call_target="__cudnn$convForward"
  s = f64[16,16]{1,0} parameter(6)
  t = f64[16,16]{1,0} custom-call(s, s), custom_call_target="__cublas$triangularSolve"
  ROOT k = f32[8,16]{1,0} custom-call(x), custom_call_target="dew_kernel"
}
"""
    assert program_calls(module) == {"__cublas$gemm": ("f32", "f64"),
                                     "__cublas$lt$matmul": ("bf16", "f8e4m3fn"), "__cudnn$conv": ("f32",)}


# A fresh process holding a sizing: a program solving a triangular system, compiled as Dew compiles it,
# admitted on the runtime's own probes.
SOLVED = """
import json
import jax
import jax.numpy as jnp
from dew import communicators
from dew._devices import program_calls
from dew.communicators import Needs, RuntimeUnmade, Sizing
from dew.nn.kernels.options import program

device = jax.local_devices()[0]
gpu = communicators.ordinal(device)
roomy = Needs(collective={}, exchanged={}, permuted={}, connections={}, runtime={gpu: 0}, seconds=1.0)
communicators.hold(Sizing(roomy, 0.95, 0.9, {gpu: 0}, {gpu: 1 << 40}))
system = jax.device_put(jnp.tril(jnp.ones((384, 384), jnp.float32)) + 384 * jnp.eye(384), device)

def solve(system, right):
    return jax.lax.linalg.triangular_solve(system, right, left_side=True, lower=True)


# Dew's compile point admits the program it compiles.
try:
    program(solve).compiled(system, system)
    refused = None
except RuntimeUnmade as refusal:
    refused = {str(gpu): sorted(calls) for gpu, calls in refusal.unmade.items()}
# What the solve calls, read off the same program compiled past Dew's admission.
calls = program_calls(jax.jit(solve).lower(system, system).compile())
print(json.dumps({"calls": {call: list(types) for call, types in calls.items()}, "refused": refused}))
"""


@pytest.mark.gpu(reason="the runtime's handles are a GPU's")
def test_a_program_solving_a_triangular_system_is_admitted_on_its_runtimes_own_probes():
    """A process holding a sizing admits a program solving a triangular system (a DeltaFormer's or a PaTH
    attention's step, a float32 call of cuBLAS's family, `program_calls`), compiled at Dew's compile point,
    which admits it, on the runtime's own probes: cuBLAS's handle made by its probe's triangular solve where
    every product is cuBLASLt's (a GH200's, row 15870), never refused for a handle no product probe could
    make."""
    ran = subprocess.run([sys.executable, "-c", SOLVED], capture_output=True, text=True, check=True)
    read = json.loads(ran.stdout.strip().splitlines()[-1])
    assert (read["calls"].get("__cublas$gemm"), read["refused"]) == (["f32"], None), read

