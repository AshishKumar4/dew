"""Before admission, a probe must exercise only the native library it was asked to initialize."""

import itertools
import json
import subprocess
import sys
from types import SimpleNamespace

import jax
import pytest

# A fresh process readied first under a trace (an abstract initial state's, whose arrays are tracers), then
# programs calling cuBLASLt, cuBLAS and cuDNN compiled through Dew's compile point, each first run; the calls
# each compiled program makes, and the GPU's bytes free outside XLA's pool before and after their first runs.
FIRST_RUN = """
import json
import jax
import jax.numpy as jnp
from dew._devices import gpu_free_bytes
from dew.nn.kernels.options import DISABLED_PASSES, RIME_REWRITER_PASS, program
from dew.training.runtime import ready_process

jax.eval_shape(lambda: (ready_process(), jnp.zeros(()))[1])
device = jax.local_devices()[0]
rows = jax.device_put(jnp.ones((384, 640), jnp.bfloat16), device)
wide = jax.device_put(jnp.ones((384, 640), jnp.float32), device)
image = jax.device_put(jnp.ones((2, 4, 24, 24), jnp.float32), device)
kernel = jax.device_put(jnp.ones((4, 4, 5, 5), jnp.float32), device)
from dew import communicators
from dew.communicators import Needs, Sizing
gpu = communicators.ordinal(device)
roomy = Needs(collective={}, exchanged={}, permuted={}, connections={}, runtime={gpu: 0}, seconds=1.0)
communicators.hold(Sizing(roomy, 0.95, 0.9, {gpu: 0}, {gpu: 1 << 40}))
from dew.nn.kernels.options import DISABLED_PASSES, RIME_REWRITER_PASS
def build(fn, *args, lt=True):
    return jax.jit(fn).lower(*args).compile(
        {"xla_gpu_enable_triton_gemm": False, "xla_gpu_enable_cublaslt": lt,
         DISABLED_PASSES: RIME_REWRITER_PASS})

compiled = [build(lambda rows: rows @ rows.T, rows),
            build(lambda rows: rows.T @ rows, rows, lt=False),
            build(lambda wide: wide.T @ wide, wide, lt=False),
            program(lambda x, w: jax.lax.conv(x, w, (1, 1), "SAME")).compiled(image, kernel)]
for executable in compiled:
    communicators.admit(executable)
from dew.runtime_calls import program_calls
calls = sorted({name for executable in compiled for name in program_calls(executable)})
before = gpu_free_bytes(device.local_hardware_id)
jax.block_until_ready([compiled[0](rows), compiled[1](rows), compiled[2](wide), compiled[3](image, kernel)])
print(json.dumps({"calls": calls, "before": before, "after": gpu_free_bytes(device.local_hardware_id)}))
"""


@pytest.mark.gpu(reason="the runtime's handles are a GPU's")
def test_a_programs_first_library_call_takes_no_more_room_than_loading_it():
    """On a sized runtime, probe all actual library families before reading free bytes.
    The first dispatch of the real programs should then need only their charged load."""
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
from dew.runtime_calls import runtime_started
from dew.communicators import Needs, RuntimeUnmade, Sizing, admit
from dew.nn.kernels.options import DISABLED_PASSES, RIME_REWRITER_PASS, program

device = jax.local_devices()[0]

def missing(call, device, element):
    square = jax.device_put(jnp.ones((256, 256), jnp.bfloat16), device)
    return program(jnp.negative).compiled(square), (square,)

unmade = runtime_started([device], lambda: {"__cublas$lt$matmul": ("bf16",)}, missing)
rows = jax.device_put(jnp.ones((256, 512), jnp.bfloat16), device)
called = jax.jit(lambda rows: rows @ rows.T).lower(rows).compile(
    {"xla_gpu_enable_triton_gemm": False, "xla_gpu_enable_cublaslt": True,
     DISABLED_PASSES: RIME_REWRITER_PASS})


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
    """Never rely on an unverified probe when admitting against a measured budget."""
    ran = subprocess.run([sys.executable, "-c", REFUSED], capture_output=True, text=True, check=True)
    read = json.loads(ran.stdout.strip().splitlines()[-1])
    unmade = {str(read["device"]): ["__cublas$lt$matmul"]}
    assert (read["unmade"], read["alone"], read["refused"]) == (unmade, None, unmade), read


def test_a_programs_library_calls_are_read_with_the_types_they_read():
    """Read the actual library targets and operand types, including variant spellings."""
    from dew.nn.kernels import generation
    from dew.runtime_calls import _library_program, _probe, libraries, program_calls

    module = """HloModule calls

convolve {
  lhs = f32[8,16]{1,0} parameter(0)
  rhs = f32[16,4]{1,0} parameter(1)
  ROOT conv = (f32[8,4]{1,0}, u8[0]{0}) custom-call(lhs, rhs), custom_call_target="__cudnn$convForward",
    backend_config={"cudnn_conv_backend_config":{"algorithm":{"algo_id":"-1"}}}
}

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
  d = (f32[8,4]{1,0}, u8[0]{0}) call(x, w), to_apply=convolve
  s = f64[16,16]{1,0} parameter(6)
  t = f64[16,16]{1,0} custom-call(s, s), custom_call_target="__cublas$triangularSolve"
  ROOT k = f32[8,16]{1,0} custom-call(x), custom_call_target="dew_kernel"
}
"""
    uses = libraries(module)
    assert uses.calls == {"__cublas$gemm": ("f32", "f64"),
                          "__cublas$lt$matmul": ("bf16", "f8e4m3fn"), "__cudnn$conv": ("f32",)}
    assert uses.at_run
    picked = libraries(module.replace('"algo_id":"-1"', '"algo_id":"4"'))
    assert not picked.at_run and picked.calls == uses.calls

    mesh = jax.sharding.Mesh(generation.compile_only_gpus("sm103"), ("data",))
    square = jax.ShapeDtypeStruct((256, 256), jax.numpy.bfloat16,
                                 sharding=jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))
    with generation.assumed("sm103"), jax.set_mesh(mesh):
        function, _, options = _probe("__cublas$lt$matmul", "bf16", mesh.devices.flat[0])
        probe = _library_program(function, options, (square, square))
        assert program_calls(probe) == {"__cublas$lt$matmul": ("bf16",)}


def test_a_subbyte_shard_boundary_needs_no_library_probe():
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew import jit
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.runtime_calls import program_calls

    mesh = jax.sharding.Mesh(compile_only_gpus("sm90", 2), ("data",))
    with jax.set_mesh(mesh):
        unpack = jax.shard_map(lambda x: x.astype(jax.numpy.bfloat16), mesh=mesh,
                               in_specs=P("data"), out_specs=P("data"))
        encoded = jax.ShapeDtypeStruct((128, 128), jax.numpy.uint2, sharding=NamedSharding(mesh, P("data")))
        hlo = jit(unpack).lower(encoded).compiler_ir(dialect="hlo")
        assert program_calls(hlo.as_hlo_text()) == {}


def test_advance_compilation_shares_the_library_probe_across_programs():
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.options import owned_program
    from dew.runtime_calls import Libraries, _probe
    from dew.telemetry.compiles import Compiles
    from dew.training.ahead import compile_programs, probes_built

    square = jax.ShapeDtypeStruct((256, 256), jax.numpy.bfloat16)
    products = {"plain": (lambda a, b: a @ b, (square, square)),
                "transposed": (lambda a, b: a.T @ b, (square, square))}
    family = "__cublas$lt$matmul"
    _, _, settings = _probe(family, "bf16", jax.devices()[0])

    def compile_product(fn, **kwargs):
        return owned_program(fn, step=settings, **kwargs)

    with Compiles(None) as work:
        ahead = compile_programs(products, "sm103", compiled=compile_product)
    assert ahead.calls == (family,) and ahead.probes and len(ahead.probes) == 1
    assert work.count == len(products) + len(ahead.probes), work.programs

    # A multi-GPU step needs each probe on its own device. Two users on that device share it.
    devices = compile_only_gpus("sm103", 2)
    uses = Libraries({family: ("bf16",)}, at_run=False)
    with Compiles(None) as builds:
        probes, _ = probes_built(devices, [uses, uses])
    assert probes and {probe.device_ids for probe in probes.values()} == {(d.id,) for d in devices}
    assert builds.count == len(devices), builds.programs


_ORDINALS = itertools.count(1 << 20)
"""GPU ordinals, and device ids, no device of the process has: one a call of `_probed`, so neither the
process's admission ledger nor its record of the handles made holds anything of another's there."""


def _probed(lowered: dict[str, tuple[str, ...]], call: str = "__cublas$lt$matmul",
            ) -> tuple[dict, list[str], list[int], int]:
    """Record which probes executed outside the caller's mesh, and what each left charged."""
    from dew import communicators
    from dew.communicators import Collectives, Loaded, Needs
    from dew.runtime_calls import runtime_started

    resident, gpu = communicators._RESIDENT, next(_ORDINALS)
    roomy = Needs(collective={}, exchanged={}, permuted={}, connections={}, runtime={gpu: 0}, seconds=1.0)
    runs: list[str] = []
    charged: list[int] = []
    # Each probe held for the test, so no admitted one's identity is another's.
    held = []

    class Probe(str):
        """A probe's program as its module's text, which `program_calls` reads, its runs recorded."""

        element: str

        def runtime_executable(self):
            return SimpleNamespace(local_devices=lambda: [device], fingerprint=None)

        def __call__(self, *operands):
            runs.append(self.element)
            return operands

    def probe(call: str, device, element: str):
        assert jax.sharding.get_abstract_mesh().empty, "a probe compiles one GPU's program, outside any mesh"
        shape = f"({element}[8,4]{{1,0}}, s8[1024]{{0}})"
        calls = "".join(f'  c{index} = {shape} custom-call(x, w), custom_call_target="{target}"\n'
                        for index, target in enumerate(lowered[element]))
        root = (f"ROOT p = ({', '.join([shape] * len(lowered[element]))}) "
                f"tuple({', '.join(f'c{index}' for index in range(len(lowered[element])))})"
                if lowered[element] else f"ROOT p = {element}[8,16]{{1,0}} negate(x)")
        program = Probe(f"HloModule probe\n\nENTRY main {{\n  x = {element}[8,16]{{1,0}} parameter(0)\n"
                        f"  w = {element}[16,4]{{1,0}} parameter(1)\n{calls}  {root}\n}}\n")
        program.element = element
        held.append(program)
        charged.append(resident.ahead((gpu,), None)[1][gpu])
        resident.admit(Collectives(), roomy, {gpu: 1 << 40}, lambda _: 1 << 40, Loaded((gpu,), id(program)))
        return program, ()

    device = SimpleNamespace(platform="gpu", process_index=jax.process_index(), id=gpu)
    with jax.set_mesh(mesh := jax.make_mesh((1,), ("data",))):
        unmade = runtime_started([device], lambda: {call: ()}, probe)
        if unmade:
            # The same call must be refused when admission is deferred to a pool's agreement.
            program = Probe(f"""HloModule caller

ENTRY main {{
  x = bf16[8,4]{{1,0}} parameter(0)
  ROOT out = bf16[8,4]{{1,0}} custom-call(x), custom_call_target="{call}"
}}
""")
            sized = communicators.Sizing(roomy, 0.95, 0.9, {gpu: 0}, {gpu: 1 << 40})
            with pytest.raises(communicators.RuntimeUnmade) as refused:
                communicators._admit(program, sized, mesh, lambda _: 1 << 40, probe)
            assert refused.value.unmade == unmade
    after = resident.ahead((gpu,), None)[1][gpu]
    # Released, as a real probe's executable is once it goes (`Resident.watch`): the ledger forgets them.
    resident.released.extend(id(program) for program in held)
    return unmade, runs, charged, after


@pytest.mark.parametrize("call, lowered", [
    ("__cublas$lt$matmul", {"bf16": ("__cublas$gemm",), "f32": ("__cublas$lt$matmul",)}),
    ("__cublas$gemm", {"bf16": ("__cublas$gemm", "__cublas$lt$matmul"), "f32": ("__cublas$gemm",)}),
    ("__cublas$lt$matmul", {"bf16": (), "f32": ("__cublas$lt$matmul",)}),
    ("__cublas$lt$matmul", {"bf16": (), "f32": ("__cublas$gemm",)})],
    ids=["another", "beside", "none", "unavailable"])
def test_a_probe_calling_any_library_but_the_one_asked_alone_is_never_run(call, lowered):
    """A mixed, empty or wrong-family probe must never run."""
    unmade, runs, charged, after = _probed(lowered, call)
    if call in lowered["f32"]:
        assert (unmade, runs) == ({}, ["f32"])
    else:
        assert list(unmade.values()) == [frozenset({call})] and not runs
    # Each probe releases its charge before the next program's admission, including a probe never run.
    assert (charged, after) == ([0] * (4 if unmade else 2), 0)


def test_a_held_archive_readies_its_calls_alone_and_only_while_its_run_holds_it():
    """A file of programs compiled ahead hands its probes and narrows the handles a process readies only while
    a run holds it (`runtime_calls.handing`): within, the process readies the library calls its programs make
    alone, asking the file for each GPU's probes; past it, as before any file, every call, asking none (row
    20332: each file read stayed handed for the process's life, a stale one's calls readied by a later
    run)."""
    from dew.runtime_calls import RUNTIME_CALLS, handing, runtime_started

    asked: list[tuple[int, str]] = []
    consulted: list[int] = []

    class Probe(str):
        """A probe's program as its module's text, which `program_calls` reads."""

        def __call__(self, *operands):
            return operands

    def probe(call: str, device, element: str):
        asked.append((device.id, call))
        shape = f"({element}[8,4]{{1,0}}, s8[1024]{{0}})"
        return Probe(f"HloModule probe\n\nENTRY main {{\n  x = {element}[8,16]{{1,0}} parameter(0)\n"
                     f"  w = {element}[16,4]{{1,0}} parameter(1)\n"
                     f'  ROOT c = {shape} custom-call(x, w), custom_call_target="{call}"\n}}\n'), ()

    def handed(device):
        consulted.append(device.id)
        return {}

    held, after = (SimpleNamespace(platform="gpu", process_index=jax.process_index(), id=next(_ORDINALS),
                                   compute_capability="7.5", device_kind="Tesla T4") for _ in range(2))
    with handing(handed, ["__cublas$lt$matmul"]):
        runtime_started([held], probe=probe)
    runtime_started([after], probe=probe)
    assert [call for device, call in asked if device == held.id] == ["__cublas$lt$matmul"], asked
    assert sorted(call for device, call in asked if device == after.id) == sorted(RUNTIME_CALLS), asked
    assert consulted == [held.id], consulted


# A fresh process holding a sizing: a program solving a triangular system, compiled as Dew compiles it,
# admitted on the runtime's own probes.
SOLVED = """
import json
import jax
import jax.numpy as jnp
from dew import communicators
from dew.runtime_calls import program_calls
from dew.communicators import Needs, RuntimeUnmade, Sizing
from dew.nn.kernels.options import DISABLED_PASSES, RIME_REWRITER_PASS, program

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

