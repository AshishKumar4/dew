"""Before admission, a probe must exercise only the native library it was asked to initialize."""

import itertools
from types import SimpleNamespace

import jax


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
