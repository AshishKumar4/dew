"""Cold XLA:CPU compile of the same compensated sampler HLO at both pins."""

import os
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pytest

HLO = Path(__file__).with_name("cpu_walk_probe.hlo")
VARIANTS = {
    "default": "",
    "tiling-off": "--xla_cpu_experimental_enable_tiling_propagation=false",
    "xtile-off": "--xla_cpu_use_new_xtile_lowering=false",
    "xnn-off": "--xla_cpu_use_xnnpack=false",
    "xnn-graph-off": "--xla_cpu_experimental_xnn_graph_fusion_mode=XNN_GRAPH_FUSION_MODE_DISABLED",
    "ynn-off": "--xla_cpu_experimental_ynn_fusion_type=",
    "split-one": "--xla_cpu_parallel_codegen_split_count=1",
    "fusion-off": "--xla_disable_hlo_passes=fusion",
    "fusion-operand-8": "--xla_backend_extra_options=xla_cpu_max_fusion_operands=8",
    "fusion-operand-192": "--xla_backend_extra_options=xla_cpu_max_fusion_operands=192",
    "fusion-operand-384": "--xla_backend_extra_options=xla_cpu_max_fusion_operands=384",
    "fusion-operand-unlimited": "--xla_backend_extra_options=xla_cpu_max_fusion_operands=0",
    "no-while-hoisting": "--xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=0",
}


@pytest.mark.parametrize("variant", VARIANTS)
def test_compile_walk(variant):
    run_probe(variant)


@pytest.mark.parametrize("variant", ("default", "fusion-operand-unlimited"))
def test_fusion_budget_regression(variant):
    run_probe(variant, "structural-check")


def run_probe(variant, *args):
    env = dict(os.environ, XLA_FLAGS=VARIANTS[variant], JAX_PLATFORMS="cpu", JAX_ENABLE_COMPILATION_CACHE="false")
    subprocess.run([sys.executable, __file__, variant, *args], env=env, check=True)


def compile_walk(variant, *args):
    import jax
    import jax.extend.backend
    import jaxlib
    from jax._src.lib import xla_client

    client = jax.extend.backend.get_backend("cpu")
    hlo = xla_client.hlo.hlo_module_from_text(HLO.read_text())
    mlir_module = xla_client._xla.mlir.hlo_to_stablehlo(hlo.as_serialized_hlo_module_proto())
    devices = xla_client.DeviceList(tuple(client.local_devices()[:1]))
    print(f"CPU_WALK {variant} jax={jax.__version__} jaxlib={jaxlib.__version__} flags={os.environ['XLA_FLAGS']!r}", flush=True)
    started = perf_counter()
    executable = client.compile_and_load(mlir_module, devices)
    elapsed = perf_counter() - started
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"CPU_WALK {variant} compile_s={elapsed:.3f} peak_rss_mib={rss_mib:.1f}", flush=True)
    counts = []
    body_sizes = []
    for module in executable.hlo_modules():
        nonfusion = {comp.name for comp in module.make_nonfusion_computations()}
        for comp in module.computations():
            instructions = comp.instructions()
            if comp.name not in nonfusion:
                body_sizes.append(len(instructions))
            counts.extend(len(inst.operands()) for inst in instructions if inst.opcode == xla_client.hlo.HloOpcode.kFusion)
    print(f"CPU_WALK {variant} fusions={len(counts)} capped_at_96={counts.count(96)} "
          f"max_operands={max(counts, default=0)} total_fused_ops={sum(body_sizes)} "
          f"max_fused_ops={max(body_sizes, default=0)}", flush=True)
    if args == ("structural-check",):
        assert len(counts) < 200, f"{len(counts)} sampler fusions; expected fewer than 200"


if __name__ == "__main__":
    compile_walk(*sys.argv[1:])
