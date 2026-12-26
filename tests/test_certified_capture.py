"""Kernel certification during lowering and a program that needs none."""

from process_support import fresh


def test_a_launchs_trace_reads_the_gpu_it_lowers_for_inside_a_lowering():
    """Inside a lowering (`mlir.lower_fun`: a merged decode's padded call), MLIR's insertion point's block is
    detached. Whether a launch's trace lowers its kernels for a device (`report._traced_for`) reads the
    trace's target, never that point (row 17282: Mosaic GPU's `get_arch` raised there, and a split decode
    attention's launches never compiled)."""
    from jax._src.interpreters import mlir as jax_mlir
    from jax.extend.mlir import ir
    from jax.extend.mlir.dialects import func
    from kernel_compile import compile_only_gpus

    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import report

    sm90, sm100 = (compile_only_gpus(chip)[0] for chip in ("sm90", "sm100"))
    with jax_mlir.make_ir_context(), ir.Location.unknown(), generation.assumed("sm90"):
        detached = func.FuncOp("detached", ir.FunctionType.get([], []))
        with ir.InsertionPoint(detached.add_entry_block()):
            assert report._traced_for(sm90) and not report._traced_for(sm100)


def test_a_program_launching_no_kernel_runs_without_loading_certification():
    """Kernel certification (`report`: a launch's kernels compiled alone, their binaries read, a spilling
    config refused) loads where a launch traces: a dense layer's program on a CPU, which launches no
    template's kernel, traces, compiles and runs with it never imported (its refusals and blocks read in
    `refusals` alone), so certification's code is none of such a run's inputs."""
    loaded = fresh("import json, sys\n"
                   "import jax, jax.numpy as jnp\n"
                   "from dew.nn.dense import Dense\n"
                   "from dew.nn.kernels.options import program\n"
                   "layer = Dense(16)\n"
                   "params = layer.init(jax.random.key(0), jnp.ones((4, 8)))\n"
                   "program(layer.apply)(params, jnp.ones((4, 8))).block_until_ready()\n"
                   "print(json.dumps('dew.nn.kernels.templates.report' in sys.modules))\n")
    assert loaded is False

