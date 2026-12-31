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

    from dew.nn.kernels import generation, report

    sm90, sm100 = (compile_only_gpus(chip)[0] for chip in ("sm90", "sm100"))
    with jax_mlir.make_ir_context(), ir.Location.unknown(), generation.assumed("sm90"):
        detached = func.FuncOp("detached", ir.FunctionType.get([], []))
        with ir.InsertionPoint(detached.add_entry_block()):
            assert report._traced_for(sm90) and not report._traced_for(sm100)


def test_a_program_launching_no_kernel_runs_without_loading_the_launch_base_or_certification():
    """A launch's base (`tuning`, over tokamax's ops) and kernel certification (`report`: a launch's kernels
    compiled alone, their binaries read, a spilling config refused) load where a launch traces: a dense
    layer's value and gradient on a CPU, which launch no template's kernel, trace, compile and run with
    neither imported (its refusals and blocks read in `refusals` alone), so their code is none of such a
    run's inputs and their import (a quarter of the trainer's) none of its start."""
    loaded = fresh("import json, sys\n"
                   "import jax, jax.numpy as jnp\n"
                   "from dew.nn.dense import Dense\n"
                   "from dew.nn.kernels.options import program\n"
                   "layer = Dense(16)\n"
                   "params = layer.init(jax.random.key(0), jnp.ones((4, 8)))\n"
                   "loss = lambda params, x: layer.apply(params, x).sum()\n"
                   "jax.block_until_ready(program(jax.value_and_grad(loss))(params, jnp.ones((4, 8))))\n"
                   "print(json.dumps([name for name in ('dew.nn.kernels.tuning', 'dew.nn.kernels.report')\n"
                   "                  if name in sys.modules]))\n")
    assert loaded == []

