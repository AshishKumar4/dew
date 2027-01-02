"""Kernel certification during lowering and a program that needs none."""

from process_support import fresh


def test_a_program_launching_no_kernel_runs_without_loading_the_launch_base_or_certification():
    """A launch's base (`tuning`) and kernel certification (`report`: a launch's kernels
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
