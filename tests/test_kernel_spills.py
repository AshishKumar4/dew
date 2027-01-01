"""`compiling.compiled`'s step-down (row 2384): a spilling launch's config refused and its program lowered
afresh at the next, what the run keeps the program lowered then; a program of no template launch
compiles as jit does."""


import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.layout import Format, Layout

from dew import _devices
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import assembled, generation
from dew.nn.kernels.options import program
from dew.nn.numerics import Numerics
from dew.telemetry.compiles import Compiles


def squared(outputs, batch):
    return jnp.square(outputs.astype(jnp.float32)).mean(axis=-1)


ALIKE_ON_EVERY_BACKEND = pytest.mark.cpu(
    reason="a program's mechanics, alike on every backend: the CPU lane holds it, no GPU part compiles it")
"""A test of how a program compiles, keys and keeps its executables, which JAX does alike on every backend:
the CPU lane runs it, and a GPU tier part skips it, its prepare and its run (rows 8241-8264)."""


@ALIKE_ON_EVERY_BACKEND
def test_a_program_runs_the_executable_its_calls_kernel_choice_traces():
    """A program keys its executables as jit does: under the fast forms and then the accurate ones
    (`generation.run_precision`) it compiles each on its first call (a spilling launch a step down, as on
    a GH200) and nothing on its second, each computing what jit does."""
    query = jax.random.normal(jax.random.key(0), (1, 16, 2, 8))

    def attend(query):
        return scaled_dot_product_attention(query, query, query, causal=True)

    run, reference = program(attend), jax.jit(attend)
    outputs = {}
    for form in ("fast", "accurate", "fast", "accurate"):
        with generation.run_precision(Numerics(forms=form)):
            with Compiles("attend") as compiles:
                actual = run(query)
            if form not in outputs:
                assert compiles.count
                outputs[form] = reference(query)
            else:
                assert not compiles.count
            np.testing.assert_array_equal(actual, outputs[form])


@jax.tree_util.register_dataclass
@dataclasses.dataclass
class Slots:
    """A state of two arrays, as a server's resident slots are, placed by a tree of its own shape."""

    rows: jax.Array
    columns: jax.Array


@ALIKE_ON_EVERY_BACKEND
def test_a_program_donates_its_state_and_places_it_by_a_tree_of_formats():
    """A server's state program (row 3327) donates its state (`donate_argnums`, `donate_argnames`) and places
    arguments and results by a tree of formats of the state's structure, each array in its format's layout."""
    sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    formats = Slots(Format(Layout((0, 1)), sharding), Format(Layout((1, 0)), sharding))

    def stepped(slots: Slots, scale):
        return Slots(slots.rows + scale, slots.columns * scale)

    run = program(stepped, donate_argnums=0, in_shardings=(formats, None), out_shardings=formats)
    slots = Slots(jax.device_put(jnp.ones((2, 3)), formats.rows),
                  jax.device_put(jnp.ones((2, 3)), formats.columns))
    stepped_slots = run(slots, 2.0)
    assert slots.rows.is_deleted() and slots.columns.is_deleted()
    assert [leaf.format.layout.major_to_minor for leaf in (stepped_slots.rows, stepped_slots.columns)] == [
        (0, 1), (1, 0)]
    np.testing.assert_array_equal(np.asarray(stepped_slots.rows), np.full((2, 3), 3.0))
    named = program(lambda scale, slots: stepped(slots, scale), donate_argnames="slots",
                    out_shardings=formats)
    again = named(2.0, slots=stepped_slots)
    assert stepped_slots.rows.is_deleted() and stepped_slots.columns.is_deleted()
    np.testing.assert_array_equal(np.asarray(again.columns), np.full((2, 3), 4.0))


@ALIKE_ON_EVERY_BACKEND
def test_a_program_is_its_jit_within_another_trace_and_keys_its_statics_as_jit_does():
    """Within `jax.grad`, `jax.vmap` or an enclosing jit a program is its jit, and under `jax.disable_jit`
    Python; alone it keys a static argument by type and value as jit does (True and 1 are two programs),
    and keeps dynamic an argument its jit takes as one though named both static position and name."""
    squared = program(lambda x: x * x)
    assert jax.grad(squared)(3.0) == 6.0
    np.testing.assert_array_equal(jax.vmap(squared)(jnp.arange(3.0)), jnp.arange(3.0) ** 2)
    assert jax.jit(lambda x: squared(x) + 1)(2.0) == 5.0
    assert jax.jit(lambda x: program(lambda: x * x)())(2.0) == 4.0
    with jax.disable_jit():
        assert program(lambda x: x if x > 0 else -x)(-1.0) == 1.0

    def scaled(x, flag):
        return x * 2 if type(flag) is bool else x * 3

    keyed = program(scaled, static_argnums=1)
    named = program(scaled, static_argnums=(), static_argnames="flag")
    x, flag = jnp.ones(2), True
    np.testing.assert_array_equal(keyed(x, flag), x * 2)
    np.testing.assert_array_equal(keyed(x, 1), x * 3)
    np.testing.assert_array_equal(named(x, 2.0), x * 3)
    # An array in another layout is another program's argument, as jit keys it.
    sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    rows, columns = (jax.device_put(jnp.arange(6.0).reshape(2, 3), Format(Layout(order), sharding))
                     for order in ((0, 1), (1, 0)))
    doubled = program(lambda x: x * 2)
    np.testing.assert_array_equal(doubled(rows), doubled(columns))
    # A typed key array, which states no layout, keys by its sharding.
    drawn = program(lambda key: jax.random.normal(key, (2,)))
    np.testing.assert_array_equal(drawn(jax.random.key(0)), jax.random.normal(jax.random.key(0), (2,)))


def test_the_compile_gate_reads_machine_code_or_fails_a_kernel_it_could_not_read():
    """The gate's disassembler (nvdisasm, the ci extra's) is in every suite lock, and a kernel whose machine
    code went unread fails the gate as an unread register count does (row 4071)."""
    import kernel_compile as kc

    assert _devices.nvdisasm() is not None
    unread = assembled.Binary("product", None, 168, 0, "triton", 1024, sass=None, uses_tmem=False)
    assert kc.resource_failures([unread], 232448)
