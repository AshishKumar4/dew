"""Launches taking refs in place (`launches.InPlace`): a ref among a Mosaic GPU launch's operands taken as
its value aliased to an output, its own or the one its caller states, and written back after the call."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels import launches

pytestmark = pytest.mark.kernel


@INTERPRETS
@pytest.mark.parametrize("stated", [{}, {1: 0}], ids=["none-stated", "an-array-stated"])
def test_a_launch_stating_its_own_aliases_takes_a_ref_in_place_beside_them(stated):
    """A Mosaic GPU launch stating its own `input_output_aliases` (none, or its array operand aliased to its
    output) called with a ref it adds into, interpreted: it runs, the ref holding what it added and its
    output what it wrote, the stated aliases taken beside the ref's (`launches.InPlace`); passed again
    beside the ref's, they raised a duplicate keyword (`TypeError`, row 16920)."""
    def added(acc_ref, x_ref, out_ref):
        plgpu.store(acc_ref, acc_ref[...] + x_ref[...], optimized=False)
        plgpu.store(out_ref, x_ref[...] + 1.0, optimized=False)

    shape = jax.ShapeDtypeStruct((128, 64), jnp.float32)
    launch = launches.kernel(added, name="added_beside", out_type=shape, input_output_aliases=stated,
                             interpret=plgpu.InterpretGPUParams())

    @jax.jit
    def run(x, start):
        held = jax.new_ref(start)
        out = launch(held, x)
        return jax.freeze(held), out

    x = np.arange(128 * 64, dtype=np.float32).reshape(128, 64)
    start = np.full((128, 64), 2.0, np.float32)
    held, out = run(x, start)
    np.testing.assert_array_equal(held, start + x)
    np.testing.assert_array_equal(out, x + 1.0)


@INTERPRETS
def test_a_ref_its_launch_states_an_alias_of_is_written_through_that_output():
    """A Mosaic GPU launch whose caller states its ref operand aliased to its output, interpreted: its body
    handed that output's ref in the ref's place, holding the ref's value as it begins, and the ref written
    back from that output, which the call returns too (`launches.InPlace`; refused before, row 16921's
    review)."""
    def added(acc_ref, x_ref, out_ref):
        plgpu.store(out_ref, acc_ref[...] + x_ref[...], optimized=False)

    shape = jax.ShapeDtypeStruct((128, 64), jnp.float32)
    launch = launches.kernel(added, name="added_through", out_type=shape, input_output_aliases={0: 0},
                             interpret=plgpu.InterpretGPUParams())

    @jax.jit
    def run(x, start):
        held = jax.new_ref(start)
        out = launch(held, x)
        return jax.freeze(held), out

    x = np.arange(128 * 64, dtype=np.float32).reshape(128, 64)
    start = np.full((128, 64), 2.0, np.float32)
    held, out = run(x, start)
    np.testing.assert_array_equal(held, start + x)
    np.testing.assert_array_equal(out, start + x)


@INTERPRETS
def test_a_launch_of_no_ref_keeps_the_aliases_its_caller_states():
    """A Mosaic GPU launch of array operands alone whose caller states its operand aliased to its output,
    interpreted: its output begins as the operand it is aliased to, so a body adding into it adds to that
    operand (`launches.kernel`'s plain launch; the ref adapter's parameters, popped of the aliases, dropped
    them from it, row 16920's review)."""
    def incremented(x_ref, out_ref):
        del x_ref
        plgpu.store(out_ref, out_ref[...] + 1.0, optimized=False)

    shape = jax.ShapeDtypeStruct((128, 64), jnp.float32)
    launch = launches.kernel(incremented, name="incremented", out_type=shape, input_output_aliases={0: 0},
                             interpret=plgpu.InterpretGPUParams())
    x = np.arange(128 * 64, dtype=np.float32).reshape(128, 64)
    np.testing.assert_array_equal(jax.jit(launch)(x), x + 1.0)


@INTERPRETS
def test_a_launch_adding_into_a_ref_that_varies_over_a_manual_axis_runs_under_check_vma():
    """A Mosaic GPU launch adding a pair of operands (one operand, a tuple: a pytree of arrays) into a buffer
    it is handed in place (a ref, `jax.new_ref`: an accumulator's zeros, a replay's rows) within a check_vma
    shard_map, the ref varying over the map's manual axis, and a launch summing such a pair into an output
    of its own, interpreted: each runs, the buffer holding what its program added (`launches.kernel` takes
    the ref as its value aliased to an output of its own; Mosaic GPU's launch refuses a varying ref, so an
    A100 GEMM replaying its tiles into the rows it stored could not trace under such a map, row 16841)."""
    def added(pair, acc_ref):
        plgpu.store(acc_ref, acc_ref[...] + pair[0][...] + pair[1][...], optimized=False)

    def summed(pair, out_ref):
        plgpu.store(out_ref, pair[0][...] + pair[1][...], optimized=False)

    interpret = plgpu.InterpretGPUParams()
    add = launches.kernel(added, name="added_into", out_type=(), interpret=interpret)
    pair_type = jax.ShapeDtypeStruct((128, 64), jnp.float32)
    total = launches.kernel(summed, name="summed_pair", out_type=pair_type, interpret=interpret)
    mesh = jax.make_mesh((1,), ("x",), axis_types=(jax.sharding.AxisType.Explicit,))
    rows = jax.sharding.PartitionSpec("x")

    @jax.jit
    @functools.partial(jax.shard_map, mesh=mesh, in_specs=(rows, rows), out_specs=(rows, rows),
                       check_vma=True)
    def accumulated(x, start):
        held = jax.new_ref(start)
        add((x, x), held)
        return jax.freeze(held), total((x, start))

    placed = jax.sharding.NamedSharding(mesh, rows)
    x = np.arange(128 * 64, dtype=np.float32).reshape(128, 64)
    start = np.full((128, 64), 2.0, np.float32)
    held, summed_pair = accumulated(jax.device_put(x, placed), jax.device_put(start, placed))
    np.testing.assert_array_equal(held, start + 2 * x)
    np.testing.assert_array_equal(summed_pair, x + start)
