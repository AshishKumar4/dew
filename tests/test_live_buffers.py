# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Dew: ported from tests/peak_live_test.py, read as Dew's own
# (the JAX fork's audit of 2026-11-26, its C01/C02).
"""A compile's buffers read from its buffer assignment (`dew.training.live_buffers`): those live at each
allocation's peak and each over its heap simulation, each by what made it, the `checkpoint_name` its value
carries and its dimensions' provenance among the call's arguments; on every backend whose compile states an
assignment (XLA:CPU's, and XLA:GPU's, tests/test_gpu_live_buffers.py)."""
from typing import Any

import jax
import jax.numpy as jnp
from jax import ad_checkpoint
from live_buffers_support import empty_assignment, module_bytes

from dew._cache import uncached
from dew.training.live_buffers import live_intervals, peak_live
from dew.training.memory import LiveSet


def test_an_assignment_of_no_buffer_states_no_live_set():
    """A compile XLA stopped before optimizing, its entry arguments alone over its memory limit, states an
    assignment of its arguments' allocations and no buffer: it states no live set, not an empty one."""
    assignment: Any = empty_assignment()
    allocation = assignment.buffer_allocations.add()
    allocation.index, allocation.size = 0, 256 * 256 * 4
    allocation.is_entry_computation_parameter, allocation.parameter_number = True, 0
    module = module_bytes(
        "HloModule stopped\n\nENTRY main {\n  ROOT p0 = f32[256,256]{1,0} parameter(0)\n}\n")

    class Stopped:
        def buffer_assignment(self):
            return assignment.SerializeToString()

        def entry_arguments(self):
            return None

        def runtime_executable(self):
            return self

        def hlo_modules(self):
            return [self]

        def as_serialized_hlo_module_proto(self):
            return module

    assert peak_live(Stopped()) is None
    assert live_intervals(Stopped()) is None



def test_a_residual_states_the_named_values_its_readers_make_inside_their_fusions():
    """A projection's output, unnamed, whose readers make a named value from it inside their fusions
    (`checkpoint_name`, as a short convolution XLA fuses into its projection's readers): its interval states
    that value's name, bytes and provenance (`LiveInterval.fused`), which no buffer of its own holds, so a
    rung saving the name and recomputing the projection is priced holding it (row 15547), whatever the
    reading fusion's own name (a named outer fusion the walk reads as a phase's op and enters no further).
    Compiled for a compile-only GPU, whose heap simulation states each buffer's interval: the value's rows
    are the call's first argument's leading axis."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels.generation import compile_only_gpus

    placed = NamedSharding(Mesh(compile_only_gpus("sm90", 1), ("x",)), PartitionSpec())
    rows = jax.ShapeDtypeStruct((512, 256), jnp.float32, sharding=placed)
    weight = jax.ShapeDtypeStruct((256, 256), jnp.float32, sharding=placed)

    def read(rows, weight):
        # The named value read by one elementwise reader alone, which XLA fuses into the fusion making the
        # output: no buffer of its own.
        projected = rows @ weight
        return projected + ad_checkpoint.checkpoint_name(jnp.tanh(projected) * 3.0, "conv")

    with uncached():
        compiled = jax.jit(read).lower(rows, weight).compile()
    intervals = live_intervals(compiled)
    assert intervals is not None
    made = [value for interval in intervals for value in interval.fused]
    assert any(value.name == "conv" and value.bytes == 512 * 256 * 4 and value.dims is not None
               and (0, 0) in (value.dims[0] or ()) for value in made), [
        (interval.instruction, interval.op_name, interval.names, interval.fused) for interval in intervals]


def test_a_value_named_past_a_nested_fusions_result_is_kept_inside():
    """An outer fusion, named, whose body reads its operand through a nested fusion (a view of it) and names
    what it makes of that nested fusion's result, single or a tuple's element, before its own root: the value
    is one the outer body keeps inside, made from the operand (`Assignment.made_within`: the walk returns out
    of the nested body to its caller's readers of that result), and one the outer body returns is its
    output's buffer, no such value."""
    from live_buffers_support import instruction_ids, read

    def made(outer: str) -> set[str]:
        module = module_bytes(
            "HloModule m, entry_computation_layout={(f32[2]{0})->f32[2]{0}}\n\n"
            "inner {\n  p = f32[2]{0} parameter(0)\n  ROOT c = f32[2]{0} bitcast(p)\n}\n\n"
            "paired {\n  r = f32[2]{0} parameter(0)\n  s = f32[2]{0} parameter(1)\n"
            "  ROOT both = (f32[2]{0}, f32[2]{0}) tuple(r, s)\n}\n\n"
            f"outer {{\n  q = f32[2]{{0}} parameter(0)\n{outer}}}\n\n"
            "ENTRY e {\n  a = f32[2]{0} parameter(0)\n"
            '  ROOT f = f32[2]{0} fusion(a), kind=kCustom, calls=outer, metadata={op_name="jit(f)/g"}\n}\n')
        assignment, by_name = read(empty_assignment(), module), instruction_ids(module, "outer")
        return {value.name for value in assignment.made_within(by_name["q"].id)}

    named = 'frontend_attributes={{checkpoint_name="{}"}}'
    # Past a nested fusion's single result.
    assert made("  i = f32[2]{0} fusion(q), kind=kLoop, calls=inner\n"
                f"  m = f32[2]{{0}} exponential(i), {named.format('conv')}\n"
                "  ROOT x = f32[2]{0} negate(m)\n") == {"conv"}
    # Past its tuple result's element the operand reaches, not another's (a constant's).
    assert made("  z = f32[2]{0} constant({0, 0})\n"
                "  i = (f32[2]{0}, f32[2]{0}) fusion(q, z), kind=kLoop, calls=paired\n"
                "  first = f32[2]{0} get-tuple-element(i), index=0\n"
                "  second = f32[2]{0} get-tuple-element(i), index=1\n"
                f"  m = f32[2]{{0}} exponential(first), {named.format('conv')}\n"
                f"  k = f32[2]{{0}} exponential(second), {named.format('other')}\n"
                "  ROOT x = f32[2]{0} add(m, k)\n") == {"conv"}
    # The outer body's own result is its output's buffer.
    assert made("  i = f32[2]{0} fusion(q), kind=kLoop, calls=inner\n"
                f"  ROOT m = f32[2]{{0}} exponential(i), {named.format('conv')}\n") == set()


def layered(rows, weights):
    """A stack of layers `weights` [layers, width, width] scanned over the batch `rows` [rows, width], each
    layer's named output "hidden" saved alone: its gradient's stack of those outputs, [layers, rows, width],
    is a loop state element its forward writes a layer's row into a step."""
    def body(hidden, weight):
        hidden = ad_checkpoint.checkpoint_name(jnp.tanh(hidden @ weight), "hidden")
        return hidden, None

    saved = jax.checkpoint(body, policy=jax.checkpoint_policies.save_only_these_names("hidden"))
    return jnp.sum(jax.lax.scan(saved, rows, weights)[0])


def test_a_scans_stack_of_the_batchs_rows_scales_with_them():
    """A scan's stack of per-layer outputs over the batch, assigned at the zeros a broadcast makes before its
    loop, descends from the batch's rows: a split of the batch holds a share of it (`LiveSet.scaled`), where
    it was read as descending from none, so a looped step's stacks (44.69 GiB of a 0.8B-shaped decision
    step's 86 at 16 rows) were priced as no split's, its next split forecast too fine (row 15374)."""
    rows = jax.ShapeDtypeStruct((64, 128), jnp.float32)
    weights = jax.ShapeDtypeStruct((8, 128, 128), jnp.float32)
    with uncached():
        compiled = jax.jit(jax.grad(layered, argnums=1)).lower(rows, weights).compile()
    live = peak_live(compiled)
    assert live is not None
    stacked = [buffer for buffer in live if buffer.shape == (8, 64, 128)]
    assert stacked and all((0, 0) in buffer.dims[1] for buffer in stacked), stacked
    held = LiveSet.of(compiled, frozenset({(0, 0)}))
    assert held is not None and held.scaled >= sum(buffer.bytes for buffer in stacked)
    arrays = sum(buffer.bytes for buffer in live if buffer.kind == "temporary")
    assert arrays == held.allocation["arrays"] and arrays > 0
    assert held.allocation["allocated"] == compiled.memory_analysis().temp_size_in_bytes


def test_each_result_of_an_op_of_several_is_named_by_its_own_names():
    """A sort of two results, the second named alone as JAX's name lowering records one result of several
    (`RESULT_NAMES`, by result index): the element read of it is named, its sibling not, where the sort's
    own `checkpoint_name` would name both (row 15751: a kernel's outputs read unnamed at no remat), each of
    its names as written, a comma in one no second name. A call of two results so named, whose body makes
    them unnamed, names each element read of it by its own, the call's names read before its body's. A cuBLAS
    call naming its auxiliary result alone leaves its product unnamed, its own name never read for an
    element its list names none (row 15883)."""
    from live_buffers_support import instruction_ids, read

    from dew.training.live_buffers import _value_named

    module = module_bytes(
        "HloModule sorted\n\nless {\n  a = f32[] parameter(0)\n  b = f32[] parameter(1)\n"
        "  c = f32[] parameter(2)\n  d = f32[] parameter(3)\n"
        "  ROOT lt = pred[] compare(a, b), direction=LT\n}\n\n"
        "made {\n  x = f32[8]{0} parameter(0)\n  y = f32[8]{0} parameter(1)\n"
        "  negated = f32[8]{0} negate(x)\n  raised = f32[8]{0} exponential(y)\n"
        "  ROOT both = (f32[8]{0}, f32[8]{0}) tuple(negated, raised)\n}\n\n"
        "ENTRY main {\n  k = f32[8]{0} parameter(0)\n  v = f32[8]{0} parameter(1)\n"
        "  s = (f32[8]{0}, f32[8]{0}) sort(k, v), dimensions={0}, to_apply=less, "
        'frontend_attributes={checkpoint_result_names="[[], [\\"values\\", \\"rows,cols\\"]]"}\n'
        "  keys = f32[8]{0} get-tuple-element(s), index=0\n"
        "  values = f32[8]{0} get-tuple-element(s), index=1\n"
        "  called = (f32[8]{0}, f32[8]{0}) call(k, v), to_apply=made, "
        'frontend_attributes={checkpoint_result_names="[[\\"first\\"], [\\"second\\"]]"}\n'
        "  first = f32[8]{0} get-tuple-element(called), index=0\n"
        "  second = f32[8]{0} get-tuple-element(called), index=1\n"
        "  gemm = (f32[8]{0}, f32[8]{0}, s8[16]{0}) custom-call(k, v), custom_call_target=\"__cublas$gemm\", "
        'frontend_attributes={checkpoint_name="aux",checkpoint_result_names="[[], [\\"aux\\"], []]"}\n'
        "  product = f32[8]{0} get-tuple-element(gemm), index=0\n"
        "  aux = f32[8]{0} get-tuple-element(gemm), index=1\n"
        "  ROOT t = (f32[8]{0}, f32[8]{0}, f32[8]{0}, f32[8]{0}, f32[8]{0}, f32[8]{0}) "
        "tuple(keys, values, first, second, product, aux)\n}\n")
    assignment, by_name = read(empty_assignment(), module), instruction_ids(module)
    named = {element: _value_named(by_name[element], assignment.instructions, assignment.computations)[0]
             for element in ("keys", "values", "first", "second", "product", "aux")}
    assert named == {"keys": (), "values": ("values", "rows,cols"), "first": ("first",),
                     "second": ("second",), "product": (), "aux": ("aux",)}, named
