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
