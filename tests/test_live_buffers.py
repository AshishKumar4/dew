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

from live_buffers_support import empty_assignment, module_bytes

from dew.training.live_buffers import live_intervals, peak_live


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


