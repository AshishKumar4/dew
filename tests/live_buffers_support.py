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
"""What the live-buffer tests share: a module's assignments built by hand and their readings
(tests/test_live_buffers.py, tests/test_gpu_live_buffers.py)."""

import collections

import jax
import jax.numpy as jnp
from google.protobuf.message import Message
from jax import ad_checkpoint

from dew.training.live_buffers import Assignment


def read(assignment: Message, module: bytes) -> Assignment:
    return Assignment(assignment.SerializeToString(), module)


def counted(intervals, at: int) -> int:
    """The bytes XLA's count of a peak charges `intervals`, of one trace, at position `at`."""
    return sum(each.bytes for each in intervals if each.charged and each.start <= at < each.end)


def temporaries(buffers) -> collections.Counter:
    """`buffers`' temporaries by their instruction and size."""
    return collections.Counter((buffer.instruction, buffer.bytes) for buffer in buffers
                               if buffer.kind == "temporary")


def scanned_hidden(xs, w):
    """A scan over the rows `xs` whose body saves its named residual "hidden", tanh(x @ w), alone, summing
    sin of it into its carry: its gradient's stack of that residual is a loop state element its body writes
    a row a step."""
    def body(carry, x):
        hidden = ad_checkpoint.checkpoint_name(jnp.tanh(x @ w), "hidden")
        return carry + jnp.sum(jnp.sin(hidden)), None

    saved = jax.checkpoint(body, policy=jax.checkpoint_policies.save_only_these_names("hidden"))
    return jax.lax.scan(saved, 0.0, xs)[0]
