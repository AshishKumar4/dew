"""A receipt's cell routes the device generation it timed alone (`recurrence_chunk.PORT_CELLS`,
`SCAN_CELLS`): a sibling generation of the same instruction family, whose speed against the same reference a
receipt of its own would state, takes the template (docs/design/kernel-templates.md: a declared cell is a
device generation's, never an instruction family's)."""

import jax
import jax.numpy as jnp
from test_recurrence_chunk import FORMED, _measured_routes
from tool_support import load

from dew.nn.kernels import recurrence_chunk
from dew.nn.kernels.recurrence_chunk import Chunk, chunk


def _ssd_training_routes(generation_name: str, receipt: str) -> set:
    """The routes (`_measured_routes`) of an SSD's bf16 training on `generation_name` at a Nemotron-H
    receipt's shape (tools/benchmark_recurrence.py's `SHAPES[receipt]`, its one statement): its rows of
    tokens, heads, groups of states and chunk, a float32 output."""
    shape = load("benchmark_recurrence").SHAPES[receipt]
    rows, heads = (shape.batch, shape.length), shape.value_heads

    def loss(x, B, C, dt, A, D):
        operands = Chunk(C, B, x, beta=dt, rate=A, skip=D)
        out, _ = chunk(FORMED[4], operands, chunk_size=shape.chunk, dtype=jnp.float32)
        return out.astype(jnp.float32).sum()

    shapes = (jax.ShapeDtypeStruct((*rows, heads, shape.value_width), jnp.bfloat16),
              *[jax.ShapeDtypeStruct((*rows, shape.key_heads, shape.key_width), jnp.bfloat16)] * 2,
              jax.ShapeDtypeStruct((*rows, heads), jnp.float32),
              *[jax.ShapeDtypeStruct((heads,), jnp.float32)] * 2)
    return set(_measured_routes(recurrence_chunk.SCAN.choice, generation_name,
                                jax.grad(loss, argnums=(0, 1, 2, 3)), *shapes))


def test_an_a100s_nemotron_h_30b_ssd_training_is_the_templates():
    """Nemotron-H 30B's SSD training at its A100 receipt's shapes takes the template on an A100, its port cell
    retired (M-JS-271b-a100: 1.898 ms against the port's 2.052): its every route the template's, none a
    receipt's override, no fallback to the port or the portable math."""
    routes = _ssd_training_routes('sm80', 'nemotron-h-30b-ssd')
    assert routes == {('mosaic_gpu', False)}, routes
