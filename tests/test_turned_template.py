"""The recurrence template's turned calls (`recurrence.Hooks.turns`, Mamba-3's rotating basis) as a GPU
compiles them: a forked call's load rotation placed on a mesh, and a forward-only call's temporaries
(`templates.recurrence.turned`). Their numbers are the turned sites' (tests/test_recurrence_chunk.py,
tests/test_recurrence_stability.py)."""


import jax
import numpy as np
from test_recurrence_chunk import chunk_on

from dew.nn.kernels import generation


def test_a_turned_forked_call_lowers_for_a_gpu_under_a_mesh():
    """A turned forked call (`Hooks.turns`, Mamba-3's: its documents' load rotation, `Forked.turning`) with
    entry writes, through the public chunked op on the template, lowered for an H100 under a mesh, as
    training runs every call (`jax.set_mesh`): each operand its shard spec (`_template_launch`), where the
    load rotation took none and the specs' zip with the operands refused the call under any mesh (row
    7973)."""
    from test_recurrence_chunk import TURNED, entered_draw, entering_documents

    operands = entering_documents(entered_draw(TURNED, 0, entries=True)[0])
    mesh = generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(lambda given: chunk_on('mosaic_gpu', TURNED, given)).trace(operands).lower(
            lowering_platforms=("cuda",))


