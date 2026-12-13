"""A load onto a mesh builds each leaf from the mapped checkpoint, one device shard at a time.

`Pretrained.load(..., mesh=...)` translates the checkpoint into `SourceLeaf`
recipes and lands each straight on its sharding through
`jax.make_array_from_callback`. What a consumer can observe is that the
placed values are the host load's values under the layout's sharding, and
that no read the placement makes spans more than one device's shard: a
read of a whole leaf is exactly the gather into one host tree this path
exists to avoid.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending

from dew.training import TrainerAdvanced


@attending("reference")
@pytest.mark.parametrize("where", ["device", "host"])
def test_a_source_trained_from_keeps_its_arrays_after_the_step_donates_the_state(where):
    """A step donates the state it is given, and a run's state holds buffers of its own: a source
    loaded on the device and trained from, its state resident or held on the host, has every array
    readable and unchanged after the step, placed as `fit` places it or built eagerly
    (tests/test_flux_source.py holds a pipeline's objective, whose eager state was its source's
    own arrays, to the same)."""
    from pathlib import Path

    import optax

    from dew.interop import Pretrained
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, Trainer

    fixture = Path(__file__).resolve().parent / "fixtures" / "hf" / "llama-tiny"
    loaded = Pretrained.load(fixture, dtype="float32")
    before = jax.device_get(loaded.variables)
    # The default layout replicates a small source's leaves, so its placed state can share their buffers.
    layout = Layout(host=("variables",)) if where == "host" else Layout()
    trainer = Trainer(LMObjective(loaded, 8, ema_decay=None), optax.sgd(0.1), key=jax.random.key(5),
                      advanced=TrainerAdvanced(layout=layout))
    batch = {"text": jnp.tile(jnp.arange(1, 10, dtype=jnp.int32)[None], (jax.device_count(), 1))}
    states = [trainer.place()[0]] + ([trainer.initial_state()] if where == "device" else [])
    for state in states:
        stepped, *_ = trainer.compile(state, batch)(state, batch)
        jax.block_until_ready(stepped)
        for leaf, held in zip(jax.tree.leaves(loaded.variables), jax.tree.leaves(before), strict=True):
            np.testing.assert_array_equal(np.asarray(leaf), held)




@pytest.mark.mesh
def test_a_host_leaf_is_read_once_a_distinct_shard_however_many_devices_hold_it():
    """A host leaf placed a device shard at a time (`dew.distributed.host.place_leaf`, a mapped checkpoint's
    leaf a load reads) reads each distinct shard its placement holds once and puts it on every device
    holding it: replicated over eight devices one read, split four ways and replicated over two four reads,
    split eight ways eight; never a read a device (row 16550: a replicated leaf of an eight-GPU load read
    eight times), its values the source's."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    from dew.distributed.host import place_leaf

    source = np.arange(8 * 6, dtype=np.float32).reshape(8, 6)

    class Counted:
        shape, ndim = source.shape, source.ndim

        def __init__(self):
            self.reads: list = []

        def read(self, index):
            self.reads.append(index)
            return source[() if index is None else index]

        def release(self):
            pass

    mesh = jax.make_mesh((4, 2), ("fsdp", "data"), devices=jax.devices()[:8])
    for spec, distinct in ((P(), 1), (P("fsdp"), 4), (P(("fsdp", "data")), 8)):
        leaf = Counted()
        placed = place_leaf(leaf, NamedSharding(mesh, spec))
        np.testing.assert_array_equal(np.asarray(placed), source)
        assert placed.sharding == NamedSharding(mesh, spec)
        assert len(leaf.reads) == distinct, (spec, leaf.reads)
