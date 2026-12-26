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
    leaf as a load reads it) reads each distinct shard once, put on every device holding it: replicated over
    eight devices one read, split four ways four, eight ways eight, never a read a device (row 16550)."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.distributed.host import place_leaf

    source, reads = np.arange(48, dtype=np.float32).reshape(8, 6), []

    class Counted:  # a `HostSource`
        shape, ndim, dtype, stored = source.shape, source.ndim, source.dtype, source.dtype
        read = staticmethod(lambda index: reads.append(index) or source[index])
        astype = release = staticmethod(lambda *_: None)

    mesh = jax.make_mesh((4, 2), ("fsdp", "data"), devices=jax.devices()[:8])
    for spec, distinct in ((P(), 1), (P("fsdp"), 4), (P(("fsdp", "data")), 8)):
        reads.clear()
        placed = place_leaf(Counted(), NamedSharding(mesh, spec))
        np.testing.assert_array_equal(np.asarray(placed), source)
        assert placed.sharding == NamedSharding(mesh, spec) and len(reads) == distinct, (spec, reads)


@pytest.mark.mesh
def test_a_host_source_placed_in_another_dtype_is_read_in_it_a_shard_at_a_time():
    """A load that places a host source (a mapped checkpoint's leaf, `dew.interop.streaming.SourceLeaf`) in
    another dtype than it is kept in (`HostPlacement.place`'s `dtypes`: a float32 table trained in bfloat16)
    places it in that dtype, each device shard read and cast as it is read, never the whole leaf on the host
    in either dtype: the cast was dropped for a host source, which landed in the dtype it was kept in."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.distributed.host import HostPlacement
    from dew.interop.streaming import SourceLeaf

    kept = np.arange(64, dtype=np.float32).reshape(8, 8) / 7
    reads = []

    class Watched(np.ndarray):
        """The kept table, each part read noted with its size."""

        def __getitem__(self, index):
            part = np.asarray(super().__getitem__(index))
            reads.append(part.size)
            return part

    mesh = jax.make_mesh((8,), ("fsdp",), devices=jax.devices()[:8])
    table = SourceLeaf((kept.view(Watched),), np.dtype(np.float32))
    placed = HostPlacement(mesh, shardings={"params": {"table": NamedSharding(mesh, P("fsdp"))}}).place(
        {"params": {"table": table}}, dtypes=lambda path, dtype: np.dtype(jnp.bfloat16))
    leaf = placed["params"]["table"]
    assert leaf.dtype == jnp.bfloat16 and leaf.sharding == NamedSharding(mesh, P("fsdp")), leaf
    np.testing.assert_array_equal(np.asarray(leaf), kept.astype(jnp.bfloat16))
    assert reads and max(reads) == kept.size // 8, reads


@pytest.mark.parametrize("transposed", [False, True])
def test_a_stacked_leaf_reads_the_part_asked_for_as_its_experts_stack(transposed):
    """A bank a load stacks from one stored tensor an expert, its experts read at once, holds each in its own
    place, cast to the bank's dtype and turned as the leaf is, whole and at a shard's index."""
    from dew.interop.streaming import SourceLeaf

    rng = np.random.default_rng(5)
    experts = tuple(rng.normal(size=(70, 130)).astype(np.float32) for _ in range(5))
    bank = SourceLeaf(experts, np.dtype(jnp.bfloat16), transposed=transposed, stacked=True)
    whole = np.stack([each.T if transposed else each for each in experts]).astype(jnp.bfloat16)
    assert bank.shape == whole.shape
    for index in (None, (slice(1, 4),), (slice(0, 5), slice(3, 70), slice(64, 70))):
        read, expected = bank.read(index), whole[() if index is None else index]
        assert read.dtype == jnp.bfloat16
        np.testing.assert_array_equal(read.view(np.uint16), np.ascontiguousarray(expected).view(np.uint16))


def test_a_frozen_streamed_leaf_is_read_in_the_dtype_its_checkpoint_keeps():
    """A frozen leaf a load streams from its checkpoint (`frozen_as_stored` of a `SourceLeaf` read in its
    model's float32) is read in the bfloat16 its checkpoint keeps it in: no update reads its master's width,
    which held a frozen table twice over on the devices. A leaf the checkpoint keeps in float32, an array
    already read and a trained leaf stay as they are, as do a bank of experts kept in two widths and a
    float8 tensor."""
    from dew.batch import FROZEN
    from dew.distributed.host import frozen_as_stored
    from dew.interop.streaming import SourceLeaf

    narrow = SourceLeaf((np.ones((4, 4), jnp.bfloat16),), np.dtype(np.float32))
    wide = SourceLeaf((np.ones((4,), np.float32),), np.dtype(np.float32))
    mixed = SourceLeaf((np.ones((4, 4), jnp.bfloat16), np.full((4, 4), 1 + 2**-20, np.float32)),
                       np.dtype(np.float32), stacked=True)
    scaled = SourceLeaf((np.ones((4, 4), jnp.float8_e4m3fn),), np.dtype(np.float32))
    read, trained = np.ones((4, 4), np.float32), np.zeros((4,), np.float32)
    split = frozen_as_stored({"params": {"table": narrow, "decay": wide, "bank": mixed, "fp8": scaled,
                                         "read": read, "head": trained}}, lambda path: path[-1] == "head")
    frozen = split[FROZEN]
    assert frozen["table"].dtype == jnp.bfloat16 and frozen["table"].read(None).dtype == jnp.bfloat16
    # A bank whose experts keep two widths, and a float8 tensor, stay as they are read.
    assert frozen["bank"] is mixed and frozen["fp8"] is scaled
    assert frozen["decay"] is wide and frozen["read"] is read and split["params"]["head"] is trained
