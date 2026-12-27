"""The codec a run's checkpoints store their arrays in (`dew.checkpoints.CODEC`): ZipNN-class `rotl1`
exponent-plane Zstd-1 with adaptive raw mantissa bypass (`PlaneCodec`), ZigZag EMA/profile deltas, RL
frozen reference deduplication, and transparent reading of legacy Zstd/Blosc checkpoints."""

import dataclasses
import json
import math
import threading
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
import tensorstore as ts
from affine_run import BATCH, Counting, Regression
from etils import epath
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from orbax.checkpoint._src.serialization.types import BloscCompression, BloscShuffle, ZstdCompression

from dew.checkpoints import Checkpoints, Keep, PlaneCodec, _planes, submesh
from dew.checkpoints._handlers import _handler
from dew.checkpoints._state_trees import _delta_planes, _from_delta_planes
from dew.config.trainer import TrainerConfig
from dew.data.dataset import Loader
from dew.data.preferences import windows
from dew.nn.backbones import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.objectives.rl.preference import DPOObjective
from dew.optim import AdamW, OptimConfig, PowerProfilesState
from dew.state import TrainState
from dew.training import MeshSpec, Trainer

SMALL = PlaneCodec(min_bytes=256)
"""The default codec over leaves of 256 bytes up, so a test's own go in planes."""


class Weighted(Regression):
    """The affine regression beside a frozen base of two mebibytes of normal values, which the frozen store
    keeps, as a LoRA run's base."""

    def fresh_variables(self, key, held):
        base = jax.random.normal(jax.random.key(1), (512, 1024), jnp.float32)
        return {**super().fresh_variables(key, held), "base": {"w": base}}


def held(directory: Path) -> int:
    """The bytes of every file under `directory`."""
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def same(read, expected) -> None:
    for mine, theirs in zip(jax.tree.leaves(read), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))


def normal(*shape: int, dtype=jnp.float32) -> jax.Array:
    return jnp.asarray(np.random.default_rng(shape).normal(0, 0.02, shape), dtype)


def manifests(directory: Path) -> list[dict]:
    """The planes' descriptions a save under `directory` wrote, by leaf."""
    return [json.loads(path.read_text()) for path in directory.rglob(_planes.PLANES_MANIFEST)]


def one_device() -> Mesh:
    return MeshSpec().build(jax.devices()[:1])


LEGACY = {"zstd": ZstdCompression(),
          "blosc": BloscCompression(cname="zstd", clevel=5, shuffle=BloscShuffle.SHUFFLE)}
"""The codecs Dew stored a run's arrays under before planes: zstd over the values, then byte-shuffled."""


def test_a_run_stores_its_arrays_in_planes_and_resumes_one_saved_otherwise_as_it_was_written(tmp_path):
    """A run beside a frozen base stores it in fewer bytes than under either codec Dew stored arrays by
    before, its exponents compressed and its mantissas raw; each step reads back bit for bit, resumed under
    another codec either way, the frozen base stored once a codec (row 19137)."""
    def run(name: str, steps: int, codec=None):
        trainer = Trainer(Weighted(), optax.sgd(0.01), key=jax.random.key(0),
                          checkpoints=Checkpoints(str(tmp_path / name), codec=codec))
        return trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=steps,
                           checkpoint_every=1).variables

    def reads(name: str, step: int, variables) -> None:
        same(Checkpoints(str(tmp_path / name)).restore(None, step)[0]["variables"], variables)

    trained = run("plane", 2)
    reads("plane", 2, trained)
    same(Checkpoints(str(tmp_path / "plane")).variables(step=2, ema=False, on_host=True), trained)
    assert Checkpoints(str(tmp_path / "plane")).stored(2)["variables"]["base"]["w"].shape == (512, 1024)
    [(entry,)] = [manifest.values() for manifest in manifests(tmp_path / "plane" / "frozen")]
    assert entry["compressed"] == {**entry["compressed"], "exp": True, "lo": False}
    size = held(tmp_path / "plane" / "frozen")
    for name, codec in LEGACY.items():
        before = run(name, 2, codec)
        assert size < held(tmp_path / name / "frozen")
        reads(name, 2, before)
        reads(name, 3, run(name, 3))
    switched = run("plane", 3, LEGACY["blosc"])
    assert len(list((tmp_path / "plane" / "frozen").iterdir())) == 2
    assert len(manifests(tmp_path / "plane" / "frozen")) == 1
    reads("plane", 2, trained)
    reads("plane", 3, switched)


@pytest.mark.mesh(devices=2)
def test_split_arrays_of_every_width_read_back_whole_and_split_otherwise(tmp_path):
    """bf16, fp16 and fp32 arrays split over two devices, one all zero, one bf16's values in fp32, one whose
    name holds another's (row 19133: a leaf `weights`' planes were its sibling `weights/exp`), read back bit
    for bit on the host and split the other way (row 17534); a lower plane is compressed where it is worth
    it, and a leaf under the codec's least is stored whole. A cold reader opens each plane store once,
    validating it, which both reads read through (row 19692: a prescan, the item metadata, the exponent's
    metadata and each read opened them)."""
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("fsdp",))
    rows, columns, whole = (NamedSharding(mesh, spec) for spec in (P("fsdp", None), P(None, "fsdp"), P()))
    split = {"bf16": normal(256, 256, dtype=jnp.bfloat16), "fp16": normal(256, 256, dtype=jnp.float16),
             "weights": normal(256, 128), "zeros": jnp.zeros((256, 128)),
             "bf16_in_fp32": normal(256, 128, dtype=jnp.bfloat16).astype(jnp.float32)}
    tree = {**{name: jax.device_put(leaf, rows) for name, leaf in split.items()},
            "weights/exp": jax.device_put(jnp.arange(4.0), whole)}
    checkpoints = Checkpoints(str(tmp_path))
    checkpoints.save(1, tree)
    checkpoints.wait()
    [manifest] = manifests(tmp_path)
    assert len(manifest) == len(split)
    assert {entry["compressed"].get("lo") for entry in manifest.values()} >= {True, False}
    planes = {f"{entry.get('prefix', key)}/{plane}" for key, entry in manifest.items()
              for plane in entry["planes"]}
    opened, real_open = [], ts.open

    def counted(spec, *args, **kwargs):
        stated = spec.to_json() if isinstance(spec, ts.Spec) else spec
        opened.append(stated.get("kvstore", {}).get("path") if isinstance(stated, dict) else None)
        return real_open(spec, *args, **kwargs)

    reopened = Checkpoints(str(tmp_path))
    template = {name: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype,
                                           sharding=columns if leaf.ndim == 2 else whole)
                for name, leaf in tree.items()}
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(ts, "open", counted)
        host, read = reopened.restore(None, 1)[0], reopened.restore(template, 1)[0]
    assert sorted(path for path in opened if path in planes) == sorted(planes), (sorted(planes), opened)
    same(host, tree)
    same(read, tree)
    assert all(read[name].sharding == template[name].sharding for name in tree)


@pytest.mark.parametrize("memory", ["device", "pinned_host"])
def test_a_replicated_arrays_planes_are_split_between_the_hosts_that_hold_it(memory):
    """Two hosts holding one replicated array each write half its rows (row 19135), an array in host memory
    (an optimizer state a host layout keeps there) its half taken on the host, where it lies: no device
    program may slice it (`_planes.host_values`, row 19929)."""
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("fsdp",))
    values = normal(256, 128)
    array = jax.device_put(values, NamedSharding(mesh, P(), memory_kind=memory))
    for host, rows in enumerate((slice(0, 128), slice(128, 256))):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(submesh, "pool_size", lambda: 2)
            mp.setattr(jax, "process_index", lambda host=host: host)
            [(index, part)], chunk = submesh._replica_plane_shards(
                array, replica_id=0, parallel=True, min_slice=1024, host_of=lambda device: device.id)
        assert (index, chunk) == ((rows, slice(None)), (128, 128))
        assert isinstance(part, np.ndarray) == (memory == "pinned_host")
        assert np.array_equal(np.asarray(part), np.asarray(values)[rows])


@pytest.mark.mesh(devices=4)
def test_arrays_larger_than_the_memory_a_transfer_may_hold_move_in_tiles(tmp_path, monkeypatch):
    """Under a limit of 64 KiB a transfer, a 128 KiB array read onto the pinned host and one of four shards
    on four devices (row 19134: they waited for one another) are written and read back whole, their planes'
    descriptions exchanged between processes as JSON; the read's decodes, the bytes it stages on the host at
    the I/O boundary, never hold more than the limit at once, the whole array's in tiles under it (row 19697:
    a whole shard placed unreserved read back as exact)."""
    limit, codec = 64 * 1024, PlaneCodec(min_bytes=16384)
    arrays = {jax.Array: submesh.SubmeshArrays(plane_codec=codec, concurrent_bytes=limit),
              np.ndarray: submesh.PlaneNumpyArrays(concurrent_bytes=limit)}
    registry = ocp.type_handlers.create_type_handler_registry(*(
        (kind, arrays.get(kind) or ocp.type_handlers.get_type_handler(kind))
        for kind in ocp.type_handlers.supported_types()))
    handler = ocp.PyTreeCheckpointHandler(
        type_handler_registry=registry, handler_impl=ocp.BasePyTreeCheckpointHandler(
            save_concurrent_bytes=limit, restore_concurrent_bytes=limit, type_handler_registry=registry))
    alone, four = one_device(), Mesh(np.asarray(jax.devices()[:4]), ("d",))
    tree = {"whole": jax.device_put(normal(128, 256), NamedSharding(alone, P())),
            "split": jax.device_put(normal(64, 256), NamedSharding(four, P("d", None)))}
    with ocp.Checkpointer(handler) as checkpointer, monkeypatch.context() as patched:
        patched.setattr(submesh, "pool_size", lambda: 2)
        patched.setattr(submesh, "from_every_process", lambda value: [json.loads(json.dumps(value)), {}])
        checkpointer.save(str(tmp_path / "step"), args=ocp.args.PyTreeSave(tree))
    onto = {"whole": NamedSharding(alone, P(), memory_kind="pinned_host"), "split": tree["split"].sharding}
    staged, live, decoded = [], [0], _planes._PlaneRead.decoded

    async def decoding(read, index):
        cells = math.prod(len(range(n)[sl]) for sl, n in zip(index, read.shape, strict=True))
        held = read.need(cells * read.dtype.itemsize)
        live[0] += held
        staged.append((held, live[0]))
        try:
            return await decoded(read, index)
        finally:
            live[0] -= held

    with ocp.Checkpointer(handler) as checkpointer, monkeypatch.context() as patched:
        patched.setattr(_planes._PlaneRead, "decoded", decoding)
        read = checkpointer.restore(str(tmp_path / "step"), args=ocp.args.PyTreeRestore(restore_args={
            name: ocp.ArrayRestoreArgs(sharding=sharding) for name, sharding in onto.items()}))
    whole = 3 * tree["whole"].nbytes
    assert whole > limit and len(staged) > 1 + 4 and max(peak for _, peak in staged) <= limit, staged
    same(read, tree)
    assert read["whole"].sharding.memory_kind == "pinned_host"
    # Saved again from host memory, as a host layout keeps an optimizer state (row 19929): its shard sampled
    # and written in chunks under the limit where it lies, no device program over it (`_planes.host_values`),
    # and read back the same.
    with ocp.Checkpointer(handler) as checkpointer:
        checkpointer.save(str(tmp_path / "again"), args=ocp.args.PyTreeSave(read))
    with ocp.Checkpointer(handler) as checkpointer:
        again = checkpointer.restore(str(tmp_path / "again"), args=ocp.args.PyTreeRestore(restore_args={
            name: ocp.ArrayRestoreArgs(sharding=sharding) for name, sharding in onto.items()}))
    same(again, tree)


def damaged_text(step: Path) -> None:
    (step / _planes.PLANES_MANIFEST).write_text("{not valid json")


def another_shape(step: Path) -> None:
    path = step / _planes.PLANES_MANIFEST
    entries = json.loads(path.read_text())
    next(iter(entries.values()))["shape"] = [2, 4]
    path.write_text(json.dumps(entries))


def another_plane(step: Path) -> None:
    """One plane of the array stored anew at another shape than its description's."""
    [entry] = json.loads((step / _planes.PLANES_MANIFEST).read_text()).values()
    parameter = ocp.type_handlers.ParamInfo(name=_planes.plane_storage_name("a", "lo", entry),
                                            parent_dir=epath.Path(step), is_ocdbt_checkpoint=True,
                                            use_zarr3=False)
    written = ocp.type_handlers.get_json_tspec_write(
        parameter, use_ocdbt=True, global_shape=(2, 4), local_shape=(2, 4), dtype=np.dtype(np.uint8))
    context = ts.Context({"cache_pool#ocdbt": {"total_bytes_limit": 0}})
    ts.open(written, create=True, delete_existing=True, context=context).result()[...].write(
        np.zeros((2, 4), np.uint8)).result()


@pytest.mark.parametrize("damage", [damaged_text, another_shape, another_plane])
def test_planes_that_do_not_read_as_described_are_refused_as_damaged(tmp_path, damage):
    """A description that does not parse, or states another shape than the planes hold (row 19176), is
    refused wherever the step is read, by a checkpointer that read it before the damage too, and never read
    as another codec's or cut to it."""
    array = jax.device_put(normal(128, 256), NamedSharding(one_device(), P()))
    warm = Checkpoints(str(tmp_path), codec=PlaneCodec(min_bytes=16384))
    warm.save(1, {"a": array})
    warm.wait()
    assert warm.stored(1)["a"].shape == array.shape
    step = tmp_path / "1" / "default"
    damage(step)
    template = {"a": jax.ShapeDtypeStruct(array.shape, array.dtype, sharding=array.sharding)}
    cold = Checkpoints(str(tmp_path))
    for read in (lambda: warm.stored(1), lambda: cold.stored(1), lambda: cold.restore(None, 1),
                 lambda: cold.restore(template, 1)):
        with pytest.raises(_planes.CorruptPlanesManifest):
            read()
    with ocp.Checkpointer(_handler(SMALL)) as stock, pytest.raises(_planes.CorruptPlanesManifest):
        stock.restore(str(step))


@pytest.mark.parametrize("encoding", ["zigzag", "xor"])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_a_delta_between_any_two_bit_patterns_reads_back(dtype, encoding):
    """The planes an average is stored in beside its weights, by the ZigZag delta of their order-preserving
    integers or the XOR a Dew before stored, give back every edge bit pattern, on the host and the device."""
    kind = np.dtype(f"u{np.dtype(dtype).itemsize}")
    top = 1 << (8 * kind.itemsize - 1)
    bits = np.asarray([0, 1, 2, top, top | 1, top - 1, 2 * top - 1], kind)
    value, beside = (jnp.asarray(side.view(np.dtype(dtype))) for side in (bits, np.roll(bits, 1)))
    planes = _delta_planes(value, beside, encoding)
    for read in (_from_delta_planes(planes, beside, encoding),
                 _from_delta_planes(np.asarray(planes), np.asarray(beside), encoding)):
        np.testing.assert_array_equal(np.asarray(read).view(kind), bits)


TINY = CausalTransformer(vocab_size=16, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                         mlp_features=32, max_seq_len=16, dtype="float32")


def test_a_mapping_keeps_arrays_and_plane_dictionaries_distinct_from_coded_tables(tmp_path):
    """Only an actual coded lookup has a type to restore, wherever it occurs in a user's tree."""
    from dew.nn.kernels.formats import CodedRows, NvFp4

    planes = {"codes": jnp.arange(6).reshape(3, 2).astype(jnp.float8_e4m3fn), "scales": normal(3, 1)}
    bank = NvFp4.quantized(normal(160, 64))
    states = ({"variables": normal(5), "n": jnp.int32(4)},
              {"variables": {"quantization": {"stats": planes}}, "cache": [CodedRows(**planes)], "w": bank})
    with Checkpoints(str(tmp_path)) as checkpoints:
        for step, tree in enumerate(states, 1):
            checkpoints.save(step, tree)
            checkpoints.wait()
            shapes = checkpoints.stored(step)
            recovered, _ = checkpoints.restore(None, step)
            assert jax.tree.structure(shapes) == jax.tree.structure(tree) == jax.tree.structure(recovered)
            same(recovered, tree)

        # Both requests occupy a whole 256-row stage. Only one decodes every row.
        want = jax.eval_shape(lambda: bank)
        read, _ = checkpoints.restore({"w": want}, step)
        np.testing.assert_array_equal(read["w"].codes(), bank.codes())
        with pytest.raises(ValueError):
            checkpoints.restore({"w": dataclasses.replace(want, depth=128)}, step)


def test_a_coded_teacher_restores_through_its_frozen_collection(tmp_path):
    """Distillation holds the teacher's complete variables tree as a collection of its own."""
    from typing import NamedTuple

    from flax import struct

    from dew.objectives import DistillationObjective
    from dew.quantization import coded_tables

    variables = LMObjective(TINY, 7).init(jax.random.key(3))
    coded = coded_tables(variables, sites=("embed_tokens",))
    task = DistillationObjective(LMObjective(TINY, 7, variables=variables),
                                 LMObjective(TINY, 7, variables=coded))
    state = Trainer(task, optax.sgd(0.01), key=0, mesh=one_device()).place()[0]
    with Checkpoints(str(tmp_path)) as checkpoints:
        checkpoints.save(1, state)
        checkpoints.wait()
        teacher = state.variables["teacher"]
        shapes = checkpoints.stored(1)["variables"]["teacher"]
        assert jax.tree.structure(shapes) == jax.tree.structure(teacher)
        for tree in (checkpoints.restore(None, 1)[0]["variables"],
                     checkpoints.variables(ema=False, on_host=True),
                     checkpoints.variables(ema=False, mesh=one_device())):
            jax.tree.map(np.testing.assert_array_equal, tree["teacher"], teacher)

        # Attribute paths on a registered frozen state must survive the read,
        # even though Orbax describes those fields as plain mapping keys.
        @struct.dataclass
        class Stats:
            variance: jax.Array
            mean: jax.Array

        class Lookup(NamedTuple):
            stats: Stats
            table: object

        lookup = Lookup(Stats(normal(3), normal(2)), coded["quantization"]["embed_tokens"]["embedding"])
        variables = {**state.variables, "base": {"lookup": lookup}}
        held = dataclasses.replace(state, step=jnp.int32(2), variables=variables)
        checkpoints.save(2, held)
        checkpoints.wait()
        restored, _ = checkpoints.restore(held, 2)
        jax.tree.map(np.testing.assert_array_equal, restored.variables["base"]["lookup"], lookup)
        # A reader without the dataclass uses mappings. Their iteration order
        # differs from the dataclass's, as do their keys for the same fields.
        for tree in (checkpoints.restore(None, 2)[0]["variables"],
                     checkpoints.variables(ema=False, on_host=True),
                     checkpoints.variables(ema=False, mesh=one_device())):
            plain = tree["base"]["lookup"]
            np.testing.assert_array_equal(plain["stats"]["mean"], lookup.stats.mean)
            np.testing.assert_array_equal(plain["stats"]["variance"], lookup.stats.variance)
            jax.tree.map(np.testing.assert_array_equal, plain["table"], lookup.table)


def test_a_frozen_references_weights_are_stored_once(tmp_path):
    """A preference run's reference (`Objective.ema_is_reference`), the same at every step, is kept in the
    frozen store once, and read back as the state's average and as a model's weights, on the host or placed
    (row 19131)."""
    pairs = [{"chosen": [at, at + 1, at + 2, at + 3], "rejected": [at, at + 1, at + 4, at + 5],
              "chosen_mask": [0, 0, 1, 1], "rejected_mask": [0, 0, 1, 1]} for at in (1, 2)]
    state = Trainer(DPOObjective(TINY, 4, beta=0.5), optax.sgd(0.05), key=jax.random.key(0),
                    mesh=one_device(), checkpoints=Checkpoints(str(tmp_path), keep=Keep(latest=3))).fit(
        windows(pairs, 6, share=True, pairs_a_window=1), steps=3, checkpoint_every=1, log_every=1)
    read = Checkpoints(str(tmp_path))
    assert len({read._custom(step)["frozen"]["ema"]["params"] for step in (1, 2, 3)}) == 1
    assert "ema" not in (read._custom(3).get("deltas") or {}) and "params" in read.stored(3)["ema"]
    for average in (read.restore(None, 3)[0]["ema"], read.restore(state, 3)[0].ema,
                    read.variables(step=3, ema=True, on_host=True),
                    read.variables(step=3, ema=True, on_host=False, mesh=one_device())):
        same(average, state.ema)


KEPT = {"its profiles alone": {"keep": Keep(latest=1)},
        "its model and profiles": {"keep": Keep(latest=1, every=1, weights_only=True)},
        "a local step": {"keep": Keep(latest=1), "local_every": 1}}


@pytest.mark.parametrize("kept", KEPT)
def test_chained_profiles_read_back_from_every_step_and_tier_that_holds_them(tmp_path, kept):
    """A run of planes saved at every step, its buffers donated, keeps its EMA profiles as a chain of deltas,
    the first alone whole (row 17534): the last step, on the run's directory or its local tier alone, gives
    its state back on the host and placed, and an earlier one, kept for its profiles or its model beside them
    (row 19175), its profiles at the shapes they had. A bf16 template takes the fp32 chain rounded once, and
    a later profile read alone, or beside the updates (row 19132), is decoded through those before it."""
    local = {"local_directory": str(tmp_path / "local")} if "local_every" in KEPT[kept] else {}

    def opened() -> Checkpoints:
        return Checkpoints(str(tmp_path / "run"), codec=SMALL, **{**KEPT[kept], **local})

    batch = {"text": np.arange(1, 9, dtype=np.int32) + np.arange(2, dtype=np.int32)[:, None]}
    state = Trainer(LMObjective(TINY, 7, ema_decay=0.9), OptimConfig(
        optimizer=AdamW(), lr=1e-3, ema_profiles=(0.05, 0.1, 0.2)), key=jax.random.key(1), mesh=one_device(),
        checkpoints=opened()).fit(batch, steps=3, checkpoint_every=10 if local else 1, log_every=1,
                                  checkpoint_final=not local)
    assert isinstance(state.opt_state, PowerProfilesState)
    read, profiles = opened(), state.opt_state.averages
    assert read.latest == 3
    assert manifests(tmp_path / ("local" if local else "run")) and (read.committed() == []) == bool(local)
    host, placed = read.restore(None, 3)[0], read.restore(state, 3)[0]
    same((host["variables"], host["ema"], host["opt_state"]["averages"]),
         (state.variables, state.ema, profiles))
    same((placed.variables, placed.opt_state), (state.variables, state.opt_state))

    def narrow(tree):
        return jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16) if leaf.dtype == jnp.float32 else leaf,
                            tree)

    def shapes(tree, dtype=None):
        return jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(leaf.shape, dtype or leaf.dtype, sharding=leaf.sharding)
            if leaf.dtype == jnp.float32 else leaf, tree)

    halved = read.restore(shapes(state, jnp.bfloat16), 3)[0]
    assert isinstance(halved, TrainState) and isinstance(halved.opt_state, PowerProfilesState)
    same(halved.opt_state.averages, narrow(profiles))
    if local:
        return
    last = shapes(profiles[2], jnp.bfloat16)
    for beside in ({}, {"updates": state.opt_state.updates}):
        part = read.restore({"opt_state": {**beside, "averages": ({}, {}, last)}}, 3)[0]["opt_state"]
        assert tuple(part["averages"][:2]) == ({}, {})
        same((part["averages"][2], [part[name] for name in beside]),
             (narrow(profiles[2]), list(beside.values())))
    assert np.all(np.isfinite(np.asarray(jax.tree.leaves(read.posthoc_ema(0.08, step=3))[0])))
    earlier = read.restore_profiles(1)
    assert set(read._payloads(1)) == ({"profiles"} if kept == "its profiles alone" else {"model", "profiles"})
    assert len(earlier) == 3
    if kept == "its model and profiles":
        stored = read.stored(1)["opt_state"]["averages"]
        assert [(leaf.shape, leaf.dtype) for leaf in jax.tree.leaves(stored)] == [
            (leaf.shape, leaf.dtype) for leaf in jax.tree.leaves(earlier)]
        for step in (read.restore(None, 1)[0], read.restore(
                {"variables": state.variables, "opt_state": {"averages": profiles}}, 1)[0]):
            same(step["opt_state"]["averages"], earlier)


def test_a_save_returns_before_its_planes_are_split(tmp_path):
    """The arrays off the device, a save hands their splitting to the background and returns (row 19136)."""
    array, split = normal(256, 256), _planes.split_planes
    returned, entered = threading.Event(), threading.Event()

    def waiting(part):
        if part.size == array.size:  # Its codec is chosen by a sample, split before the save returns.
            entered.set()
            assert returned.wait(timeout=10.0)
        return split(part)

    checkpoints = Checkpoints(str(tmp_path), codec=PlaneCodec(min_bytes=16384, sample_bytes=4096))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_planes, "split_planes", waiting)
        checkpoints.save(1, {"a": array})
        assert entered.wait(timeout=10.0)
        returned.set()
        checkpoints.wait()
    same(Checkpoints(str(tmp_path)).restore(None, 1)[0], {"a": array})


@pytest.mark.parametrize(("named", "kind"), [
    (None, PlaneCodec), ("plane", PlaneCodec), ("blosc", BloscCompression), ("zstd", ZstdCompression)])
def test_a_runs_config_names_its_codec_and_a_stock_one_reads_without_dew(tmp_path, named, kind):
    """`TrainerConfig.checkpoint_codec`, planes by default (row 19138); a step stored under a stock codec is
    read by Orbax alone."""
    config = TrainerConfig() if named is None else TrainerConfig(checkpoint_codec=named)
    checkpoints, array = config.checkpoints("run", str(tmp_path)), normal(128, 256)
    assert isinstance(checkpoints.codec, kind)
    checkpoints.save(1, {"a": array})
    checkpoints.wait()
    assert bool(manifests(tmp_path)) == (kind is PlaneCodec)
    if kind is not PlaneCodec:
        with ocp.Checkpointer(ocp.PyTreeCheckpointHandler()) as stock:
            same(stock.restore(str(tmp_path / "1" / "default")), {"a": array})
