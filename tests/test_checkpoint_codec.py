"""The codec a run's checkpoints store their arrays in (`dew.checkpoints.CODEC`): ZipNN-class `rotl1`
exponent-plane Zstd-1 with adaptive raw mantissa bypass (`PlaneCodec`), ZigZag EMA/profile deltas, RL
frozen reference deduplication, and transparent reading of legacy Zstd/Blosc checkpoints."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import tensorstore as ts
from affine_run import BATCH, Counting, Regression
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from orbax.checkpoint._src.serialization.types import BloscCompression, BloscShuffle, ZstdCompression

from dew.checkpoints import Checkpoints, Keep, PlaneCodec, _planes
from dew.data.dataset import Loader
from dew.nn.backbones import CausalTransformer
from dew.objectives.lm import LMObjective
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


TINY = CausalTransformer(vocab_size=16, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                         mlp_features=32, max_seq_len=16, dtype="float32")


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
    saving = opened()
    state = Trainer(LMObjective(TINY, 7, ema_decay=0.9), OptimConfig(
        optimizer=AdamW(), lr=1e-3, ema_profiles=(0.05, 0.1, 0.2)), key=jax.random.key(1), mesh=one_device(),
        checkpoints=saving).fit(batch, steps=3, checkpoint_every=10 if local else 1, log_every=1,
                                checkpoint_final=not local)
    saving.close()  # Its last cut of the earlier steps, which runs on behind the fit, has ended.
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
