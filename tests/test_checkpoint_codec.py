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
from affine_run import BATCH, Counting, Regression
from orbax.checkpoint._src.serialization.types import BloscCompression, BloscShuffle, ZstdCompression

from dew.checkpoints import Checkpoints
from dew.data.dataset import Loader
from dew.training import Trainer


class Weighted(Regression):
    """The affine regression beside a frozen base of two mebibytes of normal values, which the frozen store
    keeps, as a LoRA run's base."""

    def fresh_variables(self, key, held):
        base = jax.random.normal(jax.random.key(1), (512, 1024), jnp.float32)
        return {**super().fresh_variables(key, held), "base": {"w": base}}


class Zstd(Checkpoints):
    """Checkpoints storing their arrays as Dew stored them before byte shuffling: zstd over the values."""

    codec = ZstdCompression()


class BloscByteShuf(Checkpoints):
    """Previous Dew default: Blosc byte-shuffle + Zstd-5."""

    codec = BloscCompression(cname="zstd", clevel=5, shuffle=BloscShuffle.SHUFFLE)


def held(directory: Path) -> int:
    """The bytes of every file under `directory`."""
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def same(read, expected) -> None:
    for mine, theirs in zip(jax.tree.leaves(read), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))


def test_a_run_stores_its_arrays_byte_shuffled_and_resumes_one_saved_under_zstd_as_it_was_written(tmp_path):
    """Two runs of a regression beside a frozen base: one stored under legacy zstd / blosc-zstd5, one under
    the default `PlaneCodec`, whose frozen store writes `_planes` and takes fewer bytes for the same values,
    each step read back bit for bit; and a default checkpointer resumes the legacy runs and saves the next
    step under `PlaneCodec`, reading back bit for bit too."""
    def run(checkpoints, steps):
        trainer = Trainer(Weighted(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints)
        return trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=steps,
                           checkpoint_every=1)

    old, blosc_dir, new = tmp_path / "zstd", tmp_path / "blosc5", tmp_path / "plane"
    under_zstd = run(Zstd(str(old)), 2)
    under_blosc = run(BloscByteShuf(str(blosc_dir)), 2)
    under_plane = run(Checkpoints(str(new)), 2)
    assert held(new / "frozen") < held(old / "frozen")
    assert held(new / "frozen") < held(blosc_dir / "frozen")
    plane_manifests = list((new / "frozen").rglob("_planes"))
    assert plane_manifests, "PlaneCodec should write _planes manifest for >= 64 KiB frozen base"
    manifest = json.loads(plane_manifests[0].read_text())
    entry = next(iter(manifest.values()))
    assert entry["format"] == "zipnn_v1" and entry["compressed"]["exp"] is True
    assert entry["compressed"]["lo"] is False
    same(Checkpoints(str(new)).restore(None, 2)[0]["variables"], under_plane.variables)
    same(Checkpoints(str(new)).variables(step=2, ema=False, on_host=True), under_plane.variables)
    assert Checkpoints(str(new)).stored(2)["variables"]["base"]["w"].shape == (512, 1024)
    # Row 19137: switching an existing PlaneCodec run to explicit Blosc writes a distinct Blosc frozen entry.
    switched = Checkpoints(str(new), codec=BloscCompression(cname="zstd", clevel=1))
    under_switched = run(switched, 3)
    frozen_dirs = sorted(p.name for p in (new / "frozen").iterdir())
    assert len(frozen_dirs) == 2 and any(d.endswith("-planes") for d in frozen_dirs)
    blosc_entry = next(d for d in frozen_dirs if not d.endswith("-planes"))
    assert not (new / "frozen" / blosc_entry / "_planes").exists()
    same(Checkpoints(str(new)).restore(None, 2)[0]["variables"], under_plane.variables)
    same(Checkpoints(str(new)).restore(None, 3)[0]["variables"], under_switched.variables)
    same(Checkpoints(str(blosc_dir)).restore(None, 2)[0]["variables"], under_blosc.variables)
    resumed = Checkpoints(str(old))
    same(resumed.restore(None, 2)[0]["variables"], under_zstd.variables)
    continued = run(resumed, 3)
    same(Checkpoints(str(old)).restore(None, 3)[0]["variables"], continued.variables)


@pytest.mark.mesh(devices=2)
def test_plane_codec_roundtrips_sharded_mixed_dtypes_and_reshards_on_restore(tmp_path):
    """Row 17534: `PlaneCodec` roundtrips bf16, fp16, fp32, all-zero, and bf16-in-fp32 arrays bit-exact
    across sharded FSDP saves, host restores, resharded restores, and local checkpoints. A cold reader opens
    each plane store once, validating it, and its host read and resharded restore read through that
    descriptor (row 19692: a prescan, the item metadata, the exponent's metadata and each read opened
    them)."""
    import tensorstore as ts
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    devs = jax.devices()[:2]
    mesh = Mesh(np.asarray(devs), ("fsdp",))
    sh_row = NamedSharding(mesh, P("fsdp", None))
    sh_col = NamedSharding(mesh, P(None, "fsdp"))
    rng = np.random.default_rng(17534)
    raw_bf16 = jnp.asarray(rng.normal(0, 0.02, (256, 256)), jnp.bfloat16)
    raw_fp16 = jnp.asarray(rng.normal(0, 0.02, (256, 256)), jnp.float16)
    raw_fp32 = jnp.asarray(rng.normal(0, 0.02, (256, 128)), jnp.float32)
    zero_opt = jnp.zeros((256, 128), jnp.float32)
    bf16_in_fp32 = raw_bf16[:, :128].astype(jnp.float32)
    tree = {
        "bf16": jax.device_put(raw_bf16, sh_row),
        "fp16": jax.device_put(raw_fp16, sh_row),
        "fp32": jax.device_put(raw_fp32, sh_row),
        "zeros": jax.device_put(zero_opt, sh_row),
        "bf16_in_fp32": jax.device_put(bf16_in_fp32, sh_row),
        "small": jax.device_put(jnp.asarray([1.0, 2.0, 3.0, 4.0], jnp.float32), NamedSharding(mesh, P())),
    }
    ckpt = Checkpoints(str(tmp_path / "sharded"))
    ckpt.save(1, tree)
    ckpt.wait()
    manifest = json.loads(next((tmp_path / "sharded").rglob("_planes")).read_text())
    by_name = {json.dumps(v): v for v in manifest.values()}
    assert len(manifest) == 5, manifest.keys()
    # All-zero and bf16-in-fp32 leaves have compressible lower planes; random fp32 bypasses Zstd on lo.
    assert any(v["compressed"].get("lo") is True for v in by_name.values())
    assert any(v["compressed"].get("lo") is False for v in by_name.values())

    planes = {f"{desc.get('prefix', key)}/{plane}" for key, desc in manifest.items()
              for plane in desc["planes"]}
    opened: list[str] = []
    real_open = ts.open

    def counted(spec, *args, **kwargs):
        stated = spec.to_json() if isinstance(spec, ts.Spec) else spec
        opened.append(stated.get("kvstore", {}).get("path") if isinstance(stated, dict) else None)
        return real_open(spec, *args, **kwargs)

    reopened = Checkpoints(str(tmp_path / "sharded"))
    rep = NamedSharding(mesh, P())
    reshard_template = {
        k: jax.ShapeDtypeStruct(v.shape, v.dtype, sharding=sh_col if v.ndim == 2 else rep)
        for k, v in tree.items()
    }
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(ts, "open", counted)
        host_read, _ = reopened.restore(None, 1)
        resharded, _ = reopened.restore(reshard_template, 1)
    assert sorted(path for path in opened if path in planes) == sorted(planes), (sorted(planes), opened)
    for k, orig in tree.items():
        np.testing.assert_array_equal(np.asarray(host_read[k]), np.asarray(orig))
    for k, orig in tree.items():
        assert resharded[k].sharding == reshard_template[k].sharding
        np.testing.assert_array_equal(np.asarray(resharded[k]), np.asarray(orig))
    # Row 19135: `_replica_plane_shards` splits replicated arrays across replica hosts into disjoint chunks.
    from dew.checkpoints import submesh

    rep_arr = jax.device_put(raw_fp32, rep)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(submesh, "pool_size", lambda: 2)
        mp.setattr(jax, "process_index", lambda: 0)
        r0, c0 = submesh._replica_plane_shards(
            rep_arr, replica_id=0, parallel=True, min_slice=1024, host_of=lambda dev: dev.id)
        mp.setattr(jax, "process_index", lambda: 1)
        r1, c1 = submesh._replica_plane_shards(
            rep_arr, replica_id=0, parallel=True, min_slice=1024, host_of=lambda dev: dev.id)
    assert c0 == c1 == (128, 128) and len(r0) == 1 and len(r1) == 1
    assert r0[0][0] == (slice(0, 128), slice(None)) and r1[0][0] == (slice(128, 256), slice(None))


def test_zigzag_deltas_rl_frozen_reference_and_chained_profiles_roundtrip_bit_exact(tmp_path):
    """Row 17534: order-preserving float-int ZigZag EMA deltas roundtrip every IEEE-754 edge bit pattern
    and keep legacy XOR readable; frozen RL references (`Objective.ema_is_reference`) deduplicate into
    `FROZEN_STORE` once across steps; and post-hoc EMA profiles chain ZigZag deltas across `averages[1:]`
    while keeping `averages[0]` standalone for projected `PROFILES`-only restores."""
    from dew.checkpoints import Keep
    from dew.checkpoints._state_trees import _delta_planes, _from_delta_planes
    from dew.data.preferences import windows
    from dew.nn.backbones import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.objectives.rl.preference import DPOObjective
    from dew.optim import AdamW, OptimConfig, PowerProfilesState
    from dew.training import MeshSpec

    mesh1 = MeshSpec().build(jax.devices()[:1])

    # 1. Exhaustive IEEE-754 edge bit patterns for ZigZag delta roundtrip across bf16, fp16, fp32.
    for dtype, ukind in ((jnp.bfloat16, np.uint16), (jnp.float16, np.uint16), (jnp.float32, np.uint32)):
        bits_a = np.asarray([0, 1, 2, (1 << (8 * ukind().itemsize - 1)),
                             (1 << (8 * ukind().itemsize - 1)) | 1,
                             (1 << (8 * ukind().itemsize - 1)) - 1,
                             (1 << (8 * ukind().itemsize)) - 1], dtype=ukind)
        bits_b = np.roll(bits_a, 1)
        arr_a = jnp.asarray(bits_a.view(np.dtype(dtype)))
        arr_b = jnp.asarray(bits_b.view(np.dtype(dtype)))
        for enc in ("zigzag", "xor"):
            planes = _delta_planes(arr_a, arr_b, enc)
            got_jax = _from_delta_planes(planes, arr_b, enc)
            got_np = _from_delta_planes(np.asarray(planes), np.asarray(arr_b), enc)
            np.testing.assert_array_equal(np.asarray(got_jax).view(ukind), bits_a)
            np.testing.assert_array_equal(np.asarray(got_np).view(ukind), bits_a)

    # 2. Frozen RL reference (`DPOObjective.ema_is_reference=True`) deduplicates `ema['params']` once.
    model = CausalTransformer(vocab_size=16, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                              mlp_features=32, max_seq_len=16, dtype="float32")
    held_pairs = [
        {"chosen": [1, 2, 3, 4], "rejected": [1, 2, 5, 6],
         "chosen_mask": [0, 0, 1, 1], "rejected_mask": [0, 0, 1, 1]},
        {"chosen": [2, 3, 4, 5], "rejected": [2, 3, 6, 7],
         "chosen_mask": [0, 0, 1, 1], "rejected_mask": [0, 0, 1, 1]},
    ]
    dpo_batch = windows(held_pairs, 6, share=True, pairs_a_window=1)
    dpo_dir = tmp_path / "dpo"
    dpo_ckpt = Checkpoints(str(dpo_dir), keep=Keep(latest=3))
    dpo_state = Trainer(
        DPOObjective(model, 4, beta=0.5), optax.sgd(0.05), key=jax.random.key(0),
        mesh=mesh1, checkpoints=dpo_ckpt,
    ).fit(dpo_batch, steps=3, checkpoint_every=1, log_every=1)
    reopened = Checkpoints(str(dpo_dir))
    digests = [reopened._custom(s)["frozen"]["ema"]["params"] for s in (1, 2, 3)]
    assert len(set(digests)) == 1
    assert "ema" not in (reopened._custom(3).get("deltas") or {})
    assert "ema" in reopened.stored(3) and "params" in reopened.stored(3)["ema"]
    same(reopened.restore(None, 3)[0]["ema"], dpo_state.ema)
    same(reopened.restore(dpo_state, 3)[0].ema, dpo_state.ema)
    # Row 19131: frozen-only EMA resolves cleanly for both host and placed `variables(ema=True)`.
    same(reopened.variables(step=3, ema=True, on_host=True), dpo_state.ema)
    same(reopened.variables(step=3, ema=True, on_host=False, mesh=mesh1), dpo_state.ema)

    # 3. Chained ZigZag deltas on `PowerProfilesState.averages[1:]` with `averages[0]` standalone.
    lm_batch = {"text": np.asarray([[1, 2, 3, 4, 5, 6, 7, 8], [2, 3, 4, 5, 6, 7, 8, 9]], np.int32)}
    prof_dir = tmp_path / "profiles"
    prof_ckpt = Checkpoints(str(prof_dir), keep=Keep(latest=1))
    prof_tr = Trainer(
        LMObjective(model, 7, ema_decay=0.9),
        OptimConfig(optimizer=AdamW(), lr=1e-3, ema_profiles=(0.05, 0.1, 0.2)),
        key=jax.random.key(1), mesh=mesh1, checkpoints=prof_ckpt,
    )
    prof_state = prof_tr.fit(lm_batch, steps=3, checkpoint_every=1, log_every=1)
    p_open = Checkpoints(str(prof_dir))
    custom3 = p_open._custom(3)
    assert custom3.get("delta_encoding") == "zigzag"
    assert set(custom3.get("profile_deltas") or {}) == {"1", "2"}
    assert p_open._payloads(1) == ("profiles",)
    profs1 = p_open.restore_profiles(1)
    assert len(profs1) == 3
    assert isinstance(prof_state.opt_state, PowerProfilesState)
    same(p_open.restore(None, 3)[0]["opt_state"]["averages"], prof_state.opt_state.averages)
    same(p_open.restore(prof_state, 3)[0].opt_state, prof_state.opt_state)
    same(p_open.restore(None, 3)[0]["ema"], prof_state.ema)
    assert np.all(np.isfinite(np.asarray(jax.tree.leaves(p_open.posthoc_ema(0.08, step=3))[0])))
    _check_codec_review_contracts(tmp_path, model, mesh1, lm_batch, prof_state, p_open, same)


def _check_codec_review_contracts(tmp_path, model, mesh1, lm_batch, prof_state, p_open, same) -> None:
    """Verify Row 17534 review fixes: BF16 template decoding FP32 profile chains, local-tier profile
    reopen, and selective later-slot profile ancestor expansion."""
    from dew.checkpoints import Checkpoints, Keep
    from dew.objectives.lm import LMObjective
    from dew.optim import AdamW, OptimConfig, PowerProfilesState
    from dew.training import Trainer

    # 1. FP32 chained profiles restored into a BF16 template decode in FP32 before casting to BF16.
    bf16_tpl = jax.tree.map(
        lambda a: jax.ShapeDtypeStruct(a.shape, jnp.bfloat16, sharding=a.sharding)
        if isinstance(a, jax.Array) and a.dtype == jnp.float32 else a,
        prof_state,
    )
    bf16_restored, _ = p_open.restore(bf16_tpl, 3)
    assert isinstance(bf16_restored.opt_state, PowerProfilesState)
    assert isinstance(prof_state.opt_state, PowerProfilesState)
    for got_avg, ref_avg in zip(bf16_restored.opt_state.averages, prof_state.opt_state.averages, strict=True):
        expected_avg = jax.tree.map(
            lambda a: a.astype(jnp.bfloat16) if a.dtype == jnp.float32 else a, ref_avg)
        same(got_avg, expected_avg)

    # 2. Local tier (`save_local`) records `profiles.at` so local reopen decodes chained profiles cleanly.
    loc_dur, loc_dir = tmp_path / "loc_prof_dur", tmp_path / "loc_prof_local"
    loc_ckpt = Checkpoints(str(loc_dur), local_directory=str(loc_dir), local_every=1, keep=Keep(latest=1))
    loc_state = Trainer(
        LMObjective(model, 7, ema_decay=0.9),
        OptimConfig(optimizer=AdamW(), lr=1e-3, ema_profiles=(0.05, 0.1, 0.2)),
        key=jax.random.key(2), mesh=mesh1, checkpoints=loc_ckpt,
    ).fit(lm_batch, steps=2, checkpoint_every=10, checkpoint_final=False, log_every=1)
    assert isinstance(loc_state.opt_state, PowerProfilesState)
    loc_reopened = Checkpoints(str(loc_dur), local_directory=str(loc_dir), local_every=1)
    same(loc_reopened.restore(loc_state, 2)[0].opt_state, loc_state.opt_state)
    same(loc_reopened.restore(None, 2)[0]["opt_state"]["averages"], loc_state.opt_state.averages)

    # 3. Selective restore of ONLY a later profile slot (`averages[2]`, omitting earlier slots and casting
    # FP32 -> BF16) expands its predecessor chain in stored dtype, decodes, and returns only requested keys.
    avg2_leaf_key, avg2_ref = next(iter(jax.tree_util.tree_flatten_with_path(
        prof_state.opt_state.averages[2])[0]))
    selective_avg2: dict = {}
    cur_slot = selective_avg2
    for kp in avg2_leaf_key[:-1]:
        assert isinstance(kp, jax.tree_util.DictKey)
        cur_slot[kp.key] = {}
        cur_slot = cur_slot[kp.key]
    last_kp = avg2_leaf_key[-1]
    assert isinstance(last_kp, jax.tree_util.DictKey)
    cur_slot[last_kp.key] = jax.ShapeDtypeStruct(
        avg2_ref.shape, jnp.bfloat16, sharding=avg2_ref.sharding)
    sel_tpl = {"opt_state": {"averages": ({}, {}, selective_avg2)}}
    sel_got, _ = p_open.restore(sel_tpl, 3)
    assert sel_got["opt_state"]["averages"][0] == {} and sel_got["opt_state"]["averages"][1] == {}
    sel_leaf = jax.tree.leaves(sel_got["opt_state"]["averages"][2])[0]
    np.testing.assert_array_equal(np.asarray(sel_leaf), np.asarray(avg2_ref.astype(jnp.bfloat16)))
    # Row 19132: partial restore combining `opt_state.updates` + `averages[2]` rejoins `PROFILES` by node.
    upd_ref = prof_state.opt_state.updates
    sel_both_tpl = {"opt_state": {
        "updates": jax.ShapeDtypeStruct(upd_ref.shape, upd_ref.dtype, sharding=upd_ref.sharding),
        "averages": ({}, {}, selective_avg2),
    }}
    sel_both, _ = p_open.restore(sel_both_tpl, 3)
    np.testing.assert_array_equal(np.asarray(sel_both["opt_state"]["updates"]), np.asarray(upd_ref))
    sel_both_leaf = jax.tree.leaves(sel_both["opt_state"]["averages"][2])[0]
    np.testing.assert_array_equal(np.asarray(sel_both_leaf), np.asarray(avg2_ref.astype(jnp.bfloat16)))
    _check_plane_codec_limits_and_public_api(tmp_path, model, mesh1, lm_batch, same)


def _check_plane_codec_limits_and_public_api(tmp_path, model, mesh1, lm_batch, same) -> None:
    """Verify chunked `byte_limiter` save/restore bounds, pinned-host placement, multi-process JSON keys,
    `CorruptPlanesManifest`, donated `checkpoint_every=1` safety, and public `Checkpoints(codec=...)`."""
    import json

    import orbax.checkpoint as ocp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.checkpoints import PlaneCodec, _planes, submesh
    from dew.checkpoints._handlers import _handler

    # 4. `PlaneCodec` saves & restores >=64 KiB tensors directly onto `pinned_host` under a tight byte
    # limiter smaller than 1x tensor size (proving chunked write+read reservations and single-loop safety),
    # round-trips string leaf keys across JSON `from_every_process`, and runs donated `checkpoint_every=1`.
    big = jax.device_put(
        jnp.asarray(np.random.default_rng(77).normal(size=(128, 256)).astype(np.float32)),
        NamedSharding(mesh1, P()),
    )
    tight_bytes = 64 * 1024  # smaller than `big`'s 128 KiB (and 3x = 384 KiB), forcing chunked transfers
    tight_types = ocp.type_handlers.create_type_handler_registry(*(
        (kind, submesh.SubmeshArrays(plane_codec=PlaneCodec(min_bytes=16384), concurrent_bytes=tight_bytes)
         if kind is jax.Array
         else submesh.PlaneNumpyArrays(concurrent_bytes=tight_bytes) if kind is np.ndarray
         else ocp.type_handlers.get_type_handler(kind))
        for kind in ocp.type_handlers.supported_types()))
    tight_handler = ocp.PyTreeCheckpointHandler(
        type_handler_registry=tight_types,
        handler_impl=ocp.BasePyTreeCheckpointHandler(
            save_concurrent_bytes=tight_bytes, restore_concurrent_bytes=tight_bytes,
            type_handler_registry=tight_types))
    big_dir = tmp_path / "big_planes"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(submesh, "pool_size", lambda: 2)
        mp.setattr(submesh, "from_every_process", lambda val: [json.loads(json.dumps(val)), {}])
        with ocp.Checkpointer(tight_handler) as ckpt:
            ckpt.save(str(big_dir / "s1"), args=ocp.args.PyTreeSave({"a": big, "b": big * 2.0}))
    host_sh = NamedSharding(mesh1, P(), memory_kind="pinned_host")
    with ocp.Checkpointer(tight_handler) as ckpt:
        got_host = ckpt.restore(
            str(big_dir / "s1"),
            args=ocp.args.PyTreeRestore(restore_args={
                "a": ocp.ArrayRestoreArgs(sharding=host_sh),
                "b": ocp.ArrayRestoreArgs(sharding=host_sh),
            }),
        )
    assert got_host["a"].sharding.memory_kind == "pinned_host"
    assert got_host["b"].sharding.memory_kind == "pinned_host"
    np.testing.assert_array_equal(np.asarray(got_host["a"]), np.asarray(big))
    np.testing.assert_array_equal(np.asarray(got_host["b"]), np.asarray(big * 2.0))

    # 5. Corrupt `_planes` manifest raises `CorruptPlanesManifest` (never silent legacy fallback).
    (big_dir / "s1" / _planes.PLANES_MANIFEST).write_text("{not valid json")
    with ocp.Checkpointer(_handler(PlaneCodec(min_bytes=16384))) as ckpt, pytest.raises(
            _planes.CorruptPlanesManifest):
        ckpt.restore(str(big_dir / "s1"))

    # 6. Rows 19133, 19135, 19136, 19138, 19139: namespaced plane storage beside `weights/exp`, replica-
    # parallel fragment planning, async background splitting, donated plane-path LM save, and TrainerConfig.
    _check_namespace_replica_async_donated_and_config(tmp_path, model, mesh1, lm_batch, big, same)


def _check_namespace_replica_async_donated_and_config(tmp_path, model, mesh1, lm_batch, big, same) -> None:
    """Verify Train 2018 fix-forwards 19133/19136/19138/19139."""
    import json
    import threading

    import orbax.checkpoint as ocp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from orbax.checkpoint._src.serialization.types import BloscCompression

    from dew.checkpoints import Checkpoints, Keep, PlaneCodec, _planes
    from dew.config.trainer import TrainerConfig
    from dew.objectives.lm import LMObjective
    from dew.optim import AdamW, OptimConfig
    from dew.training import Trainer

    # Row 19133: plane leaf `weights` does not collide with ordinary sibling leaf `weights/exp`.
    ns_dir = tmp_path / "ns_collision"
    ns_ckpt = Checkpoints(str(ns_dir), codec=PlaneCodec(min_bytes=16384))
    sibling = jnp.arange(8, dtype=jnp.float32)
    ns_ckpt.save(1, {"weights": big, "weights/exp": sibling})
    ns_ckpt.wait()
    ns_manifest = json.loads((ns_dir / "1" / "default" / _planes.PLANES_MANIFEST).read_text())
    ns_entry = next(iter(ns_manifest.values()))
    assert ns_entry["prefix"].startswith(f"{_planes.PLANE_NAMESPACE}/"), ns_entry
    ns_read, _ = Checkpoints(str(ns_dir)).restore(None, 1)
    np.testing.assert_array_equal(np.asarray(ns_read["weights"]), np.asarray(big))
    np.testing.assert_array_equal(np.asarray(ns_read["weights/exp"]), np.asarray(sibling))

    # Row 19136: async save returns before background `split_planes` finishes while D2H is complete.
    big_async = jax.device_put(
        jnp.asarray(np.random.default_rng(78).normal(size=(256, 256)).astype(np.float32)),
        NamedSharding(mesh1, P()),
    )
    gate, entered = threading.Event(), threading.Event()
    real_split = _planes.split_planes

    def _gated_split(arr):
        if arr.size == big_async.size:
            entered.set()
            assert gate.wait(timeout=10.0)
        return real_split(arr)

    async_dir = tmp_path / "async_bg"
    async_ckpt = Checkpoints(str(async_dir), codec=PlaneCodec(min_bytes=16384, sample_bytes=4096))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_planes, "split_planes", _gated_split)
        async_ckpt.save(1, {"a": big_async})
        assert not gate.is_set()
        assert entered.wait(timeout=10.0)
        gate.set()
        async_ckpt.wait()
    np.testing.assert_array_equal(np.asarray(Checkpoints(str(async_dir)).restore(None, 1)[0]["a"]),
                                  np.asarray(big_async))

    # Row 19138: donated LM fixture actually exercises the plane writer (`_planes` manifest present).
    donated_dir = tmp_path / "donated_planes"
    donated_ckpt = Checkpoints(str(donated_dir), keep=Keep(latest=2), codec=PlaneCodec(min_bytes=256))
    donated_state = Trainer(
        LMObjective(model, 7), OptimConfig(optimizer=AdamW(), lr=1e-3),
        key=jax.random.key(3), mesh=mesh1, checkpoints=donated_ckpt,
    ).fit(lm_batch, steps=3, checkpoint_every=1, log_every=1)
    donated_manifest = json.loads((donated_dir / "3" / "model" / _planes.PLANES_MANIFEST).read_text())
    assert donated_manifest, "donated LM fixture must write plane-encoded model leaves"
    same(Checkpoints(str(donated_dir)).restore(donated_state, 3)[0].variables, donated_state.variables)

    # Row 19138: `TrainerConfig.checkpoint_codec` exposes `"plane"`, `"blosc"`, and `"zstd"`.
    cfg_dir = tmp_path / "cfg_blosc"
    stock_ckpt = TrainerConfig(checkpoint_codec="blosc").checkpoints("run", str(cfg_dir))
    assert isinstance(stock_ckpt.codec, BloscCompression)
    zstd_ckpt = TrainerConfig(checkpoint_codec="zstd").checkpoints("run", str(tmp_path / "cfg_z"))
    assert isinstance(zstd_ckpt.codec, ZstdCompression)
    assert isinstance(TrainerConfig(checkpoint_codec="plane").checkpoints(
        "run", str(tmp_path / "cfg_p")).codec, PlaneCodec)
    assert isinstance(TrainerConfig().checkpoints("run", str(tmp_path / "cfg_d")).codec, PlaneCodec)
    stock_ckpt.save(1, {"a": big})
    stock_ckpt.wait()
    assert not (cfg_dir / "1" / "default" / _planes.PLANES_MANIFEST).exists()
    with ocp.Checkpointer(ocp.PyTreeCheckpointHandler()) as stock:
        read_stock = stock.restore(str(cfg_dir / "1" / "default"))
    np.testing.assert_array_equal(np.asarray(read_stock["a"]), np.asarray(big))
    _check_tight_four_shard_and_local_planes(tmp_path, model, mesh1, lm_batch, same)
    _check_aged_profiles_and_manifest_domain_validation(tmp_path, model, mesh1, lm_batch, big, same)


def _check_tight_four_shard_and_local_planes(tmp_path, model, mesh1, lm_batch, same) -> None:
    """Verify Row 19134 (4 distinct local shards under a tight 64 KiB restore limiter never deadlock and
    stage oversized shards in bounded tiles) and Row 19176 (cold local-tier Zarr v3 plane restore)."""
    import orbax.checkpoint as ocp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.checkpoints import Checkpoints, PlaneCodec, _planes, submesh

    mesh4 = jax.sharding.Mesh(np.asarray(jax.devices()[:4]), ("d",))
    sh4 = NamedSharding(mesh4, P("d", None))
    sharded4 = jax.device_put(
        jnp.asarray(np.random.default_rng(19134).normal(size=(64, 256)).astype(np.float32)), sh4)
    tight4_types = ocp.type_handlers.create_type_handler_registry(*(
        (kind, submesh.SubmeshArrays(plane_codec=PlaneCodec(min_bytes=16384), concurrent_bytes=64 * 1024)
         if kind is jax.Array
         else submesh.PlaneNumpyArrays(concurrent_bytes=64 * 1024) if kind is np.ndarray
         else ocp.type_handlers.get_type_handler(kind))
        for kind in ocp.type_handlers.supported_types()))
    tight4_h = ocp.PyTreeCheckpointHandler(
        type_handler_registry=tight4_types,
        handler_impl=ocp.BasePyTreeCheckpointHandler(
            save_concurrent_bytes=64 * 1024, restore_concurrent_bytes=64 * 1024,
            type_handler_registry=tight4_types))
    sh4_dir = tmp_path / "sh4_tight"
    with ocp.Checkpointer(tight4_h) as ckpt:
        ckpt.save(str(sh4_dir / "s1"), args=ocp.args.PyTreeSave({"x": sharded4}))
    with ocp.Checkpointer(tight4_h) as ckpt:
        got4 = ckpt.restore(
            str(sh4_dir / "s1"),
            args=ocp.args.PyTreeRestore(restore_args={"x": ocp.ArrayRestoreArgs(sharding=sh4)}),
        )
    np.testing.assert_array_equal(np.asarray(got4["x"]), np.asarray(sharded4))
    # A run's local tier (Zarr v3) holds its planes, read back cold by a run that resumes from it alone.
    from dew.objectives.lm import LMObjective

    def local_run() -> Trainer:
        return Trainer(LMObjective(model, 7), optax.sgd(0.1), key=jax.random.key(2), mesh=mesh1,
                       checkpoints=Checkpoints(str(tmp_path / "local_pers"),
                                               local_directory=str(tmp_path / "local_tier"), local_every=1,
                                               codec=PlaneCodec(min_bytes=512)))

    local_state = local_run().fit(lm_batch, steps=2, log_every=1, checkpoint_every=10, checkpoint_final=False)
    reopened = local_run().checkpoints
    assert reopened.latest == 2 and reopened.committed() == []
    assert any((tmp_path / "local_tier").rglob(_planes.PLANES_MANIFEST))
    same(reopened.restore(local_state, 2)[0].variables, local_state.variables)


def _check_aged_profiles_and_manifest_domain_validation(
    tmp_path, model, mesh1, lm_batch, big, same,
) -> None:
    """Verify Audit 19175 (aged-out `MODEL + PROFILES` without `RESUME`) and 19176 (manifest/sibling
    Zarr plane domain disagreement rejected as `CorruptPlanesManifest`)."""
    import json

    import orbax.checkpoint as ocp
    import tensorstore as ts
    from etils import epath
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.checkpoints import Checkpoints, Keep, PlaneCodec, _planes
    from dew.checkpoints._handlers import _handler
    from dew.objectives.lm import LMObjective
    from dew.optim import AdamW, OptimConfig, PowerProfilesState
    from dew.training import Trainer

    # Row 19175: `Keep(latest=1, every=1, weights_only=True)` retains `MODEL + PROFILES` on step 1 after
    # removing `RESUME`; `stored(1)`, host `restore(None, 1)`, and placed `restore(tpl, 1)` all decode
    # chained profile deltas and report logical float shapes rather than physical uint8 delta planes.
    aged_dir = tmp_path / "aged_profiles"
    aged_ckpt = Checkpoints(str(aged_dir), keep=Keep(latest=1, every=1, weights_only=True))
    aged_state = Trainer(
        LMObjective(model, 7, ema_decay=0.9),
        OptimConfig(optimizer=AdamW(), lr=1e-3, ema_profiles=(0.05, 0.1, 0.2)),
        key=jax.random.key(4), mesh=mesh1, checkpoints=aged_ckpt,
    ).fit(lm_batch, steps=2, checkpoint_every=1, log_every=1)
    assert isinstance(aged_state.opt_state, PowerProfilesState)
    aged_open = Checkpoints(str(aged_dir))
    assert set(aged_open._payloads(1)) == {"model", "profiles"}
    ref_profs = aged_open.restore_profiles(1)
    stored1 = aged_open.stored(1)
    for got_meta, ref_avg in zip(stored1["opt_state"]["averages"], ref_profs, strict=True):
        for g_leaf, r_leaf in zip(jax.tree.leaves(got_meta), jax.tree.leaves(ref_avg), strict=True):
            assert g_leaf.shape == r_leaf.shape and g_leaf.dtype == r_leaf.dtype
    host1, _ = aged_open.restore(None, 1)
    same(host1["opt_state"]["averages"], ref_profs)
    placed_tpl = {
        "variables": aged_state.variables,
        "opt_state": {"averages": aged_state.opt_state.averages},
    }
    placed1, _ = aged_open.restore(placed_tpl, 1)
    same(placed1["opt_state"]["averages"], ref_profs)

    # Row 19176: smaller conflicting manifest shape or disagreeing sibling plane domain raises
    # `CorruptPlanesManifest` across `stored()`, host restore, and placed restore (never truncates).
    dom_dir = tmp_path / "domain_mismatch"
    dom_ckpt = Checkpoints(str(dom_dir), codec=PlaneCodec(min_bytes=16384))
    dom_ckpt.save(1, {"a": big})
    dom_ckpt.wait()
    # One instance read before each edit (`warm`) re-validates its read rather than serve the shapes it held.
    warm = Checkpoints(str(dom_dir))
    assert warm.stored(1)["a"].shape == big.shape
    manifest_path = dom_dir / "1" / "default" / _planes.PLANES_MANIFEST
    orig_manifest = json.loads(manifest_path.read_text())
    shrunk = json.loads(json.dumps(orig_manifest))
    entry = next(iter(shrunk.values()))
    entry["shape"] = [2, 4]
    manifest_path.write_text(json.dumps(shrunk))
    for reading in (warm, Checkpoints(str(dom_dir))):
        with pytest.raises(_planes.CorruptPlanesManifest):
            reading.stored(1)
    with pytest.raises(_planes.CorruptPlanesManifest):
        Checkpoints(str(dom_dir)).restore(None, 1)
    placed_a = {"a": jax.ShapeDtypeStruct(big.shape, big.dtype, sharding=NamedSharding(mesh1, P()))}
    with pytest.raises(_planes.CorruptPlanesManifest):
        Checkpoints(str(dom_dir)).restore(placed_a, 1)
    # Restore manifest, then corrupt one sibling plane (`lo`) to a smaller Zarr domain shape.
    manifest_path.write_text(json.dumps(orig_manifest))
    orig_entry = next(iter(orig_manifest.values()))
    lo_path = _planes.plane_storage_name("a", "lo", orig_entry)
    lo_param = ocp.type_handlers.ParamInfo(
        name=lo_path, parent_dir=epath.Path(dom_dir / "1" / "default"),
        is_ocdbt_checkpoint=True, use_zarr3=False)
    ts_spec = ocp.type_handlers.get_json_tspec_write(
        lo_param, use_ocdbt=True, global_shape=(2, 4), local_shape=(2, 4), dtype=np.dtype(np.uint8))
    ts_ctx = ts.Context({"cache_pool#ocdbt": {"total_bytes_limit": 0}})
    ts.open(ts_spec, create=True, delete_existing=True, context=ts_ctx).result()[...].write(
        np.zeros((2, 4), dtype=np.uint8)).result()
    for reading in (warm, Checkpoints(str(dom_dir))):
        with pytest.raises(_planes.CorruptPlanesManifest):
            reading.stored(1)
    with pytest.raises(_planes.CorruptPlanesManifest):
        Checkpoints(str(dom_dir)).restore(None, 1)
    with pytest.raises(_planes.CorruptPlanesManifest):
        Checkpoints(str(dom_dir)).restore(placed_a, 1)
    with ocp.Checkpointer(_handler(PlaneCodec(min_bytes=16384))) as ckpt, pytest.raises(
            _planes.CorruptPlanesManifest):
        ckpt.restore(str(dom_dir / "1" / "default"))
