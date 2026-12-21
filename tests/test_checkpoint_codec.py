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
    same(Checkpoints(str(blosc_dir)).restore(None, 2)[0]["variables"], under_blosc.variables)
    resumed = Checkpoints(str(old))
    same(resumed.restore(None, 2)[0]["variables"], under_zstd.variables)
    continued = run(resumed, 3)
    same(Checkpoints(str(old)).restore(None, 3)[0]["variables"], continued.variables)


@pytest.mark.mesh(devices=2)
def test_plane_codec_roundtrips_sharded_mixed_dtypes_and_reshards_on_restore(tmp_path):
    """Row 17534: `PlaneCodec` roundtrips bf16, fp16, fp32, all-zero, and bf16-in-fp32 arrays bit-exact
    across sharded FSDP saves, host restores, resharded restores, and local checkpoints."""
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

    reopened = Checkpoints(str(tmp_path / "sharded"))
    host_read, _ = reopened.restore(None, 1)
    for k, orig in tree.items():
        np.testing.assert_array_equal(np.asarray(host_read[k]), np.asarray(orig))
    rep = NamedSharding(mesh, P())
    reshard_template = {
        k: jax.ShapeDtypeStruct(v.shape, v.dtype, sharding=sh_col if v.ndim == 2 else rep)
        for k, v in tree.items()
    }
    resharded, _ = reopened.restore(reshard_template, 1)
    for k, orig in tree.items():
        assert resharded[k].sharding == reshard_template[k].sharding
        np.testing.assert_array_equal(np.asarray(resharded[k]), np.asarray(orig))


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
    _check_plane_codec_limits_and_public_api(tmp_path, model, mesh1, lm_batch, same)


def _check_plane_codec_limits_and_public_api(tmp_path, model, mesh1, lm_batch, same) -> None:
    """Verify chunked `byte_limiter` save/restore bounds, pinned-host placement, multi-process JSON keys,
    `CorruptPlanesManifest`, donated `checkpoint_every=1` safety, and public `Checkpoints(codec=...)`."""
    import json

    import orbax.checkpoint as ocp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from orbax.checkpoint._src.serialization.types import BloscCompression

    from dew.checkpoints import Checkpoints, Keep, PlaneCodec, _planes, submesh
    from dew.checkpoints._handlers import _handler
    from dew.objectives.lm import LMObjective
    from dew.optim import AdamW, OptimConfig
    from dew.training import Trainer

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

    # 6. Public `Checkpoints(..., codec=PlaneCodec(min_bytes=16384))` finishes D2H before returning so
    # consecutive donated LM steps with `checkpoint_every=1` succeed, and `codec=BloscCompression(...)`
    # keeps >=64 KiB tensors readable directly by stock Orbax.
    donated_dir = tmp_path / "donated_planes"
    donated_ckpt = Checkpoints(str(donated_dir), keep=Keep(latest=2), codec=PlaneCodec(min_bytes=16384))
    donated_state = Trainer(
        LMObjective(model, 7), OptimConfig(optimizer=AdamW(), lr=1e-3),
        key=jax.random.key(3), mesh=mesh1, checkpoints=donated_ckpt,
    ).fit(lm_batch, steps=3, checkpoint_every=1, log_every=1)
    same(Checkpoints(str(donated_dir)).restore(donated_state, 3)[0].variables, donated_state.variables)

    stock_dir = tmp_path / "stock_blosc"
    stock_ckpt = Checkpoints(str(stock_dir), codec=BloscCompression(cname="zstd", clevel=1))
    stock_ckpt.save(1, {"a": big})
    stock_ckpt.wait()
    assert not (stock_dir / "1" / "default" / _planes.PLANES_MANIFEST).exists()
    with ocp.Checkpointer(ocp.PyTreeCheckpointHandler()) as stock:
        read_stock = stock.restore(str(stock_dir / "1" / "default"))
    np.testing.assert_array_equal(np.asarray(read_stock["a"]), np.asarray(big))
