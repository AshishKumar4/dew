"""dew.nn.kernels.tuning's picks in Dew's own JSON: every launch a step traces, its op, its arguments and
its timings, written and read back equal, through tokamax's public API alone."""

import dataclasses
import functools
import gc
import itertools
import json
import os
import subprocess
import sys
import weakref
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tokamax
from jax._src import mesh as mesh_lib
from reference_error import assert_computes_the_oracle
from tuned import recorded

from dew import _cache
from dew.nn.kernels import generation, norm_swiglu, tuning
from dew.nn.kernels.templates import attention, report
from dew.nn.precision import Numerics
from dew.telemetry import compiles


def stored(launches: list) -> list:
    """`launches` written as JSON as the picks store writes each (`tuning._launch_json`), and read
    back."""
    return [tuning._launch(json.loads(json.dumps(tuning._launch_json(ba)))) for ba in launches]


def test_a_steps_launches_and_their_timings_round_trip_through_dews_json():
    """Each launch of a norm seam and SwiGLU step, written as JSON as the picks store writes it
    (`_launch_json`, `dumps_picks`) and read back (`_launch`, `_read`), is the same op at the same key,
    with its configs' times; tokamax's own BoundArguments key them, so a read launch looks its pick up
    as a traced one does."""
    from test_tuning import operands, step

    keyed = recorded(step(), *operands(15))
    assert keyed
    again = stored(keyed)
    assert [(ba.op, ba.autotuning_cache_key) for ba in again] == [
        (tuning._identity(ba.op), ba.autotuning_cache_key) for ba in keyed]
    timing = tokamax.BenchmarkData(compile_time_ms=1.0, lower_time_ms=2.0, evaluation_times_ms=(3.0, 4.0),
                                   metadata={})
    picks = [(ba, tuning.Timings({ba.heuristics_config: timing})) for ba in keyed]
    kind = jax.devices()[0].device_kind
    entries = json.loads(tuning.dumps_picks(kind, picks))["data"]
    read = tuning._keyed([(tuning._launch(entry), tuning._timings(entry["timings"])) for entry in entries])
    assert set(read) == {(tuning._identity(ba.op), ba.autotuning_cache_key) for ba in keyed}
    for (op, _), (ba, timings) in read.items():
        [config] = timings
        assert config == ba.heuristics_config and timings.fastest_config == config
        assert timings[config] == timing
        assert isinstance(op, (norm_swiglu.RmsForward, norm_swiglu.RmsBackward, norm_swiglu.SwigluForward,
                               norm_swiglu.SwigluBackward))


@pytest.mark.parametrize("packed", ["window", "nvfp4", "ternary"])
def test_a_packed_launchs_matrix_and_its_timings_round_trip_through_dews_json(packed):
    """A packed matrix's launch on an H100 (a bfloat16 window's and a ternary one's named, an NVFP4 matrix's
    on its declared route), its matrix's form digest a static field of its bound argument (row 13700):
    written as the picks store writes it (`dumps_picks`: the digest as hex) and read back, the same op at the
    same key, its config's timing kept, the digest the same bytes (train 1393's review: bytes had no JSON
    form, and storing any packed launch's timings raised)."""
    from dew.nn.kernels import formats, gemm

    rng = np.random.default_rng(13700)
    weights = jnp.asarray(rng.normal(size=(512, 128)) / 8, jnp.bfloat16)
    rows = jnp.asarray(rng.normal(size=(16, 512)), jnp.bfloat16)
    matrix = {"window": formats.Bf16Window.of, "nvfp4": formats.NvFp4.quantized,
              "ternary": formats.TernaryWeights.of}[packed](weights)
    product = {"window": gemm.window_product, "nvfp4": gemm.nvfp4_product,
               "ternary": gemm.ternary_weight_product}[packed]
    # A word-packed matrix's template launch is named (its unforced route refuses it unmeasured).
    named = {} if packed == "nvfp4" else {"grouped_matmul": "mosaic"}

    def traced(rows):
        return product(rows, matrix, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed("sm90"), generation.chosen(**named):
        # The launches whose bound matrix carries the form digest (a static field of its type).
        keyed = [ba for ba in recorded(traced, rows)
                 if any(getattr(value, "form", None) == matrix.form for value in ba.arguments.values())]
        assert keyed, packed
        timing = _timed(3.0)
        configs = {(tuning._identity(ba.op), ba.autotuning_cache_key): ba.heuristics_config for ba in keyed}
        picks = [(ba, tuning.Timings({ba.heuristics_config: timing})) for ba in keyed]
        entries = json.loads(tuning.dumps_picks(jax.devices()[0].device_kind, picks))["data"]
    read = tuning._keyed([(tuning._launch(entry), tuning._timings(entry["timings"])) for entry in entries])
    assert set(read) == set(configs)
    for key, (ba, timings) in read.items():
        assert timings[configs[key]] == timing
        assert any(getattr(value, "form", None) == matrix.form for value in ba.arguments.values()), ba


def _norm_launch_and_two_configs():
    """A norm launch of `test_tuning`'s step, its derived config and another of its space."""
    from test_tuning import operands, step

    ba = next(ba for ba in recorded(step(), *operands(15)) if len(ba.autotuning_configs) > 1)
    other = next(config for config in ba.autotuning_configs if config != ba.heuristics_config)
    return ba, ba.heuristics_config, other


def _timed(ms):
    return tokamax.BenchmarkData(compile_time_ms=0.0, lower_time_ms=0.0, evaluation_times_ms=(ms,),
                                 metadata={})


def _merged_pick(kind: str, ba, timings: tuning.Timings) -> None:
    """`ba` measured at `timings` merged into the store of GPUs of `kind`, its entry as `tune` makes it."""
    tuning._store(kind, {tuning._launch_key(ba): (tuning._described(ba), timings)})


def test_a_pick_measured_under_another_jax_is_not_read(tmp_path, monkeypatch):
    """Picks persist per device, shape and JAX version (bible §6): Pallas lowers a kernel in jax itself,
    which a release moves without jaxlib, so a launch measured under another jax is read by none here,
    kept in its own jax's store for its own checkout, and measured anew here into this jax's, which holds
    no copy of the other's (row 3837: one store for every jax kept each fork's copy, parsed by every read)."""
    # The store's own path (its jax's file), moved under `tmp_path`, not the suite's cache.
    cache, picks_path = _cache, _cache.kernel_picks_path
    monkeypatch.setattr(cache, "kernel_picks_path", lambda kind: str(
        tmp_path / Path(picks_path(kind)).relative_to(cache.default_compilation_cache_dir())))
    ba, derived, other = _norm_launch_and_two_configs()
    with monkeypatch.context() as patched:
        patched.setattr(jax, "__version__", "0.0.0.other")
        _merged_pick("gpu", ba, tuning.Timings({derived: _timed(2.0), other: _timed(1.0)}))
        theirs = _cache.kernel_picks_path("gpu")
    assert tuning._read(_cache.kernel_picks_path("gpu")) == ({}, [])
    _merged_pick("gpu", ba, tuning.Timings({derived: _timed(2.0), other: _timed(1.0)}))
    read, foreign = tuning._read(_cache.kernel_picks_path("gpu"))
    assert len(read) == 1 and foreign == []
    with monkeypatch.context() as patched:
        patched.setattr(jax, "__version__", "0.0.0.other")
        assert len(tuning._read(theirs)[0]) == 1


@pytest.mark.parametrize(("readable", "listed"), [(False, False), (True, False), (True, True)],
                         ids=["another-checkouts-timings", "readable-timings", "unhashable-argument"])
def test_a_stored_entry_of_another_checkouts_arguments_is_kept_beside_a_readable_one(tmp_path, monkeypatch,
                                                                                    readable, listed):
    """A store holding a readable launch beside an entry whose arguments are no launch a key reads here (a
    rank-zero row operand, or a list where its epsilon was), its timings another checkout's or readable, its
    derived config its fastest: the readable launch read and the other kept as it is (`_read`), never keyed
    past its refusal, and no gap read of it (`gaps`)."""
    monkeypatch.setattr(_cache, "kernel_picks_path", lambda kind: str(tmp_path / f"{kind}.json"))
    ba, derived, _ = _norm_launch_and_two_configs()
    [entry] = json.loads(tuning.dumps_picks("gpu", [(ba, tuning.Timings({derived: _timed(1.0)}))]))["data"]
    row = next(name for name in entry["arguments"] if name in ba.op.ROWS)
    changed = {"epsilon": [1e-6]} if listed else {row: tuning.encoded(jax.ShapeDtypeStruct((), jnp.float32))}
    other = {**entry, "arguments": {**entry["arguments"], **changed}}
    if not readable:
        other["timings"] = "another checkout's"
    path = tmp_path / "gpu.json"
    path.write_text(json.dumps({"device_kind": "gpu", "data": [entry, other]}))
    read, foreign = tuning._read(str(path))
    assert list(read) == [tuning._launch_key(tuning._launch(entry))] and foreign == [other]
    assert tuning.gaps("gpu") == []


def _held_picks(monkeypatch, tmp_path, ba, picks: dict) -> None:
    """`picks`, each GPU model's timings, the ones tokamax's cache holds for `ba` (`get_autotuning_cache`)
    for this test alone, every other model none, and no store read (each at `tmp_path`, empty)."""
    monkeypatch.setattr(_cache, "kernel_picks_path", lambda kind: str(tmp_path / f"{kind}.json"))
    for kind in {jax.devices("cpu")[0].device_kind, *picks}:
        cache = ba.op.get_autotuning_cache(kind)
        if kind in picks:
            monkeypatch.setitem(cache, ba.autotuning_cache_key, picks[kind])
        else:
            monkeypatch.delitem(cache, ba.autotuning_cache_key, raising=False)


def _abstractly(mesh: jax.sharding.AbstractMesh) -> tuning.Placement:
    """A launch's placement traced under the abstract `mesh` alone (`tuning.Placement`), no concrete one."""
    return tuning.Placement(mesh, mesh_lib.empty_concrete_mesh)


def test_a_measured_derived_forward_reports_no_spurious_tuning_win(tmp_path, monkeypatch):
    """The measured knob has no machine-dependent emission mode; its timing still belongs to the
    derived program on this GPU. A genuinely faster different tile remains a measurable gap."""
    from dew.nn.kernels.templates import attention_mosaic

    monkeypatch.setattr(_cache, "kernel_picks_path", lambda kind: str(tmp_path / f"{kind}.json"))
    q = jax.ShapeDtypeStruct((1, 640, 4, 128), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 640, 2, 128), jnp.bfloat16)
    spans = attention.spans(640, 640, 1, causal=True)
    target = generation.gpu_target("NVIDIA GH200 480GB")
    with generation.assumed(target):
        op, args = attention_mosaic._forward_call(q, k, k, spans, None, scale=None, natural=False)
        ba = op.keyed(op.bind(*args, interpret=False, residuals=attention.Kept.NONE))
        derived = op.tuning_config(ba.heuristics_config)
        other = next(config for config in ba.autotuning_configs if config != derived)
        _merged_pick(target.device_kind, ba, tuning.Timings({derived: _timed(1.0)}))
        assert tuning.gaps(target.device_kind) == []
        _merged_pick(target.device_kind, ba, tuning.Timings({derived: _timed(2.0), other: _timed(1.0)}))
        [gap] = tuning.gaps(target.device_kind)
        assert gap.derived == derived and gap.picked == other and gap.gain == 2.0


def test_persisted_hook_timings_belong_to_each_live_program_at_its_candidate_tile(tmp_path, monkeypatch):
    """Hooks that agree at the 16-row lookup probe can disagree in legality or work on a real 64-row
    tile. Only the measured program can use its timing, at every placement of the grouped launch."""
    from dew.nn.kernels import tuning_evidence
    from dew.nn.kernels.templates import attention_mosaic
    from dew.nn.kernels.templates.hooks import Hook, Side

    monkeypatch.setattr(_cache, "kernel_picks_path", lambda kind: str(tmp_path / f"{kind}.json"))
    q = jnp.zeros((1, 128, 2, 256), jnp.bfloat16)
    k, spans = q[:, :, :1], attention.spans(128, 128, 1, causal=True)
    target = generation.gpu_target("sm90")
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))

    def observe(activation):
        def gate(out, side):
            if out.shape[0] != 64 or activation is None:
                return out.T.reshape(out.shape) + side
            return out * activation(side)

        hooks = attention.Hooks(output=Hook(gate, (Side(q, attention.Kind.OUTPUT),)))
        op, args = attention_mosaic._forward_call(q, k, k, spans, hooks, scale=None, natural=False)
        own = op.bind(*args, interpret=False, residuals=attention.Kept.NONE)
        key = op.keyed(own)
        return tuning.Observed(op, key, None, own, None, tuning.Placement.current(),
                               tuning_evidence.admission(op, tuning._live_bucket(op, key), own))

    with generation.assumed(target), jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, target)):
        measured, rebuilt, different, unchunked = map(observe, (jnp.tanh, jnp.tanh, jnp.sin, None))
        wide = next(tile for tile in measured.admission.programs if isinstance(tile, attention_mosaic.Tiles)
                    and tile.block_k == 128 and tile.columns is None)
        assert wide not in measured.keyed.autotuning_configs and wide not in unchunked.admission.programs
        assert measured.admission.programs.keys() == different.admission.programs.keys()
        assert len({tuning._distinct_key(c) for c in (measured, different, unchunked)}) == 1
        completed = rebuilt.op.completed(rebuilt.arguments, wide)
        signature = measured.admission.programs[wide]
        timing = dataclasses.replace(_timed(1.0), metadata={"program": signature})
        _merged_pick(target.device_kind, measured.keyed, tuning.Timings({wide: timing}))
        [(key, (_, saved))] = tuning._read(_cache.kernel_picks_path(target.device_kind))[0].items()
        assert key == tuning._launch_key(rebuilt.keyed)
        _held_picks(monkeypatch, tmp_path, rebuilt.keyed, {target.device_kind: saved})
        with tuning.reading():
            assert rebuilt.op.taken(rebuilt.arguments) == completed
            assert different.op.taken(different.arguments) != completed
        assert tuning._settle([measured, rebuilt], measurer=None) == 0
        assert tuning._effective(rebuilt) == completed
        op = measured.op
        if not isinstance(op, attention_mosaic.MosaicForward):
            raise TypeError(op)
        needed = op.staged_bytes(measured.arguments, wide, target)
        constrained = dataclasses.replace(target, shared_limit=needed - 1)

    with (generation.assumed(constrained),
          jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, constrained))):
        limited = observe(jnp.tanh)
        assert wide not in limited.admission.programs

    # Each failure is independent, even when two programs have the very same set of candidate configs.
    for incompatible in (limited, unchunked, different):
        _held_picks(monkeypatch, tmp_path, rebuilt.keyed, {target.device_kind: saved})
        assert tuning._settle([rebuilt, incompatible], measurer=None) == 1
        assert tuning._effective(rebuilt) is None

    # Displacement is allowed: A→B→A must miss rather than use B's distinct program at the same config.
    other_time = dataclasses.replace(_timed(1.0), metadata={"program": different.admission.programs[wide]})
    key = tuning._launch_key(different.keyed)
    replacement = tuning.Timings({wide: other_time})
    tuning._store(target.device_kind, {key: (tuning._description(different), replacement)})
    [(_, (_, saved_b))] = tuning._read(_cache.kernel_picks_path(target.device_kind))[0].items()
    _held_picks(monkeypatch, tmp_path, rebuilt.keyed, {target.device_kind: saved_b})
    with tuning._placed_in(rebuilt.placed), tuning.reading():
        assert different.op.taken(different.arguments) == completed
        assert rebuilt.op.taken(rebuilt.arguments) != completed

    unverified = tuning.Timings({wide: _timed(1.0)})
    _held_picks(monkeypatch, tmp_path, rebuilt.keyed, {target.device_kind: unverified})
    with tuning._placed_in(rebuilt.placed), tuning.reading():
        assert rebuilt.op.taken(rebuilt.arguments) != completed


def test_a_nested_record_keeps_only_evidence_but_its_measuring_run_can_replay():
    from dew.algebra import fusion
    from dew.nn.kernels import tuning_evidence
    from dew.nn.kernels.templates import attention_mosaic
    from dew.nn.kernels.templates.hooks import Hook, Side

    q = jnp.zeros((1, 8, 2, 64), jnp.bfloat16)
    k = q[:, :, :1]
    v = jnp.ones_like(k)
    gate = jnp.full_like(q, 0.5)
    spans = attention.spans(8, 8, 1, causal=True)

    def hooked(out, side):
        return out * (side if jax.config.jax_threefry_partitionable else -side)

    def run(q, k, v, g):
        hooks = attention.Hooks(output=Hook(hooked, (Side(g, attention.Kind.OUTPUT),)))
        return attention_mosaic.forward(q, k, v, spans, hooks, interpret=True)

    target = generation.gpu_target("sm90")
    with generation.assumed(target), tuning.reading(), tuning_evidence.measuring(target):
        with jax.threefry_partitionable(new_val=True), tuning.seen() as found:
            _, record = fusion.recorded(lambda: jax.make_jaxpr(run)(q, k, v, gate))
            record.replay()
        call = next(c for c in found if isinstance(c.op, attention_mosaic.MosaicForward) and not c.op.scaled)
        digest = call.admission.programs[call.config]
        replays = tuning_evidence.bound_replays(call.admission)
        with jax.threefry_partitionable(new_val=False):
            def executed(config):
                return jax.jit(replays[config])(q, k, v, spans.start, spans.end, gate)[0]
            compiled = tuning._candidate_compiles(call.op, call.keyed, [call], executed)
            value = compiled[call.config].result()
        np.testing.assert_array_equal(np.asarray(value), np.full(q.shape, 0.5))
    assert tuning_evidence.replay(digest) is None


def test_a_pick_is_read_for_the_gpu_its_launch_traced_for(tmp_path, monkeypatch):
    """A launch's pick read once its trace has ended, under the mesh it traced in (`tuning._placed_in`,
    `Observed.placed`), as tokamax reads it: the A100's pick under an abstract A100's mesh, where this
    process's default device (its CPU, whatever GPU the host holds) holds none."""
    ba, derived, other = _norm_launch_and_two_configs()
    a100 = generation.gpu_target("sm80").device_kind
    _held_picks(monkeypatch, tmp_path, ba, {a100: tuning.Timings({derived: _timed(2.0), other: _timed(1.0)})})
    placed = _abstractly(generation.gpu_mesh(
        jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,)), "sm80"))
    with jax.default_device(jax.devices("cpu")[0]):
        with tuning._placed_in(placed):
            assert tuning._pick(ba.op, ba).fastest_config == other
        assert tuning._pick(ba.op, ba) is None


@pytest.mark.parametrize("caller", ["abstract-of-another-size", "concrete-cpu"])
def test_a_pick_is_read_under_its_launchs_mesh_whatever_its_callers_mesh(tmp_path, monkeypatch, caller):
    """A launch traced under a one-device A100 mesh has its pick read and its target taken under it
    (`tuning._placed_in`) whatever mesh its caller holds: one of another size (`tune` within a two-device
    `jax.set_mesh`, lowering for one), which JAX refuses to swap a mesh for, or a concrete CPU mesh, whose
    devices `generation.placed_device` would read first: the A100 its device and its pick read."""
    ba, derived, other = _norm_launch_and_two_configs()
    a100 = generation.gpu_target("sm80").device_kind
    _held_picks(monkeypatch, tmp_path, ba, {a100: tuning.Timings({derived: _timed(2.0), other: _timed(1.0)})})
    placed = _abstractly(generation.gpu_mesh(
        jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,)), "sm80"))
    if caller == "concrete-cpu":
        held = jax.set_mesh(jax.make_mesh((1,), ("data",), devices=jax.devices("cpu")[:1],
                                          axis_types=(jax.sharding.AxisType.Explicit,)))
    else:
        held = jax.sharding.use_abstract_mesh(
            jax.sharding.AbstractMesh((2,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,)))
    with held, tuning._placed_in(placed):
        assert generation.placed_device().device_kind == a100
        assert tuning._pick(ba.op, ba).fastest_config == other


def test_a_launch_traced_under_no_mesh_reads_the_default_devices_pick_under_any_callers(tmp_path,
                                                                                       monkeypatch):
    """A launch traced under no mesh (its recorded mesh empty) has its pick read for the default device
    (`tuning._placed_in`), though its caller holds an A100's mesh: the default device's pick (this
    process's CPU, apart from the A100's whatever GPU the host holds), not the A100's."""
    ba, derived, other = _norm_launch_and_two_configs()
    host = jax.devices("cpu")[0]
    _held_picks(monkeypatch, tmp_path, ba, {
        generation.gpu_target("sm80").device_kind: tuning.Timings({derived: _timed(2.0), other: _timed(1.0)}),
        host.device_kind: tuning.Timings({derived: _timed(1.0), other: _timed(2.0)})})
    a100 = generation.gpu_mesh(jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,)),
                               "sm80")
    empty = _abstractly(jax.sharding.AbstractMesh((), ()))
    with jax.default_device(host), jax.sharding.use_abstract_mesh(a100), tuning._placed_in(empty):
        assert tuning._mesh_kind(tuning.Placement.current()) == host.device_kind
        assert tuning._pick(ba.op, ba).fastest_config == derived


def test_a_launch_traced_on_a_concrete_mesh_is_settled_on_its_devices():
    """A launch traced under a concrete mesh (`jax.set_mesh`: a run on its own GPUs) is settled at it
    (`tuning._placed_in`): its devices the ones the target's facts are read from
    (`generation.placed_devices`), as its derivation read them (an RTX 4080's 76 multiprocessors, where its
    catalog model states 58), not its abstract mesh's alone, whatever mesh its caller holds; its model their
    kind (`tuning._mesh_kind`)."""
    devices = jax.devices("cpu")[:1]
    mesh = jax.make_mesh((1,), ("data",), devices=devices, axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.set_mesh(mesh):
        placed = tuning.Placement.current()
    a100 = generation.gpu_mesh(jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,)),
                               "sm80")
    with jax.sharding.use_abstract_mesh(a100), tuning._placed_in(placed):
        assert generation.placed_devices() == devices
        current = tuning.Placement.current()
        assert tuning._mesh_kind(current) == devices[0].device_kind == tuning._mesh_kind(placed)


def test_a_steps_launches_are_one_gpus_where_their_meshes_name_one_model():
    """The GPU model a lowering's reached launches key their picks by (`tuning._one_kind` of their
    placements): two meshes of one GPU model, its axes typed otherwise (a region making them explicit), are
    that model's; an A100's beside an H100's are refused, and none is none."""
    def placed(name, axis_type):
        return _abstractly(generation.gpu_mesh(jax.make_mesh((1,), ("data",), axis_types=(axis_type,)), name))

    explicit = placed("sm80", jax.sharding.AxisType.Explicit)
    auto = placed("sm80", jax.sharding.AxisType.Auto)
    assert explicit != auto
    assert tuning._one_kind([explicit, auto]) == generation.gpu_target("sm80").device_kind
    assert tuning._one_kind([]) is None
    with pytest.raises(ValueError):
        tuning._one_kind([explicit, placed("sm90", jax.sharding.AxisType.Explicit)])


def test_a_launch_whose_derived_config_lost_names_its_gap(tmp_path, monkeypatch):
    """The tuner's picks feed a maintainer report (bible §6): each stored launch whose fastest config is
    not its derived one names the launch, its derived config and the pick, and their times; a launch
    whose derived config won names none."""
    monkeypatch.setattr(_cache, "kernel_picks_path", lambda kind: str(tmp_path / f"{kind}.json"))
    ba, derived, other = _norm_launch_and_two_configs()
    _merged_pick("gpu", ba, tuning.Timings({derived: _timed(3.0), other: _timed(2.0)}))
    [gap] = tuning.gaps("gpu")
    assert (gap.derived, gap.picked, gap.derived_ms, gap.picked_ms) == (derived, other, 3.0, 2.0)
    assert gap.gain == 1.5 and gap.key == str(dict(ba.autotuning_cache_key))
    _merged_pick("gpu", ba, tuning.Timings({derived: _timed(1.0), other: _timed(2.0)}))
    assert tuning.gaps("gpu") == []


def test_a_timing_mapping_takes_its_fastest_run_and_drops_its_failures():
    def timed(ms):
        return tokamax.BenchmarkData(compile_time_ms=0.0, lower_time_ms=0.0, evaluation_times_ms=(ms,),
                                     metadata={})

    fast, slow = timed(1.0), timed(2.0)
    timings = tuning.Timings({"a": slow, "b": fast, "c": ValueError("past the GPU's shared memory")})
    assert timings.fastest_config == "b"
    assert dict(timings.prune_errors()) == {"a": slow, "b": fast}
    assert dict(timings.prune()) == {"b": fast}


def test_a_launch_of_numpy_descriptors_keys_and_round_trips_as_jaxs():
    """The gated delta rule unpacked passes its chunk and span descriptors as NumPy arrays; each launch,
    recorded as the tuner records it while the rule traces (`tuning.seen`), keys them as shapes and
    dtypes (`KernelOp.keyed`), as it does JAX's arrays, so its launches round-trip through Dew's JSON
    as every other's."""
    import jax.numpy as jnp

    from dew.nn.kernels import fla_gdn

    q = jax.ShapeDtypeStruct((1, 64, 1, 64), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, 64, 2, 64), jnp.bfloat16)
    g = jax.ShapeDtypeStruct((1, 64, 2), jnp.float32)
    beta = jax.ShapeDtypeStruct((1, 64, 2), jnp.bfloat16)
    h0 = jax.ShapeDtypeStruct((1, 2, 64, 64), jnp.float32)
    with tuning.seen() as found:
        jax.make_jaxpr(lambda *args: fla_gdn.chunk_gated_delta_rule(*args, None, 0.125, 64,
                                                                    interpret=True))(q, q, v, g, beta, h0)
    # The rule's launches as `KernelOp.keyed` gives them from the NumPy descriptors (`fla_gdn.sequences`),
    # which JSON has no form for unless they key as shapes.
    keyed = [observed.keyed for observed in found]
    assert keyed
    again = stored(keyed)
    assert [(ba.op, ba.autotuning_cache_key) for ba in again] == [
        (tuning._identity(ba.op), ba.autotuning_cache_key) for ba in keyed]


def test_a_stored_class_this_checkout_lacks_is_unreadable_and_an_imports_own_failure_propagates(
        tmp_path, monkeypatch):
    """A class name whose module, outer class or class this checkout lacks is `Unreadable`, which the
    store keeps aside as another checkout's entry; a module that fails as it imports, here on a
    dependency it lacks, is this checkout's error, and propagates."""
    import pytest

    for name in ("dew.nn.kernels.removed_module:Kernel", "dew.nn.kernels.tuning:Removed",
                 "dew.nn.kernels.tuning:RemovedNamespace.Config", "dew.nn.kernels.tuning:Timings.Removed"):
        with pytest.raises(tuning.Unreadable):
            tuning._located(name)
    assert tuning._located("dew.nn.kernels.tuning:Timings") is tuning.Timings
    (tmp_path / "kernel_needing_a_dependency.py").write_text("import a_dependency_nobody_installed\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError) as failed:
        tuning._located("kernel_needing_a_dependency:Kernel")
    assert not isinstance(failed.value, tuning.Unreadable)


@dataclasses.dataclass(frozen=True)
class _Hooks:
    """A gemm-like launch's hooks: a function, and axes that decide its side operands."""

    epilogue: object
    axes: tuple[int, ...]


TILE = jax.ShapeDtypeStruct((8, 16), jnp.float32)


@dataclasses.dataclass(frozen=True)
class _HookedKernel(tuning.KernelOp):
    """A launch whose op holds a traced function, and whose argument `hooks` holds another, each traced
    at its tile for its picks' key."""

    HOOKS = ("prologue", "hooks")
    name = "hooked"
    config_cls = int
    prologue: object = None

    def _fwd(self, x, hooks, *, config, return_residuals=False):
        return x, None

    def _get_heuristics_config(self, ba):
        return 1

    def _get_autotuning_configs(self, ba):
        return {1, 2}

    def traced(self, name, value):
        if value is None or isinstance(value, str):
            return value
        if name == "prologue":
            return tuning.program(value, TILE)
        return dataclasses.replace(value, epilogue=self.traced("prologue", value.epilogue))


def test_a_hooked_launch_keys_by_what_its_hooks_compute_and_round_trips():
    """A template's traced functions, closures among them, key its picks by what they compute (their
    traced programs): two closures over equal values key alike and store and read back as the same
    launch; a closure over another value, another computation of one layout (a sum against a product,
    as two fused epilogues differ), hooks whose other fields differ (axes), and a launch without the
    function key apart."""
    def closure(scale):
        return lambda tile: tile * scale

    def keyed(prologue, epilogue, axes):
        op = _HookedKernel(prologue=prologue)
        return op.keyed(op.bind(TILE, _Hooks(epilogue, axes)))

    def key(launch):
        return tuning._identity(launch.op), launch.autotuning_cache_key

    first, again_alike = keyed(closure(2.0), closure(3.0), (0,)), keyed(closure(2.0), closure(3.0), (0,))
    assert key(first) == key(again_alike)
    [again] = stored([first])
    assert (again.op, again.autotuning_cache_key) == key(first)
    added = functools.partial(lambda combine, tile: combine(tile, tile), jnp.add)
    multiplied = functools.partial(lambda combine, tile: combine(tile, tile), jnp.multiply)
    assert key(keyed(closure(2.0), added, (0,))) != key(keyed(closure(2.0), multiplied, (0,)))
    for other in (keyed(closure(5.0), closure(3.0), (0,)), keyed(closure(2.0), closure(7.0), (0,)),
                  keyed(closure(2.0), closure(3.0), (1,)), keyed(None, closure(3.0), (0,))):
        assert key(other) != key(first)


def test_a_hook_keys_by_the_values_of_the_arrays_it_closes_over():
    """Two hooks of one code closing over different same-shaped arrays (a flag choosing a branch), at
    the hook's top or inside a jitted helper it calls, key apart; over equal arrays, alike."""
    def hook(flag):
        return lambda tile: jax.lax.cond(flag[0], jnp.tanh, lambda x: x, tile)

    def through_a_jitted_helper(flag):
        inner = jax.jit(hook(flag))
        return lambda tile: inner(tile) + 1

    for factory in (hook, through_a_jitted_helper):
        keys = [tuning.program(factory(jnp.asarray([value])), TILE) for value in (True, False, True)]
        assert keys[0] != keys[1]
        assert keys[0] == keys[2]


def _times(scale, tile):
    """A module-level hook body: the tile times `scale`."""
    return tile * scale


@dataclasses.dataclass(frozen=True)
class _Times:
    """A module-level hook class: the tile times its scale, or plus it."""

    scale: object
    added: bool = False

    def __call__(self, tile):
        return tile + self.scale if self.added else tile * self.scale


@dataclasses.dataclass(frozen=True)
class _DerivedFromHooks(_HookedKernel):
    """A hooked launch whose derivation reads its hooks, as a GEMM's reads their prologue
    (`grouped_matmul._takes`), and whose hooks key as one string, as a GEMM's do
    (`grouped_launch.GroupedLaunch.traced`)."""

    name = "derived_from_hooks"

    def _get_heuristics_config(self, ba):
        return 2 if ba.arguments["hooks"].axes else 1

    def traced(self, name, value):
        if name == "hooks" and isinstance(value, _Hooks):
            return f"{self.traced('prologue', value.epilogue)} over {value.axes}"
        return super().traced(name, value)


def test_a_stored_hooked_launch_is_kept_as_written_and_takes_its_newer_timings(tmp_path, monkeypatch):
    """A stored launch's hooks are their traced keys, which no derivation takes: storing another launch
    keeps its entry as it was written, its derived config the one measured beside its timings (M-FS-106: a
    stored GEMM's derivation re-run on its prologue's key crashed the tuner), and its own newer timings
    merge into it, each config measured again replaced, one entry a launch."""
    monkeypatch.setattr(_cache, "kernel_picks_path", lambda kind: str(tmp_path / f"{kind}.json"))
    path = _cache.kernel_picks_path("gpu")
    op = _DerivedFromHooks(prologue=_scaled_hook)
    first, other = (op.keyed(op.bind(TILE, _Hooks(_scaled_hook, axes))) for axes in ((0,), ()))
    _merged_pick("gpu", first, tuning.Timings({1: _timed(2.0), 2: _timed(1.0)}))
    [written] = tuning._stored(path)
    _merged_pick("gpu", other, tuning.Timings({1: _timed(1.0)}))
    assert written in tuning._stored(path) and len(tuning._stored(path)) == 2
    _merged_pick("gpu", first, tuning.Timings({2: _timed(0.5)}))
    read, _ = tuning._read(path)
    assert len(tuning._stored(path)) == 2
    assert {key: {config: timing.median_evaluation_time_ms for config, timing in timings.items()}
            for (_, key), (_, timings) in read.items()} == {
        first.autotuning_cache_key: {1: 2.0, 2: 0.5}, other.autotuning_cache_key: {1: 1.0}}


def test_a_writer_that_measured_a_narrower_space_keeps_what_another_stored_since_it_read(tmp_path,
                                                                                         monkeypatch):
    """Two writers of one launch's timings (`tuning._store`): one read config 1 at 2 ms, the other then
    stored 1 at 1 ms and 3, and the first stores what it measured since, 2, and 3 failing; the store holds
    all three at the newer times, 3's kept, where writing the first's whole view would restore 1's older time
    and drop 3, and a failure merged would erase it (Train 1444's review)."""
    monkeypatch.setattr(_cache, "kernel_picks_path", lambda kind: str(tmp_path / f"{kind}.json"))
    op = _DerivedFromHooks(prologue=_scaled_hook)
    launch = op.keyed(op.bind(TILE, _Hooks(_scaled_hook, (0,))))
    _merged_pick("gpu", launch, tuning.Timings({1: _timed(2.0)}))
    _merged_pick("gpu", launch, tuning.Timings({1: _timed(1.0), 3: _timed(3.0)}))
    _merged_pick("gpu", launch, tuning.Timings({2: _timed(1.5), 3: RuntimeError("it failed again")}))
    read, _ = tuning._read(_cache.kernel_picks_path("gpu"))
    [(_, timings)] = read.values()
    assert {config: timing.median_evaluation_time_ms for config, timing in timings.items()} == {
        1: 1.0, 2: 1.5, 3: 3.0}


def _hooks() -> list:
    """Hooks of every kind a launch holds: module-level functions, dataclasses of one and partials of them
    over numbers, arrays, lists and tuples and in either keyword order, closures over each, callable objects
    equal whatever they compute, hooks whose state is no field, and partials over random keys."""
    row = np.arange(16, dtype=np.float32)
    scales = (2.0, 3.0, 2, row, row[::-1].copy(), [2.0], (2.0,))

    def closure(scale):
        return lambda tile: tile * (scale[0] if isinstance(scale, (list, tuple)) else scale)

    def branching(scale):
        return lambda tile: tile * (2 if isinstance(scale, list) else 3)

    def first_keyword(tile, **settings):
        return tile * next(iter(settings.values()))

    def keyed(tile, key):
        return tile + jax.random.key_data(key)[0].astype(tile.dtype)

    return [_scaled_hook, *(_Times(scale) for scale in scales if not isinstance(scale, (list, tuple))),
            _Times(2.0, added=True), *(functools.partial(_times, scale) for scale in scales[:5]),
            *(closure(scale) for scale in scales), branching([1]), branching((1,)),
            functools.partial(jnp.add, 1.0), functools.partial(jnp.multiply, 2.0),
            functools.partial(first_keyword, a=2.0, b=3.0), functools.partial(first_keyword, b=3.0, a=2.0),
            _Initialized(2.0), _Initialized(3.0), _Equal(2.0), _Equal(3.0),
            functools.partial(keyed, key=jax.random.key(0)), functools.partial(keyed, key=jax.random.key(1))]


def test_two_hooks_share_an_identity_only_where_they_lower_to_one_program():
    """The identity's invariant (`tuning.KernelOp.identified`): two hooks of one launch's identity lower to
    one program, the same equations and constants, over every pair of hooks of every kind (`_hooks`)."""
    op = _HookedKernel()
    tile = jnp.ones((8, 16), jnp.float32)
    hooks = _hooks()
    keys = [op.identified("prologue", hook) for hook in hooks]

    def lowered(hook):
        closed = jax.make_jaxpr(lambda value: hook(value))(tile)
        return str(closed.jaxpr), [np.asarray(constant).tobytes() for constant in closed.consts]

    for (first, one), (second, other) in itertools.combinations(zip(keys, hooks, strict=True), 2):
        if first == second:
            assert lowered(one) == lowered(other), f"{one} and {other} share {first}"
            assert_computes_the_oracle(one(tile), other(tile), f"{one} and {other}", roundings=0)


def test_a_hooks_program_is_one_key_under_any_mesh():
    """A hook traced under meshes made of different kinds of device (a compile-only H100's for a step
    compiled ahead, a GH200's for the run it is handed to), or of other axes (a program's, and the one device
    certification compiles its launch on), keys one program (`tuning.program`): it computes one tile under any
    mesh, so the launch's kernels carry one name wherever it traces, and the run lowers the program compiled
    ahead and the module certification compiled (row 8532)."""
    def hook(gate, up):
        return jax.nn.silu(gate) * up

    tile = jax.ShapeDtypeStruct((8, 16), jnp.bfloat16)

    def keyed(sizes, kind):
        device = jax.sharding.AbstractDevice(device_kind=kind, num_cores=None, platform="gpu")
        mesh = jax.sharding.AbstractMesh(sizes, ("data", "tensor"), abstract_device=device)
        with jax.sharding.use_abstract_mesh(mesh):
            return tuning.program(hook, tile, tile)

    assert keyed((1, 1), "NVIDIA H100 80GB HBM3") == keyed((1, 1), "NVIDIA GH200 480GB")
    assert keyed((1, 1), "NVIDIA H100 80GB HBM3") == keyed((2, 1), "NVIDIA H100 80GB HBM3")


def _traced(block: compiles.Compiles) -> int:
    """The programs JAX traced while `block` was open (its trace events): what an identity's analysis cost."""
    return sum(program.kind == "traced" for program in block.programs)


def test_a_hook_is_traced_once_while_it_lives_under_one_configuration():
    """A launch's identity traces a hook once for its object while it lives (a model's layers share it), at
    the op's layouts and the trace's configuration: asked again, it traces no program (JAX's trace events);
    another object of one code, apart; a bundle rebuilt around the same callable (a bind's), traced once for
    it; arbitrary callable dataclasses, once an object; under another random bits' construction, apart where
    its program differs; let go, the hook is released, its identity holding no reference to it. The whole
    identity, its kernels' names (`report.launching`), reads it alike."""
    def scaling(scale):
        def hook(tile):
            return tile * scale
        return hook

    op, shared = _HookedKernel(), scaling(2.0)
    first, bundle = op.identified("prologue", shared), op.identified("hooks", _Hooks(shared, (0,)))
    with compiles.Compiles(None) as again:
        assert op.identified("prologue", shared) == first
        assert op.identified("hooks", _Hooks(shared, (0,))) == bundle
    assert _traced(again) == 0
    assert op.identified("prologue", scaling(3.0)) != first
    for hook in (_Times(2.0), _Initialized(2.0)):
        key = op.identified("prologue", hook)
        with compiles.Compiles(None) as again:
            assert op.identified("prologue", hook) == key
        assert _traced(again) == 0
    assert op.identified("prologue", _Times(2.0)) == op.identified("prologue", _Times(2.0))
    assert op.identified("prologue", _Times(2.0, added=True)) != op.identified("prologue", _Times(2.0))
    assert op.identified("prologue", _Initialized(2.0)) == op.identified("prologue", _Initialized(2.0))
    let_go = scaling(5.0)
    op.identified("prologue", let_go)
    released = weakref.ref(let_go)
    del let_go
    gc.collect()
    assert released() is None
    hooked = _HookedKernel(prologue=shared)
    target = generation.gpu_target()
    whole = report._identity(hooked, hooked.bind(TILE, _Hooks(shared, (0,))), target)
    assert whole == report._identity(hooked, hooked.bind(TILE, _Hooks(shared, (0,))), target)
    assert whole != report._identity(hooked, hooked.bind(TILE, _Hooks(scaling(4.0), (0,))), target)
    # A tuning run reads the same identities, traced no more: the op its picks name it by, its launch's
    # pick key and stored entry, each hook argument among them (row 14185: each retraced every reached
    # launch's hooks).
    launch = hooked.keyed(hooked.bind(TILE, _Hooks(shared, (0,))))
    with compiles.Compiles(None) as again:
        read = (tuning._identity(hooked), launch.autotuning_cache_key, tuning._launch_json(launch))
    assert _traced(again) == 0 and read[0] == tuning._identity(hooked)

    def drawing(tile):
        return tile + jax.random.bits(jax.random.key(0), tile.shape).astype(tile.dtype)

    with jax.threefry_partitionable(new_val=True):
        partitionable = op.identified("prologue", drawing)
    with jax.threefry_partitionable(new_val=False):
        assert op.identified("prologue", drawing) != partitionable


@pytest.mark.parametrize("biased", (False, True))
def test_rebuilt_softcap_and_bias_hooks_share_their_analysis(biased):
    from dew.nn.kernels.templates.attention_mosaic import MosaicForward

    def cap():
        hook = attention.Capped(2.0)
        return attention.Biased(hook) if biased else hook

    @dataclasses.dataclass(frozen=True)
    class Scored(MosaicForward):
        score_kinds: tuple[attention.Kind, ...] = (attention.Kind.KEY,) if biased else ()
        score_dtypes: tuple[str, ...] = ("float32",) if biased else ()

    op = Scored()
    first = op.identified("score_mod", cap())
    with compiles.Compiles(None) as again:
        keys = [op.identified("score_mod", cap()) for _ in range(2)]
    assert keys == [first, first] and _traced(again) == 0
    changed = attention.Capped(3.0)
    changed = attention.Biased(changed) if biased else changed
    assert op.identified("score_mod", changed) != first


@pytest.mark.parametrize("forms", (("fast", "accurate"), ("accurate", "fast")))
def test_a_retained_score_hook_keys_each_run_precisions_program(forms):
    from dew.nn.kernels.templates.attention_mosaic import MosaicForward, Tiles

    def contextual(scores, queries, keys):
        del queries, keys
        return scores * (2.0 if generation.numerics().forms == "accurate" else 3.0)

    op = MosaicForward(score_mod=contextual)
    q = jax.ShapeDtypeStruct((1, 16, 1, 16), jnp.bfloat16)
    starts = jax.ShapeDtypeStruct((1, 16), jnp.int32)
    bound = op.bind(q, q, q, starts, starts, None, None, (), (), None,
                    residuals=attention.Kept.NONE, interpret=True)
    identities, programs, names = [], [], []
    for form in forms:
        with generation.run_precision(Numerics(forms=form)):
            direct = op.traced("score_mod", contextual)
            held = op.identified("score_mod", contextual)
            assert held == direct
            programs.append(held)
            identities.append(report._identity(op, bound, generation.gpu_target()))
            with report.launching(op, bound, Tiles(16, 16, 2, 1, family="wgmma")):
                names.append(report.named("attention"))
            value = contextual(jnp.ones((1, 1)), None, None)
            expected = np.full((1, 1), 2.0 if form == "accurate" else 3.0)
            assert_computes_the_oracle(value, expected, form, roundings=0)
    assert programs[0] != programs[1]
    assert identities[0] != identities[1]
    assert names[0] != names[1]


@dataclasses.dataclass(frozen=True, eq=False)
class _Initialized:
    """A hook class whose scale is no field of it (`InitVar`): no description of its fields says what its
    call reads."""

    scale: dataclasses.InitVar[float]

    def __post_init__(self, scale):
        object.__setattr__(self, "_scale", scale)

    def __call__(self, tile):
        return tile * self._scale


class _Equal:
    """A callable object equal to every other of its class and hashing alike, whatever its scale."""

    def __init__(self, scale):
        self.scale = scale

    def __eq__(self, other):
        return isinstance(other, _Equal)

    def __hash__(self):
        return 0

    def __call__(self, tile):
        return tile * self.scale


class _ScaleSlot:
    __slots__ = ("scale",)


@dataclasses.dataclass(frozen=True, slots=True, init=False, eq=False)
class _SlottedScale(_ScaleSlot):
    def __init__(self, scale):
        object.__setattr__(self, "scale", scale)

    def __call__(self, tile):
        return tile * self.scale


@pytest.mark.parametrize("factory", (_Equal, _SlottedScale, _Initialized))
def test_hooks_with_distinct_outputs_have_distinct_program_and_launch_keys(factory):
    hooks = [factory(scale) for scale in (2.0, 3.0)]
    tile = jnp.ones(TILE.shape, TILE.dtype)
    for scale, hook in zip((2.0, 3.0), hooks, strict=True):
        assert_computes_the_oracle(hook(tile), np.full(TILE.shape, scale), "scaled tile", roundings=0)

    op = _HookedKernel()
    direct = [tuning.program(hook, TILE) for hook in hooks]
    held = [op.identified("prologue", hook) for hook in hooks]
    identities, names = [], []
    for hook in hooks:
        launch = _HookedKernel(prologue=hook)
        bound = launch.bind(TILE, _Hooks(None, ()))
        identities.append(report._identity(launch, bound, generation.gpu_target()))
        with report.launching(launch, bound, 1):
            names.append(report.named("hooked"))
    assert direct[0] != direct[1]
    assert held == direct
    assert identities[0] != identities[1]
    assert names[0] != names[1]


@dataclasses.dataclass(frozen=True, eq=False)
class _CyclicScale:
    scale: float
    context: list

    def __call__(self, tile):
        return tile * self.scale


@dataclasses.dataclass(frozen=True, eq=False)
class _CyclicBundle:
    epilogue: object
    context: list


@pytest.mark.parametrize("bundled", (False, True))
def test_a_cyclic_hook_graph_names_its_finite_program(bundled):
    context = []
    hook = _CyclicScale(2.0, context)
    graph = _CyclicBundle(hook, context) if bundled else hook
    context.append(graph)
    op = _HookedKernel()
    direct = tuning.program(lambda tile: hook(tile), TILE)
    held = op.identified("hooks" if bundled else "prologue", graph)
    assert (held.epilogue if bundled else held) == direct
    assert_computes_the_oracle(hook(jnp.ones(TILE.shape, TILE.dtype)),
                              np.full(TILE.shape, 2.0), "cyclic hook", roundings=0)
    launch = _HookedKernel(prologue=None if bundled else hook)
    bound = launch.bind(TILE, graph if bundled else _Hooks(None, ()))
    with report.launching(launch, bound, 1):
        assert report.named("hooked") is not None


def _scaled_hook(tile):
    """A module-level hook, as a template's prologue is."""
    return tile * 2


_shadowed_hook = json.dumps
"""Another module's function under this module's name: no hook of this module."""


class _HookHolder:
    """A function a class holds: its qualified name, dotted, is no module attribute's."""

    @staticmethod
    def hook(tile):
        return tile


@dataclasses.dataclass(frozen=True)
class _Grown:
    """A config a checkout grew a field of since a pick of it was stored: `swapped`, with a default."""
    block: int
    swapped: bool = False


@dataclasses.dataclass(frozen=True)
class _Required:
    """A config a checkout grew a field of with no default."""
    block: int
    stages: int


def test_a_stored_config_reads_a_field_its_checkout_added_with_a_default_as_that_default():
    """A pick stored before its config grew a field with a default (an orientation the launch did not have
    when the pick was measured) reads back with that default; a field added with no default, or a stored
    field the checkout no longer has, leaves the pick unreadable."""
    name = f"{__name__}:{_Grown.__qualname__}"
    assert tuning.decoded({"dataclass": name, "fields": {"block": 64}}) == _Grown(64)
    with pytest.raises(tuning.Unreadable):
        tuning.decoded({"dataclass": f"{__name__}:{_Required.__qualname__}", "fields": {"block": 64}})
    with pytest.raises(tuning.Unreadable):
        tuning.decoded({"dataclass": name, "fields": {"block": 64, "gone": 1}})


def test_a_stored_route_choice_keeps_its_string_enum_type():
    from dew.nn.kernels.generation import Choice

    choice = Choice.GROUPED_MATMUL
    assert tuning.decoded(json.loads(json.dumps(tuning.encoded(choice)))) is choice


def test_nested_choice_writes_share_one_store_batch(tmp_path):
    path = tmp_path / "certified sm90.json"
    with tuning.verdicts_kept_in(tmp_path):
        with tuning.storing_choices():
            tuning.store_choice("sm90", "first", (32, 64))
            with tuning.storing_choices():
                tuning.store_choice("sm90", "second", (64, 64))
            assert tuning.stored_choice("sm90", "first") == (32, 64)
            assert not path.exists()
        assert tuning.stored_choice("sm90", "second") == (64, 64)
    entries = json.loads(path.read_text())["data"]
    assert {entry["priced"] for entry in entries} == {"first", "second"}


def test_a_module_level_hook_round_trips_and_any_other_callable_is_refused():
    """A template launch's hook enters its stored key by its module and name and comes back as that very
    function; a lambda, a closure and a local function have no name to store; a stored name that a
    module attribute, another module's function or nothing answers to is unreadable."""
    stored = json.loads(json.dumps(tuning.encoded({"prologue": _scaled_hook})))
    assert tuning.decoded(stored) == {"prologue": _scaled_hook}
    assert tuning.decoded({"function": "json:dumps"}) is json.dumps

    scale = 3.0

    def local(tile):
        return tile * scale

    for hook in (lambda tile: tile, local, _HookHolder.hook):
        with pytest.raises(TypeError):
            tuning.encoded(hook)
    for name in ("json", "_shadowed_hook", "_no_such_hook"):
        with pytest.raises(tuning.Unreadable):
            tuning.decoded({"function": f"{__name__}:{name}"})


def test_a_programs_key_holds_what_its_equations_evaluate_under():
    """A key's bits drawn under Threefry's partitionable construction and under its default are different
    streams of one equation (its context, `JaxprEqnContext`): `tuning.program` keys them apart."""
    key = jax.ShapeDtypeStruct((), jax.random.key(0).dtype)

    def bits(seed):
        return jax.random.bits(seed, shape=(4,))

    with jax.threefry_partitionable(new_val=True):
        partitionable = tuning.program(bits, key)
    with jax.threefry_partitionable(new_val=False):
        default = tuning.program(bits, key)
    assert partitionable != default


UNORDERED = """
from dew.algebra.terms import parameter_key
print(repr(parameter_key(frozenset({"data", "model", "expert", "pipeline"}))))
"""
"""A parameter JAX holds as a set of axis names (`shard_map`'s manual axes), as `program` reads it
(`dew.algebra.terms.parameter_key`)."""


CALLED_BACK = """
import functools
import jax
import jax.numpy as jnp
import numpy as np
from dew.nn.kernels import tuning

def scaled(x, factor):
    return np.asarray(x) * factor

def hook(x):
    shape = jax.ShapeDtypeStruct(x.shape, x.dtype)
    return jax.pure_callback(functools.partial(scaled, factor=2.0), shape, x)

print(tuning.program(hook, jax.ShapeDtypeStruct((4,), jnp.float32)))
"""
"""A launch's hook calling back into a module's function with an argument bound (`functools.partial`), as
`program` keys it."""


def test_a_programs_key_reads_a_callback_alike_in_every_process():
    """A hook calling back into a function with an argument bound is keyed alike in every process, whose
    functions sit at other addresses: every process keys the launch alike and a pick persists across runs."""
    read = {subprocess.run([sys.executable, "-c", CALLED_BACK], capture_output=True, text=True, check=True,
                           env={**os.environ, "JAX_PLATFORMS": "cpu"}).stdout
            for _ in range(2)}
    assert len(read) == 1


def test_a_programs_key_reads_a_set_alike_in_every_process():
    """A set of axis names reads alike in processes of different hash seeds, whose sets iterate in different
    orders: every process keys a launch alike, so each takes process 0's picks (`_settle`)."""
    read = {subprocess.run([sys.executable, "-c", UNORDERED], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": seed, "JAX_PLATFORMS": "cpu"}).stdout
            for seed in ("1", "2", "3", "4")}
    assert len(read) == 1
