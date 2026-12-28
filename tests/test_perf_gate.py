"""The performance gate's verdict (tools/perf_gate.py), on samples written here."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import pytest
import wheels
from tool_support import load, run_from

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def gate():
    return load("perf_gate")


PROJECT = """[build-system]
requires = ["setuptools>=77"]
build-backend = "setuptools.build_meta"

[project]
name = "probe-tree"
version = "0"
"""


def test_a_tree_imports_the_wheels_its_lock_names_and_dew_from_its_own_source(gate, tmp_path):
    """Check each installed wheel and its source tree, including a shared environment. A new environment takes
    the place of those nothing asked for in two days before it installs, but of none a process runs in."""
    trees = {}
    for name, version in (("main", "1.0"), ("head", "2.0"), ("next", "3.0"), ("last", "4.0")):
        tree = trees[name] = tmp_path / name
        (tree / "locks").mkdir(parents=True)
        built = wheels.wheel(tmp_path, "probe-wheel", version)
        # As every lock holds it: each file's sha256, which Dew's installer requires.
        digest = hashlib.sha256(built.read_bytes()).hexdigest()
        (tree / "locks" / "cpu.txt").write_text(f"probe-wheel @ {built.as_uri()} --hash=sha256:{digest}\n")
        (tree / "tools").mkdir()
        shutil.copy(ROOT / "tools" / "install_environment.sh", tree / "tools")
        (tree / ".python-version").write_text("3.12\n")
        (tree / "src" / "dew").mkdir(parents=True)
        (tree / "src" / "dew" / "__init__.py").write_text("")
        (tree / "pyproject.toml").write_text(PROJECT)

    driver = "benchmark_attention.py"
    (trees["main"] / "tools" / driver).write_text("raise RuntimeError('old driver')")
    (trees["head"] / "tools" / driver).write_text(
        "import dew, probe_wheel; print(probe_wheel.__version__, dew.__file__)")

    def imported(tree: Path, python: Path) -> tuple[str, Path]:
        done = gate._run(tree, python, driver, [], trees["head"] / "tools", 600)
        assert done.returncode == 0, done.stderr
        version, source = done.stdout.split()
        return version, Path(source)

    cache = tmp_path / "environments"
    following, last = trees.pop("next"), trees.pop("last")
    pythons = {name: gate.environment(tree, "cpu", cache) for name, tree in trees.items()}
    assert pythons["main"] != pythons["head"]
    # One built before its interpreter held it is given what holds it when it is next asked for, but one made
    # read-only is served as it is.
    [holds] = pythons["head"].parent.parent.glob("lib/*/site-packages/environment_used.pth")
    holds.unlink()
    for sealed in (True, False):
        holds.parent.chmod(0o555 if sealed else 0o755)
        assert gate.environment(trees["head"], "cpu", cache) == pythons["head"]
        assert holds.is_file() is not sealed
    for (name, tree), version in zip(trees.items(), ("1.0", "2.0"), strict=True):
        assert imported(tree, pythons[name]) == (version, tree / "src" / "dew" / "__init__.py")

    shutil.copy(trees["main"] / "locks" / "cpu.txt", trees["head"] / "locks" / "cpu.txt")
    finished = (pythons["main"].parent.parent / "complete").stat().st_mtime_ns
    shared = gate.environment(trees["head"], "cpu", cache)
    assert shared == pythons["main"] and (shared.parent.parent / "complete").stat().st_mtime_ns == finished
    assert imported(trees["head"], shared) == ("1.0", trees["head"] / "src" / "dew" / "__init__.py")

    unused = pythons["head"].parent.parent
    old = (time.time() - 3 * 24 * 3600,) * 2
    with subprocess.Popen([pythons["head"], "-c", "print(1, flush=True); input()"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as running:
        assert running.stdout.readline() == "1\n"
        os.utime(cache / f"{unused.name}.lock", old)
        built = gate.environment(following, "cpu", cache)
        assert (unused / "complete").is_file()
        running.stdin.write("\n")
    # Read-only, another's to remove, it stays, whoever asks; writable, it goes before the next installs.
    unused.chmod(0o555)
    load("environments").evict([(cache / f"{unused.name}.lock", unused)])
    assert (unused / "complete").is_file()
    unused.chmod(0o755)
    install = last / "tools" / "install_environment.sh"
    install.write_text(f"test ! -e '{unused}' || exit 9\n" + install.read_text())
    kept = {shared, built, gate.environment(last, "cpu", cache)}
    assert {path.parent / "bin/python" for path in cache.glob("*/complete")} == kept


def test_a_full_disk_loses_the_environment_least_recently_asked_for_a_call(tmp_path, monkeypatch):
    """What nothing asked for in two days goes. While the disk holds less than the room asked for, so does
    the environment least recently asked for, one a call: never one asked for in the last hour, one a process
    holds, or one its owner made read-only."""
    with run_from("environments", "tools") as environments:
        pass
    now, kept, room = time.time(), {}, [3]
    for name, hours in {"unused": 50, "sealed": 60, "held": 40, "older": 9, "newer": 5, "asked": 0.5}.items():
        # Its lock apart from it, as the CI agent keeps its own.
        lock, folder = tmp_path / "locks" / f"{name}.lock", tmp_path / name
        for made in folder, lock.parent:
            made.mkdir(exist_ok=True)
        (folder / "complete").touch()
        lock.touch()
        os.utime(lock, (now - hours * 3600,) * 2)
        kept[name] = lock, folder
    kept["sealed"][1].chmod(0o555)
    monkeypatch.setattr(environments.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=room[0]))

    def left() -> set[str]:
        environments.evict(kept.values(), 2)
        return {name for name, (_, folder) in kept.items() if folder.exists()}

    with open(tmp_path / "held.used", "w") as used:
        fcntl.flock(used, fcntl.LOCK_SH)
        assert left() == {"sealed", "held", "older", "newer", "asked"}
        room[0] = 1
        assert left() == {"sealed", "held", "newer", "asked"}
        assert left() == left() == {"sealed", "held", "asked"}
    assert left() == left() == {"sealed", "asked"}


def test_each_short_disk_loses_an_environment_and_one_with_room_none(tmp_path, monkeypatch):
    """Environments on two disks, the least recently asked for on the one with room: the other, short of the
    room asked for, loses its own (its disk was not read)."""
    with run_from("environments", "tools") as environments:
        pass
    with tempfile.TemporaryDirectory(dir="/dev/shm") as other:
        roomy, short = tmp_path / "roomy", Path(other) / "short"
        assert tmp_path.stat().st_dev != Path(other).stat().st_dev
        for folder, hours in (roomy, 40), (short, 9):
            folder.mkdir()
            os.utime(folder, (time.time() - hours * 3600,) * 2)
        monkeypatch.setattr(environments.shutil, "disk_usage",
                            lambda path: types.SimpleNamespace(free=3 if path == tmp_path else 1))
        environments.evict([(each.with_suffix(".lock"), each) for each in (roomy, short)], 2)
        assert (roomy.exists(), short.exists()) == (True, False)


def test_a_trees_peak_counts_where_its_own_tool_states_the_parts_of_it(gate, tmp_path):
    """Each tree is measured by its own tools (`_run`). A base from before a peak was all its client held
    wrote its arrays' high-water as the device's: its time is compared and its peak unmeasured, where 6 GiB
    of arrays read beside a head's 9 GiB of arrays and workspace as half as much again."""
    def stepped(name: str, **peaks: int | None) -> tuple:
        tools = tmp_path / name / "tools"
        tools.mkdir(parents=True)
        row = {"ms_per_step": 3.0, "loss": 1.0, **peaks}
        (tools / "benchmark_step.py").write_text(
            f"import json, sys\nwith open(sys.argv[1], 'w') as out:\n    json.dump([{row!r}], out)\n")
        out = tmp_path / f"{name}.json"
        done = gate._run(tmp_path / name, Path(sys.executable), "benchmark_step.py", [str(out)], tools, 60.0)
        assert done.returncode == 0, done.stderr
        return gate._stepped(out)

    arrays, workspace, both = 6 * gate.GIB, 5 * gate.GIB, 9 * gate.GIB
    assert stepped("before", peak_device_bytes=arrays, peak_reserved_bytes=workspace) == (3.0, None, None)
    assert stepped("after", peak_device_bytes=both, peak_in_use_bytes=arrays, peak_reserved_bytes=workspace) \
        == (3.0, 9.0, None)


def test_a_results_peaks_are_judged_again_only_where_it_says_what_they_are_of(gate, tmp_path, capsys):
    """`report` reads a run's results again: one that names its peaks' basis has them judged, and one from
    before, whose peaks on Rime's plugin were the arrays' alone, has its times judged and its peaks
    unmeasured."""
    rows = [gate.Row("step lm-dense 4x1024", "ms", "benchmark_step.py"),
            gate.Row("peak step lm-dense 4x1024", "GiB", "benchmark_step.py")]

    def states(**basis: str) -> list[str]:
        taken = {arm: [{rows[0].name: 3.0 + round_ / 100, rows[1].name: 6.0} for round_ in range(8)]
                 for arm in gate.ARMS}
        results, verdicts = tmp_path / "gate.json", tmp_path / "verdicts.json"
        results.write_text(json.dumps({"base": "b", "head": "h", "rounds": 8, "samples": taken,
                                       "rows": [row.__dict__ for row in rows], **basis}))
        gate.report(types.SimpleNamespace(results=str(results), table=None, verdicts=str(verdicts)))
        capsys.readouterr()
        said = json.loads(verdicts.read_text())["rows"]
        return [said[row.name]["state"] for row in rows]

    timed, peak = states(peaks=gate.PEAK_BASIS)
    assert timed == peak and timed not in gate.UNQUALIFIED
    assert states() == [timed, "incomplete"] == states(peaks="another")


def test_attention_rows_compare_the_same_forward_and_reverse_work(gate, tmp_path):
    tool = load("benchmark_attention")
    config = tool.BenchmarkConfig(implementations=("rime",), batch_size=1, heads=2, kv_groups=2,
                                  sequence_lengths=(32,), head_dims=(16,), causal=(True,), steps=2)
    row, = tool.measure(tool.cases(config), config)
    out = tmp_path / "attention.json"
    for arm in ("flash", "cudnn"):
        out.write_text(json.dumps([{"implementation": arm, "forward_backward_ms": 3,
                                    "peak_device_bytes": gate.GIB, "peak_in_use_bytes": gate.GIB}, row]))
        train, flash, cudnn, _, flash_peak, cudnn_peak = gate._attended(out)
        assert train > 0 and train == row["forward_backward_ms"]
        absent = {"unavailable": arm}
        expected = (3, absent, 1, absent) if arm == "flash" else (absent, 3, absent, 1)
        assert (flash, cudnn, flash_peak, cudnn_peak) == expected
    assert row["model_flops"] == 2 * 2 * 16 * 32**2
    assert row["forward_backward_tflops"] > 0 and len(row["forward_backward_samples_ms"]) == config.steps


def test_attention_benchmark_filters_vendor_support(with_deterministic_ops, monkeypatch):
    from types import SimpleNamespace

    from dew.nn.kernels import generation

    tool = load("benchmark_attention")
    config = tool.BenchmarkConfig(sequence_lengths=(32,), head_dims=(16,), batch_size=1, heads=2,
                                  implementations=("xla", "jax_cudnn", "rime"), causal=(True,),
                                  softcap=30., forward_only=True, steps=2)
    xla, direct, rime = tool.measure(tool.cases(config), config)
    assert not xla["served"] and not direct["served"] and rime["forward_ms"] > 0

    sweep = tool.BenchmarkConfig(sequence_lengths=(32,), head_dims=(64, 192), value_dim=128,
                                 batch_size=1, heads=2, implementations=("xla",), causal=(True,), steps=1)
    # Use the ordinary GPU routing policy. The suite's wide CPU mode always hands XLA to reference.
    with generation.assumed("sm90"):
        wide, supported = tool.measure(tool.cases(sweep), sweep)
    assert not wide["served"] and supported["served"] and supported["forward_backward_ms"] > 0, supported

    # The benchmark must identify the arm it actually ran, even when its first choice cannot serve.
    import jax
    import numpy as np

    unavailable: set[str] = set()
    measured: list[str] = []
    tags = ("rime", "flash", "cudnn")

    def kernel(name):
        return SimpleNamespace(refused=lambda facts, forced: "unavailable" if name in unavailable else None)

    def samples(call, *, warmup, repeats):
        if repeats:
            measured.append(tags[int(call())])
        return [0.001] * repeats

    # Use the production G4 shapes for selection without allocating or timing their tensors on CPU.
    monkeypatch.setattr(tool, "ATTENTION", SimpleNamespace(kernel=kernel))
    monkeypatch.setattr(jax.random, "normal",
                        lambda key, shape, dtype: np.broadcast_to(np.array(0, dtype), shape))
    monkeypatch.setattr(tool, "attention_fn", lambda name, *args, **kw: lambda q, k, v: tags.index(name))
    monkeypatch.setattr(tool, "samples", samples)
    with generation.assumed(generation.gpu_target("g4")):
        for width, winner in ((128, "cudnn"), (256, "flash"), (256, "cudnn")):
            config = tool.BenchmarkConfig(forward_only=True, sequence_lengths=(4096,), head_dims=(width,),
                                          batch_size=1, heads=32, kv_groups=4, causal=(True,), steps=2)
            measured.clear()
            ours, vendor = tool.measure(tool.cases(config), config)
            assert measured.count(winner) == measured.count("rime") == config.steps
            assert ours["forward_reference"] == vendor["implementation"] == winner
            if winner == "flash":
                unavailable.add("flash")
        unavailable.add("cudnn")
        ours, vendor = tool.measure(tool.cases(config), config)
        assert not vendor["served"] and "forward_reference" not in ours


def test_bidirectional_timing_keeps_future_keys_and_the_target(monkeypatch):
    import jax
    import jax.numpy as jnp

    tool = load("benchmark_attention")
    config = tool.BenchmarkConfig(sequence_lengths=(8,), head_dims=(8, 16), batch_size=1, heads=1,
                                  implementations=("tokamax_triton",), causal=(False,), sliding_window=3,
                                  triton_device_kind="NVIDIA GeForce RTX 4090", steps=2)

    traces = []

    def call(q, k, v, *, local_window_size, **options):
        assert q.shape[-1] == v.shape[-1]
        traces.append(jax.sharding.get_abstract_mesh().abstract_device)
        left, right = local_window_size
        return v[:, right:right + 1] - v[:, :1] + q + k * left

    monkeypatch.setattr(tool.tokamax, "dot_product_attention", call)
    q = jnp.zeros((1, 8, 1, 16))
    value = q[..., :8].at[:, 2].set(1)
    y = tool.attention_fn("tokamax_triton", config, causal=False)(q, q, value)
    assert y.shape == value.shape and jnp.all(y == 1)
    traces.clear()
    with tool.generation.assumed("sm89"):
        narrow, row = tool.measure(tool.cases(config), config)
    assert not narrow["served"] and row["forward_backward_ms"] > 0 and traces
    assert all(device is not None and device.device_kind == config.triton_device_kind
               and device.compute_capability == "8.9" for device in traces)

    def cudnn(q, k, v, **options):
        return jnp.mean(v.reshape(q.shape), axis=1, keepdims=True) + q

    with monkeypatch.context() as direct:
        direct.setattr(jax.nn, "dot_product_attention", cudnn)
        value = jnp.ones((1, 8, 1, 4))
        y = tool.attention_fn("jax_cudnn", config, causal=True)(q, q, value)
        assert y.shape == value.shape and jnp.all(y == 1)


def test_ungated_reference_unavailability_does_not_change_the_exit_status(gate, tmp_path):
    from types import SimpleNamespace

    report = tmp_path / "samples.json"

    def status(row, head):
        samples = {arm: [{row.name: head if arm == "head" else 1.0}] * 8 for arm in gate.ARMS}
        report.write_text(json.dumps({"rows": [vars(row)], "base": "a", "head": "b", "samples": samples}))
        return gate.report(SimpleNamespace(results=report, table=None))

    vendor = next(r for r in gate.BATTERY if r.tool == "benchmark_attention.py" and not r.gated)
    median = next(r for r in gate.BATTERY if r.tool == "benchmark_lm_serving.py" and not r.gated)
    assert status(vendor, {"unavailable": "cudnn"}) == 0
    assert status(vendor, "failed: exit 1") == status(median, "failed: exit 1") == 1


TINY = {"architecture": "causal_transformer", "dtype": "bfloat16", "batch_size": 1, "seq_len": 1024,
        "config": {"vocab_size": 96, "emb_features": 128, "num_layers": 1, "num_heads": 2,
                   "mlp_features": 128, "max_seq_len": 1024}}
"""A step small enough to plan and compile ahead in a test, its heads 64 wide over 1024 tokens as lm-dense's
are, which a GPU routes to FlashAttention."""


def test_a_step_compiled_ahead_for_an_absent_gpu_is_a_sample_of_its_planners_seconds(gate, tmp_path):
    import os

    from lane_environment import outside_suite

    script = gate._script(tmp_path / "compiled.json", gate.COMPILED)
    environ = {**outside_suite(os.environ), "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'tools'}"}

    def compiled(attention: str) -> tuple[float, dict, dict | None]:
        argv = [str(script), json.dumps(TINY), "sm90", str(1 << 30), attention, ",".join(gate.SELECTED)]
        done = subprocess.run([sys.executable, *argv], cwd=ROOT, env=environ, capture_output=True, text=True,
                              timeout=900, check=False)
        assert done.returncode == 0, done.stderr[-3000:]
        return gate.compiled_sample(done.stdout)

    seconds, plan, parts = compiled(gate.AHEAD_ATTENTION)
    assert isinstance(seconds, float) and seconds > 0
    assert set(plan) == set(gate.SELECTED) and plan["split"] == 1
    # Its seconds by their parts: JAX's traces, lowerings and compiles, and the algebra's passes.
    assert parts and set(parts) == {"traced", "lowered", "compiled", "start"} and parts["compiled"] > 0
