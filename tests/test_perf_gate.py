"""The performance gate's verdict (tools/perf_gate.py), on samples written here."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import wheels
from tool_support import load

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
    """Check each installed wheel and its source tree, including a shared environment."""
    trees = {}
    for name, version in (("main", "1.0"), ("head", "2.0")):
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

    def imported(tree: Path, python: Path) -> tuple[str, Path]:
        done = gate._run(tree, python, "", ["-c", "import dew, probe_wheel; print(probe_wheel.__version__, "
                                                  "dew.__file__)"], ROOT / "tools", 600)
        assert done.returncode == 0, done.stderr
        version, source = done.stdout.split()
        return version, Path(source)

    cache = tmp_path / "environments"
    pythons = {name: gate.environment(tree, "cpu", cache) for name, tree in trees.items()}
    assert pythons["main"] != pythons["head"]
    for (name, tree), version in zip(trees.items(), ("1.0", "2.0"), strict=True):
        assert imported(tree, pythons[name]) == (version, tree / "src" / "dew" / "__init__.py")

    shutil.copy(trees["main"] / "locks" / "cpu.txt", trees["head"] / "locks" / "cpu.txt")
    finished = (pythons["main"].parent.parent / "complete").stat().st_mtime_ns
    shared = gate.environment(trees["head"], "cpu", cache)
    assert shared == pythons["main"] and (shared.parent.parent / "complete").stat().st_mtime_ns == finished
    assert imported(trees["head"], shared) == ("1.0", trees["head"] / "src" / "dew" / "__init__.py")


def test_attention_rows_compare_the_same_forward_and_reverse_work(gate, tmp_path):
    tool = load("benchmark_attention")
    config = tool.BenchmarkConfig(implementations=("rime",), batch_size=1, heads=2, kv_groups=2,
                                  sequence_lengths=(32,), head_dims=(16,), causal=(True,), steps=2)
    row, = tool.measure(tool.cases(config), config)
    out = tmp_path / "attention.json"
    for vendor in ({"implementation": "flash", "forward_backward_ms": 3, "peak_device_bytes": gate.GIB},
                   {"implementation": "vendor", "served": False}):
        out.write_text(json.dumps([vendor, row]))
        train, other, _, peak = gate._attended(out)
        assert train > 0 and train == row["forward_backward_ms"]
        assert (other, peak) == ((3, 1) if vendor.get("served", True) else (None, None))
    assert row["model_flops"] == 2 * 2 * 16 * 32**2
    assert row["forward_backward_tflops"] > 0 and len(row["forward_backward_samples_ms"]) == config.steps


TINY = {"architecture": "causal_transformer", "dtype": "bfloat16", "batch_size": 1, "seq_len": 1024,
        "config": {"vocab_size": 96, "emb_features": 128, "num_layers": 1, "num_heads": 2,
                   "mlp_features": 128, "max_seq_len": 1024}}
"""A step small enough to plan and compile ahead in a test, its heads 64 wide over 1024 tokens as lm-dense's
are, which a GPU routes to FlashAttention."""


def test_a_step_compiled_ahead_for_an_absent_gpu_is_a_sample_of_its_planners_seconds(gate, tmp_path):
    """Use the planner's seconds on a compile-only GPU and preserve every selected plan field."""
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
    assert set(parts) == {"traced", "lowered", "compiled", "start"} and parts["compiled"] > 0
