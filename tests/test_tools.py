"""The scripts under tools/ that no other test imports and runs.

Each is loaded from its file, the way tests/test_benchmark_data.py loads
benchmark_data.py, and run on a case small enough for CPU in seconds. A
reference generator writes its tiny fixture into a temporary directory and
the result is compared with what is committed: data/config/weight identity,
and named arithmetic outputs under the existing family parity contracts.
This catches generator drift without requiring bit-identical CPU math. A
benchmark runs its pure pieces, and its real entry point where the step
compiles on CPU in seconds.
"""

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from tool_support import FIXTURES, REPO_ROOT, linted, load

CLAIMS = json.loads((FIXTURES / "provenance.json").read_text())["references"]


def assert_same_tensors(written: Path, committed: Path) -> None:
    from safetensors.numpy import load_file

    ours, theirs = load_file(str(written)), load_file(str(committed))
    assert sorted(ours) == sorted(theirs)
    for name in theirs:
        assert ours[name].dtype == theirs[name].dtype, name
        assert np.array_equal(ours[name], theirs[name]), name


# ---------------------------------------------------------------------------
# tools/moe_reference.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# tools/clip_reference.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# tools/saved_runs_reference.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# tools/t5_reference.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# tools/vae_reference.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# tools/flaxdiff_reference.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# tools/optimizer_curve.py
# ---------------------------------------------------------------------------

LINES = [f"line {i}: the quick brown fox jumps over the lazy dog" for i in range(60)]


# ---------------------------------------------------------------------------
# tools/lm_step_parity.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# tools/benchmark_lm_head.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# tools/layout_parity.py
# ---------------------------------------------------------------------------


class Drawing:
    """A loss of one weight against each row's own uniform draw and the boundary of its noised target,
    as `tools/layout_parity.py`'s arms record them, with one of the departures a layout tool must refuse
    before it judges a ratio: `transform` of the draw, a `loose` draw from the step's key past every
    draw, the target `narrowed` to float32 past its boundary, or the draw read `unbounded`, past no
    boundary."""

    def __init__(self, transform=lambda noise: noise, *, loose=False, narrowed=False, unbounded=False):
        self.transform, self.loose, self.narrowed, self.unbounded = transform, loose, narrowed, unbounded

    def objective(self):
        from dew.objectives.base import Aux, Objective

        drawing = self

        class Drawn(Objective):
            def fresh_variables(self, key, held):
                return {"params": {"w": jnp.asarray(.2)}}

            def loss(self, variables, batch, step):
                w, rows = variables["params"]["w"], batch["y"].shape[0]
                noise = drawing.transform(step.sample("noise", jax.random.uniform, (), dtype=jnp.float32,
                                                      rows=rows))
                target = step.boundary("target", batch["y"] + noise)
                if drawing.narrowed:
                    target = target * jnp.float32(2)
                if drawing.loose:
                    target = target + jax.random.normal(step.key, target.shape, target.dtype)
                if drawing.unbounded:
                    target = target + noise * noise
                return jnp.sum((w - target) ** 2), Aux({})

        return Drawn()

    def recorded(self, tool, *, wide: bool):
        """The loss over draw 0's batch of four rows, audited (`audited`) by the loaded `tool` as it
        audits an arm, or its float64 anchor where `wide`, and what it drew and started from
        (`witnessed`)."""
        params = {"w": jnp.asarray(.2, jnp.float64 if wide else jnp.float32)}
        batch = {"y": np.arange(4, dtype=np.float32)}
        places = jnp.arange(4, dtype=jnp.int32)
        from dew.objectives.base import Step

        step = Step(jnp.asarray(0), jax.random.key(3), None, example_key=jax.random.key(4),
                    example_index=places, example_count=4)
        loss, kinds = tool.recording_loss(self.objective(), {}, step)
        tool.audited(loss, kinds, params, batch, "drawing", wide=wide)
        _, values = loss(params, batch)
        return tool.witnessed({"values": values, "example_index": places}, "drawing")


@pytest.mark.parametrize("departure", ["loose", "narrowed", "unbounded"])
def test_layout_parity_refuses_a_loss_whose_randomness_or_rounding_escapes_its_witness(departure):
    """A draw from the step's key past every draw is refused in any arm; a float32 rounding past the
    float64 anchor's boundaries, or a draw read past no boundary, is refused in the anchor, where the
    oracle's function starts at its boundaries, and the same loss without the departure is audited
    clean."""
    tool = load("layout_parity")
    wide = departure != "loose"
    with jax.enable_x64(new_val=True):
        Drawing().recorded(tool, wide=wide)
        with pytest.raises(tool.CouplingRefused):
            Drawing(**{departure: True}).recorded(tool, wide=wide)


# ---------------------------------------------------------------------------
# tools/benchmark_step.py
# ---------------------------------------------------------------------------

def owners(monkeypatch):
    """tools/benchmark_cases.py and tools/benchmark_models.py, the cases and the trainer, batches and
    compiled step the step benchmark measures (benchmark_models imports benchmark_cases by name)."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools"))
    import benchmark_cases
    import benchmark_models
    return benchmark_cases, benchmark_models


# ---------------------------------------------------------------------------
# tools/timing_cases.py
# ---------------------------------------------------------------------------

def test_the_delta_gates_timing_cells_run_each_arm_on_its_route():
    """A gated delta net's b and a gates as the timing harness times them (`joined`'s "delta_gates" cells,
    the layer built through its own initialization, row 15895) compile and run in each arm, each on the route
    it names (the builder refuses another), and both return one call's results: the gates and the gradients
    of their kernels and input, alike in structure, shape and dtype, and finite."""
    tool = load("timing_cases")
    cell = {"model": "qwen3.5-4b", "join": "delta_gates", "heads": 4, "tokens": 16, "kind": "train"}
    ran = {}
    for arm in ("joined", "apart"):
        call, draw = tool.joined(cell, arm)
        ran[arm] = jax.tree.map(np.asarray, call(*draw(0)))
    assert jax.tree.structure(ran["joined"]) == jax.tree.structure(ran["apart"])
    assert len(jax.tree.leaves(ran["joined"])) == 5
    for joined, apart in zip(jax.tree.leaves(ran["joined"]), jax.tree.leaves(ran["apart"]), strict=True):
        assert (joined.shape, joined.dtype) == (apart.shape, apart.dtype)
        assert np.isfinite(joined.astype(np.float32)).all() and np.isfinite(apart.astype(np.float32)).all()


# ---------------------------------------------------------------------------
# tools/trace_window.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# tools/reference_runs/scoreboard.py
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# tools/benchmark_host_offload.py
# ---------------------------------------------------------------------------

def test_the_host_offload_benchmark_counts_each_parameter_in_the_memory_space_it_was_compiled_for():
    """A program compiled with one argument in pinned host memory and one on the device counts one in each,
    as its compiled input shardings name them."""
    tool = load("benchmark_host_offload")
    device = jax.devices()[0]
    host = jax.sharding.make_single_device_sharding(device, memory_kind="pinned_host")
    resident = jax.sharding.make_single_device_sharding(device, memory_kind="device")
    compiled = jax.jit(lambda banked, x: x + 1.0, in_shardings=(host, resident), keep_unused=True).lower(
        jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32)).compile()
    assert tool.entry_spaces(compiled) == {"pinned_host": 1, "device": 1}


# ---------------------------------------------------------------------------
# tools/benchmark_quantized_serving.py
# ---------------------------------------------------------------------------

def test_the_quantized_serving_benchmark_samples_through_the_task_and_reads_its_real_rows(tmp_path):
    """The benchmark's samples are the task's own walk and decode, read back as their real rows: a
    pixel-space model's too, which has no autoencoder, and its twelve prompts once on eight devices,
    which the walk pads to sixteen rows, so quality() scores twelve images against twelve prompts."""

    from dew.diffusion import DirectPredictionTransform, FlowMatchingScheduler, Process
    from dew.inference import TextToImage
    from dew.inputs import Field, InputSpec
    from dew.sampling import Euler

    class Zero(nn.Module):
        def __call__(self, x, time, train=False):
            return jnp.zeros_like(x)

    tool = load("benchmark_quantized_serving")
    pipe = TextToImage(Zero(), Process(FlowMatchingScheduler(), DirectPredictionTransform()),
                       InputSpec(Field("image", (2, 2, 1))), {}, steps=1, guidance=None, solver=Euler())
    pixels, found = tool.sample(pipe, 0)
    assert pixels.shape == (len(tool.PROMPTS), 2, 2, 1) and pixels.dtype == np.uint8
    assert found == {"latents": 0, "pixels": 0}
    # Its timed forward is the denoiser's program over the model, which sampling compiles through (3032).
    class Scaled(nn.Module):
        @nn.compact
        def __call__(self, x, time, train=False):
            return x * self.param("scale", nn.initializers.ones, ())

    scaled = TextToImage(Scaled(), Process(FlowMatchingScheduler(), DirectPredictionTransform()),
                         InputSpec(Field("image", (2, 2, 1))), {"params": {"scale": jnp.ones(())}}, steps=1,
                         guidance=None, solver=Euler())
    # The model's program's options reach the timed executable: an option `compiled_with` adds is one of
    # them, and a bare jit of the step dumps nothing (row 3062); the prompts' own programs dump apart.
    dumps = tmp_path / "dumps"
    from dew.nn.kernels import options

    with options.compiled_with({"xla_dump_to": str(dumps)}):
        row = tool.forward(scaled)
    assert row["forward_ms"] > 0 and row["weights_mib"] >= 0
    assert any(dumps.glob("*jit_step*.txt"))


# ---------------------------------------------------------------------------
# tools/check_distribution.py
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# tools/torch_optim_reference.py
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# tools/lint_slop.py
# ---------------------------------------------------------------------------

def test_a_plugin_package_checks_its_own_source_with_dews_rules(tmp_path):
    """#46: `--root` and `--package` point the gate at another checkout, whose
    `src/<package>` gets the contract rules and whose own modules SLOP008
    will not see patched."""
    lint = load("lint_slop")
    (tmp_path / "src" / "sparx").mkdir(parents=True)
    (tmp_path / "src" / "sparx" / "graph.py").write_text(
        "def edges(table: dict[str, object]):\n    return table\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_graph.py").write_text(
        "def test_edges(monkeypatch):\n    monkeypatch.setattr('sparx.graph.edges', len)\n")
    modules = list(lint.collect(["src/sparx", "tests"], tmp_path, "sparx"))
    found = sorted((module.relative, finding.code) for module in modules for finding in lint.check(module))
    assert found == [("src/sparx/graph.py", "SLOP002"), ("tests/test_graph.py", "SLOP008")]
    assert lint.main(["--root", str(tmp_path), "--package", "sparx"]) == 1


def assert_reported(tmp_path, path: str, source: str, code: str, lines: tuple[int, ...]) -> None:
    """`source`, written at `path` in a sparx checkout, is reported as `code` at `lines` and nowhere else."""
    assert linted(tmp_path, {path: source}) == [(path, line, code) for line in lines]


def test_a_suppression_is_reported_in_every_file_and_a_string_or_function_that_spells_one_is_not(tmp_path):
    """SLOP003 runs in the suite and the tools as in the source: an ignore comment,
    `typing.cast` however it was imported, and a warning filter whose action is
    "ignore" are each reported. A string that spells a comment, a function of the
    file's own named `cast`, a filter that makes warnings errors, and an import kept
    for the registry entry it makes are not."""
    found = linted(tmp_path, {
        "src/sparx/graph.py": "EDGES = 1\n",
        "tests/test_graph.py": (
            "import warnings\n"
            "from typing import cast as as_type\n"
            "import pytest\n"
            "import sparx.plugins  # noqa: F401  (registers the kind)\n"
            "WIDTH = 1  # noqa: E501\n"
            "SPELLED = 'x = 1  # noqa: E501'\n"
            "def cast(value):\n"
            "    return value\n"
            "@pytest.mark.filterwarnings('ignore::DeprecationWarning')\n"
            "def test_quiet():\n"
            "    warnings.simplefilter('ignore')\n"
            "    with warnings.catch_warnings(action='ignore'):\n"
            "        assert as_type(int, cast(1))\n"
            "@pytest.mark.filterwarnings('error')\n"
            "def test_loud():\n"
            "    warnings.filterwarnings(action='error')\n"
            "@pytest.mark.filterwarnings('error', 'ignore::DeprecationWarning')\n"
            "def test_quiet_after_all():\n"
            "    pass\n"),
        "tools/report.py": ("from typing_extensions import cast\n"
                            "COUNT: int = '1'  # type: ignore[assignment]\n"
                            "WIDTH = cast(int, COUNT)\n"),
    })
    assert found == [*(("tests/test_graph.py", line, "SLOP003") for line in (5, 9, 11, 12, 13, 17)),
                     ("tools/report.py", 2, "SLOP003"), ("tools/report.py", 3, "SLOP003")]


def test_a_first_party_patch_is_reported_however_its_owner_was_imported_and_a_boundary_is_not(tmp_path):
    """SLOP008: a first-party module's member or table replaced in a test is reported through an
    alias, a from-import or a local import, by setattr, delattr, setitem or delitem, and a member
    named like a seam (`narrowed_paths`) is none. The clock, a Hub snapshot and a subprocess are
    boundaries a test may replace."""
    found = linted(tmp_path, {
        "src/sparx/graph.py": "EDGES = {}\n",
        "tests/test_graph.py": (
            "import time\n"
            "import sparx.graph as g\n"
            "from sparx import graph\n"
            "def test_alias(monkeypatch):\n"
            "    monkeypatch.setattr(g, 'narrowed_paths', dict)\n"
            "def test_table(monkeypatch):\n"
            "    monkeypatch.setitem(graph.EDGES, 'edge', 1)\n"
            "    monkeypatch.delitem(g.EDGES, 'edge')\n"
            "def test_local(monkeypatch):\n"
            "    from sparx.graph import EDGES as edges\n"
            "    monkeypatch.setitem(edges, 'edge', 1)\n"
            "    monkeypatch.delattr(graph, 'narrowed_paths')\n"
            "def test_boundaries(monkeypatch):\n"
            "    monkeypatch.setattr(time, 'sleep', lambda seconds: None)\n"
            "    monkeypatch.setattr(graph, 'snapshot', lambda: None)\n"
            "    monkeypatch.setattr('sparx.graph.subprocess.run', print)\n"),
    })
    assert found == [("tests/test_graph.py", line, "SLOP008") for line in (5, 7, 8, 11, 12)]


def test_a_test_that_skips_on_its_own_packages_import_is_reported(tmp_path):
    """SLOP015: a test that reaches its own package through `pytest.importorskip`,
    however it imports the skip, turns an import the package breaks into a skip; an
    optional dependency's skip, or a package that only shares the prefix, is not reported."""
    found = linted(tmp_path, {
        "src/sparx/graph.py": "EDGES = 1\n",
        "tests/test_graph.py": ("import pytest\n"
                                "from pytest import importorskip\n"
                                "graph = pytest.importorskip('sparx.graph')\n"
                                "sparx = importorskip('sparx')\n"
                                "torch = pytest.importorskip('torch')\n"
                                "near = pytest.importorskip('sparxish')\n"
                                "named = pytest.importorskip(modname='sparx.graph')\n"
                                "optional = pytest.importorskip(modname='torch')\n"),
    })
    assert found == [("tests/test_graph.py", line, "SLOP015") for line in (3, 4, 7)]


def test_a_choice_keyed_on_the_device_generation_is_reported_outside_the_target_table(tmp_path):
    """SLOP016: the device's generation, `device_generation()` or a `gpu_target()`'s `.generation`,
    however imported, and through a name bound to it in the function, its module or a class body,
    compared with or prefix-matched against one the source spells, matched against a spelled case,
    cut up, or used as a table's key or attribute name, is reported outside nn/kernels/generation.py.
    A value is read before its name takes it, and a comprehension's first iterable before its targets.
    Comparing it with a recorded generation, reading a fact off the target, passing it to a function
    (a `getattr` of the caller's among them), a name rebound to something else or shadowed by a
    parameter or a comprehension (a lambda's in it too), and a class attribute, which no method reads
    as a name, are not."""
    found = linted(tmp_path, {
        "src/sparx/nn/kernels/generation.py": (
            "def device_generation():\n"
            "    return 'sm80'\n"
            "def gpu_target(name=None):\n"
            "    return name\n"
            "def wide():\n"
            "    return device_generation().startswith('sm')\n"),
        "src/sparx/tiles.py": (
            "from sparx.nn.kernels import generation as hardware\n"
            "from sparx.nn.kernels.generation import device_generation, gpu_target\n"
            "TILES = {'sm80': 4096}\n"
            "def tile():\n"
            "    return TILES.get(device_generation(), 1024)\n"
            "def held():\n"
            "    target = hardware.gpu_target()\n"
            "    return 0 if target.generation == 'sm90' else 1\n"
            "def narrow():\n"
            "    named = device_generation()\n"
            "    return named.startswith('sm8') or int(named[2:]) > 89 or named in ('sm86', 'sm89')\n"
            "def measured(on):\n"
            "    named = device_generation()\n"
            "    return named != on and gpu_target().shared_limit and gpu_target(named) and print(named)\n"
            "GENERATION = device_generation()\n"
            "def later():\n"
            "    return lambda: GENERATION == 'sm90' or getattr(TILES, GENERATION)\n"
            "class Launch:\n"
            "    PICK = TILES[device_generation()]\n"
            "def matched():\n"
            "    named: str = device_generation()\n"
            "    match named:\n"
            "        case 'sm90' | 'sm100':\n"
            "            return 0\n"
            "    return 1\n"
            "def relabeled(record):\n"
            "    named = device_generation()\n"
            "    named = record.label\n"
            "    return named == 'label' or [named == 'sm80' for named in record.names]\n"
            "def shadowed(GENERATION):\n"
            "    return GENERATION == 'sm80'\n"
            "def listed(record):\n"
            "    named = device_generation()\n"
            "    return [named == 'sm80' for named in record.names] and named == 'sm90'\n"
            "def looked_up(TILES):\n"
            "    named = device_generation()\n"
            "    named = TILES[named]\n"
            "    return named\n"
            "def iterated(TILES):\n"
            "    named = device_generation()\n"
            "    return [named for named in TILES[named]]\n"
            "class Scoped:\n"
            "    LABEL = device_generation()\n"
            "    def method(self):\n"
            "        return LABEL == 'label'\n"
            "def deferred(records):\n"
            "    named = device_generation()\n"
            "    return [lambda: named == 'label' for named in records]\n"
            "def passed(getattr, TILES):\n"
            "    return getattr(TILES, device_generation())\n"
            "def copied(TILES):\n"
            "    named = device_generation()\n"
            "    named: str = named\n"
            "    return TILES[named]\n"
            "def relabeled_inside():\n"
            "    named = device_generation()\n"
            "    [(named := label) for label in ('label',)]\n"
            "    held = [(found := device_generation()) for _ in ()]\n"
            "    return named == 'label' or held and found == 'sm80'\n"
            "def later_or_inner(TILES):\n"
            "    named = device_generation()\n"
            "    deferred = ((named := label) for label in ('label',))\n"
            "    inner = [lambda: (named := 'label') for _ in ('x',)]\n"
            "    return TILES[named], deferred, inner\n"),
    })
    assert found == [("src/sparx/tiles.py", line, "SLOP016")
                     for line in (5, 8, 11, 11, 11, 17, 17, 19, 22, 34, 37, 41, 54, 59, 64)]


def test_a_test_that_checks_wording_or_source_text_is_reported_and_one_that_checks_behaviour_is_not(tmp_path):
    """SLOP011: `match=` on pytest's raise, a read of a function's source and a
    test that names a source file each prove text, not behaviour, however the
    test imports them. A raise without `match`, another object's `raises`, a
    local `getsource`, and a library that names its own file, are not reported."""
    found = linted(tmp_path, {
        "src/sparx/graph.py": 'HOME = "src/sparx/graph.py"\n',
        "tests/test_graph.py": (
            "import inspect\n"
            "import pytest\n"
            "from inspect import getsource as source\n"
            "from pytest import raises as refused\n"
            "from sparx import graph\n"
            "def test_wording():\n"
            "    with pytest.raises(ValueError, match='empty'):\n"
            "        graph.edges({})\n"
            "    with refused(ValueError, match='empty'):\n"
            "        graph.edges({})\n"
            "def test_source():\n"
            "    assert 'return' in inspect.getsource(graph) + source(graph)\n"
            "def test_file():\n"
            "    assert open('src/sparx/graph.py').read()\n"
            "def test_refusal(table):\n"
            "    def source():\n"
            "        return ''\n"
            "    with pytest.raises(ValueError), table.raises(ValueError, match='empty'):\n"
            "        graph.edges({source(): 1, table().inspect.getsource(graph): 2})\n"
            "def test_imported_here():\n"
            "    from pytest import raises as source\n"
            "    with source(ValueError, match='empty'):\n"
            "        graph.edges({})\n"
            "class TestReading:\n"
            "    from inspect import getsource as read\n"
            "    def test_default(self, text=read(graph)):\n"
            "        assert text\n"
            "def test_comprehension(readers):\n"
            "    import inspect\n"
            "    assert [inspect.getsource() for inspect in readers]\n"
            "def test_lambda_default(text=(lambda inspect: inspect.getsource())(graph)):\n"
            "    assert text\n"
            "class TestClassComprehension:\n"
            "    from inspect import getsource as read\n"
            "    texts = [read(graph) for _ in range(1)]\n"),
    })
    assert found == [("tests/test_graph.py", line, "SLOP011") for line in (7, 9, 12, 12, 14, 22, 26)]


def test_an_errors_or_a_processs_wording_is_reported_and_its_parsed_output_is_not(tmp_path):
    """SLOP011: a sentence the test spells, looked for in a raised error's text (`str` or `repr` of
    an `except` name or of `pytest.raises`'s value, imported under another name too) or in a
    process's `stdout` or `stderr`, by `in`, `==`, `startswith`, `endswith` or `count`, proves
    wording. A refusal's type, a process's exit code, a value the process prints and the test
    parses, and an error's own attribute hold behaviour, as does a process's whole output compared
    with the value it computes, and are not reported."""
    assert_reported(tmp_path, "tests/test_refusal.py", ("import json\n"
        "import subprocess\n"
        "import pytest\n"
        "def test_caught():\n"
        "    try:\n"
        "        int('x')\n"
        "    except ValueError as error:\n"
        "        assert 'invalid literal' in str(error)\n"
        "def test_raised():\n"
        "    with pytest.raises(ValueError) as raised:\n"
        "        int('x')\n"
        "    assert str(raised.value).startswith('invalid')\n"
        "    assert repr(raised.value) == 'ValueError()'\n"
        "def test_aliased():\n"
        "    from pytest import raises as refused\n"
        "    with refused(ValueError) as caught:\n"
        "        int('x')\n"
        "    assert str(caught.value).startswith('invalid')\n"
        "def test_process():\n"
        "    done = subprocess.run(['false'], capture_output=True, text=True)\n"
        "    assert 'refused' in done.stderr\n"
        "    assert done.stdout.count('saved')\n"
        "def test_behaviour():\n"
        "    with pytest.raises(ValueError) as raised:\n"
        "        int('x')\n"
        "    assert raised.type is ValueError\n"
        "    done = subprocess.run(['true'], capture_output=True, text=True)\n"
        "    assert done.returncode == 0\n"
        "    assert json.loads(done.stdout) == {'refused': True}\n"
        "    assert done.stdout.split()[-1] == 'Scalar'\n"
        "    assert done.stdout == '42\\n'\n"
        "    try:\n"
        "        int('x')\n"
        "    except ValueError as error:\n"
        "        assert error.args\n"), "SLOP011", (8, 12, 13, 18, 21, 22))


def test_a_kernel_file_read_on_a_clock_is_at_the_process_boundary_and_a_named_one_is_not(tmp_path):
    """The kernel's accounting of a process, read from its /proc files, is outside the process, so a
    high-water sampled on a clock reading one is at that boundary (SLOP018); a loop that only names such a
    file, or makes a path of it it never reads, is not."""
    assert_reported(tmp_path, "src/sparx/pages.py", ("from pathlib import Path\n"
        "def pages():\n"
        "    return Path('/proc/self/smaps_rollup').read_text()\n"
        "def high_water(done):\n"
        "    while not done.wait(0.002):\n"
        "        pages()\n"
        "def labelled(done):\n"
        "    label = '/proc/self/status'\n"
        "    while not done.wait(0.002):\n"
        "        label.upper()\n"
        "def named(done):\n"
        "    status = Path('/proc/self/status')\n"
        "    while not done.wait(0.002):\n"
        "        status.name\n"), "SLOP018", (9, 13))


def test_a_sleep_a_poll_or_a_retry_is_reported_where_nothing_leaves_the_process(tmp_path):
    """SLOP018: in the package's source, a sleep, a timed wait round a loop (a poll) and a retry of
    one piece of work are reported where the function deals with no subprocess, network, service or
    other process, itself or through the module's functions and methods it calls. A timed wait made
    once is a deadline, a future's wait is the deadline of work handed elsewhere, a loop over items
    that skips the failed ones retries nothing, and a retry or a sleep beside a subprocess is at its
    boundary. A method or a function named like another, a definition only defined, a parameter
    or a local import called, a helper of an enclosing function, a class body run where it is
    defined, and a nested loop's or a `match`'s exits are each read as what they are; a failure
    that falls through to the loop's exit retries nothing. A notebook's display reaches its frontend,
    another process, so its frames redrawn on a clock are at that boundary, while a representation
    built round a loop publishes nothing."""
    assert_reported(tmp_path, "src/sparx/waits.py", ("import concurrent.futures\n"
        "import subprocess\n"
        "import time\n"
        "def poll(done):\n"
        "    while not done.wait(0.1):\n"
        "        pass\n"
        "def nap():\n"
        "    time.sleep(1)\n"
        "def deadline(done):\n"
        "    return done.wait(5)\n"
        "def retry(work):\n"
        "    for _ in range(3):\n"
        "        try:\n"
        "            return work()\n"
        "        except OSError:\n"
        "            continue\n"
        "    return None\n"
        "def each(steps):\n"
        "    for step in steps:\n"
        "        try:\n"
        "            step()\n"
        "        except OSError:\n"
        "            continue\n"
        "def run(command):\n"
        "    return subprocess.run(command, check=True)\n"
        "def external(command):\n"
        "    for _ in range(3):\n"
        "        try:\n"
        "            return run(command)\n"
        "        except subprocess.CalledProcessError:\n"
        "            time.sleep(1)\n"
        "    return None\n"
        "def futures(pending):\n"
        "    while pending:\n"
        "        done, pending = concurrent.futures.wait(pending)\n"
        "class Waiting:\n"
        "    def run(self):\n"
        "        time.sleep(1)\n"
        "class Other:\n"
        "    def run(self):\n"
        "        return 1\n"
        "def given(run):\n"
        "    run()\n"
        "    time.sleep(1)\n"
        "def defined():\n"
        "    def helper():\n"
        "        subprocess.run(['true'])\n"
        "    time.sleep(1)\n"
        "def after(work):\n"
        "    while True:\n"
        "        try:\n"
        "            work()\n"
        "        except ValueError:\n"
        "            continue\n"
        "        break\n"
        "def inner(rows):\n"
        "    for index in range(len(rows)):\n"
        "        try:\n"
        "            for row in rows[index]:\n"
        "                break\n"
        "        except ValueError:\n"
        "            continue\n"
        "def counted():\n"
        "    from math import factorial as run\n"
        "    run(5)\n"
        "    time.sleep(1)\n"
        "def outer():\n"
        "    def helper():\n"
        "        subprocess.run(['true'])\n"
        "    def enclosed():\n"
        "        helper()\n"
        "        time.sleep(1)\n"
        "    enclosed()\n"
        "def classy():\n"
        "    class Probe:\n"
        "        subprocess.run(['true'])\n"
        "    time.sleep(1)\n"
        "def once(work):\n"
        "    for _ in range(3):\n"
        "        try:\n"
        "            work()\n"
        "        except ValueError:\n"
        "            failed = True\n"
        "        break\n"
        "def matched(work):\n"
        "    while True:\n"
        "        try:\n"
        "            match work():\n"
        "                case None:\n"
        "                    break\n"
        "        except ValueError:\n"
        "            continue\n"
        "def frames(done, frame):\n"
        "    from IPython.display import update_display\n"
        "    while not done.wait(0.125):\n"
        "        update_display(frame(), display_id='panel', raw=True)\n"
        "def built(done):\n"
        "    from IPython.display import HTML\n"
        "    while not done.wait(0.125):\n"
        "        HTML('<b>waiting</b>')\n"), "SLOP018", (5, 8, 12, 38, 44, 48, 50, 66, 86, 99))


def test_a_feature_detected_by_its_exception_is_reported(tmp_path):
    """SLOP019: a handler of the ImportError, ModuleNotFoundError or AttributeError a missing feature
    raises, by any name it is imported as, that carries on instead of raising, in the package's
    source. One that raises, naming what to install, requires the feature and is not reported, as
    is one whose class body raises where it is defined; a raise in a function the handler only
    defines is no raise of its own, and one that raises on some paths carries on along the rest. A
    `finally` that completes resumes the raise it interrupted, and a `match` whose last case
    catches all, through `as` or `|`, leaves by its cases alone, unless a guard lets it through."""
    assert_reported(tmp_path, "src/sparx/features.py", ("from builtins import ImportError as Missing\n"
        "def optional():\n"
        "    try:\n"
        "        import yaml\n"
        "    except ImportError:\n"
        "        yaml = None\n"
        "    return yaml\n"
        "def required():\n"
        "    try:\n"
        "        import yaml\n"
        "    except ModuleNotFoundError as error:\n"
        "        raise RuntimeError('install sparx[yaml]') from error\n"
        "    return yaml\n"
        "def attribute(module):\n"
        "    try:\n"
        "        return module.fast\n"
        "    except AttributeError:\n"
        "        return module.slow\n"
        "def aliased():\n"
        "    try:\n"
        "        import yaml\n"
        "    except (ValueError, Missing):\n"
        "        def later():\n"
        "            raise RuntimeError('never')\n"
        "        yaml = None\n"
        "    return yaml\n"
        "def strict():\n"
        "    try:\n"
        "        import yaml\n"
        "    except ImportError:\n"
        "        class Missing:\n"
        "            raise RuntimeError('install sparx[yaml]')\n"
        "    return yaml\n"
        "def unrelated():\n"
        "    try:\n"
        "        import yaml\n"
        "    except ImportError as error:\n"
        "        if error.name != 'yaml':\n"
        "            raise\n"
        "        yaml = None\n"
        "    return yaml\n"
        "def released(lock):\n"
        "    try:\n"
        "        import yaml\n"
        "    except ImportError as error:\n"
        "        try:\n"
        "            raise RuntimeError('install sparx[yaml]') from error\n"
        "        finally:\n"
        "            lock.release()\n"
        "    return yaml\n"
        "def released_fallback(lock):\n"
        "    try:\n"
        "        import yaml\n"
        "    except ImportError:\n"
        "        try:\n"
        "            yaml = None\n"
        "        finally:\n"
        "            lock.release()\n"
        "    return yaml\n"
        "def aliased_catch_all(name):\n"
        "    try:\n"
        "        import yaml\n"
        "    except ImportError as error:\n"
        "        match name:\n"
        "            case 'yaml':\n"
        "                raise RuntimeError('install sparx[yaml]') from error\n"
        "            case _ as other:\n"
        "                raise RuntimeError(f'install {other}') from error\n"
        "    return yaml\n"
        "def or_catch_all(name):\n"
        "    try:\n"
        "        import yaml\n"
        "    except ImportError as error:\n"
        "        match name:\n"
        "            case 'yaml' | _:\n"
        "                raise RuntimeError('install sparx[yaml]') from error\n"
        "    return yaml\n"
        "def guarded_catch_all(name):\n"
        "    try:\n"
        "        import yaml\n"
        "    except ImportError as error:\n"
        "        match name:\n"
        "            case _ if name:\n"
        "                raise RuntimeError('install sparx[yaml]') from error\n"
        "        yaml = None\n"
        "    return yaml\n"), "SLOP019", (5, 17, 22, 37, 54, 81))


def test_a_bare_jit_anywhere_in_the_package_is_reported(tmp_path):
    """SLOP025: in any package of `src/<package>`, a bare `jax.jit` as a decorator, a call, within
    functools.partial or imported by its own name, and a bare `jax.pmap`, are reported; a program that
    compiles through Dew's compile point is not, nor a jit in the tests or the tools."""
    rollout = ("import functools\n"
               "import jax\n"
               "from jax import jit\n"
               "from sparx.nn.kernels.options import owned_program, program\n"
               "@jax.jit\n"
               "def acted(x): return x\n"
               "stepped = jax.jit(acted)\n"
               "partial = functools.partial(jax.jit, static_argnums=0)\n"
               "imported = jit(acted)\n"
               "compiled = owned_program(acted)\n"
               "shared = program(acted)\n"
               "mapped = jax.pmap(acted)\n")
    for package in ("rl", "training", "checkpoints"):
        assert_reported(tmp_path / package, f"src/sparx/{package}/rollout.py", rollout, "SLOP025",
                        (5, 7, 8, 9, 12))
    assert linted(tmp_path / "suite", {"tests/test_rollout.py": rollout, "tools/rollout.py": rollout}) == []


def test_a_pallas_call_outside_the_launch_point_is_reported(tmp_path):
    """SLOP027: in `src/<package>`, `jax.experimental.pallas.pallas_call` by any name it is imported as,
    called or passed on, is reported outside the launch point (`nn/kernels/launches.py`), whose
    `pallas_call` holds each launch to the per-shard boundary (rows 1897, 1923); a call of the launch
    point's is not, nor a Pallas call in the tests or the tools."""
    kernel = ("import functools\n"
              "from jax.experimental import pallas as pl\n"
              "from jax.experimental.pallas import pallas_call\n"
              "from sparx.nn.kernels import launches\n"
              "out = pl.pallas_call(lambda r: None, out_shape=None)\n"
              "named = pallas_call(lambda r: None, out_shape=None)\n"
              "partial = functools.partial(pl.pallas_call, grid=(1,))\n"
              "launched = launches.pallas_call(lambda r: None, out_shape=None)\n")
    for package in ("nn/kernels", "nn"):
        assert_reported(tmp_path / package.replace("/", "_"), f"src/sparx/{package}/kernel.py", kernel,
                        "SLOP027", (5, 6, 7))
    point = "from jax.experimental import pallas as pl\ncall = pl.pallas_call\n"
    assert linted(tmp_path / "point", {"src/sparx/nn/kernels/launches.py": point}) == []
    assert linted(tmp_path / "suite", {"tests/test_kernel.py": kernel, "tools/kernel.py": kernel}) == []


ROLLOUT = ("import functools\n"
           "from sparx.nn.kernels.options import OuterProgram, OuterProgram as Compiled, owned_program\n"
           "@OuterProgram\n"
           "def decorated(x): return x\n"
           "called = OuterProgram(decorated)\n"
           "@functools.partial(OuterProgram, static_argnums=0)\n"
           "def partial(x): return x\n"
           "aliased = Compiled(decorated, donate_argnums=0)\n"
           "owned = owned_program(decorated)\n"
           "def accepts(program: OuterProgram) -> tuple[OuterProgram, ...]:\n"
           "    return (program,)\n")
"""SLOP025's site: an `OuterProgram` built by a call, a `functools.partial` over it, a decorator and an
alias of its name (lines 3, 5, 6, 8); its name in an annotation and a program built by `owned_program`,
which it is not."""

DERIVATIVE_SITE = ("import functools\n"
                   "import jax\n"
                   "from jax import custom_jvp\n"
                   "from jax.custom_derivatives import custom_vjp\n"
                   "from sparx.nn import derivatives\n"
                   "@jax.custom_vjp\n"
                   "def clipped(x): return x\n"
                   "partial = functools.partial(jax.custom_jvp, nondiff_argnums=(1,))\n"
                   "@custom_jvp\n"
                   "def smoothed(x): return x\n"
                   "rounded = custom_vjp(clipped)\n"
                   "declared = derivatives.declared_derivative("
                   "derivative_kinds.Algebra(), clipped, clipped, clipped)\n")
"""SLOP026's site: `jax.custom_vjp` and `jax.custom_jvp` as a decorator, within functools.partial, imported by
their own names and by their module's path (lines 6, 8, 9, 11); a derivative declared through the
derivatives module's functions, which it is not."""


SOFTPLUS_SITE = ("import jax\n"
                 "from jax.nn import softplus\n"
                 "from flax import linen as nn\n"
                 "from sparx.nn import precision\n"
                 "a = jax.nn.softplus(1.0)\n"
                 "b = softplus(1.0)\n"
                 "c = nn.softplus(1.0)\n"
                 "d = precision.softplus(1.0)\n"
                 "e = jax.nn.log_sigmoid(1.0)\n"
                 "f = nn.log_sigmoid(1.0)\n")
"""SLOP030's site: JAX's softplus by its module's path and imported by its own name, Flax's, and both's
log-sigmoid (lines 5, 6, 7, 9, 10); the package's own softplus, which it is not."""

SILU_SITE = ("import jax\nimport flax.linen as nn\nfrom jax.nn import silu\n"
             "from sparx.nn import activations\n"
             "a = jax.nn.silu(1.0)\n"
             "b = silu(1.0)\n"
             "c = nn.swish\n"
             "d = activations.silu(1.0)\n"
             "e = jax.nn.sigmoid(1.0)\n"
             "f = activations.logistic(1.0)\n")
"""SLOP031's site: JAX's silu by its module's path and imported by its own name, Flax's swish passed as a
value, JAX's sigmoid (lines 5, 6, 7, 9); the package's own silu and logistic, which it is not."""


@pytest.mark.parametrize(("code", "site", "packages", "lines", "owner"), [
    ("SLOP025", ROLLOUT, ("rl", "objectives", "training"), (3, 5, 6, 8),
     ("src/sparx/nn/kernels/options.py",
      "from sparx.nn.kernels.options import OuterProgram\nfine = OuterProgram(None)\n")),
    ("SLOP026", DERIVATIVE_SITE, ("nn", "precision", "sampling"), (6, 8, 9, 11),
     ("src/sparx/nn/derivatives.py", "import jax\n@jax.custom_vjp\ndef rule(x): return x\n")),
    ("SLOP030", SOFTPLUS_SITE, ("nn", "rl", "objectives"), (5, 6, 7, 9, 10),
     ("src/sparx/nn/precision.py", "import jax\nfine = jax.nn.softplus(1.0)\n")),
    ("SLOP031", SILU_SITE, ("nn", "rl", "objectives"), (5, 6, 7, 9),
     ("src/sparx/nn/activations.py", "import jax\nfine = jax.nn.silu(1.0)\n")),
], ids=["outer program", "custom derivative", "softplus", "silu"])
def test_a_construct_built_outside_its_owner_module_is_reported(tmp_path, code, site, packages, lines, owner):
    """SLOP025, SLOP026, SLOP030 and SLOP031: a construct one module of `src/<package>` owns (the compile
    point's `OuterProgram`, JAX's custom derivatives, softplus, silu) is reported wherever its site builds it
    in any package but that module, and not in the owner, the tests or the tools. Its findings alone: a custom
    derivative's site is SLOP028's too, which reads whether it declares its contract."""
    def found(root, files: dict[str, str]) -> list[tuple[str, int, str]]:
        return [entry for entry in linted(root, files) if entry[2] == code]

    for package in packages:
        path = f"src/sparx/{package}/site.py"
        assert found(tmp_path / package, {path: site}) == [(path, line, code) for line in lines]
    path, text = owner
    assert found(tmp_path / "owner", {path: text}) == []
    assert found(tmp_path / "suite", {"tests/test_site.py": site, "tools/site.py": site}) == []


def test_a_binders_statement_names_its_contract_written_in_place_or_by_name(tmp_path):
    """SLOP028: the binder's call (`bind`) declares the contract its statement names, the statement written
    as its first argument or a name the module binds to one; a statement naming no contract test is
    reported where it is bound, and a primitive's `bind` makes no derivative."""
    site = ("from sparx.nn.derivatives import Realization, Statement, bind\n"
            "HELD = Statement('test_held', meaning=abs)\n"
            "UNHELD = Statement('test_absent', meaning=abs)\n"
            "held = bind(HELD, Realization(abs))\n"
            "unheld = bind(UNHELD, Realization(abs))\n"
            "inline = bind(Statement('test_absent', meaning=abs), Realization(abs))\n"
            "def traced(primitive, x):\n"
            "    return primitive.bind(x)\n")
    found = linted(tmp_path, {"src/sparx/nn/site.py": site,
                              "tests/test_contracts_site.py": "def test_held():\n    pass\n"})
    assert [entry for entry in found if entry[2] == "SLOP028"] == [
        ("src/sparx/nn/site.py", 5, "SLOP028"), ("src/sparx/nn/site.py", 6, "SLOP028")]


def test_a_module_rebound_for_every_caller_is_reported_outside_the_suite(tmp_path):
    """SLOP012: a script that replaces or deletes the package's own functions,
    by any assignment or `setattr`, and a library that does so to anything it
    imported, a sibling module by a relative import included, change them for
    every caller. A script's rebinding of another library, an interpreter
    hook however it is spelled, and an attribute of an object a scope holds
    as its own name or reaches from a call are not reported; each scope
    reads its own imports, and a comprehension's names stay in it."""
    found = linted(tmp_path, {
        "src/sparx/conv.py": "",
        "src/sparx/graph.py": (
            "import sys\n"
            "import sys as system\n"
            "import json\n"
            "from . import conv\n"
            "class Edges:\n"
            "    pass\n"
            "def install():\n"
            "    json.dumps = repr\n"
            "    conv.convolve = print\n"
            "    sys.excepthook = print\n"
            "    system.displayhook = print\n"
            "    setattr(sys, 'breakpointhook', print)\n"
            "def fill(json):\n"
            "    conv = Edges()\n"
            "    conv.count = 0\n"
            "    json.dumps = repr\n"
            "    Edges().json.dumps = repr\n"
            "def after_comprehension():\n"
            "    [conv for conv in (Edges(),)]\n"
            "    conv.convolve = repr\n"
            "def rebuilt():\n"
            "    import json\n"
            "    json = Edges()\n"
            "    json.count = 0\n"
            "def install_again(json):\n"
            "    import json\n"
            "    json.dumps = repr\n"),
        "tools/bench.py": (
            "import json\n"
            "from sparx import graph\n"
            "import sparx.graph\n"
            "import sparx.graph as sys\n"
            "graph.install = print\n"
            "setattr(sparx.graph, 'install', print)\n"
            "graph.install: object = print\n"
            "graph.install, graph.edges = print, repr\n"
            "del graph.edges\n"
            "sys.excepthook = print\n"
            "json.dumps = repr\n"
            "def fill(graph):\n"
            "    graph.count = 0\n"
            "def first_party():\n"
            "    from sparx import graph as engine\n"
            "    engine.run = repr\n"
            "def third_party():\n"
            "    import json as engine\n"
            "    engine.run = repr\n"
            "def defined():\n"
            "    class graph:\n"
            "        pass\n"
            "    graph.run = repr\n"),
    })
    assert found == [*[("src/sparx/graph.py", line, "SLOP012") for line in (8, 9, 20, 27)],
                     *[("tools/bench.py", line, "SLOP012") for line in (5, 6, 7, 8, 8, 9, 10, 16)]]


# ---------------------------------------------------------------------------
# tools/benchmark_data.py
# ---------------------------------------------------------------------------

def test_the_data_benchmark_times_a_chain_under_its_own_loading_unless_its_flags_set_one():
    """Without a `--loading.` flag the benchmark compiles the chain with no loading of its own, so the
    chain's `loading(...)` is what it times, as a run reads it; a flag sets the tool's, which the
    compile takes over the chain's."""
    from dew.data.dataset import Loading

    tool = load("benchmark_data")
    assert tool.benchmark(["--steps", "3"]).loading is None
    assert tool.benchmark(["--loading.workers", "2", "--steps", "3"]).loading == Loading(workers=2)


@pytest.mark.parametrize("timeline", [None, 0.01, 0.2])
def test_the_data_benchmark_checks_the_device_timelines_idle_and_reports_the_hosts_wait_beside_it(timeline):
    """The loop's wait in `next(reader)` overlaps the updates still running on the device, so a host
    that waits half of each step leaves the check to the device's own traced idle: it passes at 1%,
    fails at 20%, and a run with no accelerator to trace has no check."""
    tool = load("benchmark_data")
    device = None if timeline is None else {"device_idle_fraction": timeline,
                                            "device_input_idle_fraction": 0.0}

    def arm(engine):
        return {"workload": "text", "engine": engine, "loader": {"tokens_per_second": 100.0},
                "parent_rss_peak_bytes": 1, "worker_rss_peak_bytes": 1,
                "first_batch_from_open_seconds": 1.0,
                "training": {"data_wait_ms": 2.0, "step_ms": 2.0, "device_timeline": device}}

    [verdict] = tool.comparison([arm("dew"), arm("grain")])
    assert verdict["host_data_wait_fraction"] == 0.5
    checked = verdict["checks"].get("device_idle_under_5_percent")
    assert checked == (None if timeline is None else timeline < 0.05)


def test_an_image_pipeline_receipt_names_its_dataset_and_none_of_its_hosts_directories(tmp_path):
    """The image pipeline's receipt records its config as the data benchmark's does (tools/receipt_paths):
    the flowers' TFDS directory, given shell-expanded outside the checkout as its docstring lays it out
    (`<data dir>/oxford_flowers102/<version>`), as its dataset and version, a bucket's URI as given and a
    local file's URI as its path (rows 2872, 4209: a receipt recorded /home/<user>/..., then the version
    directory alone, and a gs:// path as gs:/bucket; the review of 4209: a file:// URI kept whole)."""
    tool = load("benchmark_image_pipeline")
    config = tool.Config(flowers=str(tmp_path / "data" / "oxford_flowers102" / "2.1.1"), out=tmp_path / "out")
    recorded = tool.recorded_config(config)
    assert recorded["flowers"] == "oxford_flowers102/2.1.1" and "out" not in recorded
    assert recorded["images"] == config.images
    bucket = "gs://tfds-data/datasets/oxford_flowers102/2.1.1"
    assert tool.recorded_config(tool.Config(flowers=bucket))["flowers"] == bucket
    local = (tmp_path / "data" / "oxford_flowers102" / "2.1.1").as_uri()
    assert tool.recorded_config(tool.Config(flowers=local))["flowers"] == "oxford_flowers102/2.1.1"


def test_the_disk_bank_and_host_offload_receipts_name_none_of_their_hosts_directories(tmp_path):
    """The disk-bank and host-offload benchmarks record their configs through tools/receipt_paths: a
    checkpoint, a trace and an output outside the checkout by name, none whole (row 4210: their receipts
    recorded resolved paths)."""
    banks = load("benchmark_disk_banks")
    config = banks.DiskConfig(checkpoint=tmp_path / "models" / "qwen3", trace=str(tmp_path / "trace"))
    assert banks.recorded_config(config) == {**dataclasses.asdict(config), "checkpoint": "qwen3",
                                            "trace": "trace"}
    offload = load("benchmark_host_offload")
    written = tmp_path / "offload.json"
    offload.main(offload.OffloadConfig(depths=[], out=str(written)))
    assert json.loads(written.read_text())["config"]["out"] == "offload.json"


def test_a_data_scaling_receipt_names_no_directory_of_the_host_that_ran_it(tmp_path):
    """The scaling receipt records its config's paths by their names outside the checkout (relative to it
    within), so a receipt written on a CI host or a workstation names none of its directories (a
    receipt recorded /home/ci/work/... and /armada/task/... paths)."""
    tool = load("benchmark_data")
    tool.run_scaling(tool.Scaling(output=tmp_path / "scaling.json", work=tmp_path / "work", shards=2,
                                  records=8, cycles=(1,), steps=2, warmup=0, batch=2, image_size=8))
    config = json.loads((tmp_path / "scaling.json").read_text())["config"]
    assert (config["output"], config["work"]) == ("scaling.json", "work")


def test_the_data_benchmark_counts_a_grain_packing_and_dews_alike_as_the_objective_counts_them():
    """The data benchmark counts a batch's tokens and work as the run's objective counts them
    (`real_lengths`, `training_flops`), whichever packer laid the batch out: Grain's first-fit
    windows, laid out as Dew's read lays its own (`Coordinated`), hold the same real tokens as Dew's
    windows of the same documents. An image's rows count, and its objective declares no work."""
    import grain.experimental as gx
    import grain.python as grain

    from dew.data.compile import compile
    from dew.data.dataset import DataPartition, Loading
    from dew.data.pipeline import Pipeline
    from dew.data.sources.memory import Memory
    from dew.data.steps.generic import Coordinated

    tool = load("benchmark_data")
    worker = tool.Worker("dew", "text", Path("in"), Path("out"), tool.Measurement(seq_len=8))
    objective = tool.objective_for(worker)
    documents = [{"text": np.arange(1, size + 1, dtype=np.int32)} for size in (3, 5, 2, 4, 6)]
    rows = grain.MapDataset.source(documents).to_iter_dataset()
    native = list(gx.FirstFitPackIterDataset(rows, length_struct={"text": 9}, num_packing_bins=2,
                                             shuffle_bins=False))
    stacked = {name: np.stack([window[name] for window in native]) for name in native[0]}
    laid = Coordinated(("text",), None).map(stacked)
    loader = compile(Pipeline(Memory(documents)).pack(9, bins=2).batch(len(native)), read="memory",
                     loading=Loading(workers=0, threads=1, read_buffer=0))
    reader = loader.train(DataPartition())
    try:
        ours = next(reader)
    finally:
        reader.close()
    expected = int(np.sum(objective.real_lengths(ours)))
    counted = [tool.batch_counts(batch, objective)["tokens"] for batch in (laid, ours)]
    assert counted == [expected, expected]
    work = tool.Counted(iter([laid]), objective)
    next(work)
    assert work.counts.get()["model_flops"] == objective.training_flops(None, ours) > 0
    image = tool.objective_for(tool.Worker("dew", "image", Path("in"), Path("out"), tool.Measurement()))
    pictures = tool.Counted(iter([{"image": np.zeros((2, 8, 8, 3), np.uint8)}]), image)
    next(pictures)
    assert {key: value for key, value in pictures.counts.get().items() if key != "padded_tokens"} == {
        "rows": 2, "tokens": 2, "model_flops": None}


def test_the_data_benchmark_rates_its_training_window_over_the_whole_mesh_as_the_trainer_does():
    """The data benchmark's training window is rated as the trainer's interval rates its steps
    (`dew.training.interval.throughput`): the objective's work on the host's whole batch over the peak of
    every device the step's mesh spans, not over one device's, and the compiled work, each device's, a
    lower bound beside the launches it left out (row 3023)."""
    from dew.nn.kernels.generation import gpu_target
    from dew.telemetry.instrumentation import StepFlops

    tool = load("benchmark_data")
    peak = gpu_target("a100").bf16_peak
    work, compiled = 3.0e13, StepFlops(2.0e12, 4.0e12)
    rates = tool.rated(2.0, 2, 16, compiled, work, 8, peak=peak)
    assert rates["model_mfu_bf16_peak"] == work / 8 / 2 / (2.0 / 2) / peak
    assert rates["hlo_utilization_bf16_peak"] == compiled.hardware / 2 / (2.0 / 2) / peak
    assert (rates["unsized_kernels_per_step"], rates["hlo_utilization_bound"]) == (0, "")
    uncounted = tool.rated(2.0, 2, 16, StepFlops(2.0e12, 4.0e12, 6.0), None, 8, peak=peak)
    assert uncounted["model_mfu_bf16_peak"] is None
    assert uncounted["hlo_utilization_bf16_peak"] == compiled.hardware / 2 / (2.0 / 2) / peak
    assert uncounted["unsized_kernels_per_step"] == 3.0
    assert uncounted["hlo_utilization_bound"] == "_lower_bound"
    # A loop counted at its stated bound: an upper bound, named so (train 1025's F3).
    bounded = tool.rated(2.0, 2, 16, StepFlops(2.0e12, 4.0e12, 0.0, 1.0e12), None, 8, peak=peak)
    assert bounded["hlo_utilization_bf16_peak"] == compiled.hardware / 2 / (2.0 / 2) / peak
    assert bounded["hlo_utilization_bound"] == "_upper_bound"


@pytest.mark.mesh
def test_the_data_benchmark_reports_a_steps_uncounted_launches_beside_its_utilization():
    """A step that runs a launch no count sizes (here LAPACK's Cholesky on a CPU, which no table
    knows) is reported as the trainer reports it, beside the launches it left out, so its compiled work
    reads as the lower bound it is, never as a complete count (row 3023)."""
    import itertools

    from dew.inputs import Field, InputSpec
    from dew.objectives.supervised import Supervised

    class Factored(nn.Module):
        @nn.compact
        def __call__(self, image):
            values = nn.Dense(3)(jnp.mean(image.astype(jnp.float32), axis=(1, 2)))
            gram = values.T @ values + jnp.eye(3)
            return values @ jnp.linalg.cholesky(gram)

    tool = load("benchmark_data")
    worker = tool.Worker("dew", "image", Path("in"), Path("out"),
                         tool.Measurement(batch=8, image_size=4, warmup=1, train_steps=2))
    objective = Supervised(Factored(), lambda outputs, batch: jnp.mean(jnp.square(outputs), axis=-1),
                           inputs=InputSpec(Field("image", (4, 4, 3))))
    batch = {"image": np.ones((8, 4, 4, 3), np.uint8)}
    measured = tool.training_measure(lambda: itertools.repeat(batch), objective, worker)
    assert measured["unsized_kernels_per_step"] >= 1
    assert measured["model_mfu_bf16_peak"] is None


def test_lint_slop_shares_alias_decoding_and_slop009_directs_deletion_first(tmp_path):
    """SLOP001/SLOP004 decode type/union aliases through one path across TypeAlias, AnnAssign and Assign,
    and SLOP009 directs removing dead or redundant logic before splitting a module."""
    lint = load("lint_slop")
    source = (
        "from typing import Any, TypeAlias, Union\n"
        "type Loose = dict[str, Any]\n"
        "Typed: TypeAlias = list[object]\n"
        "Assigned = int | Any\n"
        "Either = int | str\n"
        "TypedUnion: TypeAlias = Union[int, str]\n"
        "def narrow(x: Either, y: TypedUnion, z: int) -> int:\n"
        "    if isinstance(z, int):\n"
        "        return z\n"
        "    return x if isinstance(x, int) else (y if isinstance(y, int) else 0)\n"
    )
    found = linted(tmp_path, {"src/sparx/aliases.py": source})
    assert found == [
        ("src/sparx/aliases.py", 2, "SLOP002"),
        ("src/sparx/aliases.py", 3, "SLOP001"),
        ("src/sparx/aliases.py", 4, "SLOP001"),
        ("src/sparx/aliases.py", 8, "SLOP004"),
    ]
    big = tmp_path / "src/sparx/giant.py"
    big.write_text("X = 1\n" * 2501)
    size_findings = [f for f in lint.size(next(lint.collect(["src/sparx/giant.py"], tmp_path, "sparx")))
                     if f.code == "SLOP009"]
    assert len(size_findings) == 1
    assert "remove dead or redundant logic first" in size_findings[0].message


def test_gemma4_tiny_reference_check_exits_nonzero_on_mismatch_without_writing(tmp_path, monkeypatch):
    """`tools/gemma4_tiny_reference.py --check` exits 0 on bitwise match and exits nonzero without
    modifying the committed fixture when weights or logits diverge."""
    import sys

    import torch
    from safetensors.numpy import save_file as save_np

    fixture_dir = tmp_path / "gemma4-ple"
    fixture_dir.mkdir()
    weights = {"w": torch.tensor([1.0, 2.0], dtype=torch.float32)}
    logits = np.array([0.5, 1.5], dtype=np.float32)
    save_np({"w": weights["w"].numpy()}, str(fixture_dir / "model.safetensors"))
    ids = np.array([[2, 10, 20, 30, 40, 50]], dtype=np.int64)
    np.save(fixture_dir / "input_ids.npy", ids)
    np.save(fixture_dir / "logits.npy", logits)

    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools"))
    tool = load("gemma4_tiny_reference")
    monkeypatch.setattr(tool, "IDS", ids)
    monkeypatch.setattr(tool, "fixture", lambda _d: (weights, logits))
    monkeypatch.setattr(sys, "argv", ["gemma4_tiny_reference.py", "--check", str(fixture_dir)])
    tool.main()

    # Corrupt logits on disk; --check must exit nonzero and leave the file untouched.
    bad = np.array([9.0, 9.0], dtype=np.float32)
    np.save(fixture_dir / "logits.npy", bad)
    before_bytes = (fixture_dir / "logits.npy").read_bytes()
    with pytest.raises(SystemExit) as exc:
        tool.main()
    assert exc.value.code == 1
    assert (fixture_dir / "logits.npy").read_bytes() == before_bytes


def test_hf_reference_b_overlays_mtp_checkpoint_and_drops_retired_layer_scalars(tmp_path, monkeypatch):
    """Shared MTP checkpoint overlay preserves per-family prefixing, expert unpacking, and trunk aliases,
    and the retired layer-scalars retrofit entry is absent."""
    import torch
    from safetensors.numpy import load_file as load_np, save_file as save_np

    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools"))
    tool = load("hf_reference_b")
    assert "layer-scalars" not in tool.WRITERS
    assert not hasattr(tool, "add_layer_scalars")

    fixture_dir = tmp_path / "glm-tiny"
    fixture_dir.mkdir()
    save_np({
        "model.embed_tokens.weight": np.array([[1.0, 2.0]], dtype=np.float32),
        "lm_head.weight": np.array([[3.0, 4.0]], dtype=np.float32),
    }, str(fixture_dir / "model.safetensors"))

    class TinyExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.arange(16, dtype=torch.float32).reshape(2, 4, 2))
            self.down_proj = torch.nn.Parameter(torch.arange(8, dtype=torch.float32).reshape(2, 2, 2))

    class TinyDepth(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shared_head_norm = torch.nn.Linear(2, 2, bias=False)
            self.mlp = torch.nn.Module()
            self.mlp.experts = TinyExperts()

    depth = TinyDepth()
    count = tool._overlay_mtp_checkpoint(
        fixture_dir, depth, "model.layers.2.", "mlp.experts.", depth.mlp.experts, "model.layers.2.",
        rename=lambda name: name.replace("shared_head_norm", "shared_head.norm"),
        extra={
            "embed_tokens.weight": "model.embed_tokens.weight",
            "shared_head.head.weight": "lm_head.weight",
        },
    )
    saved = load_np(str(fixture_dir / "model.safetensors"))
    assert count == len(saved)
    assert "model.layers.2.shared_head.norm.weight" in saved
    assert "model.layers.2.mlp.experts.0.gate_proj.weight" in saved
    assert "model.layers.2.mlp.experts.1.down_proj.weight" in saved
    assert not any(k.endswith("gate_up_proj") for k in saved)
    assert np.array_equal(saved["model.layers.2.embed_tokens.weight"], saved["model.embed_tokens.weight"])
    assert np.array_equal(saved["model.layers.2.shared_head.head.weight"], saved["lm_head.weight"])


# tools/kernel_routes.py
