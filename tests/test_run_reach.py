"""A recorded run reaches the typed options the library has (theme T57, rows 2239-2245).

Each option `Trainer.fit`, `Checkpoints`, `EvalSuite`, Optax, `TextGeneration.from_run` or the attention
template takes is set where a run is set, on its command line, in its `run.json` or by its dotted path
(`RunConfig.override`) before `dew train` reads it, and observed where it acts: the step a plateau stops at
and the model a run ends on, the steps a split is scored at, the local checkpoints written, the step an export
reads, the updates an optimizer makes, the placement a harness loads into, and the form a run's attention
trains in."""

import collections
import contextlib
import dataclasses
import functools
import itertools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from model_support import attending
from run_kinds import cli_settings, decision, lm, saved_record, trained, trained_record
from test_block_sft import assert_tree_equal
from test_eval_harness import instance
from test_run_option_matrix import recorded

from dew import registry
from dew._cli.main import main
from dew.checkpoints import Checkpoints
from dew.config import RunConfig
from dew.mesh import mesh_axes, spec_partitions
from dew.nn.numerics import DTYPE_PRESETS, Numerics
from dew.registry import ModelConfig
from dew.training import Keep, Layout
from dew.training._lowering import Lowered
from dew.training.targets import LowerFor

pytestmark = pytest.mark.mesh


ACCURATE_FORMS = Numerics(forms="accurate")
"""A run's numerics at their defaults but its ops' forms, accurate."""


@pytest.mark.mesh(devices=8)
def test_a_run_recorded_accurate_trains_serves_scores_and_loads_in_the_forms_it_records(tmp_path):
    """`trainer.precision`'s forms are the form every attention of the run trains in (rows 2245 and
    2500, `generation.run_precision`), on the default route ('auto'): lowered for an H100, an fp32 run
    recorded "accurate" routes each attention to the template or the reference path, which compute the
    form, where the same run recorded with none routes it to an old route (row 2350), and `dew train` of
    an accurate run's own record, under a new name, runs its attention on the kernels it ran.

    The run recorded "accurate" records its form with its checkpoints (`Objective.inference_record`), and
    every way a saved run is loaded answers as the same weights do in a block that chooses the accurate
    form, with no form chosen around the call (row 2255): its task from the run
    (`TextGeneration.from_run`) and from `dew.pipeline` generate and score what a task built in that block
    generates and scores, bit for bit, the scoring's attention in the accurate form as its routes say
    (`attention_forms`), and a server of the loaded task draws the tokens the task draws; a run recorded
    with none scores in the fast form."""
    import dew
    from dew.eval.harness import DewLM
    from dew.inference.serving import Server
    from dew.inference.tasks import TextGeneration
    from dew.nn.kernels import generation

    run = lm(tmp_path, drawn=False)

    def kernels(name: str) -> set[str]:
        (compiled, *_) = recorded(tmp_path / "runs" / name, "StepCompiled")
        return {route["kernel"] for route in compiled["plan"]["kernels"]["routes"]
                if route["choice"] == "attention"}

    # On an H100 target, which its step is lowered for (`LowerFor`), an fp32 run takes an old route in
    # the fast form, so the routes it lowers say which form the run took.
    wide = dataclasses.replace(
        run, model=ModelConfig(functools.partial(registry.models[run.model.name], **{**run.model.fields,
                                                                       "dtype": "float32"})))

    def lowered(name: str, fields) -> set[str]:
        with pytest.raises(Lowered) as raised:
            trained(wide, tmp_path, name, lowering=LowerFor("sm90"), trainer=fields)
        return {route["kernel"] for route in raised.value.kernels.record()["routes"]
                if route["choice"] == "attention"}

    accurate_routes = lowered("accurate-lowered", {"precision": ACCURATE_FORMS})
    assert accurate_routes and accurate_routes <= {"rime", "reference"}
    assert not lowered("fast-lowered", {}) & {"rime", "reference"}
    trained(run, tmp_path, "accurate", trainer={"precision": ACCURATE_FORMS, "checkpoint_final": True})
    trained_record(tmp_path / "runs" / "accurate", {"trainer.name": "again"})
    assert kernels("again") == kernels("accurate")

    trained(run, tmp_path, "fast", trainer={"checkpoint_final": True})
    accurate, fast = (str(tmp_path / "runs" / name) for name in ("accurate", "fast"))
    loaded = TextGeneration.from_run(accurate)

    def scores(task) -> list:
        return DewLM(task).loglikelihood([instance("a", "b")])

    def generated(task) -> dict[str, np.ndarray]:
        drawn = task("ab", max_new_tokens=1, key=0).host()
        return {name: np.asarray(getattr(drawn, name))
                for name in ("tokens", "lengths", "terminated", "behavior_log_probs", "raw_log_probs")}

    with generation.run_precision(Numerics(forms="accurate")):
        built = TextGeneration(loaded.model, loaded.variables, loaded.processor, sampling=loaded.sampling)
        expected_scores, expected = scores(built), generated(built)
    piped = dew.pipeline(accurate)
    assert scores(loaded) == scores(piped) == expected_scores
    for task in (loaded, piped):
        assert_tree_equal(generated(task), expected)
    server = Server.from_task(loaded, slots=8, capacity=64, admission=8)
    drawn = server.submit("ab", max_new_tokens=1, key=0)
    server.run()
    np.testing.assert_array_equal(drawn.result().host().tokens, expected["tokens"])
    assert attention_forms(lambda: scores(loaded)) == {"accurate"}
    assert attention_forms(lambda: scores(TextGeneration.from_run(fast))) == {"fast"}


def attention_forms(call) -> set[str]:
    """The form each attention call of `call` ran in, as its route says (`generation.routes`, every
    program traced afresh): on a CPU, the preferred route xla computes the fast form alone and refuses
    the accurate one by its form (`attention_kernels`' `_FAST_HANDOFF`, code 'form'), which runs on the
    reference path."""
    from dew.nn.kernels import generation

    with generation.routes() as found:
        call()
    return {"accurate" if route.refusal is not None and route.refusal.code == "form" else "fast"
            for route in found if route.choice == "attention"}


def steady_calls(root: Path, layout: Layout) -> list[tuple]:
    """The program calls a live host run's second step makes, in order: each its program, the executable it
    runs and copies of the arguments that takes, its static ones aside, seen as they run (`options.running`),
    whatever a lowering collects. The run counts each step it took (`dew.training.interval`), so its counts
    lie between its steps' calls."""
    from dew.nn.kernels import options

    calls: list[tuple] = []

    @contextlib.contextmanager
    def seen(program, executable, args, kwargs):
        static = {number % len(args) for number in program.numbers}
        calls.append((program, executable, *copied(
            ([arg for at, arg in enumerate(args) if at not in static],
             {name: arg for name, arg in kwargs.items() if name not in program.names}))))
        yield

    with options.running(seen):
        trained(lm(root, drawn=False), root, "live", trainer={"layout": layout, "steps": 2})
    _, second, *_ = (list(made) for counts, made in itertools.groupby(
        calls, key=lambda call: call[0].called.startswith("dew.training.interval.")) if not counts)
    return second


def copied(tree):
    """`tree` with each array a copy where it lies, as a call may take its arguments' buffers over."""
    return jax.tree.map(lambda leaf: jax.device_put(leaf, may_alias=False) if isinstance(leaf, jax.Array)
                        else leaf, tree)


def laid(shape: tuple[int, ...], placed) -> tuple:
    """A value of `shape` as a program takes or returns it: its shape and the mesh axes of more than one
    device that split each of its dimensions where `placed` states them, None where nothing does."""
    return shape, None if not isinstance(placed, NamedSharding) else tuple(
        tuple(axis for axis in axes if placed.mesh.shape[axis] > 1)
        for axes in map(mesh_axes, spec_partitions(placed.spec, len(shape))))


def comparable(tree):
    """`tree` with each random key as its data, which NumPy compares."""
    return jax.tree.map(lambda leaf: jax.random.key_data(leaf) if jnp.issubdtype(
        jnp.result_type(leaf), jax.dtypes.prng_key) else leaf, tree)


@attending("reference")
@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("host", [(), ("variables",)], ids=["device", "host"])
def test_a_run_lowered_for_a_gpu_writes_its_step_as_its_pjrt_client_takes_it(tmp_path, host):
    """A run lowered for an H100 on this host (`LowerFor`) with a path writes its step's program as JAX hands
    it to its PJRT client, StableHLO bytecode (`Lowered.write`), which reads back as the very program its
    lowering made: what an offline compiler compiles for the GPU (rime-pjrt's `steps`, row 20732). A host
    step's bundle is its step whole: the programs a live run's step calls, in its order, each taking what
    that step hands it or a program before it returns, and each of its CPU companion's computing on that
    step's arguments what the step's own did (row 20847: the bundle was read by the list that wrote it, so a
    companion left out went unseen)."""
    from jax._src.interpreters import mlir
    from jax._src.lib.mlir import ir

    with pytest.raises(Lowered) as raised:
        trained(lm(tmp_path, drawn=False), tmp_path, "lowered",
                lowering=LowerFor("sm90", path=str(tmp_path / "programs")),
                trainer={"layout": Layout(min_shard=64, host=host)})
    # A host step's programs each (the CPU's and the accelerator's), a device step's one.
    assert raised.value.programs
    seen = collections.Counter()
    with mlir.make_ir_context():
        for name, lowered in raised.value.programs:
            again, seen[name] = seen[name], seen[name] + 1
            written = tmp_path / "programs" / (f"{name}-{again}.mlirbc" if again else f"{name}.mlirbc")
            assert str(ir.Module.parse(written.read_bytes())) == str(lowered.compiler_ir("stablehlo"))
    if not host:
        return
    (tmp_path / "live").mkdir()
    live = steady_calls(tmp_path / "live", Layout(min_shard=64, host=host))
    assert [name for name, _ in raised.value.programs] == [program.called for program, *_ in live]
    companions, returned = 0, collections.Counter()
    for (name, lowered), (_, executable, args, kwargs) in zip(raised.value.programs, live, strict=True):
        stated = lowered._lowering.compile_args
        takes, gives = ([laid(aval.shape, placed) for aval, placed in zip(
            stated[f"global_{way}_avals"], stated[f"{way}_shardings"], strict=True)] for way in ("in", "out"))
        handed = [laid(np.shape(leaf), getattr(leaf, "sharding", None))
                  for leaf in jax.tree.leaves((args, kwargs))]
        if vars(lowered._lowering)["_platforms"] == ("cpu",):
            companions += 1
            assert [np.shape(leaf) for leaf in jax.tree.leaves(lowered.args_info)] == [
                shape for shape, _ in handed], name
            results = []
            for each in (lowered.compile(), executable):
                taken, named = copied((args, kwargs))
                results.append(comparable(each(*taken, **named)))
            assert_tree_equal(*results)
        else:
            # The accelerator's, which this host has no device to run, passes on what its own forward saves,
            # each value where the program that returns it leaves it.
            assert not collections.Counter(takes) - collections.Counter(handed) - returned, name
        returned += collections.Counter(gives)
    assert 0 < companions < len(live)


def test_a_run_lowered_for_a_stores_location_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    """A run lowered for a GPU with a store's location for its programs (`LowerFor.path`, a `gs://` URI) is
    refused as the location it is, before the run lowers anything, and writes nothing on this host (row
    20868: read as a path it lost its `//`, and the export was published under a local `gs:` folder)."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):
        trained(lm(tmp_path, drawn=False), tmp_path, "stored",
                lowering=LowerFor("sm90", path="gs://bucket/programs"))
    assert not (tmp_path / "gs:").exists()


def test_a_lowerings_export_replaces_an_earlier_one_whole_and_refuses_a_directory_holding_more(tmp_path):
    """A lowering's export (`Lowered.write`) where an earlier one was published replaces it whole: a host
    step's companion programs its device step does not write are gone with it, and every process's paths are
    the published ones; a directory holding a program file no export recorded as its own (another's, of a
    name the export writes, or one an export before records were written left) is refused, left as it was
    (row 20842: each file was rewritten in place, an earlier export's others left beside the new ones; its
    review: a suffix, or a name the export writes, names no writer, and another's bytecode was lost).
    """
    x = jnp.ones(4)
    host = Lowered("sm90", [("update", jax.jit(lambda v: v + 1).lower(x)),
                            ("step", jax.jit(lambda v: v * 2).lower(x)),
                            ("step", jax.jit(lambda v: v * 3).lower(x))])
    device = Lowered("sm90", [("step", jax.jit(lambda v: v - 1).lower(x))])
    directory = tmp_path / "programs"

    def held() -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in directory.iterdir()}

    named = ("update.mlirbc", "step.mlirbc", "step-1.mlirbc")
    assert host.write(directory) == [directory / name for name in named]
    assert device.write(directory) == [directory / "step.mlirbc"]
    assert sorted(held()) == ["programs.json", "step.mlirbc"]
    # Another's program of the name the host step's export writes, which no record names.
    (directory / "update.mlirbc").write_bytes(held()["step.mlirbc"])
    before = held()
    with pytest.raises(FileExistsError):
        host.write(directory)
    assert held() == before
    # An export before records were written: what this one writes it replaces, and nothing else.
    (directory / "programs.json").unlink()
    before = held()
    with pytest.raises(FileExistsError):
        device.write(directory)
    assert held() == before
    host.write(directory)
    assert sorted(held()) == ["programs.json", *sorted(named)]


@pytest.mark.mesh(devices=8)
def test_a_runs_numerics_are_named_on_the_command_line_in_its_record_and_at_a_load(tmp_path):
    """A run's numerics are reachable by name (ledger 2500, review row 2589): a recorded run whose
    `trainer.precision` is set to "accurate" (`RunConfig.override`) trains under `ACCURATE` through `dew
    train` and records it whole; a record that
    names "accurate" or a Lightning dtype preset reads as those numerics; `Pretrained.load(precision=...)`
    loads in their dtypes and serves under them, an explicit dtype beside them refused, and
    `dew.pipeline` refuses them for a run directory, whose record names its own."""
    import dew
    from dew.interop import Pretrained
    from dew.nn.numerics import ACCURATE

    run = lm(tmp_path, drawn=False)
    record = saved_record(run, tmp_path, "named")
    named = trained_record(record, cli_settings(tmp_path, "named", {"trainer.log_every": "1",
                                                                    "trainer.precision": "accurate"}))
    assert RunConfig.load(str(named)).trainer.precision == ACCURATE
    written = json.loads((record / "run.json").read_text())
    for name, numerics in (("accurate", ACCURATE), ("bf16-true", Numerics(DTYPE_PRESETS["bf16-true"]))):
        written["fields"]["trainer"] = {**written["fields"]["trainer"], "precision": name}
        assert RunConfig.read(written).trainer.precision == numerics
    llama = Path(__file__).parent / "fixtures" / "hf" / "llama-tiny"
    loaded = Pretrained.load(llama, precision="accurate")
    assert loaded.model.dtype == jnp.float32 and loaded.numerics == ACCURATE
    assert loaded.pipeline().precision == ACCURATE and loaded.text_generation().precision == ACCURATE
    with pytest.raises(ValueError):
        Pretrained.load(llama, precision="accurate", dtype=jnp.float16)
    with pytest.raises(ValueError):
        dew.pipeline(str(named), precision="accurate")


def test_a_decision_run_scales_its_loss_at_its_backbones_compute_and_records_its_own_precision(tmp_path):
    """A decision run whose backbone computes in float32 (its record's `dtype`) beside a head that states no
    compute of its own, under `16-mixed`: its trainer (`RunConfig.built`) scales no loss, as its backbone
    computes in float32, and its programs run and its checkpoints record the run's precision as it is
    (`RunConfig.trained_numerics`, `numerics_record`), the very record a resume of such a run compares: no
    compute is established over its modules. A stored dtype its record states overlays none of those
    numerics: each module draws as its record builds it (`Stated`)."""
    from dew.training import MeshSpec
    from dew.training.distributed import trainer_scope
    from dew.training.phase_passes import numerics_record
    from dew.training.run_numerics import stated_compute

    run = decision(tmp_path, drawn=False)
    precision = Numerics(DTYPE_PRESETS["16-mixed"])
    run = dataclasses.replace(run, trainer=dataclasses.replace(run.trainer, precision=precision))
    objective = run.prepare().objective
    assert stated_compute(objective) is None
    trainer = run.built(objective, MeshSpec(), None)
    assert trainer.numerics == precision and not trainer.dynamic_scale
    with run.traced():
        traced = numerics_record()
        with trainer_scope(trainer):
            assert numerics_record() == traced
    stored = dataclasses.replace(run, model=run.model.with_fields(param_dtype="bfloat16"))
    assert stored.trained_numerics(objective) == precision


def test_a_runs_trainer_takes_the_links_its_launcher_states_over_its_diagnostics(tmp_path):
    """The links a run's launcher hands its trainer (`RunConfig.built`'s `links`) state its axes in place of
    its diagnostics' (`--diagnostics.links`), as the run's own state them where it hands none."""
    from dew.nn.sharding import Link
    from dew.training import MeshSpec

    run = decision(tmp_path, drawn=False)
    own = {"tensor": Link(bytes_per_second=1e11, flops_per_second=1e14)}
    run = dataclasses.replace(run, diagnostics=dataclasses.replace(run.diagnostics, links=own))
    objective = run.prepare().objective
    handed = {"tensor": Link(bytes_per_second=4.5e11, flops_per_second=9.9e14)}
    assert run.built(objective, MeshSpec(), None, links=handed)._compiler.stated_links == handed
    assert run.built(objective, MeshSpec(), None)._compiler.stated_links == own


def test_a_decision_run_that_ends_on_its_best_loads_at_its_calibrated_step(tmp_path):
    """A decision run that ends on its best step (`--trainer.restore-best`) calibrates that step, and its
    saved task loads there by default, through `Decide.from_run` and `dew.pipeline` alike, where the
    run's latest checkpoint is its last step (row 2352: the load refused the calibration's step), and
    `dew export` writes it from there (row 2553), the run's every reader pinning one default step
    (`SavedRun.pinned`); its latest step, whose weights the calibration was not fitted on, is refused;
    an average reads each run at its latest step, as it states (2553's review)."""
    import dew
    from dew.checkpoints import averaged
    from dew.decision.task import Decide
    from dew.training.selection import Best

    runs = tmp_path / "runs"
    run = decision(tmp_path, drawn=False)
    trainer = dataclasses.replace(run.trainer, name="ended", checkpoint_dir=str(runs),
                                  steps=3, eval_every=1, checkpoint_every=1, keep=Keep(latest=3),
                                  restore_best=True, multi_host=False, compilation_cache_dir=None,
                                  best=Best("val/accuracy", mode="min"))
    dataclasses.replace(run, trainer=trainer).prepare().train("ended")
    checkpoints = Checkpoints(str(runs / "ended"))
    best = checkpoints.resolve("best")
    assert best != checkpoints.latest, "the last step ranked best: the default step is the latest"
    for loaded in (Decide.from_run(str(runs / "ended")), dew.pipeline(str(runs / "ended"))):
        assert loaded.weights.step == best
    # The latest step's weights would pair with the best step's calibration.
    with pytest.raises(ValueError):
        Decide.from_run(str(runs / "ended"), step=checkpoints.latest)
    assert main(["export", str(runs / "ended"), str(tmp_path / "exported")]) == 0
    assert [step for _, step, _ in averaged([runs / "ended"] * 2).runs] == [checkpoints.latest] * 2
