"""The contracts docs/design/testing.md's scenarios check ("each scenario checks every contract its flow
touches", §Scenarios), each one function a scenario or a capability-matrix cell calls on the run it already
made: a claim its own run can show costs no second run, and a claim that needs one (a learning claim, over
independent runs) is paid once a scenario."""

import concurrent.futures
import contextlib
import dataclasses
import hashlib
import importlib
import json
import shutil
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from process_support import Primed, device_flags

from dew._cache import enable_compilation_cache
from dew.checkpoints import Checkpoints, Keep
from dew.config import TrainerConfig
from dew.data.dataset import DataPartition
from dew.objectives.base import Step
from dew.registry import to_record
from dew.telemetry.instrumentation import compilation_cache_counts, count_compilation_cache
from dew.training import Pause, Trainer, TrainerAdvanced

HELD_OUT = Step(step=jnp.asarray(0), key=jax.random.key(1), ema=None)
"""The step a held-out loss is read at: its key fixed, so a run's loss before and after read one draw."""


def assert_steps_finite(scalars: Iterable[tuple[int, Mapping[str, float]]], label: str) -> None:
    """Every committed update's gradient finite: its norm (`train/grad_norm`, the norm of the gradient the
    update applies, an accumulation window's sum, so a microbatch's gradient that is not finite shows in its
    window's commit), read from the scalars a run logged; a run that logged no commit shows nothing and is
    refused. Not `train/accepted`, which a run without dynamic loss scaling sets whatever its gradient
    (`dew.training.transaction`)."""
    norms = [(step, logged["train/grad_norm"]) for step, logged in scalars if "train/grad_norm" in logged]
    assert norms, f"{label}: no committed update logged its gradient's norm"
    lost = [step for step, norm in norms if not np.isfinite(norm)]
    assert not lost, f"{label}: the updates at steps {lost} applied a gradient that was not finite"


def held_out_measures(objective, optimizer, loader_of: Callable[[int], object],
                      held_out_of: Callable[[int], Mapping], *, runs: Iterable[int], steps: int,
                      measure: Callable[[Mapping, Mapping], float] | None = None,
                      **trainer) -> tuple[np.ndarray, np.ndarray]:
    """Each of the independent runs `runs` names, its held-out measure before training and after `steps` steps
    (the runs a learning claim's gate asks for, `learning_gate.assert_learns`, trained as it asks): on the
    run's own held-out batch (`held_out_of(run)`), each run from its own initialization key and data
    (`loader_of(run)`), a Trainer of `trainer`'s options (a rollout's among them). The measure is
    `measure(variables, held_out)`, the objective's loss read at `HELD_OUT` where None, one compiled program
    for every run's reads (a released decoder's loss run eagerly dispatched each operation: 30 s its first
    read and 4 s each later, against 5 s and 0.2 s compiled). A learning claim's contrasts are formed of
    them, one a run, and judged by the learning gate (`learning_gate.assert_learns`)."""
    held_out_loss = jax.jit(lambda variables, held_out: objective.scalar_loss(variables, held_out,
                                                                              HELD_OUT)[0])

    def loss(variables: Mapping, held_out: Mapping) -> float:
        return float(held_out_loss(variables, held_out))

    measured = loss if measure is None else measure
    before, after = [], []
    for run in runs:
        fitted = Trainer(objective, optimizer, key=jax.random.key(run), **trainer)
        start = fitted.initial_state()
        state = fitted.fit(loader_of(run), steps=steps, log_every=steps)
        held_out = held_out_of(run)
        before.append(measured(start.variables, held_out))
        after.append(measured(state.variables, held_out))
    return np.asarray(before), np.asarray(after)


def covering(axes: Mapping[str, Sequence], admits: Callable[[dict], bool] | None = None, *,
             pairs: bool = True) -> list[dict]:
    """A small covering set over settings axes, chosen greedily in the combinations' order, so the cells are
    the same each run: combinations of the axes' values a flow `admits` (every one, where None) in which
    every two values of two axes that an admitted combination holds meet, chosen as the kernel matrix
    chooses its cells (`kernel_matrix.pairwise`), or with `pairs` False every value of every axis occurs
    (a scenario's, docs/design/testing.md, settings and devices); one axis, each of its values."""
    import gpu_flow
    from kernel_matrix import combinations, pairwise

    every = [combination for combination in combinations(axes) if admits is None or admits(combination)]
    if len(axes) == 1:
        return every
    if pairs:
        return pairwise(every, [])
    left = {item for combination in every for item in gpu_flow.held(combination) if len(item) == 1}
    return [every[index] for index in gpu_flow.greedy(every, left)]


# --- a scenario's runs, each in a fresh process ------------------------------------------------------------

def fresh_process(module: str, devices: int, *imported: str) -> Primed:
    """A fresh process that sees `devices` CPU devices (`process_support.device_flags`, the one way a worker
    of the suite sets its count), started now with Dew, `module` and the modules its call reads (`imported`)
    imported, waiting for the call of one of `module`'s functions (`in_fresh_process`): a process started
    ahead of its call imports beside the runs before it. A run's device count is its process's, fixed as its
    backend opens. Dew is imported first, as `dew train` imports it, so a run whose record asks XLA for flags
    this process lacks runs the process again with them before jaxlib loads (`_devices.hold_xla_flags`);
    faulthandler prints a native crash's Python stacks, as the suite's other workers do
    (`process_support.worker_env`)."""
    imports = "".join(f"import {name}\n" for name in (module, *imported))
    return Primed(f"import json, sys\nimport dew\n{imports}",
                  f"print(json.dumps(getattr({module}, sys.argv[1])(*json.loads(sys.argv[2]))))",
                  flags=device_flags(devices), platforms="cpu", variables={"PYTHONFAULTHANDLER": "1"})


def in_fresh_process(module: str, devices: int, function: str, *arguments, process: Primed | None = None):
    """`module`'s `function` called on `arguments` (JSON's values) in a fresh process that sees `devices` CPU
    devices (`fresh_process`), `process` where one was started ahead for it: what it returns (JSON's)."""
    with fresh_process(module, devices) if process is None else process as started:
        return started.call(function, json.dumps(arguments))


PAUSE = 1 / 3
"""The share of its length the resume claim's interrupted run pauses at (`Pause`), and where its uninterrupted
run keeps the checkpoint its resumed run starts from in place of a paused run's (`Phase.kept`)."""

KEPT = Keep(every=1)
"""What a run that keeps its checkpoints (`Phase.kept`) keeps of them: every step it writes."""


@dataclass(frozen=True)
class Phase:
    """A run of a scenario's cell: its name (its run directory's), the persistent cache it compiles into (none
    for a cell's own run, which compiles as its process does), the share of its length it pauses at
    (`Pause`), how it resumes (`TrainerConfig.resume`, `TrainerConfig.data_resume`), and whether it writes a
    checkpoint at each `PAUSE` of its length and keeps every one (`kept`): the resume claim's uninterrupted
    run, where its resumed run starts from the first of them (`assert_resumes_onto_its_uninterrupted_run`)."""

    name: str = "cell"
    cache: str | None = None
    pause: float | None = None
    resume: str = "auto"
    data_resume: str = "relaxed"
    kept: bool = False

    def settings(self) -> dict[str, object]:
        """The phase's settings by dotted path, as its run's record holds them (`run_kinds.set_record`): its
        stop as the record of the one stop it is of those the trainer takes (`TrainerConfig.stop`), and where
        it keeps its checkpoints, their cadence and what of them it keeps (`cadence`, `KEPT`)."""
        fields = typing.get_type_hints(TrainerConfig, include_extras=True)
        return {"trainer.name": self.name, "trainer.compilation_cache_dir": str(self.cache),
                "trainer.resume": self.resume, "trainer.data_resume": self.data_resume,
                **({"trainer.stop": to_record(self.stop, fields["stop"])} if self.pause else {}),
                **{f"trainer.{name}": value for name, value in self.cadence.items()},
                **({"trainer.keep": to_record(KEPT, fields["keep"])} if self.kept else {})}

    @property
    def cadence(self) -> dict[str, str]:
        """The checkpoint cadence a run takes in this phase, as `Trainer.fit` takes it: each `PAUSE` of its
        length where it keeps its checkpoints (`kept`), else its own (none given)."""
        return {"checkpoint_every": f"{PAUSE:%}"} if self.kept else {}

    def checkpoints(self, root: Path) -> Checkpoints:
        """The checkpoints of a run made through Dew's API in this phase under `root`, in its run directory
        (`Called.trained`): every step it writes kept where it keeps its checkpoints (`kept`, `KEPT`)."""
        return Checkpoints(str(root / "runs" / self.name), **({"keep": KEPT} if self.kept else {}))

    @property
    def stop(self) -> Pause | None:
        """Where the phase's run stops before its end, as `Trainer.fit` takes it."""
        return None if self.pause is None else Pause(self.pause)

    @property
    def whole(self) -> bool:
        """Whether the phase's run trains from its start to its end in its one process: a cell's own
        (`CELL`), and the resume claim's uninterrupted run (`resumption`), which is a first cell's own where
        its scenario trains alone (tests/test_scenario_runs.py's `Scenario.trains_alone`). What a cell's run
        is held to past its steps (a JEPA encoder's average, `scenario_called.jepa_trained`) holds on either
        (row 15211: held on `CELL` alone, a first cell's encoder went unchecked)."""
        return self.pause is None and self.resume != "require"

    def entered(self) -> None:
        """Compile into the phase's cache from here on, where it names one (`enable_compilation_cache`), and
        count the process's persistent-cache events from here on (`count_compilation_cache`): a run made
        through Dew's API in this process, as `dew train` does both before its run."""
        if self.cache is not None:
            enable_compilation_cache(self.cache)
        count_compilation_cache()


CELL = Phase()
"""A cell's own run."""


def resumption(root: Path, *, pauses: bool = True) -> tuple[Phase, Phase, Phase]:
    """The resume claim's runs, compiling into one cache under `root`: the run uninterrupted, a run paused at
    `PAUSE`, and that run resumed as one that must continue (`require`) on exactly its data (`exact`). Where
    the claim pauses no run (`pauses` False), the uninterrupted run keeps its checkpoints (`Phase.kept`), the
    first of which its resumed run starts from (`kept_until`)."""
    cache = str(root / "cache")
    return (Phase("whole", cache, kept=not pauses), Phase("resumed", cache, pause=PAUSE),
            Phase("resumed", cache, resume="require", data_resume="exact"))


def kept_until(run: Path, name: str) -> Path:
    """A copy of `run`, a run that kept its checkpoints (`Phase.kept`), named `name` beside it, every step
    after the first it kept left out (each step's directory named by its step, `Checkpoints.path`): a
    directory whose latest step is that first one, which a run resumed in it continues
    (`assert_resumes_onto_its_uninterrupted_run`)."""
    later = {str(step) for step in Checkpoints(str(run)).committed()[1:]}

    def left_out(directory: str, names: list[str]) -> set[str]:
        return later & set(names) if Path(directory) == run else set()

    copy = run.with_name(name)
    shutil.copytree(run, copy, ignore=left_out)
    return copy


@dataclass(frozen=True)
class Recorded:
    """A scenario cell's run as `dew train` replays it in a fresh process that sees `devices` CPU devices
    (`run_kinds.trained_record`, `recorded_run`): its saved record, the settings its record sets
    (`run_kinds.cli_settings`), and the packages outside Dew its record imports, which it trusts."""

    record: Path
    settings: Mapping[str, str]
    devices: int
    trust: tuple[str, ...] = ()

    def process(self) -> Primed:
        """A fresh process for a run of this cell, started now (`fresh_process`)."""
        return fresh_process("scenario_contract", self.devices)

    def trained(self, phase: Phase = CELL, process: Primed | None = None) -> tuple[Path, dict[str, float]]:
        """The run trained in `phase`, in `process` where one was started for it (`process`): its run
        directory, and the persistent-cache counts of its process once it has ended (`recorded_run`): every
        program it compiled, a final validation's and a checkpoint's after its last logged step among them,
        as a `Called` run's are."""
        ran = in_fresh_process("scenario_contract", self.devices, "recorded_run", str(self.record),
                               {**self.settings, **phase.settings()}, list(self.trust), process=process)
        return Path(ran["run"]), ran["counts"]


def recorded_run(record: str, settings: Mapping[str, str], trust: Sequence[str]) -> dict:
    """The run `dew train` replays from `record` with `settings` set and `trust` trusted, in this process
    (`run_kinds.trained_record`; a fresh one, `Recorded.trained`): its run directory, and this process's
    persistent-cache counts once it has ended (`compilation_cache_counts`)."""
    from run_kinds import trained_record

    count_compilation_cache()
    run = trained_record(Path(record), settings, trust=tuple(trust))
    return {"run": str(run), "counts": compilation_cache_counts()}


@dataclass(frozen=True)
class Called:
    """A scenario cell's run made through Dew's API by `module`'s `function`, called in a fresh process that
    sees `devices` CPU devices on the cell, its root and the phase (`Phase`, a mapping), returning its
    process's persistent-cache counts; its run directory `root/runs/<the phase's name>`."""

    module: str
    function: str
    cell: Mapping
    root: Path
    devices: int

    def process(self) -> Primed:
        """A fresh process for a run of this cell, started now (`fresh_process`)."""
        return fresh_process(self.module, self.devices)

    def trained(self, phase: Phase = CELL, process: Primed | None = None) -> tuple[Path, dict[str, float]]:
        """The run trained in `phase`, in `process` where one was started for it (`process`): its run
        directory, and its process's persistent-cache counts."""
        counts = in_fresh_process(self.module, self.devices, self.function, dict(self.cell), str(self.root),
                                  dataclasses.asdict(phase), process=process)
        return self.root / "runs" / phase.name, counts


def checkpointed(run: Path) -> dict[str, tuple]:
    """Everything the run's latest checkpoint holds, each state leaf by its path as its dtype, shape and bytes
    (a key's as its raw bits'), and the data position it resumes from, as bytes: the run's checkpoint as its
    bits, where a zero's sign is a bit too."""
    checkpoints = Checkpoints(str(run))
    state, _ = checkpoints.restore()
    held = {}
    for path, leaf in jax.tree_util.tree_leaves_with_path(state):
        keyed = jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key)
        value = np.asarray(jax.random.key_data(leaf) if keyed else leaf)
        held[jax.tree_util.keystr(path)] = (str(value.dtype), value.shape, value.tobytes())
    return {**held, "position": checkpoints.position(checkpoints.latest, DataPartition()) or b""}


def written(cache: Path) -> set[str]:
    """The files a persistent compilation cache holds: one a program a compile wrote (with every program
    cached, `enable_compilation_cache`), beside the lowerings it keeps."""
    return {str(path.relative_to(cache)) for path in cache.rglob("*") if path.is_file()} if cache.is_dir() \
        else set()


def assert_resumes_onto_its_uninterrupted_run(prepared: Recorded | Called, root: Path, *,
                                              pauses: bool = True) -> Path:
    """Resume equals the uninterrupted run, and a resumed run reuses its compiled programs (testing.md's
    contracts): `prepared`'s run uninterrupted, then paused at `PAUSE` over the programs the uninterrupted run
    compiled, then resumed (`resumption`), each in a fresh process compiling into one persistent cache; where
    it `pauses` no run, resumed from the checkpoint the uninterrupted run kept at `PAUSE` (`kept_until`), the
    save a step's cadence makes in place of a stop's. The run pauses before its end, and resumed ends at the
    uninterrupted run's step holding everything its final checkpoint holds (`checkpointed`), bit for bit; and
    its process, to its end (its final validation and checkpoint too), compiles no program the runs before it
    did not: it writes nothing to the cache (`written`), and found programs there. A checkpoint that holds an
    average (`TrainState.ema`) restores it from its difference to the weights, a program the save that wrote
    it compiles (`dew.checkpoints._state_trees.decoded_ahead`): the run resumed a second time from the same
    pause, its own copy of the paused run in a fresh process beside the first, is held alike, both against
    the cache the runs before them left, and each ends where the uninterrupted run ends. The uninterrupted
    run's directory, which a claim of `prepared`'s trained run reads after (a sampling's,
    `assert_samples_from_its_cached_programs`). The resumed run's process starts beside the runs it resumes
    (`Recorded.process`), its imports run while they train, as the paused run's do while the uninterrupted
    run trains."""
    whole_phase, paused_phase, resumed_phase = resumption(root, pauses=pauses)
    cache = Path(str(resumed_phase.cache))
    with contextlib.ExitStack() as processes:
        resumes = [(resumed_phase, processes.enter_context(prepared.process()))]
        pausing = processes.enter_context(prepared.process()) if pauses else None
        # Runs of their own, one after the other: each its own run directory over one cache, the paused run
        # reading the programs the uninterrupted one compiled, its process's imports run while that trains.
        whole, _ = prepared.trained(whole_phase)
        paused = (prepared.trained(paused_phase, pausing)[0] if pausing is not None
                  else kept_until(whole, resumed_phase.name))
        end = Checkpoints(str(whole)).latest
        assert end is not None and 0 < Checkpoints(str(paused)).latest < end
        if Checkpoints(str(paused)).stored().get("ema") is not None:
            again = dataclasses.replace(resumed_phase, name=f"{resumed_phase.name}-again")
            shutil.copytree(paused, paused.with_name(again.name))
            resumes.append((again, processes.enter_context(prepared.process())))
        held = checkpointed(whole)
        before = written(cache)
        # Side by side, as the uninterrupted and paused runs are: each its own copy of the paused run.
        with concurrent.futures.ThreadPoolExecutor(len(resumes)) as pool:
            finished = list(pool.map(lambda resume: prepared.trained(*resume), resumes))
    compiled = written(cache) - before
    for (phase, _), (resumed, counts) in zip(resumes, finished, strict=True):
        assert Checkpoints(str(resumed)).latest == end, phase.name
        ran = checkpointed(resumed)
        assert held.keys() == ran.keys(), set(held) ^ set(ran)
        off = [path for path, value in held.items() if value != ran[path]]
        assert not off, f"{phase.name}: the resumed run's leaves off the uninterrupted run's: {off}"
        # Every program read from the cache, none compiled again: a program compiled anew over an entry the
        # cache holds writes no new file (its LRU leaves the key as it is) but counts a miss.
        missed, hit = counts["train/cache_misses"], counts["train/cache_hits"]
        assert missed == 0 and hit > 0, (phase.name, counts)
    # Nothing written after the last logged step either, which its counts do not reach.
    assert not compiled, sorted(compiled)
    return whole


def cached(cache: str, module: str, function: str, *arguments) -> dict:
    """`module`'s `function` on `arguments`, compiling into the persistent cache `cache` from the start: its
    process's persistent-cache counts, and what it draws (an array's dtype, shape and its bytes' digest)."""
    enable_compilation_cache(cache)
    count_compilation_cache()
    drawn = np.asarray(getattr(importlib.import_module(module), function)(*arguments))
    return {"counts": compilation_cache_counts(),
            "drawn": [str(drawn.dtype), list(drawn.shape), hashlib.sha256(drawn.tobytes()).hexdigest()]}


def sampling_process(module: str) -> Primed:
    """A fresh process for a sampling of a repeated run by `module`'s function
    (`assert_samples_from_its_cached_programs`), started now with `module` imported beside the harness
    (`fresh_process`), so its import runs beside the runs before the call too (train 1536's F5: primed with
    the harness alone, the entry module was imported once the call came). Its compiles are counted from the
    call on, as before (`cached`): importing a module compiles none of its sampling's programs."""
    return fresh_process("scenario_contract", 1, module)


def assert_samples_from_its_cached_programs(module: str, function: str, *arguments, root: Path,
                                            first: Primed | None = None) -> None:
    """A repeated run reuses its compiled programs, sampling (testing.md's contracts): `module`'s sampling
    `function` on `arguments`, run twice, each time in a fresh process compiling into one persistent cache
    under `root` (`cached`), the first in `first` where a caller started it ahead (`sampling_process`). The
    first fills it; the second compiles nothing the first did not (none missed the cache, and it found one)
    and draws what the first drew, bit for bit. The second's process starts beside the first's sampling, its
    imports run while the first samples."""
    cache = str(root / "sampling-cache")
    with sampling_process(module) if first is None else first as ahead, sampling_process(module) as after:
        filled, repeated = (in_fresh_process("scenario_contract", 1, "cached", cache, module, function,
                                             *arguments, process=process) for process in (ahead, after))
    assert filled["counts"]["train/cache_misses"] > 0, filled["counts"]
    assert repeated["counts"]["train/cache_misses"] == 0 and repeated["counts"]["train/cache_hits"] > 0, (
        repeated["counts"])
    assert repeated["drawn"] == filled["drawn"]


# --- one first step under two layouts, held by check 1 (`placement_parity.layouts_agree`) -----------------

def first_steps(objective_of: Callable[[bool], object], laid: Callable[[str, int], Mapping], min_shard: int,
                reference: tuple[str, int, int]) -> Callable:
    """A scenario's first step at an arm, as `placement_parity.layouts_agree` runs one (`run(arm, seed)`): the
    loss and the gradient its trainer hands the optimizer (`layout_parity.stash`) on draw `seed`'s batch, as
    the arm's rows lay it (`laid(rows, seed)`, the scenario's own data path), over the arm's devices' fsdp
    split, read in its microbatches (`Trainer`'s `split`): `(rows, devices, split)`, its leaves sharded from
    `min_shard` up. Every arm steps from one start:
    the `reference` arm's trainer's draw of it, placed on each arm's mesh as that arm's trainer places its
    state, a truth's widened (`arm_arithmetic.float64_held`) for its model in float64 (`objective_of(wide)`).
    The batch reaches the step as `fit` hands it (`step_batch`), placed on the arm's mesh; each arm's step
    compiles once a precision."""
    from arm_arithmetic import float64_held
    from placement_parity import x64
    from tool_support import load

    from dew.distributed.batches import shard_batch
    from dew.distributed.placement import Layout, MeshSpec
    from dew.training.ahead import step_batch

    stash = load("layout_parity").stash
    built, drawn, batches = {}, {}, {}

    def batch_of(rows: str, seed: int) -> Mapping:
        """Draw `seed`'s batch as `rows` lays it, laid once: every arm and truth that reads it reads one
        batch, as its data path laid it."""
        if (rows, seed) not in batches:
            batches[rows, seed] = laid(rows, seed)
        return batches[rows, seed]

    def trainer_of(rows: str, devices: int, split: int, wide: bool) -> Trainer:
        trainer = Trainer(objective_of(wide), optax.chain(stash(), optax.sgd(1e-3)), key=jax.random.key(0),
                          mesh=MeshSpec(fsdp=devices),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=min_shard),
                                                   param_dtype="float64" if wide else None),
                          split=split, checkpoints=None, tracker=None)
        trainer.device_mesh = trainer.mesh.build(jax.devices()[:devices])
        return trainer

    def start():
        """The reference arm's start, drawn narrow, as its trainer places it."""
        if not drawn:
            with jax.enable_x64(new_val=False):
                drawn["start"] = trainer_of(*reference, wide=False).place()[0]
        return drawn["start"]

    def compiled(rows: str, devices: int, split: int):
        wide = x64()
        if (rows, devices, split, wide) not in built:
            trainer = trainer_of(rows, devices, split, wide)
            _, shardings, _ = trainer.place()
            state = jax.tree.map(lambda leaf: float64_held(leaf)
                                 if wide and jnp.issubdtype(leaf.dtype, jnp.floating) else leaf, start())

            def placed():
                # A copy a call: the step donates the state it is handed.
                return jax.tree.map(jnp.copy, jax.device_put(state, shardings))

            batch = shard_batch(trainer.device_mesh, step_batch(trainer, batch_of(rows, 0), DataPartition()))
            built[rows, devices, split, wide] = trainer, trainer.compile(placed(), batch), placed
        return built[rows, devices, split, wide]

    def run(arm: tuple[str, int, int], seed) -> dict:
        rows, devices, split = arm
        trainer, step, placed = compiled(rows, devices, split)
        batch = shard_batch(trainer.device_mesh, step_batch(trainer, batch_of(rows, int(seed)),
                                                            DataPartition()))
        state, loss, *_ = step(placed(), batch)
        return {"loss": loss, "gradient": jax.device_get(trainer.stored(state).opt_state[0]["gradient"])}

    return run
