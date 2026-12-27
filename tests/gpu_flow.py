"""A GPU flow (G14: no unit tests on GPUs): one GPU test that runs many native cells in
one process, each cell a route's property on its generation (`Cell`).

Each cell's label is printed before it runs, so a hang or a fatal device error names the cell it stopped
in (the session's own deadline ends the process). Each cell's failure is kept, and every failure is raised
together after the last cell (`CellsFailed`), so no failure hides another. A cell of another generation
than this GPU's, or one this device cannot run (`generation_support.runnable`), or that skips itself
(`pytest.skip`: a missing optional package, too little free device memory), is reported skipped with its
reason, never passed, and the cells after it still run. A cell function that keeps its test's grid in its
own `pytest.mark.parametrize` marks gives a cell a parameter set (`cells_of`)."""

import collections
import contextvars
import dataclasses
import functools
import inspect
import itertools
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import lane_environment
import pytest


@dataclasses.dataclass(frozen=True)
class Cell:
    """One native route's property: `run` asserts it, under `generation` where it names one (run on a GPU of
    that generation alone, `run_cells`), its kernels Mosaic GPU's where `mosaic` (elsewhere run only where
    the device runs them as the generation lowers them, `generation_support.lowers_as`); `native` its
    values of the axes a GPU runs natively, which a class's covering reads (`covering`), and `fault` the
    GPU-only fault or red it is kept for by name, None where the covering decides. `at_run`, a cell with no
    check-1 site whose programs its run compiles as it reaches them (its GPU's driver facts read, a fresh
    process's, a bitwise check), says why: its GPU tier part's prepare has nothing of it to compile ahead
    and passes it by (`run_cells`), as the `compiles_at_run` marker passes a test by (tests/conftest.py),
    where it was deferred and named unprepared (row 8074)."""

    label: str
    run: Callable[[], None]
    generation: str | None = None
    mosaic: bool = False
    native: Mapping[str, str] = dataclasses.field(default_factory=dict)
    fault: str | None = None
    at_run: str | None = None
    required: bool = False
    """A cell explicitly assigned to a tier must execute on that tier, even if its siblings pass."""


def held(combination: Mapping[str, str], *, values: bool = True) -> set:
    """What `combination` (axes to values) holds of a covering: each pair of its axis values, and each value
    alone where `values`."""
    items = sorted(combination.items())
    return {*itertools.combinations(items, 2), *((item,) for item in items if values)}


def greedy(combinations: Sequence[Mapping[str, str]], left: set, *, values: bool = True,
           cost: Callable[[Mapping[str, str]], float] | None = None) -> list[int]:
    """The indices of the fewest of `combinations` holding everything `left` names (`held`), chosen greedily:
    the one holding the most not yet held first, a tie to the first in their order; where a `cost` prices
    each combination, the most a unit of its cost, so the cheapest that hold what is left are taken."""
    chosen = []
    left = set(left)
    priced = cost or (lambda combination: 1)
    while left:
        best = max(range(len(combinations)),
                   key=lambda index: len(left & held(combinations[index], values=values))
                   / priced(combinations[index]))
        if not left & held(combinations[best], values=values):
            raise ValueError(f"no combination holds {sorted(left)[:5]}")
        chosen.append(best)
        left -= held(combinations[best], values=values)
    return chosen


def covering(cells: Iterable[Cell]) -> list[Cell]:
    """The cells of a class a GPU runs (row 5461's covering set, docs/design/testing.md): each kept by
    name for a GPU-only fault or red (`Cell.fault`), and the fewest others in whose native axes
    (`Cell.native`: launch kind or instruction family, dtype and precision form, forward or backward form)
    every value and every pair of values the class's cells hold occurs, chosen as the kernel matrices'
    covering chooses (`greedy`); every other cell of the class is the CPU's, interpreted and through the
    compile gate. Cells of other generations are covered apart, as each GPU runs its own."""
    cells = list(cells)
    kept = [cell for cell in cells if cell.fault is not None]
    chosen = []
    for generation in dict.fromkeys(cell.generation for cell in cells):
        mine = [cell for cell in cells if cell.generation == generation and cell.fault is None]
        left = set().union(*(held(cell.native) for cell in mine)) - set().union(
            *(held(cell.native) for cell in kept if cell.generation == generation))
        chosen += [mine[index] for index in greedy([cell.native for cell in mine], left)]
    return [cell for cell in cells if any(cell is pick for pick in (*kept, *chosen))]


class CellsFailed(AssertionError):
    """Every failed cell of a flow, each by its label beside its error's own report, its Dew frames first
    (`_reported`); `labels` the failed cells' in order, `where` each one's Dew frames, each its file and
    line. No error is kept: its traceback would hold every frame's device arrays beside the cells that run
    after it."""

    def __init__(self, failed: list[tuple[str, str, list[tuple[str, int]]]]):
        super().__init__("\n\n".join(f"{label}:\n{report}" for label, report, _ in failed))
        self.labels = [label for label, _, _ in failed]
        self.where = {label: frames for label, _, frames in failed}


def _reported(error: BaseException) -> tuple[str, list[tuple[str, int]]]:
    """A cell's failure as text and its frames of Dew and its tests (each file and line, those its traceback
    passed through outside Python's and its packages' own: `traceback.extract_tb`'s, which keeps no frame's
    locals), the text those frames and its own report, so a flow's report names where each cell failed (a
    GPU tier part's prepare log showed a cell's `AttributeError` with no frame to find it by)."""
    frames = [frame for frame in traceback.extract_tb(error.__traceback__)
              if "/site-packages/" not in frame.filename and "/lib/python" not in frame.filename]
    text = "".join(traceback.format_list(frames)) + "".join(traceback.format_exception_only(error)).strip()
    return text, [(frame.filename, frame.lineno or 0) for frame in frames]


def _raised(error: BaseException) -> str:
    """What `error` is in one line: its type and its message's first line, as `traceback` reports them, none
    of the notes a library appends after it (JAX's line that it removed its internal frames, which a record
    of a deferred cell held alone where it took the report's last line: 45 GEMM certificate cells on a
    GH200 tier)."""
    message = str(error).splitlines()
    return type(error).__name__ + (f": {message[0]}" if message else "")


RUNNING: contextvars.ContextVar[str | None] = contextvars.ContextVar("running_cell", default=None)
"""The label of the cell `run_cells` is running: what a computation a cell compiles ahead names itself by
(`test_native_certificates._native`), so its calls are counted within the cell and a cell its prepare
deferred, which makes more calls in its run than in its prepare, never moves another cell's count."""

REPORTED: list[dict] = []
"""The counts of each outermost flow run since the last test's report took them (`run_cells`), which
tests/conftest.py reports as the test's JUnit property `cells`: a flow none of whose cells ran is
unqualified on the GPU it was run for, never green (ledger 2643); and, in a GPU tier part's prepare, the cells
it deferred to the run, which a prepare's report read as none run at all without them (2026-12-01: three
test_gpu_attention flows read {0, 0, 0} in their prepare, every cell deferred on its own error)."""

_depth = 0
"""How many flows enclose the one running: a sweep's inner flow (`run_cells` within a cell) counts within
its cell, not apart."""


def _device() -> str:
    """The device a flow runs on, as its counts name it."""
    import jax

    return jax.devices()[0].device_kind


def _tried() -> frozenset[str] | None:
    """The sites the store of a GPU tier part's prepare has tried to prepare
    (`truths_ahead.CompiledTruths.preparing`), read before a cell runs (`_deferred`); none outside one,
    the store's machinery not loaded (`store_wire`)."""
    import store_wire
    import tier_wire

    store = store_wire.COMPILED.get()
    return frozenset(store.tried) if tier_wire.preparing() and store is not None and store.prepare else None


def _deferred(label: str, error: BaseException, frames: list[tuple[str, int]],
              tried_before: frozenset[str] | None) -> bool:
    """Whether a cell that raised is deferred to its run (`run_cells`): in a GPU tier part's prepare
    (`tried_before`, its store's sites tried before the cell, `_tried`), where nothing computes. A cell that
    tried no site before it raised, or one its check's prepare did not finish whole (a trace or a compile that
    raised, an arm's after its site's truths were written: `truths_ahead.CompiledTruths.preparing`), computed
    past or failed within the programs its prepare holds, and is recorded deferred (`tier_wire.DEFERRED`,
    where it raised and why), its run computing and judging it with the flow's other cells served by the store
    and naming the test unprepared (tests/conftest.py); one whose every site it began its prepare finished,
    and then raised, checked what its prepare gives in their place (`CompiledTruths.judged_its_zeros`, a
    test's rule too) and passes its prepare unrecorded, its run judging it (row 8555: every such cell was
    named unprepared, falsely)."""
    import truths_ahead

    # Two sites of one label: the second's run would read the first's programs (row 13030), a defect of the
    # cells, which no run computes past.
    if tried_before is None or isinstance(error, truths_ahead.SiteCollision):
        return False
    import os

    import store_wire
    import tier_wire

    store = store_wire.COMPILED.get()
    if not store.judged_its_zeros(error, tried_before):
        test = os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0]
        truths_ahead.unprepared(store.directory, test, frames[::-1], f"{label}: {_raised(error)[:400]}",
                                tier_wire.DEFERRED, cell=label)
        print(f"cell deferred to its run: {label}", flush=True)
    return True


NAMED: contextvars.ContextVar[frozenset[str] | None] = contextvars.ContextVar("named", default=None)
"""In a GPU tier's run, the generations the running test's marks name (tools/armada/pins.py's `Tier`)."""


def run_cells(cells: Iterable[Cell]) -> list[str]:
    """Run every cell in order (`Cell`): each label printed first; every failure kept and raised together
    after the last, but in a GPU tier part's prepare, where a cell that computes is deferred to its run
    (`_deferred`); the cells this device cannot run, or that skip themselves, reported skipped, their
    labels returned, but one pinned to a GPU its test's marks do not name, which no GPU of the tier would run,
    is a failure (`NAMED`); an outermost flow's counts reported (`REPORTED`)."""
    # Read when the flow runs: generation_support reads, in a prepare, model_flows' node target, whose
    # module imports this one, so importing it here made a flow module imported first refuse to import in
    # every GPU tier part's prepare (a circular import: its sites went unprepared).
    import store_wire
    import tier_wire
    from generation_support import here, lowers_as, runnable

    global _depth
    _depth += 1
    failed: list[tuple[str, str, list[tuple[str, int]]]] = []
    skipped: list[str] = []
    passed = deferred = 0
    preparing = tier_wire.preparing()
    # A GPU runs its own generation's cells alone: each generation's tier runs its cells natively, and
    # another's kernels on it are a kernel no route of either takes (an H100 compiling an A100's Triton
    # tiles for sm_90). A CPU interprets every generation's, a TPU runs its own (`runnable`).
    current = here()
    try:
        for cell in cells:
            if cell.generation is not None and not (
                    cell.generation == current if current.startswith("sm")
                    else (lowers_as if cell.mosaic else runnable)(cell.generation)):
                named = NAMED.get()
                if named is not None and cell.generation.startswith("sm") and cell.generation not in named:
                    failed.append((cell.label, f"pinned to {cell.generation}, which its test's marks do not "
                                               "name (`generations`): no GPU of the tier runs it", []))
                skipped.append(cell.label)
                continue
            if preparing and cell.at_run is not None:
                # Nothing of it to compile ahead (`Cell.at_run`): its run runs it, as a deferred cell's.
                print(f"cell compiles at its run: {cell.label}: {cell.at_run}", flush=True)
                deferred += 1
                continue
            print(f"cell: {cell.label}", flush=True)
            tried_before = _tried()
            running = RUNNING.set(cell.label)
            # A cell that compiles at its run declares the arms it reaches so (`arm_store.stored_call`).
            at_run = store_wire.AT_RUN_CELL.set(cell.at_run)
            try:
                cell.run()
            except pytest.skip.Exception as skip:
                if cell.required and not preparing:
                    failed.append((cell.label, f"required on {current} but skipped: {skip.msg}", []))
                else:
                    print(f"cell skipped: {cell.label}: {skip.msg}", flush=True)
                    skipped.append(cell.label)
            except (Exception, pytest.fail.Exception) as error:
                # A cell's failure is any exception, pytest's own among them (`pytest.fail`, and a
                # `pytest.raises` that saw nothing), which derive from BaseException and would otherwise end
                # the flow: kept with its label, and raised with every other cell's after the last.
                text, frames = _reported(error)
                if _deferred(cell.label, error, frames, tried_before):
                    deferred += 1
                else:
                    failed.append((cell.label, text, frames))
            else:
                passed += 1
            finally:
                RUNNING.reset(running)
                store_wire.AT_RUN_CELL.reset(at_run)
    finally:
        # Counted however the flow ends, so a flow stopped early still reports what it ran.
        _depth -= 1
        if not _depth:
            REPORTED.append({"passed": passed, "failed": len(failed), "skipped": len(skipped),
                             "deferred": deferred, "device": _device()})
    print(f"cells: {passed} passed, {len(failed)} failed, {len(skipped)} skipped on this device", flush=True)
    if failed:
        raise CellsFailed(failed)
    # A flow whose cells its prepare deferred runs them in its run, never skipped for its prepare's skip.
    if not passed and not deferred:
        pytest.skip(f"no cell runs on this device ({len(skipped)} skipped)")
    return skipped


def in_parts(parts: Sequence, cells: Callable[[Any], Sequence[Cell]], *generations: str,
             beside: bool = False):
    """A flow's test split into parts by its cells (`part`, its parameter): one long flow is a GPU tier's
    floor, which cuts a file by test id, and each part still runs its cells in one process. `parts` are the
    parts' ids, a count's (`by_turn`: `[part0]` and on) or names (each its group), `cells(part)` the cells a
    part holds, which mark it for the GPUs that run them (`part_mark`, the flow's own `generations` and
    `beside` those of its unpinned cells): no part goes to a GPU none of its cells runs on. The test keeps
    `cells` (`part_cells`), which the part schedule check reads back."""
    def marked(test):
        test.part_cells = cells
        return pytest.mark.parametrize("part", [
            pytest.param(part, id=f"part{part}" if isinstance(part, int) else part,
                         marks=part_mark(cells(part), generations, beside=beside)) for part in parts])(test)
    return marked


def by_turn(count: int, cells: Callable[[], Sequence[Cell]]) -> tuple[range, Callable[[int], list[Cell]]]:
    """A flow of `cells()` in `count` parts by turn (`parted`), as `in_parts` takes them: the parts' ids and
    each part's cells."""
    return range(count), lambda part: parted(cells(), part, count)


def part_mark(cells: Sequence[Cell], generations: Sequence[str] = (), *, beside: bool = False):
    """The `generations` mark of a part holding `cells` (tools/armada/pins.py's `gpus` reads it): each pinned
    cell's generation; and where it holds an unpinned cell, which runs on whatever GPU runs its part, the
    flow's `generations` and, `beside` them or where the flow names none, any GPU's. A part holding no cell
    is marked for none, which no tier selects."""
    pinned = {cell.generation for cell in cells if cell.generation is not None}
    unpinned = any(cell.generation is None for cell in cells)
    return pytest.mark.generations(*sorted(pinned | set(generations) if unpinned else pinned),
                                   beside=unpinned and (beside or not generations))


def parted(cells: Iterable[Cell], part: int, count: int) -> list[Cell]:
    """`part`'s cells of a flow split into `count` parts (`by_turn`): each generation's cells by turn
    (`Cell.generation`: every `count`-th of its own, from `part`), in the flow's order. Each part holds its
    share of every generation's cells, so a part a generation's GPU runs holds some wherever that generation
    has `count` or more; the flow's cells taken by turn whole left a generation's part none of them."""
    turns: collections.Counter = collections.Counter()
    held = []
    for cell in cells:
        if turns[cell.generation] % count == part:
            held.append(cell)
        turns[cell.generation] += 1
    return held


def _skipped(marks, reason_of: str) -> Callable[[], None] | None:
    """`marks`' first `skipif` whose condition holds, as a run that skips for its reason; or None."""
    for mark in marks:
        if mark.name == "skipif" and mark.args and bool(mark.args[0]):
            reason = mark.kwargs.get("reason", reason_of)

            def skip(reason=reason):
                pytest.skip(reason)
            return skip
    return None


def _parameter_sets(mark) -> list[tuple[str, dict, list]]:
    """A `parametrize` mark's sets: each its id, its arguments by name, and its own marks."""
    names = mark.args[0]
    names = [name.strip() for name in names.split(",")] if isinstance(names, str) else list(names)
    ids = mark.kwargs.get("ids")
    if ids is not None and not callable(ids):
        ids = list(ids)  # a mapping's ids are its keys, as pytest reads them
    sets = []
    for at, value in enumerate(list(mark.args[1])):
        given = value if isinstance(value, type(pytest.param(None))) else None
        values = given.values if given else (value,) if len(names) == 1 else tuple(value)
        if given and given.id is not None:
            label = given.id
        elif callable(ids):
            label = "-".join(str(ids(item)) for item in values)
        elif ids is not None:
            label = str(ids[at])
        else:
            label = "-".join(getattr(item, "__name__", str(item)) for item in values)
        sets.append((label, dict(zip(names, values, strict=True)), list(given.marks) if given else []))
    return sets


def cells_of(check, generation: str | None = None, *, native: Callable[..., Mapping[str, str]] | None = None,
             fault: Callable[..., str | None] | None = None, **fixtures) -> list[Cell]:
    """A cell for each parameter set `check`'s own `pytest.mark.parametrize` marks give (their product, as
    pytest collects them), each run with that set and those of `fixtures` it takes by name, under
    `generation`, or a matrix cell's under the generation its set covers (`cell`); a `skipif` mark of
    `check`'s own, or of a set's, whose condition holds skips its cell with its reason, as pytest would. So
    a cell function keeps its test's grid where its test kept it, and a flow names the function alone. A
    class's covering reads each cell's native axes, `native(**its parameter set)`, and the GPU-only fault it
    is kept for by name, `fault(**its parameter set)` (`Cell.native`, `Cell.fault`, `covering`)."""
    taken = inspect.signature(check).parameters
    name = check.__name__.replace("_", " ")
    cells = []
    for label, given, marks in _parameter_grid(check):
        arguments = {**{key: value for key, value in fixtures.items() if key in taken}, **given}
        run = _skipped(marks, name) or functools.partial(check, **arguments)
        under = generation
        if under is None and hasattr(check, "covers"):
            under = check.covers(**arguments).get("generation")
        # A check marked to compile at its run (`compiles_at_run`, no check-1 site) is a cell its prepare
        # passes by (`Cell.at_run`), as tests/conftest.py passes such a test.
        at_run = next((mark.kwargs["reason"] for mark in marks if mark.name == "compiles_at_run"), None)
        # A parameter can need a specific GPU even when the rest of its grid does not.
        pins = [gpu for mark in marks if mark.name == "generations" for gpu in mark.args]
        for target in pins or [under]:
            cells.append(Cell(f"{name}: {label}" if label else name, run, target,
                              native=dict(native(**given)) if native else {},
                              fault=fault(**given) if fault else None, at_run=at_run, required=bool(pins)))
    return cells


def _parameter_grid(check) -> Iterable[tuple[str, dict, list]]:
    """Each parameter set of `check`'s own `pytest.mark.parametrize` marks (their product, as pytest
    collects them): its label, its arguments by name, and its marks, `check`'s own with the set's."""
    marks = list(getattr(check, "pytestmark", []))
    grids = [_parameter_sets(mark) for mark in reversed(marks) if mark.name == "parametrize"]
    for combination in itertools.product(*grids) if grids else [()]:
        arguments, own, labels = {}, list(marks), []
        for label, values, set_marks in combination:
            labels.append(label)
            arguments.update(values)
            own += set_marks
        yield "-".join(labels), arguments, own


def cell(family: str, covers: Callable[..., dict[str, str]]) -> Callable:
    """Marks a cell function one of `family`'s kernel matrix cells (tests/kernel_matrix.py): `covers` maps
    a parameter set's arguments to the combination of the family's axes its cell covers, whose
    `generation` the cell runs under (`cells_of`)."""
    def marked(check):
        check.family, check.covers = family, covers
        return check
    return marked


def covered(check) -> list[tuple[str, dict[str, str]]]:
    """Each cell of a matrix cell function (`cell`) by its label beside the combination it covers, read
    from its parameter sets without running it."""
    name = check.__name__.replace("_", " ")
    return [(f"{name}: {label}", check.covers(**arguments)) for label, arguments, _ in _parameter_grid(check)]


BF16_PRODUCTS = "needs a GPU whose bf16 products run, sm80 or later"
"""Why a library kernel's cell skips (`when`): flash, cuDNN, tokamax's Triton and the band run wherever bf16
products do (`bf16_dot_runs`), an A10 and an L4 among them, whatever Dew's own launches' sizes."""


def when(holds: Callable[[], bool], reason: str, check: Callable[[], None]) -> Callable[[], None]:
    """`check` where `holds()`, read as the cell runs, else skipped for `reason`: a cell gated on a capability
    (`bf16_dot_runs`, a package) rather than on a generation's launch sizes (`Cell.generation`). Read at the
    run, so a flow builds its cells, its parts' marks among them (`in_parts`), asking no device."""
    def run():
        if not holds():
            pytest.skip(reason)
        check()
    return run


def on_two_gpus(check: Callable[[], None]) -> Callable[[], None]:
    """`check` where this process sees two GPUs, else skipped (`when`): a two-GPU flow's cell."""
    import jax

    return when(lambda: jax.default_backend() == "gpu" and jax.device_count() >= 2, "needs two GPUs", check)


def isolated(tmp_path_factory) -> Callable[..., Callable[[], None]]:
    """A flow's `in_own(check, name, **given)`: `check` run as the suite runs a test, in a directory of its
    own (`tmp_path`) with tests/conftest.py's per-test settings, its own rung records, data cache, Hub answers
    and Hub cache, and a `monkeypatch` undone after it, each passed where it takes them."""
    def in_own(check, name: str, **given) -> Callable[[], None]:
        def run():
            directory = tmp_path_factory.mktemp(name)
            with pytest.MonkeyPatch.context() as patch:
                lane_environment.per_test_settings(patch, lambda part: directory / part)
                fixtures = {"tmp_path": directory, "monkeypatch": patch}
                taken = inspect.signature(check).parameters
                check(**{key: value for key, value in fixtures.items() if key in taken}, **given)
        return run
    return in_own


def repeats_bit_for_bit(step: Callable, *inputs, runs: int = 2, names: Iterable[str] | None = None) -> None:
    """`step(*inputs)` run `runs` times, the second retraced and reloaded (`jax.clear_caches`, JAX's caches in
    memory; a persistent compilation cache may hand it the first's executable): every leaf of every run's
    output the first run's bits (kernel-templates.md's reproducibility); each leaf named by `names` where
    given, else by its path."""
    import jax
    import numpy as np

    first = jax.tree.map(np.asarray, step(*inputs))
    paths = [jax.tree_util.keystr(path) for path, _ in jax.tree_util.tree_leaves_with_path(first)]
    labels = list(names) if names is not None else paths
    for run in range(1, runs):
        if run == 1:
            jax.clear_caches()
        again = jax.tree.leaves(jax.tree.map(np.asarray, step(*inputs)))
        for label, one, other in zip(labels, jax.tree.leaves(first), again, strict=True):
            np.testing.assert_array_equal(one.view(np.uint8), other.view(np.uint8),
                                          err_msg=f"{label} on run {run + 1}")

