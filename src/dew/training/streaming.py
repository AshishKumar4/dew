"""Whether a fresh run streams its parameters from the host (row 1880): the plan its devices hold, priced
against the step that keeps the state on the host (`Layout(host=("variables",))`), each as a step time
(`dew.training.memory.StepPrice`).

A run whose devices hold no plan of its step trains streamed where the devices hold that one; where they
hold both, the cheaper step is taken: the device plan's step is its compute, a remat rung's recompute
among it, and the streamed step its compute or its host link's transfers, whichever is longer, the two
overlapping layer by layer, and then its update on the host (`StepPrice.seconds`). A run that states its
layout keeps it, and so does one the streamed step cannot run: a state streamed lives on a CPU companion
of the devices, which a process holds only where it was started with one (training.md, "Parameters on the
host"), and a part that states no host link (`GpuTarget.host_links`) prices no streamed step. Each refusal
is said by name where the plans are chosen (`refusal`, `Choice`)."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import logging
import operator
from collections.abc import Iterator, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh

from dew._coordination import broadcast_from_process_zero
from dew._devices import device_memory
from dew._records import JSON, listed, record, text
from dew.batch import FROZEN
from dew.distributed.batches import batch_shardings, placed_abstract, prefetched_bytes
from dew.distributed.host import companion_mesh
from dew.distributed.placement import Layout, Overfull, device_bytes, placed_shapes
from dew.mesh import LayoutRefused
from dew.nn.kernels.generation import gpu_target
from dew.nn.protocols import ComputesIn, computes_in
from dew.telemetry.instrumentation import StepFlops, step_flops
from dew.training._fit import Start, handed, staged
from dew.training.diloco import DILOCO_ON_HOST
from dew.training.distributed import marked, microbatch_shapes
from dew.training.execution import PLAIN_LOOP, HostExecution, HostPlan, frozen_trees, stack_sites, unscanned
from dew.training.memory import (
    StepPrice,
    Unpriced,
    device_price,
    host_memory_rate,
    host_update_seconds,
    layer_gathers,
    local_devices,
    step_fits,
    streamed_price,
)
from dew.training.model_flops import model_batch
from dew.training.planning import Planned, PlanRefused, Rung
from dew.training.repricing import scheduled
from dew.training.transaction import COMMIT_FIELDS, loss_arguments

_log = logging.getLogger(__name__)

STREAMED = ("variables",)
"""The layout's host fields of a streamed run: its whole state the host's (`Layout.host`)."""


@dataclasses.dataclass(frozen=True)
class Choice:
    """The plans a run chose its layout among: whether its devices hold a plan of its given layout's step
    (`held`) and whether they hold the streamed step (`fits`), each one's step price where its part rates
    it (`device`, `streamed`; None otherwise), why the streamed one was not a candidate (`refused`), and
    whether it was taken (`streams`); or, for a run resuming a checkpoint (`resumed`), the layout that
    checkpoint trained in, laid out alike (`resumed_layout`), no plan priced. `streamed_headroom` is the
    bytes the streamed step's fit check found its tightest device had to spare (`step_fits`, negative where
    short), as a plan's probes record the device ladder's; None where that check did not run or read none."""

    held: bool
    fits: bool
    device: StepPrice | None
    streamed: StepPrice | None
    refused: str | None
    streams: bool
    resumed: bool = False
    streamed_headroom: int | None = None
    spilled: tuple[tuple[str, ...], ...] = ()
    """The commit's fields (`COMMIT_FIELDS`) each layout it tried kept in the host's memory where the given
    layout's devices held no plan (`_spilled_taken`), in order, the last the one taken where `held`."""

    def record(self) -> dict[str, JSON]:
        return {"held": self.held, "fits": self.fits,
                "device": None if self.device is None else self.device.record(),
                "streamed": None if self.streamed is None else self.streamed.record(),
                "refused": self.refused, "streams": self.streams, "resumed": self.resumed,
                "streamed_headroom": self.streamed_headroom, "spilled": [list(each) for each in self.spilled]}

    def noted(self, error: BaseException) -> None:
        """`error`, a plan or a layout the devices do not hold, noted with what this choice found of the
        layouts keeping the commit's fields in the host's memory (`spilled`) and of the streamed step: why it
        was no candidate, or that the devices do not hold it either."""
        # Where a plan was held after the given layout's was not, the last field set tried held it.
        for fields in self.spilled[:-1] if self.held else self.spilled:
            error.add_note(f"Keeping {' and '.join(fields)} in the host's memory between steps "
                           f"(Layout(host={fields!r})) was considered: the devices hold no plan of it "
                           "either.")
        if self.refused is not None:
            error.add_note(f"Streaming the parameters from the host (Layout(host=('variables',))) was not "
                           f"considered: {self.refused}.")
        elif not self.streams and not self.fits:
            error.add_note("Streaming the parameters from the host (Layout(host=('variables',))) was "
                           "considered: the devices do not hold that step either.")


NOT_BUILT = 7908
"""The ledger row of the runs the streamed step is not built for yet (`refusal`)."""


def unchosen(trainer, *, stated: bool, ahead: bool) -> str | None:
    """The reason a fresh run chooses no layout before its state is placed (`laid_start`), None where it
    chooses one: a stated layout is honored as stated; a custom step owns its execution; a run lowering for
    another target or making its batches by a rollout prices no plan of its first batch here; and DiLoCo's
    groups and a step compiled ahead hold the layouts they were built at."""
    if stated:
        return "the run states its layout"
    if trainer.step is not None:
        return "a custom step owns its execution"
    if trainer._lower_for is not None:
        return "the run lowers its step for another target, whose devices price no plan here"
    if trainer.rollout is not None:
        return ("the run's rollout makes its steps' batches, which its stream's first batch is none of: no "
                "step is priced before a rollout runs")
    unbuilt = ((trainer.diloco is not None, "DiLoCo's groups", DILOCO_ON_HOST),
               (ahead, "a step compiled ahead", NOT_BUILT))
    return next((f"the streamed step is not built for {what} yet (row {row})"
                 for refused, what, row in unbuilt if refused), None)


def refusal(trainer, *, stated: bool, ahead: bool) -> str | None:
    """Return the reason a host layout cannot be priced for this run: none is chosen (`unchosen`), or the
    streamed step is not, which needs a host CPU companion, a supported read of frozen stacks and a device
    with measured host links."""
    unpriced = unchosen(trainer, stated=stated, ahead=ahead)
    if unpriced is not None:
        return unpriced
    if trainer.phase_passes.sampled is not None:
        return ("the streamed step is not built for a pass count drawn per microbatch (sampled_passes) yet "
                f"(row {NOT_BUILT})")
    target = gpu_target()
    if target.host_link_rate is None:
        return (f"the streamed step is not priced on {target.device_kind} yet: no host-link rate is stated "
                f"for it (`GpuTarget.host_links`; row {NOT_BUILT})")
    try:
        companion_mesh(trainer.device_mesh)
    except ValueError as missing:
        return f"the process holds no CPU companion of its devices: {missing}"
    # A frozen stack a plain loop runs, which no host layout holds in bank memory (`unscanned`), read from
    # the objective's draw's shapes (row 8336: a LoRA fit over an unscanned decoder raised where its
    # streamed start placed its frozen base; row 8765: one site refuses by name).
    return frozen_loops(trainer, trainer.objective.drawn_shapes())


def frozen_loops(trainer, variables) -> str | None:
    """Why a streamed layout of `trainer`'s run over `variables` (shapes alike) cannot place its frozen
    trees, None where it can: a stack among them a plain loop runs (`execution.unscanned`), which every
    tree's placement refuses (`execution.resident`)."""
    reasons = (unscanned(sites) for _, _, sites in frozen_trees(variables, stack_sites(trainer.objective,
                                                                                         variables)))
    return next((reason for reason in reasons if reason is not None), None)


def _batch_flops(calls: Sequence[tuple[jax.stages.Compiled, float]]) -> StepFlops | None:
    """The FLOPs a step's loader batch runs: each of its programs' at the calls the batch makes of it
    (`repricing.scheduled`; rows 19022, 19026); None where any program's are unknown."""
    each = [(step_flops(program), count) for program, count in calls]
    if any(flops is None for flops, _ in each):
        return None
    return functools.reduce(operator.add, [count * flops for flops, count in each if flops is not None])


def priced(plan: Planned, dtype, accumulation: int, moved: int = 0) -> StepPrice:
    """The step of the device plan `plan` (`StepCompiler.planned_unplaced`'s), a loader batch's, priced
    (`device_price`) at the calls its dispatch makes of its programs, its commit's once an update of
    `accumulation` batches (`repricing.scheduled`; row 19026); where its layout keeps some of the commit's
    fields in the host's memory (`_spilled_taken`), their `moved` bytes fetched and written back over the
    host link as often as the step commits, past its backward (`StepPrice.host`)."""
    prepare, commit = (None if companion is None else companion.executable
                       for companion in (plan.prepare, plan.commit))
    calls = scheduled(plan.executable, plan.split, accumulation, prepare, commit)
    target = gpu_target()
    price = device_price(_batch_flops(calls), target, dtype)
    if not moved:
        return price
    rate = target.host_link_rate
    assert rate is not None, "a plan is priced against the streamed step where its part states its links"
    commits = next((count for program, count in calls if program is commit), 1.0)
    return dataclasses.replace(price, host=commits * 2 * moved / rate)


def streamed(trainer, start: Start, batch, dtype, device_steps: tuple, update: float
             ) -> tuple[bool, int | None, StepPrice | None]:
    """Admit the streamed step, its split-prepare companion when active, and any sampled variant before
    placement (row 19022). Include input staging and prefetched batches in the memory estimate, and price
    one microbatch per link transfer plus prepare work once per logical step."""
    from dew.nn.backbones.layer_names import holds_banks

    mesh, abstract = trainer.device_mesh, start.abstract
    # The batch read in the split the run states, each microbatch an attempt of its own that fetches the
    # parameters again (`StepCompiler._compile_host`).
    split = trainer._shape.windowed or 1
    whole_batch, batch = batch, microbatch_shapes(batch, split)
    # Pricing needs only the CPU topology. Admission runs when placing the state.
    companion = companion_mesh(mesh)
    watched = None if trainer.inspection is None else trainer.inspection.watched
    prepare_exe = None
    prepared_micro = None
    sites = stack_sites(trainer.objective, abstract.variables)
    with trainer._traced_on(mesh):
        execution = HostExecution(trainer.objective, trainer.layout, mesh, companion,
                                  sites, device=device_steps,
                                  gathered=layer_gathers(trainer.objective, abstract.variables,
                                                         mesh.devices.size),
                                  split=split)
        prepare_exe, prepared_micro = execution.compiled_prepare(whole_batch, abstract.updates)
        if prepared_micro is not None:
            batch = prepared_micro
        window = split * trainer.accumulation
        steps = []
        for sampled in (None, *(() if watched is None else (watched,))):
            arguments = loss_arguments(trainer.objective, abstract, batch, window, split, watched=sampled)
            # A frozen model's banks where the state places them, in bank memory beside the accelerator: the
            # snapshot reads them as the state holds them (`HostExecution.snapshot`).
            variables = {name: placed_shapes(abstract.variables[name], start.shardings.variables[name])
                         if holds_banks(tree) else tree for name, tree in arguments[0].items()}
            steps.append(execution.compiled_whole(variables, batch, arguments[1]))
    (compiled, (primal, frozen, rest, _, here)), *sampled_steps = steps
    devices = local_devices(mesh)
    built = max(device_bytes((primal, frozen, rest, here), devices, memory="device").values())
    # When whole-step split prepare stays on device across microbatches, account for its resident microbatch
    # footprint in peak device memory (row 19177).
    held_prepared = (
        split * max(device_bytes(prepared_micro, devices, batch_shardings(mesh, prepared_micro),
                                 memory="device").values())
        if execution._pre_transformed and prepared_micro is not None else 0)
    prefetched = prefetched_bytes(whole_batch, jax.tree.map(lambda leaf: leaf.sharding, whole_batch),
                                  trainer._shape.prefetch)
    # A process whose compile XLA refused for memory (None) takes part in the agreement as one that does
    # not fit, as a plan's candidate's does: every process answers alike, and none waits on another.
    fits, headroom = step_fits(compiled, mesh, prefetched + built + held_prepared, built + held_prepared,
                               placed=False)
    if execution._pre_transformed:
        prep_fit, prep_room = step_fits(prepare_exe, mesh, prefetched + built + held_prepared, 0,
                                        placed=False)
        fits = fits and prep_fit
        headroom = None if headroom is None or prep_room is None else min(headroom, prep_room)
    for sampled, _ in sampled_steps:
        # The tighter margin of the two, unknown where the sampled step's is.
        held, room = step_fits(sampled, mesh, prefetched + built + held_prepared, built + held_prepared,
                               placed=False)
        fits = fits and held
        headroom = None if headroom is None or room is None else min(headroom, room)
    if not fits or compiled is None or (execution._pre_transformed and prepare_exe is None):
        return False, headroom, None
    trainer._compiler._host_plan = HostPlan(
        key=(trainer.objective, trainer.layout, mesh, companion, sites, device_steps, split),
        execution=execution)
    # The parameters the step trains, the vjp's primal, moved there and back each attempt.
    parameters = max(device_bytes(primal, devices).values())
    # Read once an attempt, beside them, and differentiated by nothing: the averaged weights the step reads
    # (an EMA reference, `Step.ema`), and the banks of every frozen tree the host keeps, its frozen
    # parameters' (a LoRA base, the run's frozen collection) and its frozen roots' (`frozen_trees`: a
    # distillation's teacher whole), each forward's fetch of them from host memory; their other leaves stay
    # resident on the devices, which the admission counts.
    # The run's own frozen collection is among the primal's frozen leaves (`frozen`), the snapshot's
    # parameters holding it; its nested roots' trees are the snapshot's other collections' (`rest`).
    banked = [frozen, *(tree for path, tree, _ in frozen_trees(rest, execution.sites) if path != (FROZEN,))]
    ema = device_bytes(here.ema, devices)
    banks = device_bytes(banked, devices, memory="pinned_host")
    averaged = max(ema[device] + banks[device] for device in devices)
    try:
        flops = _batch_flops([(compiled, float(split)),
                              *([(prepare_exe, 1.0)] if prepare_exe is not None else [])])
        price = streamed_price(flops, gpu_target(), dtype,
                               split * parameters, update, read_once=split * averaged)
    except Unpriced:
        price = None
    return fits, headroom, price


def host_updated(start: Start, companion: Mesh) -> int:
    """The bytes a streamed step's update reads and writes on this process's host (`host_update_seconds`'
    `updated`): each of its CPU companion's devices its shards of the parameters, the optimizer's state and
    the averaged weights, read and written, and the gradient's, read, `start` laid out streamed."""
    abstract = start.abstract
    weights, held = abstract.variables["params"], start.shardings.variables["params"]
    devices = local_devices(companion)
    params = device_bytes(weights, devices, held)
    other = device_bytes((abstract.opt_state, abstract.ema), devices,
                         (start.shardings.opt_state, start.shardings.ema))
    return sum(2 * params[device] + other[device] for device in devices)


def chosen(held: bool, fits: bool, device: StepPrice | None, stream: StepPrice | None) -> bool:
    """Whether the run streams: where its devices hold the streamed step (`fits`) and no plan of the given
    layout's (`held`), or hold both and the streamed step is priced the cheaper (a part that rates neither
    keeps its devices' plan)."""
    if not fits:
        return False
    if not held:
        return True
    return device is not None and stream is not None and stream.seconds < device.seconds


@contextlib.contextmanager
def noting(trainer) -> Iterator[None]:
    """Within the block, a plan or a layout the devices do not hold (`PlanRefused`, `LayoutRefused`) is noted
    with what the run's layout choice found of the streamed step (`Choice.noted`): a run never ends short of
    memory without saying whether streaming was considered, and why not."""
    try:
        yield
    except (PlanRefused, LayoutRefused) as refused:
        if trainer.layout_choice is not None:
            trainer.layout_choice.noted(refused)
        raise


def compute_dtype(trainer, start: Start) -> np.dtype:
    """The dtype the run's step computes in: its trained modules' compute dtype, each as its model states it
    (`dew.nn.protocols.ComputesIn`), the widest of them; a module that states none computes in its
    parameters' as `start` holds them (the run's `param_dtype` applied, loaded parameters their own), as Flax
    does."""
    stated = [entry.module.dtype for entry in trainer.objective.program_key()
              if entry.trained and isinstance(entry.module, ComputesIn) and entry.module.dtype is not None]
    if stated:
        return np.dtype(jnp.result_type(*stated))
    return np.dtype(computes_in(None, start.abstract.variables["params"]))


def resumed_layout(trainer, step: int | None) -> Layout | None:
    """The layout of the checkpoint `trainer`'s run resumes (as `resume` asks, `Checkpoints.resumed`, the
    step every process agrees), the given one's with the host fields its rung recorded (`host`,
    `dew.training._written.checkpoint_envelope`); None for a fresh run. A checkpoint that recorded none
    trained on the devices."""
    checkpoints = trainer.checkpoints
    if checkpoints is None or step is None:
        return None
    rung = checkpoints._rung(step)
    host = () if rung is None else listed(record(rung, "rung").get("host", []), "rung host", read=text,
                                          what="the layout's host fields")
    return dataclasses.replace(trainer._given_layout, host=host)


def said(choice: Choice) -> None:
    """The choice, said once a run: which plan it took and what each costs, the checkpoint's it resumed, or
    why the streamed one was not priced."""
    if choice.resumed:
        _log.info("the run resumes its checkpoint's layout: the parameters %s",
                  "streamed from the host" if choice.streams else "on the devices")
    elif choice.spilled and choice.held and not choice.streams:
        _log.warning("the step keeps %s in the host's memory between steps (Layout(host=%r)), each step "
                     "fetching and writing them back: its devices hold no plan of it with them on the "
                     "devices: %s", " and ".join(choice.spilled[-1]), choice.spilled[-1], choice.record())
    elif choice.refused is not None:
        # A plain loop's refusal said as loudly as the streaming it costs (the API02 review: a plain decoder
        # lost the host layout its scanned default chose, unsaid): its remedy names no layer scan.
        (_log.warning if choice.refused.startswith(PLAIN_LOOP) else _log.info)(
            "the step does not stream its parameters from the host: %s", choice.refused)
    elif choice.streams:
        _log.warning("the step streams its parameters from the host (Layout(host=('variables',))): %s",
                     choice.record())
    else:
        _log.info("the step keeps its parameters on the devices: %s", choice.record())


def relaid(trainer, run, layout: Layout) -> None:
    """`trainer` laid out as `layout` states (`Trainer._laid_out`) and staged as the stream its start read
    first stages it (`staged`, `FitRun.stages`), as the run's first compile reads it, so a plan a layout's
    choice makes is over the shape that compile takes (`FitRun.searched`)."""
    trainer._laid_out(layout)
    trainer._shape = staged(trainer._shape, run.stages)


def laid_start(trainer, run, dataset, known) -> Start:
    """Restore the checkpoint's layout, honor a stated layout, or choose one over the first batch: the given
    layout where its devices hold a plan of its step, else the given one keeping the commit's fields in the
    host's memory where its devices hold that plan (`_spilled_taken`); and the streamed layout where it is
    priced (`refusal`) and its step is the cheaper or the devices hold no other. Rank zero chooses for the
    pool and fitting reuses the batch."""
    stated = trainer._layout_stated
    ahead = trainer._compiler.ahead is not None
    resumed = None if stated else resumed_layout(trainer, known.step)
    fixed = None if resumed is not None else unchosen(trainer, stated=stated, ahead=ahead)
    if resumed is not None:
        trainer._laid_out(resumed)
    if resumed is not None or fixed is not None:
        trainer.layout_choice = Choice(held=False, fits=False, device=None, streamed=None, refused=fixed,
                                       streams=resumed is not None and resumed.host == STREAMED,
                                       resumed=resumed is not None)
        said(trainer.layout_choice)
        return trainer._started(known=known)
    refused = refusal(trainer, stated=stated, ahead=ahead)
    if refused is not None and not any(map(device_memory, local_devices(trainer.device_mesh))):
        # Devices that state no memory hold every plan, which leaves no layout to choose.
        trainer.layout_choice = Choice(held=False, fits=False, device=None, streamed=None, refused=refused,
                                       streams=False)
        said(trainer.layout_choice)
        return trainer._started(known=known)
    # Each fit chooses afresh, from the layout it was given (a refit's of a run that streamed among them).
    given = trainer._given_layout
    trainer._laid_out(given)
    first = run.primed[2] if run.primed is not None else trainer._primed_first(run, dataset)
    # Staged as the stream the start read first stages it, as the run's first compile reads it (`relaid`).
    trainer._shape = staged(trainer._shape, run.stages)
    # As the loop hands its step the batch, counted on the host and its rows marked (`FitRun.marked`), so
    # the run's first compile takes the plan made here (`FitRun.searched`), where it planned
    # and compiled its step again.
    partition = run.primed[0] if run.primed is not None else trainer._stream_partition(dataset)
    batch = handed(placed_abstract(trainer.device_mesh, marked(partition, trainer._counted_batch)(first)),
                   trainer._shape.examples)
    # The step's phase the first batch's, as the run's first compile takes it (`Trainer._compiled_fresh`),
    # and its objective, at that phase's pass count, as it stands before the device plan's search climbs
    # its ladder: the streamed layout starts from it where it is taken, both plans priced at that count and
    # that phase's device steps (`PhasePasses.at`).
    active = trainer.phase_passes.objective_for(trainer.phase_passes.at(first))
    rung = Rung.of(active, xla_defaults=False, narrow=True)
    refused_given: LayoutRefused | None = None
    try:
        made: Start | None = trainer._started(known=known)
    except LayoutRefused as refused_start:
        made, refused_given = None, refused_start
    start = made
    if start is not None:
        # Its program compiled beside the plan (`Trainer._start_compiling`), which its placement then takes
        # (`Trainer._compiled_fresh`): begun after the plan, it compiled alone before the first step.
        trainer._start_compiling(run, start)
        try:
            trainer._planned_unplaced(run, start, batch)
        except LayoutRefused:
            start = None
    spill = Spill(None, given, 0, ())
    if (need := spill_need(trainer, start, refused_given)) is not None:
        spill = _spilled_taken(trainer, run, known, given, active, rung, batch, *need)
        made = start = spill.start if spill.start is not None else start
    # What the choice found so far, which the streamed step's pricing replaces where it reaches one: a
    # streamed start its devices refuse leaves it, as the refusal notes it (`noting`).
    trainer.layout_choice = Choice(held=start is not None and trainer._compiler.unplaced is not None,
                                   fits=False, device=None, streamed=None, refused=refused, streams=False,
                                   spilled=spill.tried)
    if refused is not None:
        said(trainer.layout_choice)
    elif (taken := _streamed_taken(trainer, run, known, start, active, rung, batch, spill)) is not None:
        return taken
    # The given layout's start, or the one keeping some of its commit's fields in the host's memory, which
    # its first compile takes the plan above over (the one its program compiles for, though its devices held
    # no plan); or, its devices holding none, its refusal, as a run that streams nothing refuses.
    if made is None:
        assert refused_given is not None
        raise refused_given
    return made


def spill_need(trainer, start: Start | None, refused: LayoutRefused | None
               ) -> tuple[int, dict[str, int]] | None:
    """What keeping some of the commit's fields in the host's memory must free on a device and the most
    bytes of each field the state holds a device holds, where the given layout's devices hold neither its
    state (`Overfull`) nor, before it is placed, a plan of its step (`StepCompiler.refused_unplaced`, the
    least any candidate of its search missed by); None where they hold a plan, or refused the layout for
    another reason."""
    if start is None:
        return (refused.short, refused.fields) if isinstance(refused, Overfull) else None
    searched = trainer._compiler.refused_unplaced
    if trainer._compiler.unplaced is not None or searched is None:
        return None
    misses = [-probe.headroom for probe in searched.probes
              if not probe.fits and isinstance(probe.headroom, int)]
    devices = list(trainer.device_mesh.devices.flat)
    held = {name: device_bytes(getattr(start.abstract, name), devices, getattr(start.shardings, name))
            for name in COMMIT_FIELDS if jax.tree.leaves(getattr(start.abstract, name))}
    return min(misses, default=1), {name: max(each.values()) for name, each in held.items()}


class Spill(NamedTuple):
    """What a fresh run's layout choice found of keeping the commit's fields in the host's memory
    (`_spilled_taken`): the start it took (None where it took none), its layout (the given one where none),
    the most bytes of those fields a device moves each way a step, and every field set it tried, in order."""

    start: Start | None
    layout: Layout
    moved: int
    tried: tuple[tuple[str, ...], ...]


def _spilled_taken(trainer, run, known, given: Layout, active, rung: Rung, batch, short: int,
                   fields: Mapping[str, int]) -> Spill:
    """Where the given layout's devices hold no plan of the step before its state is placed (`laid_start`),
    nor its state, the start of the given layout keeping some of the commit's fields (`COMMIT_FIELDS`: the
    optimizer state, the EMA) in the host's memory between steps (`Layout.host`: each step fetches them to
    commit and writes them back, its values unchanged) whose plan its devices hold, and the field sets
    tried. Each set of the fields the state holds (`fields`, the most bytes of each a device holds) and the
    layout keeps on its devices is tried, the fewest bytes first, but for one of fewer bytes than the least
    the devices were `short` by, which frees too little: the first whose plan the devices hold is taken, the
    run laid out so, its compiler the one holding that plan. None where no set holds one, the run laid out
    as `given` again at the device plan's rung (`active`'s), its compiler the one holding the given layout's
    refusal. The choice is said where it ends (`laid_start`, `_streamed_taken`)."""
    spilled = [name for name in COMMIT_FIELDS if name not in given.host and fields.get(name, 0) > 0]

    def moved(names: tuple[str, ...]) -> int:
        return sum(fields[name] for name in names)

    sets = sorted((names for count in range(1, len(spilled) + 1)
                   for names in itertools.combinations(spilled, count) if moved(names) >= short), key=moved)
    # Every process tries the sets in the first's order, as each takes the plan its devices hold.
    sets = [tuple(names) for names in broadcast_from_process_zero([list(names) for names in sets])]
    devices_compiler, devices_rung = trainer._compiler, Rung.of(active, xla_defaults=False, narrow=True)
    # The given start's program, compiling beside its plan, which the run takes back where no set holds.
    compiling = run.start_compiling
    tried: list[tuple[str, ...]] = []
    try:
        for names in sets:
            tried.append(names)
            layout = dataclasses.replace(given, host=(*given.host, *names))
            relaid(trainer, run, layout)
            rung.put(active)
            trainer._compiler = devices_compiler.anew(moved(names))
            try:
                laid = trainer._started(known=known)
                trainer._start_compiling(run, laid)
                trainer._planned_unplaced(run, laid, batch)
            except LayoutRefused:
                laid = None
            if laid is not None and trainer._compiler.unplaced is not None:
                devices_compiler.abandoned()
                return Spill(laid, layout, moved(names), tuple(tried))
            trainer._compiler.abandoned()
    except BaseException:
        trainer._compiler.abandoned()
        devices_compiler.abandoned()
        raise
    trainer._compiler = devices_compiler
    devices_rung.put(active)
    relaid(trainer, run, given)
    run.start_compiling = compiling
    return Spill(None, given, 0, tuple(tried))


def _streamed_taken(trainer, run, known, start: Start | None, active, rung: Rung, batch, spill: Spill
                    ) -> Start | None:
    """The streamed layout's start where the run takes it (`laid_start`), chosen against the plan `start`
    holds (None where its devices hold none), the given layout's or the one keeping some of its commit's
    fields in the host's memory (`spill`, their transfers priced beside it), as `laid_start` says, the run
    laid out streamed, `start`'s program compiling beside its plan let go (`FitRun.start_compiling`); else
    None, the run laid out as `spill.layout` again at the device plan's rung (`active`'s), its compiler the
    one holding that plan. Its choice records the field sets the spill tried (`Choice.spilled`)."""
    phases, given, spilled = trainer.phase_passes, spill.layout, spill.tried
    plan = trainer._compiler.unplaced if start is not None else None
    held = plan is not None
    device = unpriced = None
    if held:
        assert start is not None
        # The held plan priced first, by the given start, which computes in the dtype the streamed one
        # would: a plan priced not at all (its dtype rated by no datasheet) is the run's whatever the
        # streamed step would compile to, so no streamed start is made, traced or measured for it.
        try:
            device = priced(plan, compute_dtype(trainer, start), trainer.accumulation, spill.moved)
        except Unpriced as rated:
            unpriced = str(rated)
        kept = broadcast_from_process_zero(
            None if device is not None else f"the device plan's step is unpriced, which keeps its plan "
                                            f"({unpriced})")
        if kept is not None:
            trainer.layout_choice = Choice(held, fits=False, device=None, streamed=None, refused=kept,
                                           streams=False, spilled=spilled)
            said(trainer.layout_choice)
            return None
    # The device plan's search, released wherever the run turns from it: the streamed layout taken, or
    # the choice raising (`StepCompiler.abandoned`).
    devices_compiler = trainer._compiler
    try:
        relaid(trainer, run, dataclasses.replace(given, host=STREAMED))
        # The device plan's climb and plans undone: the streamed step is priced at the rung its host step
        # starts at, the objective's own or the one its remat policy states (`StepCompiler.unsearched_rung`),
        # as it compiles there.
        devices_rung = Rung.of(active, xla_defaults=False, narrow=True)
        rung.put(active)
        trainer._compiler = devices_compiler.anew()
        trainer._compiler.unsearched_rung(active)
        laid = trainer._started(known=known)
        dtype = compute_dtype(trainer, laid)
        # A held device plan gives way to the streamed step only where it is priced dearer (`chosen`), and the
        # streamed step is never priced under its update on the host (`host_update_seconds`): a held plan
        # priced no dearer than that update is the run's whatever the streamed step compiles to, so it
        # compiles nothing, not the whole host program for a device plan priced under the update. Every
        # process decides as the first does, as each takes the plan it chooses.
        # The host updates once an update's batches, as the devices' plan commits (`priced`).
        update = host_update_seconds(host_updated(laid, companion_mesh(trainer.device_mesh)),
                                     host_memory_rate()) / trainer.accumulation
        kept = None if device is None or device.seconds > update else (
            f"the device plan's step is priced no dearer than the streamed step's update on the host alone "
            f"({update:.3g} s)")
        # The first process's reason, which every process takes.
        kept = broadcast_from_process_zero(kept)
        if kept is not None:
            trainer.layout_choice = Choice(held, fits=False, device=device, streamed=None, refused=kept,
                                           streams=False, spilled=spilled)
        else:
            with phases.scoped(trainer, trainer._compiler):
                fits, headroom, price = streamed(trainer, laid, model_batch(batch), dtype,
                                                 trainer.phase_passes.device, update)
            trainer.layout_choice = Choice(held, fits, device, price, None,
                                           streams=broadcast_from_process_zero(
                                               chosen(held, fits, device, price)),
                                           streamed_headroom=headroom, spilled=spilled)
        said(trainer.layout_choice)
        if trainer.layout_choice.streams:
            devices_compiler.abandoned()
            run.start_compiling = None
            return laid
    except BaseException:
        devices_compiler.abandoned()
        raise
    # The device plan taken: its compiler, which holds the plan the run's first compile takes, and its rung.
    trainer._compiler = devices_compiler
    devices_rung.put(active)
    relaid(trainer, run, given)
    return None
