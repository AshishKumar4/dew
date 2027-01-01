"""The step a run compiled, kept for the next process that starts the run again: its plan's executables and
what a start reads of their trace, held as a step compiled ahead holds them (`dew.training.ahead.AheadOfTime`)
where JAX keeps its executables, under its size limit. A start that finds it admits it as one compiled ahead
(`StepCompiler.pretrace_admit`), and traces and compiles no step."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import logging
import threading
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import jax

from dew import _facts
from dew._coordination import Produced, spanned
from dew._facts import Facts
from dew._records import JSON
from dew.nn.kernels import generation, refusals, restarts
from dew.telemetry.instrumentation import compiled_memory
from dew.training.ahead import (
    AheadOfTime,
    AheadProgram,
    BuildTarget,
    Executable,
    filed,
    programs_need,
    step_programs,
)

if TYPE_CHECKING:
    from jax.sharding import Mesh
    from jax.typing import DTypeLike

    from dew.nn.sharding import Link
    from dew.state import TrainState
    from dew.training.planning import Planned

_log = logging.getLogger(__name__)

_CALLED = "the run's step"

_ADMITTED = (refusals.refusal_snapshot, generation.device_holds)
"""The facts a start that takes a kept step has no need to ask again: the launches its search was refused,
which the step holds and hands on (`AheadOfTime.refusals`), and the memory of its devices, which the step is
admitted by as this start finds it."""


def name(digest: str, mesh: Mesh, rung: JSON, *, run: str) -> str | None:
    """What the step of `digest` (`rungs.step_digest`) at `rung` is kept by for the next process of `run`, the
    directory it is resumed from, on `mesh`'s kinds of device, beside every setting its trace reads of its
    process (`restarts.surroundings`, the XLA flags among them `mesh`'s), as a program kept for a restart
    is: a start takes it with nothing traced to hold it to. Another run of the same configuration searches
    its own. The facts its trace asked of the process are kept beside it (`keep`), as another start's own
    trace may ask others. The memory its devices had left is no part of it, which each process of a run
    finds its own: a start that takes the step checks it against its devices'. None where no statement names
    some of that."""
    around = restarts.surroundings(mesh.devices.flat)
    assignment = [(device.device_kind, device.id) for device in mesh.devices.flat]
    return None if around is None else hashlib.sha256(
        json.dumps([digest, assignment, rung, around, run], sort_keys=True).encode()).hexdigest()


def found(asked: str, mesh: Mesh) -> AheadOfTime | None:
    """The step kept for `mesh` by the name `asked`, else the one a start that asked by it settled on
    (`keep`); None where there is none this Dew reads, or where a fact its traces read of their
    process, such as which kernels measured fastest there, answers another way in this one. A cache that
    fails where JAX raises that raises here, for the round the run's processes look in to raise on each."""
    held_by = functools.partial(restarts.entry, restarts.kept_here(), called=_CALLED)

    held = held_by(f"dew-step-{asked}")
    if held is None and (settled := held_by(f"dew-start-{asked}")) is not None:
        held = held_by(f"dew-step-{settled.decode()}")
    if held is None:
        return None
    facts, _, step = held.partition(b"\n")
    try:
        if (moved := restarts.moved_fact(spanned(mesh))(json.loads(facts))) is not None:
            _log.info("the step kept for this run is compiled again: %s answers another way in this process",
                      moved)
            return None
        return AheadOfTime.read(step, "the compilation cache")
    except ValueError as refused:
        _log.info("the step kept for this run is compiled again: %s", str(refused))
        return None


def packaged(planned: Planned, placed: TrainState, *, key: dict[str, JSON], plan: JSON,
             links: Mapping[str, Link], copies: Mapping[tuple[str, ...], DTypeLike], mesh: Mesh
             ) -> AheadOfTime | None:
    """`planned`'s step and its companions by role (`Planned.inventory`), compiled for `mesh` over the run's
    `placed` state, as a step compiled ahead holds them, found by `key` (`ahead.pretrace_key_for`), with the
    `plan`, `links` and narrow `copies` its trace took; None where XLA states no memory of it, which its
    admission reads. Its programs are named by their bytes: no lowering is held to them. None leaves a choice
    to run time: its devices compiled it."""
    step = planned.executable
    memory = compiled_memory(step)
    if memory is None:
        return None
    companions = {role: each for role, each in planned.inventory() if role != "step"}

    devices = list(mesh.devices.flat)

    def program(compiled: jax.stages.Compiled) -> AheadProgram:
        held = Executable.of(compiled, target=devices)
        return AheadProgram(held.digest, held)

    whole = program(step)
    beside = {role: program(companion) for role, companion in companions.items()}
    # What the step and its companions need of a device (`programs_need`), each with the bytes held and built
    # beside it (`step_programs`: a prepare's resident model, prefetched batches, sibling prepared
    # microbatches), as a step compiled ahead states it, never this process's allocator limit: a peer's
    # smaller pool admits a step that fits it (row 21836), and refuses one that does not (row 21843).
    need = programs_need(generation.own_device(devices), [(compiled_memory(executable), held, built)
                                                          for executable, held, built
                                                          in step_programs(planned, {}, placed)])
    built = dataclasses.replace(BuildTarget.of(devices), memory=need)
    return AheadOfTime(
        built.generation, len(devices), {str(axis): int(size) for axis, size in mesh.shape.items()},
        whole.program, whole.executable, flops=None, argument_bytes=memory.argument,
        output_bytes=memory.output, alias_bytes=memory.alias, temp_bytes=memory.temp,
        code_bytes=memory.generated_code, live_bytes=memory.live, links=dict(links),
        target=generation.device_target(generation.own_device(devices)), plan=plan, built=built,
        refusals=refusals.refused_launches(), sampled=beside.get("sampled"),
        prepare=beside.get("prepare"), commit=beside.get("commit"), pretrace_key=key,
        copies=tuple(sorted((tuple(path), jax.numpy.dtype(dtype).name) for path, dtype in copies.items())))


def keep(name: str, step: Callable[[], AheadOfTime | None], mesh: Mesh, reads: Facts, *, asked: str
         ) -> Produced[None] | None:
    """Keep what `step` packages by `name`, which a start that asks by `asked` finds it by too, with the facts
    the traces of its search `reads` of the process, which that start asks again (`found`), but those it is
    admitted by (`_ADMITTED`). On a thread of its own, which the process waits for as it ends: a run
    serializes its executables beside its steps, whether or not they have run (an XLA:CPU executable's
    kernels and a sort it ran among them, from JAX 0.12.2.post54). JAX's cache is written by the first
    process of a pool alone, and read by all, so the others keep none (None). One whose trees or facts no
    file holds is not kept. A write that fails where JAX raises its cache's errors is the outcome of what is
    returned, for the run to raise on every process as it ends (`StepCompiler.steps_kept`)."""
    if jax.process_index() != 0:
        return None

    admitted = {key for fact in _ADMITTED for key in _facts.of(fact, reads)}
    asked_again = {key: answered for key, answered in reads.items() if key not in admitted}

    def packaged_and_kept() -> None:
        try:
            made = step()
            facts = json.dumps(restarts.facts_told(asked_again, spanned(mesh))).encode()
        except (TypeError, ValueError) as refused:
            _log.info("the run's step is traced again by its next process: %s", str(refused))
            return
        if made is None:
            return
        # Written by this process alone, no vote of its pool's to come: a failure is raised here (row 19994).
        put = functools.partial(restarts.put_entry, restarts.kept_here(), called=_CALLED)
        put(f"dew-step-{name}", facts + b"\n" + filed(made))
        if asked != name:
            put(f"dew-start-{asked}", name.encode())

    # Running as its readers take it, so none cancels the write the others wait for.
    written: Produced[None] = Produced.started()

    def run() -> None:
        try:
            packaged_and_kept()
        except BaseException as failure:
            _log.warning("the run's step is not kept for its next process: %s", str(failure))
            written.set_exception(failure)
        else:
            written.set_result(None)

    threading.Thread(target=run, name="dew-kept-step").start()
    return written
