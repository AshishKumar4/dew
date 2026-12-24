"""The programs a server runs over its cache (`dew.inference.serving.Server`): its steps, each compiled once
at a size (`dew.inference.serving_sizes.StepSizes`), over each size its pool of pages grows to; what each
takes of the devices, which says what a step has room to admit; and the compiles made behind the steps, so a
row that reaches further, drafts deeper or outgrows the pool waits on none.

A program compiles from shapes alone and holds no array of the server's, so one compiles on a thread of its
own while the steps run. Over several processes every process compiles alike, at the steps and in the order
their agreements give."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import logging
import statistics
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.experimental import checkify
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from dew import _cache
from dew._coordination import agreed_reads
from dew._devices import device_memory
from dew._records import JSON
from dew.batch import Variables
from dew.distributed.placement import placed_bytes
from dew.inference.engine import compiled_behind
from dew.inference.pages import laid
from dew.inference.serving_apart import PrefillMesh
from dew.inference.serving_kernel import (
    Admission,
    AdmittedSize,
    Bindings,
    Call,
    Dispatched,
    Formats,
    Held,
    Placement,
    PoolPrograms,
    Settling,
    Slots,
    admitted_types,
    compiled_for,
    decode_programs,
    entry_programs,
    entry_shapes,
    filling_program,
    grown_program,
    halt_program,
    joined,
    lending_program,
    move_program,
    opened,
    page_programs,
    page_shapes,
    resident_formats,
    state_programs,
    state_shapes,
    state_shardings,
    table_program,
)
from dew.inference.serving_keys import compile_row_keys, key_data, row_keys
from dew.inference.serving_moves import (
    call_bytes,
    call_shapes,
    held_by_all,
    held_here,
    keyed_on,
    local_groups,
    row_groups,
)
from dew.inference.serving_room import (
    Fit,
    Terms,
    Waiting,
    agreed_fits,
    fits_now,
    least_spare,
    least_times,
    next_size,
    placed_after,
    stand_in,
)
from dew.inference.serving_rows import PagedRows, RowField, admission_of, row_fields
from dew.inference.serving_sizes import StepSizes
from dew.mesh import batch_axes
from dew.nn.kernels import generation, restarts
from dew.nn.kernels.options import Fetched, OuterProgram, compiled_together, compiler_options, shapes_of
from dew.nn.numerics import Numerics
from dew.nn.progress import Progress
from dew.nn.protocols import Layered, Looped
from dew.nn.sharding import FORWARD, placing, whole
from dew.sampling.decoding import Finishing, LogitsTransform
from dew.sampling.guided import Grammar
from dew.telemetry.records import traceback_text
from dew.telemetry.room import stated

_log = logging.getLogger(__name__)


_POOLED_SERVERS = itertools.count()
"""The servers made over several processes, each made on every one, so its number is the same on each: what
names its stream of agreements (`agreeing_apart`)."""


class Programs:
    """One server's programs: `over`, those of the pool it holds now, and the larger pools' made ahead."""

    def __init__(self, model: nn.Module, variables: Variables, sizes: StepSizes, *, slots: int, pad_id: int,
                 head: int, transforms: tuple[LogitsTransform, ...], stopping: Finishing,
                 grammar: Grammar | None, progress: Progress, precision: Numerics | None, mesh: Mesh | None,
                 apart: PrefillMesh | None, context: tuple[int, int, np.dtype] | None) -> None:
        self.sizes, self.rows = sizes, sizes.rows
        self.slots, self.pad_id, self.head = slots, pad_id, head
        self.transforms, self.stopping, self.grammar = transforms, stopping, grammar
        self.progress = progress
        """The run's progress a model that reads one draws at (`dew.nn.progress`), an input of every step like
        the weights, which `Server.reload` moves to each version it serves without a compile."""
        self.precision = precision
        """The numerics the server's task's run trained in, which every step traces under; None, those in
        effect around it."""
        # The rows' keys' PRNG implementation, and the trace states the server was made under (`context`).
        self.prng, self._made_under = self.rows.placement.prng, _cache.carried()
        self.mesh, self.groups = mesh, row_groups(mesh)
        self._admitted = None if mesh is None else NamedSharding(mesh, P(batch_axes(mesh) or None))
        self._keyed_on = keyed_on(self._admitted)
        self.local = local_groups(self._admitted, slots, self.groups)
        """The groups of slots on this process's devices, which it seats and reads: every group on one
        process; on a mesh over several, each process its own."""
        self.pooled = self._admitted is not None and not self._admitted.is_fully_addressable
        """Whether the server's mesh spans several processes, which step it together."""
        self._processes = restarts.spanned(mesh)
        """The processes whose work the server is (`restarts.within`)."""
        self.apart = apart
        """Where the prompts prefill, where that is a mesh of their own (`Server.from_task`)."""
        # Nothing of the server's own: dropping a server frees its cache and weights at once.
        self.carries: Callable[[int, Sequence[str]], dict[str, RowField]] = functools.partial(
            row_fields, key=key_data(self.prng), slots=slots // self.groups, pages=self.rows.width,
            capacity=sizes.capacity, opening=sizes.opening, context=context,
            passes=model.loop.steps if isinstance(model, Looped) and model.loop is not None else 0)
        """What each row of an admission of pieces of a width that carry the fields named holds, by name
        (`row_fields`), `context` a cross-attention decoder's length, width and dtype."""
        from dew.nn.kernels import tuning_run

        self._tuned_picks = generation.triton_runs() or tuning_run._on_its_tpu()
        self.over: PoolPrograms
        """The programs over the pool the server holds (`open`, `grown`)."""
        self.bindings: Bindings = {}
        """The steps bound to the weights served now, which a server drops as it gives those up."""
        self._settling = Settling(learns=not self.pooled), Settling(learns=not self.pooled)
        """Whether its decoding steps and its admitting ones compile stating their weights settled, over every
        size of its pool."""
        self.movers: dict[str, Callable] = {}
        """The programs that move the pool's pages and tables and its rows' states, by name."""
        self.ready: dict[int, PoolPrograms] = {}
        """What the server runs over each larger size of its pool, by a group's pages, compiled before the
        pool grows to it (`prepare`)."""
        self.ahead: tuple[int, Future[PoolPrograms]] | None = None
        """The size compiling behind the steps and what it settles (`compile_ahead`)."""
        self.behind: tuple[tuple[AdmittedSize | None, Held], Future[None]] | None = None
        """The step compiling behind the others, by an admitting one's size, None for a decoding one, and
        what it reads and runs; and what it settles (`call_ahead`)."""
        self._uncompiled: set[tuple[AdmittedSize | None, Held]] = set()
        """The steps that did not compile behind the others."""
        self._refused_in: dict[AdmittedSize, int] = {}
        """The most bytes this process's devices had to give as a compile refused each admitting step for
        their memory, over any of its pools."""
        self.agreed_ready = False
        """Whether every process held a larger pool's programs ready as the last step agreed
        (`larger_ready`)."""
        self.narrowest = sizes.group
        """The fewest rows of a group that a decoding step every process has compiled runs, as the last step
        agreed: rows move down for one that is there (`Server._compacted`)."""
        self.extent = 0
        """The most slots a row held once the last call ran, on any process."""
        self._opened: tuple[PoolPrograms, dict[str, Callable]] | None = None
        """A repeatable server's programs over the pool it opened with, and what moves that pool's pages and
        states, which each of its batches begins with (`restarted`)."""
        self._stream = f"serving-pool-ahead/{next(_POOLED_SERVERS)}" if self.pooled else None
        """The stream its compiles behind the steps agree in, over several processes (`compile_ahead`)."""
        self.calls: dict[tuple[Placement, AdmittedSize | None], Call] = {}
        """Each kind of call the steps have made, its admission as shapes, which a larger pool's programs are
        compiled for."""
        with self.context():
            self.types = admitted_types(model, variables, pad_id, self.blank(sizes.share, 1, ()),
                                        self.rows.placement, progress)
            """The recurrent state leaves a row carries between prefill and decode."""

    @contextlib.contextmanager
    def context(self) -> Iterator[None]:
        """The mesh the model traces under, so a layer that reads it, such as an expert exchange, finds it,
        and its projections' weights each whole on it (`placing`, `dew.nn.sharding.FORWARD`), so a
        projection mapped per shard takes a launch on each device's rows (off a mesh none, so its programs
        are its task's own calls'), under the numerics its task's run trained in, with its rows' PRNG
        implementation the default, so a key a layer draws (a stochastic rounding stream) is of the
        implementation its cache was opened with, whatever thread serves it, and the kernel choices it was
        made under (a banked stack's scan, `generation.chosen(layer_scan=...)`), which hold per thread. The
        model runs its stack and sequences whole (`whole`): on a mesh with a stage or sequence axis the
        training forward pipelines the stack or splits a sequence's positions, which one token a step leaves
        nothing to do. What it compiles, over the mesh or on this process's devices alone, is the work of the
        processes the mesh spans (`restarts.within`)."""
        with (self._made_under(), contextlib.nullcontext() if self.mesh is None else jax.set_mesh(self.mesh),
              restarts.within(self._processes), whole(),
              placing(None if self.mesh is None else FORWARD),
              contextlib.nullcontext() if self.precision is None
              else generation.run_precision(self.precision),
              jax.default_prng_impl(self.prng)):
            yield

    def agreed[T](self, phase: str, operation: Callable[[], T],
                   said: Callable[[T], JSON]) -> tuple[T, list]:
        """`operation`'s outcome on this process, and what `said` gives of each process's, in rank order,
        for the choices each step makes alike on every process (whether it runs, how many rows a group
        admits and how wide, which fields they carry, which states it restores): this process's alone on
        a mesh within one process. On a mesh over several, a process whose `operation` fails stops every
        process at the agreement, as `dew._coordination.agreed` does. A step is one program every process
        enters, so a server over several processes is stepped on each of them together, through `run` or
        `step`, not by an `Engine` of each's own."""
        if not self.pooled:
            held = operation()
            return held, [said(held)]
        held, words = agreed_reads(phase, (operation() for _ in range(1)), said)
        assert held is not None, "a step's local phase returns its outcome"
        return held, words

    def placed(self, local: Sequence[np.ndarray]) -> list[jax.Array]:
        """This process's rows of an admission's arrays placed as the admission is (`_admitted`): every row
        where one process holds the mesh, and on a mesh over several, the admission's global arrays made
        of each process's rows."""
        if not self.pooled:
            return jax.device_put(list(local), self._admitted)
        assert self._admitted is not None, "a server over several processes is on a mesh"
        return [jax.make_array_from_process_local_data(self._admitted, leaf) for leaf in local]

    def named(self, local: Mapping[str, np.ndarray]) -> dict[str, jax.Array]:
        """`local`'s arrays placed as an admission's are (`placed`), by their names."""
        return dict(zip(local, self.placed(list(local.values())), strict=True))

    def row_keys(self, keys: Sequence[jax.Array | np.ndarray], *rows: np.ndarray) -> jax.Array:
        """The keys of an admission's rows on this process (`row_keys`), placed as the admission is: made in
        the server's own context but for its mesh, as each process makes its own rows', and as they are
        compiled ahead (`compile`). `keys` lie wherever their requests put them, or on the host: each
        goes to one device first, so every mix of them is one program's, and each group's from there to its
        devices by a copy alone, never through the host, so a key still being computed holds no call back."""
        with self.context(), jax.set_mesh(None):
            made = row_keys(jax.device_put(tuple(keys), self._keyed_on), *rows, self.prng, len(self.local))
        if self._admitted is None:
            return made[0]
        each, *shape = made[0].shape
        whole = (each * self.groups, *shape)
        groups = {device: 0 if index is None else (index[0].start or 0) // each
                  for device, index in self._admitted.addressable_devices_indices_map(whole).items()}
        return jax.make_array_from_single_device_arrays(whole, self._admitted, [
            jax.device_put(made[self.local.index(group)], device) for device, group in groups.items()])

    def blank(self, rows: int, width: int, grouped: Sequence[str]) -> Admission:
        """The shapes of an admission of `rows` rows a group whose pieces, padded to `width` tokens, carry
        the `grouped` fields, placed as a step's: no array of it is made."""
        def made() -> Admission:
            return admission_of({name: jnp.zeros((rows * self.groups, *held.shape), held.dtype)
                                    for name, held in self.carries(width, grouped).items()}, grouped)

        def shaped(leaf: jax.ShapeDtypeStruct, placed: jax.sharding.Sharding | None) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=placed)

        admission = jax.tree.map(lambda leaf: shaped(leaf, self._admitted), jax.eval_shape(made))
        # Off a mesh the host's arrays lie on no device of their own; the keys do (`row_keys`).
        return admission if self._admitted is not None else dataclasses.replace(
            admission, keys=shaped(admission.keys, self._keyed_on))

    def _admission_shapes(self, size: AdmittedSize) -> Admission:
        """The shapes of an admission of `size` as a step takes it, with what its pieces' rows are left as by
        their prefill on a mesh of its own, where the server runs one there; it compiles nothing."""
        admission = self.blank(size.rows, size.piece.width, size.fields)
        if self.apart is None:
            return admission
        with self.context():
            return dataclasses.replace(admission, prefilled=self.apart.left(
                *self._prefill(size, admission), onto=self.landing))

    def admitting_calls(self, sizes: Mapping[AdmittedSize, Iterable[Held]]) -> list[Call]:
        """The admitting steps of `sizes`: of each the `StepSizes.whole` one, then those that read and run
        what `sizes` gives it."""
        shapes = {size: self._admission_shapes(size) for size in sizes}
        whole = self.sizes.whole
        return [Call(self.sizes.admitting(size, held), shapes[size], size)
                for size, fewer in sizes.items() for held in (whole, *sorted({*fewer} - {whole}))]

    def _call(self, size: AdmittedSize | None, held: Held) -> Call:
        """The admitting step of `size`, or the decoding one where None, that reads and runs `held`."""
        return (self.decoding_call(held) if size is None else
                Call(self.sizes.admitting(size, held), self._admission_shapes(size), size))

    def decoding_call(self, held: Held) -> Call:
        """The decoding step that reads and runs `held` (`StepSizes.read_to`), as a call."""
        return Call(self.sizes.decoding(held), None)

    def shapes(self, model: nn.Module, weights: Variables) -> Slots:
        """The shapes of the server's state over `model`'s cache and `weights` (`opened`)."""
        return jax.eval_shape(functools.partial(
            opened, model, pad_id=self.pad_id, slots=self.slots, capacity=self.sizes.capacity,
            plan=self.rows.placement.plan, impl=self.prng, types=self.types), weights)

    def made(self, model: nn.Module, shapes: Slots, weights: Variables) -> PoolPrograms:
        """The programs the server's steps run over a state of `shapes`, `model`'s, and `weights`, arrays or
        their shapes: its layout-choosing decode step compiled (`resident_formats`) and the small program that
        stops its rows, every other at its first call or before it (`compile`)."""
        lies = state_shardings(self.mesh, shapes,
                               offloaded=isinstance(model, Layered) and model.kv_cache.offloaded)
        formats, chosen = resident_formats(
            model, weights, self.pad_id, self.rows.placement, self.sizes.decode_steps, shapes,
            lies, self._admitted, self.transforms,
            self.stopping, self.grammar, self.progress, self.head, pooled=self.pooled,
            bindings=self.bindings, settling=self._settling[0])
        step, admitting = (Dispatched(program, read_picks=self._tuned_picks, pooled=self.pooled,
                                      bindings=self.bindings, settling=settling)
                           for program, settling in zip(decode_programs(
                               formats, self._admitted, compiler_options()), self._settling, strict=True))
        # The compile that chose the layout is the decoding step: compiling it again at the
        # formats would repeat the server's largest compile (`resident_formats`).
        state = state_shapes(shapes, formats)
        return PoolPrograms(model, shapes_of(weights), formats, state, chosen, step, admitting, {}, {}, set(),
                            {}, {}, {}, None if self.apart is None else lending_program(formats),
                            compiled_for(halt_program(formats), state[1], state[1].active))

    def open(self, model: nn.Module, shapes: Slots, variables: Variables) -> None:
        """Make the programs over the server's first pool, whose state is of `shapes`, each weight read as a
        checkpoint stores it: laid with its depth contiguous for Rime's decode GEMV, a dense decoder's 16-row
        step took 3.71 ms on an H100 against 2.40 to 2.55 so stored."""
        self.over, _ = self.agreed(
            "a server's first step", functools.partial(self.made, model, shapes, variables), lambda _: None)

    def open_movers(self, states: Variables | None) -> None:
        """Make the programs that move the pool's pages and tables and its rows' states, the last to and from
        a store of `states`' shapes, None where rows keep none; each runs by its executable, as a step."""
        self.states = states
        self.movers = {name: Fetched(program)
                       for name, program in self._mover_programs(self.over.formats).items()}
        if self.sizes.repeatable:
            self._opened = self.over, dict(self.movers)

    def _arguments(self, over: PoolPrograms, call: Call, held: tuple[Variables, Slots, Slots] | None = None
                   ) -> tuple:
        """What `over`'s step takes for `call`: the weights and the state as `held`, or as shapes."""
        weights, *state = held or (over.weights, *over.state)
        return (over.model, weights, self.pad_id, call.placement, self.sizes.iterations(call.size), *state,
                call.admission, self.transforms, self.stopping, self.grammar, self.progress, self.head)

    def run(self, call: Call, variables: Variables, resident: Slots, carried: Slots) -> tuple:
        """Run `call`'s step over the weights and the state, its kind remembered (`calls`)."""
        placement, admission, size = call
        if (placement, size) not in self.calls:
            self.calls[placement, size] = call._replace(admission=shapes_of(admission))
        return self.over.taken(placement, admission)(
            *self._arguments(self.over, call, (variables, resident, carried)))

    def next_call(self, said: Sequence[Mapping], sized: AdmittedSize, admission: Admission | None,
                  resident: Slots, carried: Slots) -> Call:
        """The step's call, by what every process `said`: its placement, and the admission of `sized` it
        takes, its prompts prefilled where a mesh of their own does (`prefilled_apart`), None for a decoding
        step. Each row runs at its own count of a looped model's passes while a seated row on any process
        gives one, the one program of every count, compiled at the first (`Dense.counted`); each step reads
        and feeds the rows as many slots and tokens as they take (`StepSizes.needed`), where it is
        compiled."""
        if admission is None:
            held = self.sizes.read_to(said, counted=sized.counted)
            return Call(self.sizes.decoding(held, counted=sized.counted), None)
        if self.apart is not None:
            admission = self.prefilled_apart(admission, sized, resident, carried)
        held = self.sizes.admits_to(said, sized)
        self.over.admits.setdefault(sized, set()).add(held)
        return Call(self.sizes.admitting(sized, held), admission, sized)

    def compile(self, over: PoolPrograms, calls: Iterable[Call], *, movers: bool = False) -> None:
        """Compile `over`'s steps for `calls` before any runs, and what makes the keys of each one's rows on
        this process (`compile_row_keys`); and first, with `movers`, the programs that change its state
        between them (`_moving`). Each is lowered in turn and all compile at once, as many as the host's cores
        compile well (`options.compiled_together`), but a prefill mesh's own programs, which compile in turn:
        one after another, a server prepared for one prompt waited out every step's compile. Where one's
        compile writes a weight ahead of a read (`Settling`), the rest of its kind compile again at once,
        stating none. The movers compile apart from the steps, a few small programs, some alike over every
        pool (`entry_programs`): a step that runs one as a larger pool compiles behind it waits for those
        alone, and no step's failure is theirs. Where one of several is refused for the devices' memory each
        compiles in turn, which says which (`_compiled_in_turn`), as every step of a pool of processes does:
        one refused on a process alone is known to the rest before the next. What else compiles here does
        within an agreement too, so where one process fails every one raises."""
        calls, rows = [call for call in calls if call.size not in over.refused], set[int]()
        if movers:
            self.agreed("a server's movers", functools.partial(self._compile_movers, over), int)
        stated = self._lowered_together(over, calls)
        for call in calls:
            if call.size in over.refused:
                continue
            self._compiled_in_turn(over, call)
            if stated != tuple(kind.stated for kind in self._settling):
                stated = self._lowered_together(over, calls)
            if call.admission is not None:
                rows.add(call.admission.slots.shape[0] // self.groups * len(self.local))

        def keyed() -> int:
            for count in sorted(rows):
                with self.context(), jax.set_mesh(None):
                    compile_row_keys(count, self.prng, len(self.local), self._keyed_on)
            return len(rows)

        self.agreed("a server's row keys", keyed, int)

    def _lowered_together(self, over: PoolPrograms, calls: Sequence[Call]) -> tuple[bool, ...]:
        """Compile at once each step of `calls` not compiled yet, and whether each kind then states its weights
        settled (`Settling`). A pool's processes compile in turn; so does a server where one of several is
        refused for the devices' memory."""
        from dew.nn.kernels.templates.compiling import out_of_device_memory

        try:
            with compiled_together():
                for call in calls if len(calls) > 1 and not self.pooled else ():
                    step = over.taken(call.placement, call.admission)
                    if isinstance(step, Dispatched) and call.size not in over.refused:
                        step.lowered(*self._arguments(over, call))
        except jax.errors.JaxRuntimeError as refused:
            if not out_of_device_memory(refused.error_code_string, refused.payloads):
                raise
            _log.info("a server's steps compile one at a time: %s", str(refused))
        return tuple(kind.stated for kind in self._settling)

    def _compile_movers(self, over: PoolPrograms) -> int:
        """Compile the programs that change `over`'s state between its steps (`_moving`), all at once: how
        many."""
        moving = self._moving(over)
        with compiled_together():
            for program, arguments in moving.values():
                program(*arguments)
        for name, (program, arguments) in moving.items():
            over.movers[name] = compiled_for(program, *arguments)
        return len(moving)

    def _refused(self, over: PoolPrograms, size: AdmittedSize | None, compiling: Callable) -> bool:
        """Whether `compiling`, a program of `over`'s admitting step of `size`, is refused for the devices'
        memory: they have no room for that step then (`PoolPrograms.refused`), as for one compiled that does
        not fit, so a step takes fewer rows. Any other failure raises, as a decoding step's (`size` None)
        does, or one of a step whose `StepSizes.whole` program compiled."""
        from dew.nn.kernels.templates.compiling import out_of_device_memory

        try:
            compiling()
        except jax.errors.JaxRuntimeError as refused:
            if (size is None or self.sizes.whole in over.admits.get(size, ())
                    or not out_of_device_memory(refused.error_code_string, refused.payloads)):
                raise
            _log.info("a server admits no %s: %s", size, str(refused))
            over.refused[size] = self._refused_in[size] = max(self._spare(), self._refused_in.get(size, 0))
            return True
        return False

    def _compiled_in_turn(self, over: PoolPrograms, call: Call) -> None:
        """Compile what `call` runs over `over` (`_programs`), the processes of a pool agreeing after each
        program how it went, before any compiles the next: where one's devices refused a program of an
        admitting step, every process has the step refused and holds that program no more (row 19898: the
        others kept it, and compiled on alone), and where one's compile failed otherwise every process raises.
        A refusal by a process's peer alone waits for no room of its own (`refuses`)."""
        size = call.size
        for compiling, dropped in self._programs(over, call):
            refused, said = self.agreed(
                "a program of a step", functools.partial(self._refused, over, size, compiling), bool)
            if size is not None and any(said):
                over.refused.setdefault(size, 0)
                over.placed.pop(size, None)
                if not refused:
                    dropped()
                return

    def _programs(self, over: PoolPrograms, call: Call) -> Iterator[tuple[Callable, Callable]]:
        """What `call` runs over `over` in the order it runs them, each as what compiles it where it is not
        yet and what lets go of it compiled: of an admission whose pieces prefill on a mesh of their own, what
        lends that mesh the rows they go on from and the prefill; then the step."""
        size, admission = call.size, call.admission
        if size is not None and admission is not None and (apart := self.apart) is not None:
            if size.piece.continues:
                lent = over.lent
                assert lent is not None
                lending = functools.partial(lent.executable, *self._lending(size, admission), *over.state,
                                            admission.slots, admission.tables)
                yield lending, lambda: lent.forgotten(lending())
            prefill = self._prefill(size, admission)
            yield functools.partial(apart.prepared, *prefill), functools.partial(apart.dropped, *prefill)
        yield functools.partial(self.compiled, over, call), functools.partial(self._let_go, over, call)

    def compiled(self, over: PoolPrograms, call: Call) -> jax.stages.Compiled | None:
        """The executable `over`'s step of `call` runs, compiled where it is not yet; None for the step whose
        compile chose the state's layout."""
        placement, admission, size = call
        step = over.taken(placement, admission)
        if not isinstance(step, Dispatched):
            return None
        executable, _ = step.prepared(*self._arguments(over, call))
        held = self._held(placement)
        if held.rows < self.sizes.group:
            self._compile_moved(over)
        if size is not None:
            over.admits.setdefault(size, set()).add(held)
        elif not placement.counted:
            over.decodes.add(held)
        return executable

    def _forgone(self, size: AdmittedSize | None, held: Held) -> None:
        """Keep no program of the step that did not compile behind the others on some process, the decoding
        one or the admitting one of `size` that reads and runs `held`, and try it there no more."""
        self._uncompiled.add((size, held))
        self._dropped(self.over, size, held)

    def _dropped(self, over: PoolPrograms, size: AdmittedSize | None, held: Held) -> None:
        """Let go of the program of `over`'s decoding step, or its admitting one of `size`, that reads and
        runs `held`, where this process compiled it."""
        if held in (over.decodes if size is None else over.admits.get(size, ())):
            self._let_go(over, self._call(size, held))

    def _let_go(self, over: PoolPrograms, call: Call) -> None:
        """Hold no program of `over`'s step of `call`: its next call compiles it. In the server's context, as
        it compiled: what holds a program knows it by the states it was traced under too."""
        (over.decodes if call.size is None else over.admits.get(call.size, set())).discard(
            self._held(call.placement))
        step = over.taken(call.placement, call.admission)
        assert isinstance(step, Dispatched)
        with self.context():
            step.dropped(*self._arguments(over, call))

    def _held(self, placement: Placement) -> Held:
        """What the step at `placement` reads and runs."""
        return Held(*(own or every for own, every in zip(
            (placement.reach, placement.width, placement.rows), self.sizes.whole, strict=True)))

    def _mover_programs(self, formats: Formats) -> dict[str, OuterProgram]:
        """The programs that move row states between the cache in `formats` and their store
        (`state_programs`), the store's entries and the pool's pages to and from the host (`entry_programs`,
        `page_programs`) and a drawing row's grown pages into its table (`table_program`), by name: made by
        the placements alone, which every opening of the cache (`Server._open`) keeps."""
        movers: dict[str, OuterProgram] = {}
        if not isinstance(self.rows, PagedRows):
            return movers
        part = self.rows.pages[0]
        if self.states is not None:
            movers["restored"], movers["captured"] = state_programs(formats, self.states)
            if part.states is not None and part.states.offloads:
                movers["read_entries"], movers["written_entries"] = entry_programs(
                    self.states, self._admitted)
        if part.offloads:
            movers["read_pages"], movers["written_pages"] = page_programs(formats, self._admitted)
        movers["written_tables"] = table_program(formats, self._admitted, self.groups)
        return movers

    def _mover_calls(self, resident: Slots, carried: Slots) -> dict[str, tuple]:
        """What each of the programs that read or write the pool (`_mover_programs`) is called with, as
        shapes, over a state of `resident` and `carried`: each call pads its places to one size."""
        def places(*shape: int, placed: NamedSharding | None = None) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(shape, jnp.int32, sharding=placed)

        calls: dict[str, tuple] = {}
        if (states := self.states) is not None:
            restored = places(self.groups, self.slots // self.groups)
            calls["restored"] = (resident, carried, states, restored, restored)
            captured = places(self.groups, self.sizes.share)
            calls["captured"] = (states, resident, carried, captured, captured)
        assert isinstance(self.rows, PagedRows)

        def copied(name: str, store: tuple, place: Variables, most: int) -> None:
            moved = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(
                (self.groups, *leaf.shape), leaf.dtype, sharding=self._admitted),
                call_shapes(place, most, call_bytes()))
            at = places(*jax.tree.leaves(moved)[0].shape[:2])
            calls[f"read_{name}"], calls[f"written_{name}"] = (*store, at), (*store, at, moved)

        part = self.rows.pages[0]
        if part.offloads:
            copied("pages", (resident, carried), page_shapes(resident, carried, 1), self.rows.width)
        if states is not None and part.states is not None and part.states.offloads:
            copied("entries", (states,), entry_shapes(states, 1), self.rows.states)
        grown = places(self.slots * self.rows.needed(self.sizes.written), placed=self._admitted)
        calls["written_tables"] = (resident, carried, grown, grown, grown)
        return calls

    def _moving(self, over: PoolPrograms) -> dict[str, tuple[OuterProgram, tuple]]:
        """The programs that read or write `over`'s pool, each with the shapes it takes (`_mover_calls`), by
        name, the one that moves its rows down among them (`_moves`)."""
        made = self._mover_programs(over.formats)
        return {"moved": self._moves(over), **{
            name: (made[name], given) for name, given in self._mover_calls(*over.state).items()}}

    def _moves(self, over: PoolPrograms) -> tuple[OuterProgram, tuple]:
        """The program that moves rows down over `over`'s pool (`Server._compacted`), at most half of each
        group's, and the shapes it takes."""
        places = jax.ShapeDtypeStruct((self.groups, max(1, self.sizes.group // 2)), jnp.int32)
        return move_program(over.formats), (*over.state, places, places)

    def _compile_moved(self, over: PoolPrograms) -> None:
        """Compile `over`'s program that moves its rows down (`_moves`) once: with the first of its steps that
        runs fewer rows than all (`compiled`), as none moves before, or before the first move of a repeatable
        server's (`moved`)."""
        if "moved" not in over.movers:
            program, arguments = self._moves(over)
            over.movers["moved"] = compiled_for(program, *arguments)

    def moved(self, resident: Slots, carried: Slots, sources: np.ndarray, targets: np.ndarray
              ) -> tuple[Slots, Slots]:
        """The state with each group's rows at `sources` moved to `targets` (`Server._compacted`)."""
        self._compile_moved(self.over)
        return self.over.movers["moved"](resident, carried, sources, targets)

    def stopped(self, carried: Slots, slots: Sequence[int]) -> Slots:
        """The state's vectors `carried` with the rows at the device's `slots` drawing nothing more
        (`PoolPrograms.halted`)."""
        held = np.zeros(carried.active.shape, bool)
        held[list(slots)] = True
        # Every process made the same, which `jax.device_put` onto a pool's mesh would exchange to check.
        return self.over.halted(carried, jax.make_array_from_callback(
            held.shape, carried.active.sharding, lambda part: held[part]))

    def _compiled_over(self, part: int, calls: Iterable[Call], smaller: Mapping[int, PoolPrograms],
                       refused: Mapping[AdmittedSize, int]) -> PoolPrograms:
        """What the server runs over a pool of `part` pages a group, compiled for `calls`, its movers and the
        move onto it from each of the `smaller` sizes, by a group's pages, so a pool that grows to it compiles
        nothing; none of the steps `refused` over a smaller pool, which no device has room for over this one,
        each at the room it was refused in. It reads what the server's steps leave as it is and no array of
        its state or weights, so it runs beside them."""
        assert isinstance(self.over.model, Layered)
        model = self.over.model.with_kv_cache(dataclasses.replace(
            self.over.model.kv_cache, pages=laid(part) * self.groups))
        weights = self.over.weights
        over, _ = self.agreed("a pool's first step", functools.partial(
            self.made, model, self.shapes(model, weights), weights), lambda _: None)
        over.refused.update(refused)
        self.compile(over, calls, movers=True)
        for count, held in smaller.items():
            over.grown[count] = self._move_onto(over, held)
        return over

    def _move_onto(self, over: PoolPrograms, held: PoolPrograms) -> Callable:
        """The program that moves the state over `held`'s pool onto `over`'s larger one (`grown_program`),
        compiled: it takes the weights and the state."""
        move, _ = self.agreed("a pool's move", functools.partial(
            compiled_for, grown_program(over.formats), over.model, over.weights, self.pad_id, self.slots,
            self.sizes.capacity, self.rows.placement.plan, self.prng, self.types, self.groups,
            joined(*held.state)), lambda _: None)
        return move

    def prepare(self, sizes: Mapping[AdmittedSize, Iterable[Held]]) -> None:
        """Compile the decoding step at every reach and width a row takes and every count of rows
        (`StepSizes.counts`), and the admitting steps of `sizes` (`admitting_calls`), over every size the
        pool grows to, from the one a repeatable server's batches begin at, with the moves between them."""
        admitting = self.admitting_calls(sizes)
        with self.context():
            calls = [*(self.decoding_call(Held(slots, fed, rows)) for rows in self.sizes.counts()
                       for slots in self.sizes.buckets() for fed in self.sizes.widths()), *admitting]
            first = self.over if self._opened is None else self._opened[0]
            self.compile(first, calls, movers=isinstance(self.rows, PagedRows))
            if not isinstance(self.rows, PagedRows):
                return
            self.movers.update(self.over.movers)
            smaller = {self.rows.pages[0].count if self._opened is None else self.rows.opened: first}
            while (part := self.rows.wanted(1, held=max(smaller))) > max(smaller):
                if (over := self.ready.get(part)) is None:
                    refused = {size: room for held in smaller.values() for size, room in held.refused.items()}
                    over = self.ready[part] = self._compiled_over(part, calls, smaller, refused)
                else:
                    self.compile(over, calls)
                    for count in smaller.keys() - over.grown.keys():
                        over.grown[count] = self._move_onto(over, smaller[count])
                smaller[part] = over
            self.agreed_ready = bool(self.ready)

    def prefilled_apart(self, admission: Admission, size: AdmittedSize, resident: Slots, carried: Slots
                        ) -> Admission:
        """`admission` with its pieces' rows as their prefill on a mesh of its own leaves them, moved onto the
        decoding rows', those that go on lent what their slots of the state hold (`PoolPrograms.lent`)."""
        apart, lending = self.apart, self.over.lent
        assert apart is not None and lending is not None
        lent = None if not size.piece.continues else lending(
            *self._lending(size, admission), resident, carried, admission.slots, admission.tables)
        return dataclasses.replace(admission, prefilled=apart.prefilled(
            self.over.model, self.pad_id, self.sizes.admitting(size), size.piece, admission,
            self.progress, lent, onto=self.landing))

    def _prefill(self, size: AdmittedSize, admission: Admission) -> tuple:
        """What the prefill of `admission`, shapes of `size`, on a mesh of its own is compiled for
        (`PrefillMesh.prepared`)."""
        over = self.over
        assert over.lent is not None
        lent = None if not size.piece.continues else jax.eval_shape(
            functools.partial(over.lent.function, *self._lending(size, admission)), *over.state,
            admission.slots, admission.tables)
        return over.model, self.pad_id, self.sizes.admitting(size), size.piece, admission, self.progress, lent

    def _lending(self, size: AdmittedSize, admission: Admission) -> tuple[int, int | None, tuple | None]:
        """What `lent_rows` reads of the rows of an admission of `size` that go on, its static arguments."""
        assert self.apart is not None
        return self.apart.lending(self.over.model, self.over.weights, self.rows, size.piece.slots,
                                  admission.slots.shape[0])

    @property
    def landing(self) -> jax.sharding.Sharding:
        """Where an admission's rows lie on the decoding mesh, or the default device where there is none."""
        return self._keyed_on if self._admitted is None else self._admitted

    def terms(self, size: AdmittedSize) -> tuple[Terms, ...] | None:
        """What the programs that admit `size` place on each mesh they run on, as their compiles state it, the
        ones a step runs, compiled where they are not yet: the prefill's on a mesh of its own, where there is
        one, then the step's on the server's devices, each with what the mesh is sent for it, which lands
        after the room is read (the admission; the rows a prefill mesh is lent, and those it hands back).
        None where a compile refused one for the devices' memory. Read once a size of the pool."""
        over = self.over
        if size in over.placed or size in over.refused:
            return over.placed.get(size)
        terms: list[Terms] = []
        with self.context():
            call = self._call(size, self.sizes.whole)
            assert call.admission is not None
            if any(self._refused(over, size, compiling) for compiling, _ in self._programs(over, call)):
                return None
            if self.apart is not None:
                terms.append(placed_after(*self.apart.prepared(*self._prefill(size, call.admission))))
            terms.append(placed_after(self.compiled(over, call), placed_bytes(
                call.admission, jax.tree.map(lambda _: self.landing, call.admission))))
        over.placed[size] = tuple(terms)
        return over.placed[size]

    def fitting(self, candidates: Sequence[AdmittedSize], said: Sequence[Mapping] = (), *,
                waiting: Waiting | None = None, beside: bool = False
                ) -> tuple[AdmittedSize | None, Mapping[AdmittedSize, Sequence[Fit]], AdmittedSize | None]:
        """The most rows of `candidates`, one step's admission at each count it could take, the most first,
        that the devices have room for now, compiling those worth it (`next_size`), None where they have
        none for one row; and what is known of the sizes like them (`_fits`), nothing where some process's
        devices state no memory, which takes every row.

        Pieces `waiting` for the step wait on no compile while a compiled one, by what every process `said` of
        its steps, can take them (`stand_in`): that one runs, and the size worth compiling is given last, for
        `call_ahead` to compile behind the steps. Where none can, None runs `beside` rows that draw, the size
        given last too. Where no row draws, what compiles behind the steps and can take them is waited for,
        else one that takes every piece of their prompts compiles here (`Waiting.lasting`), as does a size
        that did not compile behind the steps, or whose rows run at their own counts of a loop's passes."""
        whole = self.sizes.whole
        self._asked_again(said)
        ready = {size for size in list(self.over.admits) if said and whole in held_by_all(
            held["admits"].get(repr(size), ()) for held in said)}
        while True:
            known = self._known(candidates)
            compiled = ready if known is None else known
            size = candidates[0] if known is None else next_size(candidates, known)
            if size is None or size in compiled:
                return size, known or {}, None
            if waiting is not None and not size.counted:
                room = ready if known is None else [
                    held for held, fits in known.items() if least_times(fits) >= 1]
                if (held := stand_in(size, waiting, room)) is not None:
                    return held, known or {}, size
                if beside and (size, whole) not in self._uncompiled:
                    return None, known or {}, size
                if (behind := None if self.behind is None else self.behind[0][0]) is not None and stand_in(
                        size, waiting, [behind]) is not None:
                    if self._taken_behind() is not None:
                        ready.add(behind)
                    continue
                if (lasting := waiting.lasting(size)) not in compiled:
                    size = lasting
            if known is None:
                return size, {}, None
            with self.context():
                self._compiled_in_turn(self.over, self._call(size, whole))

    def _spare(self) -> int:
        """The bytes this process's devices have to give now, the least of any (`least_spare`)."""
        lie = (*(() if self.apart is None else (self.apart.whole,)), self.landing)
        return least_spare([device for lies in lie for device in lies.addressable_devices])

    def refuses(self) -> dict[str, bool]:
        """The admitting steps a compile refused for these devices' memory (`PoolPrograms.refused`), by name:
        each whether they have no more to give now than the most they had as one was refused it, so what comes
        and goes with a step's own arrays asks for none again (`_asked_again`)."""
        refused = list(self.over.refused.items())
        spare = self._spare() if refused else 0
        return {repr(size): spare <= then for size, then in refused}

    def _asked_again(self, said: Sequence[Mapping]) -> None:
        """Forget each admitting step some process `said` it was refused, once every one that was has more to
        give than then, every process alike: a server that began beside a trainer's arrays admits as many
        rows as any once they are gone. What the others compiled of it goes too, so they compile a pool's
        program together (row 19433)."""
        named = {name for held in said for name in held["refuses"]}
        still = {name for held in said for name, kept in held["refuses"].items() if kept}
        for size in {*self.over.refused, *self.over.admits} if named - still else ():
            if repr(size) in named - still:
                self.over.refused.pop(size, None)
                self.over.placed.pop(size, None)
                for held in list(self.over.admits.get(size, ())):
                    self._dropped(self.over, size, held)

    def _known(self, candidates: Iterable[AdmittedSize]) -> dict[AdmittedSize, list[Fit]] | None:
        """What room the devices have now for the admissions compiled, or refused as they compiled, of the
        fields of one of `candidates` (`_fits`)."""
        alike, over = {(size.fields, size.counted) for size in candidates}, self.over
        # The thread that compiles behind the steps adds to both as they are read.
        compiled = (size for size, held in list(over.admits.items()) if self.sizes.whole in held)
        return self._fits({size for size in (*over.placed, *list(over.refused), *compiled)
                           if (size.fields, size.counted) in alike})

    def _fits(self, sizes: Collection[AdmittedSize]) -> dict[AdmittedSize, list[Fit]] | None:
        """What room the devices have now for each admission of `sizes` that every process has compiled, on
        each mesh it runs on (`terms`), agreed in one round: the allocators state it at each admission, as
        whatever else the devices hold comes and goes (a trainer's arrays beside a server released and loaded
        again: row 19435). None where some process's devices state no memory."""
        lie = (*(() if self.apart is None else (self.apart.whole,)), self.landing)
        meshes = [sorted(lies.addressable_devices, key=lambda device: device.id) for lies in lie]
        # No bound, in a number every process says: more times over than tokens fill the server's cache.
        ample = float(self.slots * self.sizes.capacity)

        def read() -> tuple[bool, dict[str, list[Fit]]]:
            # Asked before any program is: where no memory is stated, none is read or compiled to be judged.
            bounded = [stated([device_memory(device) for device in devices]) for devices in meshes]
            if not any(bounded):
                return False, {}
            return True, fits_now(meshes, bounded, {repr(size): self.terms(size) for size in sizes}, ample)

        every = self.agreed("the admissions' room", read, lambda held: [
            held[0], {name: [list(fit) for fit in fits] for name, fits in held[1].items()}])[1]
        if not all(bounded for bounded, _ in every):
            return None
        return agreed_fits(sizes, [fits for _, fits in every])

    def seconds(self, held: Held, variables: Variables, resident: Slots, carried: Slots
                ) -> tuple[float, Slots, Slots, checkify.Error]:
        """The seconds the decoding step that reads and runs `held` takes with every row drawing over a full
        cache, as many tokens as the step is wide (`filling_program`), whose state no request's row lies in:
        the median of a few runs past its first, which may compile it, of the slowest process, which each step
        waits for; the state it leaves, its rows still drawing; and the runs' device checks, whose failure
        leaves the seconds no step's."""
        call = self.decoding_call(held)
        filled = filling_program(
            self.over.formats, self.sizes.capacity - self.sizes.written, self.groups,
            self.rows.pages[0].count if isinstance(self.rows, PagedRows) else 0, held.tokens)

        def timed() -> tuple[float, Slots, Slots, checkify.Error]:
            state, rows, took, failed = resident, carried, [], None
            with self.context():
                for _ in range(6):
                    state, rows = jax.block_until_ready(filled(state, rows))
                    began = time.perf_counter()
                    error, (state, rows, _) = self.run(call, variables, state, rows)
                    jax.block_until_ready((state, rows))
                    took.append(time.perf_counter() - began)
                    error = jax.tree.map(held_here, error)
                    failed = error if failed is None or failed.get() is None else failed
            assert failed is not None
            return statistics.median(took[1:]), state, rows, failed

        (_, state, left, failed), said = self.agreed("a step's seconds", timed, lambda ran: ran[0])
        return max(said), state, left, failed

    def foreseen(self) -> int:
        """The size to compile behind the steps now, by a group's pages, 0 for none: where a waiting request
        lacks pages the size that holds it, and else the next one once a group's rows hold half its part, a
        size's own lead over the next, as each doubles the one before it."""
        rows = self.rows
        if (not isinstance(rows, PagedRows) or self.ahead is not None or self.ready or self.sizes.repeatable
                or rows.pages[0].count >= rows.most):
            return 0
        if rows.short:
            return rows.wanted(rows.short)
        return rows.wanted(1) if any(2 * pages.available < pages.count for pages in rows.pages) else 0

    def _foreseen_calls(self) -> list[Call]:
        """The calls the server has made, and the decoding steps its rows come to over a larger pool: at the
        reach their slots take now (`extent`), at the one past it, and at every slot."""
        reached, every = self.sizes.reached, self.sizes.capacity
        slots = reached(self.extent) or every
        further = every if slots == every else reached(slots + 1) or every
        return [*self.calls.values(), *(self.decoding_call(self.sizes.whole._replace(slots=reach))
                                         for reach in dict.fromkeys((every, slots, further)))]

    def _judged_alike(self) -> tuple[list[AdmittedSize], dict[AdmittedSize, int]]:
        """The admissions every process has judged over the pool it has (`terms`), in one order on each, and
        those each has refused there, with the room its own devices had: what a larger pool compiles, and does
        not. What compiles behind the steps comes to a process as it will, so no two hold the same of either
        at one step but as they agree."""
        over = self.over
        (judged, refused), said = self.agreed(
            "the admissions a larger pool compiles", lambda: (sorted(over.placed), dict(over.refused)),
            lambda own: [[repr(size) for size in sizes] for sizes in own])
        return ([size for size in judged if all(repr(size) in names for names, _ in said)], {
            size: room for size, room in refused.items() if all(repr(size) in names for _, names in said)})

    def compile_ahead(self, part: int, sizes: Sequence[AdmittedSize] = ()) -> None:
        """Compile what the server runs over a pool of `part` pages a group behind its steps, on a thread of
        its own (`compiled_behind`), for the calls it has made (`_foreseen_calls`) and the admitting steps
        its waiting requests come to (`sizes`, which that thread shapes too), so the pool grows to it with no
        step waiting. Every process starts it at one step, and its agreements are a stream of their own."""
        assert isinstance(self.rows, PagedRows)
        calls, smaller = self._foreseen_calls(), {self.rows.pages[0].count: self.over}
        judged, refused = self._judged_alike()

        def compiling() -> PoolPrograms:
            waiting = self.admitting_calls(dict.fromkeys((*sizes, *judged), ()))
            return self._compiled_over(part, [*calls, *waiting], smaller, refused)

        _, compiled = compiled_behind(self.context, compiling, name="serving-pool-ahead",
                                      stream=self._stream)
        compiled.add_done_callback(lambda ended: (failed := ended.exception()) is None or _log.warning(
            "a server's pool of %d pages a group did not compile behind its steps; its rows draw on in the "
            "pool it has\n%s", part, traceback_text(failed)))
        self.ahead = part, compiled

    def call_ahead(self, said: Sequence[Mapping], admitted: AdmittedSize | None,
                   waiting: AdmittedSize | None = None) -> None:
        """Compile behind the steps, on a thread of its own (`compiled_behind`), the admitting step of the
        prompts `waiting` for it in their slots (`fitting`, None for none); else the decoding step the
        rows need where some process lacks it (`StepSizes.needed`), or once a row holds past half of that
        one's slots, the one of the next reach; else the admitting step just run (`admitted`, None for none),
        where it read or ran more than its rows take. Every process starts it at one step, its agreements a
        stream of their own; one that did not compile is not tried again, its rows read by the steps that hold
        more."""
        if self.sizes.repeatable or any(held["calls_behind"] or held["counted"] for held in said):
            return
        if self.behind is not None:
            self._taken_behind()
        # The rows as they are once moved down, which waits for the step that runs so few.
        said = [{**held, "rows": held["packed"]} for held in said]
        needed, slots = self.sizes.needed(said), self.sizes.needed(said).slots
        further = self.sizes.reached(slots + 1) if 2 * max(held["reach"] for held in said) > slots else slots
        ready = held_by_all(held["decodes"] for held in said) | {self.sizes.whole}
        wanted: list[tuple[AdmittedSize | None, Held]] = [] if waiting is None else [
            (waiting, self.sizes.whole)]
        wanted += [(None, held) for held in (needed, needed._replace(slots=further or self.sizes.capacity))
                   if held not in ready]
        if admitted is not None and self.sizes.admits_to(said, admitted) != self.sizes.needed(said, admitted):
            wanted.append((admitted, self.sizes.needed(said, admitted)))
        chosen = next((step for step in wanted
                       if step not in self._uncompiled and step[0] not in self.over.refused), None)
        if chosen is None:
            return
        over, (size, held) = self.over, chosen

        def compiling() -> None:
            self.compile(over, [self._call(size, held)])

        _, compiled = compiled_behind(self.context, compiling, name="serving-call-ahead",
                                      stream=None if self._stream is None else f"{self._stream}/call")
        compiled.add_done_callback(lambda ended: (failed := ended.exception()) is None or _log.warning(
            "a server's step %s did not compile behind its steps, which read and run more\n%s", chosen,
            traceback_text(failed)))
        self.behind = chosen, compiled

    def judged(self, sizes: Iterable[AdmittedSize]) -> None:
        """Where every process's devices state their memory, compile at once those of `sizes` the rest are
        judged by (`next_size`): one row of each piece, and two."""
        if self._fits(()) is not None:
            with self.context():
                self.compile(self.over, self.admitting_calls({size: () for size in sizes if size.rows <= 2}))

    def _taken_behind(self) -> tuple[AdmittedSize | None, Held] | None:
        """The step that compiles behind the others (`call_ahead`), once it has, every process alike, for the
        steps to run; None where it did not compile, which is tried no more (`_forgone`)."""
        assert self.behind is not None
        (chosen, compiled), self.behind = self.behind, None
        if compiled.exception() is None:
            return chosen
        self._forgone(*chosen)
        return None

    def drained(self) -> None:
        """Wait for what compiles behind the steps (`call_ahead`, `compile_ahead`) and take it, every
        process alike, before the stepping thread compiles for calls to come (`prepare`): each process then
        holds the same programs, so none waits on a compile of a peer that already holds its own (row 19433:
        one read its program behind the steps where another began a pool-wide compile of it)."""
        if self.behind is not None:
            self._taken_behind()
        if self.ahead is not None:
            (part, larger), self.ahead = self.ahead, None
            if larger.exception() is None:
                self.ready[part] = larger.result()

    def _taken_over(self, part: int, sizes: Sequence[AdmittedSize]) -> PoolPrograms:
        """The programs over a pool of `part` pages a group: those compiled before it grew (`prepare`,
        `compile_ahead`, waited for where they still compile), else compiled here, for the same calls."""
        if part in self.ready:
            return self.ready[part]
        if self.ahead is not None:
            (size, compiled), self.ahead = self.ahead, None
            # Waited for whatever its size: one that failed raises where it is the one asked for alone.
            compiled.exception()
            if size == part:
                return compiled.result()
        assert isinstance(self.rows, PagedRows)
        judged, refused = self._judged_alike()
        # A repeatable server's steps compile as they come to it.
        calls = [] if self.sizes.repeatable else [*self._foreseen_calls(), *self.admitting_calls(
            dict.fromkeys((*sizes, *judged), ()))]
        return self._compiled_over(part, calls, {self.rows.pages[0].count: self.over}, refused)

    def grown(self, part: int, sizes: Sequence[AdmittedSize]) -> tuple[int, Callable]:
        """Take over the programs over a pool of `part` pages a group or of the least size past it compiled
        already, every process together: that size, and the program that takes the weights and the state
        over the pool held and moves it onto the larger (`grown_program`). The old pool's go with it. A
        repeatable server's pool grows to `part` itself, whatever has compiled, and keeps every size's
        programs for the batches after (`restarted`)."""
        assert isinstance(self.rows, PagedRows)
        held, ahead = self.rows.pages[0].count, () if self.ahead is None else (self.ahead[0],)
        if not self.sizes.repeatable:
            part = min((size for size in (*self.ready, *ahead) if size >= part), default=part)
        # One process that cannot compile them stops each here, none moving its state alone.
        over, _ = self.agreed("a larger pool's programs", lambda: self._taken_over(part, sizes),
                              lambda _: None)
        if held not in over.grown:
            over.grown[held] = self._move_onto(over, self.over)
        self.over = over
        self.movers.update(over.movers)
        self.ready = {**self.ready, part: over} if self.sizes.repeatable else {
            size: larger for size, larger in self.ready.items() if size > part}
        self.agreed_ready = bool(self.ready)
        return part, over.grown[held]

    def restarted(self) -> None:
        """Take back the programs over the pool a repeatable server opened with (`Server._anew`)."""
        assert self._opened is not None, "a server whose steps are no batch's own keeps the pool it grew to"
        self.over, movers = self._opened
        self.movers = {**movers, **self.over.movers}

    @property
    def compiles_behind(self) -> bool:
        """Whether a step still compiles behind the others (`call_ahead`)."""
        return self.behind is not None and not self.behind[1].done()

    @property
    def grows(self) -> bool:
        """Whether the pool may grow with no step waiting on a compile: a larger one's programs ready here, or
        over several processes, which take each step's choices together, on every one as the last step
        agreed; always where the server's steps are repeatable, which wait."""
        return self.sizes.repeatable or (self.agreed_ready if self.pooled else self.larger_ready())

    def larger_ready(self) -> bool:
        """Whether this process holds a larger pool's programs compiled: none where the compile behind its
        steps failed, whose failure a row that cannot draw on without them raises (`_taken_over`)."""
        if self.ready:
            return True
        compiled = None if self.ahead is None else self.ahead[1]
        return compiled is not None and compiled.done() and compiled.exception() is None
