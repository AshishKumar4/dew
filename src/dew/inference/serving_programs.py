"""The programs a server runs over its cache (`dew.inference.serving.Server`): its steps, each compiled once
at a size (`dew.inference.serving_sizes.StepSizes`); what each takes of the devices, which says what a step
has room to admit; and the compiles made behind the steps, so a row that reaches further or drafts deeper
waits on none.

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
from dew._coordination import agreed_values, spanned, within
from dew._devices import device_memory, host_memory_bytes
from dew._pool import host_resources, share_among, sharing_key
from dew._records import JSON
from dew.batch import Variables
from dew.distributed.placement import placed_bytes
from dew.inference.engine import compiled_behind, stream_behind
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
    Piece,
    Placement,
    PoolPrograms,
    Shortage,
    Slots,
    admitted_types,
    compiled_for,
    decode_programs,
    entry_programs,
    entry_shapes,
    filling_program,
    halt_program,
    history_program,
    lending_program,
    move_program,
    opened,
    page_programs,
    page_shapes,
    resident_formats,
    state_programs,
    state_shapes,
    state_shardings,
    state_store,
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
    Lacking,
    Terms,
    Waiting,
    agreed_fits,
    fits_now,
    least_spare,
    least_times,
    next_size,
    pages_held,
    placed_after,
    stand_in,
    steps_room,
)
from dew.inference.serving_rows import (
    PagedRows,
    RowField,
    admission_of,
    block_width,
    row_fields,
    shared_fields,
)
from dew.inference.serving_sizes import Padding, Step, StepSizes
from dew.mesh import batch_axes
from dew.nn.kernels import generation
from dew.nn.kernels.options import Fetched, OuterProgram, compiled_together, compiler_options, shapes_of
from dew.nn.kv_cache import pooled_in
from dew.nn.numerics import Numerics
from dew.nn.precision import at_least_fp32
from dew.nn.progress import Progress
from dew.nn.protocols import Layered, Looped
from dew.nn.sharding import FORWARD, placing, whole
from dew.sampling import decoding
from dew.sampling.decoding import Finishing, LogitsTransform
from dew.sampling.guided import Grammar
from dew.sampling.text import rebuild_position
from dew.telemetry.compiles import making
from dew.telemetry.records import traceback_text
from dew.telemetry.room import stated

_log = logging.getLogger(__name__)


class Programs:
    """One server's programs: those that step its rows over its cache (`over`) and those that move its
    pages, tables and states (`movers`)."""

    def __init__(self, model: nn.Module, variables: Variables, sizes: StepSizes, *, slots: int, pad_id: int,
                 head: int, transforms: tuple[LogitsTransform, ...], stopping: Finishing,
                 grammar: Grammar | None, progress: Progress, precision: Numerics | None, mesh: Mesh | None,
                 apart: PrefillMesh | None, context: tuple[int, int, np.dtype] | None,
                 tables: Callable[[Variables], Variables] | None = None) -> None:
        self.sizes, self.rows = sizes, sizes.rows
        self._derive = tables
        """What the served model derives of its weights alone for its steps (`serving.derived_tables`), None
        where they read none."""
        self.tables: Variables = {}
        """The tables it derived of the weights served now (`fitted`, `derived`), handed every call beside
        them (`Server._handed`)."""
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
        self.processes = spanned(mesh)
        """The processes whose work the server is (`within`)."""
        self.pooled = len(self.processes) > 1
        """Whether the server's mesh spans several processes, which step it together."""
        self.apart = apart
        """Where the prompts prefill, where that is a mesh of their own (`Server.from_task`)."""
        # Nothing of the server's own: dropping a server frees its cache and weights at once.
        self._fields: Callable[..., dict[str, RowField]] = functools.partial(
            row_fields, key=key_data(self.prng), slots=slots // self.groups, pages=self.rows.width,
            capacity=sizes.capacity, opening=sizes.opening, context=context,
            passes=model.loop.steps if isinstance(model, Looped) and model.loop is not None else 0)
        """`row_fields` of the server's rows, `context` a cross-attention decoder's length, width and dtype
        (`carries`)."""
        self.reads_history = True
        """Whether the policy reads the tokens its rows hold in a step of any count of rows the server runs
        (`decoding.reads_history`), as taken until `open` finds it does not."""
        self.over: PoolPrograms
        """The programs that step the rows over the server's cache (`open`)."""
        self.bindings: Bindings = {}
        """The steps bound to the weights served now, which a server drops as it gives those up."""
        self.movers: dict[str, Callable] = {}
        """The programs that move the pool's pages and tables and its rows' states, by name."""
        self.behind: tuple[Step, Future[float | None]] | None = None
        """The step compiling behind the others and what it settles, the seconds it takes to make, None where
        it waits to pay for them (`call_ahead`)."""
        self._uncompiled: set[Step] = set()
        """The steps that did not compile behind the others."""
        self._unkept: set[Step] = set()
        """The steps looked for behind the others that no earlier process kept."""
        self.narrowest = 1 if sizes.repeatable else sizes.group
        """The fewest rows of a group that a decoding step every process has compiled runs, as the last step
        agreed: rows move down for one that is there (`Server._compacted`)."""
        self.padding = Padding()
        """Which smaller steps have paid for their compile (`call_ahead`)."""
        self._stream = stream_behind("serving-call-ahead", self.processes)
        """The stream its compiles behind the steps agree in, over several processes (`call_ahead`)."""
        self.calls: dict[tuple[Placement, AdmittedSize | None], Call] = {}
        """Each kind of call the steps have made, its admission as shapes."""
        self.workspace: int | None = None
        """The bytes its devices hold for its steps' temporaries beside its weights and state, the least of
        every process's (`fitted`, `steps_room`), which every step traces under (`context`,
        `dew._cache.WORKSPACE`); None before `fitted` sizes it, while its states' types alone are traced."""
        with self.context():
            blank = self.blank(AdmittedSize(sizes.share, Piece(1)))
            self.types = admitted_types(model, variables, pad_id, blank, self.rows.placement, progress)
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
        processes the mesh spans (`within`)."""
        with (self._made_under(), contextlib.nullcontext() if self.mesh is None else jax.set_mesh(self.mesh),
              within(self.processes), whole(),
              placing(None if self.mesh is None else FORWARD),
              contextlib.nullcontext() if self.precision is None
              else generation.run_precision(self.precision),
              jax.default_prng_impl(self.prng), _cache.WORKSPACE(self.workspace)):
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
        with within(self.processes):
            if not self.pooled:
                held = operation()
                return held, [said(held)]
            return agreed_values(phase, operation, said)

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

    @functools.cached_property
    def _unkeyed(self) -> jax.Array:
        """The key data a row whose request came with a seed names (`row_keys`), one array for all of them: a
        blank sent for each row was a transfer a lane of every admission. Placed as the first admission is
        keyed, so programs over devices that compile alone, which hold no array, are made as any."""
        blank = key_data(self.prng)
        return jax.device_put(np.zeros(blank.shape, blank.dtype), self._keyed_on)

    def row_keys(self, keys: Mapping[int, jax.Array], seeds: np.ndarray, *rows: np.ndarray) -> jax.Array:
        """The keys of an admission's rows on this process (`row_keys`), placed as the admission is: made in
        the server's own context but for its mesh, as each process makes its own rows', and as they are
        compiled ahead (`compile`). `keys` holds those that came as keys, by their rows, wherever their
        requests put them: each goes to one device first, beside the blank a row of the `seeds` names there
        (`_unkeyed`), so every mix of them is one program's, and each group's from there to its devices by a
        copy alone, never through the host, so a key still being computed holds no call back."""
        with self.context(), jax.set_mesh(None):
            given = jax.device_put(dict(keys), self._keyed_on)
            made = row_keys(tuple(given.get(row, self._unkeyed) for row in range(len(seeds))), seeds, *rows,
                            self.prng, len(self.local))
        if self._admitted is None:
            return made[0]
        each, *shape = made[0].shape
        whole = (each * self.groups, *shape)
        groups = {device: 0 if index is None else (index[0].start or 0) // each
                  for device, index in self._admitted.addressable_devices_indices_map(whole).items()}
        return jax.make_array_from_single_device_arrays(whole, self._admitted, [
            jax.device_put(made[self.local.index(group)], device) for device, group in groups.items()])

    def carries(self, size: AdmittedSize) -> dict[str, RowField]:
        """Fields of the rows given to an admitting step of this size (`row_fields`)."""
        return self._fields(size.piece.width, size.fields, laned=size.laned, told=self.reads_history)

    def blank(self, size: AdmittedSize) -> Admission:
        """Shapes of this admission, placed as a step's. No array is made."""
        def made() -> Admission:
            return admission_of({name: jnp.zeros((size.rows * self.groups, *held.shape), held.dtype)
                                 for name, held in self.carries(size).items()}, size.fields)

        def shaped(leaf: jax.ShapeDtypeStruct, placed: jax.sharding.Sharding | None) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=placed)

        admission = jax.tree.map(lambda leaf: shaped(leaf, self._admitted), jax.eval_shape(made))
        # Off a mesh the host's arrays lie on no device of their own; the keys do (`row_keys`).
        return admission if self._admitted is not None else dataclasses.replace(
            admission, keys=shaped(admission.keys, self._keyed_on))

    def _seating(self, call: Call) -> Admission | None:
        """The admission `call` takes as its step does. One to compile states no rows its pieces' prefill on a
        mesh of its own leaves (`blank`): they are that program's to state (`PrefillMesh.left`), compiled
        before the step or beside it, so a model is traced once for its prefill."""
        admission = call.admission
        if admission is None or self.apart is None or admission.prefilled is not None:
            return admission
        assert call.size is not None
        with self.context():
            return dataclasses.replace(admission, prefilled=self.apart.left(
                *self._prefill(call.size, admission), onto=self.landing))

    def admitting_calls(self, sizes: Mapping[AdmittedSize, Iterable[Held]]) -> list[Call]:
        """The admitting steps of `sizes`: of each the `StepSizes.whole` one, then those that read and run
        what `sizes` gives it."""
        shapes = {size: self.blank(size) for size in sizes}
        whole = self.sizes.whole
        return [Call(self.sizes.admitting(size, held), shapes[size], size)
                for size, fewer in sizes.items() for held in (whole, *sorted({*fewer} - {whole}))]

    def _call(self, size: AdmittedSize | None, held: Held) -> Call:
        """The admitting step of `size`, or the decoding one where None, that reads and runs `held`."""
        return (self.decoding_call(held) if size is None else
                Call(self.sizes.admitting(size, held), self.blank(size), size))

    def decoding_call(self, held: Held) -> Call:
        """The decoding step that reads and runs `held` (`StepSizes.read_to`), as a call."""
        return Call(self.sizes.decoding(held), None)

    def shapes(self, model: nn.Module, weights: Variables) -> Slots:
        """The shapes of the server's state over `model`'s cache and `weights` (`opened`)."""
        return jax.eval_shape(functools.partial(
            opened, model, pad_id=self.pad_id, slots=self.slots, capacity=self.sizes.capacity,
            plan=self.rows.placement.plan, impl=self.prng, types=self.types), weights)

    def derived(self, weights: Variables) -> Variables:
        """The tables the served model derives of `weights` for its steps (`tables`), made and held before
        they are returned, so a failure to make them is this call's; none where they read none."""
        if self._derive is None:
            return {}
        with self.context():
            return jax.block_until_ready(self._derive(weights))

    def fitted(self, model: nn.Module, weights: Variables) -> tuple[nn.Module, Slots]:
        """`model`, and the shapes of the state over its cache (`shapes`), which its rows take
        (`PagedRows.check`), over the pool the server keeps: every page its rows could come to, or what every
        process's devices have room for as the server opens, `weights` on them (`pages_held`), the rows'
        ledgers held to it (`PagedRows.held_to`); as it is where the caller named the pool's pages. A pool
        sized by its rows alone asked for 77 GB beside an 8B decoder's weights on an 80 GB GPU, at 256 rows
        of 2,048 slots (row 20303). Its steps' room (`workspace`) is what its devices hold as stated less
        `weights`, their tables and all the state at the pool's pages (`steps_room`), the least of every
        process's; a mesh its prompts prefill on (`PrefillMesh.workspace`), what that mesh's devices hold less
        what of all those and its copy of the weights lies on them."""
        # The tables the steps read held first, within one agreement (a process that fails to make them
        # stops every process there), so the room the pool is sized by is what they leave; no round where
        # they read none.
        if self._derive is not None:
            self.tables = self.agreed("served tables", lambda: self.derived(weights), lambda _: None)[0]
        rows, shapes = self.rows, self.shapes(model, weights)
        rows.check(shapes.decoder)
        offloaded = isinstance(model, Layered) and model.kv_cache.offloaded

        def placed_of(shapes: Slots) -> Slots:
            return jax.tree.map(lambda leaf, lie: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=lie),
                                shapes, state_shardings(self.mesh, shapes, offloaded=offloaded))

        placed = placed_of(shapes)
        devices = list(self.landing.addressable_devices)
        # What each process may take of its host, among the server's others there, and what it may hold of it
        # as stated, which sizes the steps' workspace alike at every start.
        share = share_among(*self.agreed("a server's hosts", sharing_key, dict))
        host, capacity = host_resources(share=share)[1], host_memory_bytes() // share.processes
        # The states its rows' prefixes leave are kept beside the rows' own (row 20331).
        kept = (state_store(placed.decoder, rows.states * self.groups)
                if isinstance(rows, PagedRows) and rows.stateful else None)
        if isinstance(rows, PagedRows) and not rows.named and isinstance(model, Layered):
            pooled = pooled_in(placed.decoder.cache)
            pool = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(placed.decoder.cache)
                    if pooled(path)]
            _, said = self.agreed("a server's pool", lambda: pages_held(
                devices, rows.count, host=host, pool=pool, state=(placed, kept)), int)
            if (count := min(said)) != rows.count:
                _log.info("a server's pool holds %d pages a group of rows, what its devices have room for, "
                          "of the %d its rows could come to", count, rows.count)
                rows.held_to(count)
                pages = laid(count) * self.groups
                model = model.with_kv_cache(dataclasses.replace(model.kv_cache, pages=pages))
                shapes = self.shapes(model, weights)
                placed = placed_of(shapes)
        # Its steps' room, and a prefill mesh's: what each device holds less all the server keeps on it, its
        # weights, their tables, its state with the pool at the pages every process holds among it and a
        # prefill mesh's copy of the weights, however its meshes share devices.
        apart = self.apart
        resident = (weights, self.tables, placed, kept, None if apart is None else apart.variables)
        _, said = self.agreed("a server's steps' room", lambda: steps_room(
            devices, capacity=capacity, state=resident), int)
        self.workspace = min(said)
        if apart is not None:
            _, said = self.agreed("a server's prefill room", lambda: steps_room(
                list(apart.whole.addressable_devices), capacity=capacity, state=resident), int)
            apart.workspace = min(said)
        return model, shapes

    def made(self, model: nn.Module, shapes: Slots, weights: Variables) -> PoolPrograms:
        """The programs the server's steps run over a state of `shapes`, `model`'s, and `weights`, arrays or
        their shapes: its layout-choosing decode step compiled (`resident_formats`) and the small program that
        stops its rows, every other at its first call or before it (`compile`)."""
        lies = state_shardings(self.mesh, shapes,
                               offloaded=isinstance(model, Layered) and model.kv_cache.offloaded)
        formats, chosen, compile_s = resident_formats(
            model, weights, self.pad_id, self.rows.placement, self.sizes.decode_steps, shapes,
            lies, self._admitted, self.transforms,
            self.stopping, self.grammar, self.progress, self.head, pooled=self.pooled,
            bindings=self.bindings)
        step, admitting = (Dispatched(program, agreed=self.pooled and generation.triton_runs(),
                                      bindings=self.bindings)
                           for program in decode_programs(formats, self._admitted, compiler_options()))
        # The compile that chose the layout is the decoding step: compiling it again at the
        # formats would repeat the server's largest compile (`resident_formats`).
        state = state_shapes(shapes, formats)
        return PoolPrograms(model, shapes_of(weights), formats, state, self.rows.placement, chosen,
                            compile_s, step, admitting,
                            {}, set(), {}, {}, {}, {},
                            None if self.apart is None else lending_program(formats),
                            compiled_for(halt_program(formats), state[1], state[1].active))

    def open(self, model: nn.Module, shapes: Slots, variables: Variables) -> None:
        """Make the programs over the server's cache, whose state is of `shapes`, each weight read as a
        checkpoint stores it: laid with its depth contiguous for Rime's decode GEMV, a dense decoder's 16-row
        step took 3.71 ms on an H100 against 2.40 to 2.55 so stored."""
        self.scored = np.dtype(at_least_fp32(shapes.decoder.logits.dtype))
        """The dtype a draw's raw likelihood is computed at (`sampling.strategies.draw`)."""
        self.reads_history = decoding.reads_history(
            self.transforms, self.stopping, rows=[run * self.groups for run in self.sizes.runs],
            width=shapes.tokens.shape[-1], vocab=shapes.decoder.logits.shape[-1])
        self.over, said = self.agreed(
            "a server's first step", functools.partial(self.made, model, shapes, variables),
            lambda over: over.compile_s)
        self.padding.compile_s = max(said)

    def open_movers(self, states: Variables | None) -> None:
        """Make the programs that move the pool's pages and tables and its rows' states, the last to and from
        a store of `states`' shapes, None where rows keep none; each runs by its executable, as a step."""
        self.states = states
        self.movers = {name: Fetched(program)
                       for name, program in self._mover_programs(self.over.formats).items()}

    def _arguments(self, call: Call, held: tuple[Variables, Slots, Slots] | None = None, *,
                   timed: int | None = None) -> tuple:
        """What the step of `call` takes: the weights and the state as `held`, or as shapes."""
        weights, *state = held or (self.over.weights, *self.over.state)
        steps = self.sizes.iterations(call.size) if timed is None else timed
        stopping = self.stopping if timed is None else Finishing.of(())
        return (self.over.model, weights, self.pad_id, call.placement, steps, *state, self._seating(call),
                self.transforms, stopping, self.grammar, self.progress, self.head)

    def run(self, call: Call, variables: Variables, resident: Slots, carried: Slots, *,
            timed: int | None = None) -> tuple:
        """Run `call`'s step over the weights and the state, its kind remembered (`calls`)."""
        placement, admission, size = call
        if (placement, size) not in self.calls:
            self.calls[placement, size] = call._replace(admission=shapes_of(admission))
        # The layout-choosing executable was compiled for the requests' own criteria.
        step = self.over.taken(placement, admission) if timed is None else self.over.decoding
        return step(*self._arguments(call, (variables, resident, carried), timed=timed))

    def next_call(self, said: Sequence[Mapping], sized: AdmittedSize, admission: Admission | None,
                  resident: Slots, carried: Slots) -> Call:
        """The step's call, by what every process `said`: its placement, and the admission of `sized` it
        takes, its prompts prefilled where a mesh of their own does (`prefilled_apart`), None for a decoding
        step. Each row runs at its own count of a looped model's passes while a seated row on any process
        gives one, the programs of every count (`Dense.counted`); each step reads
        and feeds the rows as many slots and tokens as they take (`StepSizes.needed`), where it is
        compiled."""
        if admission is None:
            held = self.sizes.read_to(said, counted=sized.counted)
            return self.decoding_call(held)
        if self.apart is not None:
            admission = self.prefilled_apart(admission, sized, resident, carried)
        held = self.sizes.admits_to(said, sized)
        self.over.admits.setdefault(sized, set()).add(held)
        return Call(self.sizes.admitting(sized, held), admission, sized)

    def compile(self, calls: Iterable[Call], *, movers: bool = False) -> float:
        """Compile the steps of `calls` before any runs, and what makes the keys of each one's rows on
        this process (`compile_row_keys`), in how many seconds on the slowest process, or in those that kept
        what is only read here (`telemetry.compiles.making`); and first, with `movers`, the programs that
        change its state between them (`_moving`). Each is lowered in turn and all compile at once, as many
        as the host's cores compile well (`options.compiled_together`), a prefill mesh's own programs among
        them: one after another, a server prepared for one prompt waited out every step's compile.
        The movers, a few small programs, compile apart from the steps, whose failures
        are none of theirs. Where one of several is refused for the devices' memory each compiles in turn,
        which says which (`_compiled_in_turn`), as every step of a pool of processes does: one refused on a
        process alone is known to the rest before the next. What else compiles here does within an agreement
        too, so where one process fails every one raises."""
        with making() as steps_made:
            calls, rows = [call for call in calls if call.size not in self.over.refused], set[int]()
            if movers:
                self.agreed("a server's movers", self._compile_movers, int)
            self._lowered_together(calls)
            for call in calls:
                if call.size in self.over.refused:
                    continue
                self._compiled_in_turn(call)
                if call.admission is not None:
                    rows.add(call.admission.slots.shape[0] // self.groups * len(self.local))

            def keyed() -> float:
                for count in sorted(rows):
                    with self.context(), jax.set_mesh(None):
                        compile_row_keys(count, self.prng, len(self.local), self._keyed_on)
                return steps_made.seconds

            return max(self.agreed("a server's row keys", keyed, float)[1])

    def _lowered_together(self, calls: Sequence[Call]) -> None:
        """Compile at once each step of `calls` not compiled yet, beside the prefills on a mesh of their own
        of those that admit. A pool's processes compile in turn. So does a server where one of several
        is refused for the devices' memory."""
        from dew.nn.kernels.compiling import OutOfDeviceMemory

        try:
            with compiled_together():
                several = len(calls) > 1 or self.apart is not None
                for call in calls if several and not self.pooled else ():
                    step = self.over.taken(call.placement, call.admission)
                    if (isinstance(step, Dispatched) and call.size not in self.over.refused
                            and repr(call.size) not in self.over.asked):
                        step.lowered(*self._arguments(call))
        except OutOfDeviceMemory as refused:
            _log.info("a server's steps compile one at a time: %s", str(refused))

    def _compile_movers(self) -> int:
        """Compile the programs that change the state between the steps (`_moving`), all at once: how many."""
        moving = self._moving()
        with compiled_together():
            for program, arguments in moving.values():
                program(*arguments)
        for name, (program, arguments) in moving.items():
            self.over.movers[name] = compiled_for(program, *arguments)
        return len(moving)

    def _refused(self, size: AdmittedSize | None, compiling: Callable, *, apart: bool
                 ) -> Shortage:
        """What this process's devices had to give as `compiling`, a program of the admitting step of
        `size`, `apart` on the mesh its prompts prefill on, began, where they refuse it for their memory: they
        have no room for that step then (`PoolPrograms.refused`), as for one compiled that does not fit, so a
        step takes fewer rows. No room stated where it compiles (`Shortage.room`). Any other failure raises,
        as a decoding step's (`size` None) does, or one of a step whose `StepSizes.whole` program compiled."""
        from dew.nn.kernels.compiling import OutOfDeviceMemory

        if size is None:
            compiling()
            return Shortage(apart)
        room = self._spare(apart=apart)
        try:
            compiling()
        except OutOfDeviceMemory as refused:
            if self.sizes.whole in self.over.admits.get(size, ()):
                raise
            _log.info("a server admits no %s: %s", size, str(refused))
            return Shortage(apart, room)
        return Shortage(apart)

    def _compiled_in_turn(self, call: Call) -> None:
        """Compile what `call` runs (`_programs`), the processes of a pool agreeing after each program how it
        went, before any compiles the next: where one's devices refused a program of an
        admitting step, every process has the step refused and holds that program no more (row 19898: the
        others kept it, and compiled on alone), and where one's compile failed otherwise every process raises.
        Of a step asked for again (`PoolPrograms.asked`) they agree first that the room it was asked for in
        is there on each still, where it is not leaving it refused with no compile: a compile takes votes of
        its own, which one that skipped it cast none of while the rest waited there (row 20020)."""
        size = call.size
        then = None if size is None else self.over.asked.pop(repr(size), None)
        if size is not None and then is not None:
            _, gone = self.agreed("a refused step's room", functools.partial(self._spare, apart=then.apart),
                                  then.lasts)
            if any(gone):
                self.over.refused[size] = then
                return
        for compiling, dropped, apart in self._programs(call):
            here, said = self.agreed("a program of a step", functools.partial(
                self._refused, size, compiling, apart=apart), lambda here: here.room is not None)
            if size is not None and any(said):
                if here.room is None:
                    dropped()
                elif then is not None and then.apart == apart and then.room is not None:
                    here = here._replace(room=max(then.room, here.room))
                self.over.refused[size] = here
                self.over.placed.pop(size, None)
                return

    def _programs(self, call: Call) -> Iterator[tuple[Callable, Callable, bool]]:
        """What `call` runs in the order it runs them, each as what compiles it where it is not
        yet, what lets go of it compiled, and whether it runs on a prefill mesh: of an admission whose pieces
        prefill on one of their own, what lends that mesh the rows they go on from and the prefill; then the
        step."""
        size, admission = call.size, call.admission
        if size is not None and admission is not None and (apart := self.apart) is not None:
            if size.piece.continues:
                lent = self.over.lent
                assert lent is not None
                lending = functools.partial(lent.executable, *self._lending(size, admission),
                                            *self.over.state, admission.slots, admission.tables)
                yield lending, lambda: lent.forgotten(lending()), False
            prefill = self._prefill(size, admission)
            yield (functools.partial(apart.prepared, *prefill),
                   functools.partial(apart.dropped, *prefill), True)
        yield functools.partial(self.compiled, call), functools.partial(self._let_go, call), False

    def compiled(self, call: Call) -> jax.stages.Compiled | None:
        """The executable the step of `call` runs, compiled where it is not yet; None for the step whose
        compile chose the state's layout."""
        placement, admission, size = call
        step = self.over.taken(placement, admission)
        if not isinstance(step, Dispatched):
            return None
        executable = step.prepared(*self._arguments(call))
        held = self._held(call)
        if held.rows < self.sizes.group:
            self._compile_moved()
        if size is not None:
            self.over.admits.setdefault(size, set()).add(held)
        else:
            self.over.decodes.add(held)
        return executable

    def _forgone(self, size: AdmittedSize | None, held: Held) -> None:
        """Keep no program of the step that did not compile behind the others on some process, the decoding
        one or the admitting one of `size` that reads and runs `held`, and try it there no more."""
        self._uncompiled.add((size, held))
        self._dropped(size, held)

    def _dropped(self, size: AdmittedSize | None, held: Held) -> None:
        """Let go of the program of the decoding step, or the admitting one of `size`, that reads and runs
        `held`, where this process compiled it."""
        if held in (self.over.decodes if size is None else self.over.admits.get(size, ())):
            self._let_go(self._call(size, held))

    def _let_go(self, call: Call) -> None:
        """Hold no program of the step of `call`: its next call compiles it. In the server's context, as
        it compiled: what holds a program knows it by the states it was traced under too."""
        (self.over.decodes if call.size is None else self.over.admits.get(call.size, set())).discard(
            self._held(call))
        step = self.over.taken(call.placement, call.admission)
        assert isinstance(step, Dispatched)
        with self.context():
            step.dropped(*self._arguments(call))

    def _held(self, call: Call) -> Held:
        """What the step `call` runs reads and runs."""
        placement = call.placement
        return Held(placement.reach or self.sizes.capacity, block_width(placement),
                    placement.rows or self.sizes.group, call.size is None and placement.counted)

    @property
    def recalls(self) -> bool:
        """Whether a program writes tokens into a paged row's history that no piece of its own holds
        (`Server._recalled`): where pieces write their own alone and the policy reads a row's tokens, those
        its prompt shares, and the last draw of a preempted row that drafts."""
        return self.reads_history and self.sizes.lane is not None and isinstance(self.rows, PagedRows) and (
            self.rows.pages[0].prefix_cache or self.rows.placement.plan is not None)

    def _mover_programs(self, formats: Formats) -> dict[str, OuterProgram]:
        """The programs that move row states between the cache in `formats` and their store
        (`state_programs`), the store's entries and the pool's pages to and from the host (`entry_programs`,
        `page_programs`), a drawing row's grown pages into its table (`table_program`) and the tokens a row
        shares into its history, where its pieces write their own alone (`history_program`), by name: made by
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
        if self.recalls:
            movers["remembered"] = history_program(formats, self._admitted, self.groups)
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
        if self.recalls:
            assert self.sizes.lane is not None
            calls["remembered"] = (resident, carried, *(
                jax.ShapeDtypeStruct((self.slots, *field.shape), field.dtype, sharding=self._admitted)
                for field in shared_fields(self.sizes.lane, slots=self.slots // self.groups).values()))
        return calls

    def _moving(self) -> dict[str, tuple[OuterProgram, tuple]]:
        """The programs that read or write the pool, each with the shapes it takes (`_mover_calls`), by
        name, the one that moves its rows down among them (`_moves`)."""
        made = self._mover_programs(self.over.formats)
        return {"moved": self._moves(), **{
            name: (made[name], given) for name, given in self._mover_calls(*self.over.state).items()}}

    def _moves(self) -> tuple[OuterProgram, tuple]:
        """The program that moves rows down (`Server._compacted`), at most half of each group's, and the
        shapes it takes."""
        places = jax.ShapeDtypeStruct((self.groups, max(1, self.sizes.group // 2)), jnp.int32)
        return move_program(self.over.formats), (*self.over.state, places, places)

    def _compile_moved(self) -> None:
        """Compile the program that moves rows down (`_moves`) once: with the first of its steps that
        runs fewer rows than all (`compiled`), as none moves before, or before the first move of a repeatable
        server's (`moved`)."""
        if "moved" not in self.over.movers:
            program, arguments = self._moves()
            self.over.movers["moved"] = compiled_for(program, *arguments)

    def moved(self, resident: Slots, carried: Slots, sources: np.ndarray, targets: np.ndarray
              ) -> tuple[Slots, Slots]:
        """The state with each group's rows at `sources` moved to `targets` (`Server._compacted`)."""
        self._compile_moved()
        return self.over.movers["moved"](resident, carried, sources, targets)

    def stopped(self, carried: Slots, slots: Sequence[int]) -> Slots:
        """The state's vectors `carried` with the rows at the device's `slots` drawing nothing more
        (`PoolPrograms.halted`)."""
        held = np.zeros(carried.active.shape, bool)
        held[list(slots)] = True
        # Every process made the same, which `jax.device_put` onto a pool's mesh would exchange to check.
        return self.over.halted(carried, jax.make_array_from_callback(
            held.shape, carried.active.sharding, lambda part: held[part]))

    def prepare(self, sizes: Mapping[AdmittedSize, Iterable[Held]]) -> None:
        """Compile the decoding steps (`StepSizes.decoded`), the admitting steps of `sizes`, a round a width
        (`_by_width`), and, over a pool, what moves its pages, its tables and its rows' states."""
        rounds, paged = [*self._by_width(sizes)] or [[]], isinstance(self.rows, PagedRows)
        rounds[0][:0] = map(self.decoding_call, self.sizes.decoded())
        with self.context():
            for at, calls in enumerate(rounds, 1):
                seconds = self.compile(calls, movers=paged and at == 1)
                _log.info("a server's steps compiled, round %d of %d, in %.1f s: %s", at, len(rounds),
                          seconds, [call.size for call in calls])
            if paged:
                self.movers.update(self.over.movers)

    def _by_width(self, sizes: Mapping[AdmittedSize, Iterable[Held]]) -> Iterator[list[Call]]:
        """The admitting steps of `sizes` (`admitting_calls`), those of one width to compile at once, the
        narrowest first, in one order on every process. Every width's compiled at once crashed a B300's
        server inside XLA, 24 minutes in."""
        for _, alike in itertools.groupby(sorted(sizes, key=lambda size: (size.piece.width, size)),
                                          key=lambda size: size.piece.width):
            yield self.admitting_calls({size: sizes[size] for size in alike})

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
        None where a compile refused one for the devices' memory. Read once a size."""
        over = self.over
        if size in over.placed or size in over.refused:
            return over.placed.get(size)
        terms: list[Terms] = []
        with self.context():
            call = self._call(size, self.sizes.whole)
            assert call.admission is not None
            for compiling, _, apart in self._programs(call):
                if (here := self._refused(size, compiling, apart=apart)).room is not None:
                    over.refused[size] = here
                    return None
            if self.apart is not None:
                terms.append(placed_after(*self.apart.prepared(*self._prefill(size, call.admission))))
            step, admission = self.compiled(call), self._seating(call)
            terms.append(placed_after(step, placed_bytes(
                admission, jax.tree.map(lambda _: self.landing, admission))))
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
        `call_ahead` to compile behind the steps. Where none can, None runs `beside` rows that draw, and given
        last is one that takes every piece of their prompts (`Waiting.lasting`). Where no row draws, what
        compiles behind the steps and can take them is waited for, else such a one compiles here, as does a
        size that did not compile behind the steps, or whose rows run at their own counts of a loop's
        passes."""
        whole = self.sizes.whole
        ready = {size for size in list(self.over.admits) if whole in held_by_all(
            held["admits"].get(repr(size), ()) for held in said)} if waiting is not None else set()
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
                lasting = waiting.lasting(size)
                if beside and (lasting, whole) not in self._uncompiled:
                    return None, known or {}, lasting
                if (behind := None if self.behind is None else self.behind[0][0]) is not None and stand_in(
                        size, waiting, [behind]) is not None:
                    if self._taken_behind() is not None:
                        ready.add(behind)
                    continue
                if lasting not in compiled:
                    size = lasting
            if known is None:
                return size, {}, None
            with self.context():
                self.compile([self._call(size, whole)])

    def covering(self, ready: list[AdmittedSize], reached: Iterable[AdmittedSize], *, splits: bool
                 ) -> list[AdmittedSize]:
        """Of the admissions `reached`, the fewest sizes to compile, the widest first and each at its fewest
        rows, so that none of their prompts waits beside the programs `ready`, which they join: those with
        room for that many rows (`fitting`) that no other takes (`StepSizes.taken`). One with no room takes
        nothing, so the narrower it would have taken are tried in turn. Every process tries them in one
        order, as each may compile."""
        fewest = {size[1:]: size for size in sorted(reached, reverse=True)}
        lacking = []
        for size in sorted(fewest.values(), reverse=True, key=lambda size: (
                size.piece.width, size.piece.slots, size.piece.continues, not size.alone, size)):
            if not self.sizes.taken(size, ready, splits=splits) and self.fitting([size])[0] is not None:
                ready.append(size)
                lacking.append(size)
        return lacking

    def _spare(self, *, apart: bool) -> int:
        """The bytes this process's devices have to give now, the least of any (`least_spare`), those of the
        mesh the prompts prefill on where `apart`."""
        lies = self.apart.whole if apart and self.apart is not None else self.landing
        return least_spare(list(lies.addressable_devices))

    def refuses(self) -> dict[str, bool]:
        """The admitting steps a compile refused for these devices' memory (`PoolPrograms.refused`), by name:
        each whether those of the mesh that refused it have no more to give now than the most they had then,
        so what comes and goes with a step's own arrays asks for none again (`asked_again`). The other
        mesh's say nothing of it: with less to give, they kept a prefill refused on a mesh whose room had
        come (row 20035)."""
        refused = list(self.over.refused.items())
        spare = {apart: self._spare(apart=apart) for apart in {held.apart for _, held in refused}}
        return {repr(size): held.lasts(spare[held.apart]) for size, held in refused}

    def asked_again(self, said: Sequence[Mapping]) -> None:
        """Forget each admitting step some process `said` it was refused, once every one that was has more to
        give than then, every process alike: a server that began beside a trainer's arrays admits as many
        rows as any once they are gone. What the others compiled of it goes too, so they compile a pool's
        program together (row 19433). None while a step compiles behind the others on some process: each
        holds what that one is refused as its own thread ends, so one that forgot it sooner than a peer held
        it would then ask alone. Its compile waits for prompts that take it, by when that room may be gone:
        it then compiles none, and is asked for again as the room comes back (`_compiled_in_turn`)."""
        if any(held["calls_behind"] for held in said):
            return
        named = {name for held in said for name in held["refuses"]}
        again = named - {name for held in said for name, kept in held["refuses"].items() if kept}
        over = self.over
        held = {repr(size): size for size in (*over.refused, *over.admits)} if again else {}
        for name in again:
            size = held.get(name)
            over.asked[name] = Shortage(apart=False) if size is None else over.refused.pop(
                size, Shortage(apart=False))
            if size is not None:
                over.placed.pop(size, None)
                for compiled in list(over.admits.get(size, ())):
                    self._dropped(size, compiled)

    def _known(self, candidates: Iterable[AdmittedSize]) -> dict[AdmittedSize, list[Fit]] | None:
        """What room the devices have now for the admissions compiled, or refused as they compiled, of the
        fields of one of `candidates` (`_fits`)."""
        alike, over = {(size.fields, size.counted, size.laned) for size in candidates}, self.over
        # The thread that compiles behind the steps adds to both as they are read.
        compiled = (size for size, held in list(over.admits.items()) if self.sizes.whole in held)
        return self._fits({size for size in (*over.placed, *list(over.refused), *compiled)
                           if (size.fields, size.counted, size.laned) in alike})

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

    def price_window(self) -> tuple[int, int, int]:
        """Width, iterations and initial cursor for timing complete blocks. Leave room for the
        pending draw and stay on one side of a cache rebuild, preferring the fuller cache."""
        capacity = self.sizes.capacity
        switch = rebuild_position(self.over.model)
        spans = [(0, capacity)] if switch is None else [(0, min(switch, capacity)), (switch + 1, capacity)]
        room = min(capacity - 1, max(end - start for start, end in spans))
        width = min(self.sizes.block, room)
        if width < 2:
            raise ValueError("pricing requires a speculative block with room to verify a candidate "
                             "and draw the token after it without a cache rebuild")
        steps = min(self.sizes.decode_steps, room // width)
        start = max(end - steps * width for low, end in spans if end - low >= steps * width)
        return width, steps, start

    def seconds(self, held: Held, variables: Variables, resident: Slots, carried: Slots
                ) -> tuple[float, Slots, Slots, checkify.Error]:
        """The seconds the decoding step that reads and runs `held` takes with every row drawing over a full
        cache, as many tokens as the step is wide (`filling_program`), whose state no request's row lies in:
        the median of a few runs past its first, which may compile it, of the slowest process, which each step
        waits for; the state it leaves, its rows still drawing; and the runs' device checks, whose failure
        leaves the seconds no step's."""
        call = self.decoding_call(held)
        # The two timings set the draft width themselves. A live row-count schedule would clip
        # the wide verify's mask even on a free plan, pricing tokens the model never fed.
        width, iterations, slots = self.price_window()
        if (plan := call.placement.plan) is not None and (plan.schedule or plan.block != width):
            call = call._replace(placement=dataclasses.replace(
                call.placement, plan=dataclasses.replace(plan, block=width, schedule=())))
        filled = filling_program(
            self.over.formats, slots, self.groups,
            self.rows.count if isinstance(self.rows, PagedRows) else 0, held.tokens)

        def timed() -> tuple[float, Slots, Slots, checkify.Error]:
            state, rows, took, failed = resident, carried, [], None
            with self.context():
                for _ in range(6):
                    state, rows = jax.block_until_ready(filled(state, rows))
                    began = time.perf_counter()
                    error, (state, rows, _) = self.run(call, variables, state, rows, timed=iterations)
                    jax.block_until_ready((state, rows))
                    took.append(time.perf_counter() - began)
                    error = jax.tree.map(held_here, error)
                    failed = error if failed is None or failed.get() is None else failed
            assert failed is not None
            return statistics.median(took[1:]), state, rows, failed

        (_, state, left, failed), said = self.agreed("a step's seconds", timed, lambda ran: ran[0])
        return max(said), state, left, failed

    def narrowed(self, said: Sequence[Mapping]) -> None:
        """Read `narrowest` off the decoding steps every process, as each `said`, has compiled: of the ones at
        its rows' own counts of a loop's passes where any row has one, else of the others."""
        if not self.sizes.repeatable:
            counted = any(held["counted"] for held in said)
            self.narrowest = min((step.rows for step in held_by_all(held["decodes"] for held in said)
                                  if step.counted == counted), default=self.sizes.group)

    def step_of(self, call: Call) -> Step:
        """The step `call` runs."""
        return call.size, self._held(call)

    def call_ahead(self, said: Sequence[Mapping], call: Call, waiting: Lacking | None = None) -> None:
        """Compile behind the steps, on a thread of its own (`compiled_behind`), a smaller step than the one
        just made, `call`, once running it in that one's place has cost what its compile does (`Padding`): the
        admitting step of the prompts `waiting` for it (`fitting`, None for none), by how much less it has
        them wait, or `call`'s own at what its rows take (`StepSizes.needed`). At once where prompts wait that
        no compiled step takes, `call` admitting none, and where an earlier process kept its program for this
        one, which looks as a larger step first runs in its place. Every process starts it at one step, its
        agreements a stream of their own; one that did not compile is not tried again, its rows read by the
        steps that hold more."""
        if self.sizes.repeatable or any(held["calls_behind"] for held in said):
            return
        if self.behind is not None:
            self._taken_behind()
        # The rows as they are once moved down, which waits for the step that runs so few.
        said, size = [{**held, "rows": held["packed"]} for held in said], call.size
        ran, shares = self.step_of(call), dict[Step, float]()
        needed = self.sizes.needed(said, size)._replace(counted=ran[1].counted)
        runs = (self.sizes.read_to(said, counted=needed.counted) if size is None
                else self.sizes.admits_to(said, size))
        if waiting is not None:
            step = waiting.size, self.sizes.whole
            shares[step] = self.sizes.spared(ran, step) if waiting.share is None else waiting.share
        if runs != needed:
            shares[size, needed] = self.sizes.spared(ran, (size, needed))
        shares = {step: share for step, share in shares.items()
                  if step not in self._uncompiled and step[0] not in self.over.refused}
        if waiting is not None and size is None and (waiting.size, self.sizes.whole) in shares:
            due = waiting.size, self.sizes.whole
        else:
            due = self.padding.paid(ran, shares)
        chosen = due or next((step for step in shares if step not in self._unkept), None)
        if chosen is None:
            return
        def compiling() -> float | None:
            call = self._call(*chosen)
            step = self.over.taken(call.placement, call.admission)
            if due is None and not (
                    isinstance(step, Dispatched) and step.is_kept(*self._arguments(call))):
                return None
            return self.compile([call])

        _, compiled = compiled_behind(self.context, compiling, name="serving-call-ahead",
                                      stream=self._stream)
        compiled.add_done_callback(lambda ended: (failed := ended.exception()) is None or _log.warning(
            "a server's step %s did not compile behind its steps, which read and run more\n%s", chosen,
            traceback_text(failed)))
        self.behind = chosen, compiled

    def judged(self, sizes: Iterable[AdmittedSize]) -> None:
        """Where every process's devices state their memory, compile the `sizes` others are judged by
        (`next_size`), one width's at once (`_by_width`)."""
        if self._fits(()) is not None:
            with self.context():
                for calls in self._by_width(dict.fromkeys(sizes, ())):
                    self.compile(calls)

    def _taken_behind(self) -> Step | None:
        """The step that compiles behind the others (`call_ahead`), once it has, every process alike, for the
        steps to run; None where it is not kept and has still to pay for its compile, and where it did not
        compile, which is tried no more (`_forgone`)."""
        assert self.behind is not None
        (chosen, compiled), self.behind = self.behind, None
        if compiled.exception() is None:
            if (took := compiled.result()) is None:
                self._unkept.add(chosen)
                return None
            self.padding.compile_s = took
            return chosen
        self._forgone(*chosen)
        return None

    def drained(self) -> None:
        """Wait for what compiles behind the steps (`call_ahead`) and take it, every process alike, before the
        stepping thread compiles for calls to come (`prepare`): each process then holds the same programs, so
        none waits on a compile of a peer that already holds its own (row 19433: one read its program behind
        the steps where another began a pool-wide compile of it)."""
        if self.behind is not None:
            self._taken_behind()

    @property
    def compiles_behind(self) -> bool:
        """Whether a step still compiles behind the others (`call_ahead`)."""
        return self.behind is not None and not self.behind[1].done()
