"""One process of a pool serving text through one `Server` over a mesh that spans the pool, driven by
tests/test_serving_room.py's test_a_server_over_a_pool_draws_what_each_request_draws_alone, or alone over its
own device (tests/test_prefix_store.py). It records what it drew into --out and asserts nothing, so the
invariants stay in the test that reads the file back.
"""

from __future__ import annotations

import collections
import contextlib
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path

from process_support import serve_mode, worker_parser

PROMPTS = ("12", "5", "1234567", "98", "321", "4444", "70", "123412341234", "12341234", "1234123412")
"""The pool's prompts, a request of every width among them, the last three sharing pages of their prefix."""
BUDGETS = (5, 9, 3, 2, 7, 4, 6, 12, 5, 3)


def halves() -> tuple[list, list]:
    """The first half of each process's devices, then the other, each process's together."""
    import jax

    held = [[device for device in jax.devices() if device.process_index == process]
            for process in range(jax.process_count())]
    return ([device for mine in held for device in mine[:len(mine) // 2]],
            [device for mine in held for device in mine[len(mine) // 2:]])


def reloaded_as_trained(server, model, fsdp_size: int) -> bool:
    """Reload `server` with `model`'s weights as a trainer lays them over two meshes, neither the server's,
    one of them the processes' devices in reverse; then with weights the first process alone holds, and with
    the trainer's, a leaf of them misshapen on the first, and return whether each process refused both. One
    process reloads its own."""
    import jax
    import numpy as np
    from model_support import initialized

    from dew.inference.loading import place
    from dew.interop.decoder_parts import decoder_axes
    from dew.nn.sharding import boxed
    from dew.training import Layout, MeshSpec

    fresh = initialized(model, key=5)
    if jax.process_count() == 1:
        server.reload(fresh)
        return False
    with boxed(decoder_axes(model)):  # `place` takes its tree over, so each its own.
        laid = [jax.tree.leaves(place(initialized(model, key=5), MeshSpec(fsdp=fsdp_size).build(order),
                                      Layout(min_shard=1, tolerance=1.0)))
                for order in (jax.devices(), jax.devices()[::-1])]
    trained = [pair[index % 2] for index, pair in enumerate(zip(*laid, strict=True))]
    server.reload(jax.tree.unflatten(jax.tree.structure(fresh), trained))
    # Every other leaf on its second device, so a packed leaf's parts lie apart.
    left, own = initialized(model, key=7), jax.devices()[:2]
    alone = [jax.make_array_from_callback(
        leaf.shape, jax.sharding.make_single_device_sharding(own[index % 2]),
        lambda part, leaf=leaf: np.asarray(leaf)[part], dtype=leaf.dtype)
        for index, leaf in enumerate(jax.tree.leaves(left))]
    if jax.process_index() == 0:
        trained[-1] = np.zeros((*trained[-1].shape, 2), trained[-1].dtype)
    refused = 0
    for leaves in (alone, trained):
        try:
            server.reload(jax.tree.unflatten(jax.tree.structure(left), leaves))
        except (ValueError, RuntimeError):  # This process's own refusal, or its peer's.
            refused += 1
    return refused == 2


def tracing() -> Callable[[], int]:
    """A count of the programs Dew's compile point traces from here on: each compile that traces its function
    (`Span.traced`), not one a restart reads as an earlier process traced it."""
    from dew.telemetry.compiles import Compiles

    listened = Compiles(None).__enter__()
    return lambda: len({id(program.span) for program in listened.programs
                        if program.span is not None and program.span.traced})


def mode_submesh(args) -> dict:
    """Serve on the last two ranks of a pool. The coordinator participates only in the final round."""
    import jax
    import numpy as np
    from model_support import serving_task

    from dew._coordination import from_every_process
    from dew.inference.serving import Server
    from dew.training import MeshSpec

    result = {}
    if jax.process_index():
        mesh = MeshSpec().build([d for d in jax.devices() if d.process_index])
        placement = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        task = serving_task()
        variables = jax.tree.map(lambda leaf: jax.make_array_from_callback(
            leaf.shape, placement, lambda index: np.asarray(leaf)[index]), task.variables)
        traced = tracing()
        server = Server.from_task(task.bind(variables), slots=mesh.size, capacity=32)
        ticket = server.submit((1, 2, 3), 4, key=jax.process_index())
        server.run()
        result = {"traced": traced(), "tokens": list(ticket.tokens)}
    from_every_process(None)
    return result


def mode_pooled_server(args) -> dict:
    """`PROMPTS` served through one server over the pool's mesh, each draw keyed by its prompt's place in
    the list, the pool stepping it together (`Server.run`), in two rounds: three requests on the last
    process alone, while the others submit nothing; then every process's share at once, the last
    process's widest and sharing a prefix with its first round's. With `paged` the model is a hybrid
    stack, whose rows keep recurrent state beside their pages, over a cache that shares prompt pages and
    the states at them; with `prefill` its prompts prefill on a mesh of the other half of each process's
    devices; with `store` its prefixes go to a store beside --out as well, and a second server over that
    store serves the same rounds `again`; with `interleaved` it serves them again `reloaded`, with weights a
    trainer lays over two meshes, neither its own, one of them the processes' devices in reverse, and once it
    `refused` weights the first process alone held. One process serves every prompt in both rounds. Each says
    how many programs it `traced` (`tracing`), and how many it `compiled` that its cache held none of."""
    import jax
    from jax.experimental.multihost_utils import sync_global_devices
    from model_support import initialized, serving_task
    from serving_support import hybrid_task

    from dew.inference import Engine
    from dew.inference.loading import place
    from dew.inference.serving import Server
    from dew.inference.serving_caches import PagedKV
    from dew.inference.serving_rows import PagedRows
    from dew.interop.decoder_parts import decoder_axes
    from dew.nn.sharding import boxed
    from dew.training import Layout, MeshSpec

    heard = collections.Counter()
    jax.monitoring.register_event_listener(lambda event, **named: heard.update([event]))
    traced = tracing()
    rank, processes = jax.process_index(), jax.process_count()
    if args.paged:
        bound = hybrid_task()
    else:
        bound = serving_task()
        bound = bound.bind(initialized(bound.model, key=3))
    # Every device in the mesh as they come, or each process's in turn with the others'.
    devices = None if not args.interleaved else [device for each in zip(*(
        [device for device in jax.devices() if device.process_index == process]
        for process in range(processes)), strict=True) for device in each]
    options = {}
    if args.prefill:
        devices, spare = halves()
        options["prefill_mesh"] = MeshSpec(fsdp=args.fsdp_size).build(spare)
    if args.fsdp_size > 1:
        with boxed(decoder_axes(bound.model)):
            bound = bound.bind(place(bound.variables, MeshSpec(fsdp=args.fsdp_size).build(devices),
                                     Layout(min_shard=1, tolerance=1.0)))
    if args.paged:
        options["cache"] = PagedKV(page_size=4, pages=128, prefix_cache=True,
                                   prefix_store=args.out.parent / "prefixes" if args.store else None)

    repeatable = bool(args.paged) and not (args.prefill or args.store)

    def opened() -> Server:
        return Server.from_task(bound, slots=4 * args.fsdp_size, capacity=128, admission=2 * args.fsdp_size,
                                repeatable=repeatable, **options)

    server = opened()
    first = [8, 1, 4]
    second = [index for index in range(len(PROMPTS)) if index not in first]
    # The last process's share of the second round: its widest prompt, sharing the first round's prefix.
    last = [7, 9]
    rest = [index for index in second if index not in last]
    if processes == 1:
        rounds = [first, second]
    elif rank == processes - 1:
        rounds = [first, last]
    else:
        rounds = [[], rest[rank::processes - 1]]

    def served(server: Server) -> dict:
        drawn = []
        for mine in rounds:
            tickets = [(index, server.submit(PROMPTS[index], BUDGETS[index], key=index)) for index in mine]
            server.run()
            drawn += [(index, ticket.result().host()) for index, ticket in tickets]
        return {str(index): {"tokens": generation.tokens[0].tolist(), "length": int(generation.lengths[0])}
                for index, generation in drawn}

    with server.batch():
        found = {"drawn": served(server), "shared": server.prefix_hits}
    if repeatable:
        # Each round a batch of its own.
        found["anew"] = served(server)
    if args.interleaved:
        found["refused"] = reloaded_as_trained(server, bound.model, args.fsdp_size)
        found["reloaded"] = served(server)
    if args.store:
        def flushed(server: Server) -> None:
            assert isinstance(server.rows, PagedRows)
            store = server.rows.pages[0].store
            assert store is not None
            store.flush()
            sync_global_devices("every process's prefixes written")

        flushed(server)
        second = opened()
        found |= {"again": served(second), "shared_again": second.prefix_hits}
        flushed(second)
        found |= drawn_beside_a_held_read(second, bound.variables, args.out.parent / "prefixes")
    try:
        Engine(server)
        engine = "takes it"
    except ValueError:
        engine = "refuses it"
    asked, hit = (heard[f"/jax/compilation_cache/{event}"] for event in (
        "compile_requests_use_cache", "cache_hits"))
    return {"engine": engine, "traced": traced(), "compiled": asked - hit, **found}


class SlowService:
    """The client a pool's wait for its first ready process goes through (`dew._coordination.ready_through`),
    a process's word that it is ready to go on held until `free` is set, at most a minute, or refused once,
    and never deleted; `waiting` while this process waits for any one's."""

    def __init__(self, client) -> None:
        self.client, self.free = client, threading.Event()
        self.waiting, self.late, self.refuses = 0, False, False

    def __getattr__(self, name: str):
        return getattr(self.client, name)

    def blocking_key_value_get(self, key: str, *rest) -> str:
        waits = key.startswith("dew/ready/")
        self.waiting += waits
        try:
            return self.client.blocking_key_value_get(key, *rest)
        finally:
            self.waiting -= waits

    def key_value_set(self, key: str, *rest, **named) -> None:
        if key.startswith("dew/ready/"):
            self.late |= not self.free.wait(60)
            if self.refuses:
                self.refuses = False
                raise RuntimeError("the service refuses")
        self.client.key_value_set(key, *rest, **named)

    def key_value_delete(self, key: str) -> None:
        import jax

        if key.startswith("dew/ready/"):
            raise jax.errors.JaxRuntimeError("the service keeps it")
        self.client.key_value_delete(key)


def drawn_beside_a_held_read(server, variables, prefixes: Path) -> dict:
    """The last process's request waits for a prefix `server`'s store reads from pipes nobody writes, the
    first's work submitted from a thread beside its server's run once the pool has nothing to run: whether a
    request is taken while the coordination service is slow (`taken`), and drawn before that read ends
    (`meanwhile`); and whether the service's refusal is the run's failure, and through it the next request's,
    taken as well (`refused`), and heard by the last process, its read held still (`heard`)."""
    import jax
    from jax.experimental.multihost_utils import sync_global_devices

    from dew import _coordination
    from dew._coordination import PeerFailure

    rank, last = jax.process_index(), jax.process_count() - 1
    server.reload(variables)  # Its pages forgotten, and in the store still.
    # Named on every process before the last replaces any: a listing beside it misses the one it is replacing.
    pages = sorted(prefixes.glob("*/page-*"))
    sync_global_devices("the pages forgotten")
    if rank == last:
        for page in pages:
            page.unlink()
            os.mkfifo(page)
    sync_global_devices("each page a pipe")
    if rank == last:
        server.submit(PROMPTS[7], BUDGETS[7], key=7)
        try:
            server.run()
        except PeerFailure:
            return {"heard": True}
        return {"heard": False}
    service, writers = SlowService(_coordination._client()), list[int]()
    found: dict[str, bool] = {}
    tickets: list[Future] = []

    def halted() -> bool:
        """Whether a read waits at a pipe, which waits on for the writer opened here to close it, and the pool
        with it, within a minute."""
        until = time.monotonic() + 60
        while time.monotonic() < until:
            for page in pages if not writers else ():
                with contextlib.suppress(OSError):  # It has no reader.
                    writers.append(os.open(page, os.O_WRONLY | os.O_NONBLOCK))
            if writers and service.waiting:
                return True
            time.sleep(1e-3)
        return False

    def end() -> None:
        for page in pages:
            # Also one whose reader comes after `halted` looked: it reads the end of the pipe, or finds none.
            with contextlib.suppress(FileNotFoundError):
                writers.append(os.open(page, os.O_RDWR | os.O_NONBLOCK))
                page.unlink()
        while writers:
            os.close(writers.pop())

    def beside() -> None:
        try:
            halted()
            taken = server.submit("43214321", 4, key=0)
            found["taken"] = not service.late
            service.free.set()
            taken.result(timeout=60)
            found["meanwhile"] = halted()
            service.refuses = True
            tickets.append(server.submit("43214321", 4, key=1))
        finally:
            service.free.set()
            if not tickets:
                end()

    submitting, failed = threading.Thread(target=beside, daemon=True), None
    # A pool that neither refuses nor hears waits for the held read, which ends then too.
    late = threading.Timer(180, end)
    late.daemon = True
    late.start()
    submitting.start()
    # The server's waits for a ready process go through the slow service, every other agreement and JAX's
    # client as they are: JAX's cache votes number their rounds by its client
    # (`jax._src.compiler._Occurrences`), which, swapped on this process alone, would count its next vote on a
    # program from one here and on from the last at its peers, each waiting for the other's.
    with _coordination.ready_through(service):
        try:
            server.run()
        except RuntimeError as failure:
            failed = failure
    submitting.join()
    late.cancel()
    end()
    return {**found, "refused": failed is not None and [each.exception() for each in tickets] == [failed]}


def mode_lone_store(args) -> dict:
    """The first process alone serves over its own device, its prefixes kept in a store beside --out, reloads
    other weights and serves them, and refuses weights the others' devices hold together, which it would wait
    for them to gather; the others take part in nothing."""
    import jax
    import numpy as np
    from model_support import initialized, serving_task

    from dew.inference.serving import Server
    from dew.inference.serving_caches import PagedKV
    from dew.inference.serving_rows import PagedRows

    if jax.process_index():
        return {}
    bound = serving_task()
    path = args.out.parent / "prefixes"
    with jax.default_device(jax.local_devices()[0]):
        server = Server.from_task(bound, slots=2, capacity=128, cache=PagedKV(
            page_size=4, pages=64, prefix_cache=True, prefix_store=path))
        for variables in (None, initialized(bound.model, key=3)):
            if variables is not None:
                server.reload(variables)
            for _ in range(2):
                server.submit(PROMPTS[7], BUDGETS[7], key=0)
                server.run()
            assert isinstance(server.rows, PagedRows)
            store = server.rows.pages[0].store
            assert store is not None
            store.flush()
    directories = [each for each in path.iterdir() if each.is_dir()]
    elsewhere = jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(jax.devices()[1:]), ("rows",)),
                                           jax.sharding.PartitionSpec())
    try:
        server.reload(jax.tree.map(lambda leaf: jax.make_array_from_callback(
            leaf.shape, elsewhere, lambda part: np.zeros(leaf.shape, leaf.dtype)[part], dtype=leaf.dtype),
            initialized(bound.model, key=3)))
        refused = False
    except ValueError:
        refused = True
    return {"shared": server.prefix_hits, "directories": len(directories), "refused": refused}


def compiled_crosswise(mesh) -> bool:
    """Whether two programs over `mesh`, which spans both processes, compile on two threads of each, the first
    process beginning with the one the other begins second, where each may compile one program at a time (one
    allowed a single CPU, `compile_threads`)."""
    import jax
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.nn.kernels.options import program

    allowed = os.sched_getaffinity(0)
    given = jax.ShapeDtypeStruct((8,), np.float32, sharding=NamedSharding(mesh, P()))
    programs = [program(lambda x: x + 1), program(lambda x: x * 3)]
    os.sched_setaffinity(0, {min(allowed)})
    try:
        beside = threading.Thread(target=programs[jax.process_index()].executable, args=(given,), daemon=True)
        beside.start()
        time.sleep(1)  # It is in its compile, waiting for the other process.
        programs[1 - jax.process_index()].executable(given)
        beside.join()
    finally:
        os.sched_setaffinity(0, allowed)
    return all(each.keeps() for each in programs)


def mode_moved(args) -> dict:
    """Arrays over one half of each process's devices moved onto a mesh of the other half
    (`regions.moved`): by the first process alone those of which each process holds what the move
    places on it, the last taking no part; then, by both, one it does not hold. Both then reload a leaf, a
    bank of two rows and a packed leaf of two members that lie over other meshes than the served ones, one of
    them with the processes' devices exchanged, and a leaf over the served one's own devices in another
    order, and compile two programs crosswise (`compiled_crosswise`). The first process alone lands a host
    array over the pool too, as a reload and a task's weights do. Records of each whether its shards here lie
    as asked and hold their parts."""
    import jax
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from dew.distributed.regions import moved
    from dew.inference.engine import reloaded
    from dew.inference.tasks import held
    from dew.nn.backbones.layer_names import Stacked
    from dew.nn.projections import Members

    source, target = (Mesh(np.asarray(devices).reshape(jax.process_count(), -1), ("process", "device"))
                      for devices in halves())
    values = np.arange(48, dtype=np.float32).reshape(8, 6)
    rows = P(("process", "device"))
    moves = {"the same parts": (rows, rows, "device"), "whole": (P(), P(), "device"),
             "parts joined": (rows, P("process"), "device"),
             "parts cut and joined": (P("process", "device"), rows, "device"),
             "in host memory": (rows, rows, "pinned_host"), "across processes": (rows, P(), "device")}
    found = {}
    for name, (lies, asked, memory) in moves.items():
        if jax.process_index() and name != "across processes":
            continue
        array = jax.make_array_from_callback(values.shape, NamedSharding(source, lies, memory_kind=memory),
                                             lambda part: values[part])
        placement = NamedSharding(target, asked, memory_kind=memory)
        (arrived,) = moved([array], placement, phase=name)
        found[name] = arrived.sharding == placement and all(
            np.array_equal(shard.data, values[shard.index]) for shard in arrived.addressable_shards)

    def laid(mesh, spec, values):
        return jax.make_array_from_callback(values.shape, NamedSharding(mesh, spec),
                                            lambda part: values[part])

    trainer = Mesh(source.devices[::-1], source.axis_names)
    one, other = laid(trainer, rows, values), laid(source, P(), 2 * values)
    turned = laid(Mesh(target.devices[::-1], target.axis_names), rows, values)
    found["programs compiled crosswise"] = compiled_crosswise(target)
    trained = {"leaf": one, "turned leaf": turned, "bank": Stacked([one, other], (2,)),
               "packed": Members([one, other])}
    whole = {"leaf": values, "turned leaf": values, "bank": np.stack([values, 2 * values]),
             "packed": np.concatenate([values, 2 * values], axis=-1)}
    serving = {"leaf": rows, "turned leaf": rows, "bank": P(None, *rows), "packed": rows}
    served = {name: laid(target, serving[name], np.zeros_like(value)) for name, value in whole.items()}
    for name, leaf in reloaded(trained, served).items():
        found[f"a trainer's {name}"] = leaf.sharding == served[name].sharding and all(
            np.array_equal(shard.data, whole[name][shard.index]) for shard in leaf.addressable_shards)
    if not jax.process_index():
        split = jax.make_array_from_callback(values.shape, NamedSharding(source, rows),
                                             lambda part: values[part])
        landed = {"reloaded from the host": reloaded({"table": values * 2}, {"table": split})["table"],
                  "held beside a mesh's": held({"split": split, "host": values * 2})["host"]}
        for name, leaf in landed.items():
            found[name] = leaf.sharding.device_set == split.sharding.device_set and all(
                np.array_equal(shard.data, 2 * values[shard.index]) for shard in leaf.addressable_shards)
    return found


def mode_measured_server(args) -> dict:
    """`pooled_server`, the last process's run measuring the launches its traces make, as a tuning run's
    first alone does (`tuning_run.tuned`): it keeps no program and reads none."""
    import jax

    from dew.nn.kernels import generation, tuning_evidence

    last = jax.process_index() == jax.process_count() - 1
    with tuning_evidence.measuring(generation.gpu_target("sm90") if last else None):
        return mode_pooled_server(args)


def mode_unread_server(args) -> dict:
    """`pooled_server`, its last process's cache one of its own, in which the shapes kept for a restart are
    directories, and once more where the programs are: a read of one fails there alone, which JAX is asked to
    raise. What each process raises, each time; and `alone`, before them, as it prepares a server of its own
    that no other takes part in, the first process's kept for the last to read."""
    import shutil
    import tempfile

    import jax
    from jax._src import compilation_cache
    from jax.experimental.multihost_utils import sync_global_devices
    from model_support import serving_task

    from dew.inference.serving import Server

    whole, last = jax.config.jax_compilation_cache_dir, jax.process_index() == jax.process_count() - 1

    def unread(kind: str) -> None:
        own = Path(tempfile.mkdtemp(dir=args.out.parent))
        shutil.copytree(whole, own, dirs_exist_ok=True)
        for kept in own.glob(f"dew-{kind}-*"):
            kept.unlink()
            kept.mkdir()
        jax.config.update("jax_compilation_cache_dir", str(own))
        compilation_cache.reset_cache()

    def alone() -> str | None:
        try:
            Server.from_task(serving_task(), slots=1, capacity=16).prepare([4])
        except OSError as error:
            return type(error).__name__
        return None

    raised, failed = [], None if last else alone()
    sync_global_devices("a server kept")
    if last:
        unread("shapes")
        failed = alone()
    for kind in ("shapes", "program"):
        if last:
            unread(kind)
        try:
            mode_pooled_server(args)
            raised.append(None)
        except Exception as error:
            raised.append(type(error).__name__)
    return {"raised": raised, "alone": failed}


def mode_refused_server(args) -> dict:
    """One server over the pool's devices, each stated to hold a GPU's memory, prepared for prompts of two
    widths and then serving two on each process, where the last process's compiler alone refuses each program
    that takes two prompts a group for want of it, with `prefill` their prefill on a mesh of its own, of two
    devices a process, before their step; then, each device stated to hold more and none refused, serving
    two as the last process's room is gone each time a step is asked for again in it, and two more as it
    stays, the others' devices with no byte to spare while it is refused. The admissions this process holds a
    step of and those it has refused before that, the most prompts a step admitted while its room went and
    after, and what its prompts drew."""
    import jax
    import pytest
    from model_support import initialized, serving_task
    from serving_support import narrowing
    from test_serving_room import admits, refused_for_memory, sizes_run

    from dew.inference import serving_programs
    from dew.inference.loading import place
    from dew.inference.serving import Server
    from dew.interop.decoder_parts import decoder_axes
    from dew.nn.sharding import boxed
    from dew.training import Layout, MeshSpec
    from dew.training.ahead import stand_in_gpus

    rank, processes = jax.process_index(), jax.process_count()
    # Each process's first device decodes, and its others prefill.
    mine = [[device for device in jax.devices() if device.process_index == process]
            for process in range(processes)]
    devices, spare = [first for first, *_ in mine], [device for _, *rest in mine for device in rest]
    bound = serving_task(capacity=192)
    bound = bound.bind(initialized(bound.model, key=3))
    with boxed(decoder_axes(bound.model)):
        bound = bound.bind(place(bound.variables, MeshSpec().build(devices),
                                 Layout(min_shard=1, tolerance=1.0)))
    drawn: list[list[int]] = []

    def serve(server) -> None:
        tickets = [server.submit(str(1 + 2 * rank + at) * 40, 4, key=at) for at in range(2)]
        server.run()
        drawn.extend(ticket.result().host().tokens[0].tolist() for ticket in tickets)

    with pytest.MonkeyPatch.context() as patch, stand_in_gpus(jax.devices(), 1 << 40, share=1.0):
        if rank == processes - 1:
            refused_for_memory(patch, lambda lowered: any(
                admits(lowered, 2 * processes, width) for width in (64, 128)))
        server = narrowing(Server.from_task(
            bound, slots=2 * processes, capacity=192, admission=2 * processes,
            prefill_mesh=MeshSpec(fsdp=2).build(spare) if args.prefill else None))
        server.prepare([40, 100])
        held, refused = (sorted((size.rows, size.piece.width) for size in sizes) for sizes in (
            [size for size, steps in server.programs.over.admits.items() if steps],
            server.programs.over.refused))
        serve(server)
    with stand_in_gpus(jax.devices(), 1 << 41, share=1.0):
        with pytest.MonkeyPatch.context() as patch:
            if rank == processes - 1:
                patch.setattr(serving_programs, "least_spare",
                              lambda devices: (1 << 41) * bool(server.programs.over.refused))
            serve(server)
            server.programs.drained()
            going = max(size.rows for size in sizes_run(server))
        with pytest.MonkeyPatch.context() as patch:
            if rank < processes - 1:
                # Every byte held for the programs they have loaded, whose workspace what was refused fits in.
                patch.setattr(serving_programs, "least_spare",
                              lambda devices: (1 << 41) * (not server.programs.over.refused))
            for _ in range(2):
                server.programs.calls.clear()
                serve(server)
                server.programs.drained()
    return {"held": held, "refused": refused, "going": going,
            "most": max(size.rows for size in sizes_run(server)), "drawn": drawn}


def mode_crossed_loads(args) -> dict:
    """A remote rollout server of each process, then a publication, each loaded at one version by both, then
    by each at a version of its own, then by both again: the versions pushed, what the crossed load raised,
    and what was served after it and at the end."""
    import jax

    from dew.inference.rollouts import Publication, VLLMGenerateServer
    from dew.sampling import Sampling

    def crossed(served: VLLMGenerateServer | Publication, pushed: list[int]) -> dict:
        served.load({}, 1)
        try:
            served.load({}, 2 + jax.process_index())
            raised = None
        except ValueError as error:
            raised = type(error).__name__
        after = served.version
        served.load({}, 4)
        return {"pushed": pushed, "raised": raised, "served": [after, served.version]}

    by_server: list[int] = []
    by_publication: list[int] = []
    server = VLLMGenerateServer(args.replica, Sampling(top_k=2, eos_token_ids=(2,)),
                                lambda variables, version: by_server.append(version), workers=1,
                                require_version=True)
    # A warmup on the publisher alone consumes only its local launch.
    if jax.process_index() == 0:
        server.submit((1, 3), 2, key=0).result(timeout=30)
    server.launched()
    first = server.submit((1, 3), 2, key=1).result(timeout=30)
    publication = Publication(lambda variables, version: by_publication.append(version))
    found = {"launch": first.version, "server": crossed(server, by_server),
             "publication": crossed(publication, by_publication)}
    server.close()
    return found


MODES = {"submesh": mode_submesh, "pooled_server": mode_pooled_server,
         "measured_server": mode_measured_server,
         "refused_server": mode_refused_server, "unread_server": mode_unread_server,
         "lone_store": mode_lone_store, "moved": mode_moved, "crossed_loads": mode_crossed_loads}


if __name__ == "__main__":
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--paged", action="store_true")
    parser.add_argument("--interleaved", action="store_true")
    parser.add_argument("--replica")
    parser.add_argument("--prefill", action="store_true")
    parser.add_argument("--store", action="store_true")
    serve_mode(MODES, parser.parse_args())
