"""A launch's trace and the names it gives its kernels: the launch tracing (`launching`, `relaunched`), each
kernel's name carrying the launch's identity, the part of its config its emission reads and its form
(`named`), the launch its calls carry (`launch_declared`, `launch_digest`), a held trace's names given again
for another launch (`naming`, `renamed`, `recalled`), and what decides a named kernel's body
(`kernel_identity`), which keys the lowerings and counts a run keeps of it. What a trace traces, so the code
that keys what it makes; certification (`report`: a launch's kernels compiled alone, their binaries read)
reads it and is read by none of it."""

import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import json
import logging
import operator
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, overload

import jax

from dew import _cache, _records
from dew._code import op_provenance
from dew.nn.kernels import generation, verdict_store
from dew.nn.kernels.templates import kept_lowerings, kernel_names
from dew.nn.kernels.templates.kernel_names import kernel_of, launch_name
from dew.nn.kernels.templates.refusals import (
    _BODY,
    _FORM,
    _GUARD,
    _LAUNCHES,
    _TRACING,
    Launch,
    _digest,
    _hardware,
    _identity,
    _reversed,
)
from dew.telemetry.instrumentation import LAUNCH

if TYPE_CHECKING:
    import tokamax
    from jax.extend import core as jax_core

    from dew.nn.kernels.options import PriceContext
    from dew.nn.kernels.templates.resources import RegisterModel

_log = logging.getLogger("dew.kernels")


@dataclasses.dataclass
class _Pending:
    """The launch tracing now. Its identity is evaluated only if a Mosaic kernel asks for its name;
    bound arguments live in this tracing scope, never in the process's launch registry."""
    describe: Callable[[], str]
    op: str
    config: Hashable
    padded: Callable[[], float | None]
    emitted: Callable[[Hashable, str], Hashable]
    digest: str | None = None
    reverse: bool = False
    source: Callable[[], frozenset[str] | None] = lambda: None
    hooked: bool = False
    provisional: set[str] = dataclasses.field(default_factory=set)
    stated: bool = True
    entered: contextvars.Context = dataclasses.field(default_factory=contextvars.copy_context)
    staging: Callable[[], int | None] = lambda: None

    @functools.cached_property
    def identity(self) -> str:
        return self.describe()

    @functools.cached_property
    def staged(self) -> int | None:
        return self.staging()

    @functools.cached_property
    def provenance(self) -> frozenset[str] | None:
        return self.source()

    @functools.cached_property
    def context(self) -> "PriceContext | None":
        """The caller's state before any settings the launch introduced, as its kernels' names key it
        (`options.kernel_context`), a held body's (`held_body`) as its launch's."""
        from dew.nn.kernels import options

        return self.entered.run(options.kernel_context)


_NAMING: contextvars.ContextVar[list | None] = _cache.untraced(
    contextvars.ContextVar("kernel_naming", default=None))
"""The kernels named within a `naming` block, in order, as `named` was asked and answered."""
_READ: contextvars.ContextVar[list | None] = _cache.outside_pricing(
    contextvars.ContextVar("launch_read", default=None))
"""Each read of the launch tracing within a `reading_launch` block but its carried kernels' names, calls."""


@contextlib.contextmanager
def naming() -> Iterator[list[tuple[str | None, "RegisterModel | None", bool, str | None]]]:
    """Each kernel named within the block (`named`): the name, model and carriage it was asked with and the
    name it took, which a held trace names again as it is bound for another launch (`renamed`)."""
    names: list = []
    with _records.scoped(_NAMING, names):
        yield names


@contextlib.contextmanager
def held_body(body: str) -> Iterator[None]:
    """Within the block, a kernel whose call carries its launch (`named`'s `carried`: a Mosaic GPU call's
    frontend attribute, `launch_declared`) is named by `body` and the capacities of the target it is for, in
    place of its launch's identity: what a held trace's kernels read (`tuning.lowered_once`'s function and
    operand types), so launches whose kernels read alike name them alike and share one held trace, each call
    carrying its own launch (`recalled`) and each binary read back to it (`Binary.launched`). A launch tracing
    within it names its own kernels (`launching`)."""
    # Array types can print alike inside a shard_map and in a meshless pricing trace.
    # Keep the manual axes that the body can read in the name as well as the full key.
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.manual_axes:
        manual = tuple((name, size) for name, size in mesh.shape.items() if name in mesh.manual_axes)
        body = f"{body}|{manual!r}"
    with _records.scoped(_BODY, f"{_hardware(generation.gpu_target())!r}|{body}"):
        yield


@contextlib.contextmanager
def reading_launch() -> Iterator[list]:
    """Each read of the launch tracing within the block but its carried kernels' names and their calls'
    metadata (`held_body`): a kernel named for the launch (a Triton kernel's, whose call carries none) or its
    digest asked (`launch_digest`), which a trace holding it is that launch's alone."""
    read: list = []
    with _records.scoped(_READ, read):
        yield read


def read_launch() -> None:
    """A read of the launch tracing, recorded where a `reading_launch` block records them: a held trace's
    nested launch run itself or holding its own launch's trace (`tuning.lowered_once`), which the trace
    holding it reads too."""
    if (read := _READ.get()) is not None:
        read.append(True)


@contextlib.contextmanager
def replayed() -> Iterator[None]:
    """Within the block, no launch traces and none is judged: the state a held trace is kept under
    (`tuning.lowered_once`), which reads the launch tracing it only as it names its kernels and carries the
    launch on their calls: its key holds the launch (`launch_identity`) where the trace reads it past its
    carried kernels (`reading_launch`), so a held trace is the launch's own, its names replayed as it is bound
    (`renamed`). A judge (`judging`) steps a launch's derivation, whose config the held trace's key holds
    already: a case judged anew takes the traces its earlier runs held."""
    with (_records.scoped(_TRACING, None), _records.scoped(_FORM, ((), None)),
          _records.scoped(_NAMING, None), _cache.KERNEL_JUDGED(None)):
        yield


def renamed(names: Sequence[tuple[str | None, "RegisterModel | None", bool, str | None]]) -> tuple | None:
    """The kernels a held trace named (`naming`) named again for the launch tracing now, each registered on
    it as `named` registers a kernel traced afresh; None where each takes the name it took, else their names
    now: a kernel taking another reads what the trace's key leaves out (a nested launch's part of its config,
    `tuning.lowered_once`), so the trace is no body of this launch's."""
    now = tuple(named(name, model=model, carried=carried) for name, model, carried, _ in names)
    return None if now == tuple(took for *_, took in names) else now


_LAUNCHED: dict[str, tuple[str, Hashable, bool] | None] = {}
"""Each launch digest `launch_digest` gave in this process, by it: the identity, config and mode of the launch
it gave it, None where launches of two took it (the 40 bits of `_digest`), whose kernels a pullback traces
for it (`relaunching`) no store serves."""


def hooked(op, ba: "tokamax.BoundArguments") -> bool:
    """Whether a hook field of the op or its arguments reaches a function, including through a
    tuple, frozen mapping or dataclass."""
    seen = set()

    def reaches(value) -> bool:
        if id(value) in seen:
            return False
        seen.add(id(value))
        if callable(value) and not isinstance(value, type):
            return True
        if isinstance(value, (tuple, frozenset, list)):
            return any(map(reaches, value))
        if isinstance(value, Mapping):
            return any(map(reaches, value.values()))
        return (dataclasses.is_dataclass(value) and not isinstance(value, type)
                and any(reaches(getattr(value, field.name, None)) for field in dataclasses.fields(value)))

    return any(reaches(ba.arguments.get(name)) or reaches(getattr(op, name, None)) for name in op.HOOKS)


@contextlib.contextmanager
def launching(op, arguments: "tokamax.BoundArguments", config: Hashable) -> Iterator[bool]:
    """Within the block, the kernels a template's launch traces carry its digest in their names (`named`),
    the same in every process, and their binaries name the launch (`Binary.launched`, `traced`)."""
    hooks = hooked(op, arguments)
    pending = _Pending(lambda: _identity(op, arguments, generation.gpu_target()), type(op).__name__, config,
                       lambda: op.padded(arguments, config), op.emitted, reverse=_reversed(op), hooked=hooks,
                       source=lambda: op_provenance(op, arguments.arguments),
                       staging=lambda: _staged_bytes(op, arguments, config))
    with _tracing(pending):
        yield hooks


def _staged_bytes(op, arguments: "tokamax.BoundArguments", config: Hashable) -> int | None:
    from dew.nn.kernels.templates import base

    if not isinstance(op, base.Template) or type(op).staged_bytes is base.Template.staged_bytes:
        return None
    return op.staged_bytes(arguments, config, generation.gpu_target())


@contextlib.contextmanager
def _tracing(launch: _Pending) -> Iterator[None]:
    """A new launch and a replay both start outside the enclosing body's naming and read scopes."""
    with (_records.scoped(_TRACING, launch), _records.scoped(_BODY, None), _records.scoped(_READ, None)):
        yield


def called_name(name: str, equation) -> str:
    """Finish a hooked kernel's provisional name with the body Pallas actually traced. This also
    covers staged hooks and their pullbacks, which need not call the original Python function."""
    pending = _TRACING.get()
    if pending is None or name not in pending.provisional:
        return name
    kernel, digest, index = kernel_of(name)
    if digest is None:
        return name
    bodies = equation.params.get("jaxprs")
    body = equation.params["jaxpr"] if bodies is None else bodies[0]
    program, portable = kept_lowerings.hooked_program(body)
    final = _digest(f"{digest}|{program!r}")
    took = launch_name(kernel, final, index)
    if not portable:
        _log.debug("kernel %s calls a hook of a local program: kept by none", took)
    unstated = pending.context is None and pending.stated
    with _GUARD:
        if not unstated:
            first = kernel_names.stated(name)
            # An identity-only parameter cannot be kept across processes. Keep its canonical label
            # but let JAX lower it in the context where it was traced.
            held = None if first is None or not portable else (
                hashlib.sha256(f"{first[0]}|{program!r}".encode()).hexdigest(), first[1])
            kernel_names.state(took, held, pending.context)
        _LAUNCHES.setdefault(final, _LAUNCHES[digest])
    return took


def kernels_renamed(jaxpr: "jax_core.Jaxpr") -> "jax_core.Jaxpr":
    """Finish kernel names after tracing a launch and before either lowering or replaying it."""
    from dew.nn import programs
    from dew.nn.kernels.templates import emission

    pending = _TRACING.get()
    if pending is None or not pending.provisional:
        return jaxpr

    def kernel(eqn):
        if eqn.primitive not in programs.NATIVE_KERNELS:
            return None
        name = eqn.params.get("name")
        if not isinstance(name, str) or name not in pending.provisional:
            return None
        final = called_name(name, eqn)
        params = {**eqn.params, "name": final}
        if "meshes" not in params:
            return eqn.replace(params=params)
        # mpmd_map names the same kernel in its mesh, in the debug info used by the provider
        # and assembler, and in the named scope the lowered program reports.
        (mesh,), (body,) = params["meshes"], params["jaxprs"]
        params["meshes"] = (dataclasses.replace(mesh, kernel_name=final),)
        params["jaxprs"] = (emission.renamed_body(body, final),)
        source = eqn.source_info
        scopes = tuple(scope._replace(name=final) if scope.name == name else scope
                       for scope in source.name_stack.stack)
        return eqn.replace(params=params, source_info=source.replace(
            name_stack=dataclasses.replace(source.name_stack, stack=scopes)))

    return rewrite_calls(jaxpr, kernel)


@contextlib.contextmanager
def relaunched(digest: str | None) -> Iterator[None]:
    """Within the block, kernels traced carry the name of the launch `digest` names, as `launching`'s do, so
    a launch's derivative traced after its forward's scope ended (a custom VJP's backward, which JAX traces
    on its pullback) is named for that launch and a compile's report of its kernels refuses it (`refused_at`).
    A digest this process traced no launch under, or None, names nothing."""
    if digest is None or (launch := _LAUNCHES.get(digest)) is None:
        yield
        return
    assert launch.emitted is not None
    with _GUARD:
        stated = _LAUNCHED.get(digest) == (launch.identity, launch.config, launch.reverse)
    with _tracing(_Pending(lambda: launch.identity, launch.op, launch.config, lambda: launch.padded,
                           launch.emitted, digest, launch.reverse, lambda: launch.provenance, stated=stated)):
        yield


@overload
def named(name: str, *, model: "RegisterModel | None" = None, carried: bool = False) -> str: ...


@overload
def named(name: None, *, model: "RegisterModel | None" = None, carried: bool = False) -> str | None: ...


def named(name: str | None, *, model: "RegisterModel | None" = None, carried: bool = False) -> str | None:
    """A kernel's name carrying its identity within the launch tracing it (`launching`; `kernel` for an
    unnamed one), as is where none is: the digest of the launch's identity, the config its emission reads
    (`tuning.KernelOp.emitted`) and its form (`forming`), so a kernel a launch change leaves alone keeps its
    name, module and compiles. A Mosaic GPU call carries the launch as an attribute (`launch_declared`,
    `carried`): within a held trace (`held_body`) its kernel is named by the trace's body in place of its
    launch's identity, launches alike sharing it; a kernel whose call carries none is read back to its launch
    by name alone, the launch's digest wherever it reads the whole config in no form. A given register `model`
    is recorded on that launch (`Launch.kernels`)."""
    took = _named(name, model, carried)
    if (names := _NAMING.get()) is not None:
        names.append((name, model, carried, took))
    return took


def _named(name: str | None, model: "RegisterModel | None", carried: bool) -> str | None:
    digest = _tracing_digest()
    if digest is None:
        return name
    kernel = name or "kernel"
    pending = _TRACING.get()
    assert pending is not None
    # Read from the launch tracing, never through its registry entry: a digest two launches took holds the
    # first one's.
    identity, provenance = pending.identity, pending.provenance
    form, at = _FORM.get()
    part = pending.emitted(pending.config if at is None else at, kernel)
    # Within a held trace (`held_body`) its body names the kernel in place of its launch's identity.
    body = _BODY.get() if carried else None
    if not carried:
        read_launch()
    traced = f"{identity if body is None else body}|{part!r}|{form!r}"
    context = pending.context
    unstated = context is None and pending.stated
    payload = None if context is None else f"{traced}|{context!r}"
    own = _digest(f"{traced}|unstated" if unstated else traced if payload is None else payload)
    took = launch_name(kernel, own)
    stated = None if payload is None or not pending.stated else (
        hashlib.sha256(f"{kernel}|{payload}".encode()).hexdigest(), provenance)
    with _GUARD:
        launch = _LAUNCHES[digest]
        if model is not None:
            launch.kernels[kernel] = model
        if pending.hooked:
            pending.provisional.add(took)
        if not unstated:
            kernel_names.state(took, stated, context)
        # The kernel's identity names its launch too (`traced`), for a reader holding its name alone, in the
        # mode it traced in; a body's name its body (`held_body`), one identity whichever launch named it.
        _LAUNCHES.setdefault(own, dataclasses.replace(launch, reverse=pending.reverse,
                                                      identity=identity if body is None else body))
    return took


def counted(took: str, model: "RegisterModel") -> None:
    """The register `model` its emission counted (`resources.Counted`) of the kernel `named` named `took`,
    recorded where `named` recorded it uncounted: on the launch tracing it, in the trace naming it."""
    if (digest := _tracing_digest()) is not None:
        with _GUARD:
            _LAUNCHES[digest].kernels[kernel_of(took)[0]] = model
    if (names := _NAMING.get()) is not None:
        names[:] = [(name, model if each == took else held, carried, each)
                    for name, held, carried, each in names]


def named_here(name: str) -> bool:
    """Whether `name` is a kernel's name `named` gave in this process to kernels traced from one identity
    alone (`kernel_names.stated`): its launch's identity, the part of its config its kernel's emission reads,
    its form and the state its trace read, which the kernel's body is traced from."""
    with _GUARD:
        return kernel_names.stated(name) is not None


def kernel_identity(name: str) -> str | None:
    """What decides the body of the kernel this process named `name` (`named`), the same in every process:
    the full digest of all it is traced from (`kernel_names.stated`) and of Dew's code it runs
    (`verdict_store.record_code`). None for a name `named` gave no kernel, or gave kernels traced from other
    inputs, or in a state no process can state: no store serves or keeps what a body of that name made."""
    with _GUARD:
        stated = kernel_names.stated(name)
    if stated is None:
        return None
    traced, provenance = stated
    code = verdict_store.record_code(__name__, provenance)
    return hashlib.sha256(json.dumps([traced, code]).encode()).hexdigest()


_cache.lowering_store(functools.partial(kept_lowerings.install, identity=kernel_identity))


def launch_identity() -> bytes:
    """The launch tracing (`launching`) but its config: its identity and mode, as `launch_digest` reads them.
    Its held trace is kept by this beside the part of its config its kernels read (`tuning.lowered_once`),
    so launches of configs alike in that part share it; none where no launch traces."""
    pending = _TRACING.get()
    if pending is None:
        return b""
    return _digest(f"{pending.identity}{'|reverse' if pending.reverse else ''}").encode()


def recalled(jaxpr: "jax_core.Jaxpr", caller: str | None, launched: str | None) -> "jax_core.Jaxpr":
    """`jaxpr`, a held trace a launch of digest `caller` made (`launch_declared`), its Mosaic GPU calls
    carrying the launch `launched` instead (`instrumentation.LAUNCH`, which a program's calls name their
    launch by, `KernelCall.caller`): a held trace bound for another launch whose kernels read alike
    (`renamed`), so a kernel of it refused refuses that launch; itself where they are one launch. Its calls
    within a call's or a loop's program are recalled too; a kernel's own body holds no call."""
    from jax._src import core

    if caller == launched:
        return jaxpr

    def call(eqn):
        held = eqn.ctx.xla_metadata or {}
        if held.get(LAUNCH) is None or held[LAUNCH] != caller:
            return None
        carried = {key: value for key, value in held.items() if key != LAUNCH}
        carried.update({} if launched is None else {LAUNCH: launched})
        # JAX constructs an equation's context from the trace's alone: its own made with the launch's.
        return eqn.replace(ctx=core.JaxprEqnContext._create(tuple(sorted(carried.items())) or None,
                                                            eqn.ctx.configs))

    return rewrite_calls(jaxpr, call)


def rewrite_calls(jaxpr: "jax_core.Jaxpr", rewrite: Callable) -> "jax_core.Jaxpr":
    """`jaxpr`, each equation `rewrite` answers (its rewrite) replaced by that answer, and every program a
    call or loop runs rewritten alike (`programs.with_bodies`), a kernel's body (`programs.opaque`) none;
    each program and call rebuilt only where an equation within it is, so the rest stay the trace's own."""
    from dew.nn import programs

    def equation(eqn):
        eqn = rewrite(eqn) or eqn
        if programs.opaque(eqn):
            return eqn
        params = programs.with_bodies(eqn.params, program)
        same = all(params[name] is value for name, value in eqn.params.items())
        return eqn if same else programs.with_bodies_of(eqn, params)

    def program(inner):
        eqns = [equation(eqn) for eqn in inner.eqns]
        return inner if all(map(operator.is_, eqns, inner.eqns)) else programs.with_equations(inner, eqns)

    return program(jaxpr)


def launch_declared() -> dict[str, str]:
    """The launch tracing (`launching`) as its kernels' calls carry it beside their names (`named`): its
    digest as a Mosaic GPU call's frontend attribute (`instrumentation.LAUNCH`, `KernelCall.caller`), which
    no lowering or compile of the kernel reads; none where no launch traces."""
    digest = _tracing_digest()
    return {} if digest is None else {LAUNCH: digest}


def _launched(identity: str, config: Hashable, reverse: bool) -> str:
    """The digest of the launch of `identity` at `config` (`launch_digest`): a kernel's identity in its
    default form (`named`), what its emission reads the whole config, its form none; a gradient's product's
    digest apart from its call's own, as its verdict is (`_held`)."""
    return _digest(f"{identity}|{config!r}|{()!r}{'|reverse' if reverse else ''}")


def launch_digest() -> str | None:
    """The digest of the launch tracing (`launching`), its identity, config and mode (`Launch.reverse`: a
    gradient's product or a call's own), which its calls carry beside their kernels' names
    (`launch_declared`), or None where none is. The mode is the launch's alone: a kernel's name reads its
    launch's identity and config (`named`), the body both modes share, so a kernel whose call carries no
    caller names its launch's forward. Asked within a held trace, the trace reads its launch
    (`reading_launch`)."""
    read_launch()
    return _tracing_digest()


def _tracing_digest() -> str | None:
    """`launch_digest`, asked by this module's naming of a kernel and carriage of its call, which a held trace
    binds for each launch taking it (`held_body`, `recalled`)."""
    pending = _TRACING.get()
    if pending is None:
        return None
    if pending.digest is None:
        identity = pending.identity
        digest = _launched(identity, pending.config, pending.reverse)
        launch = Launch(identity, pending.op, pending.config, pending.padded(), emitted=pending.emitted,
                        reverse=pending.reverse, provenance=pending.provenance)
        given = (identity, pending.config, pending.reverse)
        with _GUARD:
            _LAUNCHES.setdefault(digest, launch)
            _LAUNCHED[digest] = given if _LAUNCHED.get(digest, given) == given else None
        pending.digest = digest
    return pending.digest
