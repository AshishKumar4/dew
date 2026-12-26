"""Kernel names for a traced launch, its chosen config, and the program Pallas lowers.
Certification and the persistent lowering store read the same identity.
"""

import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import json
import logging
import operator
from collections.abc import Callable, Hashable, Iterator, Mapping
from typing import TYPE_CHECKING, overload

from dew import _cache, _records
from dew._code import op_provenance
from dew.nn.kernels import generation, verdict_store
from dew.nn.kernels.templates import kept_lowerings, kernel_names
from dew.nn.kernels.templates.kernel_names import kernel_of, launch_name
from dew.nn.kernels.templates.refusals import _GUARD, _LAUNCHES, _TRACING, Launch, _digest, _identity

if TYPE_CHECKING:
    import tokamax
    from jax.extend import core as jax_core

    from dew.nn.kernels.options import KernelContext, PriceContext

_log = logging.getLogger("dew.kernels")


@dataclasses.dataclass
class _Pending:
    """The launch tracing now. Its identity is evaluated only if a kernel requests its name.
    bound arguments live in this tracing scope, never in the process's launch registry."""
    describe: Callable[["KernelContext"], str]
    op: str
    config: Hashable
    padded: Callable[[], float | None]
    digest: str | None = None
    source: Callable[[], frozenset[str] | None] = lambda: None
    hooked: bool = False
    provisional: set[str] = dataclasses.field(default_factory=set)
    entered: contextvars.Context = dataclasses.field(default_factory=contextvars.copy_context)

    @functools.cached_property
    def identity(self) -> str:
        return self.describe(self.caller)

    @functools.cached_property
    def shared_identity(self) -> str:
        """The selector identity compared both at compilation and at spill settlement."""
        from dew.nn.kernels.options import KernelContext

        if self.context is not None and self.caller.emitted is None:
            return self.identity
        return self.describe(KernelContext(self.caller.emitted or ""))

    @functools.cached_property
    def signature(self) -> str:
        """One identity for the launch, its kernels and the context they are traced in."""
        return f"{self.identity}|{self.config!r}"

    @functools.cached_property
    def provenance(self) -> frozenset[str] | None:
        return self.source()

    @functools.cached_property
    def caller(self) -> "KernelContext":
        """The caller's state before any settings the launch introduced, as its kernels' names key it
        (`options.kernel_context`)."""
        from dew.nn.kernels import options

        return self.entered.run(options.kernel_context)

    @property
    def context(self) -> "PriceContext | None":
        return self.caller.portable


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
    portable where the caller is, and their binaries name the launch (`Binary.launched`, `traced`)."""
    hooks = hooked(op, arguments)
    pending = _Pending(
        lambda context: _identity(op, arguments, generation.gpu_target(), context=context),
        type(op).__name__, config, lambda: op.padded(arguments, config), hooked=hooks,
        source=lambda: op_provenance(op, arguments.arguments))
    with _records.scoped(_TRACING, pending):
        yield hooks


def called_name(name: str, equation) -> str:
    """Finish a hooked kernel's provisional name with the body Pallas actually traced. This also
    covers staged hooks and their pullbacks, which need not call the original Python function."""
    pending = _TRACING.get()
    if pending is None or name not in pending.provisional:
        return name
    kernel, digest, index = kernel_of(name)
    if digest is None:
        return name
    body = equation.params["jaxpr"]
    program, portable = kept_lowerings.hooked_program(body)
    final = _digest(f"{digest}|{program!r}")
    took = launch_name(kernel, final, index)
    if not portable:
        _log.debug("kernel %s calls a hook of a local program: kept by none", took)
    with _GUARD:
        if pending.context is not None:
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
        return eqn.replace(params=params)

    return rewrite_calls(jaxpr, kernel)


@overload
def named(name: str) -> str: ...


@overload
def named(name: None) -> str | None: ...


def named(name: str | None) -> str | None:
    """Give the kernel the identity of its launch, config and portable trace context."""
    digest = launch_digest()
    if digest is None:
        return name
    pending = _TRACING.get()
    assert pending is not None
    kernel = name or "kernel"
    took = launch_name(kernel, digest)
    with _GUARD:
        if pending.hooked:
            pending.provisional.add(took)
        if pending.context is not None:
            stated = hashlib.sha256(f"{kernel}|{pending.signature}".encode()).hexdigest(), pending.provenance
            kernel_names.state(took, stated, pending.context)
    return took


def emitted_name(name: str) -> str:
    """A rank-independent Triton symbol. The local name still identifies a spill and its config."""
    pending = _TRACING.get()
    if pending is None or pending.shared_identity == pending.identity:
        return name
    identity = pending.shared_identity
    kernel, _, index = kernel_of(name)
    return launch_name(kernel, _digest(f"{identity}|{pending.config!r}"), index)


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


def launch_digest() -> str | None:
    """The active launch's digest. Register it the first time a caller asks for it."""
    pending = _TRACING.get()
    if pending is None:
        return None
    if pending.digest is None:
        digest = _digest(pending.signature)
        launch = Launch(pending.identity, pending.op, pending.config, pending.padded(),
                        context=pending.context, provenance=pending.provenance,
                        shared=pending.shared_identity)
        with _GUARD:
            _LAUNCHES.setdefault(digest, launch)
        pending.digest = digest
    return pending.digest
