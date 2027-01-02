"""Kernel names for a traced launch, its chosen config, and the program Pallas lowers.
Certification and the persistent lowering store read the same identity.
"""

import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import json
from collections.abc import Callable, Hashable, Iterator
from typing import TYPE_CHECKING, overload

from dew import _cache, _records
from dew._code import op_provenance
from dew.nn.kernels import generation, kept_lowerings, kernel_names, verdict_store
from dew.nn.kernels.kernel_names import kernel_of, launch_name
from dew.nn.kernels.refusals import _LAUNCHES, _TRACING, Launch, _digest, _identity, guarded

if TYPE_CHECKING:
    from dew.nn.kernels.options import KernelContext, PriceContext
    from dew.nn.kernels.tuning import BoundArguments


@dataclasses.dataclass
class _Pending:
    """The launch tracing now. Its identity is evaluated only if a kernel requests its name.
    bound arguments live in this tracing scope, never in the process's launch registry."""
    describe: Callable[["KernelContext"], str]
    op: str
    config: Hashable
    digest: str | None = None
    source: Callable[[], frozenset[str] | None] = lambda: None
    entered: contextvars.Context = dataclasses.field(default_factory=contextvars.copy_context)

    @functools.cached_property
    def identity(self) -> str:
        return self.describe(self.caller)

    @functools.cached_property
    def shared_identity(self) -> str:
        """The selector identity compared both at compilation and at spill settlement."""
        selector = self.caller.symbol
        return self.identity if selector is self.caller else self.describe(selector)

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


@contextlib.contextmanager
def launching(op, arguments: "BoundArguments", config: Hashable) -> Iterator[None]:
    """Within the block, the kernels a launch traces carry its digest in their names (`named`), portable
    where the caller is, and their binaries name the launch (`Binary.launched`, `traced`)."""
    pending = _Pending(
        lambda context: _identity(op, arguments, generation.gpu_target(), context=context),
        type(op).__name__, config, source=lambda: op_provenance(op))
    with _records.scoped(_TRACING, pending):
        yield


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
    with guarded():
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
    with guarded():
        stated = kernel_names.stated(name)
    if stated is None:
        return None
    traced, provenance = stated
    code = verdict_store.record_code(__name__, provenance)
    return hashlib.sha256(json.dumps([traced, code]).encode()).hexdigest()


_cache.lowering_store(functools.partial(kept_lowerings.install, identity=kernel_identity))


def launch_digest() -> str | None:
    """The active launch's digest. Register it the first time a caller asks for it."""
    pending = _TRACING.get()
    if pending is None:
        return None
    if pending.digest is None:
        digest = _digest(pending.signature)
        launch = Launch(pending.identity, pending.op, pending.config, context=pending.context,
                        provenance=pending.provenance, shared=pending.shared_identity)
        with guarded():
            _LAUNCHES.setdefault(digest, launch)
        pending.digest = digest
    return pending.digest
