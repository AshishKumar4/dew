"""The identity each kernel's name states in this process (`launch_names.named`): what the body a launch
traced under that name is traced from, which keys the lowerings and counts a run keeps of it
(`launch_names.kernel_identity`), and the pricing traces whose names yield to a
run's (`pricing`)."""

import contextlib
import contextvars
import dataclasses
import logging
import re
import threading
import weakref
from collections.abc import Collection
from typing import TYPE_CHECKING

from dew import _cache, _records
from dew._interrupts import interrupts_held

if TYPE_CHECKING:
    from dew.nn.kernels.options import PriceContext

_log = logging.getLogger("dew.kernels")

LAUNCH_SUFFIX = re.compile(r"__l([0-9a-f]{10})(?:__(\d+))?$")
"""The suffix a kernel's name carries within the launch that traced it (`named`): the digest of its identity
there, its launch's digest where the launch states no kernel's part (`tuning.KernelOp.emitted`)."""
INDEX_SUFFIX = re.compile(r"__(\d+)$")
"""An XLA uniquification suffix on a kernel name carrying no launch digest (`__<digits>`)."""


_BINDINGS: dict[int, dict] = {}
_BINDING_LOCK = threading.Lock()


def bind_caller(module, output, digest: str) -> None:
    """Attach a module-local site number to a call's debug location.

    JAX inlines cached Pallas lowerings by cloning the operation. Its location survives the
    clone, but the SSA value does not. The shared program key excludes locations entirely.
    Keep the caller digest private and release its table with the module.
    """
    from jax.extend.mlir import ir

    key = id(module)
    with interrupts_held(), _BINDING_LOCK:
        if key not in _BINDINGS:
            _BINDINGS[key] = {}
            weakref.finalize(module, _BINDINGS.pop, key)
        sites = _BINDINGS[key]
        index = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), len(sites))
        location = ir.Location.fused([output.owner.location], metadata=ir.DictAttr.get({"dew.site": index}))
        output.owner.location = location
        sites[location.attr] = digest


def caller(location, sites: dict) -> str | None:
    """Follow JAX's call-site and name wrappers back to the original kernel location."""
    from jax.extend.mlir import ir

    while isinstance(location, ir.NameLoc | ir.CallSiteLoc):
        location = location.child_loc if isinstance(location, ir.NameLoc) else location.callee
    return sites.get(location.attr)


def callers(lowered) -> dict:
    """The local bindings of this exact StableHLO module, including a cached lowering."""
    return _BINDINGS.get(id(lowered._lowering.stablehlo()), {})


def kernel_of(name: str) -> tuple[str, str | None, str | None]:
    """Separate a launch digest and XLA's optional uniquification suffix from its kernel name."""
    kernel = name
    if (launch := LAUNCH_SUFFIX.search(kernel)):
        return kernel[:launch.start()], launch.group(1), launch.group(2)
    if (index := INDEX_SUFFIX.search(kernel)):
        return kernel[:index.start()], None, index.group(1)
    return kernel, None, None


def native_kind(name: str, named: Collection[str] = ()) -> str | None:
    """Whose launch the device kernel `name` is: 'rime' by Rime's prefix, 'triton' by a launch's digest or, a
    Pallas-Triton kernel without one, by `named` listing it; None for one XLA compiled of its own fusions."""
    if name.startswith("rime_"):
        return "rime"
    return "triton" if LAUNCH_SUFFIX.search(name) is not None or kernel_of(name)[0] in named else None


def launch_name(kernel: str, launch: str | None, index: str | None = None) -> str:
    """`kernel`'s name carrying the digest `launch` (`LAUNCH_SUFFIX`) and optional XLA uniquification
    `index`, as is where None, `kernel_of`'s inverse: the lossless key a kernel's evidence goes by beside its
    launch (row 12014: written in report.py, read here)."""
    named = kernel if launch is None else f"{kernel}__l{launch}"
    return named if index is None else f"{named}__{index}"



_STATED: dict[str, tuple[str, frozenset[str] | None] | None] = {}
"""Each kernel name `launch_names.named` gave in this process, by that name: the full digest of all its body
is traced from (its launch's identity, the part of its config its emission reads, its form, its own name and
the portable state its launch was entered in, `launch_names._Pending.context`) and the modules of Dew's whose
code it runs (`refusals.Launch.provenance`). None for a name two kernels traced from other inputs took (the 40
bits of `refusals._digest` a name holds being shared), or one traced in a state no process can state: no
lowering or count of a kernel of that name is served or kept (`launch_names.kernel_identity`). Read and
written under `refusals._GUARD`."""

_PRICED: set[str] = set()
"""The names of `_STATED` whose identity a pricing trace stated (`pricing`), which a run's naming replaces."""

_PRICING: contextvars.ContextVar[bool] = _cache.untraced(
    contextvars.ContextVar("launch_pricing", default=False))
"""Whether the trace prices its launches (`pricing`): untraced, the program it makes the same either way."""

_FIRST_CONTEXTS: "dict[str, PriceContext | None]" = {}
"""Each kernel's name's first context, held where `_log` debugs alone (`_said_twice`)."""


def pricing() -> contextlib.AbstractContextManager[None]:
    """Within the block, a trace prices its launches (`launches.priced_trace`) and lowers none of their
    kernels: a name it gives states its identity only where no run's has (`state`), and a run's naming
    replaces it. A derivation pricing, meshless, the config a certification then named on its launch's mesh
    named each kernel from two contexts, every one kept by none: the 4B gated delta net's training launch,
    priced at its derived tiles, lowered all ten of its kernels unkeyed at each rung."""
    return _records.scoped(_PRICING, value=True)


def launched(name: str) -> bool:
    """Whether a launch named a kernel `name` in this process (`_STATED`), its identity stated or not. Read
    under `refusals._GUARD`."""
    return name in _STATED


def stated(name: str) -> tuple[str, frozenset[str] | None] | None:
    """The identity `name` states (`_STATED`), None where none does. Read under `refusals._GUARD`."""
    return _STATED.get(name)


def state(took: str, identity: tuple[str, frozenset[str] | None] | None,
          context: "PriceContext | None") -> None:
    """`took`'s `identity` (`_STATED`; None where no process can state it), named in `context`: a pricing
    trace's where no run's is (`pricing`), a run's replacing a pricing trace's; given from two contexts of
    runs, or of pricing traces, kept by none (`_said_twice`). Written under `refusals._GUARD`."""
    priced = _PRICING.get()
    if took in _STATED and priced != (took in _PRICED):
        if priced:
            return
        _PRICED.discard(took)
        _FIRST_CONTEXTS.pop(took, None)
        del _STATED[took]
    if priced:
        _PRICED.add(took)
    if _STATED.get(took, identity) not in (identity, None):
        _said_twice(took, context)
    elif _log.isEnabledFor(logging.DEBUG):
        _FIRST_CONTEXTS.setdefault(took, context)
    _STATED[took] = identity if _STATED.get(took, identity) == identity else None


def _said_twice(took: str, context: "PriceContext | None") -> None:
    """A kernel's name its launch gave from a second context, which no store keys from here on (its
    lowerings and counts made afresh at each call), logged with the parts of the two contexts that differ."""
    if not _log.isEnabledFor(logging.DEBUG):
        return
    first = _FIRST_CONTEXTS.get(took)
    if first is None or context is None:
        _log.debug("kernel %s named from two contexts, one unstated: kept by none", took)
        return
    # Each JAX state by its place and name (`options.price_states`: another library's contexts share one),
    # each other part whole: the first's and this one's, where they differ.
    pairs = [*((f"{at}:{name}", (before, after)) for at, ((name, before), (_, after))
               in enumerate(zip(first.jax_states, context.jax_states, strict=False))),
             *((field.name, (getattr(first, field.name), getattr(context, field.name)))
               for field in dataclasses.fields(context) if field.name != "jax_states")]
    _log.debug("kernel %s named from two contexts, kept by none: %s", took,
               {name: pair for name, pair in pairs if pair[0] != pair[1]})
