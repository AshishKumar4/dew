"""The waits a warpgroup's dependent path runs through that no wait primitive of its own states
(`emission._Counting.waited` reads the ones that do): a synchronous warp product's result read by the program
(mma.sync's, `plgpu.mma`, waited where an equation reads it) and a shared-memory fence after the warpgroup's
stores (`plgpu.commit_smem`, of the bytes stored since the last, waited where an async product next reads
them: a restaged accumulator, the next product's operand), each a `cost.Chain` event priced
at the part's latencies (`GpuTarget.mma_latency`, `fence_latency`; REC-latencies-h100-e81d55e9: a product
of 64 rows by four warps 1.675 ns a column, a restaged warpgroup product's fence 47 ns and 5.2 ps a byte)."""

import copy
import dataclasses
from typing import Self

import jax.numpy as jnp
from jax._src import core as jax_core
from jax._src.pallas.mosaic_gpu import primitives as gpu
from jax._src.state import primitives as state

from dew.nn import programs
from dew.nn.kernels.templates import transfer_work
from dew.nn.kernels.templates.cost import Chain

WARPS = 4
"""A warpgroup's warps, along a synchronous product's rows where it states none (`plgpu.mma`'s `m_warps`)."""

ASYNC_PRODUCTS = frozenset({gpu.wgmma_ref_p, gpu.tcgen05_mma_p})
"""Products reading their operands from shared memory through the async proxy, after a fence of the
warpgroup's stores to them (`plgpu.commit_smem`)."""

IN_FLIGHT = 32
"""The most products a count holds unread (`Synchronous.pending`), its oldest dropped past them: a warp's
scoreboard holds far fewer in flight, and a product read no sooner waited out its latency in the work
between."""


def mma_columns(equation, values: list) -> float:
    """A synchronous product's columns as its dependent latency counts them (`Chain.mma_columns`): its `n`
    columns, each a step of 128 bytes of its depth (a 16-bit operand 64 deep), each a warp's 16 rows of
    them (`m_warps` along its rows, its rows bounded where its operands state a bound, `_mma`'s): the
    measured product's 64 rows by four warps one a column."""
    accumulator, left = equation.invars[0].aval, equation.invars[1].aval
    (m, n), k = accumulator.shape, left.shape[1]
    # Its warps along its rows as it states them, else a warpgroup's four along as many 16-row blocks.
    warps = equation.params.get("m_warps") or min(WARPS, max(1, m // 16))
    if len(values) > 3 and programs.integral_scalar(values[3]):
        m = min(m, max(0, -(-int(values[3]) // 16) * 16))
    return n * k * jnp.dtype(left.dtype).itemsize / 128 * max(1.0, m / warps / 16)


_STORES = ("stored", "refs")
"""The fields of `Synchronous` holding its stores since its last fence (`Synchronous.apart`)."""


def _frozen(value):
    """`value` as a key states it (`Synchronous.state`): a list as a tuple, a set as a frozenset, a dictionary
    as its items in their order, each part frozen alike."""
    if isinstance(value, list | tuple):
        return tuple(_frozen(each) for each in value)
    if isinstance(value, set | frozenset):
        return frozenset(_frozen(each) for each in value)
    if isinstance(value, dict):
        return tuple((key, _frozen(each)) for key, each in value.items())
    return value


@dataclasses.dataclass
class Synchronous:
    """A warpgroup's synchronous products issued and not yet read (`pending`: each one's result and
    columns, in issue order), the bytes it stored to shared memory and the refs it stored them to since its
    last fence (`stored`, `refs`), and its last fence not yet waited (`fenced`: its bytes and refs). An
    equation reading a product's result waits that product, the products before it complete by then in
    issue order. A product whose result its trip only carries waits no path here, its trip's work hiding
    it as a warpgroup product's waited a trip after it issued (`emission._Counting.waited`): a chain of
    products carried through a loop's accumulator, a trip each, prices none of their latency. A fence is
    waited where a product of the async proxy (a warpgroup MMA's, tcgen05's) next reads a ref it fenced,
    as the measured restaged product's: a fence before a store of the tile to global memory waits none of
    its path here."""

    pending: list[tuple[jax_core.Var, float]] = dataclasses.field(default_factory=list)
    stored: float = 0.0
    refs: set[jax_core.Var] = dataclasses.field(default_factory=set)
    fenced: tuple[float, frozenset] | None = None

    def copied(self) -> Self:
        """Its copy, each field's list, set or dictionary its own, so no two counts share one (a scan's count
        replayed, `scan_counts`)."""
        return type(self)(**{field.name: copy.copy(getattr(self, field.name))
                             for field in dataclasses.fields(self)})

    def state(self, *, stores: bool = True) -> tuple:
        """Every field as a key states it (`_frozen`: a list as a tuple, a set as a frozenset, a dictionary as
        its items); its stores since its last fence (`stored`, `refs`) left out where not `stores`: a count
        reading none of them (`apart`)."""
        return tuple(_frozen(getattr(self, field.name)) for field in dataclasses.fields(self)
                     if stores or field.name not in _STORES)

    def apart(self) -> Self:
        """Its stores since its last fence set aside, returned in a state of their own: its count's next
        stores counted from none, `joined` to them after."""
        aside = type(self)(stored=self.stored, refs=self.refs)
        self.stored, self.refs = 0.0, set()
        return aside

    def joined(self, earlier: "Synchronous") -> None:
        """`earlier`'s stores since its last fence beneath its own: a count's stores after what `apart` set
        aside, or a replayed count's after what its own count stored before it."""
        self.stored, self.refs = earlier.stored + self.stored, earlier.refs | self.refs

    def retired(self, defined: frozenset) -> None:
        """Its products whose results a body it ran defines (`defined`, its equations' outputs) dropped as the
        body ends: none read past it (a caller reads the body's outputs as its own equation's), so none is
        waited, and none is held to crowd out a product its caller will read (`IN_FLIGHT`)."""
        if self.pending:
            self.pending = [(product, columns) for product, columns in self.pending if product not in defined]

    def waited(self, equation, values: list) -> Chain | None:
        """The path's event `equation` waits on, None where none: a pending product it reads (the latest
        such), a fence whose refs its product reads; and what it issues past it, a product's result pending,
        a store's bytes and ref, or a fence of them."""
        primitive, chain = equation.primitive, None
        fencing = primitive in ASYNC_PRODUCTS and self.fenced is not None
        # Every equation of a count passes here: its reads only where something waits on them.
        reads = ({atom for atom in equation.invars if isinstance(atom, jax_core.Var)}
                 if self.pending or fencing else set())
        if self.pending:
            latest = next((at for at in range(len(self.pending) - 1, -1, -1) if self.pending[at][0] in reads),
                          None)
            if latest is not None:
                chain = Chain(mma_products=1, mma_columns=self.pending[latest][1])
                del self.pending[:latest + 1]
        if primitive is gpu.mma_p:
            self.pending = [*self.pending[1 - IN_FLIGHT:], (equation.outvars[0],
                                                            mma_columns(equation, values))]
        elif fencing and self.fenced is not None and reads & self.fenced[1]:
            # An async product reading a pending result too waits both, one after the other.
            fence = Chain(fences=1, fence_bytes=self.fenced[0])
            chain, self.fenced = fence if chain is None else chain.then(fence), None
        elif primitive is gpu.commit_smem_p and self.refs:
            held, refs = self.fenced or (0.0, frozenset())
            self.fenced = (held + self.stored, refs | frozenset(self.refs))
            self.stored, self.refs = 0.0, set()
        elif primitive in (state.swap_p, gpu.store_p) and transfer_work.staged(equation.invars[0]):
            stored = equation.invars[1].aval
            self.stored += float(stored.size * jnp.dtype(stored.dtype).itemsize)
            self.refs.add(equation.invars[0])
        return chain
