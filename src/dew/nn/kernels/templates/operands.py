"""Prepared operands (design §6, one protocol for every template): a tile in shared memory as the parts its
products take (`Parts`), and products issued on a family from such tiles or from register values, a register
operand staged first into its product's buffers, an fp32 one as its parts (`product.formed`), or taken in
registers where the family's products read them there (`Issuer`). The recurrence's products issue so; a
template's own parts move onto it."""

import functools
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol

import jax
import jax.numpy as jnp
from jax._src.state import types as state_types
from jax.experimental import pallas as pl

from dew.nn.kernels.templates import mosaic, product


class Issuing(Protocol):
    """What an `Issuer` reads of its call: the bundle its products issue by, whether they interpret, and
    whether a three-part product's terms of one order share an accumulator (`Family.apart`'s `grouped`)."""

    @property
    def family(self) -> mosaic.Family: ...

    @property
    def interpret(self) -> bool: ...

    @property
    def grouped_terms(self) -> bool: ...


def formed(call: Issuing, value: jax.Array, count: int) -> tuple[jax.Array, ...]:
    """`value` as the `count` parts its products take: its 16-bit parts where they are more than one
    (`Family.formed`, natively a pair an instruction), itself in one."""
    return call.family.formed(value, count, call.interpret) if count > 1 else (value,)


def staged(call: Issuing, value: jax.Array, buffers: Sequence[mosaic.Ref], *,
           before: Callable[[mosaic.Ref], None] | None = None) -> "Parts":
    """`value` staged once in shared memory as the parts its products take (`formed`), one a buffer of
    `buffers` (`Family.staged`), each after `before(buffer)` (an issuer's wait for the products in flight
    that may read it): an issuer's operands' staging (`Issuer._operand`)."""
    refs = []
    for part, buffer in zip(formed(call, value, len(buffers)), buffers, strict=True):
        if before is not None:
            before(buffer)
        refs.append(call.family.staged(part, buffer))
    return Parts(refs, value.dtype)


def staged_all(call: Issuing, operands: Sequence[tuple[jax.Array, Sequence[mosaic.Ref]]]) -> list["Parts"]:
    """Each value of `operands` staged in shared memory as the parts its products take, one a buffer of its
    `buffers` (`staged`'s), every part stored before any is published, all of them once
    (`Family.staged_together`)."""
    parts = [(formed(call, value, len(buffers)), buffers, value.dtype) for value, buffers in operands]
    with call.family.staged_together():
        for values, buffers, _ in parts:
            for part, buffer in zip(values, buffers, strict=True):
                call.family.staged(part, buffer)
    return [Parts(buffers, dtype) for _, buffers, dtype in parts]


def _in_memory(x) -> bool:
    """Whether operand `x` is a tile in shared memory already (`Parts`, or one read transposed), which its
    product reads staging nothing."""
    return isinstance(x, Parts) or (isinstance(x, product.Transposed) and _in_memory(x.value))


def _transposed(ref):
    """`ref.T`, or the stored block a view read as its transpose (its last transform `.transpose((1, 0))`)
    views."""
    transforms = ref.transforms if isinstance(ref, state_types.TransformedRef) else ()
    if transforms and isinstance(transforms[-1], state_types.TransposeTransform) and (
            transforms[-1].permutation == (1, 0)):
        return state_types.TransformedRef(ref.ref, transforms[:-1]) if transforms[:-1] else ref.ref
    return ref.T


class Parts:
    """A tile in shared memory as the 16-bit parts its products take (one, or an fp32 tile's three,
    `product.formed`), each a view of a stream's slot, and `dtype` the tile's own."""

    def __init__(self, refs, dtype):
        self.refs, self.dtype = tuple(refs), jnp.dtype(dtype)

    @property
    def shape(self) -> tuple:
        return self.refs[0].shape

    @property
    def T(self) -> "Parts":
        """Its transpose, each part's view: a part already read transposed gives back its stored block, so
        no view stacks two transposes, which Pallas TPU's interpreter cannot index
        (`mainloop_backward._coarse_read_issue`)."""
        return Parts((_transposed(ref) for ref in self.refs), self.dtype)

    def rows(self, start, count: int) -> "Parts":
        """Its rows `start` to `start + count`, each part's: a product of a block of them, the rest of the
        tile staged once for the others (KDA's pairs, a key sub-chunk's)."""
        return Parts((ref.at[pl.ds(start, count)] for ref in self.refs), self.dtype)

    def astype(self, dtype) -> "Parts":
        """The tile as `dtype`'s, which a product takes it as: its own dtype alone."""
        if jnp.dtype(dtype) != self.dtype:
            raise TypeError(f"a {self.dtype} tile in shared memory taken as {jnp.dtype(dtype)}")
        return self

    def value(self) -> jax.Array:
        """The tile in registers, in its dtype: its parts summed in fp32, exactly (`product.whole`)."""
        if len(self.refs) == 1:
            return self.refs[0][...]
        return product.whole([ref[...] for ref in self.refs])


class Issuer:
    """The algebra's products (`algebra.Issue`) on the call's family: an operand a `Parts` tile in shared
    memory, or a register value the family stages first (`staged`) into its product's `buffers` (by product
    name, a tile a part), an fp32 one as its parts, as many as its buffers (one, a cast to theirs). A product
    whose buffers are a list of such sets keeps each value it stages there for the products after it that
    take the same value, staging a new one into the set its last product read longest ago. A product whose
    buffers are a count takes a register left operand in that many parts as they are, staged nowhere, where
    the family's product takes its left operand in registers (`Family.register_products`: mma.sync's
    fragments, wgmma's register form). Operands of three parts issue the products whose parts' orders sum
    under three, smallest first; of two, under two. A scaled operand (`product.Scaled`) takes its product
    into an accumulator of its own, restored by the algebra's `restored(value, exponent)` (attention's
    exact power of two)."""

    def __init__(self, call: Issuing, buffers: dict | None = None, restored: Callable | None = None):
        self.call, self.buffers, self.restored = call, buffers or {}, restored
        # By product name: each set's value (held, so its identity stays its own) and its last use.
        self.held: dict = {}

    def _operand(self, x, name: str, other, use: Callable | None = None) -> tuple:
        """Stage only changed values. Report both reads of resident slots and writes to the group."""
        if callable(x):
            return self._operand(x(), name, other, use)
        if isinstance(x, Parts):
            if use is not None:
                for buffer in x.refs:
                    use(buffer, writing=False)
            return x.refs
        if isinstance(x, product.Transposed):
            return tuple(ref.T for ref in self._operand(x.value, name, other, use))
        if isinstance(x, product.Exact):
            return staged(self.call, x.value, self.buffers[f"{name}.exact"], before=use).refs
        buffers = self.buffers[name]
        if isinstance(buffers, list):
            held = self.held.setdefault(name, [[None, -1] for _ in buffers])
            uses = max(last for _, last in held) + 1
            for place, (value, _) in enumerate(held):
                if value is x:
                    held[place][1] = uses
                    if use is not None:
                        for buffer in buffers[place]:
                            use(buffer, writing=False)
                    return tuple(buffers[place])
            free = (place for place, (value, _) in enumerate(held) if value is not other)
            place = min(free, key=lambda place: held[place][1])
            held[place] = [x, uses]
            buffers = buffers[place]
        return staged(self.call, x, buffers, before=use).refs

    def _issue(self, entries: Iterable, acc, *, retired: bool = False):
        """One accumulator's products in issue order. Neither operand is in flight until both are
        staged. A wait made staging the right operand must not retire the new left operand."""
        family = self.call.family
        pending: set[int] = set()
        reading: set[int] = set()

        def use(buffer, *, writing=True):
            if writing and id(buffer) in pending:
                family.settled(0)
                pending.clear()
            reading.add(id(buffer))

        for entry in entries:
            if isinstance(entry, product.Blocks):
                acc = jax.lax.fori_loop(0, entry.count, functools.partial(self._block, entry),
                                        family.as_tile(acc))
                continue
            name, lhs, rhs = entry
            lhs = lhs() if callable(lhs) else lhs
            registered = self._registered(name, lhs)
            if registered is None:
                left = self._operand(lhs, name, rhs, use)
                right = self._operand(rhs, name, lhs, use)
                acc = family.issued(acc, left, right, self.call.interpret)
            else:
                (right,) = self._operand(rhs, name, lhs, use)
                acc = family.register_products(acc, registered, right)
            if retired:
                family.settled(0)
            else:
                pending.update(reading)
            reading.clear()
        return acc

    def summed(self, products: Iterable, shape: tuple[int, int] | None = None, *, retired: bool = False,
               into=None):
        """Issue unscaled products into one accumulator in order, staging each on demand. A scaled
        product needs a fresh accumulator for its exact power-of-two restoration. Start the next
        unscaled group separately to preserve fp32 addition order. A caller may supply a carried
        accumulator and retire each product before forming the next one."""
        entries = self._entries(products)
        first = next(entries)

        def scaled(entry: tuple | product.Blocks) -> tuple | None:
            if isinstance(entry, product.Blocks) or not isinstance(entry[1], product.Scaled):
                return None
            return entry

        if scaled(first) is not None:
            # A part formed in another product's accumulator scope would escape its trace.
            entries = iter(tuple(entries))
        if shape is None:
            lhs, rhs = (first.left(0), first.right(0)) if isinstance(first, product.Blocks) else first[1:]
            shape = (lhs.shape[0], rhs.shape[1])
        family = self.call.family

        def unscaled():
            nonlocal first
            while first is not None and scaled(first) is None:
                yield first
                first = next(entries, None)

        def group(entry: tuple | product.Blocks) -> jax.Array:
            nonlocal first
            if (single := scaled(entry)) is None:
                return family.summed(shape, functools.partial(self._issue, unscaled(), retired=retired))
            name, factor, right = single
            term = ((name, factor.value, right),)
            partial = family.summed(shape, functools.partial(self._issue, term, retired=retired))
            if self.restored is None:
                raise ValueError("a scaled operand's product needs the algebra's restore (`restored`)")
            first = next(entries, None)
            return self.restored(partial, factor.exponent)

        total = group(first) if into is None else self._issue(unscaled(), into, retired=retired)
        while first is not None:
            partial = group(first)
            total = (total + partial if into is None else
                     family.added_into(total, partial, self.call.interpret))
        return total

    def summed_together(self, groups: list) -> tuple[Callable[[], jax.Array], ...]:
        """Issue independent in-memory groups together. A group staging operands retires before
        the next one can overwrite them. Scaled, register and looped groups run at their reads."""
        entries = [list(self._entries(group)) for group in groups]
        shapes, staged = [], False
        for found in entries:
            for at, entry in enumerate(found):
                if (isinstance(entry, product.Blocks) or isinstance(entry[1], product.Scaled)
                        or (isinstance(self.buffers.get(entry[0]), int) and not _in_memory(entry[1]))):
                    return tuple(functools.partial(self.summed, group) for group in entries)
                _, lhs, rhs = entry
                if at == 0:
                    shapes.append((lhs.shape[0], rhs.shape[1]))
                staged |= not (_in_memory(lhs) and _in_memory(rhs))
        issues = tuple(functools.partial(self._issue, found) for found in entries)
        return self.call.family.summed_together(tuple(shapes), issues, apart=staged)

    def _entries(self, products: Iterable):
        """`products` as `summed` issues them: a `product.Blocks` it loops over as it is, more than one block
        of tiles in memory (`Parts`), or a traced count of them, on a family whose products read registers;
        any other as its blocks' products, one a block."""
        for entry in products:
            as_is = (not isinstance(entry, product.Blocks)
                     or ((not isinstance(entry.count, int) or entry.count > 1)
                         and self.call.family.operands_in_registers
                         and isinstance(entry.left(0), Parts) and isinstance(entry.right(0), Parts)))
            if as_is:
                yield entry
            else:
                yield from ((entry.name, entry.left(j), entry.right(j)) for j in range(entry.count))

    def _block(self, blocks: product.Blocks, j, acc):
        """`acc` with block `j`'s product of `blocks` issued onto it (`summed`'s loop)."""
        left, right = blocks.left(j), blocks.right(j)
        return self.call.family.issued(acc, left.refs, right.refs, self.call.interpret)

    def _registered(self, name: str, lhs) -> tuple | None:
        """`lhs`'s parts in registers where its product takes it there (its buffers a count, `Issuer`'s),
        else None."""
        count = self.buffers.get(name)
        if not isinstance(count, int):
            return None
        value = lhs() if callable(lhs) else lhs
        if not isinstance(value, jax.Array):
            # A shared tile (`Parts`), or an operand staged its own way (`product.Exact`, `Transposed`).
            return None
        return formed(self.call, value, count)

    @property
    def supports(self) -> bool:
        """Whether its products issue a support's terms alone (`supported`): its family's instructions each
        take a tile of their own (`Family.term_tile`, mma.sync's), natively (an interpreter's product is
        whole). A caller forms a support only where it does (`mainloop._solved`)."""
        return self.call.family.term_tile is not None and not self.call.interpret

    def supported(self, name: str, lhs, rhs, support: product.Support) -> jax.Array:
        """Skip zero terms only for a native issuer that can tile them independently."""
        return self._product(name, lhs, rhs, support if self.supports else None)

    def __call__(self, name: str, lhs, rhs) -> jax.Array:
        return self._product(name, lhs, rhs, None)

    def _product(self, name: str, lhs, rhs, support: product.Support | None) -> jax.Array:
        """Two parts can share one accumulator. Accurate three-part products sum apart, smallest
        first, so the tensor core's truncation cannot discard the last significant bit."""
        family, interpret = self.call.family, self.call.interpret
        shape = (lhs.shape[0], rhs.shape[1])
        if (registered := self._registered(name, lhs)) is not None:
            (right,) = self._operand(rhs, name, lhs)
            if len(registered) <= 2:
                return family.summed(shape, lambda acc: family.register_products(acc, registered, right))
            return functools.reduce(jnp.add, (family.registers_product(registered[i], right)
                                              for i, _ in product.terms(len(registered), 1)))
        left, right = self._operand(lhs, name, rhs), self._operand(rhs, name, lhs)
        if max(len(left), len(right)) <= 2:
            return family.summed(shape, lambda acc: family.issued(
                acc, left, right, interpret, support=support))
        return family.apart(shape, left, right, interpret, grouped=self.call.grouped_terms)

