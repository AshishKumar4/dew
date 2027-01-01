"""What a marked span of a program is (`Kind`), read as an object, never a name, and the call primitive that
marks one (`marked_call_p`): to the algebra, a span it keeps (`Protected`), rewrites freely (`Algebra`,
`KernelGlue`, `Surrogate`) or ends a region at (`Activation`).

A leaf: the kinds and the primitive alone, so a reader of a program's spans (the algebra's forms and normal
form) reads them without `dew.nn.derivatives`, whose bindings declare the spans and
register the primitive's rules (`programs.register_call` there), and a derivation's code digest holds these
and not the declarations' (`dew._code`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING

from jax.extend.core import create_call_primitive

from dew._cache import IdentityCache

if TYPE_CHECKING:
    from dew.nn.derivatives import Statement


class FieldHook:
    """A hook whose call reads its class's code and its frozen dataclass fields alone, which its type
    promises by subclassing this: one rebuilt each call with equal fields (`dew.nn.norms.RowNorm`) shares its
    analysis by its class and fields (`value_json.held_key`). Any other callable keys by its identity,
    whatever its layout: a class's slots, constructor or init-only values may hold state its fields do not."""


@dataclasses.dataclass(frozen=True, eq=False)
class Protected:
    """A span the algebra keeps as it is: an error-free transform's (`dew.nn.precision`), whose residual a
    reassociation would cancel; or, where it names what it `computes`, one operation of Dew's in at least
    float32 and rounded once to its operand's dtype (`dew.nn.precision.logistic_value`, Dew's one logistic,
    `dew.nn.activations.logistic`), its arithmetic Dew's wherever it is fused. Every protected span bound with
    a derivative of its own is `declared` with that derivative's statement (`dew.nn.derivatives.bound_kind`,
    set there alone), so a reader of the span reaches its meaning (a typed replay's widening); a reader that
    takes one naming what it computes for its operation takes its derivative for the operation's only where
    the statement is the one Dew's own binding of it states (`dew.nn.activations.LOGISTIC`). A declared span
    states its call's static arguments too (`statics`, each position and value,
    `dew.nn.derivatives.bound_span`), so a reader tracing the statement's meaning places them as the binder
    does. The kind is compared and hashed by what it computes and its statement (`key`), its statement by its
    own equality where it hashes, as a frozen statement does (Dew's logistic, whatever numerics its call
    states), else as its identity states it; never by its statics, a call's own (its span's function holds
    them), nor by a hash a statement's callable lacks."""
    computes: Callable | None = None
    declared: Statement | None = None
    statics: tuple[tuple[int, object], ...] = ()

    def __eq__(self, other) -> bool:
        return isinstance(other, Protected) and self.key() == other.key()

    def __hash__(self) -> int:
        return hash(self.key())

    def key(self) -> tuple:
        """What the kind is compared and hashed by: what it `computes` and its statement's key,
        read once a kind at its first comparison."""
        if self.declared is None:
            return (self.computes,)
        declared = self.declared
        return _PROTECTED_KEYS.get_or_set(self, lambda: (self.computes, declared.key()))


_PROTECTED_KEYS: IdentityCache[Protected, tuple] = IdentityCache()


def stated_operation(equation) -> Callable | None:
    """The operation a protected span states it computes (`Protected.computes`: Dew's one logistic its
    `precision.logistic_value`), None for any other equation: what the algebra's normal form reads such a
    span as, while a declaration traced inline keeps the span itself, Dew's arithmetic."""
    if equation.primitive is not marked_call_p:
        return None
    kind = equation.params["kind"]
    return kind.computes if isinstance(kind, Protected) else None


@dataclasses.dataclass(frozen=True, eq=False)
class Ordered(Protected):
    """A protected span whose value is its operands as they are and whose derivative orders their cotangents
    alone (`dew.nn.derivatives.formed_together`): a reader of a program follows a value through it as
    through a call of the identity (`dew.nn.programs.formed_outputs`). Compared and hashed by its own key,
    apart from every protected span compared by `Protected.key`, so no trace of one stands for the other."""

    def key(self) -> tuple:
        return (Ordered, *super().key())


@dataclasses.dataclass(frozen=True)
class Surrogate:
    """A surrogate's bodies (`surrogate`): rewritten within, never related to autodiff's derivative of its
    forward."""


@dataclasses.dataclass(frozen=True)
class KernelGlue:
    """A kernel derivative's XLA around its launches: rewritten as any other math, its launches opaque."""


def undeclared[K](kind: K) -> K | Protected | KernelGlue:
    """`kind`'s classification alone, every statement of its span's call dropped: a protected span's named
    operation (`computes`), statement and statics. What a span is
    bound with once its body or its operands no longer hold what those state: one whose operands a lifted
    value leads (`dew.nn.derivatives.marked`), one a wide pullback widened (`dew.nn.widening`). A protected
    span of a kind of its own is a plain protected one so: its kind is stated of the operands it was bound
    over, which a widened body reads no more (row 15982: rebuilt bare, its kind raised)."""
    return Protected() if isinstance(kind, Protected) else kind


@dataclasses.dataclass(frozen=True)
class Algebra:
    """A derivative written only to restructure algebra, which the algebra rewrites freely and the engine
    retires once it derives the form itself."""


@dataclasses.dataclass(frozen=True)
class Activation:
    """An activation's region (`dew.nn.activations`): `name`'s activation of its operand, or where `gated` a
    gated product's, the activation of its gate times its up projection, its operands gate then up. Inlined,
    it lowers to its body, Dew's arithmetic as it stands."""
    name: str
    gated: bool


@dataclasses.dataclass(frozen=True)
class RowWeights:
    """A row operation's call as a reads analysis traces it (`dew.nn.weighed_rows.rows_weighed_first`, under
    `dew._cache.READS_TRACED`): its operands at `weights` (by position) are weights every implementation
    reads whole beside each device's rows (a norm's scale), which its map takes typed reduced where a
    gathered loop's region holds them so; a reader of which values meet which (`dew.nn.programs.mixed_reads`)
    takes them as mixing nothing within it. Inlined, it lowers to its body."""

    weights: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class Quantized:
    """A block-scaled quantization's region (`dew.nn.kernels.formats`' `MxFp8.quantized`,
    `NvFp4Block.quantized`), whichever route its selector takes: its operand's `format` codes ('mxfp8',
    'nvfp4') and their scales, one each `block` values along its last axis or, `transposed`, along its rows
    (the codes in contraction order), its outputs the codes, then the scales (then NVFP4's tensor scale), its
    operands the values, then a supplied tensor scale where `scaled`, then a live-row bound where `masked`;
    its values first rounded in-register to the dtype `rounded` names where given (a wider master's values in
    the compute dtype, `precision.rounded_operand`'s, rounded where the quantization reads them); its scales
    written in the tcgen05 tile order a template product reads (`formats.scales_tiled`) where `tiled`.
    With `slices`, the indices of the successive residual quantizations each block stores, in order.
    Inlined, it lowers to its body."""
    format: str
    block: int
    transposed: bool
    scaled: bool = False
    masked: bool = False
    rounded: str | None = None
    tiled: bool = False
    slices: tuple[int, ...] = ()


type Kind = Protected | Surrogate | KernelGlue | Algebra | Activation | Quantized | RowWeights
"""What a marked span is, read as an object, never a name."""


type TangentKind = Protected | KernelGlue | Algebra
"""The kinds a tangent rule is declared as (`declared_tangent`): a surrogate's forward mode is `surrogate`'s
alone, the one route whose rule reads the surrogate's own value."""


marked_call_p = create_call_primitive("marked_call")
"""A marked span: a call of its body's jaxpr (`call_jaxpr`) under its `kind`, whose JVP, linearization,
transpose, batching, partial evaluation, checkpointing and dead-code elimination are JAX's call primitive's,
each a marked call of the same kind; lowered by inlining its body, so it costs nothing compiled, inside a
Pallas kernel's body too (Dew's JAX build lowers a call primitive there as its body)."""

