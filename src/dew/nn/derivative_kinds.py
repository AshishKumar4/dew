"""What a marked span of a program is (`Kind`), read as an object, never a name, and the call primitive that
marks one (`marked_call_p`): to the algebra pass, a span it keeps (`Protected`), rewrites freely (`Algebra`,
`KernelGlue`, `Surrogate`) or ends a region at (`Activation`); to a kernel's count of its work, a walk's
step, a tile's visit, a streamed step, an issued product or a rare span (`templates.emission`).

A leaf: the kinds and the primitive alone, so a reader of a program's spans (the algebra's forms and normal
form, a kernel's count) reads them without `dew.nn.derivatives`, whose bindings declare the spans and
register the primitive's rules (`programs.register_call` there), and a derivation's code digest holds these
and not the declarations' (`dew._code`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from jax._src import core as jax_core
from jax._src.interpreters import partial_eval
from jax.extend.core import create_call_primitive

if TYPE_CHECKING:
    from dew.nn.derivatives import Statement


class FieldHook:
    """A hook whose call reads its class's code and its frozen dataclass fields alone, which its type
    promises by subclassing this: one rebuilt each call with equal fields (a softcap's `Capped`) shares its
    analysis by its class and fields (`tuning.held_key`). Any other callable keys by its identity, whatever
    its layout: a class's slots, constructor or init-only values may hold state its fields do not."""


@dataclasses.dataclass(frozen=True, eq=False)
class Protected:
    """A span the algebra pass keeps as it is: an error-free transform's (`dew.nn.precision`), whose
    residual a reassociation would cancel; or, where it names what it `computes`, one operation of Dew's
    in at least float32 and rounded once to its operand's dtype (`dew.nn.precision.logistic_value`, Dew's
    one logistic, `dew.nn.activations.logistic`), which the algebra's normal form reads as that operation
    (`dew.algebra.normal_form`), its arithmetic Dew's wherever it is fused. Every protected span bound with a
    derivative of its own is `declared` with that derivative's statement (`dew.nn.derivatives.bound_kind`,
    set there alone), so a reader of the span reaches its meaning (a typed replay's widening); a reader that
    takes one naming what it computes for its operation takes its derivative for the operation's only where
    the statement is the one Dew's own binding of it states (`dew.algebra.recognize`:
    `dew.nn.activations.LOGISTIC`). A declared span states its call's static arguments too (`statics`, each
    position and value, `dew.nn.derivatives.bound_span`), so a reader tracing the statement's meaning places
    them as the binder does. The kind is compared and hashed by what it computes and its statement (`key`),
    its statement by its own equality where it hashes, as a frozen statement does (the recognizer's
    logistic, `dew.algebra.recognize`, whatever numerics its call states), else as its identity states it;
    never by its statics, a call's own (its span's function holds them), nor by a hash a statement's
    callable lacks."""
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
        held = self.__dict__.get("keyed")
        if held is None:
            held = (self.computes, self.declared.key())
            object.__setattr__(self, "keyed", held)
        return held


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
    apart from every protected span compared by `Protected.key` (and from `dew.algebra.forms.WalkLaw`, which
    compares by its own fields, its class among them), so no trace of one stands for the other."""

    def key(self) -> tuple:
        return (Ordered, *super().key())


@dataclasses.dataclass(frozen=True)
class Surrogate:
    """A surrogate's bodies (`surrogate`): rewritten within, never related to autodiff's derivative of its
    forward."""


@dataclasses.dataclass(frozen=True)
class KernelGlue:
    """A kernel derivative's XLA around its launches: rewritten as any other math, its launches opaque. A
    launch the binder binds with a meaning (`dew.nn.derivatives.bind`, `Realization.launch`) carries that
    statement (`declared`), its call's statics and the call's layout (`layout(function, *arrays)`: any
    function, the meaning among them, called as the span calls its own over the span's arrays, its operand
    tree, keywords and constants placed: a call of tuples of sides and tables as a flat one), and the types
    of the arrays it was bound over (`operands`), so a reader of its span reaches the meaning its
    derivatives are XLA's of, and takes the span for it only where its operands are still those (a
    transformation's span, a batch's or a pruned one's, reads others); none is compared or hashed, so every
    such span keys as its function alone (a call's meaning made at each use keys no span apart). A launch's
    forward and its pullback are spans declared so too (`dew.nn.derivatives._launched`): the forward with
    the launch's statement, its value then whatever it saves; the pullback with a statement whose meaning is
    its meaning's reverse mode (the binder's wide pullback, whatever pullback the launch runs), at the
    forward's saved values and operands and the outputs' cotangent. A span whose call returns fewer results
    than its function holds the places of those it returns among the function's (`kept`: a span returns a
    value once and a saving rule's no operand it saves, `marked`; dead-code elimination drops a result no one
    reads, `_dropped`), None where it returns them all; one whose call reads fewer arrays than it was bound
    over, the places among `operands` of those it reads (`read`: dead-code elimination drops an operand its
    body never reads, a norm's pullback its input, whose type alone its reverse takes), None where it reads
    them all."""

    declared: Statement | None = dataclasses.field(default=None, compare=False)
    statics: tuple[tuple[int, object], ...] = dataclasses.field(default=(), compare=False)
    layout: Callable | None = dataclasses.field(default=None, compare=False)
    operands: tuple = dataclasses.field(default=(), compare=False)
    kept: tuple[int, ...] | None = dataclasses.field(default=None, compare=False)
    read: tuple[int, ...] | None = dataclasses.field(default=None, compare=False)
    hooked: Callable | None = dataclasses.field(default=None, compare=False)
    """A launch's pullback span's call with a hook on its first result before its store
    (`dew.nn.derivatives.Realization.hooked`), which the algebra pass fills; None for any other span."""
    formed: Callable | None = dataclasses.field(default=None, compare=False)
    """A launch's pullback span's call with its first operand formed in its pass from the values a row-local
    program reads (`dew.nn.derivatives.Realization.formed`), which the algebra pass fills; None for any
    other span."""
    hooked_operands: tuple[int, ...] = dataclasses.field(default=(0,), compare=False)
    """The operands whose cotangent its hook may take (`dew.nn.derivatives.Realization.hooked_operands`):
    the first, a product's matrix too, whose kernel gradient its launch forms."""
    hooked_scalars: tuple[int, ...] = dataclasses.field(default=(), compare=False)
    """The operands of `hooked_operands` whose hook takes a scalar as a side of no dimension
    (`Realization.hooked_scalars`); any other's takes a broadcast of one at its cotangent's shape."""
    hooked_parts: bool = dataclasses.field(default=False, compare=False)
    """Whether its hook on its first operand's collapsed cotangent may take every part of a tile of its rows
    at once (`Realization.hooked_parts`, `formed_rows.AtOnce`); any other hook takes a part's tile alone."""

    def given(self, types: Sequence) -> tuple[int, ...] | None:
        """The places among the arrays its span was bound over (`operands`) of a call's arrays of `types`:
        those it still reads (`read`); None where they are other types (a transformed span's: a batch's, a
        linearization's), whose call states nothing of its statement."""
        places = tuple(range(len(self.operands))) if self.read is None else self.read
        if len(places) != len(types) or not all(jax_core.typematch(own, self.operands[place])
                                                for own, place in zip(types, places, strict=True)):
            return None
        return places


def undeclared[K](kind: K) -> K | Protected | KernelGlue:
    """`kind`'s classification alone, every statement of its span's call dropped: a protected span's named
    operation (`computes`), statement and statics, a launch's statement, statics and layout. What a span is
    bound with once its body or its operands no longer hold what those state: one whose operands a lifted
    value leads (`dew.nn.derivatives.marked`), one a wide pullback widened (`dew.nn.widening`). A protected
    span of a kind of its own is a plain protected one so: a walk's law (`dew.algebra.forms.WalkLaw`) is
    stated of the operands it was bound over, which a widened body reads no more (row 15982: rebuilt bare,
    the law's kind raised)."""
    if isinstance(kind, Protected):
        return Protected()
    return KernelGlue() if isinstance(kind, KernelGlue) else kind


@dataclasses.dataclass(frozen=True)
class Algebra:
    """A derivative written only to restructure algebra, which the pass rewrites freely and the engine
    retires once it derives the form itself."""


@dataclasses.dataclass(frozen=True)
class WalkStep:
    """A kernel walk's step (`dew.nn.kernels.templates.mosaic.stepped`): its index through a marked call,
    which a count of the kernel's work by emission reads as one step (`templates.emission`), whatever loop
    or unrolled rotation holds it; inlined, it lowers to its index."""


class TileVisit:
    """A persistent kernel's visit of an output tile (`dew.nn.kernels.templates.persistent.tiled`): its
    counter through a marked call, which a count of the kernel's work by emission reads as one tile, a role's
    work in a trip of no walk step its tile's (`templates.emission`); inlined, it lowers to its counter."""


class Streamed:
    """A producer's load of one step of the stream its consumers share (`dew.nn.kernels.templates.rings.
    streamed`): its index through a marked call, which a count of the kernel's work by emission reads as one
    streamed step, a walking consumer's share of the steps its launch states (`templates.emission`); inlined,
    it lowers to its index."""


class Issued:
    """Whether a consumer's share of a tile issues its products (`Issuer.issued_unless` in
    `dew.nn.kernels.templates.mosaic`: none past its group's rows), through a marked call, which a count of
    the kernel's work by emission reads as the predicate its launch states the steps of
    (`cost.Stated.issued`): the work under it counted at those steps (`templates.emission`); inlined, it
    lowers to its value."""


@dataclasses.dataclass(frozen=True)
class Activation:
    """An activation's region (`dew.nn.activations`): `name`'s activation of its operand, or where `gated` a
    gated product's, the activation of its gate times its up projection, its operands gate then up. A gated
    one a fusion pass replays as a matmul's epilogue (`dew.algebra.fusion._activation`); either ends the
    algebra's region around it (`program.WITHIN`); inlined, it lowers to its body, Dew's arithmetic as it
    stands."""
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
class Taken:
    """A predicate its launch knows the share of its walk's steps it holds at (`share`: a walk's first step
    its store, the rest each an add into it, `(steps - 1) / steps`), through a marked call, which a count of
    the kernel's work by emission reads as that share of its arms, the arm it holds in at it and the other at
    the rest (`templates.emission`), where both were charged each step; its negation the rest; inlined, it
    lowers to its value."""

    share: float


class Rare:
    """A kernel's verdict a rare span of it runs by (a decided walk's second, where its rows' sums passed
    fp32's largest: `templates.after_walk.Decided`), through a marked call, which a count of the kernel's work
    by emission reads as its common value, False (`templates.emission`): its launch states its common walk's
    work, as a rare call's scaled launch states none; inlined, it lowers to its value."""


@dataclasses.dataclass(frozen=True)
class Quantized:
    """A block-scaled quantization's region (`dew.nn.kernels.formats`' `MxFp8.quantized`,
    `NvFp4Block.quantized`), whichever route its selector takes: its operand's `format` codes ('mxfp8',
    'nvfp4') and their scales, one each `block` values along its last axis or, `transposed`, along its rows
    (the codes in contraction order), its outputs the codes, then the scales (then NVFP4's tensor scale), its
    operands the values, then a supplied tensor scale where `scaled`, then a live-row bound where `masked`;
    its values first rounded in-register to the dtype `rounded` names where given (a wider master's values in
    the compute dtype, `precision.rounded_operand`'s, rounded where the quantization reads them); its scales
    written in the tcgen05 tile order a template product reads (`mosaic_sm100.scales_tiled`) where `tiled`.
    With `slices`, the indices of the successive residual quantizations each block stores, in order.
    A fusion pass takes it as a product's quantizing epilogue (`templates.gemm.quantized.quantize_stage`);
    inlined, it lowers to its body."""
    format: str
    block: int
    transposed: bool
    scaled: bool = False
    masked: bool = False
    rounded: str | None = None
    tiled: bool = False
    slices: tuple[int, ...] = ()


type Kind = (Protected | Surrogate | KernelGlue | Algebra | WalkStep | Streamed | TileVisit | Issued | Taken
             | Activation | Rare | Quantized | RowWeights)
"""What a marked span is, read as an object, never a name: to the algebra pass, or to a kernel's count."""


type TangentKind = Protected | KernelGlue | Algebra
"""The kinds a tangent rule is declared as (`declared_tangent`): a surrogate's forward mode is `surrogate`'s
alone, the one route whose rule reads the surrogate's own value."""


marked_call_p = create_call_primitive("marked_call")
"""A marked span: a call of its body's jaxpr (`call_jaxpr`) under its `kind`, whose JVP, linearization,
transpose, batching, partial evaluation, checkpointing and dead-code elimination are JAX's call primitive's,
each a marked call of the same kind (a declared launch's kind told the results it keeps, `_dropped`);
lowered by inlining its body, so it costs nothing compiled, inside a Pallas kernel's body too (Dew's JAX
build lowers a call primitive there as its body)."""

_calls_dropped = partial_eval.dce_rules[marked_call_p]


def _dropped(used_outputs: list[bool], live_inputs: list[bool], equation):
    """JAX's dead-code elimination of a marked call (its call primitive's), a declared launch's span told
    the places among its function's results of those it still returns (`KernelGlue.kept`) and among the
    arrays it was bound over of those it still reads (`KernelGlue.read`). A declared kind on a call of other
    results than it counts is a transformation's of its span (a JVP's, a partial evaluation's pieces, which
    JAX binds under the same kind), whose call states no statement: undeclared; one on a call of other
    operands than it counts keeps its places as they were, which no longer name its operands' (a reader
    takes its span only where they do)."""
    used_inputs, cleaned = _calls_dropped(used_outputs, live_inputs, equation)
    if cleaned is None:
        return used_inputs, cleaned
    params = dict(cleaned.params)
    changed = False
    if (settled := params.get("settled")) and not all(used_inputs):
        kept_indices = [idx for idx, used in enumerate(used_inputs) if used]
        remapped = tuple(new_i for new_i, old_i in enumerate(kept_indices) if old_i in settled)
        if remapped:
            params["settled"] = remapped
        else:
            params.pop("settled", None)
        changed = True
    kind = equation.params["kind"]
    if (isinstance(kind, KernelGlue) and kind.declared is not None
            and not (all(used_outputs) and all(used_inputs))):
        places = range(len(used_outputs)) if kind.kept is None else kind.kept
        if len(places) != len(used_outputs):
            params["kind"] = undeclared(kind)
        else:
            given = range(len(used_inputs)) if kind.read is None else kind.read
            params["kind"] = dataclasses.replace(
                kind, kept=kind.kept if all(used_outputs) else tuple(
                    place for place, used in zip(places, used_outputs, strict=True) if used),
                read=kind.read if all(used_inputs) or len(given) != len(used_inputs) else tuple(
                    place for place, used in zip(given, used_inputs, strict=True) if used))
        changed = True
    return used_inputs, cleaned.replace(params=params) if changed else cleaned


partial_eval.dce_rules[marked_call_p] = _dropped
