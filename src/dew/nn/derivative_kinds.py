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
from collections.abc import Callable, Hashable

from jax.extend.core import create_call_primitive


@dataclasses.dataclass(frozen=True)
class Protected:
    """A span the algebra pass keeps as it is: an error-free transform's (`dew.nn.precision`), whose
    residual a reassociation would cancel; or, where it names what it `computes`, one operation of Dew's
    in at least float32 and rounded once to its operand's dtype (`dew.nn.precision.logistic_value`, Dew's
    one logistic, `dew.nn.activations.logistic`), which the algebra's normal form reads as that operation
    (`dew.algebra.normal_form`), its arithmetic Dew's wherever it is fused. Such a span bound with a
    derivative of its own is `declared` with that derivative's statement (`dew.nn.derivatives.bound_kind`,
    set there alone), so a reader that takes the span for its operation takes its derivative for the
    operation's only where the statement is the one Dew's own binding of it states (`dew.algebra.recognize`:
    `dew.nn.activations.LOGISTIC`)."""
    computes: Callable | None = None
    declared: Hashable | None = None


def stated_operation(equation) -> Callable | None:
    """The operation a protected span states it computes (`Protected.computes`: Dew's one logistic its
    `precision.logistic_value`), None for any other equation: what the algebra's normal form reads such a
    span as, while a declaration traced inline keeps the span itself, Dew's arithmetic."""
    if equation.primitive is not marked_call_p:
        return None
    kind = equation.params["kind"]
    return kind.computes if isinstance(kind, Protected) else None


@dataclasses.dataclass(frozen=True)
class Surrogate:
    """A surrogate's bodies (`surrogate`): rewritten within, never related to autodiff's derivative of its
    forward."""


@dataclasses.dataclass(frozen=True)
class KernelGlue:
    """A kernel derivative's XLA around its launches: rewritten as any other math, its launches opaque."""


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


class Rare:
    """A kernel's verdict a rare span of it runs by (a decided walk's second, where its rows' sums passed
    fp32's largest: `templates.after_walk.Decided`), through a marked call, which a count of the kernel's work
    by emission reads as its common value, False (`templates.emission`): its launch states its common walk's
    work, as a rare call's scaled launch states none; inlined, it lowers to its value."""


type Kind = (Protected | Surrogate | KernelGlue | Algebra | WalkStep | Streamed | TileVisit | Issued
             | Activation | Rare)
"""What a marked span is, read as an object, never a name: to the algebra pass, or to a kernel's count."""


type TangentKind = Protected | KernelGlue | Algebra
"""The kinds a tangent rule is declared as (`declared_tangent`): a surrogate's forward mode is `surrogate`'s
alone, the one route whose rule reads the surrogate's own value."""


marked_call_p = create_call_primitive("marked_call")
"""A marked span: a call of its body's jaxpr (`call_jaxpr`) under its `kind`, whose JVP, linearization,
transpose, batching, partial evaluation and checkpointing are JAX's call primitive's, each a marked call of
the same kind; lowered by inlining its body, so it costs nothing compiled, inside a Pallas kernel's body too
(Dew's JAX build lowers a call primitive there as its body)."""
