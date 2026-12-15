"""Dew's algebraic rewrite ruleset registry and check-1 qualification inventory (docs/design/algebra.md §6.4).

The authoritative rule definitions, ASTs, head patterns, and SMT-LIB2 proof obligations live in
Rust (`rime-algebra::rules`, queried via `_rime.algebra_rulesets_ast()`). This module binds the
pure-JAX check-1 oracle instances (`Drawn`, `Instance`), runtime-registered test rulesets
(`register`), and window-head/admissibility selectors (`admitted`, `firing`, `heads`, `window_depth`).
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import itertools
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Literal

import _rime
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from dew._cache import ALGEBRA, Same
from dew._rime.algebra import AlgebraNode, PatternVar, RuleSpec, Term
from dew.algebra import terms

FACTS = "facts"
"""Schedule name of the shape/dtype propagation ruleset in Rust `rime-algebra`."""

CONTRACTED = {"mul": "fmul", "add": "fadd", "sub": "fsub"}
"""Fused multiply-add operation tags priced as one FMA instruction."""

BOUND_AS = {contracted: name for name, contracted in CONTRACTED.items()}
"""Original operation symbol for each contracted FMA tag."""

type Draw = Callable[[int], tuple[jax.Array, ...]]
"""A rewrite's operands by seed."""


@dataclasses.dataclass(frozen=True)
class Drawn:
    """Draws of a rewrite's operands of `shapes` by seed for check-1 qualification."""

    shapes: tuple[tuple[int, ...], ...]
    scale: Callable[[np.random.Generator, tuple[int, ...], list[np.ndarray]], np.ndarray] | None = None
    dtype: DTypeLike = np.float32

    def _values(self, seed: int) -> list[np.ndarray]:
        rng = np.random.default_rng(seed)
        drawn: list[np.ndarray] = []
        for shape in self.shapes:
            drawn.append(
                np.asarray(
                    rng.standard_normal(shape) * 10.0 ** rng.uniform(-3, 3, shape)
                    if self.scale is None
                    else self.scale(rng, shape, drawn),
                    self.dtype,
                )
            )
        return drawn

    def __call__(self, seed: int) -> tuple[jax.Array, ...]:
        return tuple(jnp.asarray(value) for value in self._values(seed))

    def adversarial(self) -> Mapping[str, Draw]:
        """Adversarial draw families (docs/design/algebra.md §3)."""
        values = [index for index, shape in enumerate(self.shapes) if shape == self.shapes[0]]

        def changed(change: Callable[[int, np.ndarray, np.ndarray], np.ndarray]) -> Draw:
            def drawn(seed: int) -> tuple[jax.Array, ...]:
                operands = self._values(seed)
                first = operands[values[0]]
                for place, index in enumerate(values):
                    operands[index] = change(place, operands[index], first)
                return tuple(jnp.asarray(value) for value in operands)

            return drawn

        def zero_rows(_place: int, value: np.ndarray, _first: np.ndarray) -> np.ndarray:
            return np.where((np.arange(len(value)) % 2 == 0)[:, None], np.zeros((), value.dtype), value)

        def one_a_row(_place: int, value: np.ndarray, _first: np.ndarray) -> np.ndarray:
            kept = np.arange(value.shape[-1])[None, :] == (np.arange(len(value)) % value.shape[-1])[:, None]
            return np.where(kept, value, np.zeros((), value.dtype))

        families: dict[str, Draw] = {"rows of zero": changed(zero_rows), "one element a row": changed(one_a_row)}
        if len(values) > 1:
            families["cancelling operands"] = changed(
                lambda place, value, first: -first if place else value
            )
            families["near-equal operands"] = changed(
                lambda place, value, first: np.nextafter(first, np.float32(np.inf)) if place else value
            )
        return families


Instance = tuple[Callable, Callable, Drawn]
"""A rewrite written as JAX: left side, right side, and operand draw family."""

_CUSTOM_COUNTER = itertools.count(1)


@dataclasses.dataclass(frozen=True)
class RuleFamily:
    """One named rewrite family: its Rust AST or runtime `RuleSpec`s and its JAX check-1 oracle."""

    name: str
    rules: tuple[object, ...]
    instance: Instance


@dataclasses.dataclass(frozen=True)
class Rules:
    """A named ruleset backed by Rust `rime-algebra` (or runtime-declared custom rules)."""

    name: str
    rounding: Literal["exact", "reorders", "bounded"]
    ruleset: str
    receipt: str
    families: tuple[RuleFamily, ...] = ()
    dev: bool = False
    aid: bool = False
    egglog_source: str | None = None
    _rust_depth: int | None = None
    _rust_roots: frozenset[str] | None = None

    @property
    def instances(self) -> Mapping[str, Instance]:
        return {family.name: family.instance for family in self.families}

    @classmethod
    def declared(
        cls,
        name: str,
        rounding: Literal["exact", "reorders", "bounded"],
        families: tuple[RuleFamily, ...],
        receipt: str,
        *,
        dev: bool = False,
        aid: bool = False,
    ) -> Rules:
        """Declares a runtime ruleset from `dew._rime.algebra.RuleSpec` families."""
        egglog_id = f"custom_rs_{next(_CUSTOM_COUNTER)}"
        lines = [f"(ruleset {egglog_id})"]
        for family in families:
            for item in family.rules:
                if not isinstance(item, RuleSpec):
                    raise TypeError(f"runtime Rules.declared requires RuleSpec rules, got {item!r}")
                lines.append(item.to_egglog(egglog_id))
        return cls(
            name,
            rounding,
            egglog_id,
            receipt,
            families,
            dev=dev,
            aid=aid,
            egglog_source="\n".join(lines),
        )


_ROWS = Drawn(((64, 1024), (64, 1024), (64, 1024)))
_SCALED = Drawn(((64, 1024), (64,)))
_SMALL = Drawn(
    ((64, 1024),),
    scale=lambda rng, shape, _drawn: rng.uniform(-0.5, 0.5, shape) * 10.0 ** rng.uniform(-6, 0, shape),
)


def _half_normals(rng: np.random.Generator, shape: tuple[int, ...], _drawn: list[np.ndarray]) -> np.ndarray:
    magnitude = rng.integers(0x0400, 0x7C00, shape, dtype=np.uint16)
    sign = rng.integers(0, 2, shape, dtype=np.uint16) << 15
    return (sign | magnitude).view(np.float16)


_HALF_ROWS = Drawn(_ROWS.shapes, scale=_half_normals, dtype=jnp.float16)


def _fold(rng: np.random.Generator, shape: tuple[int, ...], drawn: list[np.ndarray]) -> np.ndarray:
    if not drawn:
        return rng.standard_normal(shape) * 4.0
    peak = drawn[0].max(-1, keepdims=True)
    return peak if len(drawn) == 1 else np.exp(drawn[0] - peak).sum(-1, keepdims=True)


_FOLDED = Drawn(((64, 1024), (64, 1), (64, 1)), scale=_fold)
_POSITIVE = Drawn(
    ((64, 1024), ()),
    scale=lambda rng, shape, _drawn: (
        rng.standard_normal(shape) * 10.0 ** rng.uniform(-3, 3, shape)
        if shape
        else np.exp(rng.standard_normal(shape))
    ),
)
_ROW_SCALED = Drawn(((64, 1024), (64,), (64, 1024)))
_REGROUPED = Drawn(
    ((64, 1024), (64, 1024), ()),
    scale=lambda rng, shape, _drawn: (
        rng.standard_normal(shape) * 10.0 ** rng.uniform(-3, 3, shape)
        if shape
        else np.exp(rng.standard_normal(shape))
    ),
)
_LOGISTIC = Drawn(((64, 1024),), scale=lambda rng, shape, _drawn: rng.standard_normal(shape) * 30.0)
_LOGITS = Drawn(((64, 1024), (64, 1024)), scale=lambda rng, shape, _drawn: rng.standard_normal(shape) * 5.0)
_NEAR = Drawn(
    ((64, 1024), (64, 1024), (64, 1024)),
    scale=lambda rng, shape, drawn: rng.standard_normal(shape) * (1e4 if not drawn else 1.0),
)
_CONTRACTED_SCALE = Drawn(
    ((64, 128), (1, 128), (32, 128)),
    scale=lambda rng, shape, _drawn: (
        rng.uniform(1.0, 1e3, shape) if shape[0] == 1 else rng.standard_normal(shape)
    ),
)
_PER_ROW = Drawn(
    ((64, 1024), (64, 1024), (64, 1)),
    scale=lambda rng, shape, _drawn: (
        rng.standard_normal(shape) if shape[-1] > 1 else rng.uniform(0.5, 2.0, shape)
    ),
)
_PER_ROW_DIVISORS = Drawn(
    ((64, 1024), (64, 1), (64, 1)),
    scale=lambda rng, shape, _drawn: (
        rng.standard_normal(shape) if shape[-1] > 1 else rng.uniform(0.5, 2.0, shape)
    ),
)
_NARROW = Drawn(((64, 4096),), dtype=jnp.bfloat16)
_FEW_STREAMS = Drawn(((64, 4), (1024, 4)), dtype=jnp.bfloat16)
_FLOORED = Drawn(
    ((64, 1024), (64, 1024)),
    scale=lambda rng, shape, drawn: (
        rng.standard_normal(shape) if not drawn else np.maximum(np.abs(rng.standard_normal(shape)), 1e-3)
    ),
)
_BROADCAST_FLOORED = Drawn(
    ((64, 1024), (64, 1)),
    scale=lambda rng, shape, drawn: (
        rng.standard_normal(shape) if not drawn else np.maximum(np.abs(rng.standard_normal(shape)), 1e-3)
    ),
)

# Pure-JAX check-1 qualification oracles keyed by (ruleset_name, family_name).
_FAMILY_ORACLES: Mapping[tuple[str, str], Instance] = {
    ("identities", "addition's commutativity"): (lambda x, y, _a: x + y, lambda x, y, _a: y + x, _ROWS),
    ("identities", "multiplication's commutativity"): (lambda x, y, _a: x * y, lambda x, y, _a: y * x, _ROWS),
    ("identities", "a product by one"): (lambda x, _y, _a: x * 1.0, lambda x, _y, _a: x, _ROWS),
    ("identities", "two float32 negations"): (
        lambda x, _y, _a: jax.lax.neg(jax.lax.neg(x)),
        lambda x, _y, _a: x,
        _ROWS,
    ),
    ("identities", "an exact widening round trip"): (
        lambda x, _y, _a: x.astype(jnp.float32).astype(x.dtype),
        lambda x, _y, _a: x,
        _HALF_ROWS,
    ),
    ("contracted", "a multiply an add reads"): (
        lambda x, y, scale: scale * x + y,
        lambda x, y, scale: scale * x + y,
        _ROWS,
    ),
    ("contracted", "a multiply a subtract reads"): (
        lambda x, y, scale: scale * x - y,
        lambda x, y, scale: scale * x - y,
        _ROWS,
    ),
    ("stable", "a sum's logarithm out of the exponent"): (
        lambda x, peak, total: jnp.exp(x - (peak + jnp.log(total))),
        lambda x, peak, total: jnp.exp(x - peak) / total,
        _FOLDED,
    ),
    ("stable", "the logarithm of one more"): (lambda x: jnp.log(1 + x), jnp.log1p, _SMALL),
    ("stable", "the logistic's complement"): (
        lambda x: 1 - 1 / (1 + jnp.exp(-x)),
        lambda x: 1 / (1 + jnp.exp(x)),
        _LOGISTIC,
    ),
    ("stable", "one less than the exponential"): (lambda x: jnp.exp(x) - 1, jnp.expm1, _SMALL),
    ("stable", "a logarithm of an exponential"): (
        lambda first, _second: jnp.log(jnp.exp(first)),
        lambda first, _second: first,
        _LOGITS,
    ),
    ("stable", "a logarithm of a quotient of exponentials"): (
        lambda first, second: jnp.log(jnp.exp(first) / jnp.exp(second)),
        lambda first, second: first - second,
        _LOGITS,
    ),
    ("stable", "a logarithm of a product of exponentials"): (
        lambda first, second: jnp.log(jnp.exp(first) * jnp.exp(second)),
        lambda first, second: first + second,
        _LOGITS,
    ),
    ("stable", "a difference of sums sharing a term"): (
        lambda x, y, other: (x + y) - (x + other),
        lambda _x, y, other: y - other,
        _NEAR,
    ),
    ("stable", "a sum less its own term"): (
        lambda x, y, _other: (x + y) - x,
        lambda _x, y, _other: y,
        _NEAR,
    ),
    ("stable", "a product's quotient as a product of a quotient"): (
        lambda first, second, denom: (first * second) / denom,
        lambda first, second, denom: first * (second / denom),
        _PER_ROW,
    ),
    ("stable", "a quotient by a product as two quotients"): (
        lambda first, second, denom: first / (second * denom),
        lambda first, second, denom: (first / second) / denom,
        _PER_ROW_DIVISORS,
    ),
    ("stable", "a scale along a contraction moved to the other operand"): (
        lambda x, scale, weight: jnp.dot(x * scale, weight.T),
        lambda x, scale, weight: jnp.dot(x, (weight * scale).T),
        _CONTRACTED_SCALE,
    ),
    ("stable", "a divisor along a contraction moved to the other operand"): (
        lambda x, scale, weight: jnp.dot(x / scale, weight.T),
        lambda x, scale, weight: jnp.dot(x, (weight / scale).T),
        _CONTRACTED_SCALE,
    ),
    ("stable", "a narrow float's sum added in float32"): (
        lambda x: jnp.sum(x, -1),
        lambda x: jnp.sum(x.astype(jnp.float32), -1).astype(x.dtype),
        _NARROW,
    ),
    ("stable", "a scalar factor regrouped within a product"): (
        lambda x, y, factor: (x * y) * factor,
        lambda x, y, factor: x * (y * factor),
        _REGROUPED,
    ),
    ("linear", "distributivity"): (
        lambda x, y, scale: scale * x + scale * y,
        lambda x, y, scale: scale * (x + y),
        _ROWS,
    ),
    ("linear", "a shared left operand out of two products"): (
        lambda x, y, left: jnp.dot(left, x.T) + jnp.dot(left, y.T),
        lambda x, y, left: jnp.dot(left, (x + y).T),
        _ROWS,
    ),
    ("linear", "a shared right operand out of two products"): (
        lambda x, y, right: jnp.dot(x, right.T) + jnp.dot(y, right.T),
        lambda x, y, right: jnp.dot(x + y, right.T),
        _ROWS,
    ),
    ("linear", "a row scalar out of a sum"): (
        lambda x, scale: jnp.sum(scale[:, None] * x, -1),
        lambda x, scale: scale * jnp.sum(x, -1),
        _SCALED,
    ),
    ("linear", "a row scale out of a product"): (
        lambda x, scale, y: jnp.dot(x * scale[:, None], y.T),
        lambda x, scale, y: jnp.dot(x, y.T) * scale[:, None],
        _ROW_SCALED,
    ),
    ("linear", "a column scale out of a product"): (
        lambda x, scale, y: jnp.dot(x, (y * scale[:, None]).T),
        lambda x, scale, y: jnp.dot(x, y.T) * scale[None, :],
        _ROW_SCALED,
    ),
    ("reuse", "a quotient by a value whose reciprocal the program holds"): (
        lambda num, denom: num / jnp.maximum(denom, 1e-3),
        lambda num, denom: num * (1 / jnp.maximum(denom, 1e-3)),
        _FLOORED,
    ),
    ("reuse", "a quotient by a broadcast divisor hoisted to a reciprocal product"): (
        lambda num, denom: num / denom,
        lambda num, denom: num * jax.lax.integer_pow(denom, -1),
        _BROADCAST_FLOORED,
    ),
    ("reuse", "a quotient by a root as a reciprocal root product"): (
        lambda num, rad: num / jnp.sqrt(rad),
        lambda num, rad: num * jax.lax.rsqrt(rad),
        _FLOORED,
    ),
    ("joined", "two counts along an axis"): (
        lambda x, y, cut: jnp.sum((x > cut).astype(x.dtype), -1) + jnp.sum((y > cut).astype(y.dtype), -1),
        lambda x, y, cut: jnp.sum((x > cut).astype(x.dtype) + (y > cut).astype(y.dtype), -1),
        _ROWS,
    ),
    ("summed", "a product of narrow floats as its float32 sums"): (
        lambda x, y: jax.lax.dot_general(x, y, (((1,), (1,)), ((), ()))),
        lambda x, y: jnp.sum(
            x.astype(jnp.float32)[:, None, :] * y.astype(jnp.float32)[None, :, :], axis=-1
        ).astype(x.dtype),
        _FEW_STREAMS,
    ),
    ("undifferentiated extrema", "a positive scale out of a maximum"): (
        lambda x, factor: jnp.max(x * factor, -1),
        lambda x, factor: jnp.max(x, -1) * factor,
        _POSITIVE,
    ),
    ("undifferentiated extrema", "a positive scale out of a minimum"): (
        lambda x, factor: jnp.min(x * factor, -1),
        lambda x, factor: jnp.min(x, -1) * factor,
        _POSITIVE,
    ),
}

_MEASURED = (
    "measured on four diffusion training steps (GH200) and on six GPU flows' training and decode "
    "programs and a DPO step (GH200 and A100): within each cell's A/A"
)
_RECEIPTS: Mapping[str, str] = {
    "identities": f"docs/design/algebra.md §1; {_MEASURED}",
    "contracted": f"docs/design/algebra.md §6.5; the scaled softmax's maximum, ledger 3721; {_MEASURED}",
    "stable": (
        "docs/design/algebra.md §1.5; the log-sum-exp fold; a dev-time set, each form it proposes "
        "measured from the float64 truth before it is taken (dew.algebra.error.choose)"
    ),
    "linear": (
        "docs/design/algebra.md §1; ledger 1308; measured on six GPU flows' training and decode "
        "programs (GH200 and A100): within each cell's A/A"
    ),
    "reuse": (
        "docs/design/algebra.md §1.4; guarded reciprocal reuse; measured on GH200 diffusion training "
        "(row 9777); dev-only"
    ),
    "joined": (
        "docs/design/algebra.md §1; ledger 1308; a survey of the rule sets: it changes no shipped "
        "program, and the pass runs slower without it"
    ),
    "summed": (
        "a hyper-connections step's mix of four streams padded by CublasPadForGemms; as its float32 "
        "sums, one fusion reading the streams once"
    ),
    "undifferentiated extrema": (
        "docs/design/algebra.md §1; a logit that feeds only its row's maximum takes no scaling "
        "multiply; values bit-identical (tests/test_attention_derived.py)"
    ),
}

_OP_TO_CONSTRUCTOR: Mapping[str, str] = {op: name for name, op in Term._CONSTRUCTOR_OPS.items()}

RULES: dict[str, Rules] = {}
_HEAD_PATTERNS: dict[str, set[tuple[tuple[str, int], ...]]] = {}
_DEV_PATTERNS: dict[str, dict[str, set[tuple[tuple[str, int], ...]]]] = {}
_DEPTHS: dict[str, int] = {}
_ROOTS: dict[str, frozenset[str]] = {}


def _spoken_node(pattern: object) -> str | None:
    if not isinstance(pattern, AlgebraNode) or isinstance(pattern, PatternVar):
        return None
    ctor = _OP_TO_CONSTRUCTOR.get(pattern.op)
    if ctor is None:
        return None
    named = pattern.args[1] if len(pattern.args) > 1 and isinstance(pattern.args[1], str) else None
    return terms.written_as(ctor, named)


def _node_depth(pattern: object) -> int:
    if not isinstance(pattern, AlgebraNode) or isinstance(pattern, PatternVar):
        return 0
    if _spoken_node(pattern) is None:
        return 0
    return 1 + max((_node_depth(arg) for arg in pattern.args), default=0)


def _node_head(written: RuleSpec) -> tuple[str, tuple[str, ...]] | None:
    left = written.left_side()
    if not isinstance(left, AlgebraNode) or isinstance(left, PatternVar):
        return None
    root = _spoken_node(left)
    if root is None:
        return None
    made = tuple(sorted(sym for arg in left.args if (sym := _spoken_node(arg)) is not None))
    return root, made


def window_depth(*, post_ad: bool = False) -> int:
    """How deep a window reaches from a rule's head, in operations."""
    enabled = ALGEBRA.value.dev if post_ad else ()
    return max((depth for name, depth in _DEPTHS.items() if not RULES[name].dev or name in enabled), default=1)


def register(ruleset: Rules) -> None:
    """Add a ruleset to `RULES` and index its window head patterns and depth."""
    if ruleset.name in RULES:
        raise ValueError(f"a rule set named {ruleset.name!r} is registered already")
    if not ruleset.families:
        raise ValueError(f"the rule set {ruleset.name!r} declares no rewrites to qualify it by")
    if ruleset._rust_roots is not None:
        RULES[ruleset.name] = ruleset
        _ROOTS[ruleset.name] = ruleset._rust_roots
        if not ruleset.aid and ruleset._rust_depth is not None:
            _DEPTHS[ruleset.name] = max(1, ruleset._rust_depth)
        patterns = _rime.algebra_root_patterns([ruleset.name])
        if ruleset.dev:
            _DEV_PATTERNS[ruleset.name] = {
                root: {tuple((str(sym), int(cnt)) for sym, cnt in pat) for pat in pats}
                for root, pats in patterns.items()
            }
        elif not ruleset.aid:
            for root, pats in patterns.items():
                _HEAD_PATTERNS.setdefault(root, set()).update(
                    tuple((str(sym), int(cnt)) for sym, cnt in pat) for pat in pats
                )
        return

    found = (
        []
        if ruleset.aid or ruleset.dev
        else [(family.name, _node_head(written)) for family in ruleset.families for written in family.rules]
    )
    headless = [name for name, head in found if head is None]
    if headless:
        raise ValueError(
            f"the rule set {ruleset.name!r}: the left side of {headless} heads at no operation "
            "of the language, so no window of a program opens for it"
        )
    RULES[ruleset.name] = ruleset
    all_heads = [
        head
        for family in ruleset.families
        for written in family.rules
        if isinstance(written, RuleSpec) and (head := _node_head(written)) is not None
    ]
    _ROOTS[ruleset.name] = frozenset(head[0] for head in all_heads)
    if not ruleset.aid:
        _DEPTHS[ruleset.name] = max(
            (
                _node_depth(written.left_side())
                for family in ruleset.families
                for written in family.rules
                if isinstance(written, RuleSpec)
            ),
            default=1,
        )
    for root, made in (head for _, head in found if head is not None):
        _HEAD_PATTERNS.setdefault(root, set()).add(tuple(sorted(collections.Counter(made).items())))
    if ruleset.dev:
        dev_patterns: dict[str, set[tuple[tuple[str, int], ...]]] = {}
        for root, made in all_heads:
            dev_patterns.setdefault(root, set()).add(tuple(sorted(collections.Counter(made).items())))
        _DEV_PATTERNS[ruleset.name] = dev_patterns


def _load_sourced_rulesets() -> Rules:
    """Hydrates registered program-pass sets and `UNDIFFERENTIATED` directly from Rust `rime-algebra`."""
    undiff: Rules | None = None
    for spec in _rime.algebra_rulesets_ast():
        name = str(spec["name"])
        if name in ("carrying", "carried"):
            continue
        rounding = str(spec["rounding"])
        if rounding not in ("exact", "reorders", "bounded"):
            raise ValueError(f"unexpected rounding class {rounding!r} for ruleset {name!r}")
        families = tuple(
            RuleFamily(
                str(fam["name"]),
                tuple(fam["rules"]),
                _FAMILY_ORACLES[(name, str(fam["name"]))],
            )
            for fam in spec["families"]
        )
        built = Rules(
            name=name,
            rounding=rounding,
            ruleset=str(spec["egglog_id"]),
            receipt=_RECEIPTS[name],
            families=families,
            dev=bool(spec["dev"]),
            aid=bool(spec["aid"]),
            egglog_source=None,
            _rust_depth=int(spec["max_lhs_depth"]),
            _rust_roots=frozenset(str(root) for root in spec["root_primitives"]),
        )
        if name == "undifferentiated extrema":
            undiff = built
        else:
            register(built)
    if undiff is None:
        raise RuntimeError("Rust rime-algebra missing 'undifferentiated extrema' ruleset")
    return undiff


UNDIFFERENTIATED = _load_sourced_rulesets()
_SOURCED: dict[str, Rules] = {**RULES, UNDIFFERENTIATED.name: UNDIFFERENTIATED}


def head_primitives(*, post_ad: bool = False) -> frozenset[str]:
    """Operation symbols where any active registered rule's left side heads."""
    enabled = ALGEBRA.value.dev if post_ad else ()
    if not enabled:
        return frozenset(_HEAD_PATTERNS)
    return frozenset(_HEAD_PATTERNS).union(*(_DEV_PATTERNS.get(name, ()) for name in enabled))


def _matches_head(
    patterns: set[tuple[tuple[str, int], ...]],
    operands: Sequence[str | None],
    *,
    bare: bool = True,
) -> bool:
    for needed in patterns:
        if (needed or bare) and all(operands.count(symbol) >= count for symbol, count in needed):
            return True
    return False


def heads(
    primitive: str,
    operands: Sequence[str | None],
    *,
    post_ad: bool = False,
    held_reciprocal: bool = False,
) -> bool:
    """Whether an equation binding `primitive` over `operands` opens an algebra rewrite window."""
    if (patterns := _HEAD_PATTERNS.get(primitive)) and _matches_head(patterns, operands):
        return True
    enabled = ALGEBRA.value.dev if post_ad else ()
    if not enabled:
        return False
    return any(
        _matches_head(
            dev_patterns, operands, bare=name != "reuse" or primitive != "div" or held_reciprocal
        )
        for name in enabled
        if (dev_patterns := _DEV_PATTERNS.get(name, {}).get(primitive))
    )


def reorderable(proof: terms.Analysis) -> bool:
    """A nonliteral variable with a bound can justify a reordered intermediate."""
    return any(bound is not None for bound in proof.held.values())


@contextlib.contextmanager
def enabling_dev(*names: str) -> Iterator[None]:
    """Enable named cost-qualified dev-time rulesets on the compile point's post-AD program."""
    invalid = [
        name for name in names if name not in RULES or not RULES[name].dev or RULES[name].rounding == "bounded"
    ]
    if invalid:
        raise ValueError(f"not cost-qualified dev-time rule sets: {invalid}")
    with ALGEBRA(dataclasses.replace(ALGEBRA.value, dev=ALGEBRA.value.dev | frozenset(names))):
        yield


def admitted(accurate: bool, *, dev: bool = False, post_ad: bool = False) -> tuple[Rules, ...]:
    """The numerics' admitted rule sets, minus sets excluded by `ALGEBRA.value.without`."""
    enabled = ALGEBRA.value.dev if post_ad else ()
    return tuple(
        group
        for group in RULES.values()
        if (dev or not group.dev or group.name in enabled)
        and (dev or not accurate or group.rounding == "exact")
        and admits(group)
    )


def admits(sets: Rules) -> bool:
    return sets.name not in ALGEBRA.value.without


def admitted_key(accurate: bool, *, post_ad: bool = False) -> tuple[str | Same, ...]:
    sets = admitted(accurate, post_ad=post_ad)
    return tuple(group.name for group in sets) if sourced(sets) else tuple(map(Same, sets))


def firing(sets: tuple[Rules, ...], proof: terms.Analysis) -> tuple[Rules, ...]:
    """The sets of `sets` that may change `proof`'s region."""
    if reorderable(proof):
        return sets
    held = {operation.symbol for _, operation in proof.equations if operation is not None}
    exact = tuple(
        group
        for group in sets
        if group.rounding == "exact" and (group.aid or _ROOTS[group.name] & held)
    )
    return () if all(group.aid for group in exact) else exact


def instances() -> Mapping[str, Instance]:
    """Every qualified rule written as JAX, keyed by `'<ruleset>: <family>'`."""
    return {
        f"{group.name}: {name}": instance
        for group in qualified().values()
        for name, instance in group.instances.items()
    }


def qualified() -> Mapping[str, Rules]:
    """Every sourced rule set (`RULES` + `UNDIFFERENTIATED`)."""
    return _SOURCED


def sourced(admitted_sets: Sequence[Rules]) -> bool:
    """Whether every set in `admitted_sets` is a sourced Rust ruleset."""
    return all(_SOURCED.get(group.name) is group for group in admitted_sets)
