"""A run's numerics: its dtypes (`Dtypes`, the presets `DTYPE_PRESETS`), its matmul precision and forms
(`Numerics`, the presets `NUMERICS_PRESETS`), and its low-precision recipe (`LowPrecision`, FP8, MXFP8 and
NVFP4), with the roles a recipe takes its projections by (`projection_role`, `recipe_role`) and the
refusal a projection it cannot take raises (`refuse_recipe`). `dew.nn.precision` names each of these as
before they had a module of their own."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Sequence
from typing import Literal

import jax
import jax.numpy as jnp
from flax.typing import Dtype
from jax.typing import DTypeLike

from dew._cache import cached_hash


@cached_hash
@dataclasses.dataclass(frozen=True)
class Dtypes:
    """A run's dtypes, three as Flax casts them: the parameters' (its layers' `param_dtype`, and the
    optimizer's moments'), the compute's (their `dtype`) and the outputs' (the logits and losses a
    model returns). A source the run keeps frozen is stored as its checkpoint stores it, unless the
    parameters' dtype is narrower (`dew.config.RunConfig.source_keywords`)."""

    params: str = "float32"
    compute: str = "bfloat16"
    """bf16 by default, Lightning's bf16-mixed, where Flax computes in its parameters' float32: a run's
    matmuls run on the tensor cores' bf16 rate, its float32 masters and moments keep the update exact,
    and the float32 products a run needs say so (`exact_float32`); "32-true" computes in float32."""
    output: str = "float32"

    def __post_init__(self):
        for name in ("params", "compute", "output"):
            if not jnp.issubdtype(jnp.dtype(getattr(self, name)), jnp.floating):
                raise ValueError(f"a run's {name} dtype is a floating one, not {getattr(self, name)!r}")


def output_dtype(dtype: Dtype | None) -> jnp.dtype:
    """The dtype a model returns its outputs (its logits) in: its run's `Dtypes.output`
    (`dew.nn.kernels.generation.numerics`, float32 outside a run), never narrower than its compute
    `dtype` (None for Flax's float32), so a float64 truth's stay float64."""
    from dew.nn.kernels.generation import numerics

    return jnp.promote_types(numerics().dtypes.output, jnp.float32 if dtype is None else dtype)


DTYPE_PRESETS = {
    "bf16-mixed": Dtypes(),
    "32-true": Dtypes(compute="float32"),
    "bf16-true": Dtypes(params="bfloat16", output="bfloat16"),
    "16-mixed": Dtypes(compute="float16"),
}
"""The usual dtypes by Lightning's names: float32 parameters computing in bf16 by default, float32
throughout, bf16 throughout, and float16 compute over float32 parameters."""

PROJECTION_ROLES = ("mixer", "mlp", "experts", "router", "shared_gate")
"""The roles a model's projections play, which a low-precision recipe chooses among (`LowPrecision`): a
token mixer's (attention's queries, keys, values and output, a linear mixer's), a dense feed-forward's, the
routed experts', a router's scores, a shared expert's gate. A projection that plays none of them, a head's
or an embedding's, keeps the run's dtypes under every recipe."""

@cached_hash
@dataclasses.dataclass(frozen=True)
class DelayedScaling:
    """NVFP4's delayed activation tensor scaling (Transformer Engine's): each projection's rows quantized at
    the largest of the last `history` steps' largest magnitudes, which the run's state holds (`dense.
    NVFP4_HISTORY`, float32 `[history]` a projection) and hands each projection (`recipe_projection`'s
    `tensor_scale`): a scale known before the tensor is, so the product forming it may quantize it in its
    epilogue (row 12721)."""

    history: int = 16

    def __post_init__(self):
        if not isinstance(self.history, int) or isinstance(self.history, bool) or self.history < 1:
            raise ValueError(f"an amax history holds a whole number of steps, at least one, not "
                             f"{self.history!r}")


@cached_hash
@dataclasses.dataclass(frozen=True)
class LowPrecision:
    """A low-precision training recipe for a run's projections by role (row 2513): `recipe`, one of
    `dew.nn.kernels.projections.RECIPES` (the one declaration of the recipes: their projections, blocks and
    routes), which a run's numerics check where they take effect (`generation.run_precision`), multiplies
    the projections whose role is among `roles` (`PROJECTION_ROLES`), each where its widths take the
    recipe's blocks; every other product keeps the run's dtypes, the routers, norms, embeddings and heads
    among them, as every published low-precision recipe keeps them. `delayed`, NVFP4's activations' tensor
    scale taken from a history of them (`DelayedScaling`, opt-in, NVFP4 alone); None (the default) scales
    each tensor by its own largest magnitude, exactly, as it is quantized. A saved record stating the
    scaling apart (its `tensor_scaling` and `amax_history`) reads as the one value
    (`dew._records.RESHAPED`)."""

    recipe: str = "blockwise_fp8"
    roles: tuple[str, ...] = ("mixer", "mlp", "experts")
    delayed: DelayedScaling | None = None

    def __post_init__(self):
        object.__setattr__(self, "roles", tuple(self.roles))
        unknown = sorted(set(self.roles) - set(PROJECTION_ROLES))
        if unknown:
            raise ValueError(f"a recipe's roles are among {PROJECTION_ROLES}, not {unknown}")
        if self.delayed is not None:
            from dew.nn.kernels.projections import RECIPES

            if self.recipe not in RECIPES or not RECIPES[self.recipe].tensor_scaled:
                raise ValueError(f"delayed scaling requires a tensor scale, unavailable in {self.recipe!r}")


@contextlib.contextmanager
def projection_role(role: str):
    """Within the block, the projections a model traces play `role` (`PROJECTION_ROLES`), which the run's
    low-precision recipe reads (`recipe_role`): a block sets its mixer's and its feed-forward's, a mixture
    its router's and its experts', the innermost holding. JAX keys its trace caches on it
    (`dew._cache.PROJECTION_ROLE`), so a function jitted under one role traces again under another."""
    from dew import _cache

    if role not in PROJECTION_ROLES:
        raise ValueError(f"a projection's role is one of {PROJECTION_ROLES}, not {role!r}")
    with _cache.PROJECTION_ROLE(role):
        yield


def recipe_role() -> tuple[LowPrecision, str | None] | None:
    """The run's low-precision recipe and the role of the projection being traced (None for a projection of
    no role), or None where the run trains in no recipe (`Numerics.low_precision`)."""
    from dew import _cache
    from dew.nn.kernels.generation import numerics

    recipe = numerics().low_precision
    return None if recipe is None else (recipe, _cache.PROJECTION_ROLE.value)


class RecipeRefused(ValueError):
    """A projection the run's low-precision recipe takes by its role holds another owner's product
    (`refuse_recipe`)."""


def refuse_recipe(owner: str, depth: int, width: int) -> None:
    """Refuse a `depth` x `width` projection the run's low-precision recipe takes (`recipe_refusal`, the one
    decision: its role the recipe's, its widths whole blocks of the recipe's) whose product `owner` holds
    instead (a quantizer's product class, a wrapper's interception, an adapter's fused product), which would
    train it unquantized, silently: the recipe and a product wrapper compose nowhere yet. A projection the
    recipe leaves (a role it keeps, widths of no whole blocks) runs under the wrapper as without a recipe."""
    from dew.nn.kernels.projections import recipe_refusal

    held = recipe_role()
    if held is not None and recipe_refusal(depth, width) is None:
        raise RecipeRefused(f"the run's {held[0].recipe} recipe takes this {depth} x {width} {held[1]} "
                            f"projection, whose product {owner} holds: train it in the recipe or under the "
                            "wrapper, not both")


@cached_hash
@dataclasses.dataclass(frozen=True)
class Numerics:
    """A run's numerics, set once and recorded with it, which its model, optimizer and trainer read: its
    dtypes (`Dtypes`, which a model takes as Flax's `param_dtype` and `dtype` and its optimizer as its
    moments'; `DTYPE_PRESETS` names the usual ones by Lightning's names), the precision every product
    that states none multiplies at (JAX's own `jax_default_matmul_precision` level, or a
    `jax.lax.DotAlgorithmPreset`, which a record holds by its name), and each op's form, its kernels'
    fast or accurate arithmetic (`dew.nn.kernels.generation.run_precision`). A precision a call or a
    model states still wins, and determinism is a setting of its own. The default is bf16-mixed at
    JAX's default precision in the fast forms; `ACCURATE` names the scientific one
    (`NUMERICS_PRESETS`)."""

    dtypes: Dtypes = dataclasses.field(default_factory=Dtypes)
    matmul: str | jax.lax.DotAlgorithmPreset = "default"
    forms: Literal["fast", "accurate"] = "fast"
    low_precision: LowPrecision | None = None
    """The recipe the run's projections train in by role (`LowPrecision`), None for none."""
    loss_scaling: Literal["auto", "none", "dynamic"] = "auto"
    """How the loss is scaled before its gradient: "dynamic" by a scale that halves where a gradient
    overflows and grows where none has (`flax.training.dynamic_scale`), "none" not at all, "auto" dynamic
    where the run computes in float16, whose range a gradient overflows, else none (`scales_loss`)."""

    def __post_init__(self):
        if isinstance(self.dtypes, str):
            # A record or a flag names the usual dtypes by Lightning's name (`DTYPE_PRESETS`).
            if self.dtypes not in DTYPE_PRESETS:
                raise ValueError(f"a run's dtypes are a Dtypes record or one of {sorted(DTYPE_PRESETS)}, not "
                                 f"{self.dtypes!r}")
            object.__setattr__(self, "dtypes", DTYPE_PRESETS[self.dtypes])
        if isinstance(self.matmul, str) and self.matmul in jax.lax.DotAlgorithmPreset.__members__:
            # A record holds a preset by its name (`dew.registry.to_record`).
            object.__setattr__(self, "matmul", jax.lax.DotAlgorithmPreset[self.matmul])
        if not isinstance(self.matmul, jax.lax.DotAlgorithmPreset):
            # Any level JAX names, its aliases among them ('bfloat16', 'tensorfloat32', 'float32'), as JAX
            # reads it (row 15455: a table of three refused the rest).
            try:
                jax.lax.Precision(self.matmul)
            except ValueError as error:
                raise ValueError(f"a run's matmul precision is a level jax.default_matmul_precision names or "
                                 f"a jax.lax.DotAlgorithmPreset, not {self.matmul!r}") from error
        if self.forms not in ("fast", "accurate"):
            raise ValueError(f"a run's forms are fast or accurate, not {self.forms!r}")
        if self.loss_scaling not in ("auto", "none", "dynamic"):
            raise ValueError(f"a run's loss scaling is auto, none or dynamic, not {self.loss_scaling!r}")

    @property
    def accurate(self) -> bool:
        """Whether the run's forms are the accurate ones (`forms`): the arithmetic past the references' own (a
        recurrence's compensated decays and exact sums, its replayed adjoint, exact range proofs) is theirs
        alone; under the fast forms, the default, each sum is its reference's fp32 one, as fla's and
        mamba_ssm's kernels sum (docs/design/kernel-templates.md, fast by default)."""
        return self.forms == "accurate"

    def scales_loss(self, compute: str | None = None) -> bool:
        """Whether the run scales its loss dynamically (`loss_scaling`): stated, or "auto" where it computes
        in float16, `compute` where its model states its own compute dtype, else its dtypes'."""
        if self.loss_scaling == "auto":
            return jnp.dtype(self.dtypes.compute if compute is None else compute) == jnp.float16
        return self.loss_scaling == "dynamic"

    def drawn_dtype(self, drawn: Sequence[DTypeLike] = ()) -> str | None:
        """The dtype the run stores the parameters it draws fresh in (`dew.state.drawn_in`): its
        `dtypes.params`, or None where each module it trains draws its own in that already (`drawn`, the
        modules' `param_dtype`s, Flax's float32 where none is stated), which leaves a parameter a module
        keeps in a dtype of its own as it is."""
        held = jnp.dtype(self.dtypes.params)
        drawn_alike = all(jnp.dtype(dtype) == held for dtype in drawn or (jnp.float32,))
        return None if drawn_alike else self.dtypes.params


ACCURATE = Numerics(DTYPE_PRESETS["32-true"], matmul="highest", forms="accurate")
"""Accurate, scientific work at its cost: float32 throughout, every product that states no precision in
IEEE float32 and each op's accurate form."""

FP8 = Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision())
"""DeepSeek-V3's FP8 training on Hopper: bf16-mixed, the token mixers', dense feed-forwards' and routed
experts' projections in blockwise FP8 (`LowPrecision`), the routers, norms, embeddings and head in the run's
dtypes."""

MXFP8 = Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe="mxfp8"))
"""MXFP8 training (OCP MX): bf16-mixed, the token mixers', dense feed-forwards' and routed experts'
projections in MXFP8 (`LowPrecision`), the routers, norms, embeddings and head in the run's dtypes."""

NVFP4 = Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe="nvfp4"))
"""NVFP4 training: bf16-mixed, the token mixers', dense feed-forwards' and routed experts' projections in
NVFP4 (`LowPrecision`), the routers, norms, embeddings and head in the run's dtypes."""

NVFP4_SLICED = Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe="nvfp4_sliced"))
"""NVFP4 with one residual slice per operand. Each contraction includes both first-order corrections
in its fp32 accumulation, tripling its number of tensor-core products."""

NUMERICS_PRESETS = {"accurate": ACCURATE, "fp8": FP8, "mxfp8": MXFP8, "nvfp4": NVFP4,
                    "nvfp4_sliced": NVFP4_SLICED}
"""The named run numerics beside the default (`Numerics()`)."""


def numerics_of(given: Numerics | str) -> Numerics:
    """A run's numerics from what a flag, a record or a load names: a `Numerics` as it is, a preset's
    name (`NUMERICS_PRESETS`, "default" for `Numerics()`), or the usual dtypes' Lightning name
    (`DTYPE_PRESETS`) at the default precision and forms."""
    if isinstance(given, Numerics):
        return given
    if given == "default":
        return Numerics()
    if given in NUMERICS_PRESETS:
        return NUMERICS_PRESETS[given]
    if given in DTYPE_PRESETS:
        return Numerics(DTYPE_PRESETS[given])
    raise ValueError(f"a run's precision is a Numerics record, 'default', one of {sorted(NUMERICS_PRESETS)} "
                     f"or a dtype preset of {sorted(DTYPE_PRESETS)}, not {given!r}")
