"""The LM head's GEMM-fused linear cross-entropy on Rime's launches (`rime.linear_ce` and its merge, row
6103): each vocabulary tile's row terms (its maximum, its exponentials' sum against it, its target's logit,
that sum without the target, and its first column at its maximum where a prediction is asked) formed from
the product's accumulators, never the `[tokens, vocab]` logits written, or written once beside their terms
where a backward or a distillation reads them again (`head_terms`); and a plain bf16 head's gradients at a
vocabulary tile through Rime's GEMMs, its logits' cotangent formed in the first product's epilogue
(`head_tile_gradients`). The loss's selector (`LINEAR_CE_OP`) takes Rime's launches where they take the head,
else `dew.objectives.lm.chunked`'s chunked XLA program runs it."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn import categorical
from dew.nn.derivative_kinds import FieldHook
from dew.nn.kernels import gemm, generation, hooks, selection
from dew.nn.kernels.gemm import _abstract
from dew.nn.precision import exact_products

BF16_HEAD = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
"""A bf16 head's algorithm (`chunked.BF16`), whose every logit rounds to bf16."""


@dataclasses.dataclass(frozen=True)
class HeadForm:
    """A head as `LINEAR_CE_OP` reads it beyond its operands and precision, which every caller states: whether
    it excludes a column, tempers its logits, scales or biases its columns or caps its logits, and whether
    its rows' first term is their target's logit picked apart from their loss (`picked`: a vocabulary shard's
    forward and backward, `chunked._vocabulary_split`, whose tiles merge across devices, row 20044)."""

    excluded: bool = False
    tempered: bool = False
    scaled: bool = False
    biased: bool = False
    capped: bool = False
    picked: bool = False

    def beyond(self, *, bias_taken: bool) -> tuple[str, ...]:
        """The terms the head computes that Rime's loss does not, refused under `terms`: an excluded column, a
        temperature, a column scale, a soft cap, and a column bias where its launch takes none (`bias_taken`:
        the logits a launch stores for the head's backward hold none)."""
        terms = (("excluded column", self.excluded), ("temperature", self.tempered),
                 ("column scale", self.scaled), ("soft cap", self.capped),
                 ("column bias", self.biased and not bias_taken))
        return tuple(name for name, held in terms if held)


@dataclasses.dataclass(frozen=True)
class LinearCECase:
    """A head's fused loss as its selector reads it: whether its operands are matching bfloat16 or float16
    (`dtype_ok`), whether its precision is their exact products' with fp32 sums (`exact`), its operands as
    each device's launch reads them (`local`, `_head_plan`'s; None where a mesh splits its contraction or its
    vocabulary), why Rime's planner on an SM declines that launch (`declined(sm, *local)`), the refusal Rime
    gives it where it is traced (`refusal`, `rows_dispatch.plan_refused`, asked once and only where the
    selector weighs it), None where it runs it, and the terms the head computes that Rime's loss does not
    (`beyond`: an excluded column, a temperature, a column scale, a soft cap, or fp32 logits to store)."""

    dtype_ok: bool
    exact: bool
    local: tuple | None
    declined: Callable[..., str | None]
    beyond: tuple[str, ...] = ()

    @functools.cached_property
    def refusal(self) -> selection.Refusal | None:
        from dew._rime import rows_dispatch

        # A head a mesh splits is refused under `sharding`, never planned.
        local = self.local
        return None if local is None else rows_dispatch.plan_refused(
            lambda sm: self.declined(sm, *local), "fused linear cross-entropy")


def _rime_refused(case: LinearCECase) -> selection.Refusal | None:
    """Rime's refusal of the head (`LinearCECase.refusal`), naming the loss."""
    found = case.refusal
    return None if found is None else dataclasses.replace(
        found, detail=f"Rime's fused loss does not take this head: {found.detail}")


def _preferred(case: LinearCECase) -> str | None:
    """XLA's chunked program for a head whose operands Rime's fused loss multiplies none of (an fp32 head,
    `dtype`), as an fp32 decode prefers XLA's attention; else the op's order, Rime's launches first, so a head
    of another precision or of terms Rime's loss computes none of is reported refused (`Route.refusal`). A
    pin of Rime still refuses such a head."""
    return None if case.dtype_ok else "xla"


LINEAR_CE_OP: selection.Op[LinearCECase] = selection.Op(generation.Choice.LINEAR_CE, (
    selection.Kernel("rime", (
        selection.Requirement(
            "dtype", lambda case: case.dtype_ok,
            "Rime's fused loss multiplies matching bfloat16 or float16 operands", generation.INHERENT),
        selection.Requirement(
            "precision", lambda case: case.exact,
            "a precision other than bf16/fp16 exact products with fp32 sums", generation.INHERENT),
        selection.Requirement(
            "terms", lambda case: not case.beyond,
            lambda case: f"Rime's fused loss computes no {', '.join(case.beyond)} of the head",
            generation.INHERENT),
        selection.Requirement(
            "sharding", lambda case: case.local is not None,
            "a mesh splits the head's contraction or its vocabulary outside a shard map: a device's logits "
            "are no row's whole to normalize", generation.INHERENT),
        selection.analysed("rime", _rime_refused, generation.INHERENT),
    ), rime=True),
    selection.Kernel("xla", (), generic=True, portable=True),
), _preferred)
"""The LM loss's fused linear cross-entropy selector, its own choice (`linear_ce`, row 12457): Rime's
launches where they take the head, else the loss's chunked XLA program, which an fp32 head prefers
(`_preferred`)."""


def _launch(x, weight, targets, bias, *, round_logits: bool, logits: bool, best: bool,
            picked: bool = False) -> tuple:
    """Rime's fused loss of `x` `[tokens, features]` by `weight` `[vocab, features]` against `targets`: each
    vocabulary tile's terms (`rime_gemm.linear_ce`) merged into each row's (`rime_gemm.linear_ce_merge`),
    `(loss, peak, mass, rest)` (or with `picked`, each row's target logit — zero for out-of-shard targets — in
    place of `loss`, so a vocabulary shard combines `(peak, mass, rest)` across devices without cancellation,
    row 20044), its prediction after them where `best`, the stored logits last where `logits`. A target
    outside the vocabulary scores the row's log partition (`keep_oob_logsumexp`), as the loss's XLA program
    does."""
    from dew._rime.composites import gemm as rime_gemm

    targets = targets.astype(jnp.int32)
    tiles = rime_gemm.linear_ce(x, weight, targets, bias=None if bias is None else bias.astype(jnp.float32),
                                round_logits=round_logits, emit_best=best, store_logits=logits)
    peaks, masses, target_logits, rests, *more = tiles
    firsts = more.pop(0) if best else None
    merged = rime_gemm.linear_ce_merge(peaks, masses, target_logits, rests, targets,
                                       vocab_size=weight.shape[0], in_b=firsts, keep_oob_logsumexp=True)
    if picked:
        merged = (jnp.sum(target_logits, axis=0), *merged[1:])
    return (*merged, *more)


class _HeadPlan(NamedTuple):
    """How each device's launch reads a head (`_head_plan`): `split`, the rows' split where every active mesh
    axis splits the rows alone (None where every device reads the operands whole), and `local`, the operands
    each device's launch reads."""

    split: jax.sharding.PartitionSpec | None
    local: tuple


def _head_plan(x, weight, targets, bias) -> _HeadPlan | None:
    """The one plan the head's selector admits and its launch runs (`fused_linear_ce`): the operands as they
    are where every device reads them whole (`sharding.launched_whole`); each device's rows of `x` and
    `targets` beside the whole head, as `gemm`'s device rows read a matrix, where every active mesh axis,
    Auto or Explicit, splits the rows alone (`projections.rows_split`), each row's loss its own. None where
    an axis splits the head's vocabulary or contraction and no rows: a device's logits are then no row's
    whole to normalize (its vocabulary tiles' terms merged across devices, row 20044)."""
    from dew.nn.kernels.projections import device_rows, rows_split
    from dew.nn.sharding import launched_whole

    operands = (x, weight, targets, bias)
    if launched_whole(*operands):
        return _HeadPlan(None, operands)
    if (split := rows_split(x)) is None:
        return None
    rows = device_rows(x, split).shape[0]
    return _HeadPlan(split, (jax.ShapeDtypeStruct((rows, x.shape[1]), x.dtype), weight,
                             jax.ShapeDtypeStruct((rows,), targets.dtype), bias))


def _route(x, weight, targets, bias, *, precision, logits: bool, best: bool, plan: _HeadPlan | None,
           form: HeadForm) -> generation.Route:
    """`LINEAR_CE_OP`'s route for the head, decided unreported (`selection.decided`), Rime's planned at the
    operands each device's launch reads in `plan` (`_head_plan`, None refusing it), its terms beyond Rime's
    loss those its `form` states that the launch takes no bias for (`HeadForm.beyond`)."""
    from dew._rime.composites import common as rime_common

    dtype_ok = (jnp.dtype(x.dtype) in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
                and jnp.dtype(x.dtype) == jnp.dtype(weight.dtype))
    launch = functools.partial(_launch, round_logits=precision is BF16_HEAD, logits=logits, best=best,
                               picked=form.picked)
    # A launch stores its logits in its operands' dtype: a head's own only where they round to it (a bf16
    # head's), never a wide head's fp32 sums (`OutputTable.wide`, row 21692).
    stored = ("stored fp32 logits",) if logits and precision is not BF16_HEAD else ()
    case = LinearCECase(dtype_ok, dtype_ok and exact_products(precision, x.dtype),
                        None if plan is None else plan.local,
                        lambda sm, *local: rime_common.verdict(sm, launch, launch, *_abstract(*local)),
                        form.beyond(bias_taken=bias is not None) + stored)
    return selection.decided(LINEAR_CE_OP, case)


def fused_linear_ce(x: jax.Array, weight: jax.Array, targets: jax.Array, bias: jax.Array | None = None, *,
                    precision: jax.lax.PrecisionLike, form: HeadForm, logits: bool = False, best: bool = False
                    ) -> tuple[jax.Array, ...] | None:
    """The head's fused loss on Rime's launches where `LINEAR_CE_OP` takes it (`_launch`'s outputs: `(loss,
    peak, mass, rest)` — or target logit first when `form.picked` — with `best` its rows' predictions, with
    `logits` the logits it stores after them), its route reported and its launches run as the plan it admits
    says (`_head_plan`: whole, or each device's rows beside the whole head); else None,
    `dew.objectives.lm.chunked._forward` then running its chunked XLA program. A bf16 head (`precision` the
    `BF16_HEAD` algorithm) rounds each logit to bf16 before its bias and softmax, as `chunked._tile_logits`
    does forward and backward. Its selector reads the head's `form` (`HeadForm`)."""
    plan = _head_plan(x, weight, targets, bias)
    route = generation.published(_route(x, weight, targets, bias, precision=precision, logits=logits,
                                        best=best, plan=plan, form=form))
    if route.kernel != "rime":
        return None
    assert plan is not None, "a head Rime's selector admits has a plan"
    from dew.mesh import spec_partitions
    from dew.nn.sharding import on_shards

    launch = functools.partial(_launch, round_logits=precision is BF16_HEAD, logits=logits, best=best,
                               picked=form.picked)
    operands = (x, weight, targets, bias)
    if plan.split is None:
        return launch(*operands)
    return on_shards(launch, plan.split, operands, whole=(1, 3),
                     out_specs=jax.sharding.PartitionSpec(*spec_partitions(plan.split)[:1]))


def takes_head_gradients(states: jax.Array, table: jax.Array, targets: jax.Array, bias: jax.Array | None, *,
                         dtype, precision: jax.lax.PrecisionLike, form: HeadForm) -> bool:
    """Whether a head's gradients (the bounded head's, `chunked._bounded_head_bwd`, and a tiled
    distillation's) take Rime's GEMMs, its logits' cotangent formed in the first product's epilogue
    (`head_tile_gradients`), which forms no term of its `form` but its rows' and its column `bias`
    (`HeadForm.beyond`): a bf16 head's (`BF16_HEAD`: its cotangent rounded to bf16 as both its backward
    products read it), wherever `LINEAR_CE_OP` takes its fused loss of `states` and `table` multiplied in
    `dtype`, the head's operands' (read, never converted here): asked unreported, the gradients' own products
    reporting what runs."""
    if precision is not BF16_HEAD:
        return False
    # The head's operands in `dtype` where they lie: the forward's route at the same placement (row 20060).
    x, weight = (jax.ShapeDtypeStruct(operand.shape, dtype, sharding=jax.typeof(operand).sharding)
                 for operand in (states, table))
    return _route(x, weight, targets, bias, precision=precision, logits=False, best=False,
                  plan=_head_plan(x, weight, targets, bias), form=form).kernel == "rime"


@dataclasses.dataclass(frozen=True)
class _LogitsCotangent(FieldHook):
    """A tile of a bf16 head's logits' cotangent from its product's fp32 sums `acc` (`head_tile_gradients`'
    epilogue): each logit the product rounded to bf16 as the head's (`chunked._tile_logits`), its column's
    bias added past the rounding where `biased`, its exponential against the row's maximum (`peaks`), then
    the categorical's one rule (`categorical.logits_cotangent`, with `picked` for vocabulary shards) of the
    row's sum and rest (`masses`, `rests`) and its loss's and partition's cotangents; a loss's further
    cotangent of the same logits added at each element where it has one (`beside(logits, *its_sides)`, its
    sides past the cross entropy's). A row's target, `targets`, and each column's place, `columns`, count
    from the tile's first column (fp32, exact below 2**24)."""

    biased: bool
    beside: Callable[..., jax.Array] | None
    picked: bool = False

    def __call__(self, acc, targets, peaks, masses, rests, d_loss, d_partition, columns, *sides) -> jax.Array:
        logits = acc.astype(jnp.bfloat16).astype(jnp.float32)
        if self.biased:
            bias, *sides = sides
            logits = logits + bias[None, :]
        exponentials = jnp.exp(logits - peaks[:, None])
        share, target = categorical.logits_cotangent(
            exponentials, masses, rests, d_loss, d_partition, picked=self.picked)
        cotangent = jnp.where(columns[None, :] == targets[:, None], target, share)
        return cotangent if self.beside is None else cotangent + self.beside(logits, *sides)


def head_tile_gradients(states: jax.Array, matrix: jax.Array, targets: jax.Array, peaks: jax.Array,
                        masses: jax.Array, rests: jax.Array, d_loss: jax.Array,
                        d_partition: jax.Array, *, bias: jax.Array | None = None,
                        beside: hooks.Hook | None = None,
                        picked: bool = False) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """A bf16 head's gradients at one vocabulary tile (`takes_head_gradients`): the states' `[tokens,
    features]` share, the tile's own `[columns, features]` and its column `bias`'s `[columns]` (None where it
    has none), all fp32, from its logits' cotangent (`_LogitsCotangent`) formed in the epilogue of the tile's
    product over every token, then its two products (`gemm`, `gemm_t`), which read it rounded to bf16 as the
    head's backward does, no logits held. A biased head's epilogue stores the cotangent in fp32, its bias's
    gradient each column's sum of it as XLA's head sums it (`chunked._head_backward`, before the rounding);
    any other's stores it rounded. `states` and `matrix` (the tile's `[columns, features]` rows of the head)
    bf16, `targets` each row's target counted from the tile's first column. `beside`, a loss's further
    cotangent of the tile's logits (a distillation's forward KL), is added to the cross entropy's in the same
    epilogue, its sides read past the cross entropy's and the bias."""
    rows = tuple(hooks.Side(vector.astype(jnp.float32), ("rows",))
                 for vector in (targets, peaks, masses, rests, d_loss, d_partition))
    columns = hooks.Side(jnp.arange(matrix.shape[0], dtype=jnp.float32), ("columns",))
    biased = () if bias is None else (hooks.Side(bias.astype(jnp.float32), ("columns",)),)
    # No further cotangent where `beside` is none or no hook (`NO_HOOK`): the cross entropy's program alone.
    further = None if beside is None or beside.fn is None else beside
    epilogue = hooks.Hook(_LogitsCotangent(bias is not None, None if further is None else further.fn,
                                           picked=picked),
                          (*rows, columns, *biased, *(() if further is None else further.sides)))
    stored = jnp.bfloat16 if bias is None else jnp.float32
    cotangent = gemm.gemm(states, matrix, None, transpose_rhs=True, out_dtype=stored, epilogue=epilogue)
    d_logits = cotangent.astype(jnp.bfloat16)
    d_states = gemm.gemm(d_logits, matrix, None, out_dtype=jnp.float32)
    d_matrix = gemm.gemm_t(d_logits, states, None, out_dtype=jnp.float32, derived=True)[0]
    d_bias = None if bias is None else jnp.sum(cotangent, axis=0)
    return d_states, d_matrix, d_bias


HeadTerms = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array]
"""`head_terms`' rows' terms, their predictions where asked, and the logits they were taken of."""


def head_terms(states: jax.Array, matrix: jax.Array, targets: jax.Array, *, best: bool,
               precision: jax.lax.PrecisionLike, form: HeadForm) -> HeadTerms | None:
    """A bf16 head's logits over a chunk of tokens and its rows' terms from the one launch that stores them
    (`fused_linear_ce`'s `logits`): `(loss, peak, mass, rest, first, logits)`, each row's loss, maximum,
    exponentials' sum against it and that sum without the target's column (fp32 `[tokens]`), with `best` its
    first column at its maximum (int32 `[tokens]`, its prediction; else None), and the `[tokens, columns]`
    logits, a bf16 head's values (`precision.bf16_product`), the terms taken of them as stored. `states`
    `[tokens, features]` and the head's `matrix` rows `[columns, features]` bf16, `targets` each row's target
    column. None where `LINEAR_CE_OP` takes no launch at the head's `precision` and `form` (its bias none of
    the stored logits'), the caller's own program then the chunk's."""
    found = fused_linear_ce(states, matrix, targets, precision=precision, form=form, logits=True, best=best)
    if found is None:
        return None
    loss, peak, mass, rest, *first, logits = found
    return loss, peak, mass, rest, first[0] if best else None, logits
