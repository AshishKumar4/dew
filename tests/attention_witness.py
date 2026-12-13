"""Check 2 native step witness for Mosaic attention forward (`certified`) and backward (`backward_certified`)
enclosures and fault-refusal checks."""

import dataclasses
import functools
from typing import NamedTuple

import attention_oracle
import numpy as np
from interval_certificates import (
    Iv,
    Lane,
    add,
    cast,
    dot,
    exp,
    exp2,
    exp2_reach,
    exp_flushes,
    exp_reach,
    fp32,
    hull,
    mul,
    natural_exp,
    neg,
    point,
    tanh,
    tanh_reach,
    within,
)
from op_certificates import BFLOAT16, FLOAT32, nearest, stepped

from dew.nn.kernels.templates import attention as template, attention_algebra as algebra, attention_mosaic
from dew.nn.kernels.templates.attention import LOG2E

SHAPE = (1, 512, 2, 64)
FORMS = {
    "full": {},
    "causal": {"causal": True},
    "window": {"causal": True, "sliding_window": 192},
    "documents": {"causal": True,
                  "segment_ids": np.repeat(np.arange(1, 4, dtype=np.int32), (160, 224, 128))[None]},
    "capped": {"causal": True},
}
BOUNDED = {"bounded": {**FORMS["window"], "segment_ids": FORMS["documents"]["segment_ids"]}}
ACCURATE_FORMS = ("full", "causal", "bounded")
CAPS = {"capped": 3.0, "bounded": 3.0}


def walk_factor(width: int) -> float:
    return float(np.float32(template.logit_scale(width, None) * LOG2E))


@functools.cache
def attention_lane() -> Lane:
    """Measured arithmetic reach (`ex2`, `exp`, `tanh`, flush) for the interpreted certify launch."""
    import jax
    import jax.numpy as jnp
    from certified import lane

    def natural(x):
        return jax.jit(jnp.exp)(jnp.asarray(x))

    reach = exp2_reach(lambda x: jax.jit(jnp.exp2)(jnp.asarray(x)), low=-126.0, high=0.0)
    return Lane(reach, lane().flushes, 0, exp_reach=exp_reach(natural), exp_flushes=exp_flushes(natural),
                tanh_reach=tanh_reach(lambda x: jax.jit(jnp.tanh)(jnp.asarray(x))))


def summed(p: Iv, lane: Lane) -> Iv:
    """Row-wise fp32 sum enclosure over any summation order (`gamma_n` error bound)."""
    terms = ((p.lo != 0) | (p.hi != 0)).sum(-1)
    unit = 2.0 ** -FLOAT32.precision
    gamma = terms * unit / (1 - terms * unit)
    magnitude = np.maximum(np.abs(p.lo), np.abs(p.hi)).sum(-1)
    slack = gamma * magnitude + (terms + 1) * 2.0 ** -52 * magnitude
    return fp32(Iv(p.lo.sum(-1) - slack, p.hi.sum(-1) + slack), lane)


EMULATED_ERROR = 2.0 ** -10
"""`exponentials.emulated_exp2`'s relative error beside the correctly rounded 2^x: its cubic's
(`exponentials.POLY_EX2`, within an fp16 rounding) and its fp32 evaluation's, bounded by an fp16 ulp."""


def emulated_exp2(x: Iv, lane: Lane) -> Iv:
    """`exponentials.emulated_exp2`'s 2^x of an fp32 value within `x`: the correctly rounded exponential's
    enclosure (`exp2`) widened by `EMULATED_ERROR`, zero where it may fall below the normal range (its
    exponent clamped at -127 scales to an exact 0)."""
    exact = exp2(x, lane)
    return Iv(np.where(exact.lo < 2.0 ** FLOAT32.emin, 0.0, exact.lo * (1 - EMULATED_ERROR)),
              exact.hi * (1 + EMULATED_ERROR))


def step(m_before, l_before, acc_before, q, keys, values, kept, factor: float, m_after, lane: Lane,
         capped: tuple[float, float] | None = None, *, products: Iv | None = None, lag: float | None = None,
         emulated: int = 0) -> dict:
    """Single key-tile fold-form online softmax step enclosure for `m`, `l`, and `acc`: a lagging walk's
    maximum (`lag`, `algebra.Forward.lag`) the carried one while the tile's peak passes it by at most the lag,
    and the tile's last `emulated` columns' exponentials the lanes' (`emulated_exp2`)."""
    products = dot(point(q), point(keys.T), lane) if products is None else products
    if capped is None:
        products = Iv(np.where(kept, products.lo, -np.inf), np.where(kept, products.hi, -np.inf))
        peak = fp32(mul(Iv(products.lo.max(-1), products.hi.max(-1)), point(factor)), lane)
        logits = mul(products, point(factor))
    else:
        inner, outer = capped
        logits = mul(tanh(fp32(mul(products, point(inner)), lane), lane), point(outer))
        logits = Iv(np.where(kept, logits.lo, -np.inf), np.where(kept, logits.hi, -np.inf))
        peak = fp32(Iv(logits.lo.max(-1), logits.hi.max(-1)), lane)
    maximum = Iv(np.maximum(m_before, peak.lo), np.maximum(m_before, peak.hi))
    if lag is not None:
        # The carried maximum kept where the peak reaches at most `lag` past it, the peak's past that, either
        # where the peak's enclosure straddles the limit.
        limit = m_before + lag
        maximum = Iv(np.where(peak.lo > limit, maximum.lo, m_before),
                     np.where(peak.hi <= limit, m_before, maximum.hi))
    first = np.isneginf(m_before)
    alpha = exp2(fp32(point(np.where(first, 0.0, m_before - m_after)), lane), lane)
    alpha = Iv(np.where(first, 0.0, alpha.lo), np.where(first, 0.0, alpha.hi))
    exponents = hull(fp32(add(logits, point(-m_after[:, None])), lane),
                     fp32(add(fp32(logits, lane), point(-m_after[:, None])), lane))
    held = Iv(np.where(kept, exponents.lo, 0.0), np.where(kept, exponents.hi, 0.0))
    weights = exp2(held, lane)
    if emulated:
        lanes = emulated_exp2(held, lane)
        weights = Iv(np.concatenate([weights.lo[:, :-emulated], lanes.lo[:, -emulated:]], -1),
                     np.concatenate([weights.hi[:, :-emulated], lanes.hi[:, -emulated:]], -1))
    weights = Iv(np.where(kept, weights.lo, 0.0), np.where(kept, weights.hi, 0.0))
    carried = mul(point(l_before), alpha)
    sums = summed(weights, lane)
    total = hull(fp32(add(carried, sums), lane), fp32(add(fp32(carried, lane), sums), lane))
    scaled = fp32(mul(point(acc_before), Iv(alpha.lo[:, None], alpha.hi[:, None])), lane)
    return {"m": maximum, "l": total, "acc": dot(cast(weights, BFLOAT16), point(values), lane, into=scaled)}


def finished(acc, total, fmt) -> Iv:
    """Final `acc / l` quotient enclosure within 2 fp32 ULPs, cast to `fmt`."""
    quotient = np.where(total[:, None] > 0, acc / np.where(total > 0, total, 1.0)[:, None], 0.0)
    lo = hi = nearest(quotient, FLOAT32)
    for _ in range(2):
        lo, hi = stepped(lo, FLOAT32, -np.inf), stepped(hi, FLOAT32, np.inf)
    return cast(Iv(np.where(quotient == 0, 0.0, lo), np.where(quotient == 0, 0.0, hi)), fmt)


class ForwardProducts:
    """Cached interval `Q @ K^T` tile products bound to one `(query, key, lane)` draw."""

    def __init__(self, query, key, lane: Lane | None = None):
        self._query = np.asarray(np.asarray(query, np.float32), np.float64)
        self._key = np.asarray(np.asarray(key, np.float32), np.float64)
        self._lane = attention_lane() if lane is None else lane
        self._tiles: dict[tuple[int, int, int, int], Iv] = {}

    def tile(self, q: np.ndarray, k: np.ndarray, lane: Lane, b: int, h: int, j: int, width: int) -> Iv:
        if (lane != self._lane or q.shape != self._query.shape or k.shape != self._key.shape
                or not np.array_equal(q, self._query) or not np.array_equal(k, self._key)):
            raise ValueError("ForwardProducts cache used with mismatched operands or lane")
        key = (b, h, j, width)
        if (found := self._tiles.get(key)) is None:
            at = slice(j * width, (j + 1) * width)
            kv = h * k.shape[2] // q.shape[2]
            found = dot(point(q[b, :, h]), point(k[b, at, kv].T), dataclasses.replace(lane, block=width))
            self._tiles[key] = found
        return found


def witnessed(query, key, value, kept, records: dict, *, lane: Lane | None = None,
              capped: tuple[float, float] | None = None,
              products: ForwardProducts | None = None) -> dict[str, tuple[np.ndarray, ...]]:
    """Verify stored forward states (`m`, `l`, `acc`) and `out` against step enclosures, at the walk's lag
    and emulated columns (`records`' `lag` and `emulated`, `launched`'s) where it states them."""
    base_lane = attention_lane() if lane is None else lane
    q, k, v = (np.asarray(np.asarray(x, np.float32), np.float64) for x in (query, key, value))
    count, width = records["m"].shape[2], records["tile"]
    factor = walk_factor(q.shape[3])
    lane = dataclasses.replace(base_lane, block=width)
    held = {name: [] for name in ("m", "l", "acc", "out")}
    for b in range(q.shape[0]):
        keeps = np.broadcast_to(kept, (q.shape[0], 1, *kept.shape[2:]))[b, 0]
        for h in range(q.shape[2]):
            m_before = np.full(q.shape[1], -np.inf)
            l_before, acc_before = np.zeros(q.shape[1]), np.zeros((q.shape[1], v.shape[3]))
            for j in range(count):
                at = slice(j * width, (j + 1) * width)
                tile_kept = keeps[:, at]
                walked = tile_kept.any(-1)
                if not walked.any():
                    continue
                kv = h * k.shape[2] // q.shape[2]
                m_after = records["m"][b, h, j]
                tile_products = (dot(point(q[b, :, h]), point(k[b, at, kv].T), lane) if products is None
                                 else products.tile(q, k, base_lane, b, h, j, width))
                found = step(m_before, l_before, acc_before, q[b, :, h], k[b, at, kv], v[b, at, kv],
                             tile_kept, factor, m_after, lane, capped, products=tile_products,
                             lag=records.get("lag"), emulated=records.get("emulated", 0))
                for name in ("m", "l", "acc"):
                    stored = records[name][b, h, j]
                    rows = walked if name != "acc" else walked[:, None] & np.ones(stored.shape, bool)
                    held[name].append((rows, within(stored, found[name]) | ~rows))
                m_before = np.where(walked, m_after, m_before)
                l_before = np.where(walked, records["l"][b, h, j], l_before)
                acc_before = np.where(walked[:, None], records["acc"][b, h, j], acc_before)
            out = finished(acc_before, l_before, BFLOAT16)
            held["out"].append((np.ones(out.lo.shape, bool), within(records["out"][b, :, h], out)))
    return {name: (np.concatenate([rows.ravel() for rows, _ in found]),
                   np.concatenate([inside.ravel() for _, inside in found])) for name, found in held.items()}


def certified(query, key, value, spans, hooks=None):
    from dew.nn.kernels import generation

    with generation.assumed("sm90"):
        return attention_mosaic.certified(query, key, value, spans, hooks, interpret=True)


def hooks_of(form: str):
    from dew.nn.kernels.templates.hooks import Hook

    return None if form not in CAPS else template.Hooks(score=Hook(template.Capped(CAPS[form])))


def capped_constants(form: str, width: int) -> tuple[float, float] | None:
    import jax.numpy as jnp

    if form not in CAPS:
        return None
    capped = template.Capped(CAPS[form])
    power, left = template.prescale(jnp.bfloat16, width, None)
    return (power * float(np.float32(left * capped.reciprocal)),
            float(np.float32(capped.softcap) * np.float32(LOG2E)))


def mask_of(form: str):
    return attention_oracle.kept(SHAPE[1], SHAPE[1], **{**FORMS, **BOUNDED}[form])


def spans_of(form: str, batch: int):
    import jax.numpy as jnp

    stated = {name: jnp.asarray(value) if name == "segment_ids" else value
              for name, value in {**FORMS, **BOUNDED}[form].items()}
    return template.spans(SHAPE[1], SHAPE[1], batch, **stated)


def operands(seed: int, width: int = SHAPE[3]):
    import jax.numpy as jnp

    rng = np.random.default_rng(seed)
    bf16 = np.dtype(jnp.bfloat16)
    shape = (*SHAPE[:3], width)
    return (rng.standard_normal(shape, dtype=np.float32).astype(bf16),
            (2.0 * rng.standard_normal(shape, dtype=np.float32)).astype(bf16),
            rng.standard_normal(shape, dtype=np.float32).astype(bf16))


def _certified_traced(q, k, v, *, form: str):
    """The certify program a GPU's native witness runs (`_certified_native`): its tile beside its states."""
    import jax.numpy as jnp

    tiles, out = attention_mosaic.certified(q, k, v, spans_of(form, q.shape[0]), hooks_of(form))
    return jnp.asarray(tiles.block_k, jnp.int32), out


def _certified_native(query, key, value, *, form: str, site: str):
    import jax
    from reference_error import ahead_arm

    from dew.nn.kernels import generation

    program = functools.partial(_certified_traced, form=form)
    shapes = ", ".join(f"{np.dtype(x.dtype).name}{list(np.shape(x))}" for x in (query, key, value))
    label = f"attention witness, {site}, {form}, {generation.assumption()}, {shapes}"
    block_k, found = ahead_arm(jax.jit(program), label)(query, key, value)
    return int(np.asarray(block_k)), found


@functools.cache
def _certified_interpreted(form: str):
    import jax
    import jax.numpy as jnp

    from dew.nn.kernels import generation

    @jax.jit
    def run(q, k, v):
        with generation.assumed("sm90"):
            tiles, out = attention_mosaic.certified(q, k, v, spans_of(form, q.shape[0]),
                                                    hooks_of(form), interpret=True)
            return jnp.asarray(tiles.block_k, jnp.int32), out

    return run


def lanes_taken(program, operands: tuple, block_k: int) -> int:
    """The columns of each key tile whose exponentials `program`'s launch emulates on the lanes
    (`exponentials.split_launch`): its step tile's width less the widest fp32 tile its special-function
    units take, 0 where it builds no exponent's bits (`emulated_exp2`'s shift)."""
    import jax
    import jax.numpy as jnp

    from dew.nn import programs

    found = list(programs.equations(jax.make_jaxpr(program)(*operands).jaxpr))
    if not block_k or not any(eqn.primitive is jax.lax.shift_left_p for eqn in found):
        return 0
    widths = [programs.shape_of(eqn.invars[0])[-1] for eqn in found if eqn.primitive is jax.lax.exp2_p
              and len(programs.shape_of(eqn.invars[0])) == 2
              and getattr(eqn.invars[0].aval, "dtype", None) == jnp.float32]
    return block_k - max(width for width in widths if width <= block_k)


def launched(query, key, value, form: str, *, interpret: bool, site: str = "witness") -> dict:
    if not interpret:
        block_k, (out, rows, sums, lag) = _certified_native(query, key, value, form=form, site=site)
        # The certify program's split read off its trace (a GPU tier's prepare hands its arm's zeros, whose
        # tile is none: no split).
        emulated = lanes_taken(functools.partial(_certified_traced, form=form), (query, key, value), block_k)
    else:
        run = _certified_interpreted(form)
        raw_k, (out, rows, sums, lag) = run(query, key, value)
        block_k = int(np.asarray(raw_k))
        emulated = lanes_taken(run, (query, key, value), block_k)
    stated = float(np.asarray(lag))
    return {"out": np.asarray(out, np.float64), "m": np.asarray(rows[0], np.float64),
            "l": np.asarray(rows[1], np.float64), "acc": np.asarray(sums, np.float64), "tile": block_k,
            "lag": None if np.isnan(stated) else stated, "emulated": emulated}


def refused(found: dict, name: str) -> int:
    rows, inside = found[name]
    return int(np.sum(rows & ~inside))


def assert_witnessed(seed: int, form: str, *, interpret: bool, lane: Lane | None = None,
                     products: ForwardProducts | None = None) -> None:
    import tier_wire

    q, k, v = operands(seed)
    records = launched(q, k, v, form, interpret=interpret)
    if not interpret and tier_wire.preparing():
        return
    found = witnessed(q, k, v, mask_of(form), records, lane=lane, capped=capped_constants(form, SHAPE[3]),
                      products=products)
    for name, (rows, inside) in found.items():
        assert rows.any(), name
        assert inside[rows].all(), f"{name}: {refused(found, name)} of {int(rows.sum())} held entries outside"


def assert_faults_refused(*, interpret: bool, lane: Lane | None = None,
                          faults: tuple[str, ...] | None = None) -> None:
    import tier_wire

    faults = tuple(FAULTS) if faults is None else faults
    q, k, v = operands(2)
    forms = dict.fromkeys(form for fault in faults for form in FAULTS[fault][0])
    runs = {form: launched(q, k, v, form, interpret=interpret, site="faults") for form in forms}
    if not interpret and tier_wire.preparing():
        return
    products = ForwardProducts(q, k, lane)
    for fault in faults:
        forms, check = FAULTS[fault]
        check(q, k, v, *(runs[form] for form in forms), lane=lane, products=products)


def _rescale_refused(q, k, v, truth: dict, *, lane, products=None) -> None:
    # A capped walk's, whose maximum moves on every tile that passes it (`algebra.Forward.lag`: none for a
    # score hook's), so its every step rescales.
    m, acc = truth["m"], truth["acc"]
    alpha = np.exp2(np.where(np.isfinite(m[:, :, :-1]), m[:, :, :-1] - m[:, :, 1:], 0.0))
    dropped = dict(truth, acc=np.concatenate(
        [acc[:, :, :1], acc[:, :, 1:] + acc[:, :, :-1] * (1 - alpha)[..., None]], 2))
    capped = capped_constants("capped", SHAPE[3])
    held = witnessed(q, k, v, mask_of("capped"), dropped, lane=lane, capped=capped, products=products)
    assert refused(held, "acc")


def _maximum_refused(q, k, v, truth: dict, *, lane, products=None) -> None:
    wrong = dict(truth, m=np.concatenate([truth["m"][:, :, :1], truth["m"][:, :, :-1]], 2))
    capped = capped_constants("capped", SHAPE[3])
    held = witnessed(q, k, v, mask_of("capped"), wrong, lane=lane, capped=capped, products=products)
    assert refused(held, "m")


def _narrowed_refused(q, k, v, truth: dict, *, lane, products=None) -> None:
    narrowed = dict(truth, acc=np.asarray(nearest(truth["acc"], BFLOAT16)))
    assert refused(witnessed(q, k, v, mask_of("full"), narrowed, lane=lane, products=products), "acc")


def _shifted_refused(q, k, v, causal: dict, *, lane, products=None) -> None:
    shifted = mask_of("causal") & ~np.eye(SHAPE[1], dtype=bool)[None, None]
    held = witnessed(q, k, v, shifted, causal, lane=lane, products=products)
    assert sum(refused(held, name) for name in ("m", "l", "acc"))


def _bounded_refused(q, k, v, *bounded: dict, lane, products=None) -> None:
    for records in bounded:
        held = witnessed(q, k, v, mask_of("causal"), records, lane=lane, products=products)
        assert sum(refused(held, name) for name in ("m", "l", "acc"))


def _capped_refused(q, k, v, causal: dict, capped: dict, *, lane, products=None) -> None:
    mask = mask_of("causal")
    assert sum(refused(witnessed(q, k, v, mask, capped, lane=lane, products=products), n)
               for n in ("m", "l", "acc"))
    constants = capped_constants("capped", SHAPE[3])
    assert sum(refused(witnessed(q, k, v, mask, causal, lane=lane, capped=constants, products=products), n)
               for n in ("m", "l", "acc"))


FAULTS = {
    "rescale": (("capped",), _rescale_refused),
    "maximum": (("capped",), _maximum_refused),
    "narrowed": (("full",), _narrowed_refused),
    "shifted": (("causal",), _shifted_refused),
    "bounded": (("window", "documents"), _bounded_refused),
    "capped": (("causal", "capped"), _capped_refused),
}


def backward_launched(query, key, value, dout, form: str, *, interpret: bool, site: str = "backward",
                      accurate: bool = False) -> dict:
    import jax
    import jax.numpy as jnp

    from dew.nn.kernels import generation

    def program(q, k, v, do):
        spans = spans_of(form, q.shape[0])
        kept = template.Kept.SPLIT if accurate else template.Kept.OUTPUT
        out, *residuals = attention_mosaic.forward(q, k, v, spans, hooks_of(form), residuals=kept,
                                                   natural=accurate, interpret=interpret)
        grads, rows, tiles = attention_mosaic.backward_certified(
            q, k, v, spans, hooks_of(form), do, residuals=tuple(residuals), natural=accurate,
            accurate=accurate, interpret=interpret)
        return out, residuals[0], residuals[1], grads.query, grads.key, grads.value, *rows, jnp.asarray(
            tiles.fused, jnp.float32)

    if interpret:
        with generation.assumed("sm90"):
            found = jax.jit(program)(query, key, value, dout)
    else:
        from reference_error import ahead_arm

        shapes = ", ".join(f"{np.dtype(x.dtype).name}{list(np.shape(x))}" for x in (query, key, value, dout))
        form_of = f"{form}, accurate" if accurate else form
        label = f"attention backward witness, {site}, {form_of}, {generation.assumption()}, {shapes}"
        found = ahead_arm(jax.jit(program), label)(query, key, value, dout)
    names = ("out", "m", "l", "dq", "dk", "dv", *template.BackwardRows._fields, "fused")
    records = {name: np.asarray(np.asarray(x).astype(np.float32), np.float64)
               for name, x in zip(names, found, strict=True)}
    return {**records, "accurate": np.asarray(accurate), "fused": records["fused"] != 0}


def _backward_enclosures(query, key, value, dout, kept, records: dict, *, lane: Lane | None = None,
                         softcap: float | None = None, sloped: bool = True,
                         dots: dict[tuple[int, int], tuple[Iv, Iv]] | None = None,
                         only: frozenset[str] | None = None
                         ) -> tuple[list[tuple[int, int, int, dict[str, Iv], np.ndarray, np.ndarray]],
                                    dict[str, list[tuple[np.ndarray, np.ndarray]]]]:
    lane = dataclasses.replace(attention_lane() if lane is None else lane, block=0)
    q, k, v, do = (np.asarray(np.asarray(x, np.float32), np.float64) for x in (query, key, value, dout))
    power, left = template.prescale(np.dtype(query.dtype), q.shape[3], None)
    grad_scale = power * left
    accurate = bool(records["accurate"])
    need_dv = only is None or "dv" in only
    need_dk = only is None or "dk" in only
    need_dq = only is None or "dq" in only
    need_rows = not accurate and (only is None or bool(only - {"dq", "dk", "dv"}))
    grad_bounds: list[tuple[int, int, int, dict[str, Iv], np.ndarray, np.ndarray]] = []
    extra_held: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for b in range(q.shape[0]):
        keeps = np.broadcast_to(kept, (q.shape[0], 1, *kept.shape[2:]))[b, 0]
        for h in range(q.shape[2]):
            kv = h * k.shape[2] // q.shape[2]
            cached_dots = None if dots is None else dots.get((b, h))
            if cached_dots is None:
                products = dot(point(q[b, :, h]), point(k[b, :, kv].T), lane)
                pulled = dot(point(do[b, :, h]), point(v[b, :, kv].T), lane)
                if dots is not None:
                    dots[(b, h)] = (products, pulled)
            else:
                products, pulled = cached_dots
            exponents, slope, natural = exponents_of(
                products, records["m"][b, h], lane, natural=accurate, power=power, left=left,
                softcap=softcap, sloped=sloped)
            if natural is not None:
                forward = natural_exp(natural.forward, lane)
                forward = Iv(np.where(keeps, forward.lo, 0.0), np.where(keeps, forward.hi, 0.0))
                unnormalized = exp(natural.recomputed, lane)
                unnormalized = Iv(np.where(keeps, unnormalized.lo, 0.0),
                                  np.where(keeps, unnormalized.hi, 0.0))
            else:
                exponents = Iv(np.where(keeps, exponents.lo, 0.0), np.where(keeps, exponents.hi, 0.0))
                unnormalized = forward = exp2(exponents, lane)

            def over(denominators: np.ndarray, unnormalized: Iv = unnormalized, keeps=keeps) -> Iv:
                safe_d = np.where(denominators > 0, denominators, 1.0)
                inv = nearest(np.where(denominators > 0, 1.0 / safe_d, 0.0), FLOAT32)
                low = high = inv
                for _ in range(2):
                    low, high = stepped(low, FLOAT32, -np.inf), stepped(high, FLOAT32, np.inf)
                found = fp32(mul(unnormalized, Iv(low[:, None], high[:, None])), lane)
                return Iv(np.where(keeps, found.lo, 0.0), np.where(keeps, found.hi, 0.0))

            total = records["l"][b, h]
            own = None if bool(records["fused"]) else records["denominator"][b, h]
            outside = _unbounded_denominators(forward, unnormalized, exponents, keeps, total, own, lane,
                                              online=not accurate)
            unbounded = outside["total"] | outside["denominator"]
            weights = over(total) if (need_dq or need_rows) else None
            weighed = over(records["denominator"][b, h]) if (need_dv or need_dk) else None
            bounds: dict[str, Iv] = {}
            if need_dv:
                assert weighed is not None
                bounds["dv"] = cast(
                    dot(cast(Iv(weighed.lo.T, weighed.hi.T), BFLOAT16), point(do[b, :, h]), lane), BFLOAT16)
            if need_dk:
                assert weighed is not None
                cotangents = _scored(fp32(mul(weighed, _centred(pulled, records, b, h, lane)), lane), slope,
                                     grad_scale, keeps, lane)
                if accurate:
                    dk = dot(Iv(cotangents.lo.T, cotangents.hi.T), point(q[b, :, h]), lane, parts=(3, 1))
                else:
                    narrowed = cast(cotangents, BFLOAT16)
                    dk = dot(Iv(narrowed.lo.T, narrowed.hi.T), point(q[b, :, h]), lane)
                bounds["dk"] = cast(dk, BFLOAT16)
            if need_dq:
                assert weights is not None
                dq_fn = _accurate_dq if accurate else _fast_dq
                bounds["dq"] = cast(
                    dq_fn(pulled, weights, slope, grad_scale, keeps, k[b, :, kv], records, b, h, lane),
                    BFLOAT16)
            if need_rows:
                assert weights is not None
                for name, inside in _fast_rows(pulled, weights, ~outside["denominator"], keeps,
                                               do[b, :, h], records["out"][b, :, h], v[b, :, kv],
                                               records, b, h, lane).items():
                    extra_held.setdefault(name, []).append((np.ones(inside.shape, bool), inside))
            grad_bounds.append((b, h, kv, bounds, unbounded, (keeps & unbounded[:, None]).any(0)))
    return grad_bounds, extra_held


def _check_backward_enclosures(enclosures, records: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    grad_bounds, extra_held = enclosures
    held: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
        name: list(entries) for name, entries in extra_held.items()}
    for b, h, kv, bounds, unbounded, weighs in grad_bounds:
        for name, bound in bounds.items():
            stored = records[name][b, :, h if name == "dq" else kv]
            read = unbounded if name == "dq" else weighs
            held.setdefault(name, []).append(
                (np.ones(stored.shape, bool), within(stored, bound) & ~read[:, None]))
    return {name: (np.concatenate([rows.ravel() for rows, _ in found]),
                   np.concatenate([inside.ravel() for _, inside in found])) for name, found in held.items()}


def backward_witnessed(query, key, value, dout, kept, records: dict, *, lane: Lane | None = None,
                       softcap: float | None = None, sloped: bool = True,
                       dots: dict[tuple[int, int], tuple[Iv, Iv]] | None = None,
                       only: frozenset[str] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return _check_backward_enclosures(
        _backward_enclosures(query, key, value, dout, kept, records, lane=lane, softcap=softcap,
                             sloped=sloped, dots=dots, only=only), records)


class Natural(NamedTuple):
    forward: Iv
    recomputed: Iv


def exponents_of(products: Iv, peak_m: np.ndarray, lane: Lane, *, natural: bool, power: float, left: float,
                 softcap: float | None, sloped: bool) -> tuple[Iv | None, Iv | None, Natural | None]:
    grad_scale = power * left
    peak = fp32(mul(point(peak_m), point(LOG2E)), lane)
    below = Iv(-peak.hi[:, None], -peak.lo[:, None])
    stored = point(peak_m[:, None])
    if softcap is None and natural:
        prescaled = mul(products, point(power))
        low, high = algebra.RAW_SCALES
        if low <= left <= high:
            difference = fp32(add(prescaled, neg(stored)), lane)
            difference = Iv(np.minimum(difference.lo, 0.0), np.minimum(difference.hi, 0.0))
            logits = fp32(mul(difference, point(float(np.float32(left)))), lane)
            exact = mul(difference, point(left))
        else:
            logits = fp32(add(fp32(mul(prescaled, point(float(np.float32(left)))), lane), neg(stored)), lane)
            logits = exact = Iv(np.minimum(logits.lo, 0.0), np.minimum(logits.hi, 0.0))
        return None, None, Natural(exact, logits)
    if softcap is None:
        logits = mul(products, point(float(np.float32(left * LOG2E)) * power))
        return hull(fp32(add(logits, below), lane), fp32(add(fp32(logits, lane), below), lane)), None, None
    folded = _divided(fp32(mul(products, point(grad_scale)), lane), softcap, lane)
    bent = tanh(folded, lane)
    capped = fp32(mul(bent, point(softcap)), lane)
    square = hull(fp32(add(point(1.0), Iv(*(-x for x in reversed(fp32(mul(bent, bent), lane))))), lane),
                  fp32(mul(fp32(add(point(1.0), Iv(-bent.hi, -bent.lo)), lane),
                           fp32(add(point(1.0), bent), lane)), lane))
    slope = _divided(fp32(mul(point(softcap), square), lane), softcap, lane) if sloped else None
    if natural:
        differences = fp32(add(capped, neg(stored)), lane)
        differences = Iv(np.minimum(differences.lo, 0.0), np.minimum(differences.hi, 0.0))
        return None, slope, Natural(differences, differences)
    logits = mul(capped, point(LOG2E))
    exponents = hull(fp32(add(logits, below), lane), fp32(add(fp32(logits, lane), below), lane))
    exponents = hull(exponents, fp32(mul(fp32(add(capped, neg(stored)), lane), point(LOG2E)), lane))
    return exponents, slope, None


def _unbounded_denominators(forward: Iv, recomputed: Iv, exponents: Iv | None, keeps: np.ndarray,
                            total: np.ndarray, denominator: np.ndarray | None, lane: Lane, *,
                            online: bool) -> dict[str, np.ndarray]:
    from certified import online_spread, underflow

    def visible(weights: Iv) -> Iv:
        return Iv(np.where(keeps, weights.lo, 0.0), np.where(keeps, weights.hi, 0.0))

    row = summed(visible(forward), lane)
    if online:
        live, unit = keeps.sum(-1), FLOAT32.unit_roundoff
        shifted = np.minimum(exponents.lo, 0.0) * np.log(2.0)
        spread = online_spread(shifted, live[..., None], 2 * unit * lane.reach, FLOAT32)
        lost = (visible(forward).hi * spread).sum(-1) + 4 * live * underflow(FLOAT32, lane.flushes)
        row = Iv(row.lo - lost, row.hi + lost)
    outside = {"total": ~within(total, row), "denominator": np.zeros(total.shape, bool)}
    if denominator is not None:
        outside["denominator"] = ~within(denominator, summed(visible(recomputed), lane))
    return outside


def _centred(pulled: Iv, records: dict, b: int, h: int, lane: Lane, *, prior: bool = False) -> Iv:
    chosen = records["chosen"][b, h].astype(np.int64)
    centre = records["anchor"][b, h]
    delta = records["prior"][b, h] if prior else records["delta"][b, h]
    widened = delta if prior or not bool(records["accurate"]) else delta + records["lost"][b, h]
    refined = Iv(np.minimum(delta, widened), np.maximum(delta, widened))
    rows = np.arange(chosen.shape[0])
    own = Iv(pulled.lo[rows, np.maximum(chosen, 0)], pulled.hi[rows, np.maximum(chosen, 0)])
    anchors = hull(point(centre), own)
    anchors = Iv(np.where(chosen < 0, 0.0, anchors.lo), np.where(chosen < 0, 0.0, anchors.hi))
    shift = Iv(-refined.hi[:, None], -refined.lo[:, None])
    stepwise = fp32(add(fp32(add(pulled, Iv(-anchors.hi[:, None], -anchors.lo[:, None])), lane), shift), lane)
    centred = fp32(add(Iv(anchors.lo[:, None], anchors.hi[:, None]),
                       Iv(refined.lo[:, None], refined.hi[:, None])), lane)
    return hull(stepwise, fp32(add(pulled, Iv(-centred.hi, -centred.lo)), lane))


def _scored(cotangents: Iv, slope: Iv | None, grad_scale: float, keeps: np.ndarray, lane: Lane) -> Iv:
    if slope is not None:
        cotangents = fp32(mul(cotangents, slope), lane)
    cotangents = fp32(mul(cotangents, point(grad_scale)), lane)
    return Iv(np.where(keeps, cotangents.lo, 0.0), np.where(keeps, cotangents.hi, 0.0))


def _fast_dq(pulled: Iv, weights: Iv, slope: Iv | None, grad_scale: float, keeps: np.ndarray,
             keys: np.ndarray, records: dict, b: int, h: int, lane: Lane) -> Iv:
    first = _scored(fp32(mul(weights, _centred(pulled, records, b, h, lane, prior=True)), lane), slope,
                    grad_scale, keeps, lane)
    sums = dot(cast(first, BFLOAT16), point(keys), lane)
    if records["fused"]:
        return sums
    ratio = _quotient(point(records["l"][b, h]), point(records["denominator"][b, h]), lane)
    return fp32(mul(sums, Iv(ratio.lo[:, None], ratio.hi[:, None])), lane)


def _fast_rows(pulled: Iv, weights: Iv, summed_own: np.ndarray, keeps: np.ndarray, do: np.ndarray,
               out: np.ndarray, values: np.ndarray, records: dict, b: int, h: int, lane: Lane
               ) -> dict[str, np.ndarray]:
    width = do.shape[-1]
    gamma = width * FLOAT32.unit_roundoff / (1 - width * FLOAT32.unit_roundoff) + (width + 2) * 2.0 ** -52
    chosen = records["chosen"][b, h].astype(np.int64)
    centre = np.where(chosen < 0, 0.0, (do * values[np.maximum(chosen, 0)]).sum(-1))
    magnitudes = (np.abs(do) * (np.abs(out) + np.abs(values).max(0))).sum(-1)
    delta = (do * out).sum(-1) - centre
    prior, anchor = records["prior"][b, h], records["anchor"][b, h]
    reach = gamma * magnitudes + 2 * FLOAT32.unit_roundoff * np.abs(delta)
    own_reach = gamma * magnitudes
    found = {"prior": within(prior, Iv(delta - reach, delta + reach)),
             "anchor": np.where(chosen < 0, anchor == 0.0,
                                within(anchor, Iv(centre - own_reach, centre + own_reach)))}
    total, own = records["l"][b, h], records["denominator"][b, h]
    if records["fused"]:
        found["denominator"] = own == total
        found["delta"] = (records["delta"][b, h] == prior) & (records["lost"][b, h] == 0)
        return found
    found["denominator"] = summed_own
    first = fp32(mul(weights, _centred(pulled, records, b, h, lane, prior=True)), lane)
    first = Iv(np.where(keeps, first.lo, 0.0), np.where(keeps, first.hi, 0.0))
    inverse = _quotient(point(np.ones_like(own)), point(own), lane)
    mass = fp32(mul(point(own), inverse), lane)
    scaled = fp32(mul(summed(first, lane), _quotient(point(total), point(own), lane)), lane)
    found["delta"] = within(
        records["delta"][b, h], fp32(add(point(prior), _quotient(scaled, mass, lane)), lane))
    return found


def _quotient(numerator: Iv, divisor: Iv, lane: Lane) -> Iv:
    positive = divisor.lo > 0
    safe = Iv(np.where(positive, divisor.lo, 1.0), np.where(positive, divisor.hi, 1.0))
    ends = np.stack(np.broadcast_arrays(numerator.lo / safe.lo, numerator.lo / safe.hi,
                                        numerator.hi / safe.lo, numerator.hi / safe.hi))
    found = fp32(Iv(ends.min(0), ends.max(0)), lane)
    lo, hi = found.lo, found.hi
    for _ in range(2):
        lo, hi = stepped(lo, FLOAT32, -np.inf), stepped(hi, FLOAT32, np.inf)
    return Iv(np.where(positive, lo, np.minimum(lo, 0.0)), np.where(positive, hi, np.maximum(hi, 0.0)))


def _accurate_dq(pulled: Iv, weights: Iv, slope: Iv | None, grad_scale: float, keeps: np.ndarray,
                 keys: np.ndarray, records: dict, b: int, h: int, lane: Lane) -> Iv:
    centred = _centred(pulled, records, b, h, lane, prior=True)
    cotangents = fp32(mul(weights, centred), lane)
    coefficients = weights if slope is None else fp32(mul(weights, slope), lane)
    if slope is not None:
        cotangents = fp32(mul(cotangents, slope), lane)
    cotangents = fp32(mul(cotangents, point(grad_scale)), lane)
    cotangents = Iv(np.where(keeps, cotangents.lo, 0.0), np.where(keeps, cotangents.hi, 0.0))
    sums = dot(cotangents, point(keys), lane, parts=(3, 1))
    coefficients = fp32(mul(coefficients, point(grad_scale)), lane)
    coefficients = Iv(np.where(keeps, coefficients.lo, 0.0), np.where(keeps, coefficients.hi, 0.0))
    reach = np.maximum(np.abs(coefficients.lo), np.abs(coefficients.hi))
    rounded = reach * BFLOAT16.unit_roundoff
    keyed = dot(Iv(coefficients.lo - rounded, coefficients.hi + rounded), point(keys), lane)
    slack = ((3 * keys.shape[0] + 8) * FLOAT32.unit_roundoff * (reach @ np.abs(keys))
             + 2.0 ** FLOAT32.emin * reach.sum(-1)[:, None] * np.abs(keys).sum(0)[None, :])
    keyed = Iv(keyed.lo - slack, keyed.hi + slack)
    refined, lost, prior = records["delta"][b, h], records["lost"][b, h], records["prior"][b, h]
    steps = refined - prior, refined + lost - prior
    product = mul(Iv(np.minimum(*steps)[:, None], np.maximum(*steps)[:, None]), keyed)
    twice = 3 * FLOAT32.unit_roundoff * np.maximum(np.abs(product.lo), np.abs(product.hi))
    correction = fp32(Iv(product.lo - twice, product.hi + twice), lane)
    difference = fp32(add(sums, Iv(-correction.hi, -correction.lo)), lane)
    ratio = _quotient(point(records["l"][b, h]), point(records["denominator"][b, h]), lane)
    return fp32(mul(difference, Iv(ratio.lo[:, None], ratio.hi[:, None])), lane)


def _divided(numerator: Iv, divisor: float, lane: Lane) -> Iv:
    found = fp32(Iv(numerator.lo / divisor, numerator.hi / divisor), lane)
    lo, hi = found.lo, found.hi
    for _ in range(2):
        lo, hi = stepped(lo, FLOAT32, -np.inf), stepped(hi, FLOAT32, np.inf)
    return Iv(lo, hi)


def backward_operands(seed: int, width: int = SHAPE[3]):
    import jax.numpy as jnp

    q, k, v = operands(seed, width)
    rng = np.random.default_rng(seed + 7)
    return q, k, v, rng.standard_normal(q.shape, dtype=np.float32).astype(np.dtype(jnp.bfloat16))


def assert_backward_witnessed(seed: int, form: str, *, interpret: bool, lane: Lane | None = None,
                              accurate: bool = False, width: int = SHAPE[3]) -> None:
    import tier_wire

    q, k, v, do = backward_operands(seed, width)
    records = backward_launched(q, k, v, do, form, interpret=interpret, accurate=accurate)
    if not interpret and tier_wire.preparing():
        return
    held = backward_witnessed(q, k, v, do, mask_of(form), records, lane=lane, softcap=CAPS.get(form))
    for name, (rows, inside) in held.items():
        assert rows.any(), name
        assert inside[rows].all(), f"{name}: {int((rows & ~inside).sum())} of {int(rows.sum())} outside"


def assert_two_launches_held_to_their_own_d(*, interpret: bool, lane: Lane | None = None, held: bool = True,
                                            faults: tuple[str, ...] | None = None) -> None:
    import tier_wire

    faults = tuple(TWO_LAUNCH_FAULTS) if faults is None else faults
    q, k, v, do = backward_operands(3)
    records = backward_launched(q, k, v, do, "causal", interpret=interpret, site="two launches")
    if not interpret and tier_wire.preparing():
        return
    assert (records["denominator"] != records["l"]).any(), "two launches ran: the dQ launch's own denominator"
    mask = mask_of("causal")
    dots: dict[tuple[int, int], tuple[Iv, Iv]] = {}
    if held:
        found = backward_witnessed(q, k, v, do, mask, records, lane=lane, dots=dots,
                                   only=frozenset({"dq", "dk", "dv"}))
        assert not sum(refused(found, name) for name in ("dq", "dk", "dv"))
    for fault in faults:
        faulty, at = TWO_LAUNCH_FAULTS[fault]
        assert refused(backward_witnessed(q, k, v, do, mask, faulty(records), lane=lane, dots=dots,
                                          only=frozenset({at})), at), fault


def _anchored(records: dict) -> dict:
    assert (records["chosen"] < 0).all(), "the fast form's output residuals take no anchor key"
    return dict(records, anchor=records["anchor"] + 1.0)


TWO_LAUNCH_FAULTS = {
    "fused": (lambda records: dict(records, delta=records["prior"], lost=np.zeros_like(records["lost"]),
                                   denominator=records["l"]), "dk"),
    "delta": (lambda records: dict(records, delta=records["delta"] * (1 + 2.0 ** -6) + 2.0 ** -6), "delta"),
    "lost": (lambda records: dict(records, lost=1e3 * (np.abs(records["delta"]) + 1.0),
                                  dk=records["dk"] * (1 + 2.0 ** -4) + 2.0 ** -4), "dk"),
    "anchor": (_anchored, "anchor"),
}


def assert_logit_past_its_maximum_held(*, interpret: bool, lane: Lane | None = None) -> None:
    import jax.numpy as jnp
    import tier_wire

    bf16 = np.dtype(jnp.bfloat16)
    _, _, value, dout = backward_operands(5)
    query, key = np.zeros(SHAPE, bf16), np.zeros(SHAPE, bf16)
    query[:, 0, :, 0], key[:, 0, :, 0] = 1, 180
    records = backward_launched(query, key, value, dout, "causal", interpret=interpret,
                                site="past its maximum")
    if not interpret and tier_wire.preparing():
        return
    assert not records["fused"], "two launches ran"
    held = backward_witnessed(query, key, value, dout, mask_of("causal"), records, lane=lane)
    for name, (rows, inside) in held.items():
        assert inside[rows].all(), f"{name}: {int((rows & ~inside).sum())} of {int(rows.sum())} outside"


def assert_contracted_row_held(*, interpret: bool, lane: Lane | None = None) -> None:
    import jax.numpy as jnp
    import tier_wire

    bf16 = np.dtype(jnp.bfloat16)
    _, _, value, dout = backward_operands(6)
    query, key = np.zeros(SHAPE, bf16), np.zeros(SHAPE, bf16)
    query[..., 0], key[..., 0] = 1, 184320
    records = backward_launched(query, key, value, dout, "full", interpret=interpret, site="contracted row")
    if not interpret and tier_wire.preparing():
        return
    assert (records["l"] > SHAPE[1]).all(), f"no fold residual kept: {np.unique(records['l'])}"
    held = backward_witnessed(query, key, value, dout, mask_of("full"), records, lane=lane)
    for name, (rows, inside) in held.items():
        assert inside[rows].all(), f"{name}: {int((rows & ~inside).sum())} of {int(rows.sum())} outside"


def _exact_scores(query, key, value, dout, kept) -> np.ndarray:
    import jax
    import jax.numpy as jnp

    with jax.enable_x64(new_val=True), jax.default_device(jax.devices("cpu")[0]):
        q, k, v, do = (jnp.asarray(np.asarray(x, np.float32), jnp.float64) for x in (query, key, value, dout))
        weights, _ = attention_oracle.float64_weights(q, k, jnp.asarray(kept), None, None)
        group = q.shape[2] // k.shape[2]
        pulled = jnp.einsum("bqhd,bkhd->bhqk", do, jnp.repeat(v, group, axis=2))
        centred = pulled - (weights * pulled).sum(-1, keepdims=True)
        return np.asarray(weights * centred / np.sqrt(q.shape[3]))


def _exact_dk(query, key, scores: np.ndarray) -> np.ndarray:
    q, k = (np.asarray(np.asarray(x, np.float32), np.float64) for x in (query, key))
    group = q.shape[2] // k.shape[2]
    dk = np.einsum("bhqk,bqhd->bkhd", scores, q)
    return np.asarray(nearest(dk.reshape(*dk.shape[:2], k.shape[2], group, -1).sum(3), BFLOAT16), np.float64)


def assert_backward_faults_refused(*, interpret: bool, lane: Lane | None = None,
                                   faults: tuple[str, ...] | None = None) -> None:
    import tier_wire

    faults = tuple(BACKWARD_FAULTS) if faults is None else faults
    q, k, v, do = backward_operands(3)
    names = dict.fromkeys(name for fault in faults for name in BACKWARD_FAULTS[fault][0])
    runs = {name: backward_launched(q, k, v, do, "causal" if name == "accurate" else name,
                                    interpret=interpret, site="faults", accurate=name == "accurate")
            for name in names}
    if not interpret and tier_wire.preparing():
        return
    mask = mask_of("causal")
    dots: dict[tuple[int, int], tuple[Iv, Iv]] = {}
    cached: dict[str, tuple] = {}

    def enclosures_of(name: str) -> tuple:
        if name not in cached:
            cached[name] = _backward_enclosures(q, k, v, do, mask, runs[name], lane=lane, dots=dots,
                                                only=frozenset({"dq", "dk", "dv"}))
        return cached[name]

    for fault in faults:
        names, check = BACKWARD_FAULTS[fault]
        if check is _bent_refused:
            _bent_refused(q, k, v, do, mask, runs[names[0]], lane=lane, enclosures=enclosures_of(names[0]))
        elif check is _parts_refused:
            _parts_refused(q, k, v, do, mask, runs[names[0]], runs[names[1]], lane=lane,
                           enclosures=enclosures_of(names[1]))
        else:
            check(q, k, v, do, mask, *(runs[name] for name in names), lane=lane, dots=dots)


def _bent_refused(q, k, v, do, mask, records: dict, *, lane, enclosures=None, dots=None) -> None:
    enc = (_backward_enclosures(q, k, v, do, mask, records, lane=lane, dots=dots)
           if enclosures is None else enclosures)
    for name, bent in (("dk", 2.0), ("dq", 1.0 + 2.0 ** -6), ("dv", 1.0 - 2.0 ** -6)):
        assert refused(_check_backward_enclosures(
            enc, dict(records, **{name: records[name] * bent})), name), name


def _masked_refused(q, k, v, do, mask, causal: dict, *, lane, dots=None) -> None:
    held = backward_witnessed(q, k, v, do, mask_of("full"), causal, lane=lane, dots=dots,
                              only=frozenset({"dq", "dk", "dv"}))
    assert sum(refused(held, name) for name in ("dq", "dk", "dv"))


def _delta_refused(q, k, v, do, mask, causal: dict, *, lane, dots=None) -> None:
    off = dict(causal, prior=causal["prior"] * (1 + 2.0 ** -6) + 2.0 ** -6,
               delta=causal["delta"] * (1 + 2.0 ** -6) + 2.0 ** -6)
    assert refused(backward_witnessed(q, k, v, do, mask, off, lane=lane, dots=dots,
                                      only=frozenset({"prior"})), "prior")


def _cap_refused(q, k, v, do, mask, capped: dict, *, lane, dots=None) -> None:
    for sloped in (True, False):
        held = backward_witnessed(q, k, v, do, mask, capped, lane=lane, softcap=CAPS["capped"],
                                  sloped=sloped, dots=dots, only=frozenset({"dq", "dk", "dv"}))
        assert [bool(refused(held, name)) for name in ("dq", "dk", "dv")] == [not sloped, not sloped, False]


def _parts_refused(q, k, v, do, mask, causal: dict, accurate: dict, *, lane, enclosures=None,
                   dots=None) -> None:
    enc = (_backward_enclosures(q, k, v, do, mask, accurate, lane=lane, dots=dots)
           if enclosures is None else enclosures)
    scores = _exact_scores(q, k, v, do, mask)
    one_part = nearest(nearest(scores, FLOAT32), BFLOAT16)
    for cotangents, wrong in ((scores, False), (one_part, True)):
        assert bool(refused(_check_backward_enclosures(enc, dict(accurate, dk=_exact_dk(q, k, cotangents))),
                            "dk")) == wrong
    held = _check_backward_enclosures(enc, dict(accurate, dq=causal["dq"], dk=causal["dk"]))
    assert refused(held, "dq") and refused(held, "dk")


def _combine_refused(q, k, v, do, mask, causal: dict, *, lane, dots=None) -> None:
    assert causal["l"][0, 0, 0] == 1.0
    nudged = causal["l"].copy()
    nudged[0, 0, 0] = 1 + 2.0 ** -13
    assert refused(backward_witnessed(q, k, v, do, mask, dict(causal, l=nudged), lane=lane, dots=dots,
                                      only=frozenset({"dq"})), "dq")


def _doubled_refused(q, k, v, do, mask, accurate: dict, *, lane, dots=None) -> None:
    doubled = dict(accurate, denominator=accurate["denominator"] * 2, dv=accurate["dv"] / 2)
    assert refused(backward_witnessed(q, k, v, do, mask, doubled, lane=lane, dots=dots,
                                      only=frozenset({"dv"})), "dv")
    for wrong in (1 + 2.0 ** -13, np.nan):
        nudged = accurate["denominator"].copy()
        nudged[0, 0, 0] = wrong
        assert refused(backward_witnessed(q, k, v, do, mask, dict(accurate, denominator=nudged), lane=lane,
                                          dots=dots, only=frozenset({"dq"})), "dq")


def _row_sums_bounded(q, k, v, do, mask, *, lane, dots=None) -> None:
    del q, k, v, do, mask, dots
    units, zeros = point(np.ones((1, 512))), point(np.zeros((1, 512)))
    summing = attention_lane() if lane is None else lane
    for live, recorded, wrong in ((512, 512.0, False), (512, 512.0 + 3 * 2.0 ** -7, True),
                                  (1, 1.0, False), (1, 1.0 + 2.0 ** -16, True)):
        exact, read = np.float32([live]), np.float32([recorded])
        for total, denominator in ((read, exact), (exact, read)):
            unbounded = _unbounded_denominators(units, units, zeros, np.arange(512)[None] < live, total,
                                                denominator, summing, online=False)
            assert list(unbounded["total"] | unbounded["denominator"]) == [wrong]


BACKWARD_FAULTS = {
    "scaled": (("causal",), _bent_refused),
    "masked": (("causal",), _masked_refused),
    "delta": (("causal",), _delta_refused),
    "capped": (("capped",), _cap_refused),
    "accurate": (("accurate",), _bent_refused),
    "parts": (("causal", "accurate"), _parts_refused),
    "doubled": (("accurate",), _doubled_refused),
    "row sums": ((), _row_sums_bounded),
    "combine": (("causal",), _combine_refused),
}
