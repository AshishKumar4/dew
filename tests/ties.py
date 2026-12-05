"""A kernel's ties (docs/design/testing.md, fast and accurate forms: the accurate form's claim): no group
of a leaf's entries Dew returns equal that the reference keeps apart, their float64 truths spread past the
reference's own error and an ulp (`assert_merges_no_ties`). Read over check 1's own draws where a site
captures them (`assert_as_exact(..., returns=True)`, `EvaluatedDraw`), else drawn here."""

from collections.abc import Mapping

import jax
import numpy as np
from arm_arithmetic import widened
from jax import numpy as jnp
from reference_error import EvaluatedDraw


def _ulp(magnitude: np.ndarray, dtype) -> np.ndarray:
    """The spacing of `dtype`'s values at each `magnitude` (a float64 array): its binade's, or its least
    subnormal's below its normals (`jnp.finfo`, which knows bfloat16)."""
    info = jnp.finfo(dtype)
    exponent = np.frexp(np.maximum(magnitude, float(info.tiny)))[1]
    return np.maximum(np.ldexp(1.0, exponent - 1 - info.nmant), float(info.smallest_subnormal))


def _grouped(mine: np.ndarray, theirs: np.ndarray, exact: np.ndarray,
             held: np.ndarray | None = None):
    """Finite entries of 1D `[N]` or 2D `[R, N]` row arrays sorted by `(row, mine)` with group `starts`."""
    mine, theirs, exact = (np.atleast_2d(x) for x in (mine, theirs, exact))
    rows, cols = mine.shape
    mask = np.isfinite(mine) & np.isfinite(theirs) & np.isfinite(exact)
    if held is not None:
        held = np.atleast_2d(held)
        mask &= np.isfinite(held)
    flat = mask.ravel()
    if not flat.any():
        return None
    row = np.repeat(np.arange(rows, dtype=np.intp), cols)[flat]
    m, t, e = mine.ravel()[flat], theirs.ravel()[flat], exact.ravel()[flat]
    order = np.lexsort((m, row))
    row, m, t, e = row[order], m[order], t[order], e[order]
    starts = np.flatnonzero(np.concatenate([[True], (row[1:] != row[:-1]) | (m[1:] != m[:-1])]))
    h = None if held is None else held.ravel()[flat][order]
    return starts, m.size, t, e, h


def _has_candidate_tie(mine: np.ndarray, theirs: np.ndarray, exact: np.ndarray, dtype) -> bool:
    """Whether any row in `[R, N]` holds a group equal in `mine` and apart in `theirs` that can fail
    `_merged`: for pairs, truths spread past the plain bound; for 3+ equal entries, also past the minimum
    subset bound in case `rounded_fn` yields a non-finite entry on part of the group."""
    grouped = _grouped(mine, theirs, exact)
    if grouped is None:
        return False
    starts, size, kept, true, _ = grouped
    spread_kept = np.maximum.reduceat(kept, starts) - np.minimum.reduceat(kept, starts)
    if not np.any(spread_kept > 0):
        return False
    spread_true = np.maximum.reduceat(true, starts) - np.minimum.reduceat(true, starts)
    err = np.abs(kept - true)
    abs_true = np.abs(true)
    plain = (spread_true > 2 * np.maximum.reduceat(err, starts)
             + _ulp(np.maximum.reduceat(abs_true, starts), dtype))
    counts = np.diff(np.append(starts, size))
    subset = (counts >= 3) & (spread_true > 2 * np.minimum.reduceat(err, starts)
                              + _ulp(np.minimum.reduceat(abs_true, starts), dtype))
    return bool(np.any((spread_kept > 0) & (plain | subset)))


def assert_merges_no_ties(dew_fn, reference_fn, truth_fn, draw, label: str, *, seeds: int,
                          along: int = 1, rounded_fn=None,
                          evaluated: Mapping[int, EvaluatedDraw] | None = None) -> None:
    """A kernel's ties (docs/design/testing.md, fast and accurate forms: the accurate form's claim) over
    `seeds` draws, among a leaf's entries along `along` (an attention leaf's positions, `[B, S, H, D]`'s
    second axis), every other coordinate held: no group of them `dew_fn` returns equal that the reference
    keeps apart, its values (`reference_fn`'s) not all equal and their float64 truths (`truth_fn` on the
    inputs widened) spread past twice the reference's own error over the group (its largest distance from
    the truth: two entries each that far off may meet) and one ulp more, the ulp of the group's largest
    magnitude in the leaf's dtype (each entry's rounding to its dtype moves it at most half its own ulp);
    and, where the site states the roundings any computation in its format makes (`rounded_fn`: the float64
    truth with those intermediates each correctly rounded to the format, an attention's logits), whose
    rounded truths spread past one ulp too. Entries of other rows (another batch, head or channel) are no
    pair the claim holds: equal by chance in a leaf of many, they are no tie its computation made (row
    6302's collisions across batches). A pair a correctly rounded computation merges is no pair the
    reference keeps apart but by its own error: keys an ulp apart whose float64 logits round to one fp32
    logit, which Dew's correctly rounded logits share and the reference's, 0.55 ulps off, split, their dV
    6 ulps apart at the truth (row 6302). When `evaluated` comes from `assert_as_exact(..., returns=True)`,
    its per-seed leaves are read directly without re-running the arms; `rounded_fn` is jitted and evaluated
    lazily only on seeds where some leaf has a candidate group."""
    truth_of = None
    rounded_of = None
    for seed in range(seeds):
        if evaluated is not None and seed in evaluated:
            inputs, found, theirs_all, truth = evaluated[seed]
        else:
            inputs = draw(seed)
            if truth_of is None:
                truth_of = jax.jit(truth_fn)
            with jax.enable_x64(new_val=True):
                truth = jax.tree.leaves(truth_of(*widened(inputs)))
            found = jax.tree_util.tree_leaves_with_path(dew_fn(*inputs))
            theirs_all = jax.tree.leaves(reference_fn(*inputs))
        laid = [(path, np.asarray(mine).dtype,
                 _rows_along(np.asarray(mine, np.float64), along),
                 _rows_along(np.asarray(theirs, np.float64), along),
                 _rows_along(np.asarray(exact, np.float64), along))
                for (path, mine), theirs, exact in zip(found, theirs_all, truth, strict=True)]
        if rounded_fn is not None:
            if not any(_has_candidate_tie(mine_r, theirs_r, exact_r, dtype)
                       for _, dtype, mine_r, theirs_r, exact_r in laid):
                continue
            if rounded_of is None:
                rounded_of = jax.jit(rounded_fn)
            with jax.enable_x64(new_val=True):
                rounded_leaves = jax.tree.leaves(rounded_of(*widened(inputs)))
            held_rows = [_rows_along(np.asarray(x, np.float64), along) for x in rounded_leaves]
        else:
            held_rows = [exact_r for _, _, _, _, exact_r in laid]
        for (path, dtype, mine_r, theirs_r, exact_r), held_r in zip(laid, held_rows, strict=True):
            count, widest = _merged(mine_r, theirs_r, exact_r, held_r, dtype)
            assert not count, (f"{label}{jax.tree_util.keystr(path)} seed {seed}: {count} groups of equal "
                               f"values the reference keeps apart, the widest {widest:.0f} ulps")


def _rows_along(x: np.ndarray, along: int) -> np.ndarray:
    """`x`'s entries as rows along axis `along`, every other coordinate a row of its own (`[rows, along]`); a
    leaf of no such axis one row."""
    if x.ndim <= along:
        return x.reshape(1, -1)
    return np.moveaxis(x, along, -1).reshape(-1, x.shape[along])


def _merged(mine: np.ndarray, theirs: np.ndarray, exact: np.ndarray, held: np.ndarray,
            dtype) -> tuple[int, float]:
    """The ties Dew merges across rows `[R, N]` (or a 1D row `[N]`) that the reference keeps apart
    (`assert_merges_no_ties`), `held` its truths with the format's own roundings (`rounded_fn`'s, else the
    truths): their count and the widest's truths' spread in ulps."""
    grouped = _grouped(mine, theirs, exact, held)
    if grouped is None:
        return 0, 0.0
    starts, _, kept, true, rounded = grouped
    assert rounded is not None

    def spread(x):
        return np.maximum.reduceat(x, starts) - np.minimum.reduceat(x, starts)

    ulp = _ulp(np.maximum.reduceat(np.abs(true), starts), dtype)
    merged = ((spread(kept) > 0) & (spread(true) > 2 * np.maximum.reduceat(np.abs(kept - true), starts) + ulp)
              & (spread(rounded) > ulp))
    return int(merged.sum()), float(np.max(spread(true)[merged] / ulp[merged], initial=0.0))
