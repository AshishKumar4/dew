//! The solver boundary's pure checking kernel: what Lean proves of the e-graph's and the MILP
//! solver's outputs (`rust/lean/Rime/Algebra`). Every function here is total over its inputs, reads
//! only slices and integers, and loops only with its exit in the loop condition, so Charon and
//! Aeneas extract it as it is.
//!
//! The shape rules are JAX's own (`jax/_src/lax/lax.py`): each returns `None` exactly where JAX's
//! rule raises, and `Rime.Algebra.Shapes` states them independently of this code.

/// `xs`, copied.
fn copy_dims(xs: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < xs.len() {
        out.push(xs[i]);
        i += 1;
    }
    out
}

/// One dimension of two broadcast operands: equal, or one of them `1` and the result the other
/// (`_try_broadcast_shapes`).
fn dim_join(a: usize, b: usize) -> Option<usize> {
    if a == b {
        Some(a)
    } else if a == 1 {
        Some(b)
    } else if b == 1 {
        Some(a)
    } else {
        None
    }
}

/// `broadcasting_shape_rule` for two operands: a rank-0 operand drops out; otherwise the ranks
/// agree and every dimension joins.
pub fn broadcast2(l: &[usize], r: &[usize]) -> Option<Vec<usize>> {
    if l.is_empty() {
        return Some(copy_dims(r));
    }
    if r.is_empty() {
        return Some(copy_dims(l));
    }
    if l.len() != r.len() {
        return None;
    }
    let mut out = Vec::new();
    let mut joined = true;
    let mut i = 0;
    while joined && i < l.len() {
        match dim_join(l[i], r[i]) {
            Some(d) => out.push(d),
            None => joined = false,
        }
        i += 1;
    }
    if joined { Some(out) } else { None }
}

/// Whether two shapes are equal.
fn same_dims(a: &[usize], b: &[usize]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() && a[i] == b[i] {
        i += 1;
    }
    i == a.len()
}

/// `_select_shape_rule`: the cases share a shape, and the predicate is a scalar or has it.
pub fn select_shape(which: &[usize], x: &[usize], y: &[usize]) -> Option<Vec<usize>> {
    if same_dims(x, y) && (which.is_empty() || same_dims(which, x)) {
        Some(copy_dims(x))
    } else {
        None
    }
}

/// `_clamp_shape_rule`: each bound a scalar or the operand's shape.
pub fn clamp_shape(lo: &[usize], x: &[usize], hi: &[usize]) -> Option<Vec<usize>> {
    if (lo.is_empty() || same_dims(lo, x)) && (hi.is_empty() || same_dims(hi, x)) {
        Some(copy_dims(x))
    } else {
        None
    }
}

/// Marks `axes` in a mask of `rank` axes over `marked`: `None` where an axis is out of range or
/// already marked (the axes of a reduction, a squeeze or a permutation are distinct and in range).
fn mark_axes(rank: usize, axes: &[usize], marked: Vec<bool>) -> Option<Vec<bool>> {
    let mut mask = marked;
    let mut fresh = true;
    let mut i = 0;
    while fresh && i < axes.len() {
        let ax = axes[i];
        if ax < rank && !mask[ax] {
            mask[ax] = true;
        } else {
            fresh = false;
        }
        i += 1;
    }
    if fresh { Some(mask) } else { None }
}

/// The dimensions of `xs` whose axes `mask` leaves unmarked, in order.
fn unmarked_dims(xs: &[usize], mask: &[bool]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut a = 0;
    while a < xs.len() {
        if !mask[a] {
            out.push(xs[a]);
        }
        a += 1;
    }
    out
}

/// `_reduce_op_shape_rule`: distinct in-range axes, removed.
pub fn reduce_shape(xs: &[usize], axes: &[usize]) -> Option<Vec<usize>> {
    match mark_axes(xs.len(), axes, vec![false; xs.len()]) {
        Some(mask) => Some(unmarked_dims(xs, &mask)),
        None => None,
    }
}

/// `_transpose_shape_rule`: `perm` a permutation of the axes, dimension `i` of the result the
/// operand's `perm[i]`.
pub fn transpose_shape(xs: &[usize], perm: &[usize]) -> Option<Vec<usize>> {
    if perm.len() != xs.len() {
        return None;
    }
    match mark_axes(xs.len(), perm, vec![false; xs.len()]) {
        Some(_) => {
            let mut out = Vec::new();
            let mut i = 0;
            while i < perm.len() {
                out.push(xs[perm[i]]);
                i += 1;
            }
            Some(out)
        }
        None => None,
    }
}

/// Whether every axis in `dims` (each below `xs.len()`) has size one.
fn all_unit(xs: &[usize], dims: &[usize]) -> bool {
    let mut i = 0;
    while i < dims.len() && xs[dims[i]] == 1 {
        i += 1;
    }
    i == dims.len()
}

/// `_compute_squeeze_shape`: distinct in-range axes of size one, removed.
pub fn squeeze_shape(xs: &[usize], dims: &[usize]) -> Option<Vec<usize>> {
    match mark_axes(xs.len(), dims, vec![false; xs.len()]) {
        Some(mask) => {
            if all_unit(xs, dims) {
                Some(unmarked_dims(xs, &mask))
            } else {
                None
            }
        }
        None => None,
    }
}

/// Whether each operand dimension is `1` or the target dimension it maps to
/// (`dims[i] < target.len()`, `dims.len() == xs.len()`).
fn fits_target(xs: &[usize], target: &[usize], dims: &[usize]) -> bool {
    let mut i = 0;
    while i < xs.len() && (xs[i] == 1 || xs[i] == target[dims[i]]) {
        i += 1;
    }
    i == xs.len()
}

/// `_broadcast_in_dim_shape_rule`: one distinct target axis per operand axis, each operand
/// dimension `1` or the target's.
pub fn broadcast_in_dim_shape(
    xs: &[usize],
    target: &[usize],
    dims: &[usize],
) -> Option<Vec<usize>> {
    if dims.len() != xs.len() {
        return None;
    }
    match mark_axes(target.len(), dims, vec![false; target.len()]) {
        Some(_) => {
            if fits_target(xs, target, dims) {
                Some(copy_dims(target))
            } else {
                None
            }
        }
        None => None,
    }
}

/// Whether some dimension of `xs` is zero.
fn has_zero(xs: &[usize]) -> bool {
    let mut i = 0;
    while i < xs.len() && xs[i] != 0 {
        i += 1;
    }
    i < xs.len()
}

/// The element count of `xs`, where a `u128` holds it (every array memory can hold): zero where a
/// dimension is, and otherwise the product, whose every prefix is then no larger.
fn element_count(xs: &[usize]) -> Option<u128> {
    if has_zero(xs) {
        return Some(0);
    }
    let mut prod: Option<u128> = Some(1);
    let mut i = 0;
    while i < xs.len() {
        prod = match prod {
            Some(p) => p.checked_mul(xs[i] as u128),
            None => None,
        };
        i += 1;
    }
    prod
}

/// `reshape`: `dimensions`, where given, a permutation of the operand's axes applied first; the
/// element counts agree.
pub fn reshape_shape(xs: &[usize], dims: &[usize], perm: &[usize]) -> Option<Vec<usize>> {
    let permuted = perm.is_empty() || transpose_shape(xs, perm).is_some();
    match (element_count(xs), element_count(dims)) {
        (Some(a), Some(b)) => {
            if permuted && a == b {
                Some(copy_dims(dims))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// `dims` read at each of `axes` (each below `dims.len()`).
fn dims_at(dims: &[usize], axes: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < axes.len() {
        out.push(dims[axes[i]]);
        i += 1;
    }
    out
}

/// `_dot_general_shape_computation` with its rule's checks: the batch and contracted axes pair up
/// with equal dimensions, distinct and in range on each side, and the result is the batch
/// dimensions, then the lhs's free dimensions, then the rhs's.
pub fn dot_shape(
    l: &[usize],
    r: &[usize],
    lb: &[usize],
    rb: &[usize],
    lc: &[usize],
    rc: &[usize],
) -> Option<Vec<usize>> {
    if lb.len() != rb.len() || lc.len() != rc.len() {
        return None;
    }
    let lmask = match mark_axes(l.len(), lb, vec![false; l.len()]) {
        Some(m) => mark_axes(l.len(), lc, m),
        None => None,
    };
    let rmask = match mark_axes(r.len(), rb, vec![false; r.len()]) {
        Some(m) => mark_axes(r.len(), rc, m),
        None => None,
    };
    match (lmask, rmask) {
        (Some(lm), Some(rm)) => {
            let batch = dims_at(l, lb);
            if same_dims(&batch, &dims_at(r, rb)) && same_dims(&dims_at(l, lc), &dims_at(r, rc)) {
                let mut out = batch;
                let lfree = unmarked_dims(l, &lm);
                let rfree = unmarked_dims(r, &rm);
                let mut i = 0;
                while i < lfree.len() {
                    out.push(lfree[i]);
                    i += 1;
                }
                let mut j = 0;
                while j < rfree.len() {
                    out.push(rfree[j]);
                    j += 1;
                }
                Some(out)
            } else {
                None
            }
        }
        _ => None,
    }
}

