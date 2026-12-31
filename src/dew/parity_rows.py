"""The statistics check 1 reads of a draw's leaves (`dew.parity`): each value laid in the gate's one format,
an arm's errors from the float64 truth, its rows' size, their error and its shares, and the truths' own rows,
read once for every arm (`_LaidTruths`). In one program on a GPU where the process computes on one, else in
NumPy (`_computed_here`)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np

RESAMPLED = 1 << 15
"""Entries of a chunk's counts (`_resampled_counts`), its resamples times its draws: 256 KiB, which a core's
cache holds while they are drawn, counted and multiplied (40,000 resamples of 2,560 draws in 0.77 s, and in
1.40 s by chunks of 2,000 resamples)."""
RESOLUTION = 1024 * float(np.finfo(np.float64).eps)
"""The smallest row float64 resolves, over its leaf's size: a row below it is
float64's own rounding of the leaf (a packed row's padding at 4e-19 of a
leaf at 1e-3), a zero `rows_over` sizes by the reference's row. 1024
roundings is the longest chain the suite's oracles allow
(`assert_computes_the_oracle`); a row at a float32 resolution is ten orders
above it."""


def _row_squares(rows, xp=np):
    """Normalize along the last axis, retaining signs for the projection on the truth. Nonfinite
    rows contribute no share and retain their failure in the finiteness mask."""
    rows = xp.asarray(rows)
    magnitude = xp.asarray(xp.abs(rows), xp.float64)
    largest = (xp.max(magnitude, axis=-1, keepdims=True) if rows.shape[-1]
               else xp.zeros((*rows.shape[:-1], 1)))
    finite = xp.isfinite(largest)
    scale = xp.where(finite & (largest > 0), largest, 1.0)
    unit = xp.where(finite, rows, 0.0) / scale
    scaled = xp.where(finite, magnitude, 0.0) / scale if xp.iscomplexobj(rows) else unit
    return unit, finite, scale, xp.sum(xp.square(scaled), axis=-1)


def _scaled_rms(rows, xp=np, squares=None):
    """Each row's root mean square of its magnitudes (`_laid`), the row scaled by its largest first, so no
    square overflows (row 1628): zero for a row of zeros, NaN for a row holding an infinity or a NaN,
    selected, never computed. In numpy, or in `xp` (jax.numpy, inside check 1's programs,
    `_computed_here`); `squares`, the rows' `_row_squares` where the caller read them already."""
    _, finite, scale, summed = _row_squares(rows, xp) if squares is None else squares
    rms = scale[..., 0] * xp.sqrt(summed / xp.shape(rows)[-1])
    return xp.where(finite[..., 0], rms, xp.nan)


def _row_sizes(truth, terms=None, *, xp=np, squares=None) -> tuple:
    """A float64 truth leaf's rows, of rank one or more (a vector one row, `_width`): each row's own RMS
    (`_scaled_rms`), and its size,
    the RMS or, with the leaf's float64 `terms` (`float64_terms`), the larger of it and its terms' RMS,
    where that is past RESOLUTION of the leaf's size, else zero. The leaf's size is taken as its rows' are:
    its RMS, or with terms the larger of it and its terms' RMS, so a row sized by what it sums is held
    against a leaf sized by what it sums (ledger 2442: check 1 sizes by terms
    as the one-draw rule's `row_errors` does). The gate's one sizing of a row: one draw's (`row_errors`)
    and check 1's own (`_truth_rows`), in NumPy or in `xp`, as `_computed_here` computes a draw's
    statistics (on its GPUs where it has one, an array a GPU holds where it is, else in NumPy); `squares`,
    its rows' `_row_squares` where the caller read them already."""
    rows = truth.reshape(-1, truth.shape[-1])
    own, leaf = _scaled_rms(rows, xp, squares), xp.sqrt(xp.mean(xp.square(xp.abs(truth))))
    if terms is None:
        return own, xp.where(own > RESOLUTION * leaf, own, 0.0)
    sized = xp.maximum(own, _scaled_rms(terms.reshape(rows.shape), xp))
    leaf = xp.maximum(leaf, xp.sqrt(xp.mean(xp.square(xp.abs(terms)))))
    return own, xp.where(sized > RESOLUTION * leaf, sized, 0.0)


def _computed_here(program, *trees):
    """`program(*trees, xp=...)` in float64, its small results on the host: in one compiled program on a
    GPU where the process computes on one, every array placed there that does not live on one already
    (a host's NumPy truth, a CPU array), whose float64 arithmetic keeps subnormals as numpy does (IEEE's),
    so a draw's statistics over a model's every parameter run on the GPU's float64 units, not on the host
    (testing.md: a float64 truth's array math is a GPU's where one is booked; on a GPU host they ran its
    sites' statistics in NumPy for half an hour, ledger 6795); else in numpy, on a CPU (XLA:CPU reads a
    subnormal float64 as zero, `1e-310 != 0` false there, and a TPU has no float64)."""
    if _on_host(*trees):
        return program(*trees, xp=np)
    gpu = next(device for device in jax.local_devices() if device.platform == "gpu")

    def placed(leaf):
        # Its host values put uncommitted on this process's first GPU, so the program lays them beside the
        # arrays a GPU already holds, sharded or not: a CPU array's own put would keep it on the CPU.
        on_gpu = isinstance(leaf, jax.Array) and all(device.platform == "gpu" for device in leaf.devices())
        return leaf if leaf is None or on_gpu else jax.device_put(np.asarray(leaf))

    with jax.enable_x64(new_val=True), jax.default_device(gpu):
        held = jax.tree.map(placed, trees, is_leaf=lambda leaf: leaf is None)
        return jax.device_get(_compiled(program)(*held))


def _on_host(*trees) -> bool:
    """Whether `_computed_here` computes over `trees` in NumPy on this host: it holds no GPU, or `trees` no
    array."""
    return (not any(leaf is not None for leaf in jax.tree.leaves(trees))
            or not any(device.platform == "gpu" for device in jax.local_devices()))


@functools.cache
def _compiled(statistics):
    """`statistics` over jax.numpy compiled through Dew's compile point (`options.program`) once a process,
    its cache keyed by the leaves' layouts."""
    from dew.nn.kernels import options

    return options.program(functools.partial(statistics, xp=jnp))


def _width(leaf) -> int:
    """A leaf's row width: its last axis's, a vector's its own (one row), 0 for a scalar, which has no
    rows."""
    return np.shape(leaf)[-1] if np.ndim(leaf) >= 1 else 0


def _wide(leaf) -> type[np.float64] | type[np.complex128]:
    """The format the gate reads `leaf` in: float64, complex128 for a complex leaf. The gate reads a value's
    magnitude and an error's (`_scaled_rms`), so an error in a complex value's imaginary part is the gate's
    as one in its real part is."""
    return np.complex128 if np.iscomplexobj(leaf) else np.float64


def _laid(leaf, xp):
    """`leaf` in the gate's format (`_wide`), in C order: its sums run alike whatever layout it came in
    (numpy's follow memory order; a compiled program's leaves are C-ordered)."""
    # Its own shape kept: numpy lays a scalar out as one value of rank one, which has a row a scalar has not.
    return (np.ascontiguousarray(leaf, _wide(leaf)).reshape(np.shape(leaf)) if xp is np
            else jnp.asarray(leaf, _wide(leaf)))


def _truth_rows(truths, terms, *, xp, squares=None):
    """Each truth leaf's rows' own RMS and size (`_row_sizes`, with the leaf's float64 terms where `terms`
    holds them), and whether its every value is finite. A scalar leaf has no rows (`_width`). `squares`,
    each leaf's rows' `_row_squares` where the caller read them already (`_LaidTruths.of`)."""
    found = []
    for at, (truth, term) in enumerate(zip(truths, terms, strict=True)):
        truth = _laid(truth, xp)
        if not _width(truth):
            found.append((np.zeros(0), np.zeros(0), xp.isfinite(truth).all()))
            continue
        own, sizes = _row_sizes(truth, None if term is None else _laid(term, xp), xp=xp,
                                squares=None if squares is None else squares[at])
        found.append((own, sizes, xp.isfinite(truth).all()))
    return found


def _discrete_errors(reference, truth, xp):
    """A discrete leaf's errors (integers, booleans), taken in its own representation before the gate's
    float64 (`_laid`): its values' differences exact, where float64 rounds integers past 2^53 alike and
    would make two that differ by one agree (row 13543); None for a leaf of floats. Each value is laid in
    unsigned 64 bits by its order (a signed one's sign bit flipped), its difference the larger less the
    smaller, which wraps at no extreme, then signed and read in float64 (exact below 2^53). Leaves of
    signed and unsigned values apart are refused: no one order of 64 bits holds both; a boolean takes the
    other's."""
    held, true = xp.asarray(reference), xp.asarray(truth)
    if not all(xp.issubdtype(leaf.dtype, xp.integer) or leaf.dtype == bool for leaf in (held, true)):
        return None
    # A boolean's 0 and 1 hold either order: the other leaf's names it.
    signed = {bool(xp.issubdtype(leaf.dtype, xp.signedinteger)) for leaf in (held, true)
              if leaf.dtype != bool} or {False}
    if len(signed) > 1:
        raise ValueError(f"a discrete leaf of {held.dtype} against a truth of {true.dtype}: its signed and "
                         "unsigned values hold no one order to compare")

    def ordered(leaf):
        if signed == {True}:
            return leaf.astype(xp.int64).astype(xp.uint64) ^ xp.uint64(1 << 63)
        return leaf.astype(xp.uint64)

    held, true = ordered(held), ordered(true)
    apart = (xp.maximum(held, true) - xp.minimum(held, true)).astype(_wide(reference))
    return xp.where(held >= true, apart, -apart)


def residual(arm, truth, xp=np):
    """`arm`'s error from its `truth`, elementwise in the gate's format: a discrete leaf's in its own
    representation (`_discrete_errors`: 2^53 and 2^53 + 1 one apart, where float64 holds them equal), a
    float leaf's its values less its truth's, each laid as the gate lays it (`_laid`). The one residual
    every evidence reads, pooled and per example, live and recorded (`_error_rows`, `example_mse`,
    `example_worst`)."""
    errors = _discrete_errors(arm, truth, xp)
    return _laid(arm, xp) - _laid(truth, xp) if errors is None else errors


def _laid_residual(arm, truth, xp, laid=None):
    """`arm` and `truth` laid as the gate lays them (`_laid`) and `arm`'s error from its truth
    (`residual`'s rule), each leaf widened once: `laid`, the truth laid where the caller laid it already."""
    values, laid = _laid(arm, xp), _laid(truth, xp) if laid is None else laid
    errors = _discrete_errors(arm, truth, xp)
    return values, laid, values - laid if errors is None else errors


def _error_rows(references, truths, *, xp, laid=None, truth_squares=None):
    """Each reference leaf against its truth: its mean squared error's log (`log_mean_square`), whether
    its every value is finite, and its error's rows' RMS (`_scaled_rms`) and largest share
    (`_largest_share`). `laid` and `truth_squares`, each truth laid (`_laid`) and its rows' `_row_squares`
    where the caller read them already (`_LaidTruths.of`), None where it did not."""
    found = []
    for at, (reference, truth) in enumerate(zip(references, truths, strict=True)):
        values, truth, errors = _laid_residual(reference, truth, xp, None if laid is None else laid[at])
        width = _width(truth)
        rows = errors.reshape(-1, width) if width else xp.zeros((0, 1))
        truth_rows = truth.reshape(-1, width) if width else xp.zeros((0, 1))
        squares = _row_squares(rows, xp)
        held = None if truth_squares is None else truth_squares[at]
        found.append((log_mean_square(errors, xp), xp.isfinite(values).all(), _scaled_rms(rows, xp, squares),
                      _largest_share(rows, xp, squares), _collinear_share(squares, truth_rows, xp, held)))
    return found


def log_mean_square(errors, xp=np):
    """The natural log of `errors`' mean square, its errors over their largest magnitude first, so an error
    below 2^-537, whose square float64 holds as zero, keeps its value: -inf where every error is zero, the
    largest's own (+inf, a NaN) where it is not finite. In numpy, or in `xp` (jax.numpy, inside check 1's
    programs)."""
    largest = xp.max(xp.abs(errors))
    finite = xp.isfinite(largest) & (largest > 0)
    held = xp.where(finite, largest, 1.0)
    # Each case's logs of its own operands alone: a zero's -inf selected, never computed (NumPy warns of it).
    scaled = 2 * xp.log(held) + xp.log(xp.where(finite, xp.mean(xp.square(xp.abs(errors) / held)), 1.0))
    unscaled = 2 * xp.log(xp.where(largest == 0, 1.0, largest))
    return xp.where(finite, scaled, xp.where(largest == 0, -xp.inf, unscaled))


def _largest_share(rows, xp=np, squares=None):
    """A nonzero row's largest scaled magnitude is one."""
    total = (_row_squares(rows, xp) if squares is None else squares)[3]
    return xp.where(total > 0, 1.0 / xp.where(total > 0, total, 1.0), 0.0)


def _collinear_share(squares, truth_rows, xp, truth_squares=None):
    """Each row's squared error along the truth, |<e,t>|² / (<e,e> <t,t>). For complex rows,
    keep the Hermitian products' rounding distinct from squaring the magnitude. `truth_squares`, the truth
    rows' `_row_squares` where the caller read them already."""
    eu, _, _, ee = squares
    tu, _, _, tt = _row_squares(truth_rows, xp) if truth_squares is None else truth_squares

    def conj(value):
        return xp.conj(value) if xp.iscomplexobj(value) else value
    if xp.iscomplexobj(eu):
        ee = xp.sum(xp.real(eu * conj(eu)), axis=1)
    if xp.iscomplexobj(tu):
        tt = xp.sum(xp.real(tu * conj(tu)), axis=1)
    et = xp.sum(eu * conj(tu), axis=1)
    denom = ee * tt
    return xp.where(denom > 0, xp.real(et * conj(et)) / xp.where(denom > 0, denom, 1.0), 0.0)


@dataclasses.dataclass(frozen=True)
class _LaidTruths:
    """Rows shared across arms. `laid` indexes nonempty leaves, `counts` counts their rows and
    `own` holds their RMS values. `sizes` marks rows below RESOLUTION with zero. CPU comparisons
    reuse the C-order truth values and row squares. GPU comparisons keep only the row statistics.
    """

    truths: list
    laid: list[int]
    counts: np.ndarray
    own: np.ndarray
    sizes: np.ndarray
    finite: np.ndarray
    wide: list | None = None
    squares: list | None = None

    @staticmethod
    def of(truths, terms=None) -> "_LaidTruths":
        """`truths` laid, each row sized by its own RMS or, given each leaf's float64 `terms`
        (`float64_terms`), by the larger of it and its terms' RMS, as `row_errors` sizes a row that
        cancels (`assert_as_exact`'s `terms`); a leaf no sum made is its own size."""
        laid = [at for at, truth in enumerate(truths) if np.size(truth)]
        leaves = [truths[at] for at in laid]
        term_leaves = [None if terms is None else terms[at] for at in laid]
        wide = squares = None
        if _on_host(leaves, term_leaves):
            wide = [_laid(leaf, np) for leaf in leaves]
            squares = [_row_squares(leaf.reshape(-1, _width(leaf))) if _width(leaf) else None
                       for leaf in wide]
            found = _truth_rows(wide, term_leaves, xp=np, squares=squares)
        else:
            found = _computed_here(_truth_rows, leaves, term_leaves)
        return _LaidTruths(truths, laid, np.asarray([np.size(truths[at]) // _width(truths[at])
                                                     if _width(truths[at]) else 0 for at in laid], np.int64),
                           np.concatenate([np.zeros(0), *(np.asarray(own) for own, _, _ in found)]),
                           np.concatenate([np.zeros(0), *(np.asarray(sizes) for _, sizes, _ in found)]),
                           np.asarray([finite for _, _, finite in found], bool), wide, squares)
