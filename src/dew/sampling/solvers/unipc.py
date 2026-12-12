"""UniPC's predictor-corrector updates and their host-prepared coefficient tables."""

from __future__ import annotations

from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from dew.nn.precision import at_least_fp32

from .common import _apart, _check_endpoint_domain, _moved, _push, _shifted, _solved_levels, _split, _weighted


class UniPCState(NamedTuple):
    """`UniPC`'s state: the last `order` model outputs, most recent last; the
    sample its last predictor left from; that predictor's order, which its
    corrector takes (0 before the first predictor, when there is nothing to
    correct); the steps taken and the walk's count; and the walk's grid with
    every interval's coefficients (`_unipc_tables`)."""

    outputs: jax.Array
    last_x: jax.Array
    last_order: jax.Array
    taken: jax.Array
    steps: jax.Array
    grid: jax.Array
    corrector: jax.Array
    predictor: jax.Array


def _unipc_weights(nodes: np.ndarray, hh: np.ndarray, b_h: np.ndarray) -> np.ndarray:
    """Solve the equal-order Vandermonde systems together, one row of nodes per interval.
    The second-order predictor and first-order corrector both take the source's half-weight."""
    columns = nodes.shape[1]
    if columns == 1:
        return np.full_like(nodes, 0.5)
    # Normalize an infinite history node's column by its highest power before solving.
    finite = np.isfinite(nodes)
    normalized, inverse = np.where(finite, nodes, np.sign(nodes)), finite.astype(nodes.dtype)
    powers = np.arange(columns)[:, None]
    matrix = normalized[:, None, :] ** powers * inverse[:, None, :] ** (columns - 1 - powers)
    rhs = np.empty_like(nodes)
    phi, factorial = np.expm1(hh) / hh - 1, 1
    for i in range(columns):
        rhs[:, i] = phi * factorial / b_h
        factorial *= i + 2
        phi = phi / hh - 1 / factorial
    return np.linalg.solve(matrix, rhs[..., None])[..., 0] * inverse ** (columns - 1)


_CORRECTED = ("x", "last_x", "previous", "update")
"""A corrector row's leading columns, each weighing its term in `UniPC.step`: the sample, the sample before
the step moved by the previous output (less the row's last column, its shift, times that output;
`_shifted`), the previous output and this output's change from it; the history's differences from
the previous output follow, older first, then the previous output's weight unshifted (`Moved.kept`) and
the shift last."""

_PREDICTED = ("x", "denoised", "eps")
"""A predictor row's leading columns: the corrected sample moved by this output (less the row's shift
times it), the clean prediction and the noise; the history's differences from this output follow, older
first, then this output's weight unshifted (`Moved.kept`) and the shift last."""


def _unipc_tables(alpha: np.ndarray, sigma: np.ndarray, lambdas: np.ndarray,
                  solver: UniPC) -> tuple[np.ndarray, np.ndarray]:
    """Every interval's UniPC update as coefficients, in float64 on the host.

    A predictor at j and its correction at j+1 use the same interval and history nodes. Keep every
    reachable order, not just the order reached from grid[0]: a walk may start inside the grid.
    The zero-order and disabled corrections are identities.
    """
    order = solver.order
    intervals = max(len(alpha) - 1, 0)
    corrector = np.zeros((intervals, order + 1, len(_CORRECTED) + order + 1))
    predictor = np.zeros((intervals, order, len(_PREDICTED) + order + 1))
    corrector[:, :, 0] = 1
    source, target = (alpha, sigma) if solver.predict_x0 else (sigma, alpha)
    h = np.diff(lambdas)
    hh = -h if solver.predict_x0 else h
    phi = np.expm1(hh)
    b_h = hh if solver.solver_type == "bh1" else phi
    head = source[1:]
    step = np.column_stack(_shifted(np, target[1:] / target[:-1], -head * phi, source[:-1]))
    partner = _PREDICTED.index("denoised" if solver.predict_x0 else "eps")
    base = np.zeros((intervals, predictor.shape[-1]))
    base[:, [0, partner, -1, -2]] = step
    terminal, pure = sigma[1:] <= 0, alpha[:-1] == 0
    base[terminal | pure] = 0
    base[terminal | pure, _PREDICTED.index("denoised")] = alpha[1:][terminal | pure]
    base[pure & ~terminal, _PREDICTED.index("eps")] = sigma[1:][pure & ~terminal]
    if not solver.predict_x0:
        at = np.flatnonzero(terminal & ~pure)
        scale = alpha[at + 1] / alpha[at]
        base[at] = 0
        base[np.ix_(at, [0, partner, -1, -2])] = np.column_stack(
            _shifted(np, scale, -alpha[at + 1] * sigma[at] / alpha[at], sigma[at]))
    indices = np.arange(intervals)
    corrects = (indices + 1 < intervals) & ~np.isin(indices, solver.disable_corrector)
    for level in range(1, min(order, intervals) + 1):
        at = np.arange(level - 1, intervals - (level - 1 if solver.lower_order_final else 0))
        predictor[at, level - 1] = base[at]
        for correcting in (False, True):
            if not correcting and level == 1:
                continue
            j = at[corrects[at] if correcting else ~terminal[at]]
            if not j.size:
                continue
            history = (lambdas[j[:, None] - np.arange(1, level)] - lambdas[j, None]) / h[j, None]
            nodes = np.column_stack((history, np.ones(len(j)))) if correcting else history
            weights = (-head[j] * b_h[j])[:, None] * _unipc_weights(nodes, hh[j], b_h[j])
            if correcting:
                table, rows, slot, start = corrector, j + 1, level, len(_CORRECTED)
                table[rows, slot, 0] = 0
                table[rows[:, None], slot, [1, 2, -1, -2]] = step[j]
                table[rows, slot, _CORRECTED.index("update")] = weights[:, -1]
            else:
                table, rows, slot, start = predictor, j, level - 1, len(_PREDICTED)
            table[rows, slot, start:start + level - 1] = weights[:, :level - 1] / history
    return corrector, predictor


@struct.dataclass
class UniPC:
    """UniPC, a unified predictor and corrector in lambda, as Diffusers 0.34.0's `UniPCMultistepScheduler`.

    UniPC is from Zhao et al. (2023, arXiv 2302.04867). Its weights solve a
    small linear system over the history's positions. Each step first
    corrects the sample the last predictor produced, with
    the model output just read there and that predictor's order, then
    predicts the next sample from the corrected one. `solver_type` picks
    B(h) as h (`bh1`) or e^h - 1 (`bh2`); `predict_x0` integrates the clean
    prediction, otherwise eps. `lower_order_final` caps the order by the
    steps remaining, Diffusers' rule, so the last step is first order;
    `disable_corrector` names the step indices whose predictor's output is
    not corrected. The lowered clean-prediction terminal is alpha_t*x_0;
    epsilon prediction uses the corrected sample with the pre-correction
    epsilon. Initialization rejects an unlowered higher-order zero target.
    At an alpha=0 source, bh1 and epsilon correctors diverge unless the
    first correction is disabled. The finite infinite-node weights use the
    same Vandermonde system with column scaling.

    Every coefficient depends on the grid alone, so `init` solves them in
    float64 for each interval and order, and a step reads
    its interval's row by where `t` sits on that grid and its order from
    the state. A step's `t` is a point of the grid `init` was given.
    """
    # `_unipc_tables` solves the coefficient tables in `init`.

    order: int = struct.field(pytree_node=False, default=2)
    solver_type: Literal["bh1", "bh2"] = struct.field(pytree_node=False, default="bh2")
    predict_x0: bool = struct.field(pytree_node=False, default=True)
    lower_order_final: bool = struct.field(pytree_node=False, default=True)
    disable_corrector: tuple[int, ...] = struct.field(pytree_node=False, default=())

    def __post_init__(self) -> None:
        if self.order < 1:
            raise ValueError(f"UniPC's order is at least 1, not {self.order}")

    def init(self, x, times, process, *, key):
        corrects_source = times.shape[0] > 2 and 0 not in self.disable_corrector
        _check_endpoint_domain(
            process, times,
            source=corrects_source and (not self.predict_x0 or self.solver_type == "bh1"),
            target=not self.lower_order_final and self.order > 1 and times.shape[0] > 2,
            reason="UniPC corrector/predictor requires finite log-SNR at this endpoint")
        alpha, sigma, lambdas = _solved_levels(process, times)
        # The tables hold every division a walk takes: one over an interval of no length is not finite.
        with np.errstate(divide="ignore", invalid="ignore"):
            corrector, predictor = _unipc_tables(alpha, sigma, lambdas, self)
        if not (np.isfinite(corrector).all() and np.isfinite(predictor).all()):
            raise ValueError("two points of the grid have one noise level, an interval of no length that "
                             "UniPC's corrector or higher orders divide by; take fewer steps, another "
                             "spacing or a lower order")
        dtype = at_least_fp32(x.dtype)
        return UniPCState(jnp.zeros((self.order, *x.shape), x.dtype), x, jnp.zeros((), jnp.int32),
                          jnp.zeros((), jnp.int32), jnp.asarray(times.shape[0] - 1, jnp.int32),
                          jnp.asarray(times, jnp.float32), jnp.asarray(_split(corrector, dtype)),
                          jnp.asarray(_split(predictor, dtype)))

    def step(self, x, t, t_next, denoised, eps, state, key, process, denoise):
        interval = jnp.argmin(jnp.abs(state.grid - t.reshape(-1)[0])).astype(state.steps.dtype)
        here = denoised if self.predict_x0 else eps
        history = [state.outputs[-k] for k in range(1, self.order + 1)]
        row = state.corrector[interval, state.last_order]
        previous = history[0]

        def correct(sample):
            moved = _moved(state.last_x, previous, row, row.shape[0] - 1, _CORRECTED.index("previous"),
                           row.shape[0] - 2)
            return _weighted(row, [sample, moved, previous, _apart(here, previous),
                                   *(_apart(older, previous) for older in history[1:])])

        # A disabled or not-yet-started corrector's row is the identity. Its history contributes
        # neither a value nor a derivative, and needs no compensated evaluation.
        x = jax.lax.cond(row[0, 0] == 0, correct, lambda sample: sample.astype(row.dtype), x)
        this_order = jnp.minimum(self.order, state.steps - interval) if self.lower_order_final else self.order
        this_order = jnp.minimum(this_order, state.taken + 1)
        row = state.predictor[interval, this_order - 1]
        partner = _PREDICTED.index("denoised" if self.predict_x0 else "eps")
        moved = _moved(x, here, row, row.shape[0] - 1, partner, row.shape[0] - 2)
        next_x = _weighted(row, [moved, denoised, eps, *(_apart(older, here) for older in history[:-1])])
        return next_x, state._replace(outputs=_push(state.outputs, here), last_x=x, last_order=this_order,
                                      taken=state.taken + 1)
