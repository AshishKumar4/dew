"""DPM-Solver and DEIS exponential integrators in log-SNR.

Every weight of an update depends on the grid alone, so `init` solves each
step's row of weights once in float64 on the host, from the schedule's own
rates (`_solved_levels`), and a step is its row's weighted sum of the sample,
the model's outputs and their differences (`_weighted`), the differences
taken in the walk before any weight, as the source takes them. The source
computes the same coefficients in float32 inside the walk; their logs of
rates near zero rounded there put the noise-prediction forms several times
the source's error from the float64 truth (rows 13650 to 13653). Each row is
written once, in an array namespace `xp`: NumPy on the host for the table,
jax.numpy in the walk for its derivative in the grid's times (`_timed_weights`).
"""

from __future__ import annotations

import functools
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax import lax

from .common import (
    Tabled,
    Term,
    _apart,
    _check_endpoint_domain,
    _check_gaps,
    _column,
    _half_log_snr,
    _history_gaps,
    _moved,
    _shifted,
    _solved_levels,
    _step_rates,
    _tabled,
    _tapered_orders,
    _timed_weights,
    _unit_noise,
    _weighted,
)

Algorithm = Literal["dpmsolver++", "dpmsolver", "sde-dpmsolver++", "sde-dpmsolver"]


def _dpm_terms(xp, algorithm: str, alpha_s, sigma_s, alpha_t, sigma_t, h):
    """The coefficients of one DPM-Solver algorithm over h, as Diffusers
    writes them: `(a, b, c_midpoint, c_heun, c_2, n)` for
    x_t = a x + b D0 + c D1 + c_2 D2 + n z, with c the midpoint or Heun
    second-order form (the third order takes the Heun one) and z standard
    normal noise the SDE forms add. `dpmsolver++` and `sde-dpmsolver++`
    integrate the clean prediction; the other two integrate eps. In `xp`
    (`_half_log_snr`'s; `sde-dpmsolver`'s c_2 NaN: it has no third order,
    which `DPMSolverMultistep` refuses). Over an
    interval of no length (h 0) the forms a step does not take there are
    0 / 0; `_check_gaps` refuses a grid on which a step takes one."""
    alpha_s = xp.where(alpha_s == 0, 1.0, alpha_s)
    if algorithm == "dpmsolver++":
        phi = xp.expm1(-h)
        # The source's -alpha_t (e^-h - 1). The same scale written from the rates,
        # alpha_t - (sigma_t / sigma_s) alpha_s, cancels two terms of alpha_t's size.
        clean_scale = -(alpha_t * phi)
        return (sigma_t / sigma_s, clean_scale, 0.5 * clean_scale,
                alpha_t * (phi / h + 1.0), -alpha_t * ((phi + h) / h ** 2 - 0.5), 0.0)
    if algorithm == "dpmsolver":
        psi = xp.expm1(h)
        return (alpha_t / alpha_s, -sigma_t * psi, -0.5 * sigma_t * psi,
                -sigma_t * (psi / h - 1.0), -sigma_t * ((psi - h) / h ** 2 - 0.5), 0.0)
    if algorithm == "sde-dpmsolver++":
        decay = -xp.expm1(-2.0 * h)
        return (sigma_t / sigma_s * xp.exp(-h), alpha_t * decay, 0.5 * alpha_t * decay,
                alpha_t * (decay / (-2.0 * h) + 1.0),
                alpha_t * ((decay - 2.0 * h) / (2.0 * h) ** 2 - 0.5),
                sigma_t * xp.sqrt(decay))
    psi = xp.expm1(h)
    # sigma_t sqrt(e^2h - 1), as sigma_t e^h sqrt(1 - e^-2h): sigma_t e^h is the source-scaled alpha_t
    # sigma_s / alpha_s, so no exponential of 2h passes the float's range (sigma 2^70 to 1, e^2h 2^140, whose
    # square root is in range; train 1505's review).
    noise = alpha_t * sigma_s / alpha_s * xp.sqrt(-xp.expm1(-2.0 * h))
    return (alpha_t / alpha_s, -2.0 * sigma_t * psi, -sigma_t * psi, -2.0 * sigma_t * (psi / h - 1.0), xp.nan,
            noise)


def _step_h(xp, alpha_s, lambda_s, sigma_t, lambda_t):
    """h = lambda_t - lambda_s, or 1 where either end is an endpoint (a zero target sigma or a zero source
    alpha), whose step each update writes as its own limit instead; in `xp`."""
    return xp.where((sigma_t <= 0) | (alpha_s == 0), 1.0, lambda_t - lambda_s)


_MULTISTEP = ("x", "denoised", "eps", "first", "second", "noise", "fresh", "shift", "kept")
"""A multistep row's columns: the sample moved by the newest output (`x`, the sample less `shift` times
that output), the clean prediction and the noise read at the sample, the newest output's difference from
the one before (`first`), that one's from the one before it (`second`), the step's unit draw, the draw
less the noise read (`fresh`: the non-++ SDE's terminal limit scales the difference, not each apart), the
shift, and the newest output's weight unshifted (`Moved.kept`)."""


def _multistep_terms(x, denoised, eps, output: str, outputs: jax.Array, noise, row, *, fresh: bool = False
                     ) -> list[Term]:
    """The terms a `_MULTISTEP` row weighs, from the step's output (`output`: its column, `denoised` or
    `eps`) and the history `outputs` (most recent last)."""
    zero = jnp.zeros_like(x)
    first = _apart(outputs[-1], outputs[-2]) if outputs.shape[0] > 1 else zero
    second = _apart(outputs[-2], outputs[-3]) if outputs.shape[0] > 2 else zero
    drawn = zero if noise is None else noise
    moved = _moved(x, denoised if output == "denoised" else eps, row, _column(_MULTISTEP, "shift"),
                   _column(_MULTISTEP, output), _column(_MULTISTEP, "kept"))
    terms: list[Term] = [moved, denoised, eps, first, second, drawn]
    # The draw less the noise read, which the non-++ SDE's terminal limit alone weighs.
    return [*terms, _apart(drawn, eps)] if fresh else terms


@struct.dataclass
class DPMSolverMultistep:
    """DPM-Solver and DPM-Solver++ as multistep integrators in lambda = log(alpha) - log(sigma).

    The papers are Lu et al. (2022, arXiv 2206.00927) and arXiv 2211.01095.
    This covers the four algorithms, three orders and two second-order forms
    of Diffusers 0.34.0's `DPMSolverMultistepScheduler`, with its defaults.

    `dpmsolver++` and `sde-dpmsolver++` integrate the clean prediction, the
    other two eps; the `sde-` forms add the noise term of the SDE solver.
    With h = lambda_t - lambda_s0 over the step and D0, D1, D2 the finite
    differences of the last outputs in lambda, the deterministic `dpmsolver++`
    step is

        x_t = (sigma_t / sigma_s0) x - alpha_t (e^-h - 1) D0 + c D1 + c_2 D2

    with each algorithm's coefficients written as Diffusers writes them. The
    first step has no history and is first order, the second at
    most second. `lower_order_final` is Diffusers' rule verbatim, which acts
    only in a walk under 15 steps: first order on the last step and at most
    second on the one before. `euler_at_final` makes the last step first
    order whatever the length. A zero target forces the clean limit for
    deterministic and ++ updates. The non-++ SDE first-order limit also
    retains alpha_t*sigma_s/alpha_s*(noise-eps); it requires a finite source
    alpha and a final order reduction. That endpoint is an equation-limit
    extension: Diffusers refuses a literal zero-terminal non-++ config.
    EDM uses the ++ algorithms over its existing process.

    DPM-Solver++ 2M with no order taper is order=2,
    algorithm="dpmsolver++", solver_type="midpoint", lower_order_final=False,
    euler_at_final=False.
    """

    order: int = struct.field(pytree_node=False, default=2)
    algorithm: Algorithm = struct.field(pytree_node=False, default="dpmsolver++")
    solver_type: Literal["midpoint", "heun"] = struct.field(pytree_node=False, default="midpoint")
    lower_order_final: bool = struct.field(pytree_node=False, default=True)
    euler_at_final: bool = struct.field(pytree_node=False, default=False)

    def __post_init__(self) -> None:
        if self.order not in (1, 2, 3):
            raise ValueError(f"DPM-Solver has orders 1, 2 and 3, not {self.order}")
        if self.algorithm == "sde-dpmsolver" and self.order == 3:
            raise ValueError("sde-dpmsolver has no third-order update; use order 2 or sde-dpmsolver++")

    def init(self, x, times, process, *, key):
        if self.algorithm == "sde-dpmsolver":
            first_at_end = (self.order == 1 or self.euler_at_final
                            or (self.lower_order_final and times.shape[0] - 1 < 15))
            _check_endpoint_domain(
                process, times, source=True, target=not first_at_end,
                reason="sde-dpmsolver requires finite alpha and a lowered order at sigma zero")
        orders = _tapered_orders(self.order, times.shape[0] - 1, self.lower_order_final, self.euler_at_final)
        alpha, sigma, levels = _solved_levels(process, times)
        # A Heun or third-order coefficient divides by its own step's h too, but at an endpoint, where h
        # is a placeholder (`_step_h`); the midpoint one is 0 with h, and its step stays put.
        divides = [k == 3 or (k == 2 and self.solver_type == "heun") for k in orders]
        spans = [(i, i + 1) for i, divided in enumerate(divides)
                 if divided and sigma[i + 1] > 0 and alpha[i] != 0]
        _check_gaps(levels, _history_gaps(orders) + spans, reason="DPM-Solver's higher orders divide by")
        return _tabled(x, self.order, self._row, len(_MULTISTEP), orders, alpha, sigma)

    def _row(self, xp, order: int, alphas, sigmas, alpha_t, sigma_t):
        """A step's weights at `order` (`_MULTISTEP`) from its source, the latest of `alphas` and `sigmas`
        (`Rows`), to its target, in `xp`."""
        clean, stochastic = self.algorithm.endswith("++"), self.algorithm.startswith("sde")
        alpha_s0, sigma_s0 = alphas[-1], sigmas[-1]
        lambdas = _half_log_snr(xp, alphas, sigmas)
        terminal, from_zero = sigma_t <= 0, alpha_s0 == 0
        h = _step_h(xp, alpha_s0, lambdas[-1], sigma_t, _half_log_snr(xp, alpha_t, sigma_t))
        a, b, c_midpoint, c_heun, c_2, n = _dpm_terms(xp, self.algorithm, alpha_s0, sigma_s0, alpha_t,
                                                      sigma_t, h)
        weights = dict.fromkeys(_MULTISTEP, 0.0)
        weights["x"], weights["denoised" if clean else "eps"], weights["shift"], weights["kept"] = _shifted(
            xp, a, b, alpha_s0 if clean else sigma_s0)
        weights["noise"] = n
        # From a zero alpha, the source's limit: the clean prediction at the target's alpha beside the noise
        # drawn or read at its sigma.
        weights = {name: xp.where(from_zero, 0.0, weight) for name, weight in weights.items()}
        weights["denoised"] = xp.where(from_zero, alpha_t, weights["denoised"])
        drawn = "noise" if stochastic else "eps"
        weights[drawn] = xp.where(from_zero, sigma_t, weights[drawn])
        # D1 = (m0 - m1) / r0 and D2 from the gaps h_0 = r0 h and h_1 = r1 h behind the step.
        if order == 2:
            c = c_midpoint if self.solver_type == "midpoint" else c_heun
            weights["first"] = c * h / (lambdas[-1] - lambdas[-2])
        elif order == 3:
            # The oldest point pure noise, its gap infinite: the step's limit there, the history's second
            # difference weighed by none, formed apart (its gap held at one step before any quotient, so
            # neither a tangent nor a cotangent of the form it replaces meets an infinite gap; train 1505's
            # review).
            endless = alphas[-3] == 0
            r0 = (lambdas[-1] - lambdas[-2]) / h
            r1 = xp.where(endless, h, lambdas[-2] - lambdas[-3]) / h
            # d1 = d1_0 + r0 / (r0 + r1) (d1_0 - d1_1), d2 = (d1_0 - d1_1) / (r0 + r1),
            # d1_0 = first / r0, d1_1 = second / r1.
            weights["first"] = xp.where(endless, c_heun / r0,
                                        (c_heun * (1 + r0 / (r0 + r1)) + c_2 / (r0 + r1)) / r0)
            weights["second"] = xp.where(endless, 0.0, -(c_heun * r0 + c_2) / ((r0 + r1) * r1))
        # At a clean target, its limit: the clean prediction at the target's alpha; the non-++ SDE keeps its
        # noise's limit too.
        limit = {"denoised": alpha_t}
        if self.algorithm == "sde-dpmsolver":
            limit["fresh"] = alpha_t * sigma_s0 / xp.where(from_zero, 1.0, alpha_s0)
        return xp.stack([xp.where(terminal, limit.get(name, 0.0), weights[name]) for name in _MULTISTEP])

    def step(self, x, t, t_next, denoised, eps, state: Tabled, key, process, denoise):
        output = "denoised" if self.algorithm.endswith("++") else "eps"
        dtype = state.rows.dtype
        alpha_t, sigma_t = _step_rates(process, t_next, dtype)
        state = state.push(denoised if output == "denoised" else eps, *_step_rates(process, t, dtype))
        row, timed = state.row(), _timed_weights(state, self._row, self.order, alpha_t, sigma_t)
        noise = _unit_noise(key, x) if self.algorithm.startswith("sde") else None
        stepped = _weighted(row, _multistep_terms(x, denoised, eps, output, state.outputs, noise, row,
                                                  fresh=self.algorithm == "sde-dpmsolver"), timed)
        return stepped.astype(x.dtype), state.advance()


class Singlestep(NamedTuple):
    """`DPMSolverSinglestep`'s state: the output history with every step's
    row of weights and order, and the sample its current group of steps
    started from."""

    history: Tabled
    anchor: jax.Array


_SINGLESTEP = ("anchor", "denoised", "base", "first", "second", "noise", "shift", "kept")
"""A singlestep row's columns: the sample its group started from moved by the model output read there
(`anchor`, less `shift` times `base`; `_shifted`), the clean prediction read now, that output (`base`),
the next two outputs' differences from it, the step's unit draw, the shift, and `base`'s weight unshifted
(`Moved.kept`)."""


@struct.dataclass
class DPMSolverSinglestep:
    """Diffusers 0.34.0's grouped DPM-Solver updates from each group's anchor.

    A group of k model evaluations completes one k-th order update. Orders
    repeat [1, 2] or [1, 2, 3]; an incomplete final group uses lower order,
    as set_timesteps does in the reference. lower_order_final also lowers
    the final complete group, and a zero-sigma target forces final order 1.
    Source-domain checks use that effective order list.

    At alpha=0, clean-prediction midpoint and deterministic Heun groups have
    finite limits. Noise-prediction groups above order 1 and third-order
    SDE Heun groups diverge; initialization rejects those source/grid pairs.
    """

    order: int = struct.field(pytree_node=False, default=2)
    algorithm: Literal["dpmsolver++", "dpmsolver", "sde-dpmsolver++"] = struct.field(
        pytree_node=False, default="dpmsolver++")
    solver_type: Literal["midpoint", "heun"] = struct.field(pytree_node=False, default="midpoint")
    lower_order_final: bool = struct.field(pytree_node=False, default=False)

    def __post_init__(self) -> None:
        if self.order not in (1, 2, 3):
            raise ValueError(f"DPM-Solver has orders 1, 2 and 3, not {self.order}")

    def order_list(self, steps: int) -> list[int]:
        """Reference groups, completing an uneven final group at lower order."""
        if steps == 0:
            return []
        order = self.order
        if self.lower_order_final or steps % order:
            if order == 3:
                if steps % 3 == 0:
                    return [1, 2, 3] * (steps // 3 - 1) + [1, 2] + [1]
                if steps % 3 == 1:
                    return [1, 2, 3] * (steps // 3) + [1]
                return [1, 2, 3] * (steps // 3) + [1, 2]
            if order == 2:
                if steps % 2 == 0:
                    return [1, 2] * (steps // 2 - 1) + [1, 1]
                return [1, 2] * (steps // 2) + [1]
            return [1] * steps
        return list(range(1, order + 1)) * (steps // order)

    def init(self, x, times, process, *, key):
        steps = times.shape[0] - 1
        orders = self.order_list(steps)
        alpha, sigma, levels = _solved_levels(process, times)
        if orders and sigma[-1] == 0:
            orders[-1] = 1
        if self.algorithm == "dpmsolver" and len(orders) > 1 and orders[1] > 1:
            _check_endpoint_domain(
                process,
                times,
                source=True,
                reason="noise-prediction singlestep differences diverge at an alpha=0 anchor",
            )
        if (self.algorithm == "sde-dpmsolver++" and self.solver_type == "heun"
                and 3 in orders[:3]):
            _check_endpoint_domain(process, times, source=True,
                                   reason="third-order SDE Heun differences diverge at an alpha=0 anchor")
        _check_gaps(levels, self._gaps(orders, alpha), reason="DPM-Solver's higher orders divide by")
        return Singlestep(_tabled(x, self.order, self._row, len(_SINGLESTEP), orders, alpha, sigma), x)

    def _gaps(self, orders: list[int], alpha: np.ndarray) -> list[tuple[int, int]]:
        """The pairs of points whose gap each step's update divides by (`_check_gaps`).

        An update of order k reads the k points from its group's anchor, k - 1
        back. Its h runs from the anchor to its target, and its ratios from the
        anchor to each later point, except from an anchor at alpha 0, whose
        limit reads neither. A third-order Heun form also divides by the gap
        between its two latest points, and so does its `dpmsolver++` limit from
        an alpha=0 anchor. A terminal step is first order (`init`)."""
        gaps = []
        for i, k in enumerate(orders):
            anchor = i - k + 1
            finite = alpha[anchor] != 0
            if k > 1 and finite:
                gaps += [(anchor, i + 1), *((anchor, anchor + m) for m in range(1, k))]
            if k == 3 and self.solver_type == "heun" and (finite or self.algorithm == "dpmsolver++"):
                gaps.append((i - 1, i))
        return gaps

    def _row(self, xp, order: int, alphas, sigmas, alpha_t, sigma_t):
        """A step's weights at `order` (`_SINGLESTEP`), from its group's anchor `order - 1` points back
        among `alphas` and `sigmas` (`Rows`) to its target, in `xp`. The outputs from the anchor on are
        m_a = base, then base + first and base + second."""
        clean, stochastic = self.algorithm.endswith("++"), self.algorithm.startswith("sde")
        alpha_a, sigma_a = alphas[-order], sigmas[-order]
        lambdas, lambda_t = _half_log_snr(xp, alphas, sigmas), _half_log_snr(xp, alpha_t, sigma_t)
        terminal, from_zero = sigma_t <= 0, alpha_a == 0
        # An alpha=0 anchor's level held finite where its limit takes the step instead, a unit below the
        # step's other levels, so no form its limit does not take divides by an infinite gap or by none (a
        # level of 0 beside a history read at lambda 0, whose zero cotangent then pulled back NaN: its
        # review's F2).
        held = xp.min(lambdas[1 - order:]) - 1.0 if order > 1 else 0.0
        lambda_a = xp.where(from_zero, held, lambdas[-order])
        h = _step_h(xp, alpha_a, lambda_a, sigma_t, lambda_t)
        a, b, c_midpoint, c_heun, c_2, n = _dpm_terms(xp, self.algorithm, alpha_a, sigma_a, alpha_t, sigma_t,
                                                      h)
        weights = dict.fromkeys(_SINGLESTEP, 0.0)
        weights["anchor"], weights["base"], weights["shift"], weights["kept"] = _shifted(
            xp, a, b, alpha_a if clean else sigma_a)
        weights["noise"] = n
        if order == 2:
            c = c_midpoint if self.solver_type == "midpoint" else c_heun
            weights["first"] = c * h / (lambdas[-1] - lambda_a)
        elif order == 3:
            r0 = (lambdas[-1] - lambda_a) / h
            r1 = (lambdas[-2] - lambda_a) / h
            if self.solver_type == "midpoint":
                weights["second"] = c_heun / r0
            else:
                # d1 = (r0 d1_0 - r1 d1_1) / (r0 - r1), d2 = 2 (d1_1 - d1_0) / (r0 - r1),
                # d1_0 = first / r1, d1_1 = second / r0.
                weights["first"] = (c_heun * r0 - 2 * c_2) / (r1 * (r0 - r1))
                weights["second"] = (2 * c_2 - c_heun * r1) / (r0 * (r0 - r1))
        # The alpha=0 anchor's limit: alpha_t times a clean estimate, beside the noise the SDE draws or the
        # anchor's own share.
        midpoint = 0.5 if self.solver_type == "midpoint" else 1.0
        estimate = {1: {"denoised": 1.0}, 2: {"base": 1.0, "first": midpoint},
                    3: {"base": 1.0, "second": 1.0}}[order]
        if order == 3 and self.solver_type == "heun" and self.algorithm == "dpmsolver++":
            # D1 and D2 combined before the infinite-anchor limit: their divergent leading terms cancel.
            # A clean target's level is infinite, a form its limit does not take: held at the history's,
            # so the quotient pulls back no infinite numerator (its review).
            reach = xp.where(terminal, lambdas[-1], lambda_t)
            share = (reach - lambdas[-1] - 1.0) / (lambdas[-1] - lambdas[-2])
            estimate = {"base": 1.0, "second": 1.0 + share, "first": -share}
        limit = {name: alpha_t * weight for name, weight in estimate.items()}
        if stochastic:
            limit["noise"] = sigma_t
        else:
            limit["anchor"] = sigma_t / sigma_a
        # At a clean target, its limit: the clean prediction at the target's alpha.
        return xp.stack([xp.where(terminal, alpha_t if name == "denoised" else 0.0,
                                  xp.where(from_zero, limit.get(name, 0.0), weights[name]))
                         for name in _SINGLESTEP])

    def step(self, x, t, t_next, denoised, eps, state: Singlestep, key, process, denoise):
        dtype = state.history.rows.dtype
        alpha_t, sigma_t = _step_rates(process, t_next, dtype)
        history = state.history.push(denoised if self.algorithm.endswith("++") else eps,
                                     *_step_rates(process, t, dtype))
        order = history.order()
        anchor = jnp.where(order == 1, x, state.anchor)
        depth = history.outputs.shape[0]
        start = depth - order

        def output(offset: int) -> jax.Array:
            return lax.dynamic_index_in_dim(history.outputs, jnp.minimum(start + offset, depth - 1),
                                            keepdims=False)

        base, row = output(0), history.row()
        noise = _unit_noise(key, x) if self.algorithm.startswith("sde") else jnp.zeros_like(x)
        moved = _moved(anchor, base, row, _column(_SINGLESTEP, "shift"), _column(_SINGLESTEP, "base"),
                       _column(_SINGLESTEP, "kept"))
        terms = [moved, denoised, base, _apart(output(1), base), _apart(output(2), base), noise]
        stepped = _weighted(row, terms, _timed_weights(history, self._row, self.order, alpha_t, sigma_t))
        return stepped.astype(x.dtype), Singlestep(history.advance(), anchor)


def _logs(xp, t, *nodes):
    """log(`t`), 0 at t = 0, and each node's log, in `xp`: where a node is infinite, which the basis then
    weighs by none of the general form, every node's log one of distinct finite stand-ins, so no form a
    basis does not take is a number's division by zero."""
    infinite = functools.reduce(lambda held, node: held | xp.isinf(node), nodes, xp.isinf(nodes[0]))
    logged = [xp.log(xp.where(infinite, float(len(nodes) - place), node)) for place, node in enumerate(nodes)]
    return xp.where(t != 0, xp.log(xp.where(t != 0, t, 1.0)), 0.0), *logged


def _deis_second(xp, t, b, c):
    """Integral of the log-rho Lagrange basis, including t=0 and a node at infinity, in `xp`."""
    log_t, log_b, log_c = _logs(xp, t, b, c)
    general = t * (-log_c + log_t - 1) / (log_b - log_c)
    return xp.where(xp.isinf(b), 0.0, xp.where(xp.isinf(c), t, general))


def _deis_third(xp, t, b, c, d):
    """Integral of the quadratic log-rho basis; an infinite node has zero
    weight, and each other basis loses its corresponding factor, in `xp`."""
    lt, lb, lc, ld = _logs(xp, t, b, c, d)
    numerator = t * (lc * (ld - lt + 1) - ld * lt + ld + lt ** 2 - 2 * lt + 2)
    general = numerator / ((lb - lc) * (lb - ld))
    return xp.where(xp.isinf(b), 0.0, xp.where(xp.isinf(c), _deis_second(xp, t, b, d),
                                               xp.where(xp.isinf(d), _deis_second(xp, t, b, c), general)))


@struct.dataclass
class DEIS:
    """DEIS (Zhang and Chen 2023, arXiv 2204.13902) in its log-rho multistep
    form, Diffusers 0.34.0's `DEISMultistepScheduler`: the exponential
    integrator of eps with the polynomial-in-log(rho) interpolation of the
    last outputs, rho = sigma / alpha, integrated in closed form over the
    step. The first order is DPM-Solver's. Orders grow with the history;
    `lower_order_final` is the same short-walk taper as
    `DPMSolverMultistep`'s. At sigma=0 the integrated log-rho basis retains
    its history terms. An alpha=0 source contributes a node at infinite rho;
    that node's weight vanishes in subsequent finite-interval integrals.
    The outputs' weights sum to the first order's, so a row weighs the
    newest output by that sum and the history by its differences.
    """

    order: int = struct.field(pytree_node=False, default=2)
    lower_order_final: bool = struct.field(pytree_node=False, default=True)

    def __post_init__(self) -> None:
        if self.order not in (1, 2, 3):
            raise ValueError(f"DEIS has orders 1, 2 and 3, not {self.order}")

    def init(self, x, times, process, *, key):
        orders = _tapered_orders(self.order, times.shape[0] - 1, self.lower_order_final, euler_at_final=False)
        alpha, sigma, levels = _solved_levels(process, times)
        _check_gaps(levels, _history_gaps(orders), reason="DEIS's higher orders divide by")
        return _tabled(x, self.order, self._row, len(_MULTISTEP), orders, alpha, sigma)

    @staticmethod
    def _row(xp, order: int, alphas, sigmas, alpha_t, sigma_t):
        """A step's weights at `order` (`_MULTISTEP`) from its source, the latest of `alphas` and `sigmas`
        (`Rows`), to its target, in `xp`."""
        alpha_s0, sigma_s0 = alphas[-1], sigmas[-1]
        weights = dict.fromkeys(_MULTISTEP, 0.0)
        if order == 1:
            # DPM-Solver's first-order step in eps (`_dpm_terms`), the clean endpoint where it reaches none.
            endpoint = (alpha_s0 == 0) | (sigma_t <= 0)
            h = _step_h(xp, alpha_s0, _half_log_snr(xp, alpha_s0, sigma_s0), sigma_t,
                        _half_log_snr(xp, alpha_t, sigma_t))
            a, b, *_ = _dpm_terms(xp, "dpmsolver", alpha_s0, sigma_s0, alpha_t, sigma_t, h)
            weights["x"], weights["eps"], weights["shift"], weights["kept"] = _shifted(xp, a, b, sigma_s0)
            weights = {name: xp.where(endpoint, 0.0, weight) for name, weight in weights.items()}
            weights["denoised"] = xp.where(endpoint, alpha_t, 0.0)
            weights["eps"] = xp.where(endpoint, sigma_t, weights["eps"])
            return xp.stack([weights[name] for name in _MULTISTEP])
        held = alphas == 0
        rhos = xp.where(held, xp.inf, sigmas / xp.where(held, 1.0, alphas))
        rho_t = sigma_t / alpha_t
        nodes = [rhos[-1 - k] for k in range(order)]
        if order == 2:
            coefficients = [_deis_second(xp, rho_t, nodes[k], nodes[1 - k])
                            - _deis_second(xp, nodes[0], nodes[k], nodes[1 - k]) for k in range(2)]
        else:
            others = [(1, 2), (2, 0), (0, 1)]
            coefficients = [_deis_third(xp, rho_t, nodes[k], nodes[p], nodes[q])
                            - _deis_third(xp, nodes[0], nodes[k], nodes[p], nodes[q])
                            for k, (p, q) in enumerate(others)]
        # x_t = alpha_t (x / alpha_s0 + sum_k c_k m_k): the newest output by the coefficients' sum, then
        # m_0 - m_1 by minus the sum of the older ones, m_1 - m_2 by minus the oldest.
        weights["x"], weights["eps"], weights["shift"], weights["kept"] = _shifted(
            xp, alpha_t / alpha_s0, alpha_t * sum(coefficients), sigma_s0)
        weights["first"] = -alpha_t * sum(coefficients[1:])
        if order == 3:
            weights["second"] = -alpha_t * coefficients[2]
        return xp.stack([xp.asarray(weights[name]) for name in _MULTISTEP])

    def step(self, x, t, t_next, denoised, eps, state: Tabled, key, process, denoise):
        dtype = state.rows.dtype
        alpha_t, sigma_t = _step_rates(process, t_next, dtype)
        state = state.push(eps, *_step_rates(process, t, dtype))
        row, timed = state.row(), _timed_weights(state, self._row, self.order, alpha_t, sigma_t)
        stepped = _weighted(row, _multistep_terms(x, denoised, eps, "eps", state.outputs, None, row), timed)
        return stepped.astype(x.dtype), state.advance()
