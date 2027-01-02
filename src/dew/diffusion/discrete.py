"""Masked (absorbing-state) discrete diffusion, with the interface of the Gaussian one.

The forward process replaces each token with a mask id independently, with
a probability that grows with t in [0, 1]. `MaskingSchedule.alpha(t)` is
the fraction of tokens still visible at t. Training minimizes the
continuous-time negative ELBO of MDLM (Sahoo et al. 2024, "Simple and
Effective Masked Diffusion Language Models"), which is the cross entropy of
the model's prediction at the masked positions, weighted by
-alpha'(t) / (1 - alpha(t)).

Sampling reverses the process one interval at a time. A masked token is
revealed with probability (alpha(s) - alpha(t)) / (1 - alpha(t)), and a
revealed token is drawn from the model's categorical distribution. This is
MDLM's `_ddpm_update`.

`DiscreteProcess` provides what `dew.sampling.sample` needs from a process:
a time grid, an initial state and a denoiser. The denoiser's two outputs
sit where a Gaussian denoiser returns x_0 and epsilon. They are the model's
argmax fill of the masked positions and the log-probabilities the solver
draws from.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax._src import core as jcore

from dew._distributions import counted, draw, row_draw, wellformed
from dew._records import finite
from dew.batch import COORDINATES_FIELD, Variables
from dew.diffusion.block import CanvasGeneration, refuse_ill_formed, through_eos
from dew.diffusion.process import Conditioning
from dew.interop.weights import decoding_storage
from dew.layout import (
    TOKEN_LAYOUT_FIELDS,
    Coordinates,
    coordinates,
    laid_coordinates,
    real_slots,
    token_layout,
    token_positions,
)
from dew.nn import categorical
from dew.nn.inputs import (
    ModelInputs,
    Request,
    continuation_keys,
    local_rows,
    mesh_of,
    numbered_blocks,
    prompt_major,
    unruled_fields,
)
from dew.nn.kernels.options import program
from dew.nn.precision import widened
from dew.nn.protocols import ShiftsLogits, TokenModel, forward_method
from dew.nn.sharding import explicit_spec
from dew.sampling.decoding import top_k_kept

MDLM_STEPS = 128
"""Reveal steps `generate` takes by default, MDLM's `sampling.steps` (configs/config.yaml)."""

SAMPLING_EPS = 1e-3
"""The least training time, MDLM's `training.sampling_eps` (configs/config.yaml)."""

NOISE_REMOVAL_TIME = 1e-5
"""The last time MDLM's sampler reveals at, where it removes the noise left
(`_sample(eps=1e-5)`, kuleshov-group/mdlm@c112c52, diffusion.py:658)."""


class MaskingSchedule(ABC):
    """Sets how fast tokens are masked as t grows.

    `masked_fraction(t)` in [0, 1) is the fraction of tokens masked at t, zero at t = 0, which each schedule
    states in a form exact near zero: the NELBO weight divides by it, and 1 - alpha(t) there keeps only the
    last bits of alpha's rounding. `alpha(t)`, the fraction left unmasked, is its complement.
    """

    @abstractmethod
    def masked_fraction(self, t) -> jax.Array: ...

    @abstractmethod
    def alpha_prime(self, t) -> jax.Array:
        """Return d alpha / dt, which is negative."""

    def alpha(self, t) -> jax.Array:
        return 1 - self.masked_fraction(t)


@dataclass(frozen=True)
class LogLinear(MaskingSchedule):
    """MDLM's log-linear schedule, alpha(t) = 1 - (1 - eps) t.

    The masking rate -log alpha is then linear in log space and the NELBO
    weight is 1 / t.
    """

    eps: float = 1e-3

    def masked_fraction(self, t):
        return (1 - self.eps) * widened(t)

    def alpha_prime(self, t):
        return jnp.full_like(widened(t), -(1 - self.eps))


@dataclass(frozen=True)
class DiscreteProcess:
    """Masks tokens of a vocabulary whose mask token is `mask_id`."""

    schedule: MaskingSchedule = field(metadata={"derived": "preset"})
    mask_id: int
    endpoint: float | None = field(default=None, metadata={"derived": "source"})
    """The time a release's sampling grid runs to (Dream's releases' `eps`): `times` walks
    `linspace(T, endpoint, steps + 1)` with its last point taken to 0, where an `Unmask` step reveals
    every position still masked, as their last step does (`p_transfer = 1`); None is MDLM's grid to
    `NOISE_REMOVAL_TIME` and its closing fill."""
    T = 1.0
    """The fully masked end of the time domain, named `T` as in a Gaussian `Process`."""

    def sample_t(self, key, n: int) -> jax.Array:
        """Return `n` training times stratified over [SAMPLING_EPS, 1), MDLM's antithetic draw.

        Row i draws its own point in the i-th of n strata, so the weights
        1 / t of one batch cover the whole trajectory. The floor at
        SAMPLING_EPS keeps every weight at most 1 / SAMPLING_EPS.
        """
        # MDLM's `_sample_t`, kuleshov-group/mdlm@c112c52, diffusion.py:800-808.
        return self.stratified(jax.random.uniform(key, (n,), jnp.float32), jnp.arange(n), n)

    @staticmethod
    def stratified(uniforms, strata, n: int) -> jax.Array:
        """`sample_t` from a uniform for each row and its stratum of `n`."""
        stratified = (uniforms + strata.astype(jnp.float32)) / n
        return (1 - SAMPLING_EPS) * stratified + SAMPLING_EPS

    def corrupt(self, key, tokens, t) -> tuple[jax.Array, jax.Array]:
        """Return `(masked tokens, is_masked)` at `t`, with one t per row."""
        draws = jax.random.uniform(key, tokens.shape, jnp.float32, out_sharding=explicit_spec(tokens))
        return self.masked(draws, tokens, t)

    def masked(self, draws, tokens, t) -> tuple[jax.Array, jax.Array]:
        """`corrupt` from a uniform draw for each of the tokens: those under `1 - alpha(t)` masked."""
        is_masked = draws < self.schedule.masked_fraction(t)[:, None]
        return jnp.where(is_masked, self.mask_id, tokens), is_masked

    def weight(self, t) -> jax.Array:
        """Return the NELBO weight -alpha'(t) / (1 - alpha(t)) on the masked cross entropy.

        The weight is exactly zero at t = 0. Nothing is masked there, so no
        token contributes, and the quotient itself is undefined.
        """
        t = widened(t)
        return jnp.where(t > 0, -self.schedule.alpha_prime(t) / self.schedule.masked_fraction(t), 0.0)

    def times(self, steps: int) -> jax.Array:
        """MDLM's sampling grid for `steps` reveal steps: `steps + 1` times from
        T to `NOISE_REMOVAL_TIME`, at which `sample`'s closing argmax fills what
        is still masked, as MDLM's noise removal does; with an `endpoint`, the
        release's grid to it, its last point 0."""
        if self.endpoint is None:
            return jnp.linspace(self.T, NOISE_REMOVAL_TIME, steps + 1, dtype=jnp.float32)
        return jnp.linspace(self.T, self.endpoint, steps + 1, dtype=jnp.float32).at[-1].set(0.0)

    def noise(self, key, shape) -> jax.Array:
        """Return x_T, with every position masked.

        `key` is not used, because the fully masked state is a single point
        and needs no random draw.
        """
        return jnp.full(shape, self.mask_id, jnp.int32)

    def denoiser(
        self,
        model: nn.Module,
        params: Variables,
        conditions: Mapping[str, Conditioning] | None = None,
        unconditional: Mapping[str, Conditioning] | None = None,
        *,
        inputs: ModelInputs | None = None,
        mutable_mask: jax.Array | None = None,
    ) -> DiscreteDenoiser:
        if conditions or unconditional is not None:
            raise ValueError("the masked diffusion LM takes no conditions")
        return DiscreteDenoiser(self, model, params, inputs, mutable_mask)

    def generate(self, model: nn.Module, variables: Variables, inputs: ModelInputs | jax.typing.ArrayLike,
                 max_new_tokens: int, *, key: int | jax.Array,
                 n: int = 1, steps: int = MDLM_STEPS, solver: Unmask | Confident | None = None,
                 eos_token_ids: tuple[int, ...] = (), pad_token_id: int = 0,
                 block: int | None = None) -> CanvasGeneration:
        """Generate `max_new_tokens` tokens after each prompt with native MDLM.

        The whole response span starts masked, and `solver` (`Unmask` by
        default) unmasks it over a grid of `steps` times. Each prompt row
        gets `n` continuations in the returned `CanvasGeneration`. Prompt
        tokens never change, including literal mask ids. An EOS token trims
        the finished response, and the tokens after it become
        `pad_token_id`, but it does not end the bidirectional refinement
        early.

        The response continues the prompt's token fields
        (`ModelInputs.extended`): its slots are text, at the positions after
        the prompt's, and the conditioning is the prompt's own.

        With `block`, the response is walked a block at a time, as LLaDA2's
        releases generate (their `generate(block_length=)`): the row's tokens cut
        into blocks of `block` places, counted over its document's real tokens
        from its first (`dew.nn.inputs.numbered_blocks`), and each block holding
        response slots unmasked over its own `steps` with every other slot
        held, in order, each position reading its own block's keys and the
        earlier blocks' alone (the call's `attention_pairwise_mask`), so a block
        sees the clean blocks before it and none after. The last block is
        walked whole, past `max_new_tokens` where it ends inside it, and the
        response kept to `max_new_tokens`; the canvas holds the most slots any
        row's last block holds past its response (`_tail`, none where each
        ends on a block's end), so the model's length must too. A row stops
        once its response holds an end token: a block
        after the one that revealed it is not walked. A block walks at most
        `max_new_tokens` steps, as the release caps its steps.

        Raises `ValueError` when the model does not read the whole row
        (`refuse_causal`), when the prompt plus `max_new_tokens` exceeds the
        `max_seq_len` it declares, or when the inputs include a token field
        a response has no rule to continue.
        """
        solver = Unmask() if solver is None else solver
        if block is not None and (type(block) is not int or block < 1):
            raise ValueError(f"block counts the places a walk unmasks together, got {block!r}")

        def check(canonical: ModelInputs, pooled: bool) -> tuple[ModelInputs, tuple, None]:
            prepared = jax.tree.map(lambda leaf: local_rows(leaf, host=False), canonical)
            _validate_request(model, self, prepared, max_new_tokens, steps, n, eos_token_ids,
                              pad_token_id, block)
            controls = (max_new_tokens, steps, n, self, solver, eos_token_ids, pad_token_id, model, block)
            return prepared, controls, None

        request, _ = Request.prepare(inputs, key, mesh_of(variables), check, phase="masked generation")
        plan = request.plan
        generation = program(
            _generate,
            static_argnames=("model", "process", "solver", "budget", "steps", "n", "eos_ids", "pad_id",
                             "block", "tail"),
            in_shardings=(None, plan.sharding, plan.sharding), out_shardings=(plan.sharding, None))
        operands = (decoding_storage(model, variables), plan.place(request.padded()), plan.keys(request.key))
        with plan.running():
            # The canvas's slots past the responses, the global batch's one count, every rank's alike.
            tail = 0 if block is None or not max_new_tokens else int(jax.device_get(program(
                _tail, static_argnames=("budget", "block"), in_shardings=(plan.sharding,),
                out_shardings=None)(operands[1], max_new_tokens, block)))
            capacity = _capacity(model)
            if capacity is not None and request.inputs.tokens.shape[1] + max_new_tokens + tail > capacity:
                raise ValueError(f"prompt plus max_new_tokens and the {tail} slots its last block holds past "
                                 f"them exceed max_seq_len")
            generated, undefined = generation(model, *operands, self, solver, max_new_tokens, steps, n,
                                              eos_token_ids, pad_token_id, block, tail)
        if bool(jax.device_get(undefined)):
            raise ValueError(REVEALED_UNDEFINED)
        return replace(generated, rows=plan.rows * n, prompt_width=request.inputs.tokens.shape[1])


REVEALED_UNDEFINED = "the model left a position it reveals without a distribution to draw its token from"
"""What a masked walk raises when a revealed position's scores hold no distribution."""


def aligned(model: nn.Module, scores: jax.Array,
            fields: Mapping[str, jax.Array | np.ndarray | Coordinates] | None = None) -> jax.Array:
    """`scores` `[B, S, ...]` per position as the model's predictions of each position's token: its
    own for a model whose logits line up with its inputs (LLaDA's, MDLM's), and for one that declares
    `shifted_logits` (Dream-v0's) the position before's, as its reference shifts them. A position
    that opens its text, the row's first, the first real one after padding and each packed
    document's first in the token `fields`' layout (`token_layout`), reads its own, as the
    reference repeats a row's first: no document reads another's."""
    if not (isinstance(model, ShiftsLogits) and model.shifted_logits):
        return scores
    before = jnp.concatenate([scores[:, :1], scores[:, :-1]], axis=1)
    valid, documents = token_layout(fields or {})
    opens = jnp.zeros(scores.shape[:2], bool).at[:, 0].set(True)
    if valid is not None:
        opens |= valid & ~jnp.concatenate([jnp.zeros_like(valid[:, :1]), valid[:, :-1]], axis=1)
    if documents is not None:
        changes = documents[:, 1:] != documents[:, :-1]
        opens |= jnp.concatenate([jnp.ones_like(documents[:, :1], bool), changes], axis=1)
    return jnp.where(opens.reshape(opens.shape + (1,) * (scores.ndim - 2)), scores, before)


@dataclass(frozen=True)
class DiscreteDenoiser:
    """Maps `(x_t, t)` to `(argmax fill, log-probabilities)` for `model` under `params`.

    The denoiser ignores `t`, because the masked model is conditioned on the
    corruption it sees and not on the time. `Unmask.step` reads the time
    from the process. `t` stays in the signature because `sample` calls
    every denoiser as `(x_t, t)`. The model's full-sequence logits are read
    through its `logits`, or a native module's own forward (`forward_method`).

    The model's own logits at an unmasked position do not matter, since the
    position keeps its token (MDLM's carry-over parameterization). The mask
    token gets zero probability, whatever score the model gives it, because
    it marks corruption and a revealed position must never draw it. When
    `mutable_mask` is given, only masked positions inside it can change.

    A blockwise walk (`DiscreteProcess.generate`'s `block`) names the block it
    walks, `block` `[B, S]`, its prompt slots among them, which a quota of
    reveals spreads over (`Confident`), and the keys each position reads,
    `visible` `[B, S, S]`: its document's real slots through its own block,
    which the model takes as the call's `attention_pairwise_mask`. Once the
    walked block is revealed, a step runs no model.
    """

    process: DiscreteProcess
    model: nn.Module
    params: Variables
    inputs: ModelInputs | None = None
    mutable_mask: jax.Array | None = None
    block: jax.Array | None = None
    visible: jax.Array | None = None

    def masked(self, tokens):
        mask = tokens == self.process.mask_id
        return mask if self.mutable_mask is None else mask & self.mutable_mask

    def __call__(self, x_t, t):
        if self.block is None:
            return self._denoised(x_t)
        # A walked block revealed whole runs no model for the rest of its steps: nothing is left to
        # reveal, and its solver steps no further (`Confident`), so no score is read. One trace gives
        # both the scores' shape and the conditional's model branch.
        closed, (_, scores) = jax.make_jaxpr(self._denoised, return_shape=True)(x_t)
        filled, log_probs = jax.lax.cond(
            jnp.any(self.masked(x_t)),
            lambda tokens: tuple(jcore.eval_jaxpr(closed.jaxpr, closed.consts, tokens)),
            lambda tokens: (tokens, jnp.zeros(scores.shape, scores.dtype)), x_t)
        return filled, log_probs

    def _denoised(self, x_t):
        fields = {} if self.inputs is None else self.inputs.kwargs()
        if self.visible is not None:
            fields = {**fields, "attention_pairwise_mask": self.visible}
        logits = self.model.apply(self.params, x_t, **fields, rngs=None, mutable=False,
                                  capture_intermediates=False,
                                  method=forward_method(self.model, "logits"))
        assert not isinstance(logits, tuple)  # no mutable collections were asked for
        # Normalized in at least fp32 (`dew.nn.categorical`) over the logits each position reads
        # (`aligned`): the reveal draws its categorical from these, and a bf16 log partition would
        # quantize it. The mask token takes no probability.
        logits = aligned(self.model, logits, None if self.inputs is None else self.inputs.token_fields)
        log_probs = categorical.log_probs(logits, jnp.arange(logits.shape[-1]) != self.process.mask_id)
        # A masked position whose scores hold no distribution stays masked: its argmax is no token.
        masked = self.masked(x_t) & wellformed(log_probs)
        filled = jnp.where(masked, jnp.argmax(log_probs, axis=-1), x_t)
        return filled, log_probs


@dataclass(frozen=True)
class Unmask:
    """Integrates a `DiscreteProcess` with MDLM's reverse step from t to s < t.

    Each masked position is revealed with probability
    (alpha(s) - alpha(t)) / (1 - alpha(t)), and a revealed position takes a
    token drawn from the model's categorical distribution at `temperature`,
    its best token at 0 (Dream's releases' `alg='origin'` at their default
    temperature 0, `sample_tokens`). The rest stay masked, as does a position
    whose scores hold no distribution (a NaN), so a walk never commits an
    arbitrary token: generation refuses a response left masked. Stepping any
    other kind of process raises `ValueError`.
    """

    temperature: float = 1.0

    def __post_init__(self) -> None:
        if finite(self.temperature, "temperature") < 0.0:
            raise ValueError(f"temperature is nonnegative, got {self.temperature}")

    def init(self, x, times, process, *, key) -> tuple:
        return ()

    def step(self, x, t, t_next, denoised, log_probs, state, key, process, denoise):
        chance = self._reveal_chance(process, t, t_next)
        reveal_key, token_key = jax.random.split(key)
        reveal = jax.random.uniform(reveal_key, x.shape) < chance[:, None]
        revealed = denoise.masked(x) & reveal
        drawn = self._tokens(log_probs, lambda scores: draw(token_key, scores, revealed, REVEALED_UNDEFINED))
        # A position whose scores hold no distribution stays masked rather than take an arbitrary token.
        return jnp.where(revealed & wellformed(log_probs), drawn, x), state

    def step_rows(self, x, t, t_next, denoised, log_probs, state, keys, process, denoise):
        """`step`, row `i` drawing its reveals and tokens from `keys[i]` alone (`RowSolver`), as the
        row sampled by itself draws them."""
        chance = self._reveal_chance(process, t, t_next)
        split = jax.vmap(jax.random.split)(counted(keys))
        reveal = jax.vmap(lambda key: jax.random.uniform(key, x.shape[1:]))(split[:, 0]) < chance[:, None]
        revealed = denoise.masked(x) & reveal
        drawn = self._tokens(log_probs,
                             lambda scores: row_draw(split[:, 1], scores, revealed, REVEALED_UNDEFINED))
        return jnp.where(revealed & wellformed(log_probs), drawn, x), state

    def _tokens(self, log_probs, drawn):
        """Each position's token: its best at `temperature` 0, else `drawn` from its scores at it."""
        if self.temperature == 0.0:
            return jnp.argmax(log_probs, axis=-1).astype(jnp.int32)
        return drawn(log_probs if self.temperature == 1.0 else log_probs / self.temperature)

    @staticmethod
    def _reveal_chance(process, t, t_next):
        """Each row's chance of revealing a masked position from `t` to `t_next`."""
        if not isinstance(process, DiscreteProcess):
            raise ValueError(
                f"Unmask reveals masked tokens, so it needs a DiscreteProcess and not "
                f"{type(process).__name__}")
        masked = process.schedule.masked_fraction(t)
        return (masked - process.schedule.masked_fraction(t_next)) / masked


@dataclass(frozen=True)
class Confident:
    """LLaDA2's reveal, as its release's `generate` takes it (inclusionAI/LLaDA2.0-mini@dad945c,
    modeling_llada2_moe.py): each step draws every masked position's token from the model's
    distribution at `temperature`, its `top_k` best kept, and reveals the positions whose drawn token
    holds more than `threshold` of that distribution where they number at least the step's quota, else
    the quota's most probable, ties taken in slot order. The quota spreads the walked block's slots, its
    prompt's among them (`DiscreteDenoiser.block`; the slots masked at the walk's first step where no
    block is walked), over the walk's steps as evenly as they divide, the first steps one more, so a
    block is whole by its last step. The mask token is no draw (`DiscreteDenoiser`).

    Two choices are Dew's where the release's code does otherwise: `temperature` 0 takes each
    position's best token, as Dew's samplers do, where the release's `generate` documents greedy
    decoding but still draws, unscaled; and a tie at the quota's edge goes to the earlier slot, which
    `torch.topk` leaves unspecified. At `top_k` 1, where each position's best token is unique and the
    threshold leaves no tie at the quota's edge, the two agree, which tests/test_blockwise_walk.py
    holds over its recording. A step with nothing masked reveals nothing and draws nothing."""

    threshold: float = 0.95
    temperature: float = 1.0
    top_k: int | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold is a probability, got {self.threshold}")
        if finite(self.temperature, "temperature") < 0.0:
            raise ValueError(f"temperature is nonnegative, got {self.temperature}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k keeps at least one token, got {self.top_k}")

    def init(self, x, times, process, *, key) -> tuple[jax.Array, jax.Array, jax.Array]:
        """The step reached, the walk's step count, and each row's slots the quota spreads (set at the
        first step, -1 until then). A process that masks no tokens is refused, as `Unmask` refuses it."""
        if not isinstance(process, DiscreteProcess):
            raise ValueError(f"Confident reveals masked tokens, so it needs a DiscreteProcess and not "
                             f"{type(process).__name__}")
        return (jnp.zeros((), jnp.int32), jnp.asarray(times.shape[0] - 1, jnp.int32),
                jnp.full(x.shape[:1], -1, jnp.int32))

    def step(self, x, t, t_next, denoised, log_probs, state, key, process, denoise):
        def drawn(scores):
            return jax.random.categorical(key, scores, axis=-1).astype(jnp.int32)
        return self._revealed(x, log_probs, state, denoise, drawn)

    def step_rows(self, x, t, t_next, denoised, log_probs, state, keys, process, denoise):
        """`step`, row `i` drawing its tokens from `keys[i]` alone (`RowSolver`)."""
        return self._revealed(x, log_probs, state, denoise, lambda scores: row_draw(keys, scores))

    def _revealed(self, x, log_probs, state, denoise, drawn):
        index, steps, spread = state
        masked = denoise.masked(x) & wellformed(log_probs)
        walked = masked if denoise.block is None else denoise.block
        size = jnp.where(index == 0, jnp.sum(walked, axis=-1, dtype=jnp.int32), spread)
        def revealed(x):
            return self._reveal(x, log_probs, masked, index, steps, size, drawn)
        return jax.lax.cond(jnp.any(masked), revealed, lambda x: x, x), (index + 1, steps, size)

    def _reveal(self, x, log_probs, masked, index, steps, size, drawn):
        scores = log_probs
        if self.top_k is not None:
            scores = top_k_kept(scores, self.top_k)
        if self.temperature not in (0.0, 1.0):
            scores = scores / self.temperature
        scores = categorical.log_probs(scores)
        tokens = jnp.argmax(scores, axis=-1).astype(jnp.int32) if self.temperature == 0.0 else drawn(scores)
        probability = jnp.exp(jnp.take_along_axis(scores, tokens[..., None], -1)[..., 0])
        confidence = jnp.where(masked, probability, -jnp.inf)
        quota = jnp.minimum(size // steps + (index < size % steps), jnp.sum(masked, axis=-1))
        confident = confidence > self.threshold
        # The quota's most confident: each position's rank among its row's, stable in slot order.
        rank = jnp.argsort(jnp.argsort(-confidence, axis=-1, stable=True), axis=-1, stable=True)
        reveal = jnp.where((jnp.sum(confident, axis=-1) >= quota)[:, None], confident,
                           masked & (rank < quota[:, None]))
        return jnp.where(reveal, tokens, x)


@dataclass(frozen=True)
class MDLM:
    """Builds MDLM's masked diffusion process on the log-linear schedule.

    MDLM is Sahoo et al. 2024.
    """

    mask_id: int
    eps: float = 1e-3
    endpoint: float | None = None
    """The time the sampling grid runs to (`DiscreteProcess.endpoint`), None for MDLM's."""

    def __call__(self) -> DiscreteProcess:
        return DiscreteProcess(schedule=LogLinear(eps=self.eps), mask_id=self.mask_id, endpoint=self.endpoint)


def refuse_causal(model: nn.Module) -> None:
    """Raise ValueError unless `model` can fill a masked row: MDLM draws each
    masked slot from the row's full-sequence logits (its `logits`, or a native
    module's own forward: `forward_method`), so every position must read the
    ones after it (`TokenModel` with `causal` False)."""
    name = type(model).__name__
    if forward_method(model, "logits") is None:
        raise ValueError(f"masked generation requires a bidirectional model, and this {name} gives no "
                         f"full-sequence logits: no logits and no forward")
    if not isinstance(model, TokenModel):
        raise ValueError(f"masked generation requires a bidirectional model, and this {name} does not say "
                         f"whether a position reads the ones after it (TokenModel)")
    if model.causal:
        raise ValueError(f"masked generation requires a bidirectional model, and this {name} is causal: "
                         f"no position reads the masked ones after it")


def _validate_request(model: nn.Module, process: DiscreteProcess, inputs: ModelInputs,
                      budget: int, steps: int, n: int, eos_ids: tuple[int, ...], pad_id: int,
                      block: int | None) -> None:
    from dew.nn.protocols import StatesVocabulary

    refuse_causal(model)
    if inputs.tokens.shape[0] < 1:
        raise ValueError("masked generation needs nonempty token rows")
    # A model that declares no vocabulary or capacity is checked for neither, as text generation does.
    refuse_ill_formed(model, inputs, model.vocab_size if isinstance(model, StatesVocabulary) else None,
                      {"max_new_tokens": (budget, 0), "steps": (steps, 1), "n": (n, 1)},
                      {"mask_id": process.mask_id, "pad_token_id": pad_id, "eos_token_ids": eos_ids})
    capacity = _capacity(model)
    if capacity is not None and inputs.tokens.shape[1] + budget > capacity:
        raise ValueError("prompt plus max_new_tokens exceeds max_seq_len")
    unruled = unruled_fields(inputs.token_fields)
    if unruled:
        raise ValueError(f"masked generation cannot extend token fields {unruled}: a response has no "
                         f"rule for their slots (dew.nn.inputs.RESPONSE_FIELDS)")
    positions = token_positions(inputs.token_fields)
    if positions is not None and positions.ndim != 2:
        raise ValueError("positions must be [B, S] logical token positions")


def _capacity(model: nn.Module) -> int | None:
    """The tokens `model` reads at most (`Bounded`), None where it declares none."""
    from dew.nn.protocols import Bounded

    return model.max_seq_len if isinstance(model, Bounded) else None


def _tail(inputs: ModelInputs, budget: int, block: int) -> jax.Array:
    """The most slots any row's last block of `block` places holds past its `budget` response slots
    (`_blocks` over the canvas's places, as the walk counts them): 0 where every response ends on a block's
    end, at most `block - 1`."""
    prompt = inputs.tokens.shape[1]
    blocks, _ = _blocks(_response_inputs(inputs, budget + block - 1, 0)[0], block)
    last = blocks[:, prompt + budget - 1:prompt + budget]
    return jnp.max(jnp.sum((blocks[:, prompt + budget:] == last) & (last >= 0), axis=1))


def _response_inputs(inputs: ModelInputs, width: int, mask_id: int) -> tuple[ModelInputs, jax.Array]:
    """`inputs` extended by `width` masked slots, and which slots may change.

    The prompt's real slots (`real_slots`) and logical positions are written
    out first, so the response's continue from them (`ModelInputs.extended`):
    its slots are real in the rows that hold a prompt, the only rows whose
    slots may change, and count on from the prompt's last real token. The
    positions are the ones the model reads (`Coordinates.places`): the given
    ones, else each real token's place in its packed document, else its rank
    among its row's real tokens, read from the request's `Coordinates` where
    it carries them or from its fields (`token_positions`, `token_layout`),
    and written as its layout's `Coordinates` (`ModelInputs.laid`).
    """
    batch, prompt = inputs.tokens.shape
    fields = inputs.token_fields
    valid = real_slots(fields, (batch, prompt))
    _, segments = token_layout(fields)
    given = laid_coordinates(fields)
    built = coordinates((batch, prompt), segments=segments, valid=valid, positions=token_positions(fields),
                        max_segments=None if given is None else given.max_segments)
    # Each token at its place in its document (`Coordinates.places`), the one layout built once.
    laid = replace(built, positions=built.places())
    rest = {name: value for name, value in fields.items()
            if name not in (*TOKEN_LAYOUT_FIELDS, COORDINATES_FIELD)}
    extended = replace(inputs, token_fields={**rest, COORDINATES_FIELD: laid}).extended(
        jnp.full((batch, width), mask_id, jnp.int32))
    response = jnp.arange(prompt + width) >= prompt
    return extended, real_slots(extended.token_fields, extended.tokens.shape) & response


def _generate(model: nn.Module, variables: Variables, inputs: ModelInputs, keys: jax.Array,
              process: DiscreteProcess, solver: Unmask | Confident, budget: int, steps: int, n: int,
              eos_ids: tuple[int, ...], pad_id: int, block: int | None = None, tail: int = 0
              ) -> tuple[CanvasGeneration, jax.Array]:
    """The compiled body: one masked walk per row, `n` continuations each, and whether a response
    position stayed masked, its scores holding no distribution at every step it would have revealed. A
    block walk's canvas holds `tail` slots past the responses (`_tail`).

    One model call denoises the batch at each step; only the random draws
    map over row keys. Mapping the whole model would batch its kernels too,
    which ragged_dot cannot do with an unmapped expert matrix. A continuation
    keeps tokens up to its first EOS and reports the steps it took.
    """
    from dew.sampling.solvers import RowKeys
    from dew.sampling.walks import sample

    batch, prompt = inputs.tokens.shape
    if budget == 0:
        zeros = jnp.zeros((batch * n,), jnp.int32)
        return (CanvasGeneration(jnp.repeat(inputs.tokens, n, axis=0), zeros, zeros.astype(bool), zeros),
                jnp.zeros((), bool))
    full, mutable = _response_inputs(inputs, budget + tail, process.mask_id)
    blocks = documents = None
    if block is not None:
        # Each row's last block walked whole, through the slot its response's last falls in.
        blocks, documents = _blocks(full, block)
        mutable = mutable & (blocks <= blocks[:, prompt + budget - 1:prompt + budget])
    denoise = process.denoiser(model, variables, inputs=full, mutable_mask=mutable)

    def continued(draw_keys):
        active = jnp.any(mutable, axis=-1)
        if blocks is None or documents is None:
            tokens = sample(denoise, full.tokens, steps, solver=solver, key=RowKeys(draw_keys))
            taken = jnp.where(active, steps, 0)
            unfinished = mutable
        else:
            tokens, taken, unfinished = _blockwise(denoise, full.tokens, blocks, documents,
                                                   min(steps, budget), solver, draw_keys, prompt, eos_ids)
            tokens = tokens[:, :prompt + budget]
        undefined = jnp.any(unfinished[:, :prompt + budget] & (tokens == process.mask_id))
        response, length, ended = jax.vmap(
            lambda row, count: through_eos(row, count, eos_ids, pad_id))(
                tokens[:, prompt:], jnp.where(active, budget, 0))
        return CanvasGeneration(jnp.concatenate([tokens[:, :prompt], response], axis=-1), length,
                                ended, taken), undefined

    generated, undefined = jax.lax.map(continued, continuation_keys(keys, n))
    return prompt_major(generated), jnp.any(undefined)


def _blocks(inputs: ModelInputs, block: int) -> tuple[jax.Array, jax.Array]:
    """Each slot's block of `block` places in `inputs`, counted over its document's real tokens from its
    first (`numbered_blocks`, the counting attention and block routing read), -1 on padding; and each
    slot's document (`segment_ids`, one a row where none), -1 on padding."""
    fields = inputs.token_fields
    rows, length = inputs.tokens.shape
    shape = (rows, length)
    _, segments = token_layout(fields)
    real = real_slots(fields, shape)
    laid = coordinates(shape, segments=segments, valid=real, positions=token_positions(fields))
    documents = jnp.zeros(shape, jnp.int32) if segments is None else jnp.asarray(segments, jnp.int32)
    return numbered_blocks(laid, shape, block), jnp.where(real, documents, -1)


def _blockwise(denoise: DiscreteDenoiser, tokens: jax.Array, blocks: jax.Array, documents: jax.Array,
               steps: int, solver: Unmask | Confident, keys: jax.Array, prompt: int, eos_ids: tuple[int, ...]
               ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One walk of `steps` a block (`DiscreteProcess.generate`'s `block`), in order: each block holding
    a changeable slot of a row still running walked with every other slot held, each position reading
    its document's real slots through its own block (`attention_pairwise_mask`), so no padding, no other
    document and no later block, whatever padding lies between; a padding slot reads itself alone. A row
    stops after the block whose walk revealed an end token among its response (`eos_ids`). A block's
    draws come from each row's key folded with the block's number. Returns the tokens, each row's useful
    refinements (the steps a block of it still held a mask at), and the slots left changeable (those of
    a stopped row's blocks after its end are not)."""
    from dew.sampling.solvers import RowKeys
    from dew.sampling.walks import sample

    batch, length = tokens.shape
    slots = jnp.arange(length)
    real = blocks >= 0
    visible = (real[:, None, :] & (documents[:, :, None] == documents[:, None, :])
               & (blocks[:, None, :] <= blocks[:, :, None]))
    visible = jnp.where(real[:, :, None], visible, slots[:, None] == slots[None, :])
    changeable = jnp.ones_like(real) if denoise.mutable_mask is None else denoise.mutable_mask
    held = replace(denoise, visible=visible)
    response = slots >= prompt
    ends_row = jnp.asarray(eos_ids or (-1,), tokens.dtype)

    def walk(state):
        number, tokens, stop, taken = state
        walked = (blocks == number) & (number <= stop)[:, None]
        stepped = replace(held, mutable_mask=changeable & walked, block=blocks == number)
        folded = jax.vmap(jax.random.fold_in, in_axes=(0, None))(keys, number)
        moving = jnp.any(changeable & walked, axis=-1)

        def walked_through(tokens):
            # Each step's rows still masked after it: a row's useful refinements are its first step and
            # each one after a step that left a mask.
            tokens, left = sample(stepped, tokens, steps, solver=solver, key=RowKeys(folded),
                                  record=lambda x, state, denoised: jnp.any(stepped.masked(x), axis=-1))
            useful = jnp.where(moving, jnp.minimum(steps, 1 + jnp.sum(left, axis=0)), 0)
            return tokens, useful.astype(jnp.int32)
        tokens, useful = jax.lax.cond(jnp.any(moving), walked_through,
                                      lambda tokens: (tokens, jnp.zeros((batch,), jnp.int32)), tokens)
        ended = moving & jnp.any(walked & response & jnp.isin(tokens, ends_row), axis=-1)
        return number + 1, tokens, jnp.where(ended, number, stop), taken + useful

    # From the batch's first changeable block through its last, each row walking until it stops.
    start = jnp.min(jnp.where(changeable, blocks, length))
    last = jnp.max(jnp.where(changeable, blocks, -1))
    _, tokens, stop, taken = jax.lax.while_loop(
        lambda state: state[0] <= last, walk,
        (start, tokens, jnp.full((batch,), length, blocks.dtype), jnp.zeros((batch,), jnp.int32)))
    # A stopped row's later blocks keep their masks, past its end, which its response pads.
    return tokens, taken, changeable & (blocks <= stop[:, None])


__all__ = ["MDLM", "Confident", "DiscreteDenoiser", "DiscreteProcess", "LogLinear", "MaskingSchedule",
           "Unmask", "aligned"]
