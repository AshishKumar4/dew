"""Entropy-bounded block generation for a shared-weight diffusion language model.

Algorithm 1 of the DiffusionGemma Technical Report (2608.00146): initialize a
uniform canvas, refine it with tempered self-conditioning, stop stable and
confident rows, and commit the final argmax canvas through the causal
encoder. The compiled loops keep fixed bounds and mask finished rows,
including their step counts.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Generic

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, struct
from typing_extensions import TypeVar, get_protocol_members

from dew._distributions import draw, wellformed
from dew.batch import Variables, token_id, token_ids
from dew.inputs.spec import Field
from dew.interop.weights import decoding_storage
from dew.layout import coordinates, real_slots
from dew.nn import categorical
from dew.nn.inputs import (
    ModelInputs,
    Request,
    continuation_keys,
    host_rows,
    local_ids,
    local_rows,
    mesh_of,
    next_position,
    prompt_major,
)
from dew.nn.kernels.options import program
from dew.nn.protocols import BlockDenoiser

ArrayT = TypeVar("ArrayT", bound=jax.Array | np.ndarray, default=jax.Array, covariant=True)


@struct.dataclass
class CanvasGeneration(Generic[ArrayT]):
    """Carries a prompt plus its padded response, with no autoregressive
    likelihood claim.

    ``lengths`` counts response tokens including the first EOS, not prompt
    tokens. ``decoder_steps`` counts useful refinements per row across
    canvases. ``terminated`` distinguishes EOS from the requested token
    limit. A request for ``n`` continuations per prompt gives every array
    ``[B * n, ...]`` rows, each prompt's continuations together and in prompt
    order.

    Arrays keep the placement the task ran with. ``host()`` reads this
    process's ``rows`` real rows back, and ``text`` decodes them through the
    bound processor.
    """

    tokens: ArrayT
    lengths: ArrayT
    terminated: ArrayT
    decoder_steps: ArrayT
    rows: int | None = struct.field(pytree_node=False, default=None)
    prompt_width: int | None = struct.field(pytree_node=False, default=None)
    decoder: Callable[[jax.typing.ArrayLike, jax.typing.ArrayLike, int], tuple[str, ...]] | None = (
        struct.field(pytree_node=False, default=None)
    )

    def host(self) -> CanvasGeneration[np.ndarray]:
        """This process's real rows as host arrays, without the padding a
        row plan added to fill the devices."""
        return jax.tree.map(lambda leaf: host_rows(leaf, self.rows), self)

    @functools.cached_property
    def text(self) -> tuple[str, ...]:
        """Each real row's response, decoded on first access (`row_texts`)."""
        # dew.sampling reads the discrete denoisers, which read this module.
        from dew.sampling.text import row_texts

        return row_texts(self.decoder, self, self.prompt_width)


def refuse_non_denoiser(model: nn.Module) -> None:
    """Raise TypeError naming the `BlockDenoiser` operations `model` lacks, if it lacks any."""
    if not isinstance(model, BlockDenoiser):
        missing = sorted(name for name in get_protocol_members(BlockDenoiser) if not hasattr(model, name))
        raise TypeError(f"block generation runs a block denoiser (BlockDenoiser), and this "
                        f"{type(model).__name__} has no {', '.join(missing)}")


@struct.dataclass
class CanvasState:
    """What one canvas carries between refinement steps.

    `logits` are the previous step's, which self-conditioning reads; a new
    canvas starts at zeros. `stable_steps` counts consecutive identical
    argmax canvases, and `finished` marks the rows a stop test ended.
    """

    canvas: jax.Array
    logits: jax.Array
    argmax: jax.Array
    stable_steps: jax.Array
    finished: jax.Array
    decoder_steps: jax.Array


@dataclass(frozen=True)
class BlockProcess:
    """Runs uniform-vocabulary diffusion with the published entropy-bound
    sampler.

    The temperature reads the steps remaining, N through 1, rather than a
    second independently configured time grid. Stability counts previous
    identical argmax canvases, so threshold one needs two matching
    predictions.
    """

    canvas_length: int
    vocab_size: int
    t_max: float = 0.8
    t_min: float = 0.4
    entropy_bound: float = 0.1
    max_steps: int = 48
    stability_threshold: int = 1
    confidence_threshold: float = 0.005

    def __post_init__(self):
        for name in ("canvas_length", "vocab_size", "max_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (isinstance(self.stability_threshold, bool)
                or not isinstance(self.stability_threshold, int) or self.stability_threshold < 0):
            raise ValueError("stability_threshold must be a nonnegative integer")
        if not (math.isfinite(self.t_min) and math.isfinite(self.t_max)
                and 0 < self.t_min <= self.t_max):
            raise ValueError("temperatures t_min/t_max must be finite with 0 < t_min <= t_max")
        for name in ("entropy_bound", "confidence_threshold"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")

    def temperature(self, remaining: jax.typing.ArrayLike) -> jax.Array:
        return self.t_min + (self.t_max - self.t_min) * jnp.asarray(remaining) / self.max_steps

    def noise(self, key: jax.Array, shape: Sequence[int]) -> jax.Array:
        return jax.random.randint(key, shape, 0, self.vocab_size, jnp.int32)

    def temper(self, logits: jax.typing.ArrayLike, remaining: jax.typing.ArrayLike) -> jax.Array:
        return jnp.asarray(logits, jnp.float32) / self.temperature(remaining)

    def accept(self, current: jax.typing.ArrayLike, denoised: jax.typing.ArrayLike,
               logits: jax.typing.ArrayLike) -> tuple[jax.Array, jax.Array]:
        """Accepts the lowest-entropy tokens whose cumulative entropy fits the bound."""
        entropy = categorical.entropy(jnp.asarray(logits))
        order = jnp.argsort(entropy, axis=-1, stable=True)
        ranked = jnp.take_along_axis(entropy, order, axis=-1)
        chosen = jnp.cumsum(ranked, axis=-1) - ranked <= self.entropy_bound
        inverse = jnp.argsort(order, axis=-1)
        mask = jnp.take_along_axis(chosen, inverse, axis=-1)
        return jnp.where(mask, denoised, current), mask

    def renoise(self, key: jax.Array, accepted: jax.typing.ArrayLike,
                mask: jax.typing.ArrayLike) -> jax.Array:
        return jnp.where(mask, accepted, self.noise(key, jnp.shape(accepted)))

    def refine(self, model: nn.Module, variables: Variables, cache: Variables,
               key: jax.Array, batch: int, finished: jax.Array,
               positions: jax.Array | None = None) -> CanvasState:
        """Refines one canvas without updating its prefix cache, compiled with the model's own XLA
        options (`program`). `positions` `[B, canvas_length]` are its tokens' logical
        positions; None places them on from the cache's cursor."""
        return program(BlockProcess.refined, static_argnames=("self", "model", "batch"))(
            self, model, variables, cache, key, batch, finished, positions)

    def refined(self, model: nn.Module, variables: Variables, cache: Variables,
                key: jax.Array, batch: int, finished: jax.Array,
                positions: jax.Array | None = None) -> CanvasState:
        """`refine`'s canvas, traced into the program that calls it: JAX takes compiler options on
        its outermost jit alone, which generation's is."""
        shape = (batch, self.canvas_length)
        initial = CanvasState(
            canvas=self.noise(jax.random.fold_in(key, 0), shape),
            logits=jnp.zeros((*shape, self.vocab_size), jnp.float32),
            argmax=jnp.full(shape, -1, jnp.int32),
            stable_steps=jnp.zeros((batch,), jnp.int32),
            finished=finished,
            decoder_steps=jnp.zeros((batch,), jnp.int32))

        def step(index, state: CanvasState) -> CanvasState:
            raw = model.apply(
                {**variables, "cache": cache}, state.canvas,
                self_conditioning_logits=state.logits,
                self_conditioning_mask=jnp.full((batch,), index != 0), positions=positions)
            if not isinstance(raw, jax.Array):
                raise TypeError("a canvas forward must return a logits array")
            logits = self.temper(raw, self.max_steps - index)
            draw_key, noise_key = jax.random.split(jax.random.fold_in(key, index + 1))
            drawn = draw(draw_key, logits, ~state.finished[:, None], CANVAS_UNDEFINED)
            accepted, mask = self.accept(state.canvas, drawn, logits)
            canvas = self.renoise(noise_key, accepted, mask)
            argmax = jnp.argmax(logits, axis=-1).astype(jnp.int32)
            stable_steps = jnp.where(jnp.all(argmax == state.argmax, axis=-1),
                                     state.stable_steps + 1, 0)
            confident = categorical.entropy(logits).mean(axis=-1) < self.confidence_threshold
            stop = (stable_steps >= self.stability_threshold) & confident
            active = ~state.finished
            return CanvasState(
                canvas=jnp.where(active[:, None], canvas, state.canvas),
                logits=jnp.where(active[:, None, None], logits, state.logits),
                argmax=jnp.where(active[:, None], argmax, state.argmax),
                stable_steps=jnp.where(active, stable_steps, state.stable_steps),
                finished=state.finished | stop,
                decoder_steps=state.decoder_steps + active.astype(jnp.int32))

        # Refinement stops once every row has: a step of no active row leaves the state as it was, so the
        # loop's bound is the batch's, agreed as the whole `finished` array is (`jnp.any` over it).
        def refining(carried: tuple[jax.Array, CanvasState]) -> jax.Array:
            index, state = carried
            return (index < self.max_steps) & jnp.any(~state.finished)

        return jax.lax.while_loop(refining, lambda carried: (carried[0] + 1, step(*carried)),
                                  (jnp.asarray(0, jnp.int32), initial))[1]


    def generate(self, model: nn.Module, variables: Variables,
                 inputs: ModelInputs | jax.typing.ArrayLike | Sequence[Sequence[int]],
                 max_new_tokens: int, *, key: int | jax.Array,
                 n: int = 1, eos_token_ids: tuple[int, ...] = (), pad_token_id: int = 0) -> CanvasGeneration:
        """Runs prefill, refinement and clean-token commits as one device
        computation.

        The last canvas is fully refined even when only part is requested,
        and the output is cropped to the token limit. Finished rows are
        padded after their first EOS. No host-side decision depends on a
        generated token. Canvases continue the logical positions a prompt
        gives (`CanvasDecodeState.positions`).

        Weights keep their placement. On a mesh, rows split over its batch
        axes and the result keeps that sharding. The canvas sampler draws one
        batch-wide key per refinement, so a row's draw depends on the rows
        placed with it.

        ``n`` continuations of each prompt share its prefill and refine
        independently from it. They leave as ``n`` consecutive rows per
        prompt, in prompt order. Continuation zero refines with the request's
        own key, so it is what a single continuation draws.
        """
        def check(canonical: ModelInputs, pooled: bool) -> tuple[ModelInputs, tuple, None]:
            prepared = jax.tree.map(lambda leaf: local_rows(leaf, host=False), canonical)
            _validated(model, self, prepared, max_new_tokens, eos_token_ids, pad_token_id, n)
            return prepared, (max_new_tokens, n, self, eos_token_ids, pad_token_id, model), None

        request, _ = Request.prepare(inputs, key, mesh_of(variables), check, phase="canvas generation")
        plan = request.plan
        # The canvas sampler draws one batch-wide key per refinement, so its
        # repeats stay as they are and its rows take the request's own key.
        storage, rows = decoding_storage(model, variables), plan.place(plan.pad(request.inputs))
        with plan.running():
            generation, undefined = program(_generate, static_argnames=("model", "plan", "n"),
                                            in_shardings=(None, plan.sharding, None),
                                            out_shardings=(plan.sharding, None))(
                model, storage, rows, request.key,
                CanvasPlan(self, tuple(eos_token_ids), pad_token_id, max_new_tokens), n)
        if bool(jax.device_get(undefined)):
            raise ValueError(CANVAS_UNDEFINED)
        return replace(generation, rows=plan.rows * n, prompt_width=request.inputs.tokens.shape[1])


CANVAS_UNDEFINED = "the model left an unfinished canvas position without a distribution to draw from"
"""What a canvas refinement raises when an unfinished row's position holds no distribution."""

@dataclass(frozen=True)
class CanvasPlan:
    """Holds the static controls of one canvas request.

    Every field enters the compiled step, so a change to any of them is a
    recompilation.
    """

    process: BlockProcess
    eos_token_ids: tuple[int, ...]
    pad_token_id: int
    max_new_tokens: int

    @property
    def blocks(self) -> int:
        length = self.process.canvas_length
        return (self.max_new_tokens + length - 1) // length


@struct.dataclass
class CanvasDecodeState:
    """Carries the committed output and prefix cache between canvas refinements.

    `index` counts refined canvases even after individual rows finish. It is
    the random-key fold and the commit position, independent of the emitted
    lengths. `positions` `[B]` is each row's logical position for the next
    canvas's first token, on from the prompt's own (`next_position`); None
    where the prompt gives none, and the cache's cursor places each canvas.
    `undefined` marks whether a canvas committed from scores that hold no
    distribution (a NaN), whose argmax is no token the model chose.
    """

    cache: Variables
    result: CanvasGeneration
    index: jax.Array
    positions: jax.Array | None
    undefined: jax.Array


def through_eos(tokens: jax.Array, available: jax.typing.ArrayLike, eos_ids: tuple[int, ...],
                pad_id: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`tokens` `[..., width]` kept through its first EOS among the first
    `available`, the rest padded: `(kept, lengths, ended)`, where `ended`
    marks rows that met an EOS there."""
    width = tokens.shape[-1]
    read = jnp.arange(width) < jnp.expand_dims(available, -1)
    is_eos = jnp.isin(tokens, jnp.asarray(eos_ids, jnp.int32)) & read
    first = jnp.min(jnp.where(is_eos, jnp.arange(width), width), axis=-1)
    lengths = jnp.minimum(first + 1, available)
    kept = jnp.where(jnp.arange(width) < jnp.expand_dims(lengths, -1), tokens, pad_id)
    return kept, lengths, jnp.any(is_eos, axis=-1)


def refuse_ill_formed(model: nn.Module, inputs: ModelInputs, vocab: int | None,
                      counts: Mapping[str, tuple[int, int]], ids: Mapping[str, object]) -> None:
    """Refuse a generation's request for what a rank can get wrong before its compiled loop: each of
    `counts` (its value and least) an integer from its least, each of `ids` an id by the one law every
    parser of them reads (`token_id`, `token_ids`) within `vocab` where the model declares one, and the
    prompt's ids within the model's table, as every request's are (`check_inputs`: a slot its media fill
    reads its tower where the model says so, `TokenTable.media`). A block canvas's walk and a masked
    walk's alike (`_validated`, `discrete._validate_request`)."""
    for name, (value, least) in counts.items():
        if type(value) is not int or value < least:
            raise ValueError(f"{name} must be an integer >= {least}")
    for name, given in ids.items():
        held = (token_ids(given, where=name) if given else []) if isinstance(given, tuple | list) else [
            token_id(given, where=name)]
        if vocab is not None and any(token >= vocab for token in held):
            raise ValueError(f"{name} holds an id outside the vocabulary")
    if 0 in inputs.tokens.shape[1:]:
        raise ValueError("a generation's prompt holds at least one token")
    Field.indexing("tokens", (), model).bounded(local_ids(inputs))


def _validated(model: nn.Module, process: BlockProcess, inputs: ModelInputs, max_new_tokens: int,
               eos_token_ids: tuple[int, ...], pad_token_id: int, n: int) -> None:
    """Raises for whatever a rank can get wrong before the compiled loop."""
    refuse_non_denoiser(model)
    if process.vocab_size != model.vocab_size or process.canvas_length != model.canvas_length:
        raise ValueError("BlockProcess geometry must match the loaded model")
    _, prompt_length = inputs.tokens.shape
    refuse_ill_formed(model, inputs, process.vocab_size, {"max_new_tokens": (max_new_tokens, 0), "n": (n, 1)},
                      {"pad_token_id": pad_token_id, "eos_token_ids": eos_token_ids})
    blocks = (max_new_tokens + process.canvas_length - 1) // process.canvas_length
    if prompt_length + blocks * process.canvas_length > model.max_seq_len:
        raise ValueError("prompt plus rounded-up canvases exceeds max_seq_len")


def _begin(model: nn.Module, variables: Variables, inputs: ModelInputs,
           plan: CanvasPlan) -> CanvasDecodeState:
    """The deterministic prefill state: the encoded prompt, an empty result and
    where the first canvas continues the prompt's coordinates."""
    batch, prompt_length = inputs.tokens.shape
    output = jnp.full((batch, prompt_length + plan.blocks * plan.process.canvas_length),
                      plan.pad_token_id, jnp.int32)
    output = output.at[:, :prompt_length].set(inputs.tokens)
    generation = CanvasGeneration(
        tokens=output, lengths=jnp.zeros((batch,), jnp.int32),
        terminated=jnp.zeros((batch,), bool), decoder_steps=jnp.zeros((batch,), jnp.int32))
    cache = {}
    if plan.blocks > 0:
        cache = model.apply(variables, batch, method=model.init_cache, mutable=["cache"])[1]["cache"]
        cache = model.apply(
            {**variables, "cache": cache}, inputs,
            method=lambda module, batch: module.encode(batch.tokens, **batch.kwargs()),
            mutable=["cache"])[1]["cache"]
    return CanvasDecodeState(cache, generation, jnp.asarray(0, jnp.int32),
                             next_position(inputs.token_fields,
                                           real_slots(inputs.token_fields, (batch, prompt_length))),
                             jnp.zeros((), bool))


def _advance(model: nn.Module, variables: Variables, state: CanvasDecodeState,
             key: jax.Array, plan: CanvasPlan) -> CanvasDecodeState:
    cache, generation, index = state.cache, state.result, state.index
    process, length = plan.process, plan.process.canvas_length
    blocks = plan.blocks
    batch, width = generation.tokens.shape
    prompt_length = width - blocks * length
    canvas_key = jax.random.fold_in(key, index)
    # A canvas is refined and committed at the same logical positions, so the
    # next one reads its keys where the prompt's coordinates put them.
    positions = None if state.positions is None else state.positions[:, None] + jnp.arange(length)
    refined = process.refined(model, variables, cache, canvas_key, batch, generation.terminated, positions)
    available = jnp.minimum(length, plan.max_new_tokens - index * length)
    # A row that ended earlier emits nothing more: none of its canvas is available.
    available = jnp.where(generation.terminated, 0, available)
    clean, emitted, ended = through_eos(refined.argmax, available, plan.eos_token_ids, plan.pad_token_id)
    # A row that refined this canvas commits its last scores' argmax: a token only where they hold a
    # distribution.
    held = jnp.all(wellformed(refined.logits), axis=-1)
    undefined = state.undefined | jnp.any(~generation.terminated & ~held)
    tokens = jax.lax.dynamic_update_slice(generation.tokens, clean, (0, prompt_length + index * length))
    generation = CanvasGeneration(
        tokens=tokens, lengths=generation.lengths + emitted,
        terminated=generation.terminated | ended,
        decoder_steps=generation.decoder_steps + refined.decoder_steps)
    # This branch depends only on the request's canvas counter, never on a
    # rank-local sampled token or termination outcome.
    cache = jax.lax.cond(
        index + 1 < blocks,
        lambda old: model.apply({**variables, "cache": old}, clean, method=model.encode,
                                coordinates=None if positions is None else coordinates(
                                    clean.shape, positions=positions),
                                mutable=["cache"])[1]["cache"],
        lambda old: old, cache)
    return CanvasDecodeState(cache, generation, index + 1,
                             None if state.positions is None else state.positions + length, undefined)


def _materialize(state: CanvasDecodeState, prompt_length: int, max_new_tokens: int) -> CanvasGeneration:
    return replace(state.result, tokens=state.result.tokens[:, :prompt_length + max_new_tokens])


def _generate(model: nn.Module, variables: Variables, inputs: ModelInputs,
              key: jax.Array, plan: CanvasPlan, n: int) -> tuple[CanvasGeneration, jax.Array]:
    """The canvases of each row, `n` continuations each, and whether one committed from scores that
    hold no distribution (`CanvasDecodeState.undefined`)."""
    initial = _begin(model, variables, inputs, plan)
    prompt_length = inputs.tokens.shape[1]

    def continued(canvas_key: jax.Array) -> tuple[CanvasGeneration, jax.Array]:
        if plan.blocks == 0:
            return _materialize(initial, prompt_length, plan.max_new_tokens), initial.undefined

        # A canvas after every row has ended commits nothing and refines nothing (`_advance`): the loop
        # stops there, its bound the batch's, agreed as the whole `terminated` array is.
        def running(state: CanvasDecodeState) -> jax.Array:
            return (state.index < plan.blocks) & jnp.any(~state.result.terminated)

        final = jax.lax.while_loop(running, lambda state: _advance(model, variables, state, canvas_key, plan),
                                   initial)
        return _materialize(final, prompt_length, plan.max_new_tokens), final.undefined

    if n == 1:
        return continued(key)
    # A mapped loop over the continuations, not a wider batch: each one
    # refines the shared prefill state over the original prompt rows, so a
    # row's draws depend on the rows placed with it exactly as they do for
    # one continuation.
    generations, undefined = jax.lax.map(continued, continuation_keys(key, n))
    return prompt_major(generations), jnp.any(undefined)
