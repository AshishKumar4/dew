"""Cached text generation with explicit lengths and sampling likelihoods.

`generate` validates a request on the host, prefills the prompt once, and
hands the decode loop to a `Strategy`. `Sampling` is the default policy: the
common generation controls as one value, compiled in Transformers' order,
with an EOS criterion. `Generation`
carries the tokens with one length and two log probabilities per row, the
behaviour policy's and the model's own.

On a pool every process resolves the same request. `_request` raises what a
rank can get wrong on its own, `_digest` reduces the resolved components to a
value every rank can compare, and the ranks agree on both before any of them
enters a collective.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import json
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Generic, Literal, NamedTuple, TypedDict

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, struct
from flax.traverse_util import flatten_dict, unflatten_dict
from jax.experimental import checkify
from jax.extend import core as jcore
from jax.typing import ArrayLike
from typing_extensions import TypeVar

from dew._hashing import array_fingerprint
from dew._records import JSON, finite
from dew._stated import Unestablished, stated
from dew.batch import BLOCKS_FIELD, VALIDITY_FIELD, Variables
from dew.inputs.spec import Field
from dew.interop.weights import decoding_storage
from dew.layout import (
    Coordinates,
    coordinates as laid_out,
    flat_field,
    prefix_sum,
    real_slots,
    token_positions,
    valid_order,
    with_validity,
)
from dew.nn.backbones.layer_names import Depth, stacks_depths
from dew.nn.block_draft import VISITS_SKIPPED, CheckedPasses
from dew.nn.inputs import ModelInputs, PredictionPhase, Request, host_rows, local_rows, mesh_of, next_position
from dew.nn.kernels.options import answering as program, collected
from dew.nn.kv_cache import (
    DRAFT_SELECTION,
    STAGED,
    RegroupedCall,
    deferred_runs,
    gather_cache_rows,
    offloaded,
    on_device,
    refuse_unassigned,
    regrouped_layout,
    row_axis,
    staged,
    with_rounding_keys,
    with_rounding_keys_of,
    write_cache,
)
from dew.nn.moe import inference_exchanges
from dew.nn.precision import ROUNDING_STREAM
from dew.nn.progress import END, Progress, progressed
from dew.nn.protocols import (
    BlockDenoiser,
    BlockDrafting,
    Bounded,
    Decoding,
    DrawsAlone,
    Exposing,
    Generating,
    Lacks,
    Layered,
    Looped,
    ProjectionGroup,
    Selective,
    Serving,
    VisitDrafting,
    logits_width,
    prediction_depths,
    predicts_sparsely,
    refuse_prefix,
)
from dew.nn.scatter import gather_positions
from dew.nn.staged_steps import committed
from dew.nn.visibility import with_served_blocks
from dew.sampling import decoding, strategies
from dew.sampling.decoding import (
    EndOfSequence,
    FrequencyPenalty,
    Greedy,
    LogitsTransform,
    MinNewTokens,
    MinP,
    NoRepeatNGram,
    PresencePenalty,
    RepetitionPenalty,
    StepState,
    Stopping,
    Temperature,
    TopK,
    TopP,
    Typical,
)
from dew.sampling.strategies import DecodeOps, DecoderState, Draws, Regrouping, Sample, Speculative, Strategy
from dew.sampling.trees import TreeBlock

ArrayT = TypeVar("ArrayT", bound=jax.Array | np.ndarray, default=jax.Array, covariant=True)

Components = tuple[tuple[LogitsTransform, ...], decoding.Finishing, Strategy]


# Transformers' `_get_logits_processor` order, by its own control names: the
# processors, then the sampling warpers. Presence and frequency penalties are
# vLLM's (and OpenAI's) and sit beside the repetition penalty, where vLLM
# applies its penalties together. `Sampling` holds the common controls; a
# source's generation config hands the rest in as built transforms.
PROCESSORS = ("sequence_bias", "encoder_repetition_penalty", "repetition_penalty", "presence_penalty",
              "frequency_penalty", "no_repeat_ngram_size", "encoder_no_repeat_ngram_size", "bad_words_ids",
              "min_length", "min_new_tokens", "forced_bos_token_id", "forced_eos_token_id",
              "remove_invalid_values", "exponential_decay_length_penalty", "suppress_tokens",
              "begin_suppress_tokens")
WARPERS = ("temperature", "top_h", "top_k", "top_p", "min_p", "typical_p", "epsilon_cutoff", "eta_cutoff")

RECORDED_BY_DEW = ("head",)
"""The controls Dew's own engine records alone, whose records no remote engine's completion
(`dew.inference.clients`) or transformers generation config (`dew.interop.generation_config`) holds: a
policy setting any is refused there before a request or an export, never run without it (row 17695: a
sampler's head was dropped)."""


@dataclass(frozen=True)
class Sampling:
    """Common generation controls that decide how tokens are drawn and when a row stops.

    Zero temperature is deterministic argmax, and ``top_k=None`` keeps the
    whole vocabulary. EOS counts as a sampled action; the output slots after
    it contain ``pad_token_id`` and have no likelihood.

    The repetition penalty, ``no_repeat_ngram_size``, ``min_new_tokens`` and
    ``typical_p`` are Transformers' controls of the same names, and
    ``presence_penalty`` and ``frequency_penalty`` are vLLM's. Each one's
    default changes nothing. ``stop`` ends a row whose text ends with one of
    the strings; a task compiles them against its processor.

    ``eos_token_ids`` and ``pad_token_id``, Transformers' names, belong to the
    model and its tokenizer, so where a policy leaves them None, a task fills
    in its own, as Transformers does. Plain `generate` has no task, so it
    stops on EOS only when the policy names one, and pads with 0 unless the
    policy names a ``pad_token_id``. The block and masked decoders take the
    same two names.

    It is the one decoding policy a request runs (`components`): its
    controls compile to their transforms in Transformers' order unless
    ``logits`` holds the whole chain in the order it runs (``()`` runs
    none), its ``stopping`` criteria run beside the EOS and stop-string ones
    and never replace them, and its ``strategy`` is the device loop, a row's
    own draws (``Sample``) where None. To add a transform of your own, write
    ``logits=policy.transforms() + (mine,)``.
    """

    temperature: float = 1.0
    top_k: int | None = None
    eos_token_ids: int | tuple[int, ...] | None = None
    pad_token_id: int | None = None
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    no_repeat_ngram_size: int = 0
    min_new_tokens: int = 0
    typical_p: float = 1.0
    stop: tuple[str, ...] = ()
    logits: tuple[LogitsTransform, ...] | None = None
    """The whole logits chain in the order it runs, in place of the one the controls compile to
    (`transforms`); None runs that one, and ``()`` no transform."""
    stopping: tuple[Stopping, ...] = ()
    """Criteria that end a row beside the policy's EOS and stop-string criteria."""
    strategy: Strategy | None = None
    """The device loop that draws (`dew.sampling.strategies`): a search, a speculation; None draws each
    row's own tokens (`Sample`)."""
    head: int = 0
    """How many of the drawing distribution's likeliest tokens each drawn slot records beside the one drawn,
    with their log-probabilities (`Generation.head_ids`, `head_log_probs`): the sampler's head score
    centering reads (`dew.rl.surrogate.score_centering_terms`); 0 records none."""

    def __post_init__(self) -> None:
        # A rate is any real number, Python's or NumPy's (a config's or a sweep's), held as a float; zero
        # is greedy decoding, so the temperature is the one rate the controls' own checks do not cover.
        rates = {name: decoding.unit_interval(name, getattr(self, name))
                 for name in ("top_p", "min_p", "typical_p")}
        rates["temperature"] = finite(self.temperature, "temperature")
        if rates["temperature"] < 0:
            raise ValueError("temperature must be finite and non-negative")
        rates["repetition_penalty"] = decoding.positive("repetition_penalty", self.repetition_penalty)
        for name in ("presence_penalty", "frequency_penalty"):
            rates[name] = finite(getattr(self, name), name)
        if self.top_k is not None:
            object.__setattr__(self, "top_k", decoding.positive_size("top_k", self.top_k))
        for name, rate in rates.items():
            object.__setattr__(self, name, rate)
        for name, value in (("no_repeat_ngram_size", self.no_repeat_ngram_size),
                            ("min_new_tokens", self.min_new_tokens), ("head", self.head)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.pad_token_id is not None and (type(self.pad_token_id) is not int or self.pad_token_id < 0):
            raise ValueError("pad_token_id must be a non-negative token id")
        if self.eos_token_ids is not None:
            object.__setattr__(self, "eos_token_ids", decoding.id_row("eos_token_ids", self.eos_token_ids))
        if isinstance(self.stop, str):
            raise ValueError(f"stop is a tuple of strings; write stop=({self.stop!r},)")
        if any(not isinstance(string, str) or not string for string in self.stop):
            raise ValueError("stop must hold non-empty strings")
        # A record reads a JSON list back; the policy holds a tuple.
        object.__setattr__(self, "stop", tuple(self.stop))
        if self.logits is not None:
            object.__setattr__(self, "logits", tuple(self.logits))
        object.__setattr__(self, "stopping", tuple(self.stopping))

    @property
    def pad(self) -> int:
        """The id in the output slots after EOS, which is `pad_token_id`, or 0 when it is None."""
        return 0 if self.pad_token_id is None else self.pad_token_id

    def active(self, names: Sequence[str]) -> list[str]:
        """Return the controls in `names` that shape this policy's draws: those set away from their defaults,
        but a sampling filter (`WARPERS`, temperature aside) at zero temperature, whose chain runs none
        (`ordered_transforms`), and a plain `Sample` strategy, what a policy naming none runs (`components`).

        A client for a remote engine that cannot apply some controls the way
        Dew does passes their names here, and refuses a policy that sets any
        of them so the engine never draws without them.
        """
        neutral = Sampling()

        def inert(name: str) -> bool:
            value = getattr(self, name)
            if name == "strategy":
                return value is None or value == Sample()
            if name in WARPERS and name != "temperature" and self.temperature == 0:
                return True
            return value == getattr(neutral, name)

        return [name for name in names if not inert(name)]

    @property
    def stops(self) -> tuple[int, ...]:
        """The EOS ids that end a draw, or an empty tuple when the policy names no EOS."""
        eos = self.eos_token_ids
        return () if eos is None else (eos,) if isinstance(eos, int) else tuple(eos)

    def transforms(self) -> tuple[LogitsTransform, ...]:
        """Return the chain the controls compile to, which a policy whose `logits` is None runs.

        At zero temperature the chain ends in the argmax and runs none of the
        sampling-only filters, as Transformers does with `do_sample=False`; a
        search reparenting its rows (`Regrouping`: `Beam`) picks its own
        continuations, so its chain ends after the processors, as a source's
        beams read back (`dew.interop.generation_config.source_decoding`).
        To add a transform of your own, write
        `replace(policy, logits=policy.transforms() + (mine,))`.
        """
        return ordered_transforms(self, searching=isinstance(self.strategy, Regrouping))

    def components(self) -> Components:
        """The one chain, criterion and strategy a request under this policy runs: its `logits` or the
        chain its controls compile to (`transforms`), its `stopping` criteria composed with its EOS
        criterion (`criteria`), never replaced by them, so naming a criterion cannot drop termination,
        and its `strategy`, `Sample` where None."""
        transforms = self.transforms() if self.logits is None else self.logits
        return (decoding.components(transforms), decoding.Finishing.of((*self.stopping, *self.criteria())),
                Sample() if self.strategy is None else strategies.as_pytree(self.strategy))

    def criteria(self) -> tuple[Stopping, ...]:
        """Return the EOS criterion this policy adds after a caller's criteria, empty when it names no EOS."""
        if self.eos_token_ids is None:
            return ()
        return (EndOfSequence(jnp.asarray(self.eos_token_ids, jnp.int32)),)

    def with_defaults_of(self, defaults: Sampling) -> Sampling:
        """This policy, a call's, over `defaults`, the policy of what it calls (a task's, a source's): the
        one rule by which a call's sampling replaces another's. What it leaves at its default it takes from
        `defaults`: its EOS and pad ids (None), which belong to the model and its tokenizer, its stopping
        criteria (none) and its strategy (None), which a task binds (a grammar, a beam search, a
        speculation); every control it names, its logits chain among them, is its own (Train 1208's review
        F1: a call's sampling dropped its task's criteria and strategy)."""
        return replace(self, eos_token_ids=defaults.eos_token_ids if self.eos_token_ids is None
                       else self.eos_token_ids,
                       pad_token_id=defaults.pad_token_id if self.pad_token_id is None else self.pad_token_id,
                       stopping=self.stopping or defaults.stopping,
                       strategy=defaults.strategy if self.strategy is None else self.strategy)


def ordered_transforms(policy: Sampling, extra: Mapping[str, LogitsTransform] = types.MappingProxyType({}),
                       *, searching: bool = False) -> tuple[LogitsTransform, ...]:
    """Build `policy`'s chain, with `extra` beside it, in Transformers' order.

    `extra` holds transforms for the controls a `Sampling` does not carry, by
    their Transformers names in `PROCESSORS` and `WARPERS`, plus
    `renormalize_logits`, which runs last; a source's generation config is
    what names them. Zero temperature ends the processors with the argmax
    and runs no warper, and a beam search (`searching`) picks its own
    continuations, so its chain ends after the processors.
    """
    eos = None if policy.eos_token_ids is None else jnp.asarray(policy.eos_token_ids, jnp.int32)
    if policy.min_new_tokens and eos is None:
        raise ValueError("min_new_tokens holds EOS back, and this policy names no eos_token_ids; "
                         "set it, or let a task fill it")
    own: dict[str, LogitsTransform | None] = {
        "repetition_penalty": (RepetitionPenalty(policy.repetition_penalty)
                               if policy.repetition_penalty != 1.0 else None),
        "presence_penalty": PresencePenalty(policy.presence_penalty) if policy.presence_penalty else None,
        "frequency_penalty": FrequencyPenalty(policy.frequency_penalty) if policy.frequency_penalty else None,
        "no_repeat_ngram_size": (NoRepeatNGram(policy.no_repeat_ngram_size)
                                 if policy.no_repeat_ngram_size else None),
        "min_new_tokens": (MinNewTokens(policy.min_new_tokens, eos)
                           if eos is not None and policy.min_new_tokens else None),
        "temperature": Temperature(policy.temperature) if policy.temperature not in (0.0, 1.0) else None,
        "top_k": None if policy.top_k is None else TopK(policy.top_k),
        "top_p": TopP(policy.top_p) if policy.top_p < 1.0 else None,
        "min_p": MinP(policy.min_p) if policy.min_p > 0.0 else None,
        "typical_p": Typical(policy.typical_p) if policy.typical_p < 1.0 else None,
    }
    misplaced = sorted(set(extra) & set(own) | set(extra) - {*PROCESSORS, *WARPERS, "renormalize_logits"})
    if misplaced:
        raise ValueError(f"{misplaced} are not controls a chain takes beside a Sampling policy")
    present = {**extra, **{name: transform for name, transform in own.items() if transform is not None}}
    chain = [present[name] for name in PROCESSORS if name in present]
    if not searching:
        if policy.temperature == 0:
            chain.append(Greedy())
        else:
            chain += [present[name] for name in WARPERS if name in present]
    if "renormalize_logits" in extra:
        chain.append(extra["renormalize_logits"])
    return tuple(chain)


@struct.dataclass
class Generation(Generic[ArrayT]):
    """The prompt and padded continuation of each row, with response-aligned log-probabilities.

    ``lengths`` counts each row's response actions, including EOS.
    ``terminated`` is true where a stopping criterion (EOS by default) ended
    the row and false where the length limit did. Both log-probability
    arrays have shape [B, max_new_tokens], and only positions below
    ``lengths`` are valid. ``behavior_log_probs`` describes the distribution
    that actually drew each action, after the whole transform chain.
    ``raw_log_probs`` describes the unmodified model policy.
    ``boundaries``, [B, max_new_tokens, rankings, 2], is each ranking's last
    score kept and first passed over at each step of a search whose strategy
    reports them (``Beam(boundaries=True)``), else None. ``head_ids`` and
    ``head_log_probs``, [B, max_new_tokens, head], are the likeliest tokens of
    the distribution that drew each action and their log-probabilities, -1 and
    -inf past those it gives mass, where the policy asks for a head
    (``Sampling.head``), else None.

    A request for ``n`` continuations per prompt gives every array
    ``[B * n, ...]`` rows: prompt zero's ``n`` continuations, then prompt
    one's. Each row has its own length, termination and likelihoods.

    The arrays keep the placement the task ran with. On a mesh they are
    global arrays whose rows are split over the batch axes and padded to the
    device count. ``host()`` reads this process's ``rows`` real rows back as
    host arrays, and ``text`` decodes them through the task's processor.
    """

    tokens: ArrayT
    lengths: ArrayT
    terminated: ArrayT
    behavior_log_probs: ArrayT
    raw_log_probs: ArrayT
    rows: int | None = struct.field(pytree_node=False, default=None)
    decoder: Callable[[ArrayLike, ArrayLike, int], tuple[str, ...]] | None = struct.field(
        pytree_node=False, default=None)
    boundaries: ArrayT | None = None
    head_ids: ArrayT | None = None
    head_log_probs: ArrayT | None = None

    @property
    def prompt_width(self) -> int:
        return self.tokens.shape[1] - self.behavior_log_probs.shape[1]

    def host(self) -> Generation[np.ndarray]:
        """Return this process's real rows as host arrays, without the padding rows that fill the devices."""
        return jax.tree.map(lambda leaf: host_rows(leaf, self.rows), self)

    @functools.cached_property
    def text(self) -> tuple[str, ...]:
        """Each real row's valid continuation, decoded on first access (`row_texts`)."""
        return row_texts(self.decoder, self, self.prompt_width)


def decoded_rows(processor, tokens: ArrayLike, lengths: ArrayLike, width: int) -> tuple[str, ...]:
    """Each row's `lengths` tokens past `width`, as text, by `processor`: what a task's `decode` and a
    generation's `text` both return (`row_texts`). Without a processor there is no text to return, and
    it raises."""
    if processor is None:
        raise ValueError("this generation carries no processor to decode with")
    rows, counts = np.asarray(tokens), np.asarray(lengths)
    return tuple(processor.decode(rows[row:row + 1, width:width + int(counts[row])])[0]
                 for row in range(rows.shape[0]))


def row_texts(decoder, generation, prompt_width: int | None) -> tuple[str, ...]:
    """A text or canvas generation's real rows decoded past their prompt by `decoder`, `decoded_rows`
    over a processor: its rows on the host (`generation.host()`), each row's tokens past
    `prompt_width`. A generation with no decoder, or with no prompt width to decode from, is refused
    (ValueError) rather than decoded from the start of its tokens."""
    if decoder is None:
        raise ValueError("this generation carries no processor to decode with")
    if prompt_width is None:
        raise ValueError("this generation has no prompt width")
    rows = generation.host()
    return decoder(rows.tokens, rows.lengths, prompt_width)


def rounding_keys(keys: jax.Array) -> jax.Array:
    """Each row's key data of its stochastic-rounding stream (`dew.nn.kv_cache.ROUNDING_KEYS`) from its
    request's `keys`: a default-impl key, `ROUNDING_STREAM`'s, folded with each word of the row's key
    in turn, so it is apart from the sampling stream whatever that key's implementation, as a training
    step's rounding stream is apart from its dropout (`dew.objectives.base.training_rngs`)."""
    def derived(words: jax.Array) -> jax.Array:
        key = jax.random.key(ROUNDING_STREAM)
        for index in range(words.shape[0]):
            key = jax.random.fold_in(key, words[index])
        return jax.random.key_data(key)

    return jax.vmap(derived)(jax.random.key_data(keys))


class AdapterField(TypedDict, total=False):
    """A forward's field naming each row's adapter of an adapter set's model (`dew.lora.AdapterSet`)."""

    adapters: jax.Array


def adapter_field(adapters: jax.Array | None) -> AdapterField:
    """The call field naming each row's adapter of an adapter set's model (`DecoderState.adapters`), none
    for a model of no set."""
    return {} if adapters is None else {"adapters": adapters}


def prefill_state(model: nn.Module, params: Variables, inputs: ModelInputs, ops: DecodeOps,
                  cache: Variables | None = None, rounding: jax.Array | None = None,
                  progress: Progress = END, adapters: jax.Array | None = None,
                  passes: CheckedPasses | None = None, continued: Continued | None = None
                  ) -> tuple[DecoderState, jax.Array]:
    """The state after the prompt, and which rows hold a real token.

    A `Selective` decoder skips the prompt-wide head, the largest array a
    prefill allocates, `[rows, width, vocab]`. Prediction depths get their
    cache seeded over the prompt (`_seeded_depths`), so the first block does
    not draft from nothing, and a block drafter's windows take every real
    prompt position's context. `cache` continues a cache the caller holds,
    whose cursors say where each prompt resumes; None allocates an empty one. `rounding` is each
    row's stochastic-rounding key data (`rounding_keys`), which the cache then holds for every later
    call (`dew.nn.kv_cache.with_rounding_keys`); None leaves the cache's. `adapters` is each row's adapter
    of an adapter set's model, held as int32, which every forward of the row names
    (`DecoderState.adapters`); `passes` the count of a looped model's passes the prompt and every later call
    of the row run, one for every row or a row's own, as its request was checked (`DecoderState.passes`).
    `continued` is what the drafter reads of the tokens before each row's (`drafting_seeded`).
    """
    adapters = None if adapters is None else jnp.asarray(adapters, jnp.int32)
    batch, width = inputs.tokens.shape
    passes = None if passes is None else jax.tree.map(
        lambda counts: jnp.broadcast_to(jnp.asarray(counts, jnp.int32), (batch,)), passes)
    held = (offloaded_like(model, empty_cache(model, params, batch, ops.depths, ops.record is not None,
                                              adapters)) if cache is None else cache)
    if rounding is not None:
        held = with_rounding_keys(held, rounding)
    exposed = isinstance(model, Exposing)
    selective = isinstance(model, Selective)
    real = real_slots(inputs.token_fields, (batch, width))
    last = jnp.max(jnp.where(real, jnp.arange(width)[None, :], -1), axis=1)
    rows, slot = jnp.arange(batch), jnp.maximum(last, 0)
    scored = (inputs.tokens, slot) if selective else (inputs.tokens,)
    answer, updated = model.apply(
        {**params, "cache": held},
        *scored,
        decode=True,
        mutable=["cache", "embeddings", *(["prediction_inputs"] if ops.record is not None else [])],
        rngs=None,
        method=("states_and_logits_at" if selective else "states_and_logits" if exposed else None),
        capture_intermediates=False,
        **inputs.kwargs(),
        **progressed(model, progress),
        **counted(passes),
        **adapter_field(adapters),
    )
    states, logits = answer if exposed or selective else (None, answer)
    if ops.record is not None:
        states = drafter_context(model, params, updated, adapters)
    drawn = logits if selective else logits[rows, slot]
    rotary = flat_field(inputs.token_fields, "rotary_positions")
    logical = jnp.asarray(rotary) if rotary is not None else token_positions(inputs.token_fields)
    # A drafting decode's rows hold no token unfed from the start, which its owner seeds
    # (`strategies.drafting_state`): an ordinary decode's hold no such leaf.
    state = DecoderState(updated["cache"], drawn, next_position(inputs.token_fields, real),
                         None if states is None else states[rows, slot], adapters=adapters, passes=passes)
    if rebuild_position(model) is not None:
        # A rebuild replays a row's ids alone (`_rebuilt`), so a prompt's blocks would not reach it.
        if (cache is not None or logical is not None or inputs.conditioning
                or BLOCKS_FIELD in inputs.token_fields):
            raise ValueError('LongRoPE cache rebuilding requires a fresh text prompt '
                             'without custom coordinates or blocks')
        lengths = jnp.sum(real, axis=1, dtype=jnp.int32)
        slots = jnp.where(real, prefix_sum(real, dtype=jnp.int32) - 1, -1)
        history = write_cache(jnp.zeros((batch, model.max_seq_len), inputs.tokens.dtype),
                              inputs.tokens, slots)
        state = dataclasses.replace(state, tokens=history, lengths=lengths, rebuilt=jnp.zeros(batch, bool))
    seeded = drafting_seeded(ops, state, states, sown_embeddings(updated), real, logical, continued)
    return seeded, last >= 0


def sown_embeddings(updated: Mapping) -> jax.Array | None:
    """The unscaled embeddings a forward sowed for the prediction depths (`updated`), None where it sowed
    none."""
    return next(iter(jax.tree.leaves(updated.get("embeddings", {}))), None)


class Continued(NamedTuple):
    """Where a prompt's piece begins, per row, for the drafter that reads it (`drafting_seeded`)."""

    cursors: jax.Array
    """The prompt tokens before the piece `[rows]`."""
    ran: jax.Array
    """As many of them as `states` stand after `[rows]`: all of them, or 0 where the row starts, or follows
    pages another prompt wrote (`dew.inference.pages.Pages.lookahead`)."""
    states: tuple[jax.Array, ...]
    """Each prediction depth's predecessor at the token before the piece, the target's own first
    (`DecoderState.hidden`, `drafts`), read where `ran` counts any."""
    chained: Callable[[jax.Array, jax.Array], jax.Array] | None = None
    """Each row's predecessor where some go on from others of the call (`strategies.reseed`); None where none
    does."""

    @classmethod
    def of(cls, state: DecoderState, cursors: jax.Array, ran: jax.Array,
           rows: Callable[[jax.Array], jax.Array]) -> Continued:
        """The rows' pieces from the predecessors `state` holds of them, read by `rows`."""
        assert state.hidden is not None, "a model that returns its states holds its last one"
        return cls(cursors, ran, tuple(map(rows, (state.hidden, *state.drafts))))


def drafting_seeded(ops: DecodeOps, state: DecoderState, states: jax.Array | None,
                    embeddings: jax.Array | None, real: jax.Array, logical: jax.Array | None = None,
                    continued: Continued | None = None) -> DecoderState:
    """`state`, whose rows a forward took through their prompts, with what `ops`' drafter keeps of them: the
    prediction depths' cache over the prompts (`_seeded_depths`) and their predecessors, or a block
    drafter's windows, from the forward's `states` `[B, W, D]` at each prompt's `real` tokens `[B, W]` and
    the `embeddings` it sowed there, the tokens at their `logical` places where a caller gave them. A
    prompt's own prefill and a server's mixed step, whose forward runs the prompts beside its rows'
    blocks, both seed a row so. `continued` says where each row's tokens follow others (a prompt's next
    piece, what comes after a shared prefix); None where every row starts."""
    batch, width = real.shape
    if ops.depths > 1 and states is not None:
        # Every later depth needs a predecessor slot in the carry from the
        # start, so a block's loop keeps one structure whatever the prompt
        # held; a depth without enough history never reads it.
        assert state.hidden is not None, "a model that returns its states holds its last one"
        state = dataclasses.replace(state, drafts=(state.hidden,) * (ops.depths - 1))
    if ops.depths and states is not None and embeddings is not None:
        state = _seeded_depths(ops, state, states, embeddings, real, logical, batch, width, continued)
    if ops.record is not None and states is not None:
        state = ops.record(state, states, real)
    return state


def empty_cache(model: nn.Module, params: Variables, batch: int, depths: int, drafter: bool,
                adapters: jax.Array | None = None) -> Variables:
    """An empty decode cache for `batch` rows, with the prediction depths' (`depths`) and the block
    drafter's own (`drafter`) beside it (`drafting_cache`), opened as the model's holders state it
    (`Decoding.init_cache`, which traces no forward) under the rows' `adapters` (`DecoderState.adapters`). A
    decoder whose every mixer is tokenwise (`MLPMixer`) keeps no cache, and its collection is empty."""
    return _opened(model, params, batch, ("init_cache", *_drafting_holders(depths, drafter)), adapters)


def drafting_cache(model: nn.Module, params: Variables, batch: int, depths: int, drafter: bool) -> Variables:
    """The drafters' part of `empty_cache` alone: the prediction depths' and the block drafter's own."""
    return _opened(model, params, batch, _drafting_holders(depths, drafter))


def _drafting_holders(depths: int, drafter: bool) -> tuple[str, ...]:
    """The methods that open the prediction depths' cache and the block drafter's."""
    return ("init_mtp_cache",) * bool(depths) + ("init_draft_cache",) * drafter


def _opened(model: nn.Module, params: Variables, batch: int, holders: Sequence[str],
            adapters: jax.Array | None = None) -> Variables:
    """The cache `model`'s methods `holders` open for `batch` rows, theirs together."""
    cache = {}
    for method in holders:
        _, mutated = model.apply(params, batch, method=method, mutable=["cache"], **adapter_field(adapters))
        if "cache" in mutated:
            cache.update(flatten_dict(dict(mutated["cache"])))
    return unflatten_dict(cache)


def offloaded_like(model: nn.Module, cache: Variables) -> Variables:
    """`cache` with its keys and values in host memory where the model's layout offloads them, each
    layer's brought to the device as it runs (`dew.nn.kv_cache.offloaded`)."""
    return offloaded(cache, model.kv_cache) if isinstance(model, Layered) else cache


def drafter_context(model: nn.Module, params: Variables, updated: Mapping,
             adapters: jax.Array | None = None) -> jax.Array:
    """The block drafter's context `[B, S, targets * D]` a forward recorded, under the rows' `adapters`."""
    context = model.apply(params, updated["prediction_inputs"], method="draft_context",
                          **adapter_field(adapters))
    assert isinstance(context, jax.Array)
    return context


def _seeded_depths(ops: DecodeOps, state: DecoderState, states: jax.Array,
                   embeddings: jax.Array, real: jax.Array, logical: jax.Array | None,
                   batch: int, width: int, continued: Continued | None = None) -> DecoderState:
    """`state` with each prediction depth's cache seeded over the prompt, or over the piece of it the call
    ran, from the predecessors the tokens before it left (`continued`).

    A padded prompt's real tokens are compacted to the front first, so a
    depth reads the target's hidden state at one position with the token at
    the next, at that token's own coordinate, which is the history a
    checkpoint's predictor was trained behind.
    """
    order, lengths = valid_order(real)
    # Without supplied coordinates a token's position is its rank among
    # the row's real tokens, which is what the cache assigns; the physical
    # slot a padded prompt put it in is not a coordinate.
    before = jnp.zeros(batch, jnp.int32) if continued is None else continued.cursors
    coordinates = (before[:, None] + jnp.arange(width)[None, :] if logical is None
                   else gather_positions(logical.astype(jnp.int32), order))
    # A row that starts reads no predecessor, whatever its slot's last row left there.
    carry = () if continued is None else tuple(
        jnp.where((continued.ran > 0).reshape(-1, *(1,) * (held.ndim - 1)), held, 0)
        for held in continued.states)
    state, carried = strategies.reseed(
        ops, state, carry, gather_positions(states, order), gather_positions(embeddings, order),
        jnp.arange(width)[None, :] < lengths[:, None], coordinates, jnp.maximum(lengths - 1, 0),
        prior_tokens=before if continued is None else continued.ran,
        chained=None if continued is None else continued.chained)
    return dataclasses.replace(state, drafts=carried[1:])


class CountField(TypedDict, total=False):
    """A forward's keyword for the count of a looped model's passes it runs (`counted`)."""

    loop_passes: int | jax.Array | CheckedPasses


def counted(loop_passes: int | jax.Array | CheckedPasses | None) -> CountField:
    """The keyword a call of a looped model takes for a count of its passes (`loop_passes`), none for every
    pass."""
    return {} if loop_passes is None else {"loop_passes": loop_passes}


def passes_floor(model: nn.Module, strategy: Strategy | None) -> tuple[int, str | None]:
    """The fewest of its loop's passes a decode of looped `model` under `strategy` runs given per call
    (`generate`'s and a served request's `loop_passes`), and why fewer are refused, None where every count
    from one runs: the loop's own count, where it runs no fewer (`looping.count_refusal`); where the decode
    drafts with a block drafter recording the target's visits, the fewest passes recording every visit its
    taps name (`VisitDrafting.drafted_passes`, `block_draft.VISITS_SKIPPED`), as the forward refuses."""
    from dew.nn.backbones.looping import count_refusal

    assert isinstance(model, Looped) and model.loop is not None, "a count of passes is a looped model's"
    refusal = count_refusal(model.loop)
    if refusal is not None:
        return model.loop.steps, refusal
    drafts = drafting_depths(model, strategy) is not None and isinstance(model, BlockDrafting)
    if drafts and model.drafts_blocks and isinstance(model, VisitDrafting):
        fewest = model.drafted_passes
        if fewest > 1:
            return fewest, VISITS_SKIPPED
    return 1, None


def drafting_depths(model: nn.Module, strategy: Strategy | None) -> int | None:
    """The prediction depths a decode under `strategy` keeps state for (`decode_ops`' `depths`): the
    model's where it drafts with them or its block drafter (a speculation, a tree's), none where it draws
    its own tokens or drafts with its loop's first passes (`Speculative.draft_passes`)."""
    looping = isinstance(strategy, Speculative) and strategy.draft_passes is not None
    if not isinstance(strategy, Speculative | strategies.TreeSpeculative) or looping:
        return None
    return prediction_depths(model)


def chained_depths(model: nn.Module, strategy: Strategy | None) -> int:
    """The prediction depths whose caches a decode under `strategy` keeps, each one token further behind its
    row's (`strategies.reseed`), 0 where it drafts with none or with the model's block drafter, which keeps
    every token's (`decode_ops`)."""
    blocks = isinstance(model, BlockDrafting) and model.drafts_blocks
    return 0 if blocks or not isinstance(model, Exposing) else drafting_depths(model, strategy) or 0


def rebuild_position(model: nn.Module) -> int | None:
    """The position past which the model's cached keys go stale, so a row
    crossing it recomputes its prefix (LongRoPE's switch of factors), or
    None where the model's cache stays valid (`Serving`)."""
    return model.cache_rebuild_position if isinstance(model, Serving) else None


def crosses(original: int, lengths: jax.Array, following: jax.Array) -> jax.Array:
    """The rows a call taking them from `lengths` tokens to `following` carries past `original`, the
    position past which the model's cached keys go stale (`rebuild_position`)."""
    return (lengths <= original) & (following > original)


def refuse_redrawn(model: nn.Module, strategy: Strategy | None) -> None:
    """Refuse a strategy that reads tokens it then rejects or reorders (a speculative block's, a beam's)
    for a decoder that draws a token a row at a time (`DrawsAlone`), naming its reason; no strategy is
    `Sample`, which draws so."""
    if isinstance(model, DrawsAlone) and strategy is not None and not isinstance(strategy, Sample):
        raise ValueError(f"{type(strategy).__name__} reads tokens it then rejects or reorders, and "
                         f"{model.draws_alone}: this decoder draws a token a row at a time (Sample)")


def refuse_closed_holes(model: nn.Module, real: np.ndarray, closing: str) -> None:
    """Refuse a prompt with a hole between its real tokens (`real`, the host's) for a decoder that draws a
    token a row at a time (`DrawsAlone`), whose state steps by its tokens' adjacency, a hole breaking it,
    where `closing` (a LongRoPE rebuild's replay, `_rebuilt`; a server's prefill) reads the row's ids with
    its holes closed."""
    if not isinstance(model, DrawsAlone):
        return
    held = np.cumsum(real, axis=1) > 0
    if np.any(real[:, 1:] & ~real[:, :-1] & held[:, :-1]):
        raise ValueError(f"{closing} reads a row's ids with its holes closed, and {model.draws_alone}: a "
                         "prompt with a hole between its real tokens is refused")


def _refuse_generation(model: nn.Module) -> None:
    """Refuse a model that says why a generation loop cannot continue its rows (`Generating`)."""
    refusal = model.generation_refusal() if isinstance(model, Generating) else None
    if refusal is not None:
        raise ValueError(refusal)


def _step_layout(state: DecoderState, width: int,
                 tree: TreeBlock | None) -> Callable[[jax.Array], Coordinates]:
    """A decode step's tokens' layout from their validity: a tree's tokens each a document continuing its
    parent's, reading the row's prefix and their own ancestors at their depths' places
    (`TreeBlock.coordinates`), a windowed layer its cached keys at the places the forks give them; a
    chain's each its predecessors, at the places the rows reach."""
    if tree is not None:
        return tree.coordinates
    places = None if state.positions is None else state.positions[:, None] + jnp.arange(width)[None, :]
    return lambda valid: laid_out(valid.shape, valid=valid, positions=places)


def decode_ops(model: nn.Module, params: Variables, pad_id: int, depths: int | None,
               progress: Progress = END, *, prompts: int | None = None) -> DecodeOps:
    """The model operations a strategy may run, bound to these weights, a looped model's each at its rows'
    counts of its passes (`DecoderState.passes`).

    `depths` is the prediction depths a drafting strategy runs, beside the model's block drafter where it
    has one; None, for a strategy that does not draft (any but `Speculative`), runs neither, so the prefill
    allocates and seeds no drafting cache. `prompts` is how many a strategy that regroups its rows
    (`Regrouping`) searches, each within its own (`_reindexed`); None for any other.

    Parameters stay unmapped: every operation reads the same tree, and only the cache moves with the rows.
    A model with a block drafter hands its drafter's context back as the states `verify` returns.
    A LongRoPE crossing costs one full-prefix forward over the whole batch to keep static shapes; it happens
    once per request. It rebuilds every cache the decode keeps: the trunk's over the history, and the
    prediction depths' and a block drafter's reseeded from it as `prefill_state` seeds them, the crossing rows
    marked (`DecoderState.rebuilt`). A call whose tokens cross answers each as the walk a token at a time
    does: those up to the change at the short table, over the cache as it stands, and those past it from the
    rebuilt history. A call no row crosses passes `rebuilds=False` and compiles no rebuild: a speculative
    block's candidates (`strategies.block_step`).
    """
    exposed = isinstance(model, Exposing)
    # The target's forwards read the run's progress where it reads one; a drafter's proposals, which the
    # target verifies, read none.
    at = progressed(model, progress)
    blocks = (_block_drafting(model, params)
              if depths is not None and isinstance(model, BlockDrafting) and model.drafts_blocks else None)
    depths = depths or 0
    recorded = [] if blocks is None else ["prediction_inputs"]
    original = rebuild_position(model)
    capacity = model.max_seq_len if isinstance(model, Bounded) else None

    def run(state: DecoderState, tokens: jax.Array, valid: jax.Array, *, rebuilds: bool = True,
            tree: TreeBlock | None = None, staging: bool = False, passes: int | None = None
            ) -> tuple[DecoderState, jax.Array, jax.Array | None]:
        width = tokens.shape[1]
        layout = _step_layout(state, width, tree)
        # `DecodeOps.shallow`'s first passes, else each row's own count.
        count = counted(state.passes if passes is None else passes)

        def append(valid):
            # The step's tokens laid out once (`Coordinates`), a staged call's states kept apart (`staged`).
            with staged() if staging else contextlib.nullcontext():
                return model.apply(
                    {**params, "cache": state.cache}, jnp.where(valid, tokens, pad_id), decode=True,
                    coordinates=layout(valid), mutable=["cache", *recorded, *([STAGED] if staging else [])],
                    rngs=None, method="states_and_logits" if exposed else None, capture_intermediates=False,
                    **at, **count, **adapter_field(state.adapters))

        history, lengths, drafts, rebuilt = state.tokens, state.lengths, state.drafts, None
        if original is not None and history is not None and lengths is not None:
            slots = lengths[:, None] + prefix_sum(valid, dtype=jnp.int32) - 1
            history = write_cache(history, tokens, jnp.where(valid, slots, -1))
            following = lengths + jnp.sum(valid, axis=1, dtype=jnp.int32)
            # A call its caller says no row crosses (`rebuilds` off) compiles no rebuild.
            crossing = crosses(original, lengths, following) if rebuilds else jnp.zeros(lengths.shape, bool)
            # A crossing row's tokens up to the change, which the walk answers at the short table
            # (its rotary reads a row's last real place); the rest come from the rebuilt history.
            before = slots < original
            answer, updated = append(valid & (before | ~crossing[:, None]))
            ordinary = (answer, updated["cache"], drafts,
                        None if blocks is None else drafter_context(model, params, updated, state.adapters))

            def rebuild():
                fresh = _rebuilt(model, params, made, state, history, following, slots, progress)
                # A crossing row's tokens up to the change answer at the short table, the rest rebuilt.
                answer, context = jax.tree.map(lambda fresh, held: _chosen(before, held, fresh),
                                               (fresh[0], fresh[3]), (ordinary[0], ordinary[3]))
                answer, drafts, context = jax.tree.map(lambda fresh, held: _chosen(crossing, fresh, held),
                                                       (answer, fresh[2], context),
                                                       (ordinary[0], ordinary[2], ordinary[3]))
                # A crossing row's cache, its rows past a run's bank's layers (`row_axis`).
                cache = jax.tree_util.tree_map_with_path(
                    lambda path, fresh, held: _chosen(crossing, fresh, held, row_axis(path)), fresh[1],
                    ordinary[1])
                return answer, cache, drafts, context

            answer, cache, drafts, context = (jax.lax.cond(jnp.any(crossing), rebuild, lambda: ordinary)
                                              if rebuilds else ordinary)
            lengths, rebuilt = following, crossing
        else:
            answer, updated = append(valid)
            cache, context = (updated["cache"],
                              None if blocks is None else
                              drafter_context(model, params, updated, state.adapters))
        states, logits = answer if exposed else (None, answer)
        if blocks is not None:
            states = context
        moved = (None if state.positions is None else
                 state.positions + jnp.sum(valid, axis=1, dtype=state.positions.dtype))
        return (dataclasses.replace(state, cache=cache, logits=logits[:, -1], positions=moved,
                                    tokens=history, lengths=lengths, drafts=drafts, rebuilt=rebuilt,
                                    hidden=None if states is None else states[:, -1],
                                    staged=updated.get(STAGED, {}) if staging else None),
                logits, states)

    def advance(state: DecoderState, token: jax.Array, active: jax.Array) -> DecoderState:
        return run(state, token[:, None], active[:, None])[0]

    loop = model.loop if isinstance(model, Looped) else None
    reindexed = functools.partial(
        _reindexed, groups=model.kv_cache.groups if isinstance(model, Layered) else 1, prompts=prompts)
    regrouped = functools.partial(_regrouped, advance, reindexed, rebuilding=original is not None,
                                  looped=loop is not None)

    # `run`'s rebuild reseeds the depths through these ops, bound once they are made.
    crossed = None if original is None else functools.partial(crosses, original)
    ops = functools.partial(DecodeOps, advance, reindexed, run, crosses=crossed, capacity=capacity,
                            regrouped=regrouped, commit=_commit,
                            shallow=None if loop is None else functools.partial(_shallow, run, loop.steps))
    if blocks is not None:
        made = ops(record=blocks[0], draft=blocks[1])
    elif not depths or not exposed:
        made = ops()
    else:
        made = ops(*_drafting(model, params, pad_id), depths, selects=predicts_sparsely(model),
                   stacked=stacks_depths(params, depths))
    # A model that drafts chains drafts trees of their picks (`chain_tree`).
    return dataclasses.replace(made, draft_tree=strategies.chain_tree(made))


def _shallow(run: Callable[..., tuple[DecoderState, jax.Array, jax.Array | None]], steps: int,
             state: DecoderState, token: jax.Array, active: jax.Array,
             passes: int) -> tuple[DecoderState, jax.Array]:
    """`DecodeOps.shallow`: `token` fed through the first `passes` of a loop's `steps` passes by `run`
    (`decode_ops`' call), its state and logits, over a cache no verify reads after it: no rebuild, the full
    loop's verify holding the one a block takes."""
    if not 1 <= passes < steps:
        raise ValueError(f"a draft runs fewer of the loop's passes than its {steps}, one at least: "
                         f"draft_passes={passes}")
    drafted, logits, _ = run(state, token[:, None], active[:, None], rebuilds=False, passes=passes)
    return drafted, logits[:, -1]


def _commit(before: DecoderState, after: DecoderState, kept: jax.Array) -> DecoderState:
    """`DecodeOps.commit`: the staged call's cache where each row keeps its first `kept` tokens
    (`staged_steps.committed`), a row that rebuilt its caches (one token, which it keeps) the rebuilt ones
    whole, and its coordinates moved by the kept tokens."""
    assert after.staged is not None, "a commit keeps a staged call's tokens (`verify(staging=True)`)"
    cache = committed(before.cache, after.cache, after.staged, kept, whole=after.rebuilt)
    moved = None if before.positions is None else before.positions + kept.astype(before.positions.dtype)
    lengths = None if before.lengths is None else before.lengths + kept.astype(before.lengths.dtype)
    return dataclasses.replace(after, cache=cache, positions=moved, lengths=lengths, staged=None)


def _reindexed(state: DecoderState, rows: jax.Array, deferred: frozenset[tuple[str, ...]] = frozenset(), *,
               groups: int = 1, prompts: int | None = None) -> DecoderState:
    """`state`'s rows gathered by `rows` (`DecodeOps.reindex`): the whole carry moves, the prediction states
    with it, since a leaf left behind would hand a reparented row another row's history; the banks of the
    scanned runs `deferred` names left for the call after it to gather (`regrouping`), a pool split among
    `groups` of rows by each. Over the rows a search holds of `prompts`, as many each, a row whose parent is
    another prompt's is refused: it would answer its prompt with another's text."""
    if prompts is not None:
        held = state.logits.shape[0]
        parents = jnp.where(rows < 0, rows + held, rows)
        own = jnp.arange(rows.shape[0]) // (rows.shape[0] // prompts)
        checkify.check(jnp.all(parents // (held // prompts) == own),
                       "a regrouped row's parent is a row of another prompt")
    return dataclasses.replace(
        jax.tree.map(lambda leaf: jnp.take(leaf, rows, axis=0), dataclasses.replace(state, cache={})),
        cache=gather_cache_rows(state.cache, rows, groups=groups, deferred=deferred))


def _regrouped(advance: strategies.Advance, reindexed: Callable[..., DecoderState], state: DecoderState,
               rows: jax.Array, token: jax.Array, active: jax.Array, *, rebuilding: bool, looped: bool
               ) -> DecoderState:
    """`DecodeOps.regrouped`: `advance(reindex(state, rows), token, active)`, a scanned run's bank gathered by
    its layers as they step (`RegroupedCall`), every other leaf before, where the call's one trace shows each
    such bank gathered so, once, by its run: that trace's staged program is the call, its primitives bound
    where the call runs as the trace bound them, so the model is traced once. Elsewhere the two run apart:
    where the rows change their count (a bank's shape the scan carries), a bank lies in host memory, a row
    may rebuild its caches from its history (`rebuilding`, which reads the gathered cache), or the stack
    reads its banks otherwise (its layers unrolled), its staged program left unread; a loop's passes
    (`looped`), which read their banks under other runs' names or the step's entered cache again, run apart
    untraced under the regroup, so every model is traced once a step but a stack that reads its banks
    otherwise, whose first trace shows it."""
    deferred = deferred_runs(state.cache)
    if (looped or not deferred or rows.shape[0] != state.logits.shape[0]
            or (rebuilding and state.tokens is not None)):
        return advance(reindexed(state, rows), token, active)
    gathered = reindexed(state, rows, deferred)
    with RegroupedCall(rows) as regroup:
        staged, shapes = jax.make_jaxpr(lambda gathered: advance(gathered, token, active),
                                        return_shape=True)(gathered)
    # Every deferred bank gathered once by its run, or a row would read another's state.
    if sorted(regroup.taken) != sorted(deferred):
        return advance(reindexed(state, rows), token, active)
    stepped = jcore.jaxpr_as_fun(staged)(*jax.tree.leaves(gathered))
    return jax.tree.unflatten(jax.tree.structure(shapes), stepped)


type _Answer = jax.Array | tuple[jax.Array, jax.Array]
"""A decode call's answer: its logits, or its states beside them where the model exposes them."""


def _rebuilt(model: nn.Module, params: Variables, ops: DecodeOps, state: DecoderState, history: jax.Array,
             following: jax.Array, slots: jax.Array, progress: Progress = END
             ) -> tuple[_Answer, Variables, tuple[jax.Array, ...], jax.Array | None]:
    """Recompute the prefix at its new table, Phi-3's intended policy, every cache with it, at the run's
    `progress` a model that reads one draws at (`generate`): the answer
    at each of a call's `slots` from the `history` of `following` tokens a row, the trunk's cache over it,
    the prediction depths' and a block drafter's reseeded from it as `prefill_state` seeds them, and
    the drafter's context at the slots, None without one.

    Transformers 5.16.1 slices to one token before clearing KV:
    at the tiny fixture's position 8 its hook sees [[32], [59]],
    no cache, and predicts 2 where its full-prefix forward predicts
    32. Rebuilding the prefix retains the prompt's information.
    https://github.com/huggingface/transformers/issues/49334
    """
    exposed, drafter = isinstance(model, Exposing), ops.record is not None
    (batch, width), rows = history.shape, jnp.arange(history.shape[0])[:, None]
    real = jnp.arange(width)[None, :] < following[:, None]
    fresh = empty_cache(model, params, batch, ops.depths, drafter, state.adapters)
    empty = with_rounding_keys_of(offloaded_like(model, fresh), state.cache)
    answer, updated = model.apply(
        {**params, 'cache': empty}, history, coordinates=laid_out(history.shape, valid=real), decode=True,
        mutable=['cache', *(['embeddings'] if ops.depths else []),
                 *(['prediction_inputs'] if drafter else [])],
        method='states_and_logits' if exposed else None, **progressed(model, progress),
        **counted(state.passes), **adapter_field(state.adapters))
    states = answer[0] if exposed else None
    reseeded = dataclasses.replace(state, cache=updated['cache'])
    context = None
    if ops.record is not None:
        # The drafter's windows over the history's context, as a prefill records them.
        context = drafter_context(model, params, updated, state.adapters)
        reseeded = ops.record(reseeded, context, real)
        context = context[rows, slots]
    if ops.depths and states is not None:
        # The depths' caches and predecessors over the history, as a prefill seeds them.
        reseeded = dataclasses.replace(reseeded,
                                       drafts=(states[rows[:, 0], following - 1],) * (ops.depths - 1))
        embedded = jax.tree.leaves(updated['embeddings'])[0]
        reseeded = _seeded_depths(ops, reseeded, states, embedded, real, None, batch, width)
    return jax.tree.map(lambda leaf: leaf[rows, slots], answer), reseeded.cache, reseeded.drafts, context


def _chosen(where: jax.Array, chosen: jax.Array, otherwise: jax.Array, axis: int = 0) -> jax.Array:
    """`chosen` where `where` holds over its axes from `axis` (a cache leaf's rows, `row_axis`), else
    `otherwise`."""
    # Each layer's rows first, a run's bank's layers mapped over, an offloaded cache's keys and values chosen
    # on the device and back to the host (`on_device`).
    def selected(kept: jax.Array, picked: jax.Array) -> jax.Array:
        return jnp.where(where.reshape(*where.shape, *(1,) * (picked.ndim - where.ndim)), picked, kept)

    return on_device(selected, otherwise, chosen, banked=bool(axis))


def _drafting(model: nn.Module, params: Variables, pad_id: int):
    """`DecodeOps.propose` and `DecodeOps.embed` over the model's prediction depths."""
    def propose(state: DecoderState, hidden: jax.Array, tokens: jax.Array | None,
                embeds: jax.Array | None, valid: jax.Array, positions: jax.Array,
                depth: Depth, prediction_phase: PredictionPhase
                ) -> tuple[DecoderState, jax.Array, jax.Array]:
        ids = jnp.zeros(valid.shape, jnp.int32) if tokens is None else jnp.where(valid, tokens, pad_id)
        # The step's tokens laid out once (`Coordinates`); multi-axis rotary metadata is not a scalar
        # position, and a depth takes it under its own name.
        rotary = positions.ndim == 3
        rows, width = valid.shape
        laid = laid_out((rows, width), valid=valid, positions=None if rotary else positions)
        # What the draft's steps before this one kept of a sparse layer's selection, where they share it.
        shared = {} if state.selection is None else {DRAFT_SELECTION: state.selection}
        (logits, states), updated = model.apply(
            {**params, "cache": state.cache, **shared}, hidden, ids, depth=depth, coordinates=laid,
            rotary_positions=positions if rotary else None, input_embeddings=embeds, decode=True,
            mutable=["cache", *shared], rngs=None, prediction_phase=prediction_phase,
            method="mtp_step", capture_intermediates=False, **adapter_field(state.adapters))
        return dataclasses.replace(state, cache=updated["cache"],
                                   selection=updated.get(DRAFT_SELECTION, state.selection)), logits, states

    def embed(tokens: jax.Array, adapters: jax.Array | None = None) -> jax.Array:
        # Under the rows' adapters, as every forward of them (`DecoderState.adapters`).
        prepared = model.apply(params, tokens, method="stream_embeddings", **adapter_field(adapters))
        assert isinstance(prepared, jax.Array)
        return prepared

    return propose, embed


def _block_drafting(model: nn.Module, params: Variables):
    """`DecodeOps.record` and `DecodeOps.draft` over the model's block drafter."""
    def record(state: DecoderState, context: jax.Array, valid: jax.Array) -> DecoderState:
        _, updated = model.apply({**params, "cache": state.cache}, context, None,
                                 coordinates=laid_out(valid.shape, valid=valid), method="draft",
                                 mutable=["cache"], **adapter_field(state.adapters))
        return dataclasses.replace(state, cache=updated["cache"])

    def draft(state: DecoderState, tokens: jax.Array,
              choose: Callable[[int, jax.Array], jax.Array]) -> None:
        model.apply({**params, "cache": state.cache}, None, tokens, choose=choose,
                    method="draft", mutable=["cache"], **adapter_field(state.adapters))

    return record, draft


def _generate(model: nn.Module, params: Variables, inputs: ModelInputs, keys: jax.Array,
              trips: int, budget: jax.Array, pad_id: int, n: int,
              transforms: tuple[LogitsTransform, ...], stopping: decoding.Finishing,
              strategy: Strategy, progress: Progress = END, loop_passes: CheckedPasses | None = None,
              head: int = 0) -> Generation:
    """One fixed compiled loop of `trips` draws; finished rows do not mutate
    their cache state. `budget` is the tokens the request may draw, at most
    `trips`, which the steps read (`StepState.budget`); a looped model runs `loop_passes` of its passes
    in every call where given; each drawn slot records `head` of its distribution's likeliest tokens
    (`Sampling.head`).

    The continuations share one prefill. Parameters remain unmapped, and the
    strategy owns whatever loop the request asked for. Results leave in prompt
    order, each prompt's continuations together.
    """
    batch, width = inputs.tokens.shape
    prompt = inputs.tokens if n == 1 else jnp.repeat(inputs.tokens, n, axis=0)
    if trips == 0:
        empty = jnp.zeros((batch * n, 0), jnp.float32)
        return Generation(prompt, jnp.zeros(batch * n, jnp.int32), jnp.zeros(batch * n, bool), empty, empty,
                          head_ids=jnp.zeros((batch * n, 0, head), jnp.int32) if head else None,
                          head_log_probs=jnp.zeros((batch * n, 0, head), jnp.float32) if head else None)
    ops = decode_ops(model, params, pad_id, drafting_depths(model, strategy), progress,
                     prompts=batch if isinstance(strategy, Regrouping) else None)
    state, real = prefill_state(model, params, inputs, ops, rounding=rounding_keys(keys), progress=progress,
                                passes=loop_passes)
    start = StepState(
        tokens=jnp.concatenate([inputs.tokens, jnp.zeros((batch, trips), jnp.int32)], axis=1),
        valid=jnp.concatenate([real_slots(inputs.token_fields, (batch, width)),
                               jnp.zeros((batch, trips), bool)], axis=1),
        step=jnp.zeros(batch, jnp.int32), active=real, keys=keys, prompt_width=width,
        budget=jnp.full(batch, budget, jnp.int32))
    drawn: Draws = strategy(state, start, ops, decoding.chain(transforms, head),
                            decoding.finish(stopping), trips, n)
    if head and drawn.head_ids is None:
        raise ValueError(f"{type(strategy).__name__} records no head of the distributions it draws from, "
                         f"which Sampling(head={head}) asks for")
    return Generation(
        jnp.concatenate([prompt, jnp.where(drawn.valid, drawn.tokens, pad_id)], axis=1),
        jnp.sum(drawn.valid, axis=1, dtype=jnp.int32), drawn.terminated,
        drawn.behavior_log_probs, drawn.raw_log_probs, boundaries=drawn.boundaries,
        head_ids=drawn.head_ids, head_log_probs=drawn.head_log_probs)


def check_inputs(model: nn.Module, ids: np.ndarray, fields: dict[str, np.ndarray], max_new_tokens: int,
                 sampling: Sampling, n: int, *, capacity: int | None = None,
                 spelling: Callable[[int], str] | None = None) -> np.ndarray:
    """Shared host validation; return the real slots (`real_slots`) without placing unused device inputs.

    `capacity` is the cache slots a row holds, which a prompt's real tokens
    and `max_new_tokens` must fit: a server's own capacity, or the model's
    `max_seq_len` where None. Every request's ids pass here, a task's and a server's: a text id outside
    the model's embedding table (`Field.bounded`, as a training batch is held) is refused, naming the id,
    its token by `spelling` where a processor knows it, and the table's rows.
    """
    if isinstance(model, BlockDenoiser):
        raise Lacks("cache", f"{type(model).__name__}'s cache commits whole canvases (BlockDenoiser), not "
                             "a token at a time; generate with BlockGeneration")
    if not isinstance(model, Decoding):
        raise Lacks("cache", f"{type(model).__name__} opens no decode cache (Decoding.init_cache), so it "
                             "cannot continue a prompt token by token")
    if ids.ndim != 2 or min(ids.shape) < 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("inputs must contain non-empty [B, P] integer token ids")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer number of continuations")
    mask = fields.get(VALIDITY_FIELD)
    if mask is not None and (mask.shape != ids.shape or not np.all((mask == 0) | (mask == 1))):
        raise ValueError("attention_mask must be binary [B, P] aligned with token ids")
    valid = real_slots(fields, ids.shape, xp=np)
    if not np.all(valid.any(axis=1)):
        raise ValueError("each prompt must contain at least one valid token")
    cache_len = capacity if capacity is not None or not isinstance(model, Bounded) else model.max_seq_len
    written = strategies.written_slots(int(valid.sum(axis=1).max()), max_new_tokens, sampling.strategy)
    if cache_len is not None and written > cache_len:
        raise ValueError(f"a prompt and the draws its cache holds take {written} slots (`written_slots`), "
                         f"past its capacity of {cache_len}; raise the cache capacity")
    # A pad is an input, inside the table; a stop is a draw, inside the ids the head scores (`logits_width`).
    vocab, width = (model.vocab_size, logits_width(model)) if isinstance(model, Bounded) else (None, None)
    if np.any(ids < 0):
        raise ValueError("token ids must be non-negative")
    # A media slot's id is its tower's where its model says so (`TokenTable.media`), never the table's.
    held = ModelInputs(*jax.tree.map(np.asarray, (ids, fields)))
    Field.indexing("tokens", (), model).bounded(held, spelling)
    if vocab is not None and width is not None and (
            sampling.pad >= vocab or any(token >= width for token in sampling.stops)):
        raise ValueError("sampling token ids must be inside the vocabulary")
    return valid


def _validated(model: nn.Module, ids: np.ndarray, fields: dict[str, np.ndarray],
               conditioning: dict[str, jax.Array | np.ndarray], max_new_tokens: int, sampling: Sampling,
               n: int) -> ModelInputs:
    """Host checks shared by every caller; returns device inputs whose validity
    field is present only where a prompt is actually padded."""
    valid = check_inputs(model, ids, fields, max_new_tokens, sampling, n)
    token_fields = with_validity({name: jax.tree.map(jnp.asarray, value) for name, value in fields.items()},
                                 None if valid.all() else jnp.asarray(valid))
    prepared = ModelInputs(jnp.asarray(ids, jnp.int32), token_fields,
                           {name: jnp.asarray(value) for name, value in conditioning.items()})
    prepared.validate()
    return prepared


def _stable(components: Components, arrays: Mapping[int, JSON]) -> str:
    """Resolved components' configuration as text every process states alike (`dew._stated.stated`): a
    class or a module's function by its name, a function of the user's own or one no module holds by its
    code and everything it reads, its globals among them, a dataclass by its type and fields, a mapping's
    pairs in the order it holds them, which a trace may read, and each array a component holds by its
    fingerprint (`arrays`, by its `id`, `_digest`'s one walk of the leaves). Two ranks
    holding different code under one name, or one mapping in two orders, state two texts (the audit's row
    12171: a name and its captured cells, a mapping sorted, agreed where the ranks' policies did not).

    A component with no form a statement holds (an object whose text is its address) is refused here, with
    the rest, rather than after the ranks have entered different device loops. An installed plugin's code
    (a distribution's outside Dew's own dependencies) is walked as the user's own is (`stated`'s
    `installed`): the data its modules hold that it reads, which a process may set apart, is in the text
    (the models review: a plugin named alone agreed at two biases)."""
    try:
        return json.dumps(stated(components, "a decoding component", arrays, installed=True))
    except Unestablished as refused:
        raise ValueError(f"{refused}; give the configuration as arrays, plain values, dataclasses or "
                         "functions so a pool can agree on it") from refused


def _hashed(value: np.ndarray | np.generic | jax.Array) -> str:
    """An array's dtype, shape and contents, fingerprinted (`dew._hashing.array_fingerprint`)."""
    digest = hashlib.sha256()
    array_fingerprint(digest, np.asarray(value))
    return digest.hexdigest()


def policy_identity(policy: Sampling) -> str:
    """`policy` as text every process states alike: its components' configuration and arrays (`_digest`), a
    function by what it is and holds, never by its address, which differs across processes."""
    return repr(_digest(policy.components()))


def _digest(components: Components) -> tuple[str, str]:
    """Resolved components as a value every process can compare.

    The configuration arrays are part of the identity: two processes holding
    `EndOfSequence` over different ids build the same tree of the same shapes
    and would agree on a schema alone. Each leaf contributes its shape, dtype
    and contents separately, so moving a value from one leaf to the next
    changes the digest too, and an array a plain function captured is covered
    by the description even though no pytree leaf holds it.
    """
    leaves = jax.tree.leaves(components)
    # Each leaf fingerprinted once, for the payload and the configuration's arrays alike (the models review).
    hashed = {id(leaf): _hashed(leaf) for leaf in leaves}
    payload = hashlib.sha256()
    for leaf in leaves:
        payload.update(repr(hashed[id(leaf)]).encode())
    # The statement reads the arrays of this one walk, never another's: a pytree whose flatten makes its
    # leaves afresh hands a second walk arrays this one never saw (the models review).
    arrays: dict[int, JSON] = {id(leaf): ["array", hashed[id(leaf)]] for leaf in leaves
                               if isinstance(leaf, (np.ndarray, np.generic, jax.Array))}
    return (_stable(components, arrays), payload.hexdigest())


def _counted_check(model: nn.Module, checked: tuple, inputs: ModelInputs, loop_passes,
                   strategy: Strategy | None) -> tuple:
    """`_check`'s request with its count of a looped model's passes (`generate`'s `loop_passes`), each of
    this process's prompts' as `int32` beside its components (`_given_passes`), and whether it gives one
    among the controls a pool compares, so every process runs one program."""
    prepared, controls, components = checked
    counts = (None if loop_passes is None
              else _given_passes(model, loop_passes, inputs.tokens.shape[0], strategy))
    return prepared, (*controls, loop_passes is not None), (components, counts)


def _given_passes(model: nn.Module, loop_passes, prompts: int,
                  strategy: Strategy | None) -> CheckedPasses | None:
    """`generate`'s `loop_passes` as each of `prompts`' count of `model`'s loop's passes: one for every prompt
    or one each, whole numbers from one to the loop's passes; else refused, as for a model that loops none of
    its layers (row 17291's review: a count of none ran the first pass, one past the loop's ran its passes,
    and a fraction was cut to a whole one). A count fewer than a decode under `strategy` runs
    (`passes_floor`) is refused here, where every process of a pool refuses together, the rest carrying the
    floor they were checked at (`CheckedPasses`); where it runs none fewer than its loop's own, every pass
    asked is none: the loop's own program, as every process runs it (row 17291's review: its every pass was
    refused as a count)."""
    loop = model.loop if isinstance(model, Looped) else None
    if loop is None:
        raise ValueError(f"loop_passes={loop_passes!r} runs no count of passes: the model loops none of its "
                         "layers")
    given = np.asarray(loop_passes)
    if given.ndim and given.shape != (prompts,):
        raise ValueError(f"loop_passes gives a count for every prompt or one for each of the {prompts} "
                         f"prompts, not {given.shape}")
    if not np.issubdtype(given.dtype, np.integer) or not np.all((given >= 1) & (given <= loop.steps)):
        raise ValueError(f"loop_passes gives whole counts from 1 to the loop's {loop.steps} passes, got "
                         f"{loop_passes!r}")
    counts = np.broadcast_to(given.astype(np.int32), (prompts,))
    floor, refusal = passes_floor(model, strategy)
    if np.any(counts < floor):
        raise ValueError(f"loop_passes={loop_passes!r} runs fewer than {floor} of the loop's {loop.steps} "
                         f"passes: {refusal}")
    return None if floor == loop.steps else CheckedPasses(counts, floor)


def _check(model: nn.Module, params: Variables, inputs: ModelInputs, max_new_tokens: int, trips: int,
           sampling: Sampling, n: int, prefix: int | Literal["prompt"] | None,
           pooled: bool) -> tuple[ModelInputs, tuple, Components]:
    """This process's validated request, the controls a pool compares, and
    the decoding components.

    The component digest is raised from here with the rest, so a pool agrees
    on the failure before any rank enters a collective. A single process
    never digests: refusing a component only a pool could disagree about
    would cost it nothing. A prefix run's blocks are made here of this
    process's own rows, and a prompt too short for them refused, so a pool
    refuses it together.
    """
    ids = local_rows(inputs.tokens)
    fields = {name: jax.tree.map(local_rows, value) for name, value in inputs.token_fields.items()}
    refuse_prefix(model, prefix, longest=None)
    real = real_slots(fields, ids.shape, xp=np)
    if rebuild_position(model) is not None:
        refuse_closed_holes(model, real, "a LongRoPE rebuild")
    fields = with_served_blocks(fields, real, prefix)
    conditioning = {name: local_rows(value, host=False) for name, value in inputs.conditioning.items()}
    if "params" not in params:
        raise ValueError("generate takes the full variables dict ({'params': ...})")
    _refuse_generation(model)
    if trips < max_new_tokens:
        raise ValueError(f"trips must cover the budget of {max_new_tokens} tokens, got {trips}")
    prepared = _validated(model, ids, fields, conditioning, trips, sampling, n)
    components = sampling.components()
    refuse_redrawn(model, components[2])
    controls = ((max_new_tokens, trips, n, sampling.pad, sampling.head)
                + ((_digest(components),) if pooled else ()))
    return prepared, controls, components


def _checked(model: nn.Module, params: Variables, inputs: ModelInputs, keys: jax.Array,
             budget: jax.Array, trips: int, pad_id: int, n: int,
             transforms: tuple[LogitsTransform, ...], stopping: decoding.Finishing,
             strategy: Strategy, progress: Progress, loop_passes: CheckedPasses | None,
             packing: tuple[ProjectionGroup, ...] = (), head: int = 0) -> tuple[checkify.Error, Generation]:
    """`_generate` with its device checks discharged into a returned error.

    An undefined draw has to reach the caller as an exception rather than a
    fabricated token, and a device loop cannot raise. `checkify` carries the
    failure out of the computation; with no check emitted the error is empty
    and throwing it costs nothing.
    """

    # dew.inference imports this module, so its packing is imported here.
    from dew.nn.projections import packed_in_call

    def run(params, inputs, keys, budget, transforms, stopping, strategy, progress, loop_passes):
        # The groups a borrowed tree holds unpacked pack here, once a call (`packed_in_call`), in the form
        # `pending` compared them in: a store stacked over a pipeline's stages cut onto its layers first.
        return _generate(model, packed_in_call(model, params, packing), inputs, keys, trips, budget, pad_id,
                         n, transforms, stopping, strategy, progress, loop_passes, head)

    return checkify.checkify(run, errors=checkify.user_checks)(
        params, inputs, keys, budget, transforms, stopping, strategy, progress, loop_passes)


_DEFAULT_SAMPLING = Sampling()


@inference_exchanges()
def generate(model: nn.Module, params: Variables,
             inputs: ModelInputs | ArrayLike | Sequence[Sequence[int]], max_new_tokens: int,
             *, key: int | jax.Array,
             sampling: Sampling = _DEFAULT_SAMPLING, n: int = 1, trips: int | None = None,
             prefix: int | Literal["prompt"] | None = None, progress: Progress = END,
             loop_passes: int | jax.Array | None = None) -> Generation:
    """Generate continuations from model inputs, or from token ids for a text-only prompt.

    ``params`` is the full variables dict, ``{'params': ...}``.
    ``ModelInputs.token_fields["attention_mask"]`` marks the real tokens;
    without a mask, every token is real. Every row must contain at least one
    real token. Prefill evaluates the conditioning once, and decoding reuses
    the cache and logical-position state the model keeps. Each cache
    compacts the real input tokens and leaves paused rows unchanged.

    Parameters keep their placement, and decode at the model's compute
    dtype: a call casts a parameter stored wider to it once, before its
    loop (`dew.interop.weights.decoding_storage`), and holds that copy
    beside the caller's weights while it runs (fp32 weights under bf16
    compute: half their bytes again). On a mesh, the rows are split over
    its batch axes and the result keeps that sharding; ``Generation.host()``
    reads a process's own rows back. All cooperating processes must use the
    same input shapes, effective decoding components, padding id and
    continuation count. The decode loops have fixed bounds, and the
    processes agree on any block they skip. Keys fold in the global row
    index and response position, so a pool draws what one process draws for
    the same rows.

    The ``n`` continuations of each prompt share its prefill and come back
    as ``n`` consecutive rows of every array, in prompt order. Continuation
    zero of a prompt draws with that prompt's own key, so ``n=1`` and
    continuation zero of any larger request are the same draw.

    ``sampling`` is the request's one decoding policy: its chain, its
    criteria beside its EOS one and its strategy (``Sampling.components``).
    A strategy that reparents its rows (``Regrouping``: ``Beam``)
    decodes over the model's cache as ``regrouped_layout`` lays it: a
    paged pool keeps its pages, sized for the search, each regrouped row
    sharing its parent's written pages, so a prompt is held once across
    its beams, within the group that holds it where the pool is split
    among groups. A pool named smaller than the search needs is
    refused, with the least it can be. A policy with ``stop`` strings
    raises ``ValueError``, because ``generate`` has no tokenizer to compile
    them against.

    ``trips``, at least ``max_new_tokens``, scans that many draws, so calls
    of several budgets share one compiled loop (``TextGeneration`` buckets
    them); the budget still bounds what the request draws as far as a
    transform or a search reads it (``ForcedEOS``, ``Beam``), and the
    columns past it come back for the caller to cut.

    ``progress`` is the run's progress a model that reads one draws at
    (``dew.nn.progress``): its prefill's and every step's forward read it, an
    input of the compiled loop like the weights, so a run's collection draws
    from its policy at the updates it committed; ``END``, a finished run's.

    ``loop_passes`` is the count of a looped model's passes its prefill and
    every step run, one for every prompt or a prompt's own (a run's sampled
    count, a request's depth), an input of the compiled loop like the
    progress, so every count shares one program; a pass past a row's count
    leaves its cache as it stands. None runs every pass.

    ``prefix`` serves a prefix run (``LMObjective``'s): each prompt that
    carries no blocks of its own reads its first ``prefix`` real tokens, or
    with ``"prompt"`` all of them, as one block (``served_blocks``). They are
    made of each process's own rows inside the request's agreed check, and a
    prompt with fewer real tokens than an int ``prefix`` is refused there, by
    every process of a pool together.
    """
    if sampling.stop:
        raise ValueError("stop strings compile against a tokenizer's vocabulary, which generate does not "
                         "have; generate through a TextGeneration with a processor, or pass "
                         "Sampling(stopping=(decoding.stop_strings(tokenizer, strings, vocab_size),))")
    scanned = max_new_tokens if trips is None else trips
    request, (components, counts) = Request.prepare(
        inputs, key, mesh_of(params),
        lambda canonical, pooled: _counted_check(
            model, _check(model, params, canonical, max_new_tokens, scanned, sampling, n, prefix, pooled),
            canonical, loop_passes, sampling.strategy),
        phase="generation")
    plan = request.plan
    capacity = model.max_seq_len if isinstance(model, Bounded) else None
    strategy = sampling.strategy
    if isinstance(strategy, Regrouping) and isinstance(model, Layered) and capacity is not None:
        # A search reparenting its rows, its pool sized for them.
        prompt = request.inputs.tokens.shape[1]
        model = model.with_kv_cache(regrouped_layout(model.kv_cache, plan.global_rows, strategy.width,
                                                     prompt, scanned, capacity,
                                                     rebuilds=rebuild_position(model) is not None))
    if isinstance(model, Layered) and capacity is not None:
        refuse_unassigned(model.kv_cache, plan.global_rows, capacity)
    from dew.nn.projections import pending

    compiled = program(_checked, static_argnames=("model", "trips", "pad_id", "n", "packing", "head"),
                       in_shardings=(None, plan.sharding, plan.sharding, None, None, None, None, None, None),
                       out_shardings=(None, plan.sharding))
    # A call compiled ahead of its run (`collecting`: a preview's, beside its run's training or before it)
    # places its rows as shapes and reads nothing back: the program it compiles is the one a call runs.
    ahead = collected()

    def held(tree):
        return tree if not ahead else jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype), tree)

    # A tree a loader owns arrives packed; one borrowed from a live objective packs in the call. The rows
    # are placed before the program runs on their mesh (`RowPlan.running`).
    storage, packing = decoding_storage(model, params), pending(model, params)
    rows, keys, budget = plan.place(held(request.padded())), plan.keys(request.key), np.int32(max_new_tokens)
    with plan.running():
        # A count of a looped model's passes a row's own, traced: one program for every count, this process's
        # rows' checked counts padded and placed as their prompts are (`RowPlan`).
        passes = None if counts is None else plan.place(held(plan.pad(counts)))
        failure, output = compiled(model, storage, rows, keys, budget, scanned, sampling.pad, n, *components,
                                   progress, passes, packing, sampling.head)
    if not ahead:
        # The error's flags are the one read a request waits on.
        jax.device_get(failure).throw()
    return replace(output, rows=plan.rows * n)
