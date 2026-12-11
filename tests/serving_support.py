"""Check 1 of a server's draws against a full forward of its decoder, shared by the serving tests."""

import dataclasses
import functools
import hashlib
import itertools
import os
from collections.abc import Callable, Mapping, Sequence

import cache_roundings
import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from reference_error import Followed, Rounded, as_given, assert_as_exact, widened

from dew._hashing import array_fingerprint
from dew.batch import Variables
from dew.inference.serving import Server
from dew.inference.tasks import TextGeneration
from dew.nn.inputs import ModelInputs
from dew.nn.kv_cache import KVCache
from dew.nn.visibility import with_served_blocks
from dew.sampling import Sampling

SERVED_BUDGET = 3
"""The tokens each served request draws, where a site names no other."""


@dataclasses.dataclass(frozen=True)
class Served:
    """One served request: its prompt's first `length` tokens of the draw's row, with `flipped` places
    changed, carrying the groups `groups` names (a field's group of each token, -1 for none) and the
    conditioning `conditioning` draws from the row (a cross-attention's context, one row of each
    entry), none where None."""

    length: int
    groups: Mapping[str, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    flipped: tuple[int, ...] = ()
    conditioning: Callable[[np.ndarray], Mapping[str, np.ndarray]] | None = None

    def conditioned(self, row: np.ndarray) -> dict[str, np.ndarray]:
        """The request's conditioning in the draw of `row`, empty where it has none."""
        return {} if self.conditioning is None else dict(self.conditioning(row))


def assert_same_draws(served, alone) -> None:
    """A served request draws what it draws alone: its tokens, length and termination, to the bit. Its
    likelihoods are two programs' of one arithmetic, the server's step's sums and the lone task's, which
    check 1 holds over the server's arithmetic (`assert_served_as_exact`'s sites), not here."""
    served, alone = served.host(), alone.host()
    for field in ("tokens", "lengths", "terminated"):
        np.testing.assert_array_equal(getattr(served, field), getattr(alone, field), err_msg=field)


def stacked_runs(model: nn.Module, variables: Variables, rows: int, *, held: Variables | None = None
                 ) -> list[tuple[int, ...]]:
    """The runs of layers a scanned decode step over `held`, `model`'s store of `variables` as a task reads
    it (by default its resident store of `variables` held on the host, `tasks.resident`, which stacks a
    host store's runs before it places them), and the cache its holders open stacks into a bank in its
    program: each concatenate's shape that is a layer's weight or cache leaf stacked over two or more of
    the stack's layers, none where each step reads its runs where they lie (row 14219: 47 concatenates a
    step at `LM_HYBRID`'s first eight layers)."""
    from dew.inference.tasks import resident
    from dew.nn.kernels import generation
    from dew.telemetry import hlo

    with generation.chosen(layer_scan="plain"):
        layered = model.apply(variables, rows, method="init_cache", mutable=["cache"])[1]
    banks = {(count, *leaf.shape) for leaf in jax.tree.leaves((variables, layered))
             for count in range(2, model.num_layers + 1)}
    held = resident(model, jax.device_get(variables)) if held is None else held
    cache = model.apply(held, rows, method="init_cache", mutable=["cache"])[1]["cache"]
    ids = jnp.ones((rows, 1), jnp.int32)
    step = jax.jit(lambda held, cache: model.apply({**held, "cache": cache}, ids, decode=True,
                                                   mutable=["cache"]), donate_argnums=(1,))
    (module,) = step.lower(held, cache).compile().runtime_executable().hlo_modules()
    return sorted({tuple(op.proto.shape.dimensions) for op in hlo.instructions(module)
                   if op.opcode == "concatenate"} & banks)


def assert_same_generation(actual, expected) -> None:
    """Two generations of one program over the same weights and inputs, its draws and both likelihoods to
    the bit: a task and the function it runs, a key given as a seed or as a key, a task and its placed
    copy, a server and one reloaded to the same storage, a cache held on the host and one resident."""
    actual, expected = actual.host(), expected.host()
    for field in ("tokens", "lengths", "terminated", "behavior_log_probs", "raw_log_probs"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field), err_msg=field)


def served_inputs(row: np.ndarray, request: Served, vocab: int) -> ModelInputs:
    """`request`'s prompt of the draw's `row`, carrying its groups and its conditioning, a flipped token the
    next id of `vocab`."""
    prompt = row[:request.length].copy()
    prompt[list(request.flipped)] = (prompt[list(request.flipped)] + 1) % vocab
    return ModelInputs(jnp.asarray(prompt[None], jnp.int32),
                       {name: jnp.asarray([held], jnp.int32) for name, held in request.groups.items()},
                       {name: jnp.asarray(value) for name, value in request.conditioned(row).items()})


def to_budgets(generations: list, budget: int, label: str) -> list:
    """`generations`, refused unless each drew its whole `budget`: likelihoods past a request's last drawn
    token are padding, which no full forward scores, so the check serves a task that stops at its budget
    alone (a stop id or a length policy ends a request short; one ending on its budget's last token drew
    it whole)."""
    if any(np.any(np.asarray(generation.lengths) != budget) for generation in generations):
        raise ValueError(f"{label}: a request drew fewer tokens than its budget of {budget}; serve a task "
                         "that stops at its budget alone")
    return generations


def full_forward(model: nn.Module):
    """`model`'s log probabilities `[B, S, V]` over its weights, tokens, their fields and a request's
    conditioning (none where it is empty), compiled as Dew's users compile a forward."""
    def logits(weights, tokens, groups, conditioning):
        read = {"conditioning": conditioning} if conditioning else {}
        logits = model.apply(weights, tokens, **groups, **read)
        assert isinstance(logits, jax.Array)
        return jax.nn.log_softmax(logits)

    return jax.jit(logits)


def drawn_scores(forward, weights: Variables, prompt: np.ndarray, tokens: np.ndarray,
                 held: dict[str, np.ndarray], *, per_step: bool, policy: Sampling) -> list[np.ndarray]:
    """Each drawn token's log probability `[D, T]` under `forward` (`[D, S, V]` log probabilities over
    `weights`, tokens and their `held` fields) after `prompt` `[D, P]`, D draws' prompts of one request side
    by side, and the tokens `[D, T]` drawn before it: with `per_step`, from a forward of its own over the
    prompt and those tokens, at the width the step that drew it reads (ledger 1543: a step's reference at
    the shapes the step computes); else from one forward over the whole row, as a float64 truth, whose
    products round alike at every shape. Where `policy` samples, each token's log probability under its law
    too (`behavior`), after the raw one."""
    count, width = prompt.shape

    def at(step: int) -> jax.Array:
        tail = np.full((count, step), -1, np.int32)
        fields = {name: jnp.asarray(np.concatenate([value, tail], 1)) for name, value in held.items()}
        logits = forward(weights, jnp.asarray(np.concatenate([prompt, tokens[:, :step]], 1)), fields)
        return logits[:, width - 1:]

    steps = tokens.shape[1]
    read = jnp.stack([at(step)[:, step] for step in range(steps)], 1) if per_step else at(steps - 1)
    laws = [read] if policy.temperature == 0 else [read, behavior(read, policy)]
    return [np.asarray(jnp.take_along_axis(law, jnp.asarray(tokens)[..., None], -1)[..., 0]) for law in laws]


def behavior(log_probs: jax.Array, policy: Sampling) -> jax.Array:
    """`log_probs` `[..., V]` under `policy`'s law of a temperature and a top-k, in Transformers' order as
    `Sampling` runs them: the scores over the temperature, all but the `top_k` highest removed (every score
    tied at the cutoff kept), normalized over what is kept."""
    scaled = log_probs / policy.temperature
    if policy.top_k is not None:
        cutoff = jnp.sort(scaled, axis=-1)[..., -min(policy.top_k, scaled.shape[-1])][..., None]
        scaled = jnp.where(scaled < cutoff, -jnp.inf, scaled)
    return jax.nn.log_softmax(scaled, axis=-1)


AHEAD = 8
"""The draws a full forward scores together (`full_forward_scores`): a draw's and the next ones', a
request's prompts of one length side by side, its every step's forward one call for them all."""


def drawn_until(count: int) -> int:
    """The seed past a site's last drawn of `count` declared: a map task's range's end where it draws one
    (`check1_wire.DRAWS`), the declared count else."""
    from check1_wire import DRAWS

    span = os.environ.get(DRAWS)
    return min(int(span.split(":")[1]), count) if span else count


class Ahead:
    """A site's draws (`draw(seed)`) as the gate asks for them, and the later ones a full forward scores
    ahead of their turn (`ahead`), each handed to the gate once when its turn comes, a draw asked again
    made again (the gate's check that a draw is its seed's); and the seed each drawn row is of."""

    def __init__(self, draw: Callable[[int], tuple]):
        self._draw, self._held, self._seeds = draw, {}, {}

    def __call__(self, seed: int) -> tuple:
        return self._held.pop(seed) if seed in self._held else self._made(seed)

    def ahead(self, seed: int) -> tuple:
        if seed not in self._held:
            self._held[seed] = self._made(seed)
        return self._held[seed]

    def seed_of(self, row) -> int | None:
        return self._seeds.get(np.asarray(row).tobytes())

    def _made(self, seed: int) -> tuple:
        inputs = self._draw(seed)
        self._seeds[np.asarray(inputs[0]).tobytes()] = seed
        return inputs


def full_forward_scores(task: TextGeneration, requests: Sequence[Served], forward, variables: Variables, *,
                        wide: bool, drawn: Ahead, upto: int):
    """The full forward's scores of each request's draws (`scored(row, drawn)`), `forward`'s (`full_forward`,
    compiled as Dew's users compile a forward, as the server's programs are) over `variables`: the draw asked
    for scored beside the `AHEAD - 1` draws of the seeds after its own below `upto` (`drawn.ahead`, the
    last again where fewer remain), each request's prompts side by side, so a block's forwards are one call
    where each draw's were its own. The reference arm scores each drawn token from a forward of its own over
    the prompt and the tokens drawn before it, at the width the server's step reads (ledger 1543, the gate's
    ruling: a step's reference at the shapes the step computes); the float64 truth (`wide`: the float64
    twin over the variables widened), whose products round alike at every shape, scores them all from one
    forward over the whole row. Every request's raw scores, then, where `task` samples, every request's
    under its law, as the served arm orders them."""
    vocab = task.model.vocab_size
    weights = widened(variables) if wide else variables
    found: dict[tuple, tuple] = {}

    def block(draws: Sequence[tuple]) -> list[tuple]:
        """Each of `draws` (a row and its requests' draws) scored, request by request over them all."""
        scores: list[list] = [[] for _ in draws]
        for index, request in enumerate(requests):
            inputs = [served_inputs(np.asarray(row), request, vocab) for row, _ in draws]
            prompt = np.concatenate([np.asarray(each.tokens) for each in inputs])
            tokens = np.stack([np.asarray(made[index]) for _, made in draws])
            carried = {name: np.concatenate([np.asarray(each.token_fields[name]) for each in inputs])
                       for name in inputs[0].token_fields}
            held = with_served_blocks(carried, np.ones(prompt.shape, bool), task.prefix)
            conditioned = [request.conditioned(np.asarray(row)) for row, _ in draws]
            given = {name: np.concatenate([each[name] for each in conditioned]) for name in conditioned[0]}
            reading = functools.partial(forward, conditioning=widened(given) if wide else given)
            laws = drawn_scores(reading, weights, prompt, tokens, held, per_step=not wide,
                                policy=task.sampling)
            for at, kept in enumerate(scores):
                kept.append([law[at] for law in laws])
        return [tuple(itertools.chain.from_iterable(zip(*each, strict=True))) for each in scores]

    @as_given
    def scored(row, made, _served=None):
        # Each draw's scores handed once, the draw asked again scored again (the gate's check that an arm is
        # a function of its inputs).
        key = fingerprint((row, made))
        if key not in found:
            seed = drawn.seed_of(row)
            later = () if seed is None else range(seed + 1, min(seed + AHEAD, upto))
            draws = [(row, made), *(drawn.ahead(each)[:2] for each in later)]
            draws += [draws[-1]] * (AHEAD - len(draws))
            for each, value in zip(draws, block(draws), strict=True):
                found.setdefault(fingerprint(each), value)
        return found.pop(key)
    return scored


def fingerprint(tree) -> tuple:
    """`tree`'s identity bit for bit: its structure and a digest of its leaves, each fingerprinted as Dew
    fingerprints an array (`dew._hashing.array_fingerprint`: its dtype, shape and bytes)."""
    leaves, structure = jax.tree.flatten(tree)
    hasher = hashlib.sha256()
    for leaf in leaves:
        array_fingerprint(hasher, np.asarray(leaf))
    return structure, hasher.digest()


def served_row(seed: int, vocab: int, width: int) -> np.ndarray:
    """The row of `width` tokens a served check draws at `seed`, which each request's prompt is cut from."""
    return np.random.default_rng([0x1536, seed]).integers(1, vocab, width).astype(np.int32)


def served_rounds(server: Server, requests: Sequence[Served], row: np.ndarray, rounds: Sequence[int],
                  budget: int, hits: Sequence[int] | None, label: str) -> list:
    """`server`'s generations of `row`'s `requests`, each drawing `budget` tokens under its own key, queued
    in `rounds` (how many go in together before the server runs them), the shared prefix tokens after each
    round `hits` where given (`prefix_hits`); a request that ended before its budget is refused
    (`to_budgets`)."""
    vocab = server.model.vocab_size
    tickets, shared, before = [], [], server.prefix_hits
    for end in itertools.accumulate(rounds):
        tickets.extend(server.submit(served_inputs(row, requests[index], vocab), budget, key=index)
                       for index in range(len(tickets), end))
        server.run()
        shared.append(server.prefix_hits - before)
    assert hits is None or shared == list(hits), shared
    return to_budgets([ticket.result().host() for ticket in tickets], budget, label)


def assert_served_to_the_bit(task: TextGeneration, requests: Sequence[Served], label: str, *, serving: dict,
                             sized: dict, hits: Sequence[int], draws: int,
                             rounds: Sequence[int] | None = None, budget: int = SERVED_BUDGET) -> None:
    """A server over `task` with `serving` serves `requests` what a server with `sized` serves them, over
    `draws` draws of a served check's rows (`served_row`), every field to the bit, with its own shared prefix
    tokens after each round (`hits`): the two differ in what they keep of a prefix and where (how many
    states, on the device or the host), not in a step's program, so a state restored, read back from the
    host or computed again is the same bits, and check 1 of the server with `sized`
    (`assert_served_as_exact`, the site that names those options) holds this one's likelihoods too."""
    if rounds is None:
        rounds = (1,) * len(requests)
    mine, theirs = (Server.from_task(task, **options) for options in (serving, sized))
    vocab, width = task.model.vocab_size, max(request.length for request in requests)
    for seed in range(draws):
        row = served_row(seed, vocab, width)
        ours = served_rounds(mine, requests, row, rounds, budget, hits, label)
        for served, held in zip(ours, served_rounds(theirs, requests, row, rounds, budget, None, label),
                                strict=True):
            assert_same_generation(served, held)


def samples(policy: Sampling, label: str) -> bool:
    """Whether `policy` samples, refused where it does under a law the check does not score (`behavior`)."""
    # The law's own controls: which ids end or pad a row is no part of a token's likelihood.
    others = dataclasses.replace(policy, temperature=1.0, top_k=None, eos_token_ids=None, pad_token_id=None)
    if policy.temperature != 0 and others != Sampling():
        raise ValueError(f"{label}: the check scores a sampled draw under a temperature and a top-k alone, "
                         f"not {policy}")
    return policy.temperature != 0


def assert_served_as_exact(task: TextGeneration, requests: Sequence[Served], label: str, *, serving: dict,
                           seeds: tuple[int, int], hits: Sequence[int] | None = None,
                           rounds: Sequence[int] | None = None, budget: int = SERVED_BUDGET,
                           alone: bool = True, truth: tuple[nn.Module, Variables] | None = None) -> None:
    """Check 1 of a server's draws: requests through a server over `task` with `serving`, queued in
    `rounds` (how many go in together before the server runs them; all at once where None, one a round
    where `hits` is given), with `hits` the shared prefix tokens after each round (`prefix_hits`), draw
    what the lone task draws, and score each drawn token's raw log probability on par with a full forward
    of the decoder over the prompt, its groups (the prefix run's where it carries none) and the tokens
    drawn before it, from the float64 twin's. `task` stops at its `budget` alone and draws greedily, or
    samples at a temperature and a top-k, each request under its own key: its behavior log probabilities
    are then held the same way, to the same forward's under that law (`behavior`); a law of other controls
    is refused, which the check does not score.

    Without `alone`, the tokens scored are the server's own draws, each draw one run of it, and the lone
    task's own draws are held to the same full forward after it, so served and alone are each on par with
    it: a model whose products round at boundaries (a quantized memory's moving weights, ledger 2032)
    draws, from one program of its arithmetic and another, tokens that need not agree, a lone task
    batched with itself among them. `truth` is the decoder and float variables whose float64 twin is the
    truth where the task's own do not widen to one (a served quantization's stored codes); the task's by
    default. `seeds` are the served site's and the lone one's declared seeds, sized paired by `seeds_for`
    on armada, never here: sizing a site serves its draws again, run after run."""
    if rounds is None:
        rounds = (len(requests),) if hits is None else (1,) * len(requests)
    sampled = samples(task.sampling, label)
    decoder, variables, vocab = task.model, task.variables, task.model.vocab_size
    held_model, held_variables = (decoder, variables) if truth is None else truth
    wide = held_model.clone(dtype=jnp.float64)
    width = max(request.length for request in requests)

    # One server for every draw, as a deployment serves request after request: its programs compile
    # once, and a draw's prompts share no page with another's, their tokens drawn apart.
    server = Server.from_task(task, **serving)
    services: dict[bytes, list] = {}

    def serve(row) -> list:
        """The server's generations of `row`'s requests (`served_rounds`): each row served once, as a
        deployment serves a prompt, and asked again (the gate's check that a draw and an arm are functions
        of their inputs) the generations of that one service, as a second would read the pages and states
        the first left, which no other draw's prompt shares."""
        if (key := np.asarray(row).tobytes()) not in services:
            services[key] = served_rounds(server, requests, row, rounds, budget, hits, label)
        return services[key]

    def drawn_row(seed) -> np.ndarray:
        return served_row(seed, vocab, width)

    def likelihoods(generations) -> tuple:
        """Each request's raw log probabilities, then, where the task samples, each one's under its law."""
        fields = ("raw_log_probs", "behavior_log_probs") if sampled else ("raw_log_probs",)
        return tuple(np.asarray(getattr(generation, field)[0], np.float32)
                     for field in fields for generation in generations)

    def draw(seed):
        row = drawn_row(seed)
        if not alone:
            # The server's draws and their likelihoods as it scored them, from one run of it.
            generations = serve(row)
            drawn = tuple(np.asarray(generation.tokens)[0, -budget:] for generation in generations)
            return row, drawn, likelihoods(generations)
        drawn = tuple(np.asarray(task(served_inputs(row, request, vocab), budget, key=index).host()
                                 .tokens)[0, -budget:] for index, request in enumerate(requests))
        return row, drawn

    @as_given
    def served(row, drawn, scored=None):
        if scored is not None:
            return scored
        generations = serve(row)
        for generation, tokens in zip(generations, drawn, strict=True):
            np.testing.assert_array_equal(generation.tokens[0, -budget:], tokens)
        return likelihoods(generations)

    # Paired: the server and the full forward run one model's arithmetic over the same weights and tokens,
    # their errors moving together across draws, which a hybrid stack's recurrence spreads too widely for
    # the reference compared with itself to resolve: a caller's seeds are sized paired (`seeds_for`).
    forwards = full_forward(decoder), full_forward(wide)

    def judged(served, draw, label: str, count: int) -> None:
        """Check 1 of `served` over `draw`'s `count` seeds, a map task's own range where it draws one, the
        full forward scoring a block of draws at a time (`full_forward_scores`)."""
        drawn = Ahead(draw)
        upto = drawn_until(count)
        reference, held_truth = (
            full_forward_scores(task, requests, forward, weights, wide=widen, drawn=drawn, upto=upto)
            for forward, weights, widen in ((forwards[0], variables, False), (forwards[1], held_variables,
                                                                             True)))
        assert_as_exact(served, reference, drawn, label, seeds=count, truth_fn=held_truth)

    judged(served, draw, label, seeds[0])
    if alone:
        return

    def drawn_alone(seed):
        """The lone task's draws of the seed's requests and their likelihoods as it scored them."""
        row = drawn_row(seed)
        generations = [task(served_inputs(row, request, vocab), budget, key=index).host()
                       for index, request in enumerate(requests)]
        return row, tuple(np.asarray(generation.tokens)[0, -budget:] for generation in generations), \
            likelihoods(generations)

    # The lone task held to the same full forward: served and alone each on par with it, so with each other.
    judged(as_given(lambda row, drawn, scored: scored), drawn_alone, f"{label} alone", seeds[1])


def assert_served_through_its_cache_as_exact(task: TextGeneration, requests: Sequence[Served], label: str, *,
                                             serving: dict, budget: int, seeds: int,
                                             hits: Sequence[int] | None = None) -> None:
    """Check 1 of a server over a quantized cache (`serving`'s `cache`, its `quantized`; ledger 5681):
    `requests` of a drawn row (`served_row`), served one a round, score their own draws'
    raw log probabilities on par with the decoder's own cached decode of each prompt and its draws through
    a cache of the same format. Each arm gives the values its cache rounded and the codes and scales it
    stored (`cache_roundings`), and is held to the float64 forward over the request's tokens that reads the
    codes and scales its own cache held (`Followed`): a float32 rounding a value within its noise of a
    code's boundary decides it either way, so no truth that rounds for itself holds every arm
    (docs/design/testing.md, a quantized computation's truth). Each request is served in a round of its
    own, so the roundings a round reports are its own row's (`Written.row`). Where `hits` is given (a prefix
    cache's: `serving`'s `cache.prefix_cache`), each round reads that many prompt tokens from the pages
    earlier rounds left, and a request's slots before its own writes hold the codes those rounds wrote
    (`cache_roundings.held`). `seeds` is the site's declared count, sized paired by `seeds_for` on armada."""
    quantized = serving["cache"].layout.quantized
    decoder, variables, vocab = task.model, task.variables, task.model.vocab_size
    width = max(request.length for request in requests)

    def named(prefix: str, held: dict) -> dict:
        """A request's roundings by name as the site names them: its values under `rounded/<request>`, its
        decisions under `<request>`."""
        return {f"{prefix}/{name}": value for name, value in held.items()}

    # One server for every draw, its programs traced once under the capture, each request in its own round.
    with cache_roundings.traced():
        server = Server.from_task(task, **serving)
    services: dict[bytes, tuple[Rounded, tuple[np.ndarray, ...]]] = {}

    def serve(row: np.ndarray) -> tuple[Rounded, tuple[np.ndarray, ...]]:
        """The server's scores of `row`'s requests' draws with its cache's roundings, and the draws: each row
        served once, as a deployment serves a prompt (`assert_served_as_exact`'s `serve`)."""
        if (key := row.tobytes()) not in services:
            scores, drawn, rounded, decisions, rounds, shared = [], [], {}, {}, [], []
            for index, request in enumerate(requests):
                before = server.prefix_hits
                with cache_roundings.traced(), cache_roundings.collected() as written:
                    ticket = server.submit(served_inputs(row, request, vocab), budget, key=index)
                    server.run()
                    generation, = to_budgets([ticket.result().host()], budget, label)
                shared.append(server.prefix_hits - before)
                rounds.append(written)
                drawn.append(np.asarray(generation.tokens)[0, -budget:])
                scores.append(np.asarray(generation.raw_log_probs[0], np.float32))
                values, decided = cache_roundings.held(rounds, request.length + budget - 1)
                rounded.update(named(f"rounded/{index}", values))
                decisions.update(named(str(index), decided))
            assert hits is None or shared == list(hits), shared
            services[key] = Rounded({"scores": tuple(scores), **rounded}, decisions), tuple(drawn)
        return services[key]

    def draw(seed):
        row = served_row(seed, vocab, width)
        return row, serve(row)[1]

    @as_given
    def served(row, drawn):
        del drawn
        return serve(row)[0]

    cached = decoder.with_kv_cache(KVCache(quantized=quantized))
    opened = jax.jit(lambda weights: cached.apply(weights, 1, method="init_cache",
                                                  mutable=["cache"])[1]["cache"])

    @jax.jit
    def stepped(weights, cache, tokens):
        with cache_roundings.traced():
            logits, held = cached.apply({**weights, "cache": cache}, tokens, mutable=["cache"], decode=True)
        return jax.nn.log_softmax(logits[0, -1]), held["cache"]

    @as_given
    def reference(row, drawn):
        """The decoder's own cached decode of each prompt and the tokens the server drew after it, a call a
        token, and its cache's roundings."""
        scores, rounded, decisions = [], {}, {}
        for index, (request, tokens) in enumerate(zip(requests, drawn, strict=True)):
            with cache_roundings.collected() as written:
                read, cache = stepped(variables, opened(variables), served_inputs(row, request, vocab).tokens)
                laws = [read]
                for token in tokens[:-1]:
                    read, cache = stepped(variables, cache, jnp.asarray([[token]], jnp.int32))
                    laws.append(read)
            scores.append(np.asarray(jnp.stack(laws))[np.arange(budget), tokens])
            values, decided = cache_roundings.held([written], request.length + budget - 1)
            rounded.update(named(f"rounded/{index}", values))
            decisions.update(named(str(index), decided))
        return Rounded({"scores": tuple(scores), **rounded}, decisions)

    wide = decoder.clone(dtype=jnp.float64).with_kv_cache(
        KVCache(quantized=quantized))

    @jax.jit
    def forward(weights, tokens, decided):
        with cache_roundings.traced(decided):
            cache = wide.apply(weights, 1, method="init_cache", mutable=["cache"])[1]["cache"]
            logits, _ = wide.apply({**weights, "cache": cache}, tokens, mutable=["cache"], decode=True)
        return jax.nn.log_softmax(logits[0])

    @as_given
    def truth(decisions, row, drawn):
        """Each request's tokens through the float64 twin in one call, its cache reading the codes and scales
        an arm's cache held (`decisions`), and the values its own roundings would have rounded."""
        weights, scores, rounded = widened(variables), [], {}
        for index, (request, tokens) in enumerate(zip(requests, drawn, strict=True)):
            prompt = np.asarray(served_inputs(row, request, vocab).tokens)[0]
            whole = np.concatenate([prompt, tokens[:-1]])[None]
            own = {name.split("/", 1)[1]: held for name, held in decisions.items()
                   if name.split("/", 1)[0] == str(index)}
            with cache_roundings.collected() as written:
                laws = forward(weights, jnp.asarray(whole, jnp.int32), own)
            scores.append(np.asarray(laws[request.length - 1:])[np.arange(budget), tokens])
            rounded.update(named(f"rounded/{index}", cache_roundings.held([written], whole.shape[1])[0]))
        return {"scores": tuple(scores), **rounded}

    followed = Followed(truth, cache_roundings.rounds(quantized))
    assert_as_exact(served, reference, draw, label, seeds=seeds, followed=followed)


