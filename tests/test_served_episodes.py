"""An episode cohort served in process (`EpisodeCollector.cache`): its turns run through the serving
engine, each turn prefilling only what follows its row's last, and draw what the policy draws whole."""

from contextlib import contextmanager
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import float64_twin
from reference_error import as_given, assert_as_exact
from serving_support import hybrid_model
from upstream_support import digest

from dew.inference.serving import Server
from dew.inference.serving_caches import PagedKV
from dew.inference.tasks import TextGeneration
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels import generation
from dew.objectives.rl import EpisodeCollector
from dew.objectives.rl.episodes import EpisodeStatus, Observation
from dew.objectives.rl.sessions import Snapshot, Task
from dew.sampling import Sampling

VOCAB, START, REPLY, EOS, PAD = 16, 1, 2, 3, 0
PROMPT, RESPONSE, TURNS, GROUPS = 32, 4, 3, 4
SAMPLED = Sampling(temperature=.7, top_k=2, eos_token_ids=EOS, pad_token_id=PAD)
GREEDY = replace(SAMPLED, temperature=0.0, top_k=None)
SEEDS = 64
"""The forked calls' draws (test_forked_calls' FORK_SEEDS): a cohort's likelihoods over drawn weights."""


def attention_model() -> CausalTransformer:
    return CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, num_kv_heads=2,
                             head_dim=8, mlp_features=32, max_seq_len=64, dtype="float32")


MODELS = {"attention": attention_model, "hybrid": lambda: hybrid_model(VOCAB)}


class Conversation:
    """A session that answers any action: its context the action's and a reply, `TURNS` times, then done,
    so every turn's context continues the last (what a served row reads back)."""

    def __init__(self):
        self.turns = 0

    def reset(self):
        return Observation((START,))

    def step(self, action):
        self.turns += 1
        if self.turns == TURNS:
            return Observation((), EpisodeStatus.COMPLETED, "done", reward=1.0)
        return Observation((*action.prompt, *action.tokens, REPLY))


@contextmanager
def conversations(identity):
    del identity
    yield Conversation()


def collector(model, variables, sampling, *, n: int = 1, **changes) -> EpisodeCollector:
    """A collector of `conversations` over `model`'s policy drawing `n` continuations a prompt."""
    return EpisodeCollector(TextGeneration(model, variables, n=n), conversations, lambda episode: 1.0, PROMPT,
                            RESPONSE, TURNS, sampling=sampling, **changes)


def test_a_collector_overriding_the_temperature_alone_ends_its_turns_on_its_tasks_eos():
    """A collector given a plain temperature over a task that names its EOS collects under the two together,
    where it was refused for naming no EOS of its own; one whose task names none either is refused."""
    model = attention_model()
    variables = nn.unbox(model.init(jax.random.key(3), jnp.ones((1, 2), jnp.int32)))
    warmer = Sampling(temperature=0.7)
    over = EpisodeCollector(TextGeneration(model, variables, sampling=SAMPLED), conversations,
                            lambda episode: 1.0, PROMPT, RESPONSE, TURNS, sampling=warmer)
    episodes = over.episodes(Snapshot(variables, 0, 0, jax.random.key(23)), [Task("31")], GROUPS)
    assert {episode.sampling.stops for episode in episodes} == {(EOS,)}
    with pytest.raises(ValueError):
        collector(model, variables, warmer)


def collected(collector: EpisodeCollector, variables, key: int = 23, updates: int = 0
              ) -> dict[str, np.ndarray]:
    """One cohort of `GROUPS` episodes of one task, its snapshot after `updates` updates: every turn's
    context (right-padded with -1), action (padded with -1) and both likelihoods, by episode and turn."""
    snapshot = Snapshot(variables, updates, updates, jax.random.key(key))
    episodes = collector.episodes(snapshot, [Task("31")], GROUPS)
    shape = (len(episodes) * TURNS, RESPONSE)
    held = {"tokens": np.full(shape, -1, np.int32), "raw": np.zeros(shape, np.float64),
            "behavior": np.zeros(shape, np.float64),
            "contexts": np.full((len(episodes) * TURNS, PROMPT), -1, np.int32)}
    for index, episode in enumerate(episodes):
        for turn, transition in enumerate(episode.transitions):
            action, row = transition.action, index * TURNS + turn
            count = len(action.tokens)
            held["tokens"][row, :count] = action.tokens
            held["raw"][row, :count] = action.raw_log_probs
            held["behavior"][row, :count] = action.behavior_log_probs
            held["contexts"][row, :len(action.prompt)] = action.prompt
    return held


def scored(model, sampling: Sampling):
    """The likelihoods a policy draws a turn's action with, teacher-forced in `model` (the float64 twin, the
    truth): each action token's raw log-probability, and its log-probability under the sampling's
    temperature and top-k where the sampling draws (none where it is greedy)."""
    # Every turn's context and action in one batch, padded at the end: a causal model's logits at a place
    # read no later one, so a row's are its own whole sequence's.
    logits_of = jax.jit(lambda variables, sequences: model.apply(variables, sequences, method="logits"))

    def score(variables, contexts, tokens) -> dict[str, np.ndarray]:
        raw = np.zeros(tokens.shape, np.float64)
        behavior = np.zeros(tokens.shape, np.float64)
        sequences = np.zeros((tokens.shape[0], contexts.shape[1] + tokens.shape[1]), np.int32)
        for row in range(tokens.shape[0]):
            whole = np.concatenate([contexts[row][contexts[row] >= 0], tokens[row][tokens[row] >= 0]])
            sequences[row, :len(whole)] = whole
        every = logits_of(variables, jnp.asarray(sequences))
        for row in range(tokens.shape[0]):
            context = contexts[row][contexts[row] >= 0]
            action = tokens[row][tokens[row] >= 0]
            if not len(action):
                continue
            logits = every[row, len(context) - 1:len(context) + len(action) - 1]
            picked = jnp.asarray(action)[:, None]

            def chosen(scores, picked=picked):
                return np.asarray(jnp.take_along_axis(jax.nn.log_softmax(scores), picked, 1)[:, 0])

            raw[row, :len(action)] = chosen(logits)
            if sampling.temperature:
                scaled = logits / sampling.temperature
                floor = jnp.sort(scaled, axis=-1)[:, -sampling.top_k][:, None]
                behavior[row, :len(action)] = chosen(jnp.where(scaled >= floor, scaled, -jnp.inf))
        return {"raw": raw, "behavior": behavior} if sampling.temperature else {"raw": raw}
    return score


# The slow greedy hybrid's draws run as armada's map tasks: it took 137 s whole in train 1246's CI and 135 s
# cold in main 2f6b65a64's durations record (row 12407).
@pytest.mark.parametrize(("kind", "sampling"), [
    pytest.param("attention", GREEDY, id="greedy-attention"),
    pytest.param("hybrid", GREEDY, id="greedy-hybrid",
                 marks=pytest.mark.check1_shards(seeds=64, per_task=16)),
    pytest.param("attention", SAMPLED, id="sampled-attention"),
    pytest.param("hybrid", SAMPLED, id="sampled-hybrid")])
def test_a_served_cohort_draws_what_its_policy_draws_whole(kind, sampling):
    """A cohort of conversations served over a paged cache, each turn's context continuing its row's last
    (the server reading that history's pages, and an attention-and-delta-net hybrid its recurrent state,
    and prefilling the rest), draws what the policy draws prefilling every turn whole: every context and
    action token for token on every draw check 1 takes, greedy and sampled alike (the key stream folded
    by the global row, however a prompt was split), and the likelihoods it draws them with on par with
    the whole policy's, by check 1 against the actions teacher-forced in the float64 twin, over drawn
    weights. The contexts and actions are check 1's leaves too, their truth the whole policy's: a served
    draw that differs by one token is infinitely further from it than the whole one, which is it."""
    model = MODELS[kind]()
    initialized = jax.jit(model.init)

    def draw(seed: int):
        return (nn.unbox(initialized(jax.random.key(seed), jnp.ones((1, 2), jnp.int32))),)

    served = collector(model, draw(0)[0], sampling, cache=PagedKV(page_size=2))
    whole = collector(model, draw(0)[0], sampling)
    names = ("raw", "behavior") if sampling.temperature else ("raw",)
    truth_score = scored(float64_twin(model), sampling)
    # The whole arm's contexts and actions by the bytes of the weights it drew them over, which its truth
    # teacher-forces.
    drawn_whole: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def likelihoods(arm, kept=None):
        @as_given
        def run(variables):
            drawn = collected(arm, variables)
            if kept is not None:
                kept[digest(variables)] = (drawn["contexts"], drawn["tokens"])
            return {**{held: drawn[held] for held in names}, "contexts": drawn["contexts"],
                    "tokens": drawn["tokens"]}
        return run

    @as_given
    def truth(variables):
        # The actions the whole policy drew, teacher-forced in the float64 twin: its arm's, over the weights
        # the gate widened (float32's exactly), or drawn as its arm draws them, in float32 outside the
        # truth's x64 (row 12407: under x64 the collection compiled and ran each draw a second time).
        narrow = jax.tree.map(lambda leaf: np.asarray(leaf, np.float32), variables)
        drawn = drawn_whole.get(digest(narrow))
        if drawn is None:
            with jax.enable_x64(new_val=False):
                collection = collected(whole, narrow)
            drawn = (collection["contexts"], collection["tokens"])
        with jax.enable_x64(new_val=True):
            wide = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64), variables)
            return {**truth_score(wide, *drawn), "contexts": drawn[0], "tokens": drawn[1]}

    assert_as_exact(likelihoods(served), likelihoods(whole, drawn_whole), draw, f"served {kind} episodes",
                    seeds=SEEDS, truth_fn=truth)


def test_a_collectors_served_cohorts_share_one_server_released_between_them(tmp_path):
    """A collector's served cohorts (`EpisodeCollector.cache`) share one server: made for the first, each
    later cohort's snapshot reloaded into it (`Server.reload`), and its cache, states and copy of the weights
    released when a cohort's collection returns (`Server.release`), which admits nothing until reloaded: a
    later cohort draws what a fresh collector's own server draws over the same snapshot, every action and
    likelihood (row 14230: a server made a cohort was most of a served cohort's host time), each later
    cohort at a run's progress an update past the one before (row 14638: the progress a cohort draws at is
    a reload's to hand the server). A cohort whose keys another PRNG draws, traced under other kernel choices
    (its stack run a layer at a time) or compiled with other XLA options is served by a server made for it,
    as a fresh collector's is, each changed alone from the server held before it (train 1531's review: a
    server made under other trace states or options was reused)."""
    from contextlib import ExitStack

    from dew.nn.kernels.options import compiled_with

    model = attention_model()
    first, second = (nn.unbox(jax.jit(model.init)(jax.random.key(seed), jnp.ones((1, 2), jnp.int32)))
                     for seed in (0, 1))
    served = collector(model, first, GREEDY, cache=PagedKV(page_size=2))
    collected(served, first)
    server = served.served.server
    assert server is not None and server.released
    with pytest.raises(ValueError):
        server.submit([1, 2], 1, key=0)
    # The pages earlier runs left in a store change a cohort's bits, so it is named with `repeatable` False.
    stored = PagedKV(page_size=2, prefix_store=tmp_path)
    for named in (lambda: replace(served, cache=stored),
                  lambda: Server.from_task(served.policy, slots=2, capacity=64, cache=stored,
                                           repeatable=True)):
        with pytest.raises(ValueError):
            named()
    assert replace(served, cache=stored, repeatable=False).cache is stored
    # Each cohort's context changes one state more than the one before it.
    changes = {"the same trace states": (),
               "another PRNG": (lambda: jax.default_prng_impl("rbg"),),
               "a stack a layer at a time": (lambda: generation.chosen(layer_scan="plain"),),
               "other XLA options": (lambda: compiled_with({"xla_dump_to": str(tmp_path)}),)}
    entered: tuple = ()
    for updates, (label, change) in enumerate(changes.items(), start=1):
        entered += change
        held = served.served.server
        with ExitStack() as stack:
            for context in entered:
                stack.enter_context(context())
            again = collected(served, second, updates=updates)
            fresh = collected(collector(model, second, GREEDY, cache=PagedKV(page_size=2)), second,
                              updates=updates)
        assert served.served.server.released
        assert (served.served.server is held) == (label == "the same trace states"), label
        for name, expected in fresh.items():
            np.testing.assert_array_equal(again[name], expected, err_msg=f"{label} {name}")
