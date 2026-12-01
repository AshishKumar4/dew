"""An episode cohort served in process (`EpisodeCollector.cache`): its turns run through the serving
engine, each turn prefilling only what follows its row's last, and draw what the policy draws whole."""

import logging
from contextlib import contextmanager
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import float64_twin
from reference_error import as_given, assert_as_exact
from test_serving import hybrid_model
from upstream_support import digest

from dew.inference.serving import PagedKV
from dew.inference.tasks import TextGeneration
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.inputs import ModelInputs, pad_token_rows
from dew.nn.kernels import generation
from dew.nn.kv_cache import KVCache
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


PAGE = 2
"""The page a model the scheduler cells declare holds (`KVCache.page_size`): a cohort's later turns extend
whole pages of their rows' histories."""


@pytest.mark.parametrize("searched", [False, True], ids=["sampled", "beams"])
@pytest.mark.parametrize("kind", sorted(MODELS))
def test_an_episode_schedulers_cohort_draws_what_its_policy_draws_whole(kind, searched):
    """An episode scheduler over a `TextGeneration` policy (`RolloutScheduler.episodes`): one drawing a row a
    prompt by sampling, its model declaring pages, it serves over those pages (`served_layout`), its later
    turns extending whole pages of their rows' histories, which they read back and prefill only what
    follows; one searching beams, which a server over pages does not draw, it draws whole, its policy's
    decode over its model's cache as a search lays it (`Regrouping`, `regrouped_layout`: an undivided pool
    keeps its pages, sized for the search, rows 7934 and 8508). Either way its cohort is what the policy
    collects prefilling every turn whole: every turn's context and action token for token, over drawn
    weights (row 7905); a served cohort's likelihoods are held to check 1 beside."""
    from dew.objectives.rl import GRPOObjective
    from dew.objectives.rl.scheduler import RolloutScheduler, Synchronous
    from dew.sampling.strategies import Beam

    model = MODELS[kind]().with_kv_cache(KVCache(page_size=PAGE))
    # Every token but the pad ends a turn, so each episode runs its turns and its contexts grow past pages.
    # The collector's policy runs over its task's (`Sampling.with_defaults_of`): a task searching beams keeps
    # its search where the collector's names none, and the cohort's layout is laid for it (Train 1208's review
    # F1: the task's strategy was dropped, its turns sampled over pages).
    sampling = replace(GREEDY if searched else SAMPLED, eos_token_ids=tuple(range(1, VOCAB)))
    initialized = jax.jit(model.init)
    for seed in range(4):
        variables = nn.unbox(initialized(jax.random.key(seed), jnp.ones((1, 2), jnp.int32)))
        policy = TextGeneration(model, variables,
                                sampling=Sampling(strategy=Beam(width=2) if searched else None))
        acquisition = RolloutScheduler.episodes(
            policy, conversations, lambda episode: 1.0,
            objective=GRPOObjective(model, seq_len=PROMPT + RESPONSE), max_prompt_tokens=PROMPT,
            max_new_tokens=RESPONSE, max_turns=TURNS, sampling=sampling).acquisition
        assert isinstance(acquisition, Synchronous)
        drawing = acquisition.collector
        assert isinstance(drawing, EpisodeCollector)
        cache = drawing.cache
        layout = None if cache is None else cache.layout
        if searched:
            assert layout is None, "a policy searching beams is drawn whole"
        else:
            assert layout is not None and layout.page_size == PAGE, "the cohort served over its model's pages"
        scheduled = collected(acquisition.collector, variables)
        whole = collected(EpisodeCollector(policy, conversations, lambda episode: 1.0, PROMPT, RESPONSE,
                                           TURNS, sampling=sampling), variables)
        # A later turn's history holds whole pages, which a served one reads back.
        assert int(np.max(np.sum(scheduled["contexts"] >= 0, axis=-1))) > 2 * PAGE
        for name in ("contexts", "tokens"):
            np.testing.assert_array_equal(scheduled[name], whole[name], err_msg=f"seed {seed}: {name}")


# A turn's row at the measured crossover (`serving.SHARED_PAGES_FROM`, 2048) in whole pages of 64, its
# prompt allowed to fill it; one of PROMPT tokens, below it.
CROSSING = 2048 - RESPONSE


@pytest.mark.parametrize(("max_seq_len", "prompt", "n", "paged"),
                         [(2048 + 64, CROSSING, 1, True), (64, PROMPT, 1, False), (48, PROMPT, 1, False),
                          (2048 + 64, CROSSING, 2, False)],
                         ids=["no pages declared", "below the crossover", "too short for a page",
                              "two samples a prompt"])
def test_an_episode_schedulers_cohort_over_a_model_declaring_no_pages_is_served_where_pages_share(
        max_seq_len, prompt, n, paged):
    """An episode scheduler over a policy whose model declares no pages serves its cohort over pages of 64
    where a server over them shares its turns' histories (`served_layout`'s 'shared'): a model whose
    max_seq_len holds a turn's row of at least the measured crossover's slots (`SHARED_PAGES_FROM`, row
    7420) in whole pages; a row below it (pages lost there: M-IG-11), one too short for whole pages (a row
    of 36 slots past 48's whole pages of 64) and a policy drawing two samples a prompt draw it whole.
    Either way its cohort is what the policy collects prefilling every turn whole (row 7947)."""
    from dew.objectives.rl import GRPOObjective
    from dew.objectives.rl.scheduler import RolloutScheduler

    model = attention_model().clone(max_seq_len=max_seq_len)
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    policy = TextGeneration(model, variables, n=n)
    collector_ = RolloutScheduler.episodes(
        policy, conversations, lambda episode: 1.0, objective=GRPOObjective(model, seq_len=PROMPT + RESPONSE),
        max_prompt_tokens=prompt, max_new_tokens=RESPONSE, max_turns=TURNS, sampling=SAMPLED
    ).acquisition.collector
    assert isinstance(collector_, EpisodeCollector)
    cache = collector_.cache
    assert (cache.layout.page_size if cache is not None and cache.layout is not None else None) == (
        64 if paged else None)
    if n == 1:
        whole = EpisodeCollector(policy, conversations, lambda episode: 1.0, prompt, RESPONSE, TURNS,
                                 sampling=SAMPLED)
        scheduled, drawn = collected(collector_, variables), collected(whole, variables)
        for name in ("contexts", "tokens"):
            np.testing.assert_array_equal(scheduled[name], drawn[name], err_msg=name)


def test_a_served_cohort_under_its_tasks_inherited_controls_draws_what_its_whole_cohort_draws():
    """A served cohort whose task binds controls the collector's sampling leaves at their defaults (its
    stopping, `MaxNewTokens(2)`) draws under the policy the two make (`EpisodeCollector._effective`), its
    server made with it and its turns held to it, what the cohort drawing each turn whole draws, every
    episode recording that policy; where the server was held to the collector's own and refused the
    cohort's first turn (the API02 review)."""
    from dew.sampling.decoding import MaxNewTokens

    model = attention_model()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    bound = Sampling(stopping=(MaxNewTokens(2),))
    policy = TextGeneration(model, variables, sampling=bound)
    served, whole = (EpisodeCollector(policy, conversations, lambda episode: 1.0, PROMPT, RESPONSE, TURNS,
                                      sampling=GREEDY, **changes)
                     for changes in ({"cache": PagedKV(page_size=2)}, {}))
    drawn = collected(served, variables)
    np.testing.assert_array_equal(drawn["tokens"], collected(whole, variables)["tokens"])
    assert (drawn["tokens"] >= 0).sum(axis=1).max() == 2
    episodes = served.episodes(Snapshot(variables, 0, 0, jax.random.key(23)), [Task("31")], GROUPS)
    assert {episode.sampling for episode in episodes} == {GREEDY.with_defaults_of(bound)}


def test_a_served_row_whose_context_does_not_continue_its_last_turn_is_prefilled_whole(caplog):
    """A served cohort's row whose next context does not begin with the history its last turn left (a
    context the environment rewrote) is prefilled whole, its draws the policy's whole draws, and says so: a
    warning from the collector naming the row."""
    from dew.objectives.rl.episodes import _ServedTurns

    model = attention_model()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    turns = _ServedTurns.over(TextGeneration(model, variables), collector(
        model, variables, GREEDY, cache=PagedKV(page_size=2)), GREEDY, rows=2)
    policy = TextGeneration(model, variables)

    def laid(contexts):
        tokens, fields = pad_token_rows(contexts, pad_id=GREEDY.pad, width=PROMPT)
        return ModelInputs(jnp.asarray(tokens), {name: jnp.asarray(value) for name, value in fields.items()})

    key = jax.random.key(3)
    drawn = turns(laid([[1, 2, 3], [4, 5, 6]]), RESPONSE, key=key, sampling=GREEDY)
    tokens, lengths = np.asarray(drawn.tokens), np.asarray(drawn.lengths)
    actions = [list(tokens[row, PROMPT:PROMPT + int(lengths[row])]) for row in range(2)]
    # Row 0 continues its last turn; row 1's context is rewritten.
    second = laid([[1, 2, 3, *actions[0], 7], [8, 9, 4, 5, 6]])
    with caplog.at_level(logging.WARNING, logger="dew.objectives.rl.episodes"):
        ours = turns(second, RESPONSE, key=key, sampling=GREEDY)
    theirs = policy(second, RESPONSE, key=key, sampling=GREEDY)
    np.testing.assert_array_equal(np.asarray(ours.tokens), np.asarray(theirs.tokens))
    warned = [record.args for record in caplog.records
              if record.name == "dew.objectives.rl.episodes" and record.levelno == logging.WARNING]
    assert warned == [(1,)]


def test_a_served_cohort_after_an_update_draws_what_the_updated_policy_draws():
    """A cohort served, the weights updated (a step's, drawn), and a cohort served again: the second draws
    what the updated policy draws whole, no page or state the first cohort's weights computed read again
    (each cohort's server is its own, released with its collection)."""
    model = attention_model()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    stepped = nn.unbox(model.init(jax.random.key(1), jnp.ones((1, 2), jnp.int32)))
    served = collector(model, variables, SAMPLED, cache=PagedKV(page_size=2))
    collected(served, variables)
    # The collector binds each cohort's snapshot (`EpisodeInference.bind`): the second reads the step's.
    ours = collected(served, stepped)
    theirs = collected(collector(model, stepped, SAMPLED), stepped)
    np.testing.assert_array_equal(ours["contexts"], theirs["contexts"])
    np.testing.assert_array_equal(ours["tokens"], theirs["tokens"])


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


@pytest.mark.parametrize("bound", ["another model", "other numerics", "other kernel pins",
                                   "the same arrays split for training", "the run's end"])
def test_a_cohort_whose_policy_binds_its_snapshot_otherwise_is_served_as_it_is_bound(bound):
    """A policy whose `bind` hands a cohort's snapshot to another model over a tree of the same shapes (its
    logits scaled otherwise), to the same model under other numerics or kernel pins (`InItsForm`), or at the
    run's end in place of the run's progress the collection hands it, is served as it is bound, by a server
    made for it, as a fresh collector's policy bound so draws, every action and likelihood: the server a
    cohort before was made for the policy before, which a reload of the weights alone keeps, and a reload
    refuses another kind of progress (train 1536's review, F2; train 1539's, F1: a bind changing only
    numerics or pins reused it; row 14638: one changing the progress's kind was reloaded, and refused); and
    a snapshot handed as the same arrays split for training, which a server serves where they lie, by a
    server of its own, not the one that stacked a tree of them (Sol's second review of row 14338's head)."""
    from dew.batch import freeze
    from dew.nn.precision import Numerics
    from dew.nn.progress import END

    model = attention_model()
    changed = {"another model": {"model": replace(model, logits_scaling=2.0)},
               "other numerics": {"precision": Numerics(forms="accurate")},
               "other kernel pins": {"kernels": (("layer_scan", "plain"),)},
               "the same arrays split for training": {},
               "the run's end": {"progress": END}}[bound]
    split = bound == "the same arrays split for training"
    variables = nn.unbox(jax.jit(model.init)(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    rebinding = {"on": False}

    class Rebinding(TextGeneration):
        def bind(self, variables, progress=None):
            if rebinding["on"] and split:
                variables = freeze(variables, lambda path: not any(key.startswith("layers_") for key in path))
            held = super().bind(variables, progress)
            return replace(held, **changed) if rebinding["on"] else held

    served = EpisodeCollector(Rebinding(model, variables), conversations, lambda episode: 1.0, PROMPT,
                              RESPONSE, TURNS, sampling=GREEDY, cache=PagedKV(page_size=2))
    collected(served, variables)
    held = served.served.server
    rebinding["on"] = True
    again = collected(served, variables)
    assert served.served.server is not held
    # A fresh collector's policy bound as the served one is now.
    bound_so = EpisodeCollector(Rebinding(model, variables), conversations, lambda episode: 1.0, PROMPT,
                                RESPONSE, TURNS, sampling=GREEDY, cache=PagedKV(page_size=2))
    fresh = collected(bound_so, variables)
    for name, expected in fresh.items():
        np.testing.assert_array_equal(again[name], expected, err_msg=name)


@pytest.mark.distributed
def test_a_cohort_one_process_refuses_is_refused_on_every_process_before_any_serves(tmp_path):
    """A served cohort over two processes whose first process's policy draws two continuations a prompt,
    which a served cohort refuses, and the other's one: both raise at the cohort's one agreed round, the
    first its refusal and the other its peer's, where the first refused alone and the other waited at the
    agreement for it (train 1531's review)."""
    from pathlib import Path

    from process_support import run_pool

    worker = Path(__file__).with_name("serving_worker.py")
    reports = run_pool("pooled_cohort_refusal", tmp_path / "pool", 2, script=worker, devices=1, timeout=180)
    assert [report["raised"] for report in reports] == ["TypeError", "PeerFailure"]
