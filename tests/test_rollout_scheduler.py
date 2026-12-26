"""The rollout scheduler driving a real `Trainer`: a tiny model trains
through two-turn in-process environments on Dew's own server. A sandboxed
environment that runs past its wall clock on a first attempt is an
infrastructure failure the scheduler retries, and a verifier that returns a
non-finite reward stops the run instead of being retried. One run goes
through every way a rollout leaves its group, spare samples and early
admission included, and resumes from its checkpoint."""

import dataclasses
from contextlib import contextmanager

import jax
import pytest

from dew.inference.serving import Server
from dew.inference.serving_caches import DenseKV, PagedKV, named_cache
from dew.nn.kv_cache import KVCache
from dew.objectives.rl import EnvironmentSource
from dew.sampling import Sampling

STOP = 12


def test_an_environment_source_asks_a_count_only_where_one_is_set_and_refuses_it_before_any_session():
    """An environment source (`EnvironmentSource`) over a rollout server of the protocol before a looped
    model's counts (its `submit` naming no `loop_passes`, or naming it positional-only): a default request
    draws as it always did, no count asked of the server; a counted one is refused as it is submitted, no
    session numbered and no environment opened (`rollouts.counted`, row 17569's review: the count was asked
    of the server at each turn's draw, after every session had opened and reset its environment)."""
    from concurrent.futures import Future

    from dew.inference.rollouts import Draw
    from dew.objectives.rl import Task
    from dew.objectives.rl.episodes import EpisodeStatus, Observation

    opened, asked = [], []

    def drawn(context) -> Future:
        asked.append(tuple(context))
        done = Future()
        done.set_result(Draw(tuple(context), (STOP,), (-0.1,), "stop", 0, (0.0,)))
        return done

    class Before:
        sampling = Sampling(temperature=0.0, eos_token_ids=STOP)

        def submit(self, context, max_new_tokens, *, key):
            return drawn(context)

    class Positional(Before):
        def submit(self, context, max_new_tokens, loop_passes=None, /, **options):
            return drawn(context)

    class Ended:
        def reset(self):
            return Observation((1, 2))

        def step(self, action):
            return Observation((), EpisodeStatus.COMPLETED)

    @contextmanager
    def environment(task, identity):
        opened.append(identity)
        yield Ended()

    for server in (Before(), Positional()):
        source = EnvironmentSource(server, environment, lambda task, episode: 1.0, max_prompt_tokens=8,
                                   max_new_tokens=2, max_turns=1, workers=2)
        try:
            with pytest.raises(TypeError):
                source.submit(Task("0"), 2, version=0, key=jax.random.key(0), loop_passes=2)
            assert not opened and not asked
            sessions = [future.result() for future in source.submit(Task("0"), 2, version=0,
                                                                     key=jax.random.key(0))]
            assert len(sessions) == 2 and len(opened) == 2 and asked == [(1, 2)] * 2
        finally:
            source.close()
        opened.clear()
        asked.clear()


def test_a_shared_cache_stating_a_prefix_cache_or_host_pages_serves_paged_below_the_crossover():
    """A server over `PagedKV(shared=True)` that states a requirement of pages, a prefix cache
    (`prefix_cache=True`) or pages offloaded to the host (`host_pages`), keeps its pages below the measured
    crossover (`SHARED_PAGES_FROM`), as before it, and `served_layout` names them alike: the crossover
    chooses pages over whole rows only where the server chooses, where a stated requirement was refused over
    the whole rows it fell back to (row 13278)."""
    from model_support import serving_task

    from dew.inference.serving import PagedRows
    from dew.inference.serving_caches import PAGE_SIZE, SHARED_PAGES_FROM, served_layout

    capacity = SHARED_PAGES_FROM - 2 * PAGE_SIZE
    task = serving_task(capacity=SHARED_PAGES_FROM)
    for cache in (PagedKV(shared=True, prefix_cache=True), PagedKV(shared=True, host_pages=2)):
        server = Server.from_task(task, slots=2, capacity=capacity, cache=cache)
        assert isinstance(server.rows, PagedRows), cache
        assert served_layout(task, capacity, cache) is not None, cache


def test_a_server_whose_requests_repeat_prompts_shares_their_pages():
    """A server whose caller says its requests repeat prompts (`Server.from_task`'s `PagedKV(shared=True)`),
    as a served rollout's group of samples does, pages its cache where a server over pages keeps a prefix
    cache and pages pay (`SHARED_PAGES_FROM`'s crossover, the serving benchmark's to hold), so a group's
    samples of one prompt prefill it once (row 5375); one that names no layout pages its rows itself, each
    taking its pages as its draws reach them, and keeps no prefix cache, as prompts no two of which share
    reuse none; a model whose LongRoPE rebuilds a
    crossing request, one whose loop shares a cache its later passes rewrite, which shares no prompt over
    pages, and one whose max_seq_len holds no row in whole pages keep each row's cache whole."""
    from model_support import serving_task

    from dew.inference.serving import PagedRows
    from dew.inference.serving_caches import PAGE_SIZE, SHARED_PAGES_FROM, served_layout
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.rope import LongRopeScaling

    capacity = SHARED_PAGES_FROM
    task = serving_task(capacity=capacity)
    unnamed = Server.from_task(task, slots=2, capacity=capacity)
    assert isinstance(unnamed.rows, PagedRows) and not unnamed.reuses_prefixes
    # Pages a cache names itself are kept below the crossover, as the server lays them.
    named = PagedKV(shared=True, layout=KVCache(page_size=PAGE_SIZE))
    assert served_layout(task, capacity - PAGE_SIZE, named) is not None
    named_server = Server.from_task(task, slots=2, capacity=capacity - PAGE_SIZE, cache=named)
    assert isinstance(named_server.rows, PagedRows)
    server = Server.from_task(task, slots=2, capacity=capacity, cache=PagedKV(shared=True))
    assert server.reuses_prefixes
    prompt = [1 + index % 11 for index in range(PAGE_SIZE + 6)]
    server([prompt, prompt], 2, key=0)
    # The second sample of the prompt read its first page from the first's.
    assert server.prefix_hits == PAGE_SIZE
    # Factors for each of a head's 8 widths' rotated pairs.
    scaling = LongRopeScaling(short_factor=(1.0,) * 4, long_factor=(2.0,) * 4,
                              original_max_position_embeddings=16)
    looped = task.model.clone(loop=Loop(steps=2, shared_cache=True))
    for model in (task.model.clone(rope_scaling=scaling), looped):
        whole = Server.from_task(dataclasses.replace(task, model=model), slots=2, capacity=capacity,
                                 cache=PagedKV(shared=True))
        assert not isinstance(whole.rows, PagedRows) and not whole.reuses_prefixes
    short = Server.from_task(serving_task(capacity=12), slots=2, capacity=8, cache=PagedKV(shared=True))
    assert not isinstance(short.rows, PagedRows)


def test_a_served_rollout_named_whole_keeps_each_rows_cache_whole(tmp_path):
    """A served rollout whose run names its page size 'whole' (`--rollout.served.page-size whole`,
    `ServedRollout.page_size`) serves over each row's whole cache, no prompt page shared, where one naming
    none pages wherever pages serve the policy (`Server.from_task`, row 5375); the run records the
    choice and loads with it. A pool of the pages a run names is laid, its pages of a size it names or shared,
    where unnamed ones would not pay (`PagedKV.shared`); rows held whole take none."""
    import rl_support
    from model_support import serving_task
    from serving_support import paged_rows

    from dew.config.lm import LMRunConfig

    config = rl_support.recorded_grpo_config(tmp_path, "--trainer.name", "whole", "--rollout.served.slots",
                                             "8", "--rollout.served.page-size", "whole")
    with pytest.raises(ValueError):
        named_cache("whole", 4)
    assert config.rollout is not None
    served = config.rollout.served
    assert served is not None and served.page_size == "whole"
    task = serving_task(capacity=64)
    assert not Server.from_task(task, slots=4, capacity=64,
                                cache=named_cache(served.page_size)).reuses_prefixes
    assert not Server.from_task(task, slots=4, capacity=64, cache=named_cache(None)).reuses_prefixes
    for size, held in ((None, 64), (8, 8)):
        pooled = Server.from_task(task, slots=4, capacity=64, cache=named_cache(size, 9))
        assert pooled.reuses_prefixes
        assert [(pool.count, pool.size) for pool in paged_rows(pooled).pages] == [(9, held)]
    # A model that declares pages of its own is served whole all the same.
    paged = dataclasses.replace(task, model=task.model.with_kv_cache(KVCache(page_size=8)))
    assert Server.from_task(paged, slots=4, capacity=64, cache=PagedKV(shared=True)).reuses_prefixes
    assert not Server.from_task(paged, slots=4, capacity=64, cache=DenseKV()).reuses_prefixes
    config.save(str(tmp_path / "whole"))
    assert LMRunConfig.load(str(tmp_path / "whole")).rollout == config.rollout
