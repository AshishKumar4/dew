"""Beam search against transformers' own and against searches written apart
from the device loop.

transformers' `_beam_search` (tools/beam_worker.py, 5.16.1) on the
llama-tiny and qwen3-tiny checkpoints over drawn prompts: three prompts,
width three, three returned beams, six new tokens, an EOS that ends some
beams inside the budget, under four settings of the length penalty and
early stopping. Each draw's every ranking is decided by the selection margin
in Dew's float64 search (its `Beam.boundaries`, `selection_margins.top_margin`),
so a rounding cannot choose its beams.

One more oracle: over a two-token budget with the width set to the vocabulary the
search is exhaustive, so the returned hypothesis has to be the best-scoring
sequence out of every one that exists, under whatever length normalization is
asked for.
"""

import functools
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import allocated_cache, attending, initialized_decoder
from recorded_runs import assert_arms_as_recorded

from dew.interop import Pretrained
from dew.nn.kernels import generation
from dew.nn.kv_cache import POOLED, KVCache, gather_cache_rows, leaf_name, regrouped_layout
from dew.sampling import Beam, Sampling, generate


@pytest.fixture(scope="module")
def model():
    return initialized_decoder(length=3)


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf"


BEAM_SEEDS = {"llama-tiny": 32, "qwen3-tiny": 32}
"""Each checkpoint's declared seeds, sized by `seeds_for` paired over margin-cleared draws (`beam_draw`)."""
PROMPTS, LENGTH, NEW_TOKENS, WIDTH = 3, 6, 6, 3
SETTINGS = ((1.0, False), (0.0, True), (2.0, "never"), (-1.0, False))
"""(length_penalty, early_stopping) pairs, tools/beam_reference.py's: the three early-stopping rules, and a
penalty that rewards, ignores and punishes length."""


def _searched(pretrained, ids, eos: int, pad: int, penalty, early, *, boundaries: bool = False):
    search = Beam(width=WIDTH, length_penalty=penalty, early_stopping=early, boundaries=boundaries)
    return generate(pretrained.model, pretrained.variables, jnp.asarray(ids, jnp.int32), NEW_TOKENS,
                    key=jax.random.key(0),
                    sampling=Sampling(eos_token_ids=eos, pad_token_id=pad, strategy=search), n=WIDTH)


def _scored(found, penalty) -> np.ndarray:
    """Each returned beam's score: its summed log probability over its generated length raised to the
    penalty, as transformers' `sequences_scores`."""
    lengths = np.asarray(found.lengths)
    valid = np.arange(NEW_TOKENS)[None] < lengths[:, None]
    summed = np.sum(np.where(valid, np.asarray(found.raw_log_probs, np.float64), 0.0), -1)
    return (summed / lengths ** penalty).astype(np.float32)


def _special(name: str) -> tuple[int, int]:
    with np.load(FIXTURES / name / "beam.npz") as stored:
        return int(stored["eos"]), int(stored["pad"])


def beam_draw(name: str):
    """`draw(seed)` of checkpoint `name`: PROMPTS unpadded prompts of LENGTH tokens over its vocabulary but
    its EOS and pad, redrawn until Dew's float64 search decides every ranking of every setting by the
    selection margin (`Beam.boundaries`, `selection_margins.top_margin` over each ranking's last score kept
    and first passed over, at least `MARGIN`), so float32 searches return its beams."""
    from selection_margins import MARGIN, clearing, top_margin

    vocabulary = json.loads((FIXTURES / name / "config.json").read_text())["vocab_size"]
    eos, pad = _special(name)
    tokens = np.asarray([token for token in range(vocabulary) if token not in (eos, pad)])
    with jax.enable_x64(new_val=True):
        truth = Pretrained.load(str(FIXTURES / name), dtype="float64")

    def clears(drawn: dict) -> bool:
        # In float64 in any process: a recorder's draws run where JAX's float64 is off.
        with jax.enable_x64(new_val=True):
            for penalty, early in SETTINGS:
                found = _searched(truth, drawn["ids"], eos, pad, penalty, early, boundaries=True)
                margins = top_margin(np.asarray(found.boundaries), 1)
                if np.any(margins[np.isfinite(margins)] <= MARGIN):
                    return False
        return True

    def draw(seed: int) -> dict:
        rows = np.random.default_rng([53, seed]).choice(tokens, (PROMPTS, LENGTH))
        return {"ids": rows.astype(np.int32)}

    return lambda seed: clearing(draw, clears)(seed)


def beam_scores(name: str):
    """`dew(dtype, inputs)` of checkpoint `name`: its float32 search's returned beams under each setting,
    their scores (`case_<i>`), their generated tokens up to each one's returned length, padded past it
    (`tokens_<i>`), and their EOS flags (`ended_<i>`)."""
    pretrained = Pretrained.load(str(FIXTURES / name), dtype="float32")
    eos, pad = _special(name)

    def dew(_, inputs) -> dict:
        found = {}
        for index, (penalty, early) in enumerate(SETTINGS):
            beams = _searched(pretrained, inputs["ids"], eos, pad, penalty, early)
            generated = np.asarray(beams.tokens)[:, LENGTH:]
            kept = np.arange(NEW_TOKENS)[None] < np.asarray(beams.lengths)[:, None]
            found |= {f"case_{index}": _scored(beams, penalty),
                      f"tokens_{index}": np.where(kept, generated, pad).astype(np.int32),
                      f"ended_{index}": np.asarray(beams.terminated)}
        return found

    return dew


def pipeline_arms(name: str):
    """tools/venv_reference.py's `beam-<name>` site: its recording, draw, Dew run and leaves."""
    return (FIXTURES / name / "beam_recording.npz", beam_draw(name), beam_scores(name),
            tuple(f"{leaf}_{index}" for index in range(len(SETTINGS))
                  for leaf in ("case", "tokens", "ended")))


@attending("reference")
@pytest.mark.parametrize("name", ["llama-tiny", "qwen3-tiny"])
def test_beams_are_transformers_beam_search(name):
    """Over drawn prompts whose every ranking the float64 search decides by the selection margin, Dew's
    float32 search returns transformers' beams, each one's tokens up to its returned length and its EOS flag
    exactly (exact leaves, check 1's exact-reference rule), and each beam's score (its summed log
    probability over its generated length raised to the penalty) on par with transformers' (check 1, the
    truth transformers' float64 search): under each of four settings of the penalty and early stopping,
    beams ending on EOS and beams running to the budget alike."""
    assert_arms_as_recorded(pipeline_arms(name), f"beam-{name}", BEAM_SEEDS[name], f"{name} beam scores",
                            host=True)


# Each page size and grouping once, each store at two of them.
@pytest.mark.parametrize("page_size, groups, store", [(2, 1, "resident"), (4, 1, "offloaded bank"),
                                                      (2, 2, "offloaded bank"), (4, 2, "resident")],
                         ids=["2-1-resident", "4-1-offloaded bank", "2-2-offloaded bank", "4-2-resident"])
def test_a_search_over_a_paged_model_draws_what_it_draws_over_the_dense_one(
        model, page_size, groups, store):
    """A beam search over a model that declares a paged pool (`KVCache(page_size=...)`) keeps
    its pages (`regrouped_layout`), each regrouped row sharing its parent's written pages: two prompts of
    five tokens, whose whole pages every beam of the prompt reads and whose part page the first child
    keeps and its siblings copy, decoded six tokens across their pages' ends, draw the dense search's
    tokens, lengths and scores bit for bit (row 8034), as they do over a pool split between two groups of
    rows, a prompt's beams in each (row 5315), the paged decode reading its gathered rows through
    the layer's attention (`paged_decode='gathered'`), the dense cache's arithmetic (a paged kernel's own
    is held to it by its cells); and the pool holds fewer slots than the dense cache's rows, by the
    prompts' whole pages its beams share. So does one over scanned layers whose pool lies in host memory
    (`KVCache.offloaded`), each layer's regrouped pages copied a page at a time out of its bank (row
    8509)."""
    # Rows long enough that a beam's own pages leave the prompt's shared ones to save.
    banked = store == "offloaded bank"
    decoder = model[0].clone(max_seq_len=24)
    params = nn.unbox(decoder.init(jax.random.key(0), jnp.ones((1, 3), jnp.int32)))
    prompts = jnp.asarray([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]], jnp.int32)
    layout = KVCache(page_size=page_size, groups=groups, offloaded=banked)
    # The paged decode reads its gathered rows through the layer's attention, the dense cache's arithmetic,
    # so its scores are the dense search's bit for bit wherever it runs.
    # The offloaded bank's layers scanned, the dense store's a layer at a time.
    with generation.chosen(paged_decode="gathered", layer_scan="scanned" if banked else "plain"):
        found = {name: generate(held, params, prompts, 6, key=jax.random.key(0),
                                sampling=Sampling(pad_token_id=0, strategy=Beam(width=3)), n=2)
                 for name, held in (("dense", decoder), ("paged", decoder.with_kv_cache(layout)))}
    for field in ("tokens", "lengths", "raw_log_probs"):
        np.testing.assert_array_equal(np.asarray(getattr(found["paged"], field)),
                                      np.asarray(getattr(found["dense"], field)), err_msg=field)
    pool = regrouped_layout(layout, 2, 3, 5, 6, decoder.max_seq_len)
    assert pool.pages is not None and pool.pages * page_size < 2 * 3 * decoder.max_seq_len
    assert pool.groups == groups
    # A loop scanning past its budget (`trips`) advances every row on, its pool sized for the scan.
    with generation.chosen(paged_decode="gathered"):
        tripped = {name: generate(held, params, prompts, 2, key=jax.random.key(0), trips=6,
                                  sampling=Sampling(pad_token_id=0, strategy=Beam(width=3)), n=2)
                   for name, held in (("dense", decoder), ("paged", decoder.with_kv_cache(layout)))}
    np.testing.assert_array_equal(np.asarray(tripped["paged"].tokens), np.asarray(tripped["dense"].tokens))


@pytest.mark.mesh(devices=2)
def test_a_split_pools_rows_regroup_on_the_device_that_holds_their_pages(model):
    """Rows over a pool split between two devices' groups are regrouped (`gather_cache_rows`) as they are on
    one device, each device copying the pages of its own rows: nothing as large as a page goes between the
    two."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from sharded import collectives

    decoder = model[0].clone(max_seq_len=24).with_kv_cache(KVCache(page_size=4, groups=2))
    params = nn.unbox(model[0].init(jax.random.key(0), jnp.ones((1, 3), jnp.int32)))
    tokens = jax.random.randint(jax.random.key(1), (8, 5), 1, decoder.vocab_size)
    cache = decoder.apply({**params, "cache": allocated_cache(decoder, params, 8)}, tokens, decode=True,
                          mutable=["cache"])[1]["cache"]
    rows, mesh = jnp.asarray([1, 1, 0, 3, 5, 4, 4, 4]), Mesh(np.array(jax.devices()[:2]), ("data",))
    # A pool's pages lie by group, every other leaf by row.
    by_page, by_row = (NamedSharding(mesh, PartitionSpec(*axes)) for axes in ((None, "data"), ("data",)))
    lies = jax.tree_util.tree_map_with_path(
        lambda path, _: by_page if leaf_name(path) in POOLED else by_row, cache)
    step = functools.partial(gather_cache_rows, groups=2)
    compiled = jax.jit(step, in_shardings=(lies, by_row), out_shardings=lies).lower(cache, rows).compile()
    regrouped = compiled(jax.device_put(cache, lies), jax.device_put(rows, by_row))
    jax.tree.map(np.testing.assert_array_equal, regrouped, jax.jit(step)(cache, rows))
    page = min(leaf[:, 0].size for path, leaf in jax.tree_util.tree_leaves_with_path(cache)
               if leaf_name(path) in {"cached_key", "cached_value"})
    # The rows' own numbers may go between them.
    assert page > rows.size
    moved = [shapes for _, shapes in collectives(compiled)
             if any(math.prod(shape) >= page for shape in shapes)]
    assert not moved, moved


ENDS, FIRST, SECOND, LATER = (1, 2, 3), 4, 5, 6
"""The ids three criteria end a beam on, a step's two ordinary continuations after them, and the one token
each later step draws surely."""


def _ending_first(state, log_probs):
    """Log probabilities (as the search reads a transform's, `_beam_candidates`) ranking `ENDS` first and
    `FIRST`, `SECOND` after them at a beam's first step, `LATER` alone after: the longer beams outscore an
    end."""
    held = jnp.full(log_probs.shape, -1e9, log_probs.dtype)
    opening = held.at[:, list(ENDS)].set(5.0).at[:, FIRST].set(4.9).at[:, SECOND].set(4.8)
    forced = jnp.where((state.step == 0)[:, None], opening, held.at[:, LATER].set(100.0))
    return jax.nn.log_softmax(forced, axis=-1)


def _ends_on_what_it_holds(state, tokens):
    """A caller's own criterion ending a row on `ENDS`, which states no ids a search can count."""
    return jnp.isin(tokens, jnp.asarray(ENDS))


@pytest.mark.parametrize("ends", ["eos ids", "a criterion of its own", "a criterion of its own under x64"])
def test_a_beam_search_carries_its_width_of_live_continuations_past_what_ends_a_beam(model, ends):
    """A beam search carries on its `width` best continuations no criterion ends: under three EOS ids that
    outrank a step's two ordinary continuations, by the ids counted (`max(2, 1 + stops) * width`,
    `decoding.Finished.ending_ids`), or under a caller's criterion ending the same three, which states no
    count, by the rest of its ranking read until two live ones are found (`_live_beyond`); its second beam
    the second token's either way, where a search counting one stop, or none, kept four, three of them
    ended, and carried the first alone (the Pass-1 audit's beam expansion, then its custom stops); its
    counts held in int32 under x64, where a count of 64 bits parted from its loop's carry."""
    decoder, params = model
    held = ({"eos_token_ids": ENDS} if ends == "eos ids" else {"stopping": (_ends_on_what_it_holds,)})
    with jax.enable_x64(new_val=ends.endswith("x64")):
        found = generate(decoder, params, jnp.asarray([[7, 8, 9]], jnp.int32), 4, key=jax.random.key(0),
                         sampling=Sampling(pad_token_id=0, logits=(_ending_first,),
                                           strategy=Beam(width=2, early_stopping="never"), **held), n=2)
    assert [int(token) for token in np.asarray(found.tokens)[:, 3]] == [FIRST, SECOND]


def test_a_saved_runs_beam_search_stating_its_retired_stop_count_loads():
    """A saved run's task settings whose beam search states the stop count it lost since (`stop_ids`, which
    its request's EOS ids state now) read as a saved record is (`saved_settings`), as the run's config is,
    where a task's load refused the field."""
    from dew.inference.tasks import TextSettings, saved_settings
    from dew.registry import to_record

    settings = TextSettings(seq_len=8, max_new_tokens=4, tokenizer=None, processor=None,
                            sampling=Sampling(eos_token_ids=(1, 2), pad_token_id=0, strategy=Beam(width=2)))
    record = to_record(settings, TextSettings)

    def with_stop_count(value):
        if isinstance(value, dict):
            if str(value.get("class", "")).endswith("Beam"):
                return {**value, "fields": {**value["fields"], "stop_ids": 2}}
            return {key: with_stop_count(held) for key, held in value.items()}
        return value

    saved = with_stop_count(record)
    assert saved != record
    assert to_record(saved_settings(saved, TextSettings), TextSettings) == record
