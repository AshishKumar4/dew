"""Inkling 2's multi-token-prediction draft (the release's `mtp_config` and `mtp.safetensors`, row 12945) as
Dew's Markov block drafter (`dew.nn.block_draft`), against vLLM's draft ported to torch
(tools/inkling2_draft_reference.py), which the suite cannot run, over transformers' own Inkling 2 decoder's
taps: tools/inkling2_fixture.py --draft writes the tiny draft beside tests/fixtures/hf/inkling2-tiny's decoder
and records both there (recorded_draft.npz)."""

import contextlib
import dataclasses
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from contract_support import normal_drawn
from flax import linen as nn
from model_support import attending, decoder, draft_taps, initialized, moved
from reference_error import assert_as_exact, declared_seeds, indexed_recording, recording, widened
from speculative_support import (
    assert_chained_blocks_draft_as_whole_calls,
    assert_replay_drafts_as_a_prefill,
    block_draw,
    greedy_walk,
)

from dew.interop import Pretrained
from dew.layout import coordinates as laid_out
from dew.nn.block_draft import Context, ContextStore
from dew.nn.inputs import ModelInputs
from dew.nn.kernels import generation
from dew.nn.kernels.selection import KernelRefused
from dew.nn.kv_cache import KVCache
from dew.sampling import Sample, Sampling, Speculative, generate

TINY = Path(__file__).parent / 'fixtures' / 'hf' / 'inkling2-tiny'
RECORDED = TINY / 'recorded_draft.npz'
RELEASE = json.loads((TINY / 'config.json').read_text())
SHAPE = (2, 40)
"""The ids' shape the recorder drew: the context, the anchor drawn after it."""
SPLIT = 24
"""Where the cached draft's context is cut: written in two calls, the second appending to the first."""


def draw(seed):
    """A recorded seed's inputs, as the recorder drew them (tools/inkling2_fixture.py `draft_draw`): ids, each
    row's anchor and the token fed back at each drafted place, uniform over the head's rows."""
    rng = np.random.default_rng(seed)
    vocabulary, block = RELEASE['text_config']['unpadded_vocab_size'], RELEASE['mtp_config']['block_size']
    return {'input_ids': rng.integers(0, vocabulary, SHAPE).astype(np.int32),
            'anchor': rng.integers(0, vocabulary, (SHAPE[0],)).astype(np.int32),
            'forced': rng.integers(0, vocabulary, (SHAPE[0], block - 1)).astype(np.int32)}


def forcing(forced):
    """A choice of each drafted place's token: the drawn one, fed back at the next place."""
    return lambda index, logits: forced[:, index]


def drafted(model, variables, inputs, valid=None):
    """The taps over the drawn ids and the draft's logits after them, uncached, over the context's real
    tokens (`valid`, every one where None)."""
    context = draft_taps(model, variables, inputs['input_ids'])
    coordinates = None if valid is None else laid_out(valid.shape, valid=valid)
    draft = model.apply(variables, context, inputs['anchor'], decode=False, choose=forcing(inputs['forced']),
                        coordinates=coordinates, method='draft')
    return {'context': context, 'logits': draft.logits}


def clearing_routes(source, drawn):
    """`drawn`'s draws (its prompts and the walk after them first) whose tokens clear the release's expert
    selection margins at every pass of its looped layers (`selection_margins.clearing`), so a cached call and
    a whole one route each token alike."""
    import selection_margins

    captured = selection_margins.capture(source.model)

    def clears(block):
        ids = jnp.asarray(np.concatenate(block[:2], axis=1))
        least = selection_margins.margin(source.model_config, captured(source.variables, ids), "Inkling 2")
        return least > selection_margins.MARGIN

    return selection_margins.clearing(drawn, clears)


@pytest.fixture(scope='module')
@attending('reference')
def source():
    return Pretrained.load(TINY, dtype='float32')


@attending('reference')
@pytest.mark.parametrize('leaf', ['context', 'logits'])
@pytest.mark.parametrize(('site', 'dtype'), [('draft', 'float32'), ('draft_bf16', 'bfloat16')])
def test_its_taps_and_draft_are_on_par_with_the_releases(source, site, dtype, leaf):
    """The release-layout load's taps (each tapped visit's partial block, a looped layer's at its pass,
    and the final states: `context`) and its draft's logits after them, each place fed the drawn token
    before it (`logits`), in fp32 and in bf16 (the release's own dtype, where every rounding point of the
    draft's arithmetic shows: its fused adds and norms, its attention's scores and weights, its taps'
    weights, its logits' sum before their cap), on par with transformers' taps and vLLM's draft over them
    at that dtype from their float64 run's (check 1, the recording's), Dew's own float64 run the truth.
    FP32 draws clear the release's expert selection margins so this compares rounding, not branch jumps."""
    model, variables = source.model, source.variables
    narrow = source if dtype == 'float32' else Pretrained.load(TINY, dtype=dtype)
    wide, held = model.clone(dtype=jnp.float64), widened(variables)
    truth_of = jax.jit(lambda inputs: drafted(wide, held, inputs)[leaf])
    seeds = declared_seeds(RECORDED)[site]
    stored = recording(RECORDED)
    def drawn(seed):
        return draw(int(stored['draft.draw_keys'][seed])) if site == 'draft' else draw(seed)
    recorded, reference, truth = indexed_recording(
        stored, site, seeds, truth_fn=lambda inputs: {leaf: truth_of(inputs)}, inputs_of=drawn,
        leaves=(leaf,))
    run = jax.jit(lambda inputs: drafted(narrow.model, narrow.variables, inputs)[leaf])
    assert_as_exact(lambda index, inputs: {leaf: run(inputs)}, reference, recorded,
                    f'Inkling 2 draft ({dtype})', seeds=seeds, truth_fn=truth)


@attending('reference')
@pytest.mark.check1_shards(seeds=64, per_task=2)
def test_a_replayed_block_drafts_as_a_prefill_of_its_history(source):
    """A speculative block's verified stretch replayed into the cache saved before it and recorded into the
    Markov drafter's windows, its rows keeping four tokens and fewer, drafts its next block as a fresh
    prefill of each row's history does (row 13317; `speculative_support`). Its 64 seeds, `seeds_for`'s
    paired count (12-14; its 8 left the verdict inconclusive on a fleet host), take about 17 s each past
    15 s of setup on armada: CI draws them in map tasks of 2 (row 14377). Each draw's history, its prompt
    and its greedy walk, clears the release's expert selection margins at every pass of its looped layers
    (`selection_margins.clearing`), so the block's verify and the walk route each token alike: a draw
    within rounding of a routing tie took another expert in one of them and parted their tokens (row 16819:
    seed 312 of a verdict's redraws, its fifth token's second pass through layer 4, 121 in one and 103 in
    the other, swapped between instruction sets)."""
    walk = greedy_walk(source.model, source.variables)

    def drawn(seed):
        return block_draw(walk, draw(seed)['input_ids'], 20, 4, np.random.default_rng([0x1331, seed]))

    assert_replay_drafts_as_a_prefill(source.model, source.variables, clearing_routes(source, drawn),
                                      "Inkling 2's replayed block's draft", seeds=64)


@attending('reference')
@pytest.mark.check1_shards(seeds=64, per_task=2)
def test_a_chain_of_blocks_kept_in_part_drafts_each_as_its_whole_history(source):
    """Three speculative blocks after a prompt, each row keeping its own count of each block's candidates, one
    to all four: the draft before each block, from the taps, windows and places the prefill and the blocks
    before it left, is the uncached draft of the row's tokens so far, opened by the walk's own token. The
    history passes the drafter's local window, whose ring wraps under a block the row keeps in part, and no
    draft reads a tap, a place or a target's state of a candidate the row dropped."""
    block, blocks, prompt = 4, 3, 20
    assert source.model.block_draft.window < prompt
    walk = greedy_walk(source.model, source.variables)

    def drawn(seed):
        rows, generator = draw(seed)['input_ids'], np.random.default_rng([0x1332, seed])
        prompts = rows[:, :prompt]
        counts = generator.integers(1, block + 1, (blocks, len(rows)), dtype=np.int32)
        return prompts, walk(prompts, blocks * block + 1), counts, rows[:, prompt:prompt + block]

    assert_chained_blocks_draft_as_whole_calls(source.model, source.variables, clearing_routes(source, drawn),
                                               "Inkling 2's drafts along a chain of blocks", block=block,
                                               seeds=64)


@attending('reference')
def test_every_pass_opens_on_the_tap_the_prelude_left(source):
    """A tap at the first layer of a loop's pass records the partial block the pass restarts from, the
    prelude's, the same at every pass (vLLM's `Inkling2LoopModel.forward` restores it before it clones a
    tap), where the taps one layer on are each pass's own."""
    model = source.model
    first, _ = model.loop.layers
    visits = model.visits()
    opening = [visit for visit, layer in enumerate(visits) if layer == first]
    assert len(opening) == model.loop.steps > 1
    taps = (*sorted([*opening, *(visit + 1 for visit in opening)]), len(visits))
    tapped = model.clone(block_draft=dataclasses.replace(model.block_draft, taps=taps))
    context = np.asarray(draft_taps(tapped, source.variables, jnp.asarray(draw(0)['input_ids'])))
    record = dict(zip(taps, np.split(context, len(taps), axis=-1), strict=True))
    for visit in opening[1:]:
        np.testing.assert_array_equal(record[visit], record[opening[0]])
        assert not np.array_equal(record[visit + 1], record[opening[0] + 1])


def test_a_head_that_rounds_its_input_scores_each_correction_alone():
    """A packed ternary head rounds each state it reads to 8 bits before its product, so it is not linear in
    them: the Markov head's corrections are each scored by it, where a head that is its matrix alone scores
    the rows they are summed from once a block (row 19819)."""
    from dew.nn.block_draft import MarkovBlockDraft, draft as markov_draft
    from dew.nn.dense import QUANTIZATION
    from dew.nn.kernels.formats import TernaryWeights

    drafter = MarkovBlockDraft(layers=1, num_heads=2, num_kv_heads=2, head_dim=8, mlp_features=32,
                               block_size=3, taps=(0, 1), markov_rank=4, rope_theta=1e4, norm_eps=1e-6)
    model = decoder().clone(emb_features=256, max_seq_len=32, tie_embeddings=False, block_draft=drafter)
    ids, forced = np.arange(16).reshape(2, 8) % model.vocab_size, jnp.asarray([[3, 5], [7, 2]])
    drawn = moved(initialized(model, jnp.asarray(ids)), jax.random.key(1), 0.3)
    head = TernaryWeights.of(drawn['params']['lm_head']['kernel'])
    variables = {**drawn, QUANTIZATION: {'lm_head': {'kernel': head}}}
    context, anchor = draft_taps(model, variables, ids), jnp.asarray([1, 4])

    def scored(linear):
        return np.asarray(model.apply(variables, method=lambda model: markov_draft(
            model.block_drafter, context, jnp.ones(ids.shape, bool), anchor, model.anchor_embeddings,
            model.head_scores, model.final_logit_softcap, decode=False, choose=forcing(forced),
            linear=linear).logits))

    given = np.asarray(model.apply(variables, method=lambda model: model.draft(
        context, anchor, decode=False, choose=forcing(forced)).logits))
    np.testing.assert_array_equal(given, scored(linear=False))
    assert not np.array_equal(given, scored(linear=True))


def test_a_draft_reads_the_readout_its_weights_fold_once_where_a_server_holds_it(source, monkeypatch):
    """The tables a model derives of its weights for a server (`served_tables`: a linear head's scores of the
    Markov readout, `[vocab, r]` in the dtype its drafted states take, read abstractly) are what a draft
    reads where held (`MARKOV_FOLDED`), reading no readout matrix of its own: its logits are those of the
    draft that scores them itself, and tables of other weights draft otherwise, so a reload derives them
    again (a server's start and reload, below)."""
    from dew.nn.block_draft import MARKOV_FOLDED, BlockDrafter

    derive = jax.jit(source.model.served_tables())
    inputs, other = draw(0), moved(source.variables, jax.random.key(2), 0.1)
    read, matrix = [], BlockDrafter.markov_matrix

    def counted(drafter):
        read.append(drafter)
        return matrix(drafter)

    def logits(variables, derived_of):
        tables = {MARKOV_FOLDED: derive(derived_of)[MARKOV_FOLDED]}
        # Each read of the readout matrix while the draft runs over the held tables, counted (no interceptor,
        # which a linear head reads as a watched call).
        with monkeypatch.context() as patched:
            patched.setattr(BlockDrafter, 'markov_matrix', counted)
            return np.asarray(drafted(source.model, {**variables, **tables}, inputs)['logits'])

    for variables in (source.variables, other):
        np.testing.assert_array_equal(logits(variables, variables),
                                      np.asarray(drafted(source.model, variables, inputs)['logits']))
    assert not read
    assert not np.array_equal(logits(other, source.variables), logits(other, other))


def test_a_server_folds_the_drafts_readout_in_float64_as_the_reference_does():
    """The fold a server of the release's own bf16 weights holds is the float64 product of the operands the
    two products multiply, the head's rows and the readout's kernel and bias each in bf16, rounded as torch
    copies a double into a bf16 tensor (vLLM's `Inkling2MarkovHead.fold`), its bias's among them: bit for bit
    the same product made in NumPy, where the head's own bf16 product accumulates in fp32 and rounds twice.
    It has a row for each the head stores, the padding past the vocabulary it scores among them, as the
    head's own product in a cached step does."""
    from dew.nn.block_draft import MARKOV_FOLDED

    narrow = Pretrained.load(TINY, dtype='bfloat16', param_dtype='bfloat16')
    held = jax.jit(narrow.model.served_tables())(narrow.variables)[MARKOV_FOLDED]['block_drafter']
    readout = narrow.variables['params']['block_drafter']['markov_head']['hidden_out']
    bf16 = jnp.bfloat16.dtype

    def double(leaf):
        return np.asarray(leaf).astype(bf16).astype(np.float64)

    rows = double(nn.unbox(narrow.model.apply(narrow.variables, method='output_table')).decoded_matrix()).T
    assert rows.shape[0] == narrow.model.vocab_size > narrow.model.logits_width
    for name, folded in (('spread', rows @ double(readout['kernel']).T),
                         ('offset', rows @ double(readout['bias']))):
        assert held[name].dtype == bf16
        np.testing.assert_array_equal(np.asarray(held[name]), folded.astype(np.float32).astype(bf16))


def test_a_tpus_server_folds_the_drafts_readout_in_no_float64(source, monkeypatch):
    """A TPU has no float64, which XLA writes there as pairs of float32 for some operations alone: a server's
    tables derived for one sum in none, where any other's fold does, each read apart from the float64 this
    suite's own arithmetic sums a CPU's products in (`WIDE_CPU_ARITHMETIC`)."""
    from dew.nn.precision import WIDE_CPU_ARITHMETIC
    from dew.nn.programs import equations

    monkeypatch.setenv(WIDE_CPU_ARITHMETIC, '0')

    def doubles(device: str | None) -> bool:
        with contextlib.nullcontext() if device is None else generation.assumed(device):
            traced = jax.make_jaxpr(source.model.served_tables())(source.variables)
        return any(getattr(var.aval, 'dtype', None) == np.float64
                   for equation in equations(traced.jaxpr) for var in equation.outvars)

    assert doubles(None) and not doubles('v6e')


def test_a_server_of_the_draft_draws_the_greedy_walk_and_tells_what_became_of_its_blocks(source):
    """At zero temperature a server drafting from the tables it folded and packed at its start emits each
    request's greedy walk, and counts, place by place, what became of the candidates its rows were offered
    (`Server.survival`): each block's first is the target's own, kept untested; each later one a block came to
    was kept or ended it; a block takes a bonus only past all it was offered, and one its budget ends at its
    first token takes none; and the tokens the rows took are the requests' budgets."""
    from serving_support import assert_drawn_alone, served

    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.sampling.strategies import Survival

    walk, drafting = (TextGeneration(source.model, source.variables, sampling=Sampling(
        temperature=0.0, pad_token_id=0, strategy=strategy)) for strategy in (Sample(), Speculative(block=4)))
    requests = [(tuple(int(token) for token in draw(0)['input_ids'][row, :SPLIT]), budget)
                for row, budget in enumerate((9, 6))]
    server = Server.from_task(drafting, slots=2, capacity=64)
    assert_drawn_alone(served(server, requests), walk, requests)
    told = server.survival
    assert told.emitted == sum(budget for _, budget in requests)
    assert told.blocks == told.offered[0] == told.kept[0] and told.tested[0] == told.rejected[0] == 0
    np.testing.assert_array_equal(told.tested[1:], (told.kept + told.rejected)[1:])
    assert np.all(told.offered >= told.tested) and np.all(np.diff(told.kept) <= 0)
    assert told.bonus + told.rejected.sum() <= told.blocks
    assert told.emitted <= told.kept.sum() + told.blocks
    served(server, [(requests[0][0], 1)], first=len(requests))
    ended = server.survival
    assert (ended.blocks, ended.emitted, ended.bonus) == (told.blocks + 1, told.emitted + 1, told.bonus)
    assert ended.kept.sum() == told.kept.sum() + 1 and ended.rejected.sum() == told.rejected.sum()

    # Three rows' blocks and a row that drew none: one kept whole, one ended at its third place, one offered
    # nothing past its first, which its row drew on from.
    told = Survival.of(4, np.array([4, 4, 1, 0]), np.array([4, 2, 1, 0]), np.array([1, 0, 1, 0], bool), 8)
    twice = told + told
    for counts, times in ((told, 1), (twice, 2)):
        assert (counts.blocks, counts.bonus, counts.emitted) == (3 * times, 2 * times, 8 * times)
        for held, want in ((counts.offered, [3, 2, 2, 2]), (counts.tested, [0, 2, 2, 1]),
                           (counts.kept, [3, 2, 1, 1]), (counts.rejected, [0, 0, 1, 0])):
            np.testing.assert_array_equal(held, times * np.array(want))


def test_a_server_of_the_draft_folds_its_readout_at_its_start_and_again_within_its_reload(source):
    """A server of the draft holds the readout its weights fold (`MARKOV_FOLDED`, `served_tables`), derived at
    its start and again within each reload, the tables its steps hand each draft (which reads no readout
    matrix of its own where they are held, above): the first weights' at its start, the new weights' once
    reloaded, where it draws what a server started on them draws (row 20922). A server whose policy drafts
    by no block drafter (the row-wise sampler) folds none, its pool's room theirs."""
    from serving_support import served

    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.nn.block_draft import MARKOV_FOLDED

    sampling = Sampling(temperature=1.0, pad_token_id=0, strategy=Speculative(block=4))
    old = TextGeneration(source.model, source.variables, sampling=sampling)
    new = old.bind(moved(source.variables, jax.random.key(2), 0.1))
    requests = [(tuple(int(token) for token in draw(0)['input_ids'][row, :SPLIT]), 8) for row in range(2)]
    derive = jax.jit(source.model.served_tables())

    def held_as(server, variables):
        held, want = jax.tree.leaves(server.programs.tables), jax.tree.leaves(derive(variables))
        for leaf, wanted in zip(held, want, strict=True):
            np.testing.assert_array_equal(np.asarray(leaf), np.asarray(wanted))

    def tokens(server):
        return [np.asarray(ticket.result().host().tokens)
                for ticket in served(server, requests, first=len(requests))]

    rowwise = TextGeneration(source.model, source.variables,
                             sampling=Sampling(temperature=1.0, pad_token_id=0))
    assert MARKOV_FOLDED not in Server.from_task(rowwise, slots=2, capacity=64).programs.tables
    server = Server.from_task(old, slots=2, capacity=64)
    held_as(server, source.variables)
    served(server, requests)
    server.reload(new.variables)
    held_as(server, new.variables)
    for drawn, alone in zip(tokens(server), tokens(Server.from_task(new, slots=2, capacity=64)), strict=True):
        np.testing.assert_array_equal(drawn, alone)


def test_speculative_decoding_with_its_draft_emits_the_greedy_walk(source):
    """At zero temperature every rejected draft is replaced by the target's own token, so Speculative
    decoding with the draft's blocks emits the greedy walk, a left-padded row included."""
    ids = jnp.asarray(draw(0)['input_ids'])[:, :SPLIT]
    valid = jnp.ones(ids.shape, bool).at[1, :3].set(False)
    inputs = ModelInputs(jnp.where(valid, ids, 0), {'attention_mask': valid})
    walked, speculated = (generate(source.model, source.variables, inputs, 6, key=jax.random.key(0),
                                   sampling=Sampling(temperature=0, strategy=strategy))
                          for strategy in (Sample(), Speculative(block=4)))
    np.testing.assert_array_equal(np.asarray(speculated.tokens), np.asarray(walked.tokens))
    np.testing.assert_array_equal(np.asarray(speculated.lengths), 6)


def test_a_drafters_projections_packed_as_a_server_packs_them_draft_alike(source):
    """A server's layout of the release's projections (`projections.inference_projections`) packs its block
    drafter's too, as it packs the decoder's: each draft layer's query, key and value (`qkv_proj`), its
    context's keys and values (`kv_proj_ctx`) and its MLP's gate and up (`gate_up_proj`), one product each
    where three or two ran. The packed drafter's context and logits are the unpacked one's, each column the
    same product of the same row."""
    from dew.nn.projections import inference_projections, projection_groups

    model, variables = source.model, source.variables
    drafters = {group.packed for group in projection_groups(model, variables)
                if 'block_drafter' in group.path}
    assert drafters == {'qkv_proj', 'kv_proj_ctx', 'gate_up_proj'}
    inputs, layout = draw(0), inference_projections(model, variables)
    packed, plain = (drafted(model, held, inputs) for held in (layout, variables))
    for name in ('context', 'logits'):
        np.testing.assert_array_equal(np.asarray(packed[name]), np.asarray(plain[name]), err_msg=name)


@pytest.mark.parametrize('paged', [False, True], ids=['dense', 'paged'])
def test_a_local_draft_layer_caches_its_window_alone(source, paged):
    """A local draft layer's cached context holds its window's places alone (row 13541): its stores are
    `window` slots long, a ring unpaged even where the target's cache is paged (pages of 64 slots, which
    no window of 16 divides), where a global layer's hold the decoder's capacity, or the pages the target
    names; the cached draft is opened and drafts."""
    model = source.model if not paged else source.model.clone(
        kv_cache=dataclasses.replace(source.model.kv_cache or KVCache(), page_size=64))
    _, opened = model.apply(source.variables, SHAPE[0], method='init_draft_cache', mutable=['cache'])
    spec = RELEASE['mtp_config']
    for index in range(spec['num_hidden_layers']):
        held = opened['cache']['block_drafter'][f'layers_{index}']['self_attn']['held_context']
        lengths = {held[name].shape[1] for name in ('cached_key', 'cached_value')}
        if index in spec['local_layer_ids']:
            assert lengths == {spec['sliding_window_size']}, (index, lengths)
        elif not paged:
            assert lengths == {model.max_seq_len}, (index, lengths)
    if not paged:
        return
    inputs = draw(0)
    context = draft_taps(model, source.variables, inputs['input_ids'])
    _, written = model.apply({**source.variables, 'cache': opened['cache']}, context, None, method='draft',
                             mutable=['cache'])
    drafted = model.apply({**source.variables, 'cache': written['cache']}, None, inputs['anchor'],
                          method='draft', mutable=['cache'])[0]
    assert np.all(np.isfinite(np.asarray(drafted.logits)))


CONTEXT, KEPT = (4, 100), 128
"""The rows and the tokens the stored contexts below are written from, and the slots a row's store holds."""


class Beside(nn.Module):
    """A block's attention beside a draft layer's cached context (`ContextStore`), its `keys` and `values`
    `[B, S, KV, D]` written where `valid`, the block's `own` read with them."""

    layout: KVCache
    window: int | None

    @nn.compact
    def __call__(self, query, keys, values, *own, valid):
        store = ContextStore(self.layout, KEPT, *keys.shape[2:], window=self.window, name='held')
        context = store(jnp.stack([keys, values], axis=-1), valid, keys.shape[0], keys.dtype,
                        lambda mixed, places: (mixed[..., 0], mixed[..., 1]))
        return context.attended(query, *own, None).astype(query.dtype)


def _one_softmax(query, keys, values, own_keys, own_values, *, seen, rounded: bool):
    """A block's queries over the context's keys `seen` `[B, M]` marks and every one of its own, one softmax
    over both in at least fp32, its weights `rounded` to the queries' dtype as jax.nn rounds them."""
    wide = functools.partial(jnp.asarray, dtype=jnp.promote_types(query.dtype, jnp.float32))
    held, read = (jnp.repeat(jnp.concatenate([wide(each) for each in pair], axis=1), 2, axis=2)
                  for pair in ((keys, own_keys), (values, own_values)))
    logits = jnp.einsum('bthd,bshd->bhts', wide(query), held) / np.sqrt(query.shape[-1])
    sees = np.concatenate([seen, np.ones(own_keys.shape[:2], bool)], axis=1)[:, None, None]
    weights = jax.nn.softmax(jnp.where(sees, logits, -jnp.inf), axis=-1)
    weights = weights.astype(query.dtype) if rounded else weights
    return jnp.einsum('bhts,bshd->bthd', weights, read).astype(query.dtype)


@pytest.mark.parametrize('arm', ['gathered', 'launched', 'joined'])
@pytest.mark.parametrize('window', [None, 16], ids=['global', 'local'])
@pytest.mark.parametrize('page_size', [None, 16], ids=['dense', 'paged'])
def test_a_block_and_its_stored_context_are_one_softmax(page_size, window, arm):
    """A block's bf16 queries over a cached context and the block's own keys, computed as one softmax over
    both, on par with the formula in fp32 from float64 (check 1), whatever each row holds: no context, a few
    tokens, more than a ring of 16, and as many as were written. Where Rime's decode takes the list, its
    launch reads the store's own buffers, a paged context's pool among them, and goes on from the block's
    softmax; where the run names jax.nn's attention, that reads the context and the block joined, its
    weights rounded to the values' dtype as jax.nn rounds them."""
    from test_contracts_attention import _composites

    counts = np.array([0, 3, 40, CONTEXT[1]])
    valid = np.arange(CONTEXT[1])[None] < counts[:, None]
    seen = valid if window is None else valid & (np.arange(CONTEXT[1])[None] >= counts[:, None] - window)
    width, block = 64, 8
    draw = normal_drawn(0x3C7E, (CONTEXT[0], block, 4, width), *((*CONTEXT, 2, width),) * 2,
                        *((CONTEXT[0], block, 2, width),) * 2, dtype=jnp.bfloat16)
    beside = Beside(KVCache(page_size=page_size), window)
    step = functools.partial(beside.apply, valid=valid, mutable=['cache'])
    within = {'gathered': contextlib.nullcontext, 'launched': functools.partial(generation.assumed, 'sm103'),
              'joined': functools.partial(generation.chosen, attention='xla')}[arm]

    def attended(*operands):
        cache = beside.init(jax.random.key(0), *operands, valid=valid)['cache']
        with within():
            return step({'cache': cache}, *operands)[0]

    formula = functools.partial(_one_softmax, seen=seen, rounded=arm == 'joined')
    assert_as_exact(attended, formula, draw, f'a block beside its context, {page_size}, {window}, {arm}',
                    seeds=16)
    cache = nn.unbox(beside.init(jax.random.key(0), *draw(0), valid=valid))['cache']
    with within():
        launches = _composites(jax.make_jaxpr(step)({'cache': cache}, *draw(0)), include_decode=True)
    assert bool(launches) == (arm == 'launched')
    if launches:
        reads = [launch for launch in launches if launch['name'] != 'rime.attention_decode_merge']
        for name in ('cached_key', 'cached_value'):
            assert all(cache['held'][name].shape in {given.shape for given in launch['inputs']}
                       for launch in reads), launches
        assert any(launch.get('initial') == 'carried_values' for launch in launches), launches


@pytest.mark.parametrize('holes', [True, False])
def test_a_named_kernel_reads_a_given_context_and_the_block_as_one_softmax(holes):
    """A block's bf16 queries over an uncached context and the block's own keys, where the run names jax.nn's
    attention, on par with jax.nn's own call over the two as they lie, from the one softmax over both in
    float64 (check 1): under the mask they mean, where a row sees every other key of the context, its last
    few, a run cut short with gaps, or none; and, where nothing marks the keys, under no mask, as the read
    itself then states none."""
    slots = np.arange(40)
    seen = np.stack([slots % 2 == 0, slots >= 31, (slots % 7 > 0) & (slots < 30), slots < 0])
    draw = normal_drawn(0x3C80, (4, 8, 4, 64), *((4, 40, 2, 64),) * 2, *((4, 8, 2, 64),) * 2,
                        dtype=jnp.bfloat16)

    def attended(query, keys, values, *own):
        context = Context(keys, values, jnp.asarray(seen) if holes else None, jnp.zeros(4, jnp.int32))
        with generation.chosen(attention='xla'):
            return context.attended(query, *own, None).astype(query.dtype)

    marked = seen if holes else np.ones_like(seen)

    def jaxs(query, keys, values, own_keys, own_values):
        held, read = (jnp.repeat(jnp.concatenate(pair, axis=1), 2, axis=2)
                      for pair in ((keys, own_keys), (values, own_values)))
        sees = np.concatenate([marked, np.ones(own_keys.shape[:2], bool)], axis=1)[:, None, None]
        return jax.nn.dot_product_attention(query, held, read, mask=jnp.asarray(sees) if holes else None)

    assert_as_exact(attended, jaxs, draw, f'a block beside a given context, holes {holes}', seeds=16,
                    truth_fn=functools.partial(_one_softmax, seen=marked, rounded=False))


@pytest.mark.parametrize('target, named, dtype, preferred, kernel', [
    ('sm103', None, 'bfloat16', 'rime', 'rime'), ('sm103', None, 'float32', 'rime', 'reference'),
    ('sm103', 'xla', 'bfloat16', 'xla', 'xla'), (None, None, 'float32', 'reference', 'reference'),
    (None, 'xla', 'float32', 'xla', 'reference'), (None, 'rime', 'float32', 'rime', 'rime')])
def test_a_block_reads_its_context_by_the_attention_kernel_the_run_names(target, named, dtype, preferred,
                                                                         kernel):
    """The kernel a run names for its attention reads a block's cached context too, and the read says which
    ran and why another did: Rime's launch where a GPU takes the list, else the block's own read; a named one
    over the context and the block joined, by the attention's own rules, which hand jax.nn's long fp32 sums
    on a CPU to the reference and refuse a kernel the target has not. A row's real keys are one run, which a
    named kernel is told by how many they are: no mask over them is formed, which cuDNN would read as a dense
    bias of every query's every key (row 21330). On a GPU a block's few queries over a length are a decode
    step's, whose selector answers for a named kernel."""
    from reference_error import equations

    valid = np.arange(CONTEXT[1])[None] < np.array([0, 3, 40, CONTEXT[1]])[:, None]
    operands = normal_drawn(0x3C7F, (CONTEXT[0], 8, 4, 64), *((*CONTEXT, 2, 64),) * 2,
                            *((CONTEXT[0], 8, 2, 64),) * 2, dtype=jnp.dtype(dtype))(0)
    beside = Beside(KVCache(page_size=16), None)
    cache = nn.unbox(beside.init(jax.random.key(0), *operands, valid=valid))['cache']

    def read(name):
        named_here = {} if name is None else {'attention': name}
        with contextlib.nullcontext() if target is None else generation.assumed(target), (
                generation.chosen(**named_here)), generation.routes() as routes:
            program = jax.make_jaxpr(functools.partial(beside.apply, valid=valid, mutable=['cache']))(
                {'cache': cache}, *operands)
        attention, decode = ([each for each in routes if each.choice == choice] for choice in (
            generation.Choice.ATTENTION, generation.Choice.DECODE))
        return attention or decode, program

    [route], _ = read(named)
    assert (route.preferred, route.kernel) == (preferred, kernel)
    assert route.forced == (named if route.choice == generation.Choice.ATTENTION else None)
    assert (route.refusal is not None) == (kernel != preferred)
    if target is None:
        with pytest.raises(KernelRefused):
            read('cudnn')
        formed = [made.aval for each in equations(
            read('rime')[1], prune=lambda each: each.primitive.name == 'composite') for made in each.outvars]
        masks = [each for each in formed if each.dtype == bool and each.shape[-1:] == (KEPT + 8,)]
        assert not masks, masks


@attending('reference')
def test_the_markov_heads_packed_projection_writes_its_live_kernels(source):
    """The Markov head's `rnn_proj` an export writes packs its step's and its context's live kernels back
    (`Packed`, row 13538): one weight of each changed, the written tensor is the release's with exactly those
    two entries changed, at the step's columns (the first 2r) and the context's (after them), its bias the
    context's."""
    from safetensors.numpy import load_file

    # The loader's own layouts of the packed tensors, which an export writes.
    layouts = {layout.name: layout for layout in source.weight_layouts}
    head = source.variables['params']['block_drafter']['markov_head']
    rank = RELEASE['mtp_config']['markov_rank']
    step = {'kernel': head['rnn_step']['kernel'].at[1, 2].add(1.0)}
    context = {**head['rnn_context'], 'kernel': head['rnn_context']['kernel'].at[3, 4].add(1.0)}
    drafter = {**source.variables['params']['block_drafter'],
               'markov_head': {**head, 'rnn_step': step, 'rnn_context': context}}
    changed = {**source.variables, 'params': {**source.variables['params'], 'block_drafter': drafter}}
    given = load_file(TINY / 'mtp.safetensors')
    expected = np.asarray(given['markov_head.rnn_proj.weight'], np.float32).copy()
    expected[2, 1] += 1.0
    expected[4, 2 * rank + 3] += 1.0
    weight, bias = (layouts[f'mtp.markov_head.rnn_proj.{leaf}'] for leaf in ('weight', 'bias'))
    np.testing.assert_array_equal(np.asarray(weight.export(changed), np.float32), expected)
    np.testing.assert_array_equal(np.asarray(bias.export(changed), np.float32),
                                  np.asarray(given['markov_head.rnn_proj.bias'], np.float32))


def test_a_release_writes_each_sidecars_tensors_to_its_own_file(tmp_path):
    """A release whose family keeps more of its tensors beside its weights (`Placed.sidecars`, Inkling 2's
    `mtp.safetensors`) writes each sidecar's tensors to its own file under their own names, the prefix
    off, none of them in the root's shards, as a load reads them back (`sources.with_sidecars`) (row
    13538); the rest in the shards as before."""
    from safetensors.numpy import load_file

    from dew.interop.releases import Placed, ReleasePlan

    trunk, head = np.arange(6, dtype=np.float32).reshape(2, 3), np.arange(4, dtype=np.float32)
    tensors = {'model.weight': trunk, 'mtp.fuse_weight': head}
    plan = ReleasePlan(Placed({'': ({'model_type': 'tiny'}, tensors)}, sidecars={'mtp.safetensors': 'mtp.'}))
    plan.write(tmp_path)
    side = load_file(tmp_path / 'mtp.safetensors')
    assert list(side) == ['fuse_weight']
    np.testing.assert_array_equal(side['fuse_weight'], head)
    shards = {name: tensor for path in tmp_path.glob('model*.safetensors') for name, tensor in
              load_file(path).items()}
    assert list(shards) == ['model.weight']
    np.testing.assert_array_equal(shards['model.weight'], trunk)


def test_a_release_is_one_generation_whatever_file_its_save_fails_at(tmp_path):
    """A release's save builds the whole release apart and puts it in place at once (row 13730): one
    that fails at its sidecar, as one that fails at its trunk, leaves the earlier release whole, byte for
    byte, and nothing of its own beside it; one into a directory not yet made, or emptied, is put in
    place whole; and a directory holding an entry no export writes, at its top or deeper (a file in a
    folder the export writes, weights in a folder it writes none of or of a stem it writes none of there, a
    link to a folder, an empty folder), or that is a file or a link itself, is refused, the release beside
    it as it was; an earlier export's release record, which a release stating none drops, is not."""
    from dew.interop.release_record import RELEASE_FILE
    from dew.interop.releases import Placed, ReleasePlan
    from dew.interop.safetensors_io import LazyTensors, tensor_specs

    def plan(tensors):
        return ReleasePlan(Placed({'': ({'model_type': 'tiny'}, tensors)},
                                  sidecars={'mtp.safetensors': 'mtp.'}))

    def snapshot(directory):
        return {path.name: path.read_bytes() for path in directory.iterdir()}

    trunk, head = np.arange(6, dtype=np.float32).reshape(2, 3), np.arange(4, dtype=np.float32)
    release = tmp_path / 'release'
    plan({'model.weight': trunk, 'mtp.fuse_weight': head}).write(release)
    before, around = snapshot(release), sorted(path.name for path in tmp_path.iterdir())
    changed = {'model.weight': trunk + 1, 'mtp.fuse_weight': head + 1}
    for failing in changed:
        def read(name, failing=failing):
            if name == failing:
                raise OSError(f"{failing}'s storage went away")
            return changed[name]

        with pytest.raises(OSError):
            plan(LazyTensors(tensor_specs(changed), read)).write(release)
        assert snapshot(release) == before, failing
        assert sorted(path.name for path in tmp_path.iterdir()) == around, failing
    fresh = tmp_path / 'fresh' / 'release'
    plan(changed).write(fresh)
    plan(changed).write(release)
    assert snapshot(fresh) == snapshot(release) != before
    (release / 'notes.txt').write_text('mine')
    after = snapshot(release)
    with pytest.raises(FileExistsError):
        plan({'model.weight': trunk, 'mtp.fuse_weight': head}).write(release)
    assert snapshot(release) == after
    # Deeper entries of its own: a file in a folder the next export writes too, weights in a folder it
    # writes none of, and a link to a folder, none followed: each refused, kept.
    vocabulary = tmp_path / 'vocab.txt'
    vocabulary.write_text('a b')
    parted = ReleasePlan(Placed({'': ({'model_type': 'tiny'}, {'model.weight': trunk}),
                                 'transformer': ({'model_type': 'tiny'}, {'model.weight': trunk})},
                                files={'transformer/tokenizer/vocab.txt': vocabulary}))
    for entry in ('transformer/notes.txt', 'backup/model.safetensors', 'linked',
                  'transformer/tokenizer/model.safetensors',
                  'transformer/diffusion_pytorch_model.safetensors'):
        target = tmp_path / entry.replace('/', '-')
        target.mkdir()
        parted.write(target)
        if entry == 'linked':
            (target / entry).symlink_to(tmp_path / 'fresh', target_is_directory=True)
        else:
            (target / entry).parent.mkdir(exist_ok=True)
            (target / entry).write_text('mine')
        with pytest.raises(FileExistsError):
            parted.write(target)
        assert (target / entry).exists(), entry
    # An empty folder no export writes is an entry of its own, refused, kept (train 1383's review: one was
    # dropped unlisted); the release record an earlier export wrote is the writer's own, dropped by a
    # release that states none (`Release.write`).
    target = tmp_path / 'with-backup'
    parted.write(target)
    (target / 'backup').mkdir()
    with pytest.raises(FileExistsError):
        parted.write(target)
    assert (target / 'backup').is_dir()
    (target / 'backup').rmdir()
    (target / RELEASE_FILE).write_text('{"step": 3}')
    parted.write(target)
    assert not (target / RELEASE_FILE).exists()
    # A destination that is a file of its own, or a link to a release: refused, kept as it was.
    (tmp_path / 'a-file').write_text('mine')
    (tmp_path / 'a-link').symlink_to(fresh, target_is_directory=True)
    for name in ('a-file', 'a-link'):
        with pytest.raises(FileExistsError):
            parted.write(tmp_path / name)
    assert (tmp_path / 'a-file').read_text() == 'mine' and (tmp_path / 'a-link').resolve() == fresh


def test_a_block_drafter_of_no_loop_drafts_its_blocks_and_records_no_visits():
    """A decoder whose block drafter reads no loop's visits (DSpark's: it states `drafts_blocks` alone) is a
    block drafter (`BlockDrafting`), whose decode drafts its blocks, and no visit drafter (`VisitDrafting`),
    whose count of passes a decode reads apart (row 17708: required beside it, the count refused every such
    drafter)."""
    from dew.nn.protocols import BlockDrafting, VisitDrafting

    class Drafting:
        drafts_blocks = True

    assert isinstance(Drafting(), BlockDrafting) and not isinstance(Drafting(), VisitDrafting)
