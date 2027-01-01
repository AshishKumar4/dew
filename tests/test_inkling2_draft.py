"""Inkling 2's multi-token-prediction draft (the release's `mtp_config` and `mtp.safetensors`, row 12945) as
Dew's Markov block drafter (`dew.nn.block_draft`), against vLLM's draft ported to torch
(tools/inkling2_draft_reference.py), which the suite cannot run, over transformers' own Inkling 2 decoder's
taps: tools/inkling2_fixture.py --draft writes the tiny draft beside tests/fixtures/hf/inkling2-tiny's decoder
and records both there (recorded_draft.npz)."""

import contextlib
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from contract_support import normal_drawn
from flax import linen as nn
from model_support import attending, draft_taps
from reference_error import assert_as_exact, declared_seeds, indexed_recording, recording, widened
from speculative_support import assert_replay_drafts_as_a_prefill, block_draw, greedy_walk

from dew.interop import Pretrained
from dew.layout import coordinates as laid_out
from dew.nn.block_draft import ContextStore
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
# Each site and each read once.
@pytest.mark.parametrize(('site', 'dtype', 'leaf'), [('draft', 'float32', 'logits'),
                                                    ('draft_bf16', 'bfloat16', 'context')],
                         ids=['draft-float32-logits', 'draft_bf16-bfloat16-context'])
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
