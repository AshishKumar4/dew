"""Dory, NVIDIA's looped nGPT, against vLLM's (vllm-project/vllm#60149 at 55076950):
tools/dory_reference.py transcribes its forward and writes tests/fixtures/hf/dory-tiny, the CPU
tests' reference, and tests/fixtures/hf/dory-1.0-4b holds the released config and what vLLM's
own engine computes of the release on a GPU (tools/dory_vllm_reference.py)."""

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import ahead_on_the_host, float64_held
from float64_terms import float64_forward
from interop_support import assert_reloads, assert_same_stored_tensors, token_draw
from model_support import as_stepped, attending
from reference_error import (
    as_given,
    assert_as_exact,
    assert_computes_the_oracle,
    assert_rounds_where_the_reference_does,
    chain_roundings,
    indexed_recording,
    widened,
)
from residual_orders import model_axes
from tool_support import load as load_tool

from dew.inference import TextGeneration
from dew.inference.serving import Server
from dew.inference.serving_caches import PagedKV
from dew.interop import Pretrained, PretrainedDecoder
from dew.interop.sources import load_shards
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.inputs import ModelInputs
from dew.nn.kernels import generation
from dew.sampling import Sampling

FIXTURES = Path(__file__).parent / 'fixtures' / 'hf'
TINY = FIXTURES / 'dory-tiny'
REFERENCE = np.load(TINY / 'reference.npz')
TOOL = load_tool('dory_reference')


def load(**fields):
    """The tiny Dory loaded (float32, unless `fields` state otherwise), in a prepare on the host
    (`ahead_on_the_host`), its weights committed to no device."""
    with ahead_on_the_host():
        return Pretrained.load(TINY, **{'dtype': 'float32', **fields})


def with_cache(model: CausalTransformer, mode: str) -> CausalTransformer:
    """`model` caching its looped layers as `recurrent_kv_cache_mode` `mode` says."""
    assert model.loop is not None
    return model.clone(loop=dataclasses.replace(model.loop, shared_cache=mode == 'last_loop'))


def changed(directory: Path, change: dict) -> Path:
    """The tiny Dory under `directory` with `change` over its config, its other files linked."""
    directory.mkdir()
    for source in TINY.iterdir():
        (directory / source.name).symlink_to(source)
    (directory / 'config.json').unlink()
    stated = json.loads((TINY / 'config.json').read_text())
    (directory / 'config.json').write_text(json.dumps({**stated, **change}))
    return directory


LOGITS_SEEDS = 8
"""The seeds each check 1 of Dory's logits against the transcription's declares: each site sized paired
(`seeds_for`) resolves at its fewest."""


def tensors_of(loaded: Pretrained) -> dict[str, np.ndarray]:
    """`loaded`'s weights under the checkpoint's names, as the transcription reads them (exported on the
    host in a prepare, `ahead_on_the_host`)."""
    with ahead_on_the_host():
        return {key: np.array(value, copy=True) for key, value in loaded.export().items()}


def transcribed(config: dict, tensors: dict[str, np.ndarray], compute, **fields):
    """The transcription's float32 and float64 runs of `compute(reference, *inputs)` over `tensors`
    (`TOOL.DoryReference` with `fields`): check 1's reference and truth arms, each run as given."""
    arms = [TOOL.DoryReference(config, tensors, dtype, **fields) for dtype in (TOOL.torch.float32,
                                                                              TOOL.torch.float64)]
    return tuple(as_given(lambda *inputs, arm=arm: compute(arm, *(np.asarray(value) for value in inputs)))
                 for arm in arms)


def assert_logits_as_vllms(dew, loaded: Pretrained, label: str, *, stream: int, **fields) -> None:
    """Check 1 of `dew(ids)`, Dory's logits over drawn ids of the fixture's shape, against the
    transcription's forward (`transcribed`) over `loaded`'s weights, its float64 run the truth, over
    `LOGITS_SEEDS`."""
    reference, truth = transcribed(loaded.config, tensors_of(loaded), lambda arm, ids: arm.forward(ids),
                                   **fields)
    draw = token_draw(stream, loaded.config['vocab_size'], REFERENCE['input_ids'].shape)
    assert_as_exact(dew, reference, draw, label, seeds=LOGITS_SEEDS, truth_fn=truth)


@attending("xla")
@pytest.mark.compiles_at_run(
    reason="its float64 forward against the transcription's recorded float64 logits, no check-1 site")
@pytest.mark.parametrize('loops', [1, 2, 4])
def test_dorys_float64_forward_computes_the_transcriptions_function(loops):
    """Dew's forward in float64, every nGPT gain, norm and step as wide as its inputs, sits within
    float64 rounding of the transcription's float64 logits at each loop count: Dew's own float64
    run, the truth a float64 comparison of Dory reads, computes vLLM's function."""
    loaded = load()
    model, ids = loaded.model.with_passes(loops), REFERENCE['input_ids']
    truth, _ = float64_forward(model, loaded.variables, ids)
    with jax.enable_x64(new_val=True):
        wide = model.clone(dtype=jnp.float64)
        roundings = chain_roundings(jax.make_jaxpr(wide.apply)(widened(loaded.variables), ids))
    assert_computes_the_oracle(np.asarray(truth), REFERENCE[f'logits_{loops}_f64'], f'{loops} loops',
                               roundings=roundings)


@attending("xla")
@pytest.mark.parametrize('loops', [1, 2, 4])
def test_the_looped_stack_and_its_output_table_compute_vllms_logits_at_each_loop_count(loops):
    """The tiny Dory's logits with its recurrent block run once, twice (its own count) and four
    times, as vLLM's forward computes them, within tests/reference_error.py's rule of its fp32 run
    against float64; the same of its final states contracted with its output table, the head's
    matrix and its per-token gain past the product, as a tiled loss scores them."""
    loaded = load()
    model = loaded.model.with_passes(loops)

    def logits(ids):
        return model.apply(loaded.variables, ids)

    def tabled(ids):
        table = model.apply(loaded.variables, method='output_table')
        return table.logits(model.apply(loaded.variables, ids, method='hidden_states'))

    assert_logits_as_vllms(logits, loaded, f'Dory logits at {loops} loops',
                           stream=0xD01, loops=loops)
    assert_logits_as_vllms(tabled, loaded, f"Dory's output table at {loops} loops",
                           stream=0xD02, loops=loops)


@attending("xla")
@pytest.mark.compiles_at_run(reason="bf16 keys against the recorded reference's rounding, no check-1 site")
def test_bf16_keys_rotate_and_normalize_where_vllm_rounds():
    """In bf16 the first layer's keys, the projections of the same embeddings, rotate as vLLM's
    CUDA rotary does (cos and sin rounded to bf16, the turn in fp32, one rounding) and unit-norm in
    fp32, so the keys a prefill caches sit within a quarter of the reference's own bf16 error of
    its keys (`assert_rounds_where_the_reference_does`); fp32 tables, which round only the turn,
    sit a whole bf16 rounding apart."""
    loaded = Pretrained.load(TINY, dtype='bfloat16')
    ids = REFERENCE['input_ids']
    cache = loaded.model.apply(loaded.variables, ids.shape[0], method=CausalTransformer.init_cache,
                               mutable=['cache'])[1]['cache']
    _, written = loaded.model.apply({**loaded.variables, 'cache': cache}, ids, decode=True, mutable=['cache'])
    keys = np.asarray(written['cache']['layers_0']['self_attn']['cached_key'][:, :ids.shape[1]], np.float64)
    assert_rounds_where_the_reference_does(keys, REFERENCE['keys_bf16'], REFERENCE['keys_f64'], 'bf16 keys')


@attending("xla")
# Each cache mode and each loop count once.
@pytest.mark.parametrize('mode, loops', [('per_loop', 4), ('last_loop', None)],
                         ids=['per_loop-4', 'last_loop-None'])
def test_a_cached_greedy_continuation_reads_each_cache_as_vllm_keeps_it(mode, loops):
    """Greedy decoding over the cache vLLM keeps: one entry a recurrent layer and pass
    ('per_loop'), or one a recurrent layer that each pass overwrites ('last_loop', a pass reading
    its own keys for the step's tokens and the last pass's for the earlier ones), at the tiny's own
    two loops and at four, whose later passes a step runs under one scan (`looping.run_loop`). The
    tokens are the reference's, and over drawn continuations, each step fed the token drawn for it,
    each step's logits are on par with the transcription's decoding under the same cache (check 1).
    A per-pass cache is exact, the full forward's: the uncached logits of the whole continuation
    are on par with the transcription's uncached forward at the positions each step decoded, and the
    cached steps with Dew's uncached logits at the shapes each step computes (`as_stepped`: the
    prompt's from one forward over it, each later step's from one over the continuation up to it;
    ledger 1543), each from the transcription's float64 decoding. A last-loop cache is the model's own
    approximation, held to the reference's decoding under it."""
    loaded = load()
    model = with_cache(loaded.model if loops is None else loaded.model.with_passes(loops), mode)
    tag = mode if loops is None else f'{mode}_{loops}'
    expected = REFERENCE[f'generated_{tag}']
    variables = loaded.variables
    # Each step's program compiled once for every walk (`decoding`), its logits unscored.
    programs = (*decoding(model)[:3], lambda logits: logits)
    opened, step, *_ = programs
    with ahead_on_the_host():
        logits, written = step(variables, opened(variables), jnp.asarray(expected[None, :6]))
        steps = [np.asarray(logits[0, -1])]
        for token in expected[6:-1]:
            logits, written = step(variables, written['cache'], jnp.asarray([[token]]))
            steps.append(np.asarray(logits[0, -1]))
    steps = np.stack(steps)
    np.testing.assert_array_equal(steps.argmax(-1), expected[6:])

    # The prompt's last row, then a row for each drawn token but the last, fed a step at a time through
    # the cache.
    decoded = as_given(lambda prompt, tokens: forced(programs, variables, prompt, tokens, prompt_rows=False))
    forward = jax.jit(lambda ids: model.apply(variables, ids))

    def continuation(prompt, tokens):
        return np.concatenate([prompt, tokens[:-1]])[None]

    tensors, vocabulary = tensors_of(loaded), loaded.config['vocab_size']

    def draw(seed):
        rng = np.random.default_rng([0xD04, seed])
        return tuple(rng.integers(0, vocabulary, length, dtype=np.int32) for length in (6, 8))

    def decoded_by(arm, prompt, tokens):
        return arm.forced(prompt, tokens, prompt_rows=False)

    reference, truth = transcribed(loaded.config, tensors, decoded_by, mode=mode, loops=loops)
    assert_as_exact(decoded, reference, draw, f"Dory's {tag} decoding", seeds=LOGITS_SEEDS,
                    truth_fn=truth)
    if mode == 'per_loop':
        whole = as_given(lambda prompt, tokens: forward(continuation(prompt, tokens))[0, 5:])

        def uncached(arm, prompt, tokens):
            return arm.forward(continuation(prompt, tokens))[0, 5:]

        forward_reference, _ = transcribed(loaded.config, tensors, uncached, loops=loops)
        assert_as_exact(whole, forward_reference, draw, "Dory's forward over its continuation",
                        seeds=LOGITS_SEEDS, truth_fn=truth)
        stepped = as_given(lambda prompt, tokens: as_stepped(forward, continuation(prompt, tokens), 6)[0, 5:])
        assert_as_exact(decoded, stepped, draw, "Dory's per-pass cache against its forwards",
                        seeds=LOGITS_SEEDS, truth_fn=truth)


@pytest.mark.parametrize('kernel', ['xla', 'reference'])
def test_packed_documents_read_only_themselves_through_every_pass(kernel):
    """Rows of two and three documents, each restarting its positions, give each document the
    logits vLLM computes of it alone, within the rule: no pass of the loop, nor the input its
    passes reinject, reads another document, and the window of 5 crosses a document's start in
    every row."""
    loaded = load()
    positions, segments = REFERENCE['packed_positions'], REFERENCE['packed_segments']

    @attending(kernel)
    def packed(ids):
        return loaded.model.apply(loaded.variables, ids, positions=positions, segment_ids=segments)

    def alone(arm, ids):
        # Each document's own logits, laid out where its row holds it.
        return np.stack([np.concatenate([arm.forward(ids[row, segments[row] == document][None])[0]
                                         for document in np.unique(segments[row])])
                         for row in range(len(ids))])

    reference, truth = transcribed(loaded.config, tensors_of(loaded), alone)
    draw = token_draw(0xD03, loaded.config['vocab_size'], REFERENCE['packed_ids'].shape)
    assert_as_exact(packed, reference, draw, 'Dory packed documents', seeds=LOGITS_SEEDS,
                    truth_fn=truth)


def greedy(mode: str) -> TextGeneration:
    loaded = load()
    return TextGeneration(with_cache(loaded.model, mode), loaded.variables,
                          sampling=Sampling(temperature=0.0))


def ragged_prompts() -> list[list[int]]:
    rows = zip(REFERENCE['ragged_prompts'], TOOL.RAGGED, strict=True)
    return [row[:length].tolist() for row, length in rows]


@attending("xla")
@pytest.mark.compiles_at_run(reason="decoded tokens side by side against alone, no check-1 site")
@pytest.mark.parametrize('mode', ['per_loop', 'last_loop'])
def test_prompts_of_two_lengths_decode_side_by_side_as_each_does_alone(mode):
    """Two prompts of different lengths, the shorter padded on the left, prefilled and decoded in
    one batch through either cache, each continue greedily as the reference continues that prompt
    alone: every row's passes rewind and advance its own cursor."""
    prompts = ragged_prompts()
    width = max(map(len, prompts))
    tokens = np.stack([np.pad(prompt, (width - len(prompt), 0)) for prompt in prompts]).astype(np.int32)
    valid = np.arange(width)[None] >= np.asarray([[width - len(prompt)] for prompt in prompts])
    generated = greedy(mode)(ModelInputs(jnp.asarray(tokens), {'attention_mask': jnp.asarray(valid)}), 6,
                             key=0).host()
    np.testing.assert_array_equal(generated.tokens[:, generated.prompt_width:], REFERENCE[f'ragged_{mode}'])


@attending("xla")
@pytest.mark.parametrize(('mode', 'options'), [
    ('per_loop', {}),
    ('per_loop', {'cache': PagedKV(page_size=4, pages=40, prefix_cache=True), 'chunk': 2}),
    ('last_loop', {}), ('last_loop', {'cache': PagedKV(page_size=4, pages=40)})],
    ids=['per_loop-dense', 'per_loop-paged-chunked-prefix', 'last_loop-dense', 'last_loop-paged'])
@pytest.mark.compiles_at_run(reason="a server's tokens against the reference's continuation, no check-1 site")
def test_a_server_draws_each_prompt_as_the_reference_continues_it(mode, options):
    """Served side by side, over a dense cache or a pool of pages, each prompt continues as the
    reference continues it alone, and so does the longer prompt asked again once a slot frees. A
    per-pass cache also takes its prompts in pieces of two, the second ask reusing the first's
    pages; a shared one prefills each prompt whole, as the reference's is."""
    task = greedy(mode)
    server = Server.from_task(task, slots=2, capacity=32, **options)
    prompts = [*ragged_prompts(), ragged_prompts()[1]]
    tickets = [server.submit(prompt, 6, key=index) for index, prompt in enumerate(prompts)]
    server.run()
    expected = [*REFERENCE[f'ragged_{mode}'], REFERENCE[f'ragged_{mode}'][1]]
    for ticket, continuation in zip(tickets, expected, strict=True):
        served = ticket.result().host()
        np.testing.assert_array_equal(served.tokens[0, served.prompt_width:], continuation)
    assert (server.prefix_hits > 0) == ('cache' in options and bool(options['cache'].prefix_cache))


DORY_GRADIENT_SEEDS = {'trained': 32, 'truncated': 32}
"""Declared seeds for check 1, sized by `seeds_for` on armada: the live torch reference's gradient of
every checkpoint tensor, through every pass or through the last pass alone."""


@attending("xla")
@pytest.mark.parametrize(('name', 'loops', 'backprop_steps'), [('trained', 2, None), ('truncated', 3, 1)])
def test_the_gradient_of_each_tensor_is_the_references(name, loops, backprop_steps):
    """The gradient of a loss over the logits in every tensor the checkpoint holds, its projections,
    nGPT gains and steps, the embeddings and the logit gain, as the reference's autograd takes it,
    within the rule: through every pass, and with the loop cut before its last pass, where the
    input layers still train through what that pass reinjects (Huginn's truncation). Each draw has
    fresh token ids and cotangents, with their batch rows permuted together, an exact symmetry of
    the summed loss. The same torch reference that wrote the fixture runs live in fp32 and float64;
    every gradient keeps its checkpoint name."""
    loaded = load()
    model = loaded.model.with_passes(loops, backprop_steps=backprop_steps)
    tensors = tensors_of(loaded)
    cut = None if backprop_steps is None else loops - backprop_steps

    def shapes(dtype):
        return {tensor: jax.ShapeDtypeStruct(value.shape, dtype) for tensor, value in tensors.items()}

    def exported(gradients):
        written = loaded.export({'params': gradients})
        return {tensor: np.asarray(written[tensor]) for tensor in tensors}

    def dew(ids, cotangent):
        def loss(params):
            return jnp.sum(model.apply({**loaded.variables, 'params': params}, ids) * cotangent)

        gradients = jax.grad(loss)(loaded.variables['params'])
        return jax.pure_callback(exported, shapes(cotangent.dtype), gradients)

    def torch_gradients(ids, cotangent):
        dtype = TOOL.torch.float64 if cotangent.dtype == np.float64 else TOOL.torch.float32
        reference = TOOL.DoryReference(loaded.config, tensors, dtype, loops=loops)
        return reference.gradients(np.array(ids), np.array(cotangent), tuple(tensors), cut=cut)

    def reference(ids, cotangent):
        return jax.pure_callback(torch_gradients, shapes(cotangent.dtype), ids, cotangent)

    def draw(seed):
        rng = np.random.default_rng(5 + seed)
        ids = rng.integers(0, loaded.config['vocab_size'], REFERENCE['input_ids'].shape, dtype=np.int32)
        cotangent = rng.normal(size=REFERENCE['cotangent'].shape).astype(np.float32)
        order = rng.permutation(len(ids))
        return ids[order], cotangent[order]

    dew, reference = jax.jit(dew), jax.jit(reference)
    label = f'Dory {name} gradients'
    assert_as_exact(dew, reference, draw, label, seeds=DORY_GRADIENT_SEEDS[name])


@attending("xla")
@pytest.mark.compiles_at_run(
    reason="float64 logits and gradients against the transcription's float64, no check-1 site")
def test_a_float64_model_computes_in_float64():
    """A float64 Dory computes its logits and gradients in float64 end to end, its nGPT attention
    included: each within float64's rounding of the torch reference's own float64 run, an
    independent implementation of the same tensors (`assert_computes_the_oracle`), where one fp32
    rounding point on the path would sit many orders further."""
    loaded = load()
    tensors = tensors_of(loaded)
    with jax.enable_x64(new_val=True):
        model = loaded.model.clone(dtype=jnp.float64)
        variables = float64_held(loaded.variables)
        ids, cotangent = REFERENCE['input_ids'], REFERENCE['cotangent'].astype(np.float64)

        def loss(params):
            return jnp.sum(model.apply({**variables, 'params': params}, ids) * cotangent)

        logits = np.asarray(model.apply(variables, ids))
        written = loaded.export({'params': jax.grad(loss)(variables['params'])})
        forward = chain_roundings(jax.make_jaxpr(lambda variables: model.apply(variables, ids))(variables))
        backward = chain_roundings(jax.make_jaxpr(jax.grad(loss))(variables['params']))
    reference = TOOL.DoryReference(loaded.config, tensors, TOOL.torch.float64)
    expected = reference.forward(ids)
    gradients = reference.gradients(np.array(ids), np.array(cotangent), tuple(tensors))
    assert logits.dtype == np.float64
    assert_computes_the_oracle(logits, expected, 'float64 logits', roundings=forward)
    for tensor in tensors:
        assert_computes_the_oracle(np.asarray(written[tensor]), gradients[tensor], f'float64 {tensor}',
                                   roundings=backward)


@attending("xla")
@pytest.mark.compiles_at_run(reason="a reload bit for bit, no check-1 site")
def test_a_dory_written_from_dew_alone_reloads_as_itself(tmp_path):
    """A Dory written from the model and its variables alone (`PretrainedDecoder.from_model`), not
    through the source's bindings, states DoryConfig's own fields, one rope record per attention
    kind and its partial rotary included, under the released tensor names, and reloads to the same
    logits. A model Dory does not compute, nGPT with no reinjecting loop, is refused."""
    loaded = Pretrained.load(changed(tmp_path / 'source', TOOL.VARIANTS['partial_rotary']), dtype='float32')
    PretrainedDecoder.from_model(loaded.model, loaded.variables).save(tmp_path / 'written')
    config = json.loads((tmp_path / 'written' / 'config.json').read_text())
    assert config['rope_parameters'] == TOOL.VARIANTS['partial_rotary']['rope_parameters']
    assert 'rope_theta' not in config and 'rope_local_base_freq' not in config
    assert sorted(load_shards(tmp_path / 'written')) == sorted(load_shards(TINY))
    again = Pretrained.load(tmp_path / 'written', dtype='float32')
    np.testing.assert_array_equal(again.model.apply(again.variables, REFERENCE['input_ids']),
                                  loaded.model.apply(loaded.variables, REFERENCE['input_ids']))
    with pytest.raises(ValueError):
        PretrainedDecoder.from_model(loaded.model.clone(loop=None), loaded.variables)


def test_a_saved_checkpoint_reloads_bit_for_bit(tmp_path):
    """A loaded Dory saves its config and tensors as the released checkpoint names them, and the
    saved checkpoint rebuilds the same model and tensors."""
    loaded = Pretrained.load(TINY, dtype='float32')
    loaded.save(tmp_path)
    assert_same_stored_tensors(load_shards(tmp_path), load_shards(TINY))
    assert json.loads((tmp_path / 'config.json').read_text())['model_type'] == 'dory'
    assert_reloads(loaded, tmp_path)


# Each parameter a symmetry reorders, by its name in an attention or a feed-forward layer: the map
# (tools/dory_vllm_reference.py's `maps`) and the axis it reorders.
SYMMETRIC = {'attention': {'q_proj': ('query', 1), 'k_proj': ('key', 1), 'v_proj': ('value', 1),
                           'gate_proj': ('output', 1), 's_gate': ('output', 0), 'sqk': ('query', 0),
                           'o_proj': ('output', 0)},
             'mlp': {'gate_proj': ('mlp', 1), 'up_proj': ('mlp', 1), 'suv_gate': ('mlp', 0),
                     'suv_up': ('mlp', 0), 'down_proj': ('mlp', 0)}}


def symmetric(variables, config: dict, drawn: dict[str, np.ndarray], axes, *, inverse: bool = False):
    """`variables` under the symmetries `drawn` (tools/dory_vllm_reference.py's `symmetry`), or taken
    back from them where `inverse`: each attention's and feed-forward's parameters along the axes it
    reorders (`SYMMETRIC`), then the residual stream's units (tests/residual_orders.py) by the model's
    `axes` (`model_axes`), each leaf where it is, a device array on its device."""
    from residual_orders import permuted

    found = load_tool('dory_vllm_reference').maps(config, drawn)
    if inverse:
        found = {part: {layer: np.argsort(order) for layer, order in by.items()}
                 for part, by in found.items()}
    kinds = config['layer_types']

    def reorder(path, leaf):
        names = [getattr(entry, 'key', None) for entry in path]
        if not names[0].startswith('layers_'):
            return leaf
        layer = int(names[0].removeprefix('layers_'))
        parameter = names[-2] if names[-1] == 'kernel' else names[-1]
        named = SYMMETRIC['mlp' if kinds[layer] == 'mlp' else 'attention'].get(parameter)
        if named is None:
            return leaf
        part, axis = named
        order = found[part][layer]
        if isinstance(leaf, jax.Array):
            return jnp.take(leaf, jnp.asarray(order), axis=axis)
        return np.take(np.asarray(leaf), order, axis=axis)

    params = jax.tree_util.tree_map_with_path(reorder, variables['params'])
    residual = np.argsort(drawn['residual']) if inverse else drawn['residual']
    return permuted({**variables, 'params': params}, residual, axes)


def decoding(model: CausalTransformer):
    """`model`'s empty cache of one row; its call over a cache, a prompt or a token; its prefill of a
    prompt scored at the prompt's last position alone, the state gathered before the vocabulary
    (`states_and_logits_at`); and its log-probabilities from logits, each compiled once for every set of
    weights of its shapes and binding no weights past its call."""
    opened = jax.jit(lambda variables: model.apply(variables, 1, method=CausalTransformer.init_cache,
                                                   mutable=['cache'])[1]['cache'])
    step = jax.jit(lambda variables, cache, ids: model.apply({**variables, 'cache': cache}, ids, decode=True,
                                                             mutable=['cache']))
    last = jax.jit(lambda variables, cache, ids: model.apply(
        {**variables, 'cache': cache}, ids, jnp.asarray([ids.shape[1] - 1]), decode=True, mutable=['cache'],
        method=CausalTransformer.states_and_logits_at))
    scored = jax.jit(lambda logits: jax.nn.log_softmax(logits.astype(jnp.promote_types(logits.dtype,
                                                                                          jnp.float32))))
    return opened, step, last, scored


def forced(programs, variables, prompt, tokens, *, prompt_rows: bool) -> jax.Array:
    """Dew's rows at each position of `prompt` followed by `tokens`, scored by `programs`' last
    (`decoding`'s, log-probabilities), the prompt prefilled and each token but the last decoded a step
    at a time through the cache (`programs`), as a run that drew `tokens` computes them: the prompt's
    rows (its last alone, the vocabulary over that state alone, where `prompt_rows` is False), then a
    row a token."""
    opened, step, last, scored = programs
    ids = jnp.asarray(np.asarray(prompt, np.int32)[None])
    if prompt_rows:
        logits, written = step(variables, opened(variables), ids)
        rows = [logits[0]]
    else:
        (_, logits), written = last(variables, opened(variables), ids)
        rows = [logits]
    for token in tokens[:-1]:
        logits, written = step(variables, written['cache'], jnp.asarray([[token]], jnp.int32))
        rows.append(logits[0])
    return scored(jnp.concatenate(rows))


def assert_decodes_as_recorded(stored, site: str, model: CausalTransformer, weights, config: dict,
                               parts: dict, label: str) -> None:
    """Check 1 of `model` over `weights` (host arrays) decoding `parts` (each prompt, the tokens drawn
    after it and whether its own rows are scored) against the reference recorded at `site` as each row's
    distance from float64 under each of the release recorder's orders (`record_distances`): Dew's rows
    under a seed's order (`symmetric`), each order's weights placed alone, against Dew's own float64
    decoding of the same tokens, held to the recorded truth's sketch at every seed. The orders are exact
    symmetries of the function, so every seed's float64 truth is the identity's."""
    recorder = load_tool('dory_vllm_reference')
    programs = decoding(model)

    def rows(programs, variables):
        return {'log_probabilities': jnp.concatenate([
            forced(programs, variables, prompt, tokens, prompt_rows=prompt_rows)
            for prompt, tokens, prompt_rows in parts.values()])}

    with ahead_on_the_host():
        axes = model_axes(model)

    def dew(index, order):
        # Each order's weights placed alone, and gone from the device when the call returns.
        placed = jax.device_put(symmetric(weights, config, order, axes))
        return jax.tree.map(np.asarray, rows(programs, placed))

    # The float64 arm on the default device, a GPU's float64 units where one runs the test, its kernels
    # chosen as a CPU's, the portable math: its weights kept on the host and placed for a call alone, so
    # the device never holds them beside an order's.
    with jax.enable_x64(new_val=True), generation.assumed('cpu'):
        wide_programs = decoding(model.clone(dtype=jnp.float64))
    held = widened(weights)

    def truth(order):
        with jax.enable_x64(new_val=True), generation.assumed('cpu'):
            return rows(wide_programs, jax.device_put(held))

    truth.dew_programs = True
    seeds = int(stored[f'{site}.seeds'])
    drawn, reference, recorded_truth = indexed_recording(
        stored, site, seeds, inputs_of=lambda seed: recorder.symmetry(config, *divmod(seed, recorder.ORDERS)),
        truth_fn=truth)
    assert_as_exact(as_given(dew), reference, drawn, label, seeds=seeds, truth_fn=recorded_truth)


@attending("xla")
def test_the_release_qualification_holds_dew_to_a_reference_kept_as_row_distances():
    """The release test's path on the tiny Dory, both caches: the transcription in fp32 under each of the
    release recorder's orders, kept as each row's distance from its float64 run alone, as the release's
    recording keeps vLLM's (`record_distances`), and Dew decoding the same tokens held to it by check 1,
    a sentence's rows and a prompt past the window scored at its last position alone."""
    import torch

    recorder, recording_of = load_tool('dory_vllm_reference'), load_tool('recorded_references')
    loaded = load()
    config = json.loads((TINY / 'config.json').read_text())
    ids = REFERENCE['input_ids'][0]
    for mode in ('per_loop', 'last_loop'):
        tensors = tensors_of(loaded)
        reference = TOOL.DoryReference(config, tensors, torch.float64, mode=mode)
        # The tiny Dory's window is 5: the second prompt runs past it.
        prompts = {'sentence': (ids[:4], True), 'window': (ids, False)}
        parts = {part: (prompt, reference.decode(prompt, 5)[0][len(prompt):], prompt_rows)
                 for part, (prompt, prompt_rows) in prompts.items()}

        def transcribed(tensors, dtype, parts=parts, mode=mode):
            ran = TOOL.DoryReference(config, tensors, dtype, mode=mode)
            logits = np.concatenate([ran.forced(prompt, tokens, prompt_rows)
                                     for prompt, tokens, prompt_rows in parts.values()])
            return torch.as_tensor(logits).log_softmax(-1).numpy()

        truth = transcribed(tensors, torch.float64)
        with ahead_on_the_host():
            host, axes = jax.device_get(loaded.variables), model_axes(loaded.model)

        def order(seed):
            return recorder.symmetry(config, *divmod(seed, recorder.ORDERS))

        def distances(seed, transcribed=transcribed, truth=truth, host=host, axes=axes):
            tensors = loaded.export(symmetric(host, config, order(seed), axes))
            found = transcribed({key: np.array(value, copy=True) for key, value in tensors.items()},
                                torch.float32)
            return np.sqrt(np.mean(np.square(found - truth), axis=1))

        with jax.enable_x64(new_val=True), ahead_on_the_host():
            stored = recording_of.record_distances(
                mode, order, {'log_probabilities': np.stack([distances(seed) for seed in range(80)])},
                lambda seed, truth=truth: {'log_probabilities': truth}, {'log_probabilities': 'float32'})
        model = with_cache(loaded.model, mode).with_cache_capacity(32)
        assert_decodes_as_recorded(stored, mode, model, host, config, parts, f'tiny Dory, {mode}')
