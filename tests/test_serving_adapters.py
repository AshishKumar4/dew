"""A server over an adapter set (`dew.lora.AdapterSet`) draws each request under its own adapter, or the base,
as a task over that adapter alone draws it: a published decoder's PEFT adapters side by side, adapters of
different layers, a speculating server's reseeded depths, a base row bit for bit, and a reindexed decode.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import Digits, assert_forwards_alike, attending, compiled_apply, decoder
from reference_error import as_given, assert_as_exact
from serving_support import projections_priced

from dew.inference import RunProcessor, TextGeneration
from dew.inference.serving import Server
from dew.inference.serving_caches import PagedKV
from dew.sampling import Sampling, Speculative

ADAPTER_SET_SEEDS, ADAPTED_LAYERS_SEEDS = 256, 8
"""The declared seeds of the served adapter set's two sites and the adapter set over different layers',
each sized paired by `seeds_for` on armada's CPUs (2026-11-12, eg-serving-sized at eff3f59346b)."""


def drawn_adapter(model, variables, module: str, key: int, layouts=None):
    """A rank-2 adapter of `module` over `model`, its B drawn from `key` (its init holds B at zero, which
    adapts nothing), as the adapter-set sites draw each of theirs."""
    from dew.lora import LoRA

    adapter = LoRA(rank=2, modules=(module,)).apply(model, variables, key=key, layouts=layouts)
    factors = jax.tree_util.tree_map_with_path(
        lambda path, leaf: (jax.random.normal(jax.random.key(key), leaf.shape, leaf.dtype)
                            if jax.tree_util.keystr(path).endswith("'lora_B']") else leaf),
        adapter.variables["params"])
    return dataclasses.replace(adapter, variables={**adapter.variables, "params": factors})


def test_a_speculating_server_over_an_adapter_set_reseeds_its_depths_under_each_rows_adapter():
    """A speculating server (`Speculative`) over an adapter set whose adapters adapt the stream's input
    map (`project_in`, which reseeding a block's prediction depths reads, `DecodeOps.embed`) draws each
    request at zero temperature as the greedy walk under its own adapter, or the base, each block's
    reseeding under the row's adapter (row 4222's review)."""
    from dew.lora import AdapterSet

    model = decoder().clone(max_seq_len=32, num_nextn_predict_layers=1, embedding_features=8)
    params = nn.unbox(jax.jit(model.init)(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))

    adapters = AdapterSet.of({"first": drawn_adapter(model, params, "project_in", 1),
                              "second": drawn_adapter(model, params, "project_in", 2)})
    served = TextGeneration(adapters.model, adapters.variables, RunProcessor(Digits()),
                            sampling=Sampling(temperature=0, strategy=Speculative(block=3)))
    server = Server.from_task(served, slots=3, capacity=32)
    prompts, names = ([1, 2, 3], [7, 8, 9], [4, 5, 6]), ("first", None, "second")
    tickets = [server.submit(np.asarray([prompt]), 6, key=0, adapter=name)
               for prompt, name in zip(prompts, names, strict=True)]
    server.run()
    forward, walks = jax.jit(adapters.model.apply), []
    for ticket, prompt, index in zip(tickets, prompts, (0, -1, 1), strict=True):
        # The whole walk's width at every step, the places still to come unread: one program.
        walked = np.zeros((1, 9), np.int32)
        walked[0, :3] = prompt
        for place in range(2, 8):
            scores = forward(adapters.variables, jnp.asarray(walked),
                             adapters=jnp.asarray([index], jnp.int32))
            walked[0, place + 1] = np.asarray(scores)[0, place].argmax()
        held = ticket.result().host()
        # The prompt and the response it drew, which an end of sequence may stop short of six.
        drawn_to = 3 + int(np.asarray(held.lengths)[0])
        np.testing.assert_array_equal(np.asarray(held.tokens)[0, :drawn_to], walked[0, :drawn_to])
        walks.append(walked[0, 3:])
    # The adapters move the walk: the rows' adapters are what the draws read.
    assert len({tuple(walk) for walk in walks}) > 1


@pytest.mark.parametrize("media", [False, True], ids=["a decoder", "a media model"])
@pytest.mark.parametrize(("layers", "modules", "stacked", "loaded"), [
    (1, ("eh_proj", "eh_proj"), True, False), (1, ("mtp_0.eh_proj", "mtp_1.eh_proj"), False, False),
    (1, ("mtp_0.eh_proj", "mtp_1.eh_proj"), False, True),
    (2, ("layers_0.self_attn.q_proj", "layers_1.self_attn.q_proj"), True, False)],
    ids=["every depth", "a depth each", "a depth each, loaded", "a layer each"])
def test_a_decode_stacks_an_adapter_sets_layers_and_depths_only_where_it_scales_them_alike(
        media, layers, modules, stacked, loaded):
    """A model of two prediction depths, a decoder or a media model around one, under a set of two adapters:
    each adapting both depths, one depth each, or one layer each, at one rank. Laid out for a scanned decode,
    its depths are one run where its adapters scale them alike, and its logits and each depth's draft are to
    the bit what it computes held apart, under each row's adapter. A loop over depths adapted apart ran both
    at the first's scales, which no store holds, and drafted worse in silence; a media model's decoder was
    asked apart from the adapter, which names it from the whole model. Where the set is made over a store
    a decode was `loaded` into, its depths stacked already, those adapted a depth each run apart over it."""
    from dew.lora import AdapterSet
    from dew.nn.backbones.decoder_stages import decoding
    from dew.nn.backbones.layer_names import scanned_store, stacks_depths
    from dew.nn.kernels import generation
    from dew.nn.multimodal import MultimodalTransformer

    text = decoder().clone(max_seq_len=32, num_layers=layers, num_nextn_predict_layers=2)
    model = MultimodalTransformer(text, None, None, family="gemma3", image_token_id=None) if media else text
    tokens = jnp.asarray([[1, 2, 3, 4], [5, 6, 7, 8]], jnp.int32)
    params = nn.unbox(jax.jit(model.init)(jax.random.key(0), tokens[:1]))

    def adapted(base):
        return AdapterSet.of({name: drawn_adapter(model, base, module, key)
                              for key, (name, module) in enumerate(zip("ab", modules, strict=True), start=1)})
    apart = adapted(params)
    with generation.chosen(layer_scan="scanned"), decoding(model):
        adapters = adapted(scanned_store(model, params)) if loaded else apart
        served = scanned_store(adapters.model, adapters.variables)
    assert stacks_depths(served, 2) == stacked
    hidden, rows = jax.random.normal(jax.random.key(3), (2, 3, model.emb_features)), jnp.asarray([0, 1])

    def computed(held):
        return adapters.model.apply(held, tokens, adapters=rows), [
            adapters.model.apply(held, hidden, tokens[:, 1:], depth=depth, adapters=rows, method="mtp_step")
            for depth in range(2)]
    jax.tree.map(np.testing.assert_array_equal, computed(served), computed(apart.variables))


@attending("reference")
@pytest.mark.parametrize("cache", [None, PagedKV(page_size=2, pages=64, prefix_cache=True)],
                         ids=["dense", "paged"])
def test_a_server_over_an_adapter_set_draws_each_request_under_its_own_adapter(tmp_path, cache):
    """One server over an adapter set (`dew.lora.AdapterSet`) of a published decoder: the fixture's PEFT
    adapter (rank 8 over q and v, with an alpha pattern) and one of rank 2 over q alone, saved side by side
    and loaded by directory. Requests naming either adapter, or none, share the server's steps and its
    one copy of the base, and each draws what a task over its adapter alone (or the base) draws, on par
    with that task against its float64 twin (check 1), over a dense cache and over a paged one sharing
    prompt pages, where one prompt under two adapters shares none (ledger 870). An adapter bound over
    other weights than the set's base is refused, which the set would run over the first's (ledger
    4494)."""
    from pathlib import Path

    from arm_arithmetic import widened

    from dew.interop.pretrained import PretrainedDecoder
    from dew.lora import AdapterSet, LoRA

    fixtures = Path(__file__).resolve().parent / "fixtures"
    decoder = PretrainedDecoder.load(fixtures / "hf" / "llama-tiny", dtype="float32")
    fixture = LoRA.load(decoder.model, decoder.variables, fixtures / "lora" / "llama-tiny" / "adapter",
                        layouts=decoder.layouts)
    drawn = LoRA(rank=2, modules=("q_proj",)).apply(decoder.model, decoder.variables, key=0,
                                                       layouts=decoder.layouts)
    # Its B starts at zero; a draw of its own moves the model.
    factors = jax.tree_util.tree_map_with_path(
        lambda path, leaf: (jax.random.normal(jax.random.key(len(path)), leaf.shape, leaf.dtype) * 0.5
                            if jax.tree_util.keystr(path).endswith("'lora_B']") else leaf),
        drawn.variables["params"])
    second = dataclasses.replace(drawn, variables={**drawn.variables, "params": factors})
    fixture.save(fixture.variables, tmp_path / "set" / "fixture")
    second.save(second.variables, tmp_path / "set" / "second")
    adapters = AdapterSet.load(decoder.model, decoder.variables, tmp_path / "set", layouts=decoder.layouts)
    assert adapters.names == ("fixture", "second")
    # An adapter over other weights than the set's base would run over the first adapter's: refused.
    moved = jax.tree.map(lambda leaf: leaf * 0.5, decoder.variables)
    elsewhere = LoRA(rank=2, modules=("q_proj",)).apply(decoder.model, moved, key=0, layouts=decoder.layouts)
    with pytest.raises(ValueError):
        AdapterSet.of({"fixture": fixture, "elsewhere": elsewhere})
    sampling = Sampling(temperature=1.0)
    served = dataclasses.replace(decoder, model=adapters.model, variables=adapters.variables
                                 ).text_generation(sampling=sampling)
    alone = {name: dataclasses.replace(decoder, model=adapter.model, variables=adapter.variables
                                       ).text_generation(sampling=sampling)
             for name, adapter in (("fixture", fixture), ("second", second))} | {
                 None: decoder.text_generation(sampling=sampling)}
    prompts = ([1, 5, 9, 13, 2], [2, 4], [7, 7, 7, 3, 1], [1, 5, 9, 13, 2], [1, 5, 9, 13, 2])
    names = ("fixture", "second", None, "second", "fixture")
    server = Server.from_task(served, slots=4, capacity=64, admission=2, cache=cache)

    def draw(seed):
        return (np.arange(len(prompts)) + len(prompts) * seed,)

    @as_given
    def through_the_server(keys):
        tickets = [server.submit(np.asarray([prompt]), 6, key=int(key), adapter=name)
                   for prompt, name, key in zip(prompts, names, keys, strict=True)]
        server.run()
        return tuple(drawn_of(ticket.result()) for ticket in tickets)

    def drawn_of(generation):
        """A draw's tokens and the likelihoods its adapter gave them, which a wrong adapter moves."""
        held = generation.host()
        return held.tokens, held.raw_log_probs

    def by_itself(dtype):
        # Each adapter's task widened once for every draw, where each draw's every request widened and
        # placed its variables again (row 7446).
        tasks = alone if dtype == "float32" else {
            name: dataclasses.replace(task, model=task.model.clone(dtype=jnp.float64),
                                      variables=widened(task.variables)) for name, task in alone.items()}

        @as_given
        def drawn_alone(keys):
            out = []
            for prompt, name, key in zip(prompts, names, keys, strict=True):
                with jax.enable_x64(new_val=dtype == "float64"):
                    out.append(drawn_of(tasks[name](np.asarray([prompt]), 6, key=int(key))))
            return tuple(out)

        return drawn_alone

    assert_as_exact(through_the_server, by_itself("float32"), draw, "served adapter set",
                    seeds=ADAPTER_SET_SEEDS, truth_fn=by_itself("float64"))


@attending("reference")
def test_an_adapter_set_whose_adapters_adapt_different_layers_runs_each_rows_own():
    """An adapter set of two adapters over different layers of one decoder, one over layer 0's q and one
    over layer 1's: each layer's update is its own adapter's or none, and each row's logits are those of
    its adapter alone, on par with that adapter against its float64 twin (check 1). A scanned stack, which
    runs its like layers under one factor pair, runs layers whose adapters differ as runs of their own. Its
    call traced, every projection prices its kernels under a portable context (`options.price_context`): the
    rows the call names are its branch's own (`_Branch.rows`), where a context variable holding them, which
    no price stated, left an adapter set's every kernel unpriced, its lowerings never reused (row 17066)."""
    from pathlib import Path

    from arm_arithmetic import widened

    from dew.interop.pretrained import Pretrained
    from dew.lora import AdapterSet

    decoder = Pretrained.load(Path(__file__).resolve().parent / "fixtures" / "hf" / "llama-tiny",
                              dtype="float32")

    def drawn(layer: int, key: int):
        return drawn_adapter(decoder.model, decoder.variables, f"layers.{layer}.self_attn.q_proj", key,
                             layouts=decoder.layouts)

    first, second = drawn(0, 1), drawn(1, 2)
    adapters = AdapterSet.of({"first": first, "second": second})

    def draw(seed):
        return (jax.random.randint(jax.random.key(seed), (2, 5), 1, 30),)

    @as_given
    def served(tokens):
        return np.asarray(adapters.model.apply(adapters.variables, jnp.asarray(tokens),
                                               adapters=jnp.asarray([0, 1], jnp.int32)))

    def alone(dtype):
        @as_given
        def logits(tokens):
            rows = []
            for row, adapter in enumerate((first, second)):
                model, variables = adapter.model, adapter.variables
                if dtype == "float64":
                    model, variables = model.clone(dtype=jnp.float64), widened(variables)
                with jax.enable_x64(new_val=dtype == "float64"):
                    rows.append(np.asarray(model.apply(variables, jnp.asarray(tokens)))[row])
            return np.stack(rows)

        return logits

    assert_as_exact(served, alone("float32"), draw, "adapter set over different layers",
                    seeds=ADAPTED_LAYERS_SEEDS, truth_fn=alone("float64"))
    with projections_priced() as priced:
        jax.jit(lambda tokens: adapters.model.apply(adapters.variables, tokens,
                                                    adapters=jnp.asarray([0, 1], jnp.int32)))(*draw(0))
    assert priced and None not in priced, len(priced)


@attending("reference")
@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("expert", [1, 4], ids=["one device", "an expert mesh"])
def test_an_adapter_set_over_expert_banks_runs_each_rows_own_factors_and_experts(expert):
    """An adapter set of two adapters over a Mixtral source's expert banks, of two ranks and scales: one over
    every expert's down matrix that trains expert 3's gate whole, one over expert 1's down matrix and every
    up that trains the gates of experts 0 and 3. Each row's logits are its own adapter's alone, and a base
    row's the base's, on par with each from float64 (check 1), whichever experts its tokens route to and on
    an expert mesh's exchange too: every token's update and trained expert its own row's. A server over the
    set draws each request the tokens its adapter's task alone draws (a set over an expert bank was refused,
    its factors' experts padded as their rank)."""
    import contextlib
    from pathlib import Path

    from arm_arithmetic import widened

    from dew.interop.pretrained import Pretrained
    from dew.lora import KEPT_EXPERTS, AdapterSet, LoRA
    from dew.training import MeshSpec

    decoder = Pretrained.load(Path(__file__).resolve().parent / "fixtures" / "hf" / "mixtral-tiny",
                              dtype="float32")
    specs = {"first": LoRA(rank=4, modules=("w2",), alpha=4.0, trained=("experts.3.w1",)),
             "second": LoRA(rank=2, modules=("experts.1.w2", "w3"), alpha=6.0,
                            trained=("experts.0.w1", "experts.3.w1"))}

    def drawn(spec: LoRA, seed: int):
        adapter = spec.apply(decoder.model, decoder.variables, key=seed, layouts=decoder.layouts)
        rng = np.random.default_rng([19344, seed])
        params = jax.tree_util.tree_map_with_path(
            lambda path, leaf: leaf + rng.normal(0.0, 0.2, leaf.shape).astype(leaf.dtype)
            if path[-1].key in ("lora_B", KEPT_EXPERTS) else leaf, adapter.variables["params"])
        return dataclasses.replace(adapter, variables={**adapter.variables, "params": params})

    each = {name: drawn(spec, seed) for seed, (name, spec) in enumerate(specs.items())}
    adapters = AdapterSet.of(each)
    alone = [(adapter.model, adapter.variables) for adapter in each.values()]
    alone.append((decoder.model, decoder.variables))
    mesh = MeshSpec(expert=expert).build(jax.devices()[:expert]) if expert > 1 else None

    def draw(seed):
        return (jax.random.randint(jax.random.key(seed), (3, 6), 1, 30),)

    together = jax.jit(lambda ids: adapters.model.apply(
        adapters.variables, ids, adapters=jnp.asarray([0, 1, -1], jnp.int32)))

    @as_given
    def served(tokens):
        with contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh):
            return np.asarray(together(jnp.asarray(tokens)))

    def rows(wide: bool):
        forwards = [jax.jit((model.clone(dtype=jnp.float64) if wide else model).apply) for model, _ in alone]

        @as_given
        def logits(tokens):
            with jax.enable_x64(new_val=wide):
                return np.stack([np.asarray(forward(widened(variables) if wide else variables,
                                                    jnp.asarray(tokens)))[row]
                                 for row, (forward, (_, variables)) in enumerate(
                                     zip(forwards, alone, strict=True))])
        return logits

    assert_as_exact(served, rows(wide=False), draw, f"an adapter set over expert banks, {expert} device(s)",
                    seeds=ADAPTED_LAYERS_SEEDS, truth_fn=rows(wide=True))
    if mesh is not None:
        return
    greedy = Sampling(temperature=0)
    server = Server.from_task(TextGeneration(adapters.model, adapters.variables, sampling=greedy), slots=3,
                              capacity=16)
    prompts = ([1, 2, 3], [7, 8, 9], [4, 5, 6])
    tickets = [server.submit(prompt, 6, key=0, adapter=name)
               for prompt, name in zip(prompts, (*each, None), strict=True)]
    server.run()
    for ticket, prompt, (model, variables) in zip(tickets, prompts, alone, strict=True):
        np.testing.assert_array_equal(ticket.result().host().tokens, TextGeneration(
            model, variables, sampling=greedy)([prompt], 6, key=0).host().tokens)



@attending("reference")
def test_an_adapter_sets_rows_take_their_own_banks_tensor_scales():
    """An adapter set over a Mixtral source's expert banks under NVFP4 scaled a tensor at a time
    (`tensor_scaling="current"`), one adapter training expert 3's gate whole far larger than the bank's
    other experts and one training expert 0's smaller: rows each adapter runs compute, bit for bit, what that
    adapter alone computes of them, and the base's rows the base's, each under its own bank's scale (row
    19395: the bank's run and the kept experts' each took a scale of its own, every adapter's rows alike)."""
    from pathlib import Path

    from dew.interop.pretrained import Pretrained
    from dew.lora import KEPT_EXPERTS, AdapterSet, LoRA
    from dew.nn.kernels import generation
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics

    recipe = LowPrecision(recipe="nvfp4", roles=("experts",), tensor_scaling="current")
    tokens = jax.random.randint(jax.random.key(0), (3, 6), 1, 30)
    with generation.run_precision(Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=recipe)):
        decoder = Pretrained.load(Path(__file__).resolve().parent / "fixtures" / "hf" / "mixtral-tiny",
                                  dtype="float32")

        def drawn(expert: int, scale: float):
            adapter = LoRA(rank=2, modules=("w2",), trained=(f"experts.{expert}.w1",)).apply(
                decoder.model, decoder.variables, key=0, layouts=decoder.layouts)
            params = jax.tree_util.tree_map_with_path(
                lambda path, leaf: leaf * scale if path[-1].key == KEPT_EXPERTS else leaf,
                adapter.variables["params"])
            return dataclasses.replace(adapter, variables={**adapter.variables, "params": params})

        each = (drawn(3, 32.0), drawn(0, 0.5))
        adapters = AdapterSet.of(dict(zip(("large", "small"), each, strict=True)))
        served = jax.jit(lambda ids, rows: adapters.model.apply(adapters.variables, ids, adapters=rows))
        alone = [*((adapter.model, adapter.variables) for adapter in each),
                 (decoder.model, decoder.variables)]
        for index, (model, variables) in zip((0, 1, -1), alone, strict=True):
            np.testing.assert_array_equal(served(tokens, jnp.full((3,), index, jnp.int32)),
                                          jax.jit(model.apply)(variables, tokens), f"adapter {index}")

BASE_ROW_SEEDS = 8
"""An adapter set's base row against the base model's: one function in two programs, whose errors from
float64 pair draw by draw, resolved at the fewest seeds (`FEWEST_SEEDS`)."""


@attending("reference")
def test_a_row_of_an_adapter_sets_base_computes_the_base():
    """A row naming no adapter of a set (-1 in the call's `adapters`) takes no branch: beside a row whose
    adapter's factors overflow its update to inf, its logits are the base model's, on par with them from
    float64 (check 1), finite where the other row's are not."""
    from pathlib import Path

    from dew.interop.pretrained import Pretrained
    from dew.lora import AdapterSet, LoRA

    fixtures = Path(__file__).resolve().parent / "fixtures"
    decoder = Pretrained.load(fixtures / "hf" / "llama-tiny", dtype="float32")
    fixture = LoRA.load(decoder.model, decoder.variables, fixtures / "lora" / "llama-tiny" / "adapter",
                        layouts=decoder.layouts)
    huge = dataclasses.replace(fixture, variables={**fixture.variables, "params": jax.tree.map(
        lambda leaf: leaf * 1e30, fixture.variables["params"])})
    adapters = AdapterSet.of({"huge": huge})
    rows = jnp.asarray([0, -1], jnp.int32)

    def draw(seed):
        return (jax.random.randint(jax.random.key(seed), (2, 4), 1, 30),)

    served = compiled_apply(adapters.model, adapters.variables, draw(0)[0], adapters=rows)
    assert not np.isfinite(np.asarray(served[0])).all()
    # The base row against the base model's: one function in two programs, held by check 1.
    assert_forwards_alike(lambda tokens: adapters.model.apply(adapters.variables, tokens, adapters=rows),
                          (decoder.model, decoder.variables), draw, "an adapter set's base row",
                          seeds=BASE_ROW_SEEDS, read=lambda logits: logits[1])


@attending("reference")
def test_an_adapter_sets_decode_carries_each_rows_adapter_through_a_reindex():
    """An adapter set's decode carries each row's adapter in its state (`DecoderState.adapters`, int32):
    four prompts prefilled under the set's two adapters and the base (-1), their rows reordered,
    duplicated and one dropped (`DecodeOps.reindex`, as a fork of a row's draws moves them) and advanced a
    token, each row's logits are those of its prompt prefilled in that place under its own adapter and
    advanced alike, bit for bit (row 4222)."""
    from pathlib import Path

    from dew.interop.pretrained import Pretrained
    from dew.lora import AdapterSet
    from dew.nn.inputs import ModelInputs
    from dew.sampling.text import decode_ops, prefill_state

    decoder = Pretrained.load(Path(__file__).resolve().parent / "fixtures" / "hf" / "llama-tiny",
                              dtype="float32")

    def drawn(layer: int, key: int):
        return drawn_adapter(decoder.model, decoder.variables, f"layers.{layer}.self_attn.q_proj", key,
                             layouts=decoder.layouts)

    adapters = AdapterSet.of({"first": drawn(0, 1), "second": drawn(1, 2)})
    model, variables = adapters.model, adapters.variables
    prompts = jnp.asarray([[1, 5, 9, 13], [2, 4, 6, 8], [3, 7, 11, 15], [6, 2, 9, 4]], jnp.int32)
    rows = np.asarray([0, 1, -1, 1], np.int64)
    order = jnp.asarray([2, 0, 0, 3], jnp.int32)
    following, active = jnp.asarray([17, 19, 21, 23], jnp.int32), jnp.ones((4,), bool)
    ops = decode_ops(model, variables, 0, None)

    def advanced(tokens, held):
        return ops.advance(prefill_state(model, variables, ModelInputs(tokens), ops, adapters=held)[0],
                           following, active)

    state = prefill_state(model, variables, ModelInputs(prompts), ops, adapters=rows)[0]
    assert state.adapters is not None and state.adapters.dtype == jnp.int32
    moved = ops.reindex(state, order)
    assert moved.adapters is not None and moved.adapters.tolist() == [-1, 0, 0, 1]
    stepped = ops.advance(moved, following, active)
    expected = advanced(prompts[order], rows[np.asarray(order)])
    np.testing.assert_array_equal(np.asarray(stepped.logits), np.asarray(expected.logits))
    # The rows' adapters change what they compute: the base row's prompt under the first adapter differs.
    under = advanced(prompts[order], np.asarray([0, 0, 0, 1]))
    assert not np.array_equal(np.asarray(under.logits[0]), np.asarray(stepped.logits[0]))
