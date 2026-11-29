"""A served request draws what the same request draws alone.

The server keeps a resident cache and moves rows in and out of it, so the
checks are that no row sees another row's state: a batch of mixed lengths
and budgets, a row admitted while others run, a slot reused after its row
left, a queue longer than the slots, and a request too large for the cache.
"""

import contextlib
import dataclasses
import functools
import itertools
import threading

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import float64_held
from flax import linen as nn
from jax.experimental import checkify
from map_judge import marked_seeds
from model_support import Digits, attending, compiled_apply, decoder, serving_task as task
from reference_error import as_given, assert_as_exact, dew_path
from serving_support import (
    Served,
    assert_same_draws,
    assert_same_generation,
    assert_served_as_exact,
    assert_served_through_its_cache_as_exact,
    assert_served_to_the_bit,
    stacked_runs,
)
from sharded import assert_sharded
from steady_state import guarded, steady_state
from tool_policy import ToolPolicy

from dew.inference import RunProcessor, TextGeneration
from dew.inference.banks import HeldBanks
from dew.inference.loading import place
from dew.inference.serving import DenseKV, PagedKV, Server
from dew.interop.decoder_parts import decoder_axes
from dew.mesh import BATCH_AXES
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.inputs import MixerCall
from dew.nn.kv_cache import POOLED, KVCache, leaf_name, row_axis
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import CausalSelfAttention
from dew.nn.sharding import boxed
from dew.sampling import Sampling, Speculative
from dew.training import Layout, MeshSpec

VOCAB = 13
EOS = 12
PROMPTS = ["12", "5", "1234567", "98", "321"]
BUDGETS = [5, 9, 3, 12, 7]
MESH_SEEDS = 16
"""The mesh server's declared seeds for check 1 (`assert_as_exact`), sized by `seeds_for` (2026-10-21,
on armada: 16 for each of the three meshes)."""
MIXED_STEP_SEEDS, ADAPTER_SET_SEEDS, ADAPTED_LAYERS_SEEDS = 256, 256, 8
"""The declared seeds of the mixed step's two sites, the served adapter set's two and the adapter set over
different layers', each sized paired by `seeds_for` on armada's CPUs (2026-11-12, eg-serving-sized at
eff3f59346b), where each run sized them again (46 to 114 s a site)."""


def test_a_server_draws_at_its_tasks_progress_and_at_each_version_it_loads():
    """A server built from a task that draws at a run's progress (a DEX decoder half way through its
    anneal, `TextGeneration.progress`) draws as the task does, and reloaded at another version's
    (`Server.reload`, as `NativeRolloutServer.load` reloads it) as the task at that progress does; one
    built at the run's end serves that end, refusing a run's progress, and a rollout server, which loads
    each run version at its progress, refuses it (ledger 2695)."""
    from dew.inference.rollouts import NativeRolloutServer
    from dew.nn.dex import DifferentialExtension
    from dew.nn.progress import END, Progress

    model = decoder().clone(max_seq_len=128).with_dex(DifferentialExtension(((0, (0, 1)),), anneal_steps=10))
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))

    def at(updates: int | None) -> TextGeneration:
        progress = END if updates is None else Progress(jnp.asarray(updates, jnp.int32))
        return TextGeneration(model, params, RunProcessor(Digits()), sampling=task().sampling,
                              progress=progress)

    server = Server.from_task(at(5), slots=2, capacity=128)
    for actual, prompt in zip(server(PROMPTS[:2], 5, key=3), PROMPTS[:2], strict=True):
        assert_same_draws(actual, at(5)(prompt, 5, key=3))
    server.reload(params, Progress(jnp.asarray(1, jnp.int32)))
    for actual, prompt in zip(server(PROMPTS[:2], 5, key=3), PROMPTS[:2], strict=True):
        assert_same_draws(actual, at(1)(prompt, 5, key=3))
    assert not np.array_equal(at(5)(PROMPTS[0], 5, key=3).host().raw_log_probs,
                              at(1)(PROMPTS[0], 5, key=3).host().raw_log_probs)
    with pytest.raises(ValueError):
        Server.from_task(at(None), slots=2, capacity=128).reload(params, Progress(jnp.asarray(1, jnp.int32)))
    with pytest.raises(ValueError):
        NativeRolloutServer(Server.from_task(at(None), slots=2, capacity=128))


@pytest.mark.mesh(devices=2)
def test_a_meshless_server_draws_on_the_selected_default_device():
    """Weights and resident slots both follow a nonzero default device, so the server can compile
    its step, finish a request and release its slot there."""
    device = jax.local_devices()[1]
    with jax.default_device(device):
        served = task()
        server = Server.from_task(served, slots=1, capacity=128)
        result = server.submit("12", max_new_tokens=3, key=0)
        for _ in range(4):
            if result.done():
                break
            server.step()
        assert result.done()
        draw = result.result()
        assert int(draw.lengths[0]) > 0
        assert all(leaf.devices() == {device} for leaf in jax.tree.leaves(server.variables))
        assert all(leaf.devices() == {device} for leaf in jax.tree.leaves(server.cache))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("stack_scan", ["plain", "scanned"], indirect=True)
def test_a_server_over_split_rows_takes_its_projections_on_each_devices_rows(stack_scan):
    """A bf16 decoder served on a two-device mesh whose slots split its rows, its layers each its own or
    scanned as one stack, the GEMM template named and interpreted as an H100's: its projections take the
    template's launch on each device's own rows, each weight entering whole (`dew.nn.sharding.FORWARD`,
    traced under `placing`), as a trainer's step takes them per shard, and every request draws what it
    draws alone on one device: a served step traced under no placement left every product to the
    partitioner, which no launch takes."""
    from dew.nn.kernels import generation

    model = decoder().clone(dtype="bfloat16", emb_features=64, max_seq_len=128, num_layers=2)
    served = TextGeneration(model, nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))),
                            RunProcessor(Digits()), sampling=task().sampling)
    with boxed(decoder_axes(model)):
        placed = served.bind(place(served.variables, MeshSpec().build(jax.devices()[:2]),
                                   Layout(min_shard=1, tolerance=1.0)))
    with (generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"),
          generation.routes() as routes):
        _, tickets = served_alongside(placed, slots=2, admission=2)
        alone = [served(prompt, budget, key=index)
                 for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    assert any(route.choice is generation.Choice.GROUPED_MATMUL and route.kernel == "mosaic"
               for route in routes), routes
    for ticket, lone in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), lone)


@pytest.mark.mesh(devices=3)
def test_a_server_decoding_on_one_device_prefills_its_split_rows_through_each_devices_launch():
    """A bf16 decoder decoding on one device with no mesh, its prompts prefilled on two devices of their own
    whose rows split, the GEMM template named and interpreted as an H100's: the prefill's projections take
    the template's launch on each prefilling device's rows, each weight whole (`dew.nn.sharding.FORWARD`,
    which the prefill takes on its mesh whether or not the decode has one), and every request draws what
    it draws alone: an unmeshed server traced its prefill under no placement, whose chosen launch the
    partitioned rows refused."""
    from dew.nn.kernels import generation

    model = decoder().clone(dtype="bfloat16", emb_features=64, max_seq_len=128)
    served = TextGeneration(model, nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))),
                            RunProcessor(Digits()), sampling=task().sampling)
    placed = dataclasses.replace(served, variables=jax.device_put(served.variables, jax.devices()[0]))
    prefilling = MeshSpec().build(jax.devices()[1:3])
    # Prompts two at a time, each admission's rows split one a prefilling device: a lone row's admission
    # splits over none, which no launch takes whole on that mesh and the chosen kernel would refuse.
    requests = list(zip(PROMPTS[:4], BUDGETS[:4], strict=True))
    with (generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic")):
        server = Server.from_task(placed, slots=4, capacity=128, admission=2, prefill_mesh=prefilling)
        tickets = [server.submit(prompt, budget, key=index)
                   for index, (prompt, budget) in enumerate(requests)]
        server.run()
        alone = [served(prompt, budget, key=index) for index, (prompt, budget) in enumerate(requests)]
    for ticket, lone in zip(tickets, alone, strict=True):
        assert_same_draws(ticket.result(), lone)


@attending("xla")
def test_prepacked_queries_keys_and_values_preserve_attention_and_cache():
    """Biases, head norms, RoPE and the cached append still read the same projections."""
    with jax.enable_x64():
        model = CausalSelfAttention(MixerContext(emb_features=8, num_heads=2, num_kv_heads=1, head_dim=4,
                                                 max_seq_len=64, attention_bias=True,
                                                 dtype=jnp.float64))
        x = jnp.arange(32, dtype=jnp.float64).reshape(1, 4, 8) / 32
        variables = nn.unbox(model.init(jax.random.key(0), x))
        # Dyadic weights make the projection sums exact, so a different dot
        # width cannot hide a wrong slice behind a floating-point bound.
        for index, name in enumerate(("q_proj", "k_proj", "v_proj")):
            projection = variables["params"][name]
            projection["kernel"] = jnp.arange(projection["kernel"].size, dtype=jnp.float64).reshape(
                projection["kernel"].shape) / (128 * 2 ** index)
            projection["bias"] = jnp.arange(projection["bias"].size, dtype=jnp.float64) / 32
        packed = {**variables, "params": dict(variables["params"])}
        packed["params"]["qkv_proj"] = {
            name: jnp.concatenate([variables["params"][projection][name]
                                   for projection in ("q_proj", "k_proj", "v_proj")], axis=-1)
            for name in ("kernel", "bias")}
        for name in ("q_proj", "k_proj", "v_proj"):
            del packed["params"][name]
        applied = jax.jit(lambda weights: model.apply(weights, x, MixerCall(decode=True), mutable=["cache"]))
        expected, cache = applied(variables)
        actual, packed_cache = applied(packed)
        np.testing.assert_array_equal(actual, expected)
        for before, after in zip(jax.tree.leaves(cache), jax.tree.leaves(packed_cache), strict=True):
            np.testing.assert_array_equal(after, before)


@attending("xla")
def test_a_server_holds_its_weights_at_decoding_storage_and_reloads_into_it():
    """A server over a bf16 decoder's fp32 masters holds what a load at bf16
    storage holds, its head bias fp32, and a reload of trained fp32 weights
    casts them as a server over that load casts them: the two hold the same
    leaves and draw the same tokens."""
    from pathlib import Path

    from dew.interop import Pretrained

    masters, native = (Pretrained.load(Path(__file__).parent / "fixtures/hf/phi-tiny", dtype="bfloat16",
                                       max_seq_len=64, **storage)
                       for storage in ({}, {"param_dtype": "bfloat16"}))
    assert native.variables["params"]["head_bias"].dtype == jnp.float32
    sampling = Sampling(temperature=0, eos_token_ids=None)
    wide, narrow = (Server.from_task(source.text_generation(sampling=sampling), slots=2, capacity=32)
                    for source in (masters, native))

    def same(left, right):
        for (path, actual), expected in zip(jax.tree_util.tree_leaves_with_path(left), jax.tree.leaves(right),
                                            strict=True):
            assert actual.dtype == expected.dtype, path
            np.testing.assert_array_equal(actual, expected, err_msg=str(path))

    same(wide.variables, narrow.variables)
    trained = jax.tree.map(lambda leaf: leaf * 1.5, masters.variables)
    for server in (wide, narrow):
        server.reload(trained)
    same(wide.variables, narrow.variables)
    for actual, expected in zip(wide([[3, 4, 5]], 5, key=3), narrow([[3, 4, 5]], 5, key=3), strict=True):
        assert_same_generation(actual, expected)


def test_a_dropped_server_frees_its_weights_without_a_collection():
    """A server and its task, once their last references go, free their weights, the packed copy
    the server serves included, with the cyclic collector off: reading which projections the
    model packs binds it over the weights' shapes, since flax's bound tree is cyclic and, bound
    over the weights themselves, would keep them alive until a full collection."""
    import gc
    from collections import Counter

    def live() -> Counter:
        return Counter(tuple(array.shape) for array in jax.live_arrays())

    def serve() -> Counter:
        # Drawn under jit, as a run draws them: an eager `init` leaves its own cyclic scope
        # holding what it drew, which is flax's to drop, not the server's.
        model = decoder().clone(max_seq_len=128)
        init = jax.jit(lambda *args: nn.unbox(model.init(*args)))
        params = init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
        bound = TextGeneration(model, params, RunProcessor(Digits()),
                               sampling=Sampling(temperature=0, eos_token_ids=None))
        server = Server.from_task(bound, slots=2, capacity=128)
        server(["12", "34"], 3, key=0)
        return Counter(tuple(leaf.shape) for leaf in jax.tree.leaves(bound.variables))

    gc.collect()
    gc.disable()
    try:
        before = live()
        weights = serve()
        after = live()
    finally:
        gc.enable()
    kept = {shape: after[shape] - before[shape] for shape in weights if after[shape] > before[shape]}
    assert not kept, kept


def _host_loaded(dtype="float32"):
    from pathlib import Path

    from dew.interop import Pretrained

    loaded = Pretrained.load(Path(__file__).parent / "fixtures/hf/phi-tiny", dtype=dtype,
                             max_seq_len=64, on_host=True)
    assert all(isinstance(leaf, np.ndarray) for leaf in jax.tree.leaves(loaded.variables["params"]))
    return loaded.text_generation(sampling=Sampling(temperature=0, eos_token_ids=None))


def test_a_served_length_limit_truncates_a_request_as_a_direct_call_does():
    """A task whose criteria cut a request short at a length (`MaxNewTokens`) before its budget
    finishes it unterminated through a server, as the task's own call does, and a task that ends
    it on a criterion of its own finishes it terminated through both."""
    from dew.sampling import Sampling, decoding

    def at_two(state, tokens):
        return state.step >= 2

    prompt = np.asarray([1, 2, 3], np.int32)
    for stopping, terminated in (((decoding.MaxNewTokens(2),), False), ((at_two,), True)):
        bound = task(Sampling(temperature=0, eos_token_ids=None, stopping=stopping))
        direct = bound(prompt[None], 8, key=0)
        server = Server.from_task(bound, slots=2, capacity=32)
        ticket = server.submit(prompt, 8, key=0)
        server.run()
        served = ticket.result()
        assert direct.lengths.tolist() == served.lengths.tolist() == [2]
        assert direct.terminated.tolist() == served.terminated.tolist() == [terminated]


@attending("xla")
def test_a_server_over_loaded_weights_places_them_once():
    """`Pretrained.load(on_host=True)` returns its weights in host memory, which a task keeps as given
    and places on the device once, at its first generation, as decoding reads them (`resident`); a server over
    the task serves that same device copy. Decode steps after a request's admission move nothing
    from the host, and the server draws the task's tokens."""
    bound = _host_loaded()
    server = Server.from_task(bound, slots=2, capacity=32)
    assert all(isinstance(leaf, np.ndarray) for leaf in jax.tree.leaves(bound.variables["params"]))
    for placed, served in zip(jax.tree.leaves(bound.placed), jax.tree.leaves(server.variables), strict=True):
        assert isinstance(placed, jax.Array) and placed is served
    prompt = np.asarray([1, 2, 3], np.int32)
    ticket = server.submit(prompt, 8, key=0)
    server.step()  # admits the request, whose rows move to the device
    with guarded():
        server.step()
        server.step()
    server.run()
    assert_same_draws(ticket.result(), bound(prompt[None], 8, key=0))


@attending("xla")
@pytest.mark.mesh(devices=2)
def test_a_task_places_loaded_weights_on_the_default_device_as_its_compute_reads_them():
    """A task over host weights places them where JAX's default device is, committed there, and
    in the storage decoding reads (`decoding_storage`), cast on the host: a bfloat16 load's float32
    masters reach the device as the host's own bfloat16 rounding of them, no float32 copy."""
    from dew.interop.weights import decoding_storage

    with jax.default_device(jax.devices()[1]):
        bound = _host_loaded("bfloat16")
        placed = bound.placed
    assert {leaf.devices().pop() for leaf in jax.tree.leaves(placed)} == {jax.devices()[1]}
    # Committed there, so a call made outside the context runs on them rather than moving them.
    assert all(leaf.committed for leaf in jax.tree.leaves(placed))
    from dew.nn.backbones.layer_names import stored_layers

    cast = decoding_storage(bound.model, bound.variables)
    # Each run held as its scan reads it (`resident`), read back on its layers.
    for leaf, host in zip(jax.tree.leaves(stored_layers(bound.model, placed)), jax.tree.leaves(cast),
                          strict=True):
        assert leaf.dtype == host.dtype
        np.testing.assert_array_equal(np.asarray(leaf), host)
    assert jnp.dtype(jnp.bfloat16) in {leaf.dtype for leaf in jax.tree.leaves(placed)}


def test_prepacked_serving_keeps_the_source_and_reloads_its_original_tree():
    """Serving holds the same weight bytes; reloading casts and repacks the trained tree."""
    from flax.core import freeze

    from dew.nn.projections import inference_projections

    bound = task(Sampling(temperature=0, eos_token_ids=None))
    source = jax.tree.map(np.asarray, bound.variables)
    packed_task = TextGeneration(bound.model, jax.device_put(inference_projections(bound.model, source)),
                                 bound.processor, sampling=bound.sampling)
    server = Server.from_task(packed_task, slots=2, capacity=128)
    before = server(["12", "34"], 5, key=3)
    assert sum(leaf.nbytes for leaf in jax.tree.leaves(server.variables)) == sum(
        leaf.nbytes for leaf in jax.tree.leaves(bound.variables))
    for original, saved in zip(jax.tree.leaves(bound.variables), jax.tree.leaves(source), strict=True):
        np.testing.assert_array_equal(original, saved)
    trained = jax.tree.map(lambda leaf: leaf * 1.5, bound.variables)
    server.reload(freeze(trained))
    served = server(["12", "34"], 5, key=3)
    assert any(not np.array_equal(old.host().raw_log_probs, new.host().raw_log_probs)
               for old, new in zip(before, served, strict=True))
    other = TextGeneration(bound.model, trained, bound.processor, sampling=bound.sampling)
    for prompt, actual in zip(("12", "34"), served, strict=True):
        assert_same_draws(actual, other(prompt, 5, key=3))
    fresh = Server.from_task(other, slots=2, capacity=128)
    for actual, expected in zip(served, fresh(["12", "34"], 5, key=3), strict=True):
        assert_same_generation(actual, expected)
    jax.jit(lambda weights: jax.tree.map(lambda leaf: leaf * 2, weights), donate_argnums=(0,))(trained)
    for actual, expected in zip(server(["12", "34"], 5, key=3), served, strict=True):
        assert_same_generation(actual, expected)
    for original, saved in zip(jax.tree.leaves(bound.variables), jax.tree.leaves(source), strict=True):
        np.testing.assert_array_equal(original, saved)


PACKED_SEEDS = {"kv_shared": 8, "k_eq_v": 8, "output_gate": 8}
"""Each case's declared draws of the packed layout against the plain one (check 1), sized by `seeds_for` on
armada."""


@attending("reference")
@pytest.mark.parametrize("case", ["kv_shared", "k_eq_v", "output_gate"])
def test_inference_projection_layout_preserves_special_attention_logits(case):
    """The inference layout of a decoder's projections (`inference_projections`, its projections packed)
    over a decoder that shares its last layer's keys and values, reads its values from its keys, or gates
    its attention's output: every logit on par with the plain layout's from the plain model in float64
    (check 1, two layouts of one model's weights), the logits whole and each a leaf of its own, over drawn
    weights and tokens."""
    from model_support import float64_twin

    from dew.nn.projections import inference_projections

    model = CausalTransformer(
        vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, num_kv_heads=1, head_dim=8,
        mlp_features=32, max_seq_len=64,
        kv_shared_layers=(1,) if case == "kv_shared" else None, attention_k_eq_v=case == "k_eq_v",
        v_norm=case == "k_eq_v", output_gate=case == "output_gate")
    init = jax.jit(lambda key, tokens: nn.unbox(model.init(key, tokens)))

    def draw(seed):
        """A seed's weights, their inference layout, packed once as a server packs them, and tokens."""
        tokens = jax.random.randint(jax.random.fold_in(jax.random.key(5), seed), (2, 8), 0, VOCAB)
        variables = init(jax.random.fold_in(jax.random.key(13), seed), tokens)
        return variables, inference_projections(model, variables), tokens

    def logits(module, variables, tokens):
        """The logits, whole and each logit a leaf of its own, so no other logit's rounding error buys
        budget for one wrong logit's."""
        out = module.apply(variables, tokens)
        return {"logits": out, "each": tuple(out.reshape(-1))}

    wide = float64_twin(model)
    assert_as_exact(lambda variables, packed, tokens: logits(model, packed, tokens),
                    dew_path(lambda variables, packed, tokens: logits(model, variables, tokens)), draw,
                    f"{case} packed projections", seeds=PACKED_SEEDS[case],
                    truth_fn=lambda variables, packed, tokens: logits(wide, variables, tokens))


@pytest.mark.parametrize("decode_steps", [1, 4])
def test_mixed_lengths_and_budgets_submitted_together_draw_what_each_draws_alone(decode_steps):
    """Five prompts of different widths and budgets, greedy, one seed per
    row: the texts are byte-identical to the one-row task calls, and so is
    everything else the generation carries. With four iterations a call,
    rows end inside a call and wait for the next one's admission."""
    bound = task()
    alone = [bound(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    assert len({generation.text for generation in alone}) == len(alone)
    server = Server.from_task(bound, slots=4, capacity=128, admission=2, decode_steps=decode_steps)
    tickets = [server.submit(prompt, budget, key=index)
               for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    server.run()
    served = [ticket.result() for ticket in tickets]
    assert [generation.text for generation in served] == [generation.text for generation in alone]
    for mine, theirs in zip(served, alone, strict=True):
        assert_same_draws(mine, theirs)
    assert all(ticket.admitted is not None and ticket.finished is not None for ticket in tickets)


def test_a_server_compiles_its_decoding_step_once_and_each_admission_width_once():
    """What a server's calls pay in compiles: its decoding step is compiled before its first call ends and
    never again, so a call of a width the server has met, and every decode-only step, compiles nothing,
    and each admission width it meets costs at most one compile, the widths 1, 2, 4 and 8 at most four
    beside what building it paid. How many programs building it and a first call compile is the server's
    own arrangement and not held."""
    from dew.telemetry.compiles import Compiles

    widths = (1, 2, 4, 8)
    with Compiles("_stepped") as compiled:
        server = Server.from_task(task(), slots=8, capacity=128, admission=8)
        built = compiled.count
        for width in widths:
            server([PROMPTS[0]] * width, 12, key=0)
        first = compiled.count
        assert first - built <= len(widths), "each admission width compiles at most once"
        for width in widths:
            server([PROMPTS[0]] * width, 12, key=1)
        assert compiled.count == first, "a met width, and its decode-only steps, compile nothing again"


def test_host_task_and_server_preserve_nonzero_lora_branches():
    from dew.lora import LoRA

    bound = task(Sampling(temperature=0, eos_token_ids=None))
    adapter = LoRA(rank=2, modules=("q_proj", "gate_proj")).apply(bound.model, bound.variables, key=17)
    trained = jax.tree_util.tree_map_with_path(
        lambda path, leaf: leaf + jax.random.normal(jax.random.key(29), leaf.shape) * .25
        if getattr(path[-1], "key", None) == "lora_B" else leaf, adapter.variables)
    model = adapter.model
    unplaced = TextGeneration(model, jax.tree.map(np.asarray, trained), bound.processor,
                             sampling=bound.sampling)
    placed = TextGeneration(model, trained, bound.processor, sampling=bound.sampling)
    expected = placed("12", 6, key=3)
    assert not np.array_equal(expected.host().raw_log_probs, bound("12", 6, key=3).host().raw_log_probs)
    assert_same_generation(unplaced("12", 6, key=3), expected)
    served = Server.from_task(unplaced, slots=2, capacity=128)
    assert_same_draws(served(["12"], 6, key=3)[0], expected)


def test_reload_normalizes_source_precision_before_concatenating_projections():
    """A float64 value just above an FP16 midpoint must not double-round through FP32; the host weights are
    placed once, by the reload's own placement, no implicit transfer among it (row 10822)."""
    from dew.nn.projections import inference_projections

    bound = task(Sampling(temperature=0, eos_token_ids=None))
    source = jax.tree.map(lambda leaf: np.asarray(leaf, dtype=np.float16), bound.variables)
    host = TextGeneration(bound.model, jax.device_put(inference_projections(bound.model, source)),
                          bound.processor, sampling=bound.sampling)
    server = Server.from_task(host, slots=2, capacity=128)
    incoming = jax.tree.map(lambda leaf: np.asarray(leaf, np.float64), source)
    kernel = incoming["params"]["layers_0"]["self_attn"]["q_proj"]["kernel"]
    kernel[0, 0] = np.nextafter(1.00048828125, np.inf)
    with jax.transfer_guard_host_to_device("disallow"):
        server.reload(incoming)
    packed = server.variables["params"]["layers_0"]["self_attn"]["qkv_proj"]["kernel"]
    assert float(np.asarray(packed)[0, 0]) == 1.0009765625
    normalized = jax.tree.map(lambda leaf: np.asarray(leaf, dtype=np.float16), incoming)
    other = TextGeneration(bound.model, jax.tree.map(jnp.asarray, normalized), bound.processor,
                           sampling=bound.sampling)
    assert_same_draws(server(["12"], 5, key=3)[0], other("12", 5, key=3))


@pytest.mark.parametrize("dtype", ["int8", "fp8"])
def test_quantized_weights_serve_the_same_greedy_text_as_the_task(dtype):
    from dew.quantization import Quantization

    pytest.importorskip("qwix")
    bound = task().quantized(Quantization(dtype=dtype, weight_only=True))
    server = Server.from_task(bound, slots=2, capacity=128)
    prompts = ["12", "567"]
    served = server(prompts, 4, key=3)
    alone = [bound(prompt, 4, key=3) for prompt in prompts]
    assert [result.text for result in served] == [result.text for result in alone]
    for result, expected in zip(served, alone, strict=True):
        assert_same_draws(result, expected)


def test_a_sampled_request_keeps_its_own_draws():
    """A served row's key is the request key folded by row zero, which is
    what a one-row task call folds, so a sampled request draws the same
    tokens alone and served, and a batch call folds by row as a batched
    task call does."""
    bound = task(Sampling(temperature=1.0, top_k=5, eos_token_ids=EOS))
    server = Server.from_task(bound, slots=3, capacity=128)
    tickets = [server.submit(prompt, budget, key=index)
               for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    server.run()
    for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
        assert_same_draws(tickets[index].result(), bound(prompt, budget, key=index))
    batched = bound(PROMPTS, 6, key=3)
    served = server(PROMPTS, 6, key=3)
    assert tuple(generation.text[0] for generation in served) == batched.text
    rows = batched.host()
    for index, generation in enumerate(served):
        mine = generation.host()
        np.testing.assert_array_equal(mine.tokens[0, generation.prompt_width:],
                                      rows.tokens[index, batched.prompt_width:])
        np.testing.assert_array_equal(mine.lengths[0], rows.lengths[index])


def test_a_request_of_several_continuations_draws_each_as_the_task_does():
    """A task drawing `n` continuations of a prompt serves each prompt as `n` rows (`Server.n`),
    continuation `c` past the first its key folded by `c` as a task call's is (`continuation_keys`): a
    prompt's ticket gathers its continuations in order, each the tokens the task's `n`-continuation call
    draws for it, and the first continuation the draw a one-continuation request makes."""
    from dataclasses import replace

    bound = replace(task(Sampling(temperature=1.0, top_k=5, eos_token_ids=EOS)), n=3)
    server = Server.from_task(bound, slots=4, capacity=128)
    served = server(PROMPTS, 6, key=3)
    called = bound(PROMPTS, 6, key=3).host()
    assert len(served) == len(PROMPTS)
    for index, generation in enumerate(served):
        mine = generation.host()
        assert mine.tokens.shape[0] == 3
        rows = slice(3 * index, 3 * index + 3)
        np.testing.assert_array_equal(mine.tokens[:, generation.prompt_width:],
                                      called.tokens[rows, called.prompt_width:])
        np.testing.assert_array_equal(mine.lengths, called.lengths[rows])
    single = Server.from_task(replace(bound, n=1), slots=4, capacity=128)(PROMPTS, 6, key=3)
    for gathered, alone in zip(served, single, strict=True):
        np.testing.assert_array_equal(gathered.host().tokens[:1], alone.host().tokens)


def test_a_request_of_several_continuations_keeps_its_tickets_contract():
    """A request drawing three continuations on one slot is one ticket, as any request's is: claimed when
    its first continuation is seated, so it can no longer be cancelled though two still wait; its
    admission and first token stamped when they happen, so each read of its streamed tokens sees its
    first token's time; settled once, with every continuation's row. A request cancelled while all its
    continuations wait never takes the slot."""
    from dataclasses import replace

    bound = replace(task(Sampling(temperature=1.0, top_k=5, eos_token_ids=EOS)), n=3)
    server = Server.from_task(bound, slots=1, capacity=128)
    seen = []
    ticket = server.submit(PROMPTS[0], 4, key=0)
    ticket.add_tokens_callback(lambda held: seen.append(held.first is not None))
    waiting = server.submit(PROMPTS[1], 4, key=1)
    server.step()
    assert ticket.admitted is not None
    assert not ticket.cancel()
    assert waiting.cancel()
    for _ in range(64):
        if not (server.queued or server.occupancy):
            break
        server.step()
    assert seen and all(seen)
    assert ticket.result().host().tokens.shape[0] == 3
    assert waiting.cancelled()


def test_a_failure_after_a_cancelled_requests_dropped_continuations_settles_every_other_request():
    """A request of three continuations cancelled while it waits is dropped by a step, each continuation,
    none taking the one slot, which the next request takes; then the server failing: the dropped request
    stays cancelled, told once, another cancelled one never seated is told, and the running and waiting
    requests settle with the failure."""
    from dataclasses import replace

    server = Server.from_task(replace(task(), n=3), slots=1, capacity=128)
    dropping = server.submit(PROMPTS[0], 4, key=0)
    assert dropping.cancel()
    running = server.submit(PROMPTS[1], 4, key=1)
    never = server.submit(PROMPTS[2], 4, key=2)
    waiting = server.submit(PROMPTS[3], 4, key=3)
    server.step()
    assert running.running()
    assert never.cancel()
    failure = RuntimeError("the serving thread stopped")
    server.fail(failure)
    assert dropping.cancelled() and never.cancelled()
    assert running.exception() is failure and waiting.exception() is failure


def test_submission_keeps_device_keys_on_device_until_admission():
    """A request can queue its key without waiting for a copy to the host.

    The request still draws the same sampled tokens and likelihoods once it
    is admitted; only the host-side preparation's synchronization changes.
    """
    bound = task(Sampling(temperature=1.0, top_k=5, eos_token_ids=None))
    key = jax.random.key(7)
    prompt = np.asarray([1, 2, 3], np.int32)
    server = Server.from_task(bound, slots=2, capacity=128, admission=2)
    with guarded(allow=("host_to_device",)):
        ticket = server.submit(prompt, 5, key=key)
    server.run()
    assert_same_draws(ticket.result(), bound(prompt[None], 5, key=key))


def test_a_request_keyed_by_another_prng_implementation_is_refused_before_it_queues():
    """A server makes each admission's keys with the default PRNG implementation, so a key of
    another one (rbg) is refused at submission, before anything queues, and a request beside it
    draws the sampled tokens and likelihoods the one-row task draws."""
    bound = task(Sampling(temperature=1.0, top_k=5, eos_token_ids=None))
    prompt = np.asarray([1, 2, 3], np.int32)
    server = Server.from_task(bound, slots=2, capacity=128, admission=2)
    with pytest.raises(ValueError):
        server.submit(prompt, 5, key=jax.random.key(7, impl="rbg"))
    ticket = server.submit(prompt, 5, key=3)
    server.run()
    assert_same_draws(ticket.result(), bound(prompt[None], 5, key=3))


@pytest.mark.parametrize("seed", [7, 2**31, -1, 2**40 + 3])
def test_a_request_with_an_integer_seed_launches_nothing_until_admission(seed):
    """Submitting with an integer seed moves nothing to the device, not even
    the seed: the admission's program makes the key (`_row_keys`), whose bits
    are an eager `jax.random.key(seed)`'s, wrapped where the seed overflows
    32 bits as eager keys wrap it. The request draws the sampled tokens and
    likelihoods the one-row task draws with that seed."""
    bound = task(Sampling(temperature=1.0, top_k=5, eos_token_ids=None))
    prompt = np.asarray([1, 2, 3], np.int32)
    server = Server.from_task(bound, slots=2, capacity=128, admission=2)
    with guarded():
        ticket = server.submit(prompt, 5, key=seed)
    server.run()
    assert_same_draws(ticket.result(), bound(prompt[None], 5, key=seed))


def test_repeated_requests_reuse_their_programs_and_read_back_only_results():
    """Text requests of one bucket after the first run the program it
    compiled, and the host waits on nothing but what a request asks for:
    the device check it raises from and the result. A request's own inputs
    reach the device as it arrives, so only reads are held (`steady_state`).
    A prompt that went to the device and came back for validation, or a
    recompile per request, fails it."""
    bound = task()
    keys = [jax.random.key(index) for index in range(4)]
    bound("12", 6, key=keys[0])
    with steady_state(allow=("host_to_device",)):
        drawn = [bound(prompt, 6, key=key) for prompt, key in zip(["34", "56", "78"], keys[1:], strict=True)]
    assert [generation.tokens.shape for generation in drawn] == [(1, 8)] * 3


def test_a_server_round_after_the_first_reuses_its_programs_and_reads_once_a_step():
    """A second round of the same requests runs the programs the first
    compiled, and each step's one read is the explicit copy of the drawn
    tokens the admission works from (`steady_state`). Token rows, which the
    server keeps on the host until it admits them."""
    server = Server.from_task(task(), slots=4, capacity=128, admission=2, decode_steps=4)
    rounds = [[jax.random.key(10 * round + index) for index in range(len(PROMPTS))] for round in range(2)]
    rows = [np.asarray(Digits().encode(prompt), np.int32) for prompt in PROMPTS]

    def served(keys):
        tickets = [server.submit(prompt, budget, key=key)
                   for prompt, budget, key in zip(rows, BUDGETS, keys, strict=True)]
        server.run()
        return [ticket.result() for ticket in tickets]

    first = served(rounds[0])
    with steady_state(allow=("host_to_device",)):
        second = served(rounds[1])
    for mine, theirs in zip(second, first, strict=True):
        np.testing.assert_array_equal(mine.host().tokens, theirs.host().tokens)


@pytest.mark.parametrize("decode_steps", [1, 4])
def test_a_step_whose_draw_has_no_distribution_stops_the_server(decode_steps):
    """A bigram policy that draws 5 after every id but 5, after which every score is 3e38, which
    a temperature of 0.5 doubles past float32's range: the step after the first draw has no
    distribution to draw from, which the device checks. The server raises that check and stops,
    whether the failing step is a call of its own or a later step of the call that admitted the
    row."""
    vocab = 16

    def logits():
        table = np.full((vocab, vocab), -3e38, np.float32)
        table[:, 5] = 0.0
        table[5] = 3e38
        return table

    model = ToolPolicy(vocab_size=vocab, max_seq_len=64, logits=logits)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 1), jnp.int32)))
    bound = TextGeneration(model, params, None, sampling=Sampling(temperature=0.5, eos_token_ids=None))
    server = Server.from_task(bound, slots=2, capacity=64, decode_steps=decode_steps)
    server.submit(np.asarray([1, 2, 3], np.int32), 4, key=0)
    with pytest.raises(checkify.JaxRuntimeError):
        server.run()
    with pytest.raises(RuntimeError):
        server.step()


def test_a_request_admitted_mid_flight_draws_what_it_draws_alone():
    bound = task()
    server = Server.from_task(bound, slots=4, capacity=128, admission=2)
    first = server.submit(PROMPTS[0], 12, key=0)
    for _ in range(3):
        server.step()
    assert server.occupancy == 1
    later = server.submit(PROMPTS[3], 12, key=3)
    server.run()
    assert later.result().text == bound(PROMPTS[3], 12, key=3).text
    assert first.result().text == bound(PROMPTS[0], 12, key=0).text


def stored(cache):
    """The slot buffers' device addresses (the keys', the values' and the
    keys' documents'): the leaves a step updates in place. The cursor and
    validity vectors are recomputed whole each step, and XLA is free to
    give those a fresh buffer."""
    return [leaf.unsafe_buffer_pointer() for leaf in jax.tree.leaves(cache) if leaf.ndim >= 3]


def test_a_slot_is_reused_over_the_same_cache():
    """The cache is one allocation for the server's life: the step donates
    it, so its key and value buffers are updated in place, and a row that
    finishes gives its slot to the next request. The capacity is wider
    than the prompt bucket, so a reused slot keeps its former occupant's
    keys past the new prompt, hidden by the validity the admission wrote."""
    bound = task()
    server = Server.from_task(bound, slots=2, capacity=128, admission=1)
    before = stored(server.cache)
    assert before
    shapes = [leaf.shape for leaf in jax.tree.leaves(server.cache)]
    assert all(shape[0] == 2 for shape in shapes)
    short = server.submit("12", 2, key=0)
    long = server.submit("5", 9, key=1)
    peak = 0
    seen_drop = False
    while not long.done():
        server.step()
        peak = max(peak, server.occupancy)
        if short.done() and not long.done():
            seen_drop = seen_drop or server.occupancy == 1
    server.run()
    assert peak == 2 and seen_drop
    assert server.occupancy == 0
    third = server.submit("98", 3, key=2)
    server.run()
    assert third.result().text == bound("98", 3, key=2).text
    fourth = server.submit("1234567", 40, key=3)
    server.run()
    assert fourth.result().text == bound("1234567", 40, key=3).text
    fifth = server.submit("5", 40, key=4)
    server.run()
    assert fifth.result().text == bound("5", 40, key=4).text
    assert stored(server.cache) == before
    assert [leaf.shape for leaf in jax.tree.leaves(server.cache)] == shapes


def test_more_requests_than_slots_queue_and_all_complete():
    bound = task()
    server = Server.from_task(bound, slots=2, capacity=128, admission=2)
    prompts = PROMPTS * 2
    budgets = BUDGETS * 2
    tickets = [server.submit(prompt, budget, key=index)
               for index, (prompt, budget) in enumerate(zip(prompts, budgets, strict=True))]
    assert server.queued == len(tickets)
    server.run()
    assert server.queued == 0 and server.occupancy == 0
    for index, (prompt, budget) in enumerate(zip(prompts, budgets, strict=True)):
        assert tickets[index].result().text == bound(prompt, budget, key=index).text
    assert all(ticket.admitted is not None and ticket.admitted >= ticket.submitted for ticket in tickets)


@pytest.mark.parametrize("options", [{}, {"cache": PagedKV(page_size=16, pages=12)}],
                         ids=["dense", "paged"])
def test_requests_submitted_while_another_thread_steps_are_served_in_order(options):
    """A thread submits while another steps the server: each request is
    served as the task serves it alone, admitted no earlier than it was
    submitted and no earlier than any request submitted before it."""
    bound = task()
    server = Server.from_task(bound, slots=2, capacity=128, admission=2, **options)
    prompts, budgets = PROMPTS * 3, BUDGETS * 3
    tickets, submitted = [], threading.Event()

    def submit():
        for index, (prompt, budget) in enumerate(zip(prompts, budgets, strict=True)):
            tickets.append(server.submit(prompt, budget, key=index))
        submitted.set()

    submitter = threading.Thread(target=submit)
    submitter.start()
    while not submitted.is_set() or server.queued or server.occupancy:
        server.step()
    submitter.join()
    server.run()
    for index, (prompt, budget) in enumerate(zip(prompts, budgets, strict=True)):
        assert tickets[index].result().text == bound(prompt, budget, key=index).text
    assert all(ticket.admitted >= ticket.submitted for ticket in tickets)
    assert all(before.admitted <= after.admitted for before, after in itertools.pairwise(tickets))


def test_a_prompt_past_the_bucket_under_the_capacity_is_served_as_the_task_serves_it():
    """A capacity of 384 is no power of two, and a 300-token prompt's
    prefill bucket is 512: the prefill is bounded by the capacity, so the
    server draws what the task draws alone, where a 512-wide prefill did
    not fit the 384-slot rows."""
    bound = task(capacity=512)
    prompt = "".join(str(1 + index % 9) for index in range(300))
    server = Server.from_task(bound, slots=2, capacity=384)
    ticket = server.submit(prompt, 50, key=0)
    server.run()
    assert_same_draws(ticket.result(), bound(prompt, 50, key=0))


@pytest.mark.parametrize("options", [{}, {"cache": PagedKV(page_size=16, pages=12)}],
                         ids=["dense", "paged"])
def test_a_multimodal_model_serves_over_its_language_models_cache(options):
    """A wrapper that conditions its language model on images, as Qwen3.5 and Gemma 3 load,
    holds its cache in that language model, whose layout a server replaces through the wrapper
    (`Layered.with_kv_cache`), dense or paged: every served row of a text prompt is the greedy
    continuation a fresh full forward gives at each token, and the lone task call's."""
    from model_support import greedy_walk
    from tiny_models import build_model, tiny_inputs

    model = build_model("multimodal_transformer", dtype="float32").with_cache_capacity(128)
    args, fields = tiny_inputs("multimodal_transformer", jax.random.key(0))
    params = nn.unbox(model.init(jax.random.key(1), *args, **fields))
    bound = TextGeneration(model, params, RunProcessor(Digits()), sampling=Sampling(temperature=0))
    alone = [bound(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    _, tickets = served_alongside(bound, **options)
    for ticket, lone, prompt, budget in zip(tickets, [*alone, alone[2]], [*PROMPTS, PROMPTS[2]],
                                            [*BUDGETS, BUDGETS[2]], strict=True):
        served = ticket.result()
        assert_same_draws(served, lone)
        ids = np.asarray([Digits().encode(prompt)], np.int32)
        # A generation's tokens are the prompt and its continuation.
        walked = greedy_walk(model, params, ids, budget)
        np.testing.assert_array_equal(served.host().tokens[:, :walked.shape[1]], walked)


DELTA_NET = {"linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 6,
             "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4}
"""`hybrid_model`'s gated delta net's fields."""

THIN_DELTA_NET = {"linear_num_key_heads": 1, "linear_num_value_heads": 1, "linear_key_head_dim": 4,
                  "linear_value_head_dim": 4, "linear_conv_kernel_dim": 2}
"""A delta net of one 4-by-4 value head and a two-tap convolution: a row state of 224 bytes, under half
a page of four tokens' keys (512 bytes, beside their values' bounds), so a host tier holds more states than
pages."""


def hybrid_model(vocab_size: int = VOCAB, width: int = 16, delta_net: dict = DELTA_NET) -> CausalTransformer:
    """Qwen3.5's stack at toy size: two gated-delta-net layers (`delta_net`'s fields), whose recurrent
    memory and conv tail are each row's own state, and one full-attention layer, whose keys a paged server
    pages."""
    return CausalTransformer(
        vocab_size=vocab_size, emb_features=width, num_layers=3, num_heads=2, num_kv_heads=2, head_dim=8,
        mlp_features=2 * width, max_seq_len=128, dtype="float32",
        layer_types=("linear_attention",) * 2 + ("full_attention",),
        kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": delta_net}}})


def parallel_hybrid_model(vocab_size: int = VOCAB, width: int = 16) -> CausalTransformer:
    """Falcon-H1's stack at toy size: every layer Mamba-2 beside attention on one norm
    (`dew.nn.mixers.parallel`), each branch scaled in and out, the Mamba-2 branch's state and conv tail
    each row's own and the attention branch's keys a paged server's pages."""
    return CausalTransformer(
        vocab_size=vocab_size, emb_features=width, num_layers=2, num_heads=2, num_kv_heads=2, head_dim=8,
        mlp_features=2 * width, max_seq_len=128, dtype="float32",
        mixer={"class": "parallel", "fields": {"branches": [
            {"name": "mamba", "input_multiplier": 1.3, "output_multiplier": 0.7,
             "mixer": {"class": "mamba2", "fields": {"num_heads": 4, "head_dim": 8, "state_size": 8,
                                                     "n_groups": 1, "chunk_size": 4}}},
            {"name": "attention", "input_multiplier": 0.8, "output_multiplier": 0.6,
             "mixer": {"class": "attention", "fields": {}}}]}})


def hybrid_task(stack=hybrid_model):
    """A hybrid `stack`'s greedy task (`hybrid_model`'s by default), over drawn weights."""
    model = stack()
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    return TextGeneration(model, params, RunProcessor(Digits()),
                          sampling=Sampling(temperature=0, eos_token_ids=EOS))


@pytest.mark.parametrize("stack", [hybrid_model, parallel_hybrid_model], ids=["layered", "parallel"])
@pytest.mark.parametrize("options", [
    {}, {"cache": PagedKV(page_size=4, pages=64)},
    {"cache": PagedKV(page_size=4, pages=64), "chunk": 3},
], ids=["dense", "paged", "paged-chunked"])
def test_a_hybrid_stack_serves_each_rows_own_state_beside_its_pages(options, stack):
    """A paged server keeps the attention layer's keys in its pool and each row's recurrent state
    in the row's slot: a row starts from a fresh state, wherever a former occupant left its own,
    and a prompt prefilled three tokens a step continues the state its earlier pieces left. Every
    row is the lone task call's. A parallel hybrid's layers (Falcon-H1's, `parallel_hybrid_model`)
    hold both in each layer, beside each other."""
    bound = hybrid_task(stack)
    alone = [bound(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    _, tickets = served_alongside(bound, **options)
    for ticket, lone in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), lone)


def periodic_hybrid_model(vocab_size: int = VOCAB, width: int = 16) -> CausalTransformer:
    """`LM_HYBRID`'s pattern at toy size, two periods of three gated delta nets to an attention layer, which
    a scanned stack runs as one periodic run (`decoder_stages.one_stage_runs`)."""
    return CausalTransformer(
        vocab_size=vocab_size, emb_features=width, num_layers=8, num_heads=2, num_kv_heads=2, head_dim=8,
        mlp_features=2 * width, max_seq_len=64, dtype="float32",
        layer_types=(("linear_attention",) * 3 + ("full_attention",)) * 2,
        kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": DELTA_NET}}})


def test_a_resident_hybrid_decode_step_stacks_no_run_of_its_weights_or_states():
    """A scanned decode step over a task's resident store and the cache its holders open reads each run's
    weights and states where they lie: no concatenate of the step makes a run's bank, a layer's leaf
    stacked over the run's repeats, where over a store held a layer at a time each step stacked every run's
    weights and states into its bank and cut the states apart after (row 14219: 47 concatenates at
    `LM_HYBRID`'s first eight layers)."""
    model = periodic_hybrid_model()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((4, 1), jnp.int32)))
    assert not (stacked := stacked_runs(model, variables, 4)), stacked


@pytest.mark.parametrize("stack", [hybrid_model, periodic_hybrid_model], ids=["runs", "periodic"])
def test_a_tasks_resident_store_draws_scanned_what_it_draws_unrolled(stack):
    """A task's one resident store, its runs held as its scan reads them, draws under the scan what the
    stack run unrolled draws over it, its runs cut onto their layers (`off_stages`); a call over it packs no
    projection of a run in its program, its projections packed in its banks."""
    from dew.nn.kernels import generation
    from dew.nn.projections import pending

    bound = hybrid_task(stack)
    scanned = [bound(prompt, budget, key=index)
               for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    assert not [group for group in pending(bound.model, bound.placed) if "stages" in group.path]
    with generation.chosen(layer_scan="plain"):
        for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
            assert_same_draws(bound(prompt, budget, key=index), scanned[index])


def attention_stack() -> CausalTransformer:
    """Four like attention layers at toy size, which a scanned stack runs as one run, their attention's
    and their MLP's projections in groups (`ProjectionGroup`)."""
    return CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=4, num_heads=2, num_kv_heads=2,
                             head_dim=8, mlp_features=32, max_seq_len=128, dtype="float32")


def alternately_quantized_stack() -> CausalTransformer:
    """`attention_stack` whose first and third layers read their queries' input through a checkpoint's FP8
    quantizer (`InputQuantization`): layers that differ by their scales alone, every other one, which a
    scanned stack runs as one run of period two (`StackView.layer_structures`)."""
    from dew.quantization import InputQuantization

    sites = tuple((f"layers_{index}/self_attn/q_proj", "fp8") for index in (0, 2))
    return InputQuantization(sites=sites).apply(attention_stack())


def test_layers_quantized_alternately_draw_scanned_what_they_draw_unrolled():
    """Layers that differ by an input quantization's scales alone, every other one, run scanned as one run of
    period two, which the scan reads in that period from a task's resident store stacked by it and from the
    layers as stored beside the cache its scan opens by it (`StackView.layer_structures`): each draws under
    the scan what the stack run unrolled draws."""
    from dew.nn.kernels import generation
    from dew.sampling.text import generate

    bound = hybrid_task(alternately_quantized_stack)

    def drawn() -> list:
        greedy = Sampling(temperature=0)
        return [*(bound(prompt, budget, key=index)
                  for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))),
                generate(bound.model, bound.variables, [[1, 2, 3, 4]], 6, key=0, sampling=greedy)]

    scanned = drawn()
    with generation.chosen(layer_scan="plain"):
        unrolled = drawn()
    for mine, theirs in zip(scanned, unrolled, strict=True):
        assert_same_draws(mine, theirs)


def test_a_generation_from_an_unpacked_one_stage_store_packs_its_runs_in_their_banks():
    """A generation over a store holding its runs stacked as one stage's scan reads them, unpacked (a
    one-stage `fit`'s state, `layer_names.scanned_store`'s), packs its runs' projection groups at their
    banks inside its call (`pending`, `packed_in_call`), the form `pending` compared, and draws what the
    same weights held a layer at a time draw."""
    from dew.nn.backbones.layer_names import scanned_store
    from dew.nn.projections import pending
    from dew.sampling.text import generate

    model = attention_stack()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    staged = scanned_store(model, variables)
    assert {group.path[0] for group in pending(model, staged)} == {"stages"}
    greedy = Sampling(temperature=0)
    assert_same_draws(generate(model, staged, [[1, 2, 3, 4]], 6, key=0, sampling=greedy),
                      generate(model, variables, [[1, 2, 3, 4]], 6, key=0, sampling=greedy))


def test_a_rule_quantizing_one_member_of_a_run_packs_no_group_of_its_bank():
    """A quantization whose rule selects a run's queries alone (`layers_[0-9_]+/self_attn/q_proj`) packs no
    QKV of the run where its store holds it stacked as its scan reads it, as where it holds the run a layer
    at a time, and packs its MLP's gate and up, which no rule selects: its rules read at each layer's own
    path, which they name, not at its bank's (`stages/...`), which none does
    (`projections._selected_alike`)."""
    pytest.importorskip("qwix")
    from dew.nn.backbones.layer_names import scanned_store
    from dew.nn.projections import pending
    from dew.quantization import Quantization

    model = Quantization(patterns=("layers_[0-9_]+/self_attn/q_proj",)).apply(attention_stack())
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    packed = [{group.packed for group in pending(model, store)}
              for store in (variables, scanned_store(model, variables))]
    assert packed == [{"gate_up_proj"}] * 2, packed


HYBRID_CACHE = PagedKV(page_size=4, pages=40, prefix_cache=True)
"""Full pages of 4 prompt tokens shared, a row's recurrent state kept beside them."""
HYBRID_SHARED = {"slots": 2, "capacity": 64, "cache": HYBRID_CACHE}
"""A paged server sharing full pages of 4 prompt tokens, its rows' recurrent state beside them."""


@dataclasses.dataclass(frozen=True)
class HybridSite:
    """A shared prefix site's model and draws: its declared seeds, sized paired by `seeds_for` on armada,
    its vocabulary and width, and the tokens each request draws. A site sized each run drew twice its
    count again as pilots, two thirds of its draws (evicted's 141 s, armada)."""

    seeds: int
    vocab: int = 256
    width: int = 16
    budget: int = 8


WIDE_HYBRID = HybridSite(vocab=512, width=64, budget=16, seeds=256)
"""The site of the requests whose repeats share the most: at 256 words, 16 wide and 8 draws, fp32 sums as
users' are (ledger 1698) leave their scores' paired ratio unresolved within 512 seeds, which 512 words, 64
wide and 16 draws a request resolve at 256 (armada, rows/1698-serving-hybrid)."""
NARROW_HYBRID, NARROW_HYBRID_TAILED = HybridSite(seeds=256), HybridSite(seeds=512)
"""The sites at 256 words, 16 wide and 8 draws, sized paired by `seeds_for` on armada (11-03, at
0fccb01d79): every-page's and restores-past-admission's resolve at 256, one-entry-booked-twice's at 512,
as evicted's did, which the every-page site's server now holds to the bit."""


EVERY_PAGE = {"cache": dataclasses.replace(HYBRID_CACHE, prefix_state_every=1)}
"""A state kept at every page of a shared prefix."""
FROM_THE_HOST = {"slots": 1, "cache": PagedKV(page_size=4, pages=6, prefix_cache=True, prefix_states=4,
                                                host_pages=8)}
"""One slot over a pool of six pages with a host tier of eight and a store of four states."""


@attending("reference")
@pytest.mark.parametrize("requests, options, hits, rounds, site", [
    ((Served(12), Served(12), Served(12, flipped=(9,)), Served(12, flipped=(1,)), Served(12),
      Served(12, flipped=(6,))), {}, (0, 8, 16, 16, 24, 24), None, WIDE_HYBRID),
    ((Served(12), Served(12), Served(12, flipped=(9,))), {"chunk": 3}, (0, 8, 16), None, WIDE_HYBRID),
    ((Served(12), Served(12, flipped=(6,))), EVERY_PAGE, (0, 4), None, NARROW_HYBRID),
    ((Served(12), Served(12), Served(12)), {"admission": 1}, (0, 16), (1, 2), NARROW_HYBRID),
    ((Served(12), Served(12, flipped=(0,)), Served(12)), FROM_THE_HOST, (0, 0, 8), None, NARROW_HYBRID)],
    ids=["by-default", "in-pieces", "every-page", "restores-past-admission", "from-the-host"])
# Each map task draws every case's seeds it holds: 64 a task took 832 s in train 86a8d6d97's CI, past its
# 651 s bound (row 12644); 16 a task holds a quarter of that.
@pytest.mark.check1_shards(seeds=256, per_task=16)
def test_a_hybrid_stack_reads_a_shared_prefix_with_the_state_its_prompt_left(requests, options, hits, rounds,
                                                                             site):
    """`assert_reads_a_shared_prefix`'s sites of 256 seeds, which CI draws in map tasks of 64: the default
    store's took 92 to 108 s in one task with its bundle on armada, its first task of 128 cold 115 s
    (ledger 3759)."""
    assert_reads_a_shared_prefix(requests, options, hits, rounds, site)


@attending("reference")
@pytest.mark.check1_shards(seeds=512, per_task=128)
def test_a_hybrid_stack_reads_a_shared_prefix_from_a_store_of_one_entry_booked_twice():
    """`assert_reads_a_shared_prefix`'s site of 512 seeds, which CI draws in map tasks of 128: two prompts
    admitted together into a store of one entry keep one state, the later booking's, which the next round's
    repeat of it reads; the other's row, with no entry to keep its state in, prefills in one piece, another
    sum than a row cut at its deepest page, so this site is no other's program and is sized itself."""
    assert_reads_a_shared_prefix((Served(12), Served(12, flipped=(1,)), Served(12), Served(12, flipped=(1,))),
                                 {"cache": dataclasses.replace(HYBRID_CACHE, prefix_states=1)}, (0, 8),
                                 (2, 2), NARROW_HYBRID_TAILED)


@pytest.mark.parametrize("requests, options, hits, sized, draws", [
    ((Served(12), Served(12, flipped=(1,)), Served(12)),
     {"cache": dataclasses.replace(HYBRID_CACHE, prefix_states=1)}, (0, 0, 0), EVERY_PAGE, 512),
    ((Served(9), Served(12, flipped=(0,)), Served(12, flipped=(0, 1)), Served(9)),
     {"slots": 1, "admission": 1,
      "cache": PagedKV(page_size=4, pages=8, prefix_cache=True, prefix_states=4, host_pages=1)},
     (0, 0, 0, 0), FROM_THE_HOST, 256),
    ((Served(9), Served(9, flipped=(0,)), Served(9)),
     {"slots": 1, "admission": 1,
      "cache": PagedKV(page_size=4, pages=8, prefix_cache=True, prefix_states=1, host_pages=6)},
     (0, 0, 8), FROM_THE_HOST, 256)],
    ids=["evicted", "from-one-host-slot", "a-state-from-the-host"])
def test_a_hybrid_stack_keeps_or_loses_a_prefixs_state_to_the_bit_of_a_sized_sites_server(
        requests, options, hits, sized, draws):
    """What a server keeps of a shared prefix changes none of a row's bits. A store of one entry evicts the
    first prompt's state for the next one's, so its repeat reads nothing and computes its row again; a tier
    of one host slot keeps one of a prompt's two reclaimed pages, where the store holds the state after the
    deepest page only, so the repeat reads nothing back; a store of one entry sends a prompt's state to
    the host tier when another prompt's takes the entry, and its repeat reads it back with its pages. Each
    serves, over the draws its own sized site drew (`draws`), what the sized site's server of the same
    step serves the same requests (`sized`: `assert_reads_a_shared_prefix`'s every-page and from-the-host
    sites), every field to the bit, with its own shared prefix tokens (`hits`): that site's check 1
    holds its likelihoods.

    The bits agree by the engine's construction, under two conditions these sites meet. Wherever the store
    has an entry to keep a state in, a prompt's prefill is cut at its deepest shareable page, so a row that
    finds no state runs the same first piece that made the state another row restores, and the rest from
    the same bits. And the piece computed again runs among as many rows as the first did: every site here
    seats one request a round, where a GPU's products choose their algorithm by their row count, so a
    site that computes a row again inside a fuller step is no site of this kind."""
    site = NARROW_HYBRID
    model = hybrid_model(vocab_size=site.vocab, width=site.width)
    task = TextGeneration(model, nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))),
                          sampling=Sampling(temperature=0, pad_token_id=0))
    assert_served_to_the_bit(task, requests, f"hybrid shared prefix {hits}",
                             serving={**HYBRID_SHARED, **options}, sized={**HYBRID_SHARED, **sized},
                             hits=hits, draws=draws, budget=site.budget)


def assert_reads_a_shared_prefix(requests, options, hits, rounds, site):
    """A shared prefix's pages hold its keys, and a hybrid stack's rows keep their recurrent memory and
    conv tail beside them: the server keeps the state a prompt leaves at its deepest shareable page
    boundary (and every `prefix_state_every` pages below it), a piece cut to end there, and a later prompt
    reuses the pages as deep as a state is kept, starting its row from that state. By default (a store of
    two entries): a repeat reads both full pages, as does a prompt agreeing with it past its deepest
    boundary; one agreeing nowhere reads none, its state taking the other entry, so the first prompt's
    is still kept and its repeat reads its pages again; one agreeing only through its first page reads
    none, as no state is kept there. Where a state is kept every page, that one reads its first page. Two
    prompts admitted together into a store of one entry keep one state, the later booking's, which the
    next round's repeat of it reads; two repeats seated together each restore their state, past the
    one prompt piece a call admits. A pool of six pages with a host tier spills the first prompt's pages
    while another prompt runs, its state kept in a store of four entries, and its repeat reads its pages
    back (a pool without the tier reads none: its other prompt takes the pages; `dew.inference.pages.States`).
    A store's or a tier's other fates of a state (evicted, half its pages kept, sent to the host) are
    `test_a_hybrid_stack_keeps_or_loses_a_prefixs_state_to_the_bit_of_a_sized_sites_server`'s. Each
    request draws what it draws alone and scores it as a full forward does (check 1)."""
    # A vocabulary of 256 at least and eight draws a request, so each request's scores spread enough to
    # measure: at 64, fp32 sums as users' are (ledger 2468) leave the ratio unresolved within 512 seeds.
    model = hybrid_model(vocab_size=site.vocab, width=site.width)
    task = TextGeneration(model, nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))),
                          sampling=Sampling(temperature=0, pad_token_id=0))
    assert_served_as_exact(task, requests, f"hybrid shared prefix {hits}",
                           serving={**HYBRID_SHARED, **options}, hits=hits, rounds=rounds, budget=site.budget,
                           seeds=(site.seeds, site.seeds))


@pytest.mark.parametrize("host_pages", [1, 5, 6, 40])
def test_a_hybrid_servers_host_states_fit_the_bytes_of_its_host_pages(host_pages):
    """A hybrid server keeps as many row states on the host as the bytes of its `host_pages` pages hold
    (ledger 4602): a state is a whole recurrent memory and conv tail, here several pages' bytes, so
    `host_pages` states would take several times the host memory it names. Each group's state slots,
    times one entry's bytes in the server's own store, are within its host pages' bytes in the server's
    own pool, and one more would not be."""
    server = Server.from_task(hybrid_task(), **{**HYBRID_SHARED, "cache": dataclasses.replace(
        HYBRID_CACHE, host_pages=host_pages, prefix_states=2)})
    part = server.rows.pages[0]
    assert part.states is not None
    leaves = jax.tree_util.tree_leaves_with_path(server._states)
    entry = sum(leaf.nbytes // leaf.shape[row_axis(path)] for path, leaf in leaves)
    # The pool's leaves hold their pages on their second axis, heads first (`_pages_axis`).
    pool = [(path, leaf) for path, leaf in jax.tree_util.tree_leaves_with_path(server.cache)
            if leaf_name(path) in POOLED]
    page = sum(leaf.nbytes // leaf.shape[row_axis(path) + 1] for path, leaf in pool)
    budget = part.host * page
    assert part.states.host.slots * entry <= budget < (part.states.host.slots + 1) * entry


@attending("reference")
@pytest.mark.check1_shards(seeds=256, per_task=64)
def test_a_host_tier_of_more_states_than_pages_reads_each_state_back():
    """A hybrid stack whose row state is smaller than a page keeps more states on the host than pages
    (`THIN_DELTA_NET`: five states in two pages' bytes, a page's keys, values and their bounds), each in
    its own slot: three prompts send
    their states there as a store of one entry gives way, the third to the slot past the pages' count,
    and their repeats read each back with its own prefix (ledger 4602's review), each request drawing
    what it draws alone and scoring it as a full forward does (check 1)."""
    model = hybrid_model(256, delta_net=THIN_DELTA_NET)
    # It draws greedily to its budget alone, no end token, as the check scores every draw.
    task = TextGeneration(model, nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))),
                          sampling=Sampling(temperature=0, pad_token_id=0))
    requests = (Served(9), Served(9, flipped=(0,)), Served(9, flipped=(0, 1)), Served(9, flipped=(0, 2)),
                Served(9, flipped=(0, 1)), Served(9, flipped=(0,)))
    serving = {**HYBRID_SHARED, "slots": 1, "admission": 1,
               "cache": PagedKV(page_size=4, pages=8, prefix_cache=True, prefix_states=1, host_pages=2)}
    server = Server.from_task(task, **serving)
    # More states than pages, whatever count the tier derives for them (its budget's own test above).
    assert server.rows.pages[0].states.host.slots > serving["cache"].host_pages
    assert_served_as_exact(task, requests, "thin hybrid host states", serving=serving,
                           rounds=(1,) * len(requests), budget=8, seeds=(256, 256))


def test_a_one_tap_convolutions_empty_state_fits_any_host_tier():
    """A one-tap short convolution keeps an empty conv tail beside paged attention, a row state of no
    bytes: a server of it builds, its state host tier as many slots as the pages' (ledger 4602's review),
    with no host tier and with one."""
    model = CausalTransformer(
        vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, num_kv_heads=2, head_dim=8,
        mlp_features=32, max_seq_len=128, dtype="float32", layer_types=("conv", "full_attention"),
        kinds={"conv": {"mixer": {"class": "short_conv", "fields": {"conv_L_cache": 1}}}})
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    task = TextGeneration(model, params, RunProcessor(Digits()),
                          sampling=Sampling(temperature=0, eos_token_ids=EOS))
    for host_pages in (0, 3):
        server = Server.from_task(task, **{**HYBRID_SHARED,
                                           "cache": dataclasses.replace(HYBRID_CACHE, host_pages=host_pages)})
        part = server.rows.pages[0]
        assert part.states is not None and part.states.host.slots == part.host == host_pages


def served_alongside(bound, slots=4, admission=2, **options):
    """Every prompt submitted at once, plus the longest again once it is done,
    through a server with `options`; returns the server and the tickets."""
    return served_by(Server.from_task(bound, slots=slots, capacity=128, admission=admission, **options))


def served_by(server):
    """`served_alongside`'s requests through `server`; returns the server and the tickets."""
    tickets = [server.submit(prompt, budget, key=index)
               for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    server.run()
    tickets.append(server.submit(PROMPTS[2], BUDGETS[2], key=2))
    server.run()
    return server, tickets


def shared_page(options: dict) -> int:
    """The prompt tokens a repeated "1234567" reads from its first run's pages under `options`: one full
    page of four where the server pages its cache in fours and shares prefixes, as a paged server does
    unless told not to (`prefix_cache` None), its last token prefilled again; none in pages of 16, which
    the prompt fills none of, or over a dense cache."""
    cache = options.get("cache")
    return 4 if isinstance(cache, PagedKV) and cache.page_size == 4 and cache.prefix_cache is not False else 0


@pytest.mark.parametrize("options", [
    {"cache": PagedKV(page_size=16, pages=12)},
    {"cache": PagedKV(page_size=16, pages=12), "chunk": 2},
    {"cache": PagedKV(page_size=4, pages=40, prefix_cache=True), "chunk": 3},
    {"cache": PagedKV(page_size=4, pages=40, prefix_cache=True), "chunk": 3, "decode_steps": 3},
    {"chunk": 2},
], ids=["paged", "chunked", "prefix", "prefix-three-steps", "dense-chunked"])
def test_a_paged_server_draws_what_each_request_draws_alone(options):
    """A pool of 12 pages holds fewer tokens than the 4 x 128 slots the dense
    server reserves, a prompt prefilled two or three tokens a step
    attends to its earlier pieces through the page table (or its dense
    row), and a repeated prompt starts from the page its first run
    published, as a paged server shares prefixes by default (`prefix_cache`
    None). None of it changes a greedy draw: every row is the lone task
    call's. Each runs the mixed admitting step."""
    bound = task()
    alone = [bound(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    server, tickets = served_alongside(bound, **options)
    assert server.mixed_refusal is None
    for ticket, lone in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), lone)
    assert server.prefix_hits == shared_page(options)


@attending("reference")
@pytest.mark.parametrize("fields", [{"position_embedding": "learned"},
                                    {"mixture": Mixture(experts=4, top_k=2, hash_layers=(0,))}],
                         ids=["learned-positions", "hash-routing"])
def test_a_decoder_reading_each_tokens_place_or_id_serves_in_the_mixed_step(fields):
    """A learned position embedding reads each token's place in its row, which the mixed admitting
    step's one row of every slot's tokens counts per row as attention does (`DecodeCursor`'s
    `mixed_positions`), and hash routing reads each token's id, which it carries per token: the server
    takes that step (`mixed_refusal` None) and each request draws what the lone task draws, its
    likelihoods on par with a full forward's from the float64 twin (check 1; row 5428)."""
    model = CausalTransformer(vocab_size=256, emb_features=32, num_layers=2, num_heads=2, mlp_features=64,
                              max_seq_len=64, dtype="float32", **fields)
    bound = TextGeneration(model, nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))),
                           sampling=Sampling(temperature=0, pad_token_id=0))
    serving = {"slots": 3, "capacity": 64}
    assert Server.from_task(bound, **serving).mixed_refusal is None
    assert_served_as_exact(bound, (Served(7), Served(5), Served(9)), f"mixed step over {fields}",
                           serving=serving, seeds=(MIXED_STEP_SEEDS,) * 2)


def measured_decoder(**fields) -> CausalTransformer:
    """The mixed step's decoder: 256 words, 32 wide and two layers, whose scores spread enough to measure."""
    return CausalTransformer(vocab_size=256, emb_features=32, num_layers=2, num_heads=2, mlp_features=64,
                             max_seq_len=64, dtype="float32", **fields)


GREEDY = Sampling(temperature=0, pad_token_id=0)
"""A greedy draw that stops at its budget alone."""


def measured_task(model: CausalTransformer, sampling: Sampling = GREEDY, **controls) -> TextGeneration:
    """A task over `model`'s drawn weights that stops at its budget alone, greedy unless `sampling` says."""
    return TextGeneration(model, nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))),
                          sampling=sampling, **controls)


ARITHMETIC = {
    "sampled": (lambda: measured_task(measured_decoder(), Sampling(temperature=0.8, top_k=5, pad_token_id=0)),
                {"slots": 3, "capacity": 64}, (Served(7), Served(5), Served(9)), 3),
    "several-steps-over-pages": (
        lambda: measured_task(measured_decoder()),
        {"slots": 3, "capacity": 64, "cache": PagedKV(page_size=16, pages=12), "decode_steps": 3},
        (Served(7), Served(5), Served(9)), 8),
    "a-parallel-hybrid": (
        lambda: measured_task(parallel_hybrid_model(vocab_size=256)),
        {"slots": 2, "capacity": 64, "cache": PagedKV(page_size=4, pages=40)},
        (Served(12), Served(9), Served(12, flipped=(6,))), 8),
    "speculative-blocks": (
        lambda: measured_task(measured_decoder(num_nextn_predict_layers=1),
                              dataclasses.replace(GREEDY, strategy=Speculative(block=3))),
        {"slots": 3, "capacity": 64}, (Served(7), Served(5), Served(9)), 8),
}
"""The cells of a server's arithmetic no other sized site holds (`assert_served_as_exact`), by name: the task,
the serving options, the requests and the tokens each draws. A served likelihood is the server's own
program's, so the scenarios of this file hold their draws to the lone task's exactly
(`assert_same_draws`) and these cells, with the sized sites around them, hold the likelihoods over the
dimensions that change the server's sums: the cache's layout (dense here and in the mixed step's site,
pages of 16 here, pages of 4 in the hybrid sites), a prefill whole or in pieces (the hybrid in-pieces
site), a prefix read or not (the hybrid sites), one decode step a call or several, a greedy draw or a
sampled one (whose behavior likelihood is held too), a row of attention alone or with a layered or a
parallel recurrent state, requests alone or mixed mid-flight, speculative blocks, and the meshes
(`test_a_server_on_a_mesh_draws_what_each_request_draws_alone`, the prefill mesh's site below). The weights'
form (packed, quantized, adapted, reloaded) is none of them: served and lone run the same weights. A
quantized cache (`KVCache.quantized`), which rounds every step's attention operands, has cells of its own
(`QUANTIZED_CACHES`)."""
ARITHMETIC_SEEDS = {"sampled": 256, "several-steps-over-pages": 64, "a-parallel-hybrid": 128}
PREFILL_MESH_SEEDS = 64
"""Each cell's declared seeds and the prefill mesh's, sized paired by `seeds_for` on armada's CPUs
(2026-11-12, eg-serving-cells at 6d599746e47); the speculative blocks' 64 their mark's, their sites drawn
in armada's map tasks of 32 (`check1_shards`: whole, CI's took 158 s, train 1003 at de27b8e32, row 7446)."""


@attending("reference")
@pytest.mark.parametrize("cell", [
    *ARITHMETIC_SEEDS,
    pytest.param("speculative-blocks", id="speculative-blocks",
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32))])
def test_a_server_scores_its_draws_as_a_full_forward_over_its_arithmetic(cell, request):
    """Each cell of `ARITHMETIC`: every request draws what the lone task draws, and its likelihoods are on
    par with a full forward's from the float64 twin (check 1)."""
    bound, serving, requests, budget = ARITHMETIC[cell]
    seeds = ARITHMETIC_SEEDS[cell] if cell in ARITHMETIC_SEEDS else marked_seeds(request)
    assert_served_as_exact(bound(), requests, f"served arithmetic: {cell}", serving=serving, budget=budget,
                           seeds=(seeds,) * 2)


QUANTIZED_CACHES = {
    "int8": ({"slots": 2, "capacity": 64, "cache": DenseKV(KVCache(quantized="int8"))},
             (Served(7), Served(5), Served(9)), None),
    "float8-over-pages": ({"slots": 2, "capacity": 64, "decode_steps": 3,
                           "cache": PagedKV(layout=KVCache(quantized="float8_e4m3fn", page_size=4, pages=12),
                                            prefix_cache=False)},
                          (Served(7), Served(5), Served(9)), None),
    "int8-over-a-shared-prefix": ({"slots": 2, "capacity": 64,
                                   "cache": PagedKV(layout=KVCache(quantized="int8", page_size=4, pages=24),
                                                    prefix_cache=True)},
                                  (Served(7), Served(5), Served(9, flipped=(4,))), (0, 4, 4)),
}
"""The cells of a server over a quantized cache (`assert_served_through_its_cache_as_exact`), by name: its
serving options, its requests, served one a round, and where it keeps a prefix cache, the prompt tokens each
round reads from earlier rounds' pages. Each format's own arithmetic: int8 codes of keys in the Hadamard
rotation, which every query takes, in a dense cache, a decode step a call; float8 codes of the keys as given,
in pages of four whose scales a read gathers through each row's table, three decode steps a call; int8 pages
of four a later prompt reads where an earlier request wrote them, its first page's codes the first request's
(ledger 6007): each prompt a prefix of the draw's row but the last's fifth token, so each later prompt shares
the first page and no other, whatever the earlier requests drew."""
QUANTIZED_CACHE_BUDGET = 8
"""Each quantized-cache cell's tokens each request draws."""


@attending("reference")
@pytest.mark.parametrize("cell", [
    pytest.param("int8", id="int8", marks=pytest.mark.check1_shards(seeds=128, per_task=32)),
    pytest.param("float8-over-pages", id="float8-over-pages",
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32)),
    pytest.param("int8-over-a-shared-prefix", id="int8-over-a-shared-prefix",
                 marks=pytest.mark.check1_shards(seeds=128, per_task=32))])
def test_a_server_scores_its_draws_over_a_quantized_cache_as_its_rounding_does(cell, request):
    """Each cell of `QUANTIZED_CACHES`: the server's draws score on par with the decoder's own cached decode
    of them through a cache of the same format, each held to the float64 forward that reads the codes and
    scales its cache held (check 1, followed), over its mark's declared seeds (`marked_seeds`), sized paired
    by `seeds_for` on armada's CPUs (2026-11-14, kvq-size-1 at 021c8ff5a4c; the shared prefix's
    prefix-size-1 at bfe8c21f164). Each cell's draws run in armada's map tasks of 32: whole, CI's int8
    cell took 123 to 240 s, its shared prefix's 122 to 147 s and float8's pages 73 to 106 s (CI at mains
    3e5b75d3c to 599a23f5d, row 6971)."""
    serving, requests, hits = QUANTIZED_CACHES[cell]
    assert_served_through_its_cache_as_exact(measured_task(measured_decoder()), requests,
                                             f"served arithmetic: a quantized cache, {cell}", serving=serving,
                                             budget=QUANTIZED_CACHE_BUDGET, seeds=marked_seeds(request),
                                             hits=hits)


@attending("reference")
@pytest.mark.mesh(devices=3)
def test_a_server_that_prefills_on_a_mesh_of_its_own_scores_its_draws_as_a_full_forward():
    """Disaggregated serving's arithmetic: prompts prefilled on two devices of their own, their rows' state
    moved to the decoding device, draw what the lone task draws and score it on par with a full forward's
    from the float64 twin (check 1)."""
    prefilling = MeshSpec(fsdp=2).build(jax.devices()[1:3])
    assert_served_as_exact(measured_task(measured_decoder()), (Served(7), Served(5), Served(9)),
                           "served arithmetic: a prefill mesh",
                           serving={"slots": 3, "capacity": 64, "prefill_mesh": prefilling}, budget=8,
                           seeds=(PREFILL_MESH_SEEDS,) * 2)


def test_a_host_tier_keeps_a_digest_it_holds_in_the_slot_that_holds_it():
    """A host tier asked to keep a digest it holds already (a prefix recomputed after its page left the
    device) hands back the slot that holds it, kept most recently, so its two slots hold two entries:
    kept again, the second slot it took was never freed, and the next entry evicted the first (row 12173)."""
    from dew.inference.pages import HostTier

    tier = HostTier(2)
    first = tier.kept(b"a")
    assert tier.kept(b"a") == first
    tier.kept(b"b")
    assert b"a" in tier and b"b" in tier
    assert tier.kept(b"c") != tier.slot(b"b") and b"a" not in tier


def test_a_host_tier_reads_back_a_prefix_whose_upload_reclaims_the_last_device_pages():
    """A pool of two pages and one host slot: a prompt's one shared page goes to the slot when another
    prompt's two named pages take the pool, and the first prompt reads it back while its fresh pages reclaim
    the other prompt's, which the full slot cannot keep: its upload reads the slot as the spill left it. A
    reserve released before its copies are made leaves its upload's page cached, and a prompt that takes
    that page back finds the slot still holding the first prompt's page, not the device page the upload
    never wrote (`dew.inference.pages.Pages`, ledger 874)."""
    from dew.inference.pages import Pages

    pages = Pages(2, 4, prefix_cache=True, host=1)
    first, other = np.arange(1, 6), np.arange(20, 28)

    def ran(prompt):
        held, prefilled, _, _ = pages.reserve(prompt, 8)
        pages.publish(prompt, held)
        pages.release(held)
        return held, prefilled

    def spilled():
        held, _ = ran(first)
        ran(other)
        assert pages.drained().spills == [(held[0], 0)]

    spilled()
    held, prefilled, _, _ = pages.reserve(first, 8)
    owed = pages.drained()
    assert (prefilled, owed.spills, owed.uploads) == (4, [], [(0, held[0])])
    pages.release(held)
    spilled()
    held, prefilled, _, _ = pages.reserve(first, 8)
    assert prefilled == 4
    pages.release(held)
    pages.reserve(other, 8)
    owed = pages.drained()
    assert (owed.spills, owed.uploads, pages.shared(first)) == ([], [], [-1])


@pytest.mark.distributed
def test_a_pooled_servers_host_tier_reads_each_processs_prefix_back_from_its_own_slots(tmp_path):
    """One server over a mesh that spans two processes, a group of rows a process, with a host tier: each
    process's prompt is cached, its group's pages taken by two other prompts, which spill the prompt's pages
    to the process's host slots, and served again, reading them back into fresh pages; every request draws
    what one process serving them all draws, and each process reads its prompt's 8 tokens from its slots
    (ledger 874)."""
    from pathlib import Path

    from process_support import run_pool, run_worker

    worker = Path(__file__).with_name("serving_worker.py")
    reports = run_pool("pooled_host_tier", tmp_path / "pool", 2, script=worker, devices=1, fsdp_size=2,
                       timeout=300)
    single = run_worker("pooled_host_tier", tmp_path / "single.json", script=worker, fsdp_size=1, devices=1)
    assert {**reports[0]["drawn"], **reports[1]["drawn"]} == single["drawn"]
    assert [report["shared"] for report in reports] == [8, 8]


@pytest.mark.parametrize("chunk", [None, 16], ids=["whole", "in-pieces-past-the-prompt"])
def test_prompts_seated_together_share_the_pages_the_first_writes_in_that_step(chunk):
    """Three prompts submitted at once whose first two pages agree, over a prefix cache of pages of four
    tokens: the first prefills its whole prompt in the step it is seated in, so the two after it are seated
    in that step too, naming its pages as they would a cached prompt's (`Pages.reserve`'s `whole`), each
    reading 8 tokens from them before any of them draws; every request draws what its lone call draws. A
    cancelled request seated in their midst gives its pages back and none of them names it."""
    bound = task(Sampling(temperature=1.0))
    prompts, budget = ["123456781", "123456789", "1234567812"], 4
    alone = [bound(held, budget, key=index) for index, held in enumerate(prompts)]
    server = Server.from_task(bound, slots=4, capacity=64, admission=4,
                              cache=PagedKV(page_size=4, pages=32, prefix_cache=True), chunk=chunk)
    cancelled = server.submit("1234567811", budget, key=9)
    assert cancelled.cancel()
    tickets = [server.submit(held, budget, key=index) for index, held in enumerate(prompts)]
    server.step()
    assert server.prefix_hits == 16
    assert all(ticket.running() or ticket.done() for ticket in tickets) and cancelled.cancelled()
    server.run()
    for ticket, lone in zip(tickets, alone, strict=True):
        assert_same_draws(ticket.result(), lone)


@pytest.mark.parametrize("host_pages, hits, offloaded",
                         [(0, 0, False), (1, 4, False), (8, 8, False), (8, 8, True)],
                         ids=["device", "one-slot", "host", "host beside an offloaded pool"])
def test_a_host_tier_keeps_prefix_pages_the_pool_reclaims(host_pages, hits, offloaded):
    """A prefix cache of eight pages of four tokens, one slot: a prompt's two shared pages are cached as it
    ends, then two other prompts take the pool's pages and it reclaims them. With a host tier the reclaimed
    pages go to host memory and the prompt again reads its 8 tokens back from there, or its first 4 where
    one host slot keeps the page reclaimed last; without one it prefills them again. Every request draws
    what its lone call draws (ledger 874); a hybrid stack's host tier is `assert_reads_a_shared_prefix`'s
    `from-the-host` and `from-one-host-slot` sites, judged by check 1. A pool offloaded to host memory
    itself (`KVCache.offloaded`) spills and reads back its pages a page at a time alike."""
    bound = task(Sampling(temperature=1.0))
    shared, others, budget = "123456781", ["987654329876", "555544443333"], 6
    requests = [shared, *others, shared]
    alone = [bound(held, budget, key=index) for index, held in enumerate(requests)]
    server = Server.from_task(bound, slots=1, capacity=64, admission=1,
                              cache=PagedKV(layout=KVCache(page_size=4, pages=8, offloaded=offloaded),
                                            prefix_cache=True, host_pages=host_pages),
                              )
    drawn = []
    for index, held in enumerate(requests):
        ticket = server.submit(held, budget, key=index)
        server.run()
        drawn.append(ticket.result())
    assert server.prefix_hits == hits
    for generation, lone in zip(drawn, alone, strict=True):
        assert_same_draws(generation, lone)


@pytest.mark.usefixtures("scanned_stacks")
def test_a_banked_servers_host_tier_reads_back_the_prefix_pages_its_pool_reclaimed():
    """`test_a_host_tier_keeps_prefix_pages_the_pool_reclaims`'s host case over a banked store, whose paged
    pool holds its run's layers first (`dew.nn.kv_cache.row_axis`): the reclaimed pages go to host memory
    a page at a time, every layer of each, and come back into fresh pages where the prompt reads its 8
    tokens, every request drawing what its lone call draws."""
    bound = banked_task(Sampling(temperature=1.0))
    shared, others, budget = "123456781", ["987654329876", "555544443333"], 6
    requests = [shared, *others, shared]
    alone = [bound(held, budget, key=index) for index, held in enumerate(requests)]
    server = Server.from_task(bound, slots=1, capacity=64, admission=1,
                              cache=PagedKV(page_size=4, pages=8, prefix_cache=True, host_pages=8),
                              )
    drawn = []
    for index, held in enumerate(requests):
        ticket = server.submit(held, budget, key=index)
        server.run()
        drawn.append(ticket.result())
    assert "layers_0_3" in server.cache and server.prefix_hits == 8
    for generation, lone in zip(drawn, alone, strict=True):
        assert_same_draws(generation, lone)


def test_samples_of_one_prompt_prefill_it_once_and_each_draws_what_it_draws_alone():
    """Four samples of one prompt and another prompt behind them, submitted together to a paged server with
    a prefix cache: the first sample writes the prompt's full pages in the step it is seated in, and the
    other three, seated in that step after it, read them there (`Pages.reserve`'s `whole`), as vLLM shares
    a running prompt's blocks, the other prompt seated once a slot frees, so 3 x 16 of the 19-token
    prompt's tokens come from shared pages; each request draws under its own key what its lone call draws
    (ledger 1423)."""
    bound = task(Sampling(temperature=1.0))
    prompt, other, budget = "1234567812345678912", "9876543", 6
    requests = [prompt] * 4 + [other]
    alone = [bound(held, budget, key=index) for index, held in enumerate(requests)]
    server = Server.from_task(bound, slots=4, capacity=128, admission=4,
                              cache=PagedKV(page_size=4, pages=64, prefix_cache=True))
    tickets = [server.submit(held, budget, key=index) for index, held in enumerate(requests)]
    server.run()
    assert server.prefix_hits == 3 * 16
    assert tickets[0].admitted == tickets[1].admitted == tickets[3].admitted < tickets[4].admitted
    for ticket, lone in zip(tickets, alone, strict=True):
        assert_same_draws(ticket.result(), lone)


@pytest.mark.parametrize(("kind", "budget"), [("attention", 9), ("hybrid", 9), ("attention", 7)],
                         ids=["attention", "hybrid", "attention, a history inside a page"])
def test_a_finished_requests_history_is_read_by_a_prompt_that_continues_it(kind, budget):
    """A finished request names its history, its prompt and every draw its cache holds (all but its last,
    which no step fed), so a later prompt that continues it, a conversation's next turn, reads its full
    pages by their prefix hashes, and over a hybrid stack the recurrent state its rows were left in at its
    end where that is a page's end (`PagedRows.finished`), and prefills only what follows: its draws are the
    lone task call's over the whole prompt, and the history's every full page is read from the cache (all of
    it, 16 tokens, at a budget of 9; its first 12 of 14 at a budget of 7)."""
    model = (decoder() if kind == "attention" else hybrid_model(VOCAB)).clone(max_seq_len=128)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    bound = TextGeneration(model, params, sampling=Sampling(temperature=0))
    server = Server.from_task(bound, slots=2, capacity=64, cache=PagedKV(page_size=4, pages=40))
    prompt = [1, 2, 3, 4, 5, 6, 7, 3]
    first = server([prompt], budget, key=0)[0].host()
    count = int(first.lengths[0])
    assert count == budget
    drawn = [int(token) for token in first.tokens[0, first.prompt_width:first.prompt_width + count]]
    history = [*prompt, *drawn[:-1]]
    continued = [*prompt, *drawn, 8, 9]
    before = server.prefix_hits
    second = server([continued], 6, key=1)[0]
    assert_same_draws(second, bound([continued], 6, key=1))
    assert server.prefix_hits - before == len(history) // 4 * 4


@pytest.mark.parametrize("prefix_cache", [False, True], ids=["unshared", "prefix"])
@pytest.mark.parametrize("fields", [{"position_embedding": "alibi"},
                                    {"layer_types": ("chunked_attention",),
                                     "kinds": {"chunked_attention": {"chunk": 4}}}], ids=["alibi", "chunked"])
def test_a_paged_server_serves_layers_that_read_their_keys_places(fields, prefix_cache):
    """ALiBi and a chunk read their keys' places, which the cache keeps
    beside its keys, in a paged pool's pages too, so a shared prefix's pages
    carry theirs. Over a pool of pages every row is the lone task call's."""
    model = decoder().clone(max_seq_len=128, **fields)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    bound = TextGeneration(model, params, RunProcessor(Digits()), sampling=Sampling(temperature=0))
    alone = [bound(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    server, tickets = served_alongside(bound, cache=PagedKV(page_size=4, pages=40, prefix_cache=prefix_cache))
    for ticket, lone in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), lone)
    assert server.prefix_hits == (4 if prefix_cache else 0)


@pytest.mark.parametrize("options", [{}, {"cache": PagedKV(page_size=16, pages=12)}],
                         ids=["dense", "paged"])
def test_a_server_runs_a_model_with_prediction_depths_without_them(options):
    """The server only samples, so it allocates and seeds no prediction
    depth: a model that declares them admits in the one mixed forward, over
    a dense or a paged cache, its slots hold no prediction cache, and every
    row is the lone task call's."""
    model = decoder().clone(max_seq_len=128, num_nextn_predict_layers=1)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    bound = TextGeneration(model, params, RunProcessor(Digits()), sampling=Sampling(temperature=0))
    alone = [bound(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    server, tickets = served_alongside(bound, **options)
    assert server.mixed_refusal is None
    for ticket, lone in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), lone)
    held = jax.tree_util.tree_flatten_with_path(server.cache)[0]
    assert not [path for path, _ in held if "mtp" in jax.tree_util.keystr(path).lower()]


@pytest.mark.parametrize("temperature, decode_steps, keys", [(0.0, 1, None), (1.0, 4, None), (1.0, 4, "rbg")],
                         ids=["greedy", "sampled-four-steps", "sampled-four-steps-rbg"])
def test_a_server_drafts_speculative_blocks_as_a_lone_call_does(temperature, decode_steps, keys):
    """A task whose strategy is speculative blocks (`Speculative`) serves them: each iteration every row
    drafts with the model's prediction depth, verifies and emits a block, rows of different widths and
    budgets beside one another, seated mid-flight, ending inside a call, and every request draws what its
    lone task call draws, greedy or sampled, the sampled ones under counter-based row keys too, as the
    RBG implementation keys them (3617: every row's own stream, whatever slot it sits in, where vmap would
    draw them all from the first), served outside the context that made RBG the default, as an engine's
    thread serves it (3943). Speculation over paged or chunked rows is refused by name, and so is a
    reload with a row running, whose next block would open on the old weights' logits."""
    model = decoder().clone(max_seq_len=128, num_nextn_predict_layers=1)
    # Drawn under one compile: op by op, the draw was 22 s of the greedy case's 122 (row 12454).
    params = nn.unbox(jax.jit(model.init)(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    bound = TextGeneration(model, params, RunProcessor(Digits()),
                           sampling=Sampling(temperature=temperature, strategy=Speculative(block=3)))
    with contextlib.nullcontext() if keys is None else jax.default_prng_impl(keys):
        alone = [bound(prompt, budget, key=index)
                 for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
        server = Server.from_task(bound, slots=4, capacity=128, admission=2, decode_steps=decode_steps)
    server, tickets = served_by(server)
    for ticket, lone in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), lone)
    for options in ({"cache": PagedKV(page_size=16, pages=12)}, {"chunk": 3}):
        with pytest.raises(ValueError):
            Server.from_task(bound, slots=2, capacity=128, **options)
    server.submit(PROMPTS[0], 50, key=0)
    server.step()
    with pytest.raises(ValueError):
        server.reload(params)


@pytest.mark.distributed
@pytest.mark.parametrize("paged", [False, True], ids=["dense", "paged"])
def test_a_server_over_a_pool_draws_what_each_request_draws_alone(tmp_path, paged):
    """One server over a mesh that spans two processes, each seating and reading its own groups of rows and
    the pool stepping it together, each step's admission, captures and restores agreed: a round of
    requests on the second process alone, then one on both with the widest on the second, serves every
    request what one process serving them all draws, over a dense cache and a hybrid stack's paged one
    sharing prompt pages and the recurrent states kept at them; and an engine, which steps one process's
    kinds, refuses the pooled server (ledger 1423)."""
    from pathlib import Path

    from process_support import run_pool, run_worker

    worker = Path(__file__).with_name("serving_worker.py")
    reports = run_pool("pooled_server", tmp_path / "pool", 2, script=worker, devices=2, fsdp_size=4,
                       paged=paged or None, timeout=300)
    single = run_worker("pooled_server", tmp_path / "single.json", script=worker, fsdp_size=1, devices=1,
                        paged=paged or None)
    assert {**reports[0]["drawn"], **reports[1]["drawn"]} == single["drawn"]
    assert [report["engine"] for report in (*reports, single)] == ["refuses it", "refuses it", "takes it"]
    # The last process's second round read its first round's prefix pages and the states kept at them.
    assert (reports[1]["shared"] > 0) == paged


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
    from dew.sampling import Sampling, Speculative

    model = decoder().clone(max_seq_len=32, num_nextn_predict_layers=1, embedding_features=8)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))

    adapters = AdapterSet.of({"first": drawn_adapter(model, params, "project_in", 1),
                              "second": drawn_adapter(model, params, "project_in", 2)})
    served = TextGeneration(adapters.model, adapters.variables, RunProcessor(Digits()),
                            sampling=Sampling(temperature=0, strategy=Speculative(block=3)))
    server = Server.from_task(served, slots=3, capacity=32)
    prompts, names = ([1, 2, 3], [7, 8, 9], [4, 5, 6]), ("first", None, "second")
    tickets = [server.submit(np.asarray([prompt]), 6, key=0, adapter=name)
               for prompt, name in zip(prompts, names, strict=True)]
    server.run()
    walks = []
    for ticket, prompt, index in zip(tickets, prompts, (0, -1, 1), strict=True):
        walked = np.asarray([prompt], np.int32)
        for _ in range(6):
            scores = adapters.model.apply(adapters.variables, jnp.asarray(walked),
                                          adapters=jnp.asarray([index], jnp.int32))[:, -1]
            walked = np.concatenate([walked, np.asarray(scores).argmax(-1)[:, None].astype(np.int32)], axis=1)
        held = ticket.result().host()
        # The prompt and the response it drew, which an end of sequence may stop short of six.
        drawn_to = 3 + int(np.asarray(held.lengths)[0])
        np.testing.assert_array_equal(np.asarray(held.tokens)[0, :drawn_to], walked[0, :drawn_to])
        walks.append(walked[0, 3:])
    # The adapters move the walk: the rows' adapters are what the draws read.
    assert len({tuple(walk) for walk in walks}) > 1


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
    from reference_error import as_given, assert_as_exact

    from dew.interop.pretrained import Pretrained
    from dew.lora import AdapterSet, LoRA

    fixtures = Path(__file__).resolve().parent / "fixtures"
    decoder = Pretrained.load(fixtures / "hf" / "llama-tiny", dtype="float32")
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
    runs its like layers under one factor pair, runs layers whose adapters differ as runs of their own,
    as it runs one adapter's uneven targets (test_lora's
    test_the_branch_reaches_every_layer_of_a_scanned_run)."""
    from pathlib import Path

    from arm_arithmetic import widened
    from reference_error import as_given, assert_as_exact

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


@attending("reference")
def test_a_row_of_an_adapter_sets_base_computes_the_base_bit_for_bit():
    """A row naming no adapter of a set (-1 in the call's `adapters`) takes no branch: beside a row whose
    adapter's factors overflow its update to inf, its logits are the base model's, bit for bit."""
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
    tokens = jnp.asarray([[1, 5, 9, 13], [2, 4, 6, 8]], jnp.int32)
    served = compiled_apply(adapters.model, adapters.variables, tokens,
                            adapters=jnp.asarray([0, -1], jnp.int32))
    base = compiled_apply(decoder.model, decoder.variables, tokens)
    assert not np.isfinite(np.asarray(served[0])).all()
    np.testing.assert_array_equal(np.asarray(served[1]), np.asarray(base[1]))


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


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("mesh, options", [
    (MeshSpec(), {}),
    (MeshSpec(tensor=2), {"cache": PagedKV(page_size=4, pages=64, prefix_cache=True), "chunk": 3}),
    (MeshSpec(fsdp=2, tensor=2), {"cache": PagedKV(page_size=16, pages=16), "decode_steps": 4}),
], ids=["data", "data-tensor-chunked-prefix", "data-fsdp-tensor-paged-four-steps"])
def test_a_server_on_a_mesh_draws_what_each_request_draws_alone(mesh, options):
    """Weights placed on a mesh serve on it: the slots and the pool's pages
    split over the row axes, one group of rows per device group, the heads
    over the tensor axis. Every row is still the lone single-device call, a
    chunked prompt included, and the repeated prompt starts from the page the
    first one published in its group: over weights drawn from each declared
    seed, its tokens, lengths and terminations are the lone call's, its
    behaviour log-likelihoods (the greedy policy's, exactly zero) and the
    likelihood arrays' fill past each row's length are the lone call's bit for
    bit, and its log-likelihoods are as exact as the lone call's (check 1),
    truth the float64 model's on the lone call's tokens."""
    layout = Layout(min_shard=1, tolerance=1.0)
    rows = [*zip(PROMPTS, BUDGETS, strict=True), (PROMPTS[2], BUDGETS[2])]

    @functools.cache
    def drawn(seed):
        """The lone calls' and the mesh server's rows over the weights `seed` draws."""
        bound = task()
        bound = bound.bind(nn.unbox(bound.model.init(jax.random.key(seed), jnp.ones((1, 2), jnp.int32))))
        alone = [bound(prompt, budget, key=index).host()
                 for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
        with boxed(decoder_axes(bound.model)):
            placed = bound.bind(place(bound.variables, mesh, layout))
        server, tickets = served_alongside(placed, slots=8, admission=8, **options)
        assert_sharded(placed.variables["params"], server.mesh)
        assert server.groups == jax.device_count() // mesh.tensor
        assert server.prefix_hits == shared_page(options)
        if "cache" in options:
            pool = next(leaf for leaf in jax.tree.leaves(server.cache) if leaf.ndim == 4)
            pages = pool.sharding.spec[1]
            assert ((pages,) if isinstance(pages, str) else tuple(pages)) == tuple(
                axis for axis in BATCH_AXES if server.mesh.shape[axis] > 1)
        return bound, [*alone, alone[2]], [ticket.result().host() for ticket in tickets]

    def likelihoods(generations):
        return {"raw": np.concatenate([generation.raw_log_probs[0, :generation.lengths[0]]
                                       for generation in generations])}

    @as_given
    def served(seed):
        _, alone, rows_served = drawn(int(seed))
        for row, lone in zip(rows_served, alone, strict=True):
            for field in ("tokens", "lengths", "terminated", "behavior_log_probs"):
                np.testing.assert_array_equal(getattr(row, field), getattr(lone, field))
            np.testing.assert_array_equal(row.raw_log_probs[0, row.lengths[0]:],
                                          lone.raw_log_probs[0, lone.lengths[0]:])
        return likelihoods(rows_served)

    @as_given
    def truth(seed):
        """The float64 model's raw log-likelihood of each lone row's tokens, teacher-forced."""
        bound, alone, _ = drawn(int(seed))
        with jax.enable_x64(new_val=True):
            model = bound.model.clone(dtype=jnp.float64)
            params = float64_held(bound.variables)
            picked = []
            for (prompt, _), lone in zip(rows, alone, strict=True):
                ids = Digits().encode(prompt)
                drawn_ids = lone.tokens[0, lone.prompt_width:lone.prompt_width + lone.lengths[0]]
                sequence = jnp.asarray([*ids, *drawn_ids.tolist()], jnp.int32)[None]
                log_probs = jax.nn.log_softmax(model.apply(params, sequence)[0], axis=-1)
                picked.append(np.asarray(log_probs[np.arange(len(ids) - 1, len(ids) - 1 + len(drawn_ids)),
                                                   drawn_ids]))
        return {"raw": np.concatenate(picked)}

    assert_as_exact(served, as_given(lambda seed: likelihoods(drawn(int(seed))[1])),
                    lambda seed: (np.int32(seed),), f"a server on {mesh}", seeds=MESH_SEEDS, truth_fn=truth)


def expert_generation(dispatch: str, params, *, layers: int) -> TextGeneration:
    """A greedy task over a decoder of `layers` layers whose mixture of four experts dispatches as
    `dispatch`, over `params`, or drawn weights where None."""
    model = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=layers, num_heads=2, head_dim=8,
                              mlp_features=32, max_seq_len=128, dtype="float32",
                              mixture=Mixture(experts=4, top_k=2, dispatch=dispatch))
    if params is None:
        params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    return TextGeneration(model, params, RunProcessor(Digits()),
                          sampling=Sampling(temperature=0, eos_token_ids=EOS))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("decode_steps", [1, 4])
@pytest.mark.parametrize("dispatch", ["global", "exchange"])
def test_a_server_on_an_expert_mesh_draws_what_one_device_draws(dispatch, decode_steps):
    """A mixture layer on an expert mesh runs its dispatch, the exchange in a shard_map, each of a call's
    steps checking its own draws (`serving_kernel._stepped`): either dispatch serves what the global one
    draws alone on one device, one step a call or several (a check carried into a later model call is the
    speculative server's witness)."""
    def generation(dispatch, params):
        return expert_generation(dispatch, params, layers=1)

    lone = generation("global", None)
    alone = [lone(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    with boxed(decoder_axes(lone.model)):
        placed = place(lone.variables, MeshSpec(expert=4), Layout(min_shard=1, tolerance=1.0))
    served = generation(dispatch, placed)
    server, tickets = served_alongside(served, slots=8, admission=8, cache=PagedKV(page_size=16, pages=32),
                                       decode_steps=decode_steps)
    assert_sharded(served.variables["params"], server.mesh)
    assert server.groups == jax.device_count()
    for ticket, row in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), row)


def speculating_expert_tasks(dispatch: str) -> tuple[TextGeneration, TextGeneration]:
    """A one-layer decoder of a four-expert mixture beside a draft layer, greedy in speculative blocks of
    three: its lone task on one device, and its task over the same weights placed on an expert mesh of
    four, its mixture dispatching as `dispatch`."""
    model = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=1, num_heads=2, head_dim=8,
                              mlp_features=32, max_seq_len=128, dtype="float32", num_nextn_predict_layers=1,
                              mixture=Mixture(experts=4, top_k=2, dispatch="global"))
    params = nn.unbox(jax.jit(model.init)(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    sampling = Sampling(temperature=0, eos_token_ids=EOS, strategy=Speculative(block=3))
    lone = TextGeneration(model, params, RunProcessor(Digits()), sampling=sampling)
    with boxed(decoder_axes(model)):
        placed = place(params, MeshSpec(expert=4), Layout(min_shard=1, tolerance=1.0))
    served = TextGeneration(model.clone(mixture=Mixture(experts=4, top_k=2, dispatch=dispatch)), placed,
                            RunProcessor(Digits()), sampling=sampling)
    return lone, served


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("dispatch", ["global", "exchange"])
def test_a_speculating_server_on_an_expert_mesh_drafts_what_one_device_drafts(dispatch):
    """Speculative blocks served on an expert mesh: each block's draws are checked before the next block's
    model call, which runs the mixture's dispatch (the exchange in a shard_map), and every request draws
    what its lone call draws on one device, several steps a call."""
    lone, served = speculating_expert_tasks(dispatch)
    alone = [lone(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    server, tickets = served_alongside(served, slots=8, admission=8, decode_steps=4)
    assert_sharded(served.variables["params"], server.mesh)
    for ticket, row in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), row)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("dispatch", ["global", "exchange"])
def test_a_speculating_server_on_an_expert_mesh_refuses_a_block_that_leaves_no_distribution(dispatch):
    """A speculative block whose draws leave no distribution is refused on an expert mesh by its check
    through the call that drew it, several steps a call: a test apart from the draws', each compiling a
    server of its own (together 362 s in train 1436's CI, row 14077)."""
    _, served = speculating_expert_tasks(dispatch)

    def undefined(state, scores):
        return jnp.full_like(scores, -jnp.inf)

    refused = dataclasses.replace(served, sampling=dataclasses.replace(
        served.sampling, logits=(jax.tree_util.Partial(undefined),)))
    failing = Server.from_task(refused, slots=8, capacity=128, decode_steps=4)
    failing.submit(PROMPTS[0], BUDGETS[0], key=0)
    with pytest.raises(checkify.JaxRuntimeError):
        failing.run()


def banked_task(sampling: Sampling, *, layers: int = 4, devices: int = 1) -> TextGeneration:
    """A scanned MoE decoder's task over a banked store (`dew.inference.banks.HeldBanks.place`, the run's
    `layers` weights one array a leaf, `layers_0_3`), on one device, as the task's lone calls run (a mesh
    over the suite's devices splits the slots), or on a mesh of the last `devices` rows' devices."""
    scanned = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=layers, num_heads=2, head_dim=8,
                                mlp_features=32, max_seq_len=128, dtype="float32",
                                mixture=Mixture(experts=4, top_k=2))
    weights = scanned.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    mesh = MeshSpec(fsdp=devices).build(jax.devices()[-devices:] if devices > 1 else jax.devices()[:1])
    banked = HeldBanks(weights).place(scanned, mesh=mesh)
    return TextGeneration(scanned, banked, RunProcessor(Digits()), sampling=sampling)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("options", [{}, {"cache": PagedKV(page_size=16, pages=12)}],
                         ids=["dense", "paged"])
def test_a_server_over_a_banked_store_keeps_its_cache_banked_and_draws_what_the_task_draws(options):
    """A scanned MoE decoder over a banked store keeps its resident cache banked as its weights are, the
    run's layers one array under the run's name, which every step reads and writes where it lies: an
    admitted prompt lands in its row of every layer of it, dense or paged, and each row draws what the task
    over the same store draws alone."""
    bound = banked_task(Sampling(temperature=0, eos_token_ids=EOS))
    alone = [bound(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    server, tickets = served_alongside(bound, **options)
    assert "layers_0_3" in server.cache and not any(f"layers_{index}" in server.cache for index in range(4))
    for ticket, row in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), row)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=4)
def test_a_chunked_server_over_row_groups_shares_pages_below_the_crossover():
    """A server sharing prompts' pages (`PagedKV(shared=True)`) whose prompts prefill in pieces (`chunk`)
    over a mesh's two row groups keeps its pages below the measured crossover (`SHARED_PAGES_FROM`): whole
    rows prefill a piece only in the mixed admitting step, which row groups refuse, so the crossover is no
    choice there (row 13539); each row draws what the task alone draws."""
    from dew.inference.serving import SHARED_PAGES_FROM, PagedRows

    sampling = Sampling(temperature=0, eos_token_ids=EOS)
    lone = banked_task(sampling)
    alone = [lone(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    assert SHARED_PAGES_FROM > 128
    server, tickets = served_alongside(banked_task(sampling, devices=2), cache=PagedKV(shared=True), chunk=16)
    assert server.groups == 2 and isinstance(server.rows, PagedRows)
    for ticket, row in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), row)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=4)
def test_a_banked_server_over_row_groups_seats_its_paged_prompts_in_every_layer_of_their_rows():
    """A banked server whose slots split into two row groups, paged, prefills its prompts in a forward of
    their own (`mixed_refusal`): each piece's page table and cursor land in its row of every layer of the
    run's bank, its rows past the layers (`dew.nn.kv_cache.row_axis`), and each row draws what the task
    over the one-device store draws alone."""
    sampling = Sampling(temperature=0, eos_token_ids=EOS)
    lone = banked_task(sampling)
    alone = [lone(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    server, tickets = served_alongside(banked_task(sampling, devices=2),
                                       cache=PagedKV(page_size=16, pages=12))
    assert server.groups == 2 and server.mixed_refusal is not None and "layers_0_3" in server.cache
    for ticket, row in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), row)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=4)
def test_a_banked_server_that_prefills_on_a_mesh_of_its_own_moves_its_rows_past_the_banks_layers():
    """A banked server that prefills on a mesh of its own, its bank three layers deep, which the decoding
    mesh's two row groups do not divide: the prefilled rows move onto the decoding rows rows first, a bank's
    past its layers moved before them (`dew.inference.serving_kernel._rows_first`), not split on the
    layers, and every request draws what the task over the one-device store draws alone."""
    sampling = Sampling(temperature=0, eos_token_ids=EOS)
    lone = banked_task(sampling, layers=3)
    alone = [lone(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    server = Server.from_task(banked_task(sampling, layers=3, devices=2), slots=4, capacity=128, admission=2,
                              prefill_mesh=MeshSpec(fsdp=2).build(jax.devices()[:2]))
    server, tickets = served_by(server)
    assert "layers_0_2" in server.cache
    for ticket, row in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), row)


@pytest.mark.distributed
def test_a_pooled_server_that_prefills_on_a_mesh_of_its_own_draws_what_one_process_draws(tmp_path):
    """A server over two processes that decodes on a mesh of each process's first device and prefills on a
    mesh of each process's second: the weights, each admission and its prefilled rows move between the two
    meshes over the pool's hosts, and every request draws what one process serving them all draws, decoding
    on one device and prefilling on another (ledger 875)."""
    from pathlib import Path

    from process_support import run_pool, run_worker

    worker = Path(__file__).with_name("serving_worker.py")
    reports = run_pool("pooled_prefill_apart", tmp_path / "pool", 2, script=worker, devices=2, timeout=300)
    single = run_worker("pooled_prefill_apart", tmp_path / "single.json", script=worker, devices=2)
    assert {**reports[0]["drawn"], **reports[1]["drawn"]} == single["drawn"]


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("decoding", [2, 1, 0], ids=["two", "one", "unmeshed"])
def test_a_server_that_prefills_on_a_mesh_of_its_own_draws_what_one_mesh_draws(decoding):
    """Disaggregated serving: the prompts prefill on two devices of their own and their rows' decoder state
    moves to the decoding devices, a mesh of two or of one or one device with no mesh, where they decode;
    every request, a prompt arriving while others decode among them, draws what its lone call draws, and
    a reload reaches the prefill mesh's copy as the decoding one's (ledger 875)."""
    from dew.training import Layout, MeshSpec

    devices = jax.devices()[:4]
    bound = task(Sampling(temperature=1.0))
    layout = Layout(min_shard=1, tolerance=1.0)
    with boxed(decoder_axes(bound.model)):
        decoded = (place(bound.variables, MeshSpec(fsdp=decoding).build(devices[4 - decoding:]), layout)
                   if decoding else jax.device_put(bound.variables, jax.devices()[0]))
    served = dataclasses.replace(bound, variables=decoded)
    alone = [bound(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    # Two devices apart from the decoding ones.
    prefilling = MeshSpec(fsdp=2).build(devices[:2] if decoding else devices[1:3])
    server = Server.from_task(served, slots=4, capacity=128, admission=2, prefill_mesh=prefilling)
    server, tickets = served_by(server)
    for ticket, row in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), row)
    moved = jax.tree.map(lambda leaf: leaf * 0.5, bound.variables)
    server.reload(moved)
    ticket = server.submit(PROMPTS[0], BUDGETS[0], key=0)
    server.run()
    assert_same_draws(ticket.result(), dataclasses.replace(bound, variables=moved)(
        PROMPTS[0], BUDGETS[0], key=0))


@pytest.mark.mesh(devices=4)
def test_a_server_on_an_expert_and_stage_mesh_exchanges_its_experts_and_runs_its_stack_whole():
    """A mixture whose dispatch exchanges tokens over the expert axis, placed on a mesh with a pipeline's
    stage axis beside it, and built and stepped inside that training mesh's scope: the server decodes its
    stack whole while the expert axis stays in context for the exchange (`dew.nn.sharding.whole`), and
    serves what the global dispatch draws alone on one device (ledger 1817)."""
    lone = expert_generation("global", None, layers=2)
    alone = [lone(prompt, budget, key=index)
             for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    spec = MeshSpec(expert=2, stage=2)
    with boxed(decoder_axes(lone.model)):
        placed = place(lone.variables, spec, Layout(min_shard=1, tolerance=1.0))
    served = expert_generation("exchange", placed, layers=2)
    with jax.set_mesh(spec.build()):
        _, tickets = served_alongside(served, slots=8, admission=8)
    for ticket, row in zip(tickets, [*alone, alone[2]], strict=True):
        assert_same_draws(ticket.result(), row)


@pytest.mark.parametrize("finished", [True, False], ids=["prefilled", "prefilling"])
def test_reloaded_weights_share_no_prefix_page_the_old_weights_wrote(finished):
    """A cached prompt page holds keys the old weights computed; after a
    reload the same prompt prefills again and draws what the new weights
    draw alone. That holds too for a prompt still prefilling in pieces of
    three when the reload lands: its first piece kept the old weights'
    keys, so its pages are never shared."""
    bound = task()
    server = Server.from_task(bound, slots=2, capacity=128,
                              cache=PagedKV(page_size=4, pages=40, prefix_cache=True),
                              chunk=3)
    server.submit("1234567", 8, key=0)
    if finished:
        server.run()
    else:
        server.step()
    other = bound.variables.copy({"params": jax.tree.map(lambda leaf: leaf * 1.5, bound.variables["params"])})
    server.reload(other)
    server.run()
    hits = server.prefix_hits
    ticket = server.submit("1234567", 8, key=0)
    server.run()
    assert server.prefix_hits == hits
    assert_same_draws(ticket.result(), bound.bind(other)("1234567", 8, key=0))


@pytest.mark.parametrize("options", [{}, {"cache": PagedKV(page_size=4, pages=3, prefix_cache=True)}],
                         ids=["dense", "paged"])
def test_a_request_cancelled_while_it_waits_leaves_its_peers_running(options):
    """One slot, three requests: the second is cancelled while the first
    runs. The server goes on, the first and third draw what they draw
    alone, and the cancelled one never takes the slot. A seated request
    can no longer be cancelled. The paged pool holds three pages, which the
    third request needs whole, so it seats only once the pages the
    cancelled request was given back are free again."""
    bound = task()
    server = Server.from_task(bound, slots=1, capacity=128, **options)
    tickets = [server.submit(prompt, 5, key=index) for index, prompt in enumerate(PROMPTS[:3])]
    server.step()
    assert not tickets[0].cancel()
    assert tickets[1].cancel()
    for _ in range(64):
        if not (server.queued or server.occupancy):
            break
        server.step()
    assert server.occupancy == 0 and not server.queued, "a request is still waiting for its pages"
    server.run()
    assert tickets[1].cancelled()
    for index in (0, 2):
        assert_same_draws(tickets[index].result(), bound(PROMPTS[index], 5, key=index))


def test_a_text_prompt_through_the_hf_processor_serves_what_the_task_draws():
    """The server derives the same positions from its row cursor as the HF processor."""
    from pathlib import Path

    from dew.interop import PretrainedDecoder

    fixture = Path(__file__).parent / "fixtures/hf/qwen38-dense-tiny"
    bundle = PretrainedDecoder.load(str(fixture), dtype=jnp.float32, max_seq_len=64)
    bound = bundle.text_generation(sampling=Sampling(temperature=0))
    server = Server.from_task(bound, slots=2, capacity=64)
    ticket = server.submit("hello there", 4, key=0)
    server.run()
    np.testing.assert_array_equal(ticket.result().tokens, bound("hello there", 4, key=0).tokens)


def test_a_served_request_is_forced_to_end_at_its_own_budget():
    """ForcedEOS forces EOS at a request's own last token, not at the slots'
    capacity, which a server's rows hold whatever their budget."""
    from dew.sampling import decoding

    forced = (decoding.Greedy(), decoding.ForcedEOS(jnp.array([5], jnp.int32)))
    bound = task(Sampling(temperature=0, logits=forced))
    server = Server.from_task(bound, slots=2, capacity=64)
    ticket = server.submit("12", 3, key=0)
    server.run()
    expected = bound("12", 3, key=0)
    np.testing.assert_array_equal(ticket.result().tokens, expected.tokens)
    assert int(np.asarray(ticket.result().tokens)[0, -1]) == 5


def test_a_served_request_without_a_budget_takes_what_the_tasks_max_length_leaves():
    """A task that declares `max_length` and no `max_new_tokens` sizes a request by what the length
    leaves past its prompt's width; a server built from it sizes the same request alike, alone or
    in a batch whose rows are as wide as the widest."""
    bound = dataclasses.replace(task(Sampling(temperature=0)), max_length=8)
    server = Server.from_task(bound, slots=2, capacity=64)
    ticket = server.submit("123", key=0)
    server.run()
    alone = bound("123", key=0)
    assert int(np.asarray(alone.lengths)[0]) == 5
    assert_same_draws(ticket.result(), alone)
    batch = bound(["12", "1234"], key=0).host()
    served = server(["12", "1234"], key=0)
    assert np.asarray(batch.lengths).tolist() == [int(np.asarray(row.lengths)[0]) for row in served] == [4, 4]
    assert [row.text[0] for row in served] == list(batch.text)


def test_a_padding_positions_value_is_not_part_of_a_served_row():
    """The server strips padding and derives valid-token positions from its cursor."""
    from dew.nn.inputs import ModelInputs

    bound = task(Sampling(temperature=0))
    server = Server.from_task(bound, slots=2, capacity=64)
    inputs = ModelInputs(jnp.array([[0, 1, 2]], jnp.int32),
                         {"attention_mask": jnp.array([[False, True, True]]),
                          "positions": jnp.array([[1, 0, 1]], jnp.int32)})
    ticket = server.submit(inputs, 4, key=0)
    server.run()
    expected = bound(jnp.array([[1, 2]], jnp.int32), 4, key=0)
    np.testing.assert_array_equal(ticket.result().tokens, expected.tokens)


def test_a_server_lays_the_cache_it_names_in_place_of_its_models_own():
    """A server over a model whose own layout quantizes its cache serves through `cache=` the layout it
    names, exactly: an unquantized one, dense or paged (`quantized` None, the value Train 1209's review F2
    found no way to ask for), a paged layout naming no page size in pages of `PAGE_SIZE`; and the model's
    own format in pages of the size it names. A layout beside the pages named over the model's own, or a
    dense cache's naming pages, is refused."""
    from dew.inference.serving import PAGE_SIZE

    bound = task(capacity=2 * PAGE_SIZE)
    quantized = dataclasses.replace(bound, model=bound.model.with_kv_cache(KVCache(quantized="int8")))
    laid = {name: Server.from_task(quantized, slots=2, capacity=2 * PAGE_SIZE, cache=cache).model.kv_cache
            for name, cache in (("dense", DenseKV(KVCache())), ("paged", PagedKV(layout=KVCache())),
                                ("own", PagedKV(page_size=8)))}
    assert {name: (layout.quantized, layout.page_size) for name, layout in laid.items()} == {
        "dense": (None, None), "paged": (None, PAGE_SIZE), "own": ("int8", 8)}
    with pytest.raises(ValueError):
        PagedKV(layout=KVCache(), page_size=8)
    with pytest.raises(ValueError):
        DenseKV(KVCache(page_size=8))


@pytest.mark.parametrize("paged", [True, False], ids=["paged", "dense"])
def test_an_offloaded_cache_serves_what_a_resident_one_serves(paged):
    """A server whose keys and values live in host memory (`KVCache.offloaded`, Hugging Face's offloaded
    cache), each layer's brought to the device for its step and written back after it, serves every
    request what the same server over a resident cache serves, its pool held in pinned host memory: the
    same program over the same values, moved and not recomputed, so the draws are the same bits; a prefix
    cache's host tier beside it is `test_a_host_tier_keeps_prefix_pages_the_pool_reclaims`'s."""
    bound = task()
    resident, offloaded = (Server.from_task(bound, slots=4, capacity=128, admission=2, cache=(
        PagedKV(layout=KVCache(page_size=16, offloaded=held)) if paged else DenseKV(KVCache(offloaded=held))))
                           for held in (False, True))
    pooled = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(offloaded.cache)
              if leaf_name(path) in POOLED]
    assert pooled and all(leaf.sharding.memory_kind == "pinned_host" for leaf in pooled)
    generations = []
    for server in (resident, offloaded):
        tickets = [server.submit(prompt, budget, key=index)
                   for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
        server.run()
        generations.append([ticket.result() for ticket in tickets])
    for mine, theirs in zip(*generations, strict=True):
        assert mine.text == theirs.text
        assert_same_generation(mine, theirs)


def test_a_cache_config_beside_an_offloaded_cache_configures_nothing():
    """transformers reads a generation config's `cache_config` only for its quantized cache, which Dew
    refuses by `cache_implementation`: beside an offloaded cache the source decodes, and a quantized one
    is refused, with its `cache_config` or without."""
    from dew.interop.generation_config import source_decoding

    model = task().model
    settings = {"backend": "quanto", "nbits": 4}
    source_decoding({}, {"cache_implementation": "offloaded", "cache_config": settings}, model, 1, None)
    for controls in ({"cache_implementation": "quantized"},
                     {"cache_implementation": "quantized", "cache_config": settings}):
        with pytest.raises(ValueError):
            source_decoding({}, controls, model, 1, None)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("weights", ["host", "resident"])
@pytest.mark.parametrize("kv_cache", [KVCache(page_size=16), KVCache()], ids=["paged", "dense"])
def test_an_offloaded_caches_scanned_decode_compiles_for_a_gpu(kv_cache, weights):
    """An offloaded cache's decode step over scanned layers compiles for an A100 (`compile_programs`),
    whether the layers' banks lie in host memory (read a layer at a time) or in device memory, held as the
    scan reads them (`layer_names.scanned_store`, a task's resident store, whose cache the scan carries,
    `decoder_stack._scanned_run`): each layer reads and writes its keys and values at its index of a host
    bank, which XLA:GPU takes where each copy keeps the bank's axis in host memory and reshapes in device
    memory (`dew.nn.host_memory`), the one owner of that movement for the stack and the cache alike."""
    from dew.nn.backbones.layer_names import scanned_store
    from dew.nn.kv_cache import offloaded
    from dew.training.ahead import compile_programs

    model = decoder().clone(num_layers=2, max_seq_len=64,
                            kv_cache=dataclasses.replace(kv_cache, offloaded=True))
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))["params"]
    leaves, tree = jax.tree.flatten(params)

    def decoded(*arguments):
        params = jax.tree.unflatten(tree, arguments[:-1])
        # Its layers' banks in host memory, as a held-banks server keeps them, read a layer at a time; or
        # its runs stacked in device memory, as a task's resident store holds them.
        variables = ({"params": {name: jax.device_put(held, jax.memory.Space.Host)
                                 if name.startswith("layers_") else held for name, held in params.items()}}
                     if weights == "host" else scanned_store(model, {"params": params}))
        _, made = model.apply(variables, 2, method=CausalTransformer.init_cache, mutable=["cache"])
        cache = offloaded(made["cache"], model.kv_cache)
        logits, _ = model.apply({**variables, "cache": cache}, arguments[-1], decode=True, mutable=["cache"])
        return logits

    shapes = [jax.ShapeDtypeStruct(leaf.shape, leaf.dtype) for leaf in leaves]
    compile_programs({"decode": (decoded, [*shapes, jax.ShapeDtypeStruct((2, 4), jnp.int32)])}, "sm80")


def test_a_sources_offloaded_cache_generates_what_a_resident_one_does():
    """A source whose generation config names Hugging Face's offloaded cache (`cache_implementation`
    "offloaded") generates over a cache whose keys and values live in host memory
    (`generation_config.source_cache`), what the same task over a resident cache generates; a source
    naming another cache Dew does not keep is refused."""
    from dew.interop.generation_config import source_cache

    bound = task()
    offloaded = dataclasses.replace(bound, model=source_cache({}, {"cache_implementation": "offloaded"},
                                                               bound.model))
    assert offloaded.model.kv_cache.offloaded and not bound.model.kv_cache.offloaded
    assert source_cache({}, {"cache_implementation": "static"}, bound.model) is bound.model
    for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
        mine, theirs = offloaded(prompt, budget, key=index), bound(prompt, budget, key=index)
        assert mine.text == theirs.text
        assert_same_generation(mine, theirs)


KEPT_TEXT = """
import json, sys
import jax
import numpy as np
from dew.inference.serving import Server
from dew.inference.tasks import TextGeneration
from dew.registry import models
from dew.telemetry.compiles import Compiles
from dew.training.ahead import keeping, kept

mode, path = sys.argv[1], sys.argv[2]
model = models.build("causal_transformer", vocab_size=64, emb_features=32, num_layers=1, num_heads=2,
                     mlp_features=64, max_seq_len=64)
variables = model.init(jax.random.key(0), np.zeros((1, 4), np.int32))


def served():
    server = Server.from_task(TextGeneration(model, variables, None), slots=1, capacity=32)
    return [np.asarray(row.host().tokens).tolist() for row in server([[4, 5, 6]], 2, key=0)]


if mode == "keep":
    with keeping() as programs:
        tokens = served()
    saved = programs.save(path)
    # Each kept program by its function's name.
    found = {"kept": sorted({program.called.rsplit(".", 1)[-1] for program in saved.kept.values()}),
             "refused": sorted(programs.refused.values())}
else:
    with kept(path), Compiles(None) as compiles:
        tokens = served()
    # Each program compiled, by its function's name (a compile reports `jit(<function>)`); a trace for
    # shapes alone (`jax.eval_shape`) compiles nothing.
    found = {"compiled": sorted({program.name.removeprefix("jit(").removesuffix(")")
                                 for program in compiles.programs if program.kind == "compiled"})}
print(json.dumps({"tokens": tokens, **found}))
"""
"""A process that serves one request from a text server, keeping its programs (`keep`) or handed them
(`take`), printing its tokens with what it kept and refused or what it compiled."""


def test_a_text_server_serving_under_keeping_keeps_every_program_it_compiles(tmp_path):
    """A text server built and serving within `keeping` keeps each program it compiles and refuses none: the
    programs' formats' chosen layouts are part of what each lowers to, and its checks' tracebacks are held
    as their frames (`HeldTraceback`). A fresh process handed them, with no persistent cache, serves the
    same tokens compiling none of them, the step that chooses its state's layout among them, which its
    tuned lowering finds by its fingerprint."""
    import process_support

    path = str(tmp_path / "text.dew-aot")
    keep = process_support.fresh(KEPT_TEXT, "keep", path)
    assert keep["refused"] == [] and keep["kept"]
    take = process_support.fresh(KEPT_TEXT, "take", path, variables={"JAX_ENABLE_COMPILATION_CACHE": "false"})
    assert not set(take["compiled"]) & set(keep["kept"]) and take["tokens"] == keep["tokens"]
