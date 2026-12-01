"""A decode's resident store (`dew.inference.tasks.resident`): a store held on the host has each run of
layers a scanned stack reads stacked there as its one-stage scan reads it, stacked by stage, before it is
placed, and one a task owns on the devices (a load's) at its load, through the host, and the cache its
holders open so, which each step reads and writes where they lie (row 14219), drawing what the stack run
unrolled draws over the same store; a store a task borrows on the devices a layer at a time has its runs
stacked once beside the caller's arrays (row 14305), as a host-memory layout's and a training split's are
not; the weights a released server's reload borrows are read where they lie where laid out as it holds
them."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import Digits, decoder
from serving_support import assert_same_draws, assert_same_generation, stacked_runs
from test_serving import BUDGETS, DELTA_NET, EOS, PROMPTS, VOCAB, hybrid_model, hybrid_task

from dew.inference import RunProcessor, TextGeneration
from dew.inference.serving import Server
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.sampling import Sampling

pytestmark = pytest.mark.usefixtures("scanned_stacks")
"""A task's resident store holds its runs as the scan reads them, which a stack under
`layer_scan="scanned"` does (`scanned_stacks`), every layer unrolled the default (row 4074)."""


def periodic_hybrid_model(vocab_size: int = VOCAB, width: int = 16) -> CausalTransformer:
    """`LM_HYBRID`'s pattern at toy size, two periods of three gated delta nets to an attention layer, which
    a scanned stack runs as one periodic run (`decoder_stages.one_stage_runs`)."""
    return CausalTransformer(
        vocab_size=vocab_size, emb_features=width, num_layers=8, num_heads=2, num_kv_heads=2, head_dim=8,
        mlp_features=2 * width, max_seq_len=64, dtype="float32",
        layer_types=(("linear_attention",) * 3 + ("full_attention",)) * 2,
        kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": DELTA_NET}}})


def host_task(stack=hybrid_model) -> TextGeneration:
    """`stack`'s greedy task (`hybrid_task`) over its drawn weights held on the host, which its resident
    store stacks there before it places them."""
    bound = hybrid_task(stack)
    return bound.bind(jax.device_get(bound.variables))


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
    """A task's one resident store over host weights, its runs held as its scan reads them, draws under the
    scan what the stack run unrolled draws over it, its runs cut onto their layers (`off_stages`); a call
    over it packs no projection of a run in its program, its projections packed in its banks."""
    from dew.nn.kernels import generation
    from dew.nn.projections import pending

    bound = host_task(stack)
    scanned = [bound(prompt, budget, key=index)
               for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    assert "stages" in bound.placed["params"], list(bound.placed["params"])
    assert not [group for group in pending(bound.model, bound.placed) if "stages" in group.path]
    with generation.chosen(layer_scan="plain"):
        for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
            assert_same_draws(bound(prompt, budget, key=index), scanned[index])


def attention_stack() -> CausalTransformer:
    """`model_support.decoder`'s attention layer four times, which a scanned stack runs as one run, their
    attention's and their MLP's projections in groups (`ProjectionGroup`)."""
    return decoder().clone(num_layers=4, max_seq_len=128)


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

    bound = host_task(alternately_quantized_stack)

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


def test_a_run_stacked_by_its_period_keeps_it_once_its_positions_pack_alike():
    """A store whose first and third layers hold their attention's projections packed (`qkv_proj`) and whose
    others hold them apart stacks as one run of period two, and a task's resident store packs the other
    position's group in its bank (`projections.packed_owned`), so its two positions come to hold alike: the
    scan still reads the run by the period it was stacked by (`StackView.layer_structures`), drawing what the
    stack run unrolled draws."""
    from dew.nn.kernels import generation
    from dew.nn.projections import declared_groups, pack_projections

    model = attention_stack()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    alternate = [group for group in declared_groups(model, variables)
                 if group.packed == "qkv_proj" and group.path[0] in ("layers_0", "layers_2")]
    held = jax.device_get(pack_projections(variables, alternate))
    bound = TextGeneration(model, held, RunProcessor(Digits()),
                           sampling=Sampling(temperature=0, eos_token_ids=EOS))
    scanned = [bound(prompt, budget, key=index)
               for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    with generation.chosen(layer_scan="plain"):
        for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
            assert_same_draws(bound(prompt, budget, key=index), scanned[index])


def test_a_one_stage_store_beside_its_frozen_base_runs_unrolled_with_the_base():
    """A one-stage store holding an adapter's factors stacked as the scan reads them and its frozen base on
    its stored layers (a one-stage LoRA run's state joined into its parameters, `dew.training.stages`) runs
    unrolled with each layer's base beside its cut factors (`layer_names.on_layers`): what the same factors
    held a layer at a time compute, bit for bit, one program over one tree."""
    from dew.batch import FROZEN, merge
    from dew.lora import LoRA
    from dew.nn.backbones.layer_names import stacked_rows
    from dew.nn.kernels import generation

    model = attention_stack()
    tokens = jnp.ones((1, 4), jnp.int32)
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(model, model.init(jax.random.key(0), tokens),
                                                                 key=1)
    factors, frozen = adapter.variables["params"], adapter.variables[FROZEN]
    (site,) = adapter.model.stage_sites({"params": merge(factors, frozen)}, 1)
    staged = site.view.stage_form("params", dict(factors), stacked_rows)
    with generation.chosen(layer_scan="plain"):
        split, whole = (jax.jit(adapter.model.apply)({"params": merge(held, frozen)}, tokens)
                        for held in (staged, factors))
    np.testing.assert_array_equal(np.asarray(split), np.asarray(whole))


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


@pytest.mark.parametrize("frozen", ["bias", "kernel"])
def test_a_one_stage_fits_store_split_between_its_bank_and_layers_keeps_its_qkv_apart(frozen):
    """A generation over a one-stage fit's store of a biased attention stack whose attention's biases, or
    its kernels, stayed frozen on their stored layers while the rest trained, stacked in the run's bank as
    its scan reads them (`dew.training.stages`), keeps the attention's QKV apart, where the bank's or the
    layers' kernels packed alone and the layer, biased, read the packed projection with no bias (train
    1531's review, either way), packs its MLP's gate and up, held whole in the bank, there, and draws what
    the same weights held a layer at a time draw."""
    from flax import traverse_util

    from dew.batch import merge
    from dew.nn.backbones.layer_names import stacked_rows
    from dew.nn.projections import pending
    from dew.sampling.text import generate

    model = attention_stack().clone(attention_bias=True)
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    flat = traverse_util.flatten_dict(variables["params"])
    held = {path: leaf for path, leaf in flat.items() if "self_attn" in path and path[-1] == frozen}
    trained = traverse_util.unflatten_dict({path: leaf for path, leaf in flat.items() if path not in held})
    (site,) = model.stage_sites(variables, 1)
    store = {"params": merge(site.view.stage_form("params", trained, stacked_rows),
                             traverse_util.unflatten_dict(held))}
    assert {(group.path[0], group.packed) for group in pending(model, store)} == {("stages", "gate_up_proj")}
    greedy = Sampling(temperature=0)
    assert_same_draws(generate(model, store, [[1, 2, 3, 4]], 6, key=0, sampling=greedy),
                      generate(model, variables, [[1, 2, 3, 4]], 6, key=0, sampling=greedy))


@pytest.mark.parametrize("stacked", [False, True], ids=["a layer at a time", "stacked as its scan reads it"])
def test_a_released_server_reloads_weights_it_borrows_where_they_lie(stacked):
    """A released server reloaded with weights it borrows (`reload(..., borrowed=True)`, an episode
    collector's cohort's snapshot of its trainer's tree, held unchanged while the cohort is served) serves
    each leaf already on its placement and in its dtype, laid out as its store holds it, as it is: a store
    stacked as its scan reads it (a one-stage fit's) every leaf, its banks among them, never cut onto its
    layers and stacked again; a store a layer at a time the leaves outside its runs, its runs stacked into
    banks of the server's (row 14305), where a reload of its own places a copy of every leaf (train 1531's
    review: each later cohort copied its trainer's tree); both draw alike."""
    from dew.nn.backbones.layer_names import scanned_store

    model = attention_stack()
    init = jax.jit(lambda *args: nn.unbox(model.init(*args)))
    params = init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))
    params = scanned_store(model, params) if stacked else params
    task = TextGeneration(model, params, RunProcessor(Digits()),
                          sampling=Sampling(temperature=0, eos_token_ids=None))
    trained = jax.tree.map(lambda leaf: leaf * 1.5, params)

    def buffers(tree) -> dict[str, int]:
        return {jax.tree_util.keystr(path): leaf.unsafe_buffer_pointer()
                for path, leaf in jax.tree_util.tree_leaves_with_path(tree)}

    given = buffers(trained)
    shared, banks, drawn = {}, {}, {}
    for borrowed in (True, False):
        server = Server.from_task(task, slots=2, capacity=128)
        server.release()
        server.reload(trained, borrowed=borrowed)
        served = buffers(server.variables)
        shared[borrowed] = {path for path, pointer in served.items() if given.get(path) == pointer}
        banks[borrowed] = {pointer for path, pointer in served.items() if "'stages'" in path}
        drawn[borrowed] = server([[3, 4, 5]], 5, key=3)
    outside = {path for path in given if "layers_" not in path}
    assert not shared[False], shared
    assert shared[True] == (set(given) if stacked else outside), shared
    if not stacked:
        assert banks[True] and not banks[True] & set(given.values()), banks
    for actual, expected in zip(drawn[True], drawn[False], strict=True):
        assert_same_generation(actual, expected)


def test_a_rule_quantizing_one_layers_queries_packs_no_qkv_of_its_runs_bank():
    """A quantization whose rule selects one later layer's queries alone (`layers_3/self_attn/q_proj`) keeps
    that layer's QKV apart where its store holds the run a layer at a time, the other layers' packing; where
    the store holds the run stacked as its scan reads it, one bank of the four layers, it packs no QKV of the
    bank, whose every layer packs at once, and packs its MLP's gate and up, which no rule selects: its rules
    read at each of the bank's layers' own paths, which they name, not at the bank's (`stages/...`), which
    none does, nor at its first layer's alone (`projections._selected_alike`)."""
    pytest.importorskip("qwix")
    from dew.nn.backbones.layer_names import scanned_store
    from dew.nn.projections import pending
    from dew.quantization import Quantization

    model = Quantization(patterns=("layers_3/self_attn/q_proj",)).apply(attention_stack())
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    (site,) = model.stage_sites(variables, 1)
    assert site.view.groups == ((0, 4),), site.view.groups
    layered = {(group.path[0], group.packed) for group in pending(model, variables)}
    assert {name for name, packed in layered if packed == "qkv_proj"} == {"layers_0", "layers_1", "layers_2"}
    assert {group.packed for group in pending(model, scanned_store(model, variables))} == {"gate_up_proj"}


def banked_beside_rows(model: CausalTransformer, variables) -> dict:
    """`variables` held as a run banked beside its layers' rows: every leaf but each layer's MLP down
    projection stacked under the run's name, as a frozen base banked once holds it
    (`dew.training.execution.banked_frozen`), and the down projections on their layers, as a policy's
    thawed leaves are joined beside it (`decoder_stack.banked_collections`)."""
    from flax import traverse_util

    from dew.inference.banks import banked

    (site,) = model.bank_sites(variables)
    params = traverse_util.flatten_dict(dict(variables["params"]), sep="/")
    thawed = {path: leaf for path, leaf in params.items() if "/mlp/down_proj/" in path}
    base = banked(traverse_util.unflatten_dict({path: leaf for path, leaf in params.items()
                                                if path not in thawed}, sep="/"),
                  (site,), lambda rows, path: np.stack(rows))
    return {**variables, "params": {**base, **traverse_util.unflatten_dict(thawed, sep="/")}}


def test_a_run_banked_beside_its_layers_rows_draws_what_its_layers_draw():
    """A store holding a run's frozen base banked under the run's name and each layer's thawed down
    projection on its layer, on the host, keeps that form in a task's resident store, the scan stacking the
    rows into the bank as it reads them: it draws what the same weights held a layer at a time draw (train
    1527's review: the rows were stacked by stage beside the bank, whose whole base the scan's form then
    overwrote with them)."""
    model = attention_stack()
    variables = jax.device_get(nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))))
    split = banked_beside_rows(model, variables)
    assert {"layers_0_3", "layers_0"} <= set(split["params"]), list(split["params"])
    sampling = Sampling(temperature=0, eos_token_ids=EOS)
    rows, layered = (TextGeneration(model, held, RunProcessor(Digits()), sampling=sampling)
                     for held in (split, variables))
    for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
        assert_same_draws(rows(prompt, budget, key=index), layered(prompt, budget, key=index))


def test_a_borrowed_store_on_the_devices_stacks_each_run_once_beside_its_callers_arrays():
    """A task over weights a jitted init left on the devices a layer at a time (borrowed) stacks each run its
    scan reads once, where its rows lie, into banks of its own (`tasks.resident`): every array its caller
    holds stays whole, each leaf outside its runs is the caller's at its path, and no decode step stacks a run
    of its weights or states again, where each step had concatenated every run into a bank and dropped it
    (row 14305, M-IG-32: the step 3.26 times the unrolled one's at Qwen3-30B-A3B's layers); its scan over the
    banks draws what a task over the caller's own rows draws unrolled."""
    from dew.nn.backbones.layer_names import stacked_by_stage
    from dew.nn.kernels import generation

    model = periodic_hybrid_model()
    init = jax.jit(lambda *args: nn.unbox(model.init(*args)))
    params = init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))

    def task() -> TextGeneration:
        return TextGeneration(model, params, RunProcessor(Digits()),
                              sampling=Sampling(temperature=0, eos_token_ids=EOS))

    bound = task()
    given = dict(jax.tree_util.tree_leaves_with_path(params))
    placed = bound.placed
    outside = {path: leaf for path, leaf in jax.tree_util.tree_leaves_with_path(placed)
               if "'stages'" not in jax.tree_util.keystr(path)}
    assert stacked_by_stage(placed["params"]) and not any(leaf.is_deleted() for leaf in given.values())
    assert outside and all(given.get(path) is leaf for path, leaf in outside.items()), list(outside)
    assert not (stacked := stacked_runs(model, params, 4, held=placed)), stacked
    scanned = [bound(prompt, budget, key=index)
               for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    with generation.chosen(layer_scan="plain"):
        rows = task()
        for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
            assert_same_draws(rows(prompt, budget, key=index), scanned[index])


def test_a_store_its_layout_banks_in_host_memory_is_read_where_it_lies():
    """A store whose layout keeps its layers in host memory, a bank a layer (an unscanned stack's banks,
    `dew.inference.banks`, each layer fetched as it is read), is read where it lies under a scanned stack
    (`tasks.resident`): every leaf its layout placed, in host memory still, no run stacked onto the devices
    beside it (row 14305's review: its rows would have stacked out of host memory)."""
    from bank_support import SelectedReads, fixture, host_layout
    from model_support import stacked as stacking

    from dew.inference.banks import HeldBanks
    from dew.inference.tasks import resident

    with stacking(scanned=False):
        model, variables, *_ = fixture("root")
        (site,) = model.bank_sites(variables)
        hosted = SelectedReads(HeldBanks(variables), model.bank_sites(variables)).place(
            model, layout=host_layout(site))
    with stacking(scanned=True):
        placed = resident(model, hosted)
    kinds = {jax.tree_util.keystr(path): leaf.sharding.memory_kind
             for path, leaf in jax.tree_util.tree_leaves_with_path(hosted)}
    assert "pinned_host" in kinds.values()
    assert {jax.tree_util.keystr(path): leaf.sharding.memory_kind
            for path, leaf in jax.tree_util.tree_leaves_with_path(placed)} == kinds


def test_a_task_over_a_training_split_its_copies_and_its_server_read_it_where_it_lies():
    """A task handed a tree split for training (`dew.batch.freeze`, as a trainer's snapshot binds it), which
    it holds whole, a copy of it under other sampling (as an episode cohort serves its policy) and the
    server built from that copy read every leaf where the caller holds it: no run of its frozen layers
    stacked into a bank beside the caller's arrays (train 1536's review, F3: the task's whole view hid the
    split from `tasks.resident`; its fix's review: a copy lost it, and the server placed the task's weights
    again)."""
    from dataclasses import replace

    from dew.batch import freeze, thaw

    def buffers(tree) -> dict[str, int]:
        return {jax.tree_util.keystr(path): leaf.unsafe_buffer_pointer()
                for path, leaf in jax.tree_util.tree_leaves_with_path(thaw(tree))}

    bound = hybrid_task(periodic_hybrid_model)
    split = freeze(bound.variables, lambda path: not any(key.startswith("layers_") for key in path))
    task = replace(bound.bind(split), sampling=Sampling(temperature=0, eos_token_ids=None))
    assert buffers(task.placed) == buffers(split)
    server = Server.from_task(task, slots=2, capacity=64)
    assert buffers(server.variables) == buffers(split)


def test_a_store_a_task_owns_on_the_devices_stacks_each_run_once_handing_its_layers_over():
    """A store a task owns on the devices (a load's, `projections.staged_owned`) has each run its scan reads
    stacked by stage through the host, each layer's arrays given up as its run's bank is placed, so the
    devices hold one copy of the weights; no decode step stacks a run of its weights or states again (row
    14219, where every step stacked a load's runs into their banks), and it draws what the same weights
    held on the host draw (`tasks.resident`'s stacking)."""
    from dew.nn.backbones.layer_names import stacked_by_stage
    from dew.nn.projections import packed_owned, staged_owned

    bound = hybrid_task(periodic_hybrid_model)
    given = jax.tree.map(jnp.array, bound.variables)
    layers = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(given)
              if "layers_" in jax.tree_util.keystr(path)]
    owned = staged_owned(bound.model, packed_owned(bound.model, given))
    assert stacked_by_stage(owned["params"]) and all(leaf.is_deleted() for leaf in layers)
    assert not (stacked := stacked_runs(bound.model, bound.variables, 4, held=owned)), stacked
    loaded, host = bound.bind(owned), host_task(periodic_hybrid_model)
    for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
        assert_same_generation(loaded(prompt, budget, key=index), host(prompt, budget, key=index))


def test_a_loaded_tasks_store_holds_its_runs_as_its_scan_reads_them():
    """A task `dew.pipeline` loads from a source holds each run its scan reads stacked by stage, its load's
    (row 14219: every decode step stacked a loaded store's runs into their banks), so no decode step over
    its weights and the cache its holders open stacks a run of them."""
    from pathlib import Path

    import dew
    from dew.nn.backbones.layer_names import stacked_by_stage, stored_layers

    source = Path(__file__).resolve().parent / "fixtures" / "hf" / "llama-tiny"
    task = dew.pipeline(str(source), dtype="float32")
    assert isinstance(task, TextGeneration) and stacked_by_stage(task.variables["params"])
    layered = stored_layers(task.model, task.variables)
    assert not (stacked := stacked_runs(task.model, layered, 2, held=task.placed)), stacked


def test_a_quantized_stacked_store_shares_the_runs_no_rule_quantizes():
    """A task over a store whose runs are stacked (a load's) quantized by a rule naming its MLPs alone: its
    runs stack again as the scan reads them, each bank no rule quantizes the source's own array (no second
    copy of it beside the quantized weights), and it draws what the same quantization of the store held a
    layer at a time draws."""
    pytest.importorskip("qwix")
    from dew.nn.backbones.layer_names import stacked_by_stage
    from dew.nn.projections import packed_owned, staged_owned
    from dew.quantization import Quantization

    bound = hybrid_task(periodic_hybrid_model)
    owned = bound.bind(staged_owned(bound.model, packed_owned(bound.model, jax.tree.map(jnp.array,
                                                                                       bound.variables))))
    spec = Quantization(weight_only=True, patterns=(".*/mlp/.*_proj",))
    served = owned.quantized(spec)
    assert stacked_by_stage(served.variables["params"])
    source = {id(leaf) for leaf in jax.tree.leaves(owned.variables)}
    shared = [jax.tree_util.keystr(path) for path, leaf in
              jax.tree_util.tree_leaves_with_path(served.variables) if id(leaf) in source]
    assert any("stages" in path for path in shared) and not any("mlp" in path for path in shared), shared
    layered = bound.quantized(spec)
    for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
        assert_same_draws(served(prompt, budget, key=index), layered(prompt, budget, key=index))


def owned_task(model: CausalTransformer, variables) -> TextGeneration:
    """A greedy task over a copy of `variables` it owns, as a load holds them (`projections.packed_owned`,
    `projections.staged_owned`): packed, its runs stacked by stage."""
    from dew.nn.projections import packed_owned, staged_owned

    owned = staged_owned(model, packed_owned(model, jax.tree.map(jnp.array, variables)))
    return TextGeneration(model, owned, RunProcessor(Digits()),
                          sampling=Sampling(temperature=0, eos_token_ids=EOS))


def test_quantizing_a_mixed_store_gives_up_none_of_its_tasks_arrays():
    """A task over a store a one-stage fit holds (its blocks stacked by stage, its other leaves on their
    layers beside them, `mixed_store`), quantized by a rule naming its MLPs: the quantization gives up
    none of the arrays the task holds (the leaves on its layers it stacks where they lie), and the task
    draws after it as it drew before."""
    pytest.importorskip("qwix")
    from dew.quantization import Quantization

    model = attention_stack()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    task = TextGeneration(model, mixed_store(model, variables), RunProcessor(Digits()),
                          sampling=Sampling(temperature=0, eos_token_ids=EOS))
    before = [task(prompt, budget, key=index)
              for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True))]
    task.quantized(Quantization(weight_only=True, patterns=(".*/mlp/.*_proj",)))
    held = [leaf for leaf in jax.tree.leaves(task.variables) if isinstance(leaf, jax.Array)]
    assert not any(leaf.is_deleted() for leaf in held)
    for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
        assert_same_generation(task(prompt, budget, key=index), before[index])


def test_a_rule_naming_one_layer_quantizes_a_stacked_store_into_arrays():
    """A loaded task's stacked store quantized by a rule naming one layer's down projection: that layer
    leaves its run, and the layers left as stored hold arrays (`layer_names.materialized`), no row read as it
    is read (`StoredRow`), which a program would not take; the task draws what the same quantization of the
    store held a layer at a time draws."""
    pytest.importorskip("qwix")
    from dew.quantization import Quantization

    model = attention_stack()
    variables = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    spec = Quantization(weight_only=True, patterns=("layers_0/mlp/down_proj",))
    served = owned_task(model, variables).quantized(spec)
    assert all(isinstance(leaf, (jax.Array, np.ndarray)) for leaf in jax.tree.leaves(served.variables))
    layered = TextGeneration(model, variables, RunProcessor(Digits()),
                             sampling=Sampling(temperature=0, eos_token_ids=EOS)).quantized(spec)
    for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
        assert_same_draws(served(prompt, budget, key=index), layered(prompt, budget, key=index))


def test_a_reload_refuses_unlike_layers_before_its_runs_stack():
    """A server over a host store, its runs held stacked as its scan reads them, refuses a reload whose
    layers' down projections hold integers in one layer and floats in the next, as it refuses one such leaf
    a layer at a time: each layer's leaf is checked against the served leaf before the run stacks (train
    1527's review: stacked first, int32 beside float32 promoted to float64 and read as a float cast)."""
    from dew.inference.serving import Server

    bound = host_task(attention_stack)
    server = Server.from_task(bound, slots=2, capacity=64)
    assert "stages" in server.variables["params"], list(server.variables["params"])
    incoming = jax.device_get(nn.unbox(bound.model.init(jax.random.key(1), jnp.ones((1, 2), jnp.int32))))
    first = incoming["params"]["layers_0"]
    kernel = np.ones(first["mlp"]["down_proj"]["kernel"].shape, np.int32)
    unlike = {**first, "mlp": {**first["mlp"], "down_proj": {**first["mlp"]["down_proj"], "kernel": kernel}}}
    with pytest.raises(ValueError):
        server.reload({**incoming, "params": {**incoming["params"], "layers_0": unlike}})


def mixed_store(model: CausalTransformer, variables) -> dict:
    """`variables` as a one-stage fit that trains the blocks alone holds them, joined into its parameters: the
    blocks stacked by stage (`StackView.stage_form`), every other leaf on its layer beside them, as its frozen
    base is held (`dew.training.stages`)."""
    from dew.nn.backbones.layer_names import stacked_rows

    (site,) = model.stage_sites(variables, 1)
    params = dict(variables["params"])
    layers = [name for name in params if name.startswith("layers_")]
    blocks = {name: {"mlp": params[name]["mlp"]} for name in layers}
    frozen = {name: {key: value for key, value in params[name].items() if key != "mlp"} for name in layers}
    stacked_blocks = site.view.stage_form("params", blocks, stacked_rows)
    return {**variables, "params": {**params, **frozen, **stacked_blocks}}


def pipelined_store(model: CausalTransformer, variables) -> dict:
    """`variables` stacked over two pipeline stages, as a pipelined fit's state holds them
    (`StackView.stage_form` over `stage_sites` at two stages)."""
    from dew.nn.backbones.layer_names import stacked_rows

    (site,) = model.stage_sites(variables, 2)
    return {**variables, "params": site.view.stage_form("params", dict(variables["params"]), stacked_rows)}


RELOADED = {"beside-frozen": (mixed_store, "scanned", False),
            "two-stages": (pipelined_store, "scanned", False),
            "two-stages-plain": (pipelined_store, "plain", True)}
"""A served store's layout, the stack choice its server is made under, and whether the weights it reloads
arrive held as the served ones are (a pipelined fit's snapshot) rather than a layer at a time."""


@pytest.mark.parametrize(("written", "read"), [("scanned", "plain"), ("plain", "scanned")])
def test_a_pipelined_store_is_read_as_its_writer_stacked_it_whatever_its_reader_runs(written, read):
    """A store a pipeline over two stages stacked by stage under one stack choice, `stages/layers_0_1` as a
    scanned writer holds a stage's two layers and a layer each as an unrolled one does, served off its
    stage mesh under the other, draws what a task over the same weights a layer at a time draws: its runs
    are read from its own keys, never from the reader's choice (train 1554's review, F1: a plain reader cut a
    scanned writer's `stages/layers_0_1` into layers the store does not hold)."""
    from dew.nn.kernels import generation

    model = attention_stack()
    variables = jax.device_get(nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32))))
    with generation.chosen(layer_scan=written):
        held = pipelined_store(model, variables)
    sampling = Sampling(temperature=0, eos_token_ids=EOS)
    with generation.chosen(layer_scan=read):
        stacked = TextGeneration(model, held, RunProcessor(Digits()), sampling=sampling)
        layered = TextGeneration(model, variables, RunProcessor(Digits()), sampling=sampling)
        for index, (prompt, budget) in enumerate(zip(PROMPTS, BUDGETS, strict=True)):
            assert_same_draws(stacked(prompt, budget, key=index), layered(prompt, budget, key=index))


@pytest.mark.parametrize("case", RELOADED)
def test_a_server_over_a_stacked_store_reloads_weights_into_its_own_layout(case):
    """A server over a store holding its runs stacked by stage as a fit holds them, its blocks alone beside
    its frozen leaves on their layers or its whole stack over two pipeline stages (planned a bank a layer
    under `layer_scan="plain"`), reloads weights held a layer at a time, or a pipelined snapshot planned
    alike, into its own layout (`layer_names.restaged`) from a thread making no such choice, and draws what
    a task over those weights draws (a confirm review of train 1527's fixes: the reload stacked every layer
    whole on one stage, which the first store refused and the second placed over its own banks, and read a
    snapshot by the reloading thread's choice)."""
    from dew.inference.serving import Server
    from dew.nn.kernels import generation

    held, scan, staged = RELOADED[case]
    model = attention_stack()
    tokens = jnp.ones((1, 2), jnp.int32)
    variables, other = (jax.device_get(nn.unbox(model.init(jax.random.key(seed), tokens))) for seed in (0, 1))
    sampling = Sampling(temperature=0, eos_token_ids=EOS)
    with generation.chosen(layer_scan=scan):
        server = Server.from_task(TextGeneration(model, held(model, variables), RunProcessor(Digits()),
                                                 sampling=sampling), slots=2, capacity=64)
        incoming = held(model, other) if staged else other
    assert "stages" in server.variables["params"], list(server.variables["params"])
    server.reload(incoming)
    alone = TextGeneration(model, other, RunProcessor(Digits()), sampling=sampling)
    for index, (prompt, budget) in enumerate(zip(PROMPTS[:2], BUDGETS[:2], strict=True)):
        assert_same_draws(server([prompt], budget, key=index)[0], alone(prompt, budget, key=index))


def test_saved_weights_pack_as_their_served_copy_packs_them_whatever_their_dtypes():
    """A run's saved weights, a query kernel kept fp32 beside its key and value kernels in bf16, pack as the
    served copy that packed them alike once cast (`projections.packed_like`, what a loaded task's
    quantization reads), the packed kernel each member's saved values in the widest of their dtypes (Sol's
    second review of row 14338's head, P0: the saved tree was judged again and its mixed group left
    unpacked, which the quantization looked up by the packed name)."""
    from dew.nn.backbones.layer_names import stored_layers
    from dew.nn.projections import packed_like, packed_owned

    model = CausalTransformer(vocab_size=16, emb_features=16, num_layers=2, num_heads=2, mlp_features=32,
                              max_seq_len=16, dtype="bfloat16")
    drawn = jax.device_get(nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 4), jnp.int32))))
    served = stored_layers(model, packed_owned(model, jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16),
                                                                   drawn)))
    unpacked = drawn["params"]["layers_0"]["self_attn"]
    packed_names = set(served["params"]["layers_0"]["self_attn"]) - set(unpacked)
    members = sorted(set(unpacked) - set(served["params"]["layers_0"]["self_attn"]))
    assert packed_names and len(members) > 1
    query = members[0]
    saved = jax.tree_util.tree_map_with_path(
        lambda path, leaf: leaf if f"'{query}'" in jax.tree_util.keystr(path) else leaf.astype(jnp.bfloat16),
        drawn)
    attention = packed_like(model, saved, served)["params"]["layers_0"]["self_attn"]
    # The same saved values, all fp32, packed by the load's own packing, which packs a group of one dtype.
    widened = packed_owned(model, jax.tree.map(lambda leaf: np.asarray(leaf, np.float32), saved))
    [name] = packed_names
    expected = widened["params"]["layers_0"]["self_attn"][name]["kernel"]
    assert attention[name]["kernel"].dtype == np.float32
    np.testing.assert_array_equal(attention[name]["kernel"], expected)
