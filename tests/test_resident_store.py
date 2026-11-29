"""A decode's resident store (`dew.inference.tasks.resident`): each run of layers a scanned stack reads
held as its one-stage scan reads it, stacked by stage, and the cache its holders open so, which each step
reads and writes where they lie (row 14219), drawing what the stack run unrolled draws over the same store."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import Digits, decoder
from serving_support import assert_same_draws, stacked_runs
from test_serving import BUDGETS, DELTA_NET, EOS, PROMPTS, VOCAB, hybrid_model, hybrid_task

from dew.inference import RunProcessor, TextGeneration
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.sampling import Sampling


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
    bound = TextGeneration(model, pack_projections(variables, alternate), RunProcessor(Digits()),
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
    from dew.nn.backbones.decoder_stack import stacked_rows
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
