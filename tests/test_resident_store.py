"""A decode's resident store (`dew.inference.tasks.resident`): each run of layers a scanned stack reads
held as its one-stage scan reads it, stacked by stage, and the cache its holders open so, which each step
reads and writes where they lie (row 14219), drawing what the stack run unrolled draws over the same store."""

import jax
import jax.numpy as jnp
import pytest
from flax import linen as nn
from model_support import decoder
from serving_support import assert_same_draws, stacked_runs
from test_serving import BUDGETS, DELTA_NET, PROMPTS, VOCAB, hybrid_model, hybrid_task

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
