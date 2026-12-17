"""Derivative contracts of a looped block's own seams (`contract_support.assert_contract`): a residual-read
pass's span (`dew.nn.backbones.spanned`)."""

import functools

import jax
import jax.numpy as jnp
import pytest
from contract_support import assert_contract, normal_draw
from flax import linen as nn

from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import ResidualReads, TimeReads

FIRST_ORDERS = ("primal", "jvp", "vjp")
"""The first orders, a function's value and its derivatives forward and back."""

SPAN_CASES = {"attention layers": (FIRST_ORDERS, "both"),
              "attention layers, their gradient's forward derivative": (("jvp of grad",), "both"),
              "attention layers, their passes recomputed": (FIRST_ORDERS, "both"),
              "attention layers, their passes recomputed, their gradient's forward derivative": (
                  ("jvp of grad",), "local"),
              "experts reading their router's sown scores": (FIRST_ORDERS, "local"),
              "attention layers under a rung keeping a named residual": (FIRST_ORDERS, "local"),
              "a context read by every layer": (FIRST_ORDERS, "local")}
"""The span contract's models, each by the orders it holds and where (`assert_contract`'s `placement`):
two sub-blocks of three attention layers a pass, at the orders a seam bound through the binder holds
(`contract_support.BOUND_ORDERS`, the span's `bind`), its second order a case apart, each on one device
and on training's mesh of two (every order in one case took 427 s); the same with every layer's
feed-forward an expert mixture whose router's sown scores the function reads (a balance loss's input), its
first orders on one device (a grouped product's grad of grad runs in neither arm); and the same with every
layer reading a cross-attention context, the function's operand too, its first orders on one device. Each
span keeps its sub-blocks' residuals for its reverse where the run recomputes nothing, and where the loop
recomputes its passes (`Loop.remat`, `spanned.recomputed_pass`) keeps its endpoints alone, its reverse
recomputing each sub-block: the first orders on both, the second on one device. Under a rung keeping a named
residual, a first pass's span keeps its sub-blocks' pullbacks, the rung's own checkpoints', and a later
pass's its endpoints, whose reverse recomputes each sub-block (row 17070): the first orders on one device."""


@pytest.mark.parametrize("case", sorted(SPAN_CASES))
def test_a_residual_read_pass_holds_every_order_through_its_span(case):
    """A training step's later residual-read passes, each pass's two sub-blocks of three attention layers one
    scan of their period whose reverse rebuilds each sub-block's finished offsets from the final ones, each
    written once by its own sub-block (`spanned.spanned_run`), every value its sub-blocks sow and every
    context they read reaching its derivative: its output as a function of its token table (and its
    context), at its case's orders, against the plain formula, the same passes with every sub-block traced
    apart (an inference call's)."""
    from test_loop import tiny

    from dew.nn.backbones.decoder_block import Mixture, RematPolicy
    from dew.nn.cross_attention import CrossAttention
    from dew.nn.inputs import CONTEXT, CONTEXT_LENGTHS
    from dew.nn.moe import ROUTER_COLLECTION
    from dew.nn.residuals import Residual

    shape = {"experts reading their router's sown scores": {"mixture": Mixture(experts=4, top_k=2)},
             "attention layers under a rung keeping a named residual": {
                 "remat": RematPolicy(save=(Residual.GATED_PRODUCT,))},
             "a context read by every layer": {
                 "cross_attention": CrossAttention(layer_ids=tuple(range(6)), context_length=3,
                                                   context_features=8)}}.get(case, {})
    model = tiny(num_layers=6, dtype="float32", **shape,
                 loop=Loop(3, layers=(0, 6), step_norm=False, rule=ResidualReads(3, TimeReads(3)),
                           remat="recomputed" in case))
    ids = jnp.asarray([[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]], jnp.int32)
    crossed = case == "a context read by every layer"
    (context,) = normal_draw(16806, (2, 3, 8))
    conditioning = ({"conditioning": {CONTEXT: context, CONTEXT_LENGTHS: jnp.asarray([3, 2], jnp.int32)}}
                    if crossed else {})
    variables = nn.unbox(model.init(jax.random.key(0), ids, **conditioning))
    held = variables["params"]["embed_tokens"]

    def output(table, *given, train: bool):
        params = {**variables["params"], "embed_tokens": {**held, "embedding": table}}
        called = {"conditioning": {CONTEXT: given[0], CONTEXT_LENGTHS: jnp.asarray([3, 2], jnp.int32)}
                  } if crossed else {}
        if case == "experts reading their router's sown scores":
            logits, sown = model.apply({**variables, "params": params}, ids, train=train,
                                       mutable=[ROUTER_COLLECTION])
            scores = [leaf for leaf in jax.tree.leaves(sown) if jnp.issubdtype(leaf.dtype, jnp.inexact)]
            return logits + sum(jnp.sum(jnp.square(leaf)) for leaf in scores)
        return model.apply({**variables, "params": params}, ids, train=train, **called)

    table = held["embedding"]
    operands = (table, context) if crossed else (table,)
    directions = normal_draw(16804, *(operand.shape for operand in operands))
    shaped = jax.eval_shape(functools.partial(output, train=False), *operands)
    (cotangent,) = normal_draw(16805, shaped.shape)
    taking, placement = SPAN_CASES[case]
    assert_contract(functools.partial(output, train=True), operands, directions, cotangent,
                    f"a residual-read pass's span: {case}", plain_fn=functools.partial(output, train=False),
                    taking=taking, placement=placement)
