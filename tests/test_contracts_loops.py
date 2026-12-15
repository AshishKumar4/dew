"""Derivative contracts of a looped block's own seams (`contract_support.assert_contract`): a residual-read
pass's span (`dew.nn.backbones.spanned`)."""

import functools

import jax
import jax.numpy as jnp
from contract_support import assert_contract, normal_draw
from flax import linen as nn

from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import ResidualReads, TimeReads


def test_a_residual_read_pass_holds_every_order_through_its_span():
    """A training step's later residual-read passes, each pass's sub-blocks one scan of their period whose
    reverse rebuilds each sub-block's finished offsets from the final ones, each written once by its own
    sub-block (`spanned.spanned_run`): its logits as a function of its token table, at every order, against
    the plain formula, the same passes with every sub-block traced apart (an inference call's)."""
    from test_loop import DELTA_NETS, tiny

    reads = ResidualReads(4, TimeReads(3), previous_weight=0.5)
    model = tiny(num_layers=12, dtype="float32", kinds=DELTA_NETS,
                 layer_types=(("linear_attention",) * 3 + ("full_attention",)) * 3,
                 loop=Loop(3, layers=(4, 12), step_norm=False, rule=reads))
    ids = jnp.asarray([[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]], jnp.int32)
    variables = nn.unbox(model.init(jax.random.key(0), ids))
    held = variables["params"]["embed_tokens"]

    def logits(table, *, train: bool):
        params = {**variables["params"], "embed_tokens": {**held, "embedding": table}}
        return model.apply({**variables, "params": params}, ids, train=train)

    table = held["embedding"]
    (direction,) = normal_draw(16804, table.shape)
    (cotangent,) = normal_draw(16805, (*ids.shape, model.vocab_size))
    assert_contract(functools.partial(logits, train=True), (table,), (direction,), cotangent,
                    "a residual-read pass's span", plain_fn=functools.partial(logits, train=False))
