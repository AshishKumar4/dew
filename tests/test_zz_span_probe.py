"""Probe (not for landing): the residual-read pass's period scan in a training step's gradient, its saved
residuals' shapes by the scan that stacks them."""

import math

import jax
import jax.numpy as jnp
import pytest

from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import ResidualReads, TimeReads


@pytest.mark.parametrize("blocks", [3, 5])
def test_probe(blocks):
    from test_loop import DELTA_NETS, tiny

    reads = ResidualReads(4, TimeReads(3), previous_weight=0.5)
    layers = 4 * (blocks + 1)
    model = tiny(num_layers=layers, dtype="float32", kinds=DELTA_NETS,
                 layer_types=(("linear_attention",) * 3 + ("full_attention",)) * (blocks + 1),
                 loop=Loop(3, layers=(4, layers), step_norm=False, rule=reads))
    ids = jnp.zeros((2, 8), jnp.int32)
    tree = jax.eval_shape(model.init, jax.random.key(0), ids)

    def loss(params):
        return jnp.sum(model.apply({**tree, "params": params}, ids, train=True))

    closed = jax.make_jaxpr(jax.grad(loss))(tree["params"])

    def walk(jaxpr, depth=0):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "scan":
                length = eqn.params["length"]
                outs = [tuple(v.aval.shape) for v in eqn.outvars]
                big = sorted({shape for shape in outs if len(shape) >= 3 and shape[:2] == (length, length)})
                total = sum(math.prod(shape) for shape in outs)
                print(f"PROBE blocks={blocks} depth={depth} scan length={length} reverse={eqn.params['reverse']} total={total}"
                      f" outs={len(outs)} big={big}")
            for param in eqn.params.values():
                for each in param if isinstance(param, tuple | list) else (param,):
                    inner = getattr(each, "jaxpr", each)
                    if hasattr(inner, "eqns"):
                        walk(inner, depth + 1)

    walk(closed.jaxpr)
