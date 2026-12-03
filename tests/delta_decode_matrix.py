"""The recurrent decode's check-1 matrix (tests/kernel_matrix.py): a recurrent layer's decode tokens on par
with the portable step's.

Its cells run generation.CHOICES' `delta_decode` (`linear.DELTA_DECODE`): a layer's tokens decoded in turn
after a prefill, through the layer, as a server decodes them, on the kernel the cell names: the fused step
('fused', which takes the layer's conv and gates, and its gated norm where it norms a head) or the step alone
('step'), its recurrent state held in fp32 or bf16 where the layer holds it so. The layers: a gated delta
net, Kimi delta attention and Mamba-2, each at a model's widths. Each token's output, and the conv history
and recurrent state it leaves, are held to the portable step's ('xla', check 1), the layer in float64 the
truth. The other choices a decode token reaches run at their references in both arms (`REFERENCES`,
named), so a cell measures its kernel alone. What a kernel serves is the decode selector's, as the layer
asks it.
"""

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from kernel_matrix import AXES
from reference_error import FEWEST_SEEDS, assert_as_exact
from test_linear_attention import fused_case, fused_layer

from dew.nn.inputs import MixerCall
from dew.nn.kda import KimiDeltaAttention
from dew.nn.kernels import generation
from dew.nn.linear import DELTA_DECODE
from dew.nn.mixers.mamba2 import Mamba2

CHOICES = frozenset({DELTA_DECODE.choice})
"""The generation.CHOICES entries the family's cells run (row 184): the decode selector's."""


REFERENCES = {"grouped_matmul": "xla", "rms_norm": "xla", "short_conv": "xla", "delta_gates": "apart"}
"""The other choices a layer's decode token reaches, each at its generic kernel: its projections, its
norm, its conv and its gates' join."""

DECODED = 4
"""The tokens a cell decodes in turn after its prefill."""


@dataclasses.dataclass(frozen=True)
class Layer:
    """A matrix layer: its module at a dtype (`make`), its draw of variables, cache after a prefill and
    `DECODED` tokens by seed and held state's dtype (`drawn`), the cache's recurrent state's name, its
    state's `[rows, Hv, Dk, Dv]` shape, whether it holds a bf16 state, whether its fused step norms a head
    (`linear.decode_kernel`'s `normed`) and the groups its value heads read (its `groups`: key heads, or
    Mamba-2's B and C groups)."""

    make: Callable
    drawn: Callable
    state: str
    shape: tuple[int, ...]
    holds_bf16: bool
    normed: bool
    groups: int


def _prefilled(module, variables, seed: int, width: int, rows: int = 3):
    """`module`'s cache after a 3-token prefill of `rows` rows and `DECODED` tokens after it, by seed."""
    drawn = np.random.default_rng(seed).standard_normal((rows, 3 + DECODED, width))
    x = jnp.asarray(drawn.astype(np.float32))
    step = MixerCall(decode=True)
    allocated = module.apply(variables, x[:, :1], step, mutable=["cache"])[1]
    cache = module.apply({**variables, **allocated}, x[:, :3], step, mutable=["cache"])[1]["cache"]
    return cache, x[:, 3:]


def _delta_net(seed: int, held, rows: int = 3):
    """A gated delta net's draw of `rows` rows (`fused_case`, Qwen3.5's widths at four heads), its state held
    in `held`."""
    _, variables, cache, token = fused_case(4, 128, rows, jnp.bfloat16, held, seed)
    later = jax.random.normal(jax.random.key(3000 + seed), (token.shape[0], DECODED - 1, token.shape[-1]))
    return variables, cache, jnp.concatenate([token, later.astype(token.dtype)], axis=1)


def _kimi(dtype=jnp.float32):
    """Kimi delta attention at two heads of 128."""
    return KimiDeltaAttention(emb_features=64, num_heads=2, head_dim=128, conv_kernel=4, chunk_size=4,
                              dtype=dtype)


def _mamba2(dtype=jnp.float32):
    """Mamba-2 at four heads of 64 over a group of 128 states (Mamba-2 2.7B's head and state widths)."""
    return Mamba2(emb_features=64, num_heads=4, head_dim=64, state_size=128, n_groups=1, conv_kernel=4,
                  chunk_size=4, norm_eps=1e-5, dtype=dtype)


def _drawn_of(make):
    """A draw of `make()`'s variables by seed, its cache after a prefill of `rows` rows and its tokens
    (`_prefilled`)."""
    def draw(seed: int, held, rows: int = 3):
        del held
        module = make()
        variables = nn.unbox(module.init(jax.random.key(seed), jnp.zeros((rows, 1, 64))))
        return variables, *_prefilled(module, variables, seed, 64, rows)
    return draw


LAYERS = {
    "gated delta net": Layer(lambda dtype=jnp.bfloat16: fused_layer(4, 128, dtype), _delta_net,
                             "recurrent_state", (3, 4, 128, 128), holds_bf16=True, normed=True, groups=2),
    "kimi delta attention": Layer(_kimi, _drawn_of(_kimi), "recurrent_state", (3, 2, 128, 128),
                                  holds_bf16=False, normed=True, groups=2),
    "mamba2": Layer(_mamba2, _drawn_of(_mamba2), "ssm_state", (3, 4, 128, 64), holds_bf16=False,
                    normed=False, groups=1),
}
"""Each layer the decode matrix runs, by its `layer` axis value."""


def _decoded(module, kernel: str, state: str, found: list | None = None):
    """`module`'s `DECODED` tokens decoded in turn on `kernel`: each token's output, and the conv history and
    recurrent state (the cache's `state`) they leave; the routes the tokens take into `found` where given, as
    they trace (a draw's prefill takes the chunked op's, none of the tokens')."""
    def decode(variables, cache, tokens):
        outs = []
        with (generation.chosen(delta_decode=kernel, **REFERENCES), generation.routes() as routes):
            for at in range(DECODED):
                out, after = module.apply({**variables, "cache": cache}, tokens[:, at:at + 1],
                                          MixerCall(decode=True), mutable=["cache"])
                outs.append(out)
                cache = after["cache"]
        if found is not None:
            found.extend(routes)
        return jnp.concatenate(outs, axis=1), cache["conv_state"], cache[state]
    return decode


def _choices(found) -> set[tuple[str, str]]:
    """The recorded routes' choices and kernels."""
    return {(route.choice, route.kernel) for route in found}


def initialized(name: str, **fields) -> Layer:
    """`LAYERS[name]`, a layer its draw initializes (`_drawn_of`), with its module's `fields` replaced: a
    configuration the matrix's axes do not span (Mamba-2 without its conv's bias)."""
    layer = LAYERS[name]

    def make(*args, **options):
        return layer.make(*args, **options).clone(**fields)

    return dataclasses.replace(layer, make=make, drawn=_drawn_of(make))


def on_par(case: tuple[str, ...], layer: Layer | None = None) -> None:
    """A layer's `DECODED` decode tokens of `case` on its kernel (interpreted off a GPU), on par with the
    portable step's (check 1, the layer in float64 the truth: a bf16 layer on widened arguments fixes its
    projections and norm in bf16 and casts its state back, so only the stored state's rounding is the
    contract's); the routes its tokens took, each choice and kernel, its family's (`CHOICES`) at the case's
    kernel and every other choice's at its reference (`REFERENCES`). `layer` the case's own where None, else
    another configuration of it (`initialized`)."""
    named = dict(zip(AXES["delta_decode"], case, strict=True))
    layer = LAYERS[named["layer"]] if layer is None else layer
    held = jnp.dtype(named["state"])
    module = layer.make()
    draw = functools.partial(layer.drawn, held=held)
    # Its routes read from one draw's tokens: a check-1 site's judge pools its map tasks' records, running
    # none.
    found = []
    _decoded(module, named["kernel"], layer.state, found)(*draw(0))
    taken = _choices(found)
    assert all(choice in CHOICES or REFERENCES.get(choice) == kernel for choice, kernel in taken), taken
    assert (DELTA_DECODE.choice, named["kernel"]) in taken
    assert_as_exact(_decoded(module, named["kernel"], layer.state), _decoded(module, "xla", layer.state),
                    draw, "-".join(case), seeds=FEWEST_SEEDS,
                    truth_fn=_decoded(module.clone(dtype=jnp.float64), "xla", layer.state))


