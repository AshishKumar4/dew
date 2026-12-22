"""A decoder's cache opens as its holders state it, tracing no forward: a scanned stack's stage-local store
opens its cache as its scan reads it, as its decode over none opens it and as its prefill and step leave it,
leaf for leaf in tree, shape and dtype."""

import jax
import jax.extend
import jax.numpy as jnp
import pytest
from flax import linen as nn
from model_support import compiled_init
from test_mixers import COMPRESSED, KIND_FIELDS, tiny

from dew.nn.backbones.causal_transformer import LayerKind
from dew.nn.backbones.layer_names import stacked_rows
from dew.registry import mixers

ROWS, PROMPT = 2, 4

PRODUCTS = frozenset({"dot_general", "conv_general_dilated", "ragged_dot_general"})
"""The primitives a forward computes by, none of which opening a cache traces."""


def primitives(jaxpr) -> set[str]:
    """Every primitive `jaxpr` and the jaxprs it holds bind."""
    return {eqn.primitive.name for eqn in jaxpr.eqns} | {
        name for eqn in jaxpr.eqns for inner in jax.extend.core.jaxprs_in_params(eqn.params)
        for name in primitives(inner)}


def typed(cache) -> dict[str, tuple[tuple[int, ...], jnp.dtype]]:
    """Each leaf of `cache` by its path: its shape and dtype."""
    return {jax.tree_util.keystr(path): (tuple(leaf.shape), jnp.dtype(leaf.dtype))
            for path, leaf in jax.tree_util.tree_leaves_with_path(cache)}


def assert_opens_as_it_decodes(model, variables, method: str = "init_cache", decoded=None):
    """`model`'s cache opened by `method` for `ROWS` rows holds no product in its program, and is, leaf for
    leaf, the cache a decode over none opens, the one a prefill over it leaves and the one a step after
    that leaves (`decoded(variables, cache, tokens)`, the model's own cached call by default)."""
    def opened(variables):
        return model.apply(variables, ROWS, method=method, mutable=["cache"])[1]["cache"]

    def call(variables, cache, tokens):
        held = variables if cache is None else {**variables, "cache": cache}
        return model.apply(held, tokens, decode=True, mutable=["cache"])[1]["cache"]

    decoded = decoded or call
    program = jax.make_jaxpr(opened)(variables).jaxpr
    assert not primitives(program) & PRODUCTS, primitives(program) & PRODUCTS
    cache = jax.eval_shape(opened, variables)
    tokens = jnp.ones((ROWS, PROMPT), jnp.int32)
    first = jax.eval_shape(decoded, variables, None, tokens)
    prefilled = jax.eval_shape(decoded, variables, cache, tokens)
    stepped = jax.eval_shape(decoded, variables, prefilled, tokens[:, :1])
    assert typed(cache), "an opened cache holds leaves"
    for name, made in (("a decode over none", first), ("a prefill", prefilled), ("a step", stepped)):
        assert typed(made) == typed(cache), (name, typed(made), typed(cache))


V4_FIELDS, V4_OVERRIDES = KIND_FIELDS["deepseek_v4"]
KINDS = {**{kind: KIND_FIELDS.get(kind, ({}, {})) for kind in sorted(set(mixers.paths) - {"mlp"})},
         **{f"deepseek_v4 {name}": ({**V4_FIELDS, **fields}, V4_OVERRIDES)
            for name, fields in COMPRESSED.items()}}
"""Every registered mixer kind but the tokenwise one, which keeps no cache, and DeepSeek V4's compressed
layers, at the fields each needs to build tiny (`test_mixers.KIND_FIELDS`)."""


STAGED = ("attention", "gated_delta_net", "memory", "hybrid")
"""A one-stage state's stacks: alike layers of attention, of a delta net and of a memory, and a hybrid
period of attention and a delta net, which the stage's run holds by position of its period."""


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("case", STAGED)
def test_a_stage_local_stores_cache_opens_as_its_scan_reads_it_as_its_decode_opens_and_writes_it(case):
    """A scanned stack's one-stage state (`stage_sites`, `StackView.stage_form`), its runs stacked by stage
    under `stages` and its layers' own scopes empty, opens its cache as its scan reads it, each run under its
    name, as its decode over none opens it and as its prefill and step leave it (row 14219): each layer's
    spec read where its stage's run holds it, a periodic run's at its position."""
    kind = "gated_delta_net" if case == "hybrid" else case
    fields, overrides = KINDS[kind]
    layer = {"mixer": mixers.build(kind, **fields), **overrides}
    layout = (layer if case != "hybrid" else
              {"layer_types": ("full_attention", "linear") * 2, "kinds": {"linear": LayerKind(**layer)}})
    scanned = tiny(num_layers=4, max_seq_len=16, **layout)
    params = nn.unbox(compiled_init(scanned, jax.random.key(0), jnp.ones((1, PROMPT), jnp.int32)))["params"]
    (site,) = scanned.stage_sites({"params": params}, 1)
    staged = {"params": site.view.stage_form("params", dict(params), stacked_rows)}
    held = staged["params"]
    assert "stages" in held and not any(f"layers_{index}" in held for index in range(4)), list(held)
    cache = jax.eval_shape(lambda store: scanned.apply(store, ROWS, method="init_cache", mutable=["cache"]),
                           staged)[1]["cache"]
    assert set(site.view.bank_names()) <= set(cache), list(cache)
    assert_opens_as_it_decodes(scanned, staged)

