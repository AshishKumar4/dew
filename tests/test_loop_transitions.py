"""Pass transitions (`PassTransition`), pre-output write control (`WriteController`) and grouped expert LoRA
(`LoRA.expert_groups`): each property once, on compact models whose programs the tests share."""

from __future__ import annotations

import collections
import dataclasses
import functools
import json
import operator
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from flax.traverse_util import flatten_dict, unflatten_dict
from map_judge import marked_seeds
from model_support import assert_forwards_alike, float64_twin, refined_estimate, refined_query
from reference_error import FEWEST_SEEDS, SizedTruth, as_given, assert_as_exact, dew_path, with_gradients
from rounding_bound import rounding_scale
from selection_margins import MARGIN, clearing, routing_margin

from dew.batch import FROZEN, leaves_by_path, unboxed
from dew.interop import PretrainedDecoder, loop_release
from dew.interop.streaming import WeightLayout
from dew.layout import coordinates as build_coordinates
from dew.lora import LoRA
from dew.mesh import DEFAULT_RULES
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture, remat_policy
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.layer_plan import LayerKind
from dew.nn.hyper_connections import HyperConnection, HyperConnections, sinkhorn
from dew.nn.kernels import generation
from dew.nn.mixers import AttentionMixer
from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer
from dew.nn.mixers.parallel import ParallelBranch, ParallelMixer
from dew.nn.moe import ROUTER_COLLECTION
from dew.nn.norms import NormSite
from dew.nn.pass_rules import (
    PassTransition,
    ResidualReads,
    TimeReads,
    WriteController,
    WriteSlot,
    control_attention_write,
    read_scope,
)
from dew.optim import muon_weight_dimension_numbers
from dew.registry import ModelConfig
from dew.training import MeshSpec

VOCAB = 64
ROWS, LENGTH = 2, 8
PASSES = 4

SEEDS = FEWEST_SEEDS
"""Every site compares one function in two of Dew's programs, whose errors from float64 pair draw by draw,
resolved at the fewest seeds."""
TRAINED_SEEDS = 64
"""A training call's sites (`_trained`): its leaves of a few elements a layer (a hyper-connection's scale
and base, a write's logit, an identity query) left their ratios' intervals wider than parity over the
fewest seeds' staged draws (40), each draw's ratio spread by so few elements."""

RULE = ResidualReads(block_size=2, read_at=TimeReads(knots=2, anchor_shift=True), previous_weight=0.0,
                     adapter_rank=4, memory_lanes=1, identity_keys=True, core_read=True, pass_transition=True,
                     transition_rank=8, write_control=True)
LOOP = Loop(steps=PASSES, layers=(2, 6), step_norm=False, remat=True, backprop_steps=2, router_deltas=True,
            rule=RULE, sampler="exp")
REMAT = remat_policy("save_dot_with_context_except_mlp")


def _hybrid(loop: Loop | None = None, *, remat=None, dtype=jnp.float32) -> CausalTransformer:
    """An 8-layer GDN and full-attention decoder over 4 hyper-connection streams and a mixture of 4 experts,
    its loop over layers 2 to 6: two sub-blocks of a GDN and an attention layer each."""
    return CausalTransformer(
        vocab_size=VOCAB, num_layers=8, emb_features=16, num_heads=2, num_kv_heads=1, head_dim=8,
        mlp_features=32, max_seq_len=16, layer_types=("gdn", "full") * 4,
        kinds={"gdn": LayerKind(mixer=GatedDeltaNetMixer(linear_num_key_heads=1, linear_num_value_heads=2,
                                                         linear_key_head_dim=8, linear_value_head_dim=8)),
               "full": LayerKind(mixer=AttentionMixer())},
        hyper_connections=HyperConnections(hc_mult=4),
        mixture=Mixture(experts=4, top_k=2, expert_features=16, shared_features=16, shared_gate=True),
        loop=loop, remat=remat, dtype=dtype)


def _experts(loop: Loop | None = None, *, experts: int = 8) -> CausalTransformer:
    """A 6-layer attention decoder over a mixture of `experts`, its layers alike, so they scan together."""
    return CausalTransformer(
        vocab_size=VOCAB, num_layers=6, emb_features=16, num_heads=2, num_kv_heads=1, head_dim=8,
        mlp_features=32, max_seq_len=16,
        mixture=Mixture(experts=experts, top_k=2, expert_features=16, shared_features=16),
        loop=loop, dtype=jnp.float32)


def _tokens(seed: int, shape=(ROWS, LENGTH)) -> jax.Array:
    return jax.random.randint(jax.random.fold_in(jax.random.key(1), seed), shape, 0, VOCAB)


def _fresh(path: tuple[str, ...]) -> bool:
    """A loop's own leaf (`read_scope`) or a router's pass delta: drawn at zero, the stock model's
    function."""
    return read_scope(path[0]) or path[-1] == "pass_delta"


def _drawn_fresh(variables, key):
    """`variables` with the loop's zero-drawn leaves drawn small and nonzero, so each moves the function."""
    flat = flatten_dict(dict(unboxed(variables)["params"]))
    fresh = {path: (index, leaf.shape, leaf.dtype) for index, (path, leaf) in enumerate(flat.items())
             if _fresh(path) and not np.any(np.asarray(leaf))}
    normals = _normals(jax.random.split(key, len(flat)), tuple(fresh.values()))
    drawn = {path: 0.05 * normal for path, normal in zip(fresh, normals, strict=True)}
    return {**unboxed(variables), "params": unflatten_dict({**flat, **drawn})}


@functools.partial(jax.jit, static_argnums=1)
def _normals(keys, leaves: tuple[tuple[int, tuple[int, ...], np.dtype], ...]) -> list[jax.Array]:
    """The standard normals of `leaves`, each its key's index, shape and dtype, by one program."""
    return [jax.random.normal(keys[index], shape, dtype) for index, shape, dtype in leaves]


def _drawn_factors(variables, key):
    """An adapter's `variables` with each `lora_B` drawn nonzero: a fresh adapter's zero B proves nothing."""
    flat = {path: jnp.asarray(leaf) for path, leaf in flatten_dict(dict(variables["params"])).items()}
    keys = dict(zip(flat, jax.random.split(key, len(flat)), strict=True))
    drawn = {path: (0.05 * jax.random.normal(keys[path], leaf.shape, leaf.dtype) if path[-1] == "lora_B"
                    else leaf)
             for path, leaf in flat.items()}
    return {**variables, "params": unflatten_dict(drawn)}


def _into_loop(stock_vars, loop_vars):
    """`loop_vars` holding the stock model's own leaves, its loop's fresh ones as drawn."""
    stock, held = flatten_dict(dict(unboxed(stock_vars)["params"])), unboxed(loop_vars)
    flat = flatten_dict(dict(held["params"]))
    return {**held, "params": unflatten_dict({path: stock.get(path, leaf) for path, leaf in flat.items()})}


def _initialized(model: CausalTransformer, seed: int, shape=(ROWS, LENGTH)) -> dict:
    """`model`'s variables drawn by `seed`, its initialization one program."""
    return jax.jit(functools.partial(model.init, train=False))(jax.random.key(seed), _tokens(0, shape))


def _cotangent(seed: int, salt: int) -> jax.Array:
    """A draw's cotangent on a call's logits, which every model here returns in float32."""
    return jnp.asarray(np.random.default_rng([salt, seed]).normal(size=(ROWS, LENGTH, VOCAB)), jnp.float32)


def _active_draw(model: CausalTransformer, salt: int):
    """Check 1's draw of a training call: a seed's variables, their loop leaves drawn nonzero, its tokens and
    a cotangent on its logits."""
    init = jax.jit(lambda key, ids: nn.unbox(model.init(key, ids, train=False)))

    def draw(seed):
        ids = _tokens(seed)
        variables = _drawn_fresh(init(jax.random.fold_in(jax.random.key(0), seed), ids),
                                 jax.random.fold_in(jax.random.key(2), seed))
        return variables, ids, _cotangent(seed, salt)
    return draw


def _routed_draw(model: CausalTransformer, salt: int):
    """`_active_draw` of a float32 model that routes, at the seed's first draw whose routers' scores in its
    training call (every pass's, its 'router' collection) clear `selection_margins.MARGIN`, so every run
    compared routes alike: near a tie the order each rounds in picks another expert, a difference no
    precision bounds."""
    @jax.jit
    def sown(variables, ids):
        return model.apply(variables, ids, train=True, loop_passes=jnp.int32(PASSES),
                           mutable=[ROUTER_COLLECTION])[1][ROUTER_COLLECTION]

    def clears(inputs):
        variables, ids, _ = inputs
        return routing_margin(jax.device_get(sown(variables, ids)), variables.get("moe", {}),
                              model.mixture.top_k) >= MARGIN
    return clearing(_active_draw(model, salt), clears)


def _differentiated(fn):
    """`fn(*inputs, ids)` as `run(*inputs, ids, cotangent)`: its output and its inputs' gradients under the
    cotangent (`with_gradients`), the token ids no input of a gradient."""
    def run(*given):
        *inputs, ids, cotangent = given
        return with_gradients(lambda *inputs: fn(*inputs, ids))(*inputs, cotangent)
    return run


def _trained(model: CausalTransformer, layer_scan: str, *, counted: bool = True):
    """`model`'s training call of `PASSES` passes under `layer_scan`, with its gradients: the count given
    (`loop_passes`, traced, as a training step draws it) where `counted`, else every pass run (the loop's
    `steps`, `PASSES` too), whose program no count steers: a float64 truth's, the same function, so its terms
    are compiled once for every draw, not walked a draw at a time (`float64_terms`)."""
    def logits(variables, ids):
        with generation.chosen(layer_scan=layer_scan):
            return model.apply(variables, ids, train=True,
                               loop_passes=jnp.int32(PASSES) if counted else None)
    return _differentiated(logits)


def _rounded(reference: CausalTransformer):
    """The rounding scale of `reference`'s training call at a draw (`assert_as_exact`'s
    `conditioning_scale`), every pass run, as its truth's: a program a traced count steers branches on it,
    so its rounding walk was traced again at every draw (`rounding_bound.rounding_scale`), two thirds of a
    weighed draw's ten seconds; one every pass runs is static, its walk compiled once a task, a draw 0.7 s."""
    program = _trained(reference, "plain", counted=False)
    return lambda inputs, seed: rounding_scale(program, *inputs, seed=seed)[1]


def _with_loop(model: CausalTransformer, **changes) -> CausalTransformer:
    return dataclasses.replace(model, loop=dataclasses.replace(model.loop, **changes))


@functools.cache
def _stock() -> tuple[CausalTransformer, dict]:
    stock = _hybrid()
    return stock, unboxed(_initialized(stock, 2))


def _looping(rule: ResidualReads = RULE) -> CausalTransformer:
    """The stock decoder looped by `rule`."""
    return _hybrid(dataclasses.replace(LOOP, rule=rule), remat=REMAT)


@functools.cache
def _looped(rule: ResidualReads = RULE) -> tuple[CausalTransformer, dict]:
    """`_looping`'s decoder and its variables, its stock leaves the stock model's, its loop's fresh."""
    looped = _looping(rule)
    return looped, _into_loop(_stock()[1], _initialized(looped, 3))


@pytest.mark.parametrize("rule", [RULE, dataclasses.replace(RULE, memory_lanes=0)],
                         ids=["memory", "no-memory"])
def test_fresh_transitions_and_write_control_leave_a_loop_at_its_stock_model(rule):
    """A loop's transition between passes and its write control drawn fresh (zero) leave every pass the
    stock model's function: an evaluation of one pass or of all, and a training call scanning its passes
    through their spans and cut window."""
    stock, stock_vars = _stock()
    looped, loop_vars = _looped(rule)

    def evaluated(passes):
        model = _with_loop(looped, steps=passes, backprop_steps=None)
        return lambda ids: model.apply(loop_vars, ids, train=False)

    def trained(ids):
        with generation.chosen(layer_scan="scanned"):
            return looped.apply(loop_vars, ids, train=True, loop_passes=jnp.int32(PASSES))

    calls = ((evaluated(1), "one pass"), (evaluated(PASSES), "every pass"), (trained, "trained"))
    for forward, label in calls:
        assert_forwards_alike(forward, (stock, stock_vars), lambda seed: (_tokens(seed),),
                              f"a fresh transitioned loop, {label}, {rule.memory_lanes} memory lanes",
                              seeds=SEEDS)


def _trained_sites() -> dict[str, tuple[CausalTransformer, str, CausalTransformer]]:
    """The paths a training call of the transitioned loop takes, by label: each model, the layer scan it
    runs under and the model its reference runs plainly."""
    looped = _looping()
    eager = dataclasses.replace(_with_loop(looped, remat=False, backprop_steps=None), remat=None)
    cut = dataclasses.replace(_with_loop(looped, remat=False), remat=None)
    chunked = dataclasses.replace(
        looped, remat=dataclasses.replace(REMAT, spanned_local=True, spanned_chunk=1))
    return {"an eager loop scanned": (eager, "scanned", eager),
            "an eager loop under a remat rung": (dataclasses.replace(eager, remat=REMAT), "scanned", eager),
            "a recomputed loop": (_with_loop(looped, backprop_steps=None), "scanned", eager),
            "a recomputed cut window": (looped, "scanned", cut),
            "a cut window stepped a chunk of a span at a time": (chunked, "scanned", cut)}


COLLAPSED = {NormSite.INPUT: "attn_hc", NormSite.POST_ATTENTION: "ffn_hc"}
"""The hyper-connection site whose read each of a layer's pre-norms collapses (`CollapsingNorm.collapsed`)."""
PRELUDE = frozenset((f"layers_{index}",) for index in range(LOOP.layers[0]))
"""The layers before the loop: the first's streams are copies of one embedding, along every read."""


def _outside_the_loop(path: tuple[str, ...]) -> bool:
    """Whether a module of `path` lies in a layer before or after the loop's block, whose calls lie in the
    model's own trace, outside the loop's programs."""
    index = int(path[0].removeprefix("layers_")) if path and path[0].startswith("layers_") else None
    return index is not None and not LOOP.layers[0] <= index < LOOP.layers[1]


@functools.cache
def _probed(model: CausalTransformer):
    """`model`'s training call of every pass with its gradients (`_trained`, uncounted) as `run(variables,
    ids, cotangent)`, and beside the two what the terms of its hyper-connections' mappings read
    (`_mapped_terms`): the cotangents of a probe beside each prelude hyper-connection read's streams
    (`CollapsingNorm.collapsed`) and of one on each comb of a site outside the loop (`HyperConnection.comb`),
    and each such site's streams, pre weights and epsilon, each by its layer, site and call."""
    def site_of(context):
        path = context.module.path
        if not _outside_the_loop(path):
            return None
        if isinstance(context.module, HyperConnection) and context.method_name in ("mapping", "comb"):
            return path[:-1], path[-1]
        if path[:1] in PRELUDE and context.method_name == "collapsed" and path[-1] in COLLAPSED:
            return path[:-1], COLLAPSED[path[-1]]
        return None

    def called(variables, probes, ids):
        counted, read = collections.Counter(), {}

        def interceptor(next_fun, args, kwargs, context):
            site = site_of(context)
            if site is None:
                return next_fun(*args, **kwargs)
            key = (*site, counted[(*site, context.method_name)])
            counted[(*site, context.method_name)] += 1
            if context.method_name == "mapping":
                pre, post, comb = next_fun(*args, **kwargs)
                read[key] = (args[0], pre, jnp.asarray(context.module.norm_eps, pre.dtype))
                return pre, post, comb
            if context.method_name == "comb":
                # The comb, a probe on it: its cotangent the comb's.
                return next_fun(*args, **kwargs) + probes.get((*key, "comb"), 0.0)
            # The read's streams, a probe beside them: its cotangent each stream's weight times the read's.
            streams, *rest = args
            return next_fun(streams + probes.get(key, 0.0), *rest, **kwargs)

        with nn.intercept_methods(interceptor), generation.chosen(layer_scan="plain"):
            return model.apply(variables, ids, train=True), read

    def run(variables, ids, cotangent):
        shapes = jax.eval_shape(called, variables, {}, ids)[1]
        probes = {**{key: jnp.zeros(streams.shape, streams.dtype) for key, (streams, _, _) in shapes.items()
                     if key[0] in PRELUDE},
                  **{(*key, "comb"): jnp.zeros((*streams.shape[:3], streams.shape[2]), pre.dtype)
                     for key, (streams, pre, _) in shapes.items()}}
        trained = with_gradients(lambda variables, probes: called(variables, probes, ids), has_aux=True)
        logits, gradients, pulled, read = trained(variables, probes, cotangent)
        return (logits, gradients), (pulled, read)
    return run


def _mapped_terms(spec: HyperConnections, params, pulled, read):
    """Each hyper-connection site's float64 terms of its mapping's gradients through two cancellations inside
    them, squared, by its layer and site, `fn`'s, `base`'s and `scale`'s alike, none where neither runs, from
    its training call's `params` and probes (`_probed`: their cotangents `pulled`, and what each site `read`).
    A prelude read's pre rows: a pre weight's gradient sums its stream's products with the read's cotangent,
    which the read's norm leaves orthogonal to the read, so where the streams lie along it (every stream at
    layer 0, a copy of one embedding) those products cancel inside the gradient's sum over tokens: its terms
    are theirs, carried through that sum as `float64_terms` carries a sum's terms. And the comb rows of a
    site outside the loop: each logit's gradient sums the comb's cotangent at each entry times that entry's
    derivative in the logit through the softmax and Sinkhorn (`_comb_terms`), which at the stack's last site
    cancel to float64's rounding (its streams leave collapsed by their mean, which no doubly stochastic comb
    moves, so its cotangent is the same along each row): its terms are those products', which every
    program's float32 rounding there follows (seed 1137's floats 1e-11 to 2.5e-9, its truth 1e-20 to 1e-17)
    and a logit the comb barely reads keeps small."""
    squares = {}
    for key, (streams, pre, eps) in read.items():
        layer, site, _ = key
        weights = functools.reduce(lambda tree, name: tree[name], layer, params)[site]
        hc, flat = streams.shape[-2], streams.reshape(*streams.shape[:2], -1)
        normed = flat / jnp.sqrt(jnp.mean(jnp.square(flat), axis=-1, keepdims=True) + eps)
        mixes = normed @ weights["fn"].T
        parts = np.repeat(np.arange(3), (hc, hc, mixes.shape[-1] - 2 * hc))
        scale = weights["scale"][parts] if "scale" in weights else jnp.ones(parts.shape, mixes.dtype)
        # Each mix's cancelled terms a token: its comb logits' (`_comb_terms`), the pre's products at the
        # prelude's reads.
        logits = (mixes * scale + weights["base"])[..., 2 * hc:].reshape(*mixes.shape[:2], hc, hc)
        combed = _comb_terms(spec, logits, pulled[(*key, "comb")])
        each = jnp.zeros(mixes.shape, mixes.dtype).at[..., 2 * hc:].set(combed.reshape(*mixes.shape[:2], -1))
        if key in pulled:
            products = jnp.sqrt(jnp.sum(jnp.square(pulled[key] * streams / pre[..., None]), -1))
            slope = jax.nn.sigmoid(mixes[..., :hc] * scale[:hc] + weights["base"][:hc])
            each = each.at[..., :hc].set(slope * (1 - slope) * products)
        rows, biases, scales = squares.get((layer, site), (0.0, 0.0, 0.0))
        squares[(layer, site)] = (
            rows + jnp.einsum("bts,bti->si", jnp.square(each * scale), jnp.square(normed)),
            biases + jnp.sum(jnp.square(each), axis=(0, 1)),
            scales + jax.ops.segment_sum(jnp.sum(jnp.square(each * mixes), axis=(0, 1)), parts, 3))
    return squares


def _comb_terms(spec: HyperConnections, logits, cotangent):
    """The terms of each comb logit's gradient `[..., H, H]`: the comb's `cotangent` at each entry times that
    entry's derivative in the logit through the row softmax and Sinkhorn (`HyperConnection.comb`), each a
    term of the sum the gradient is, summed in magnitude: a logit's gradient whatever cancels in that sum."""
    def comb(logits):
        iters = max(spec.hc_sinkhorn_iters, 1)
        return sinkhorn(jax.nn.softmax(logits, axis=-1) + spec.hc_eps, iters, spec.hc_eps)

    flat = logits.reshape(-1, *logits.shape[-2:])
    jacobians = jax.vmap(jax.jacrev(comb))(flat)
    terms = jnp.einsum("njkab,njk->nab", jnp.abs(jacobians), jnp.abs(cotangent.reshape(flat.shape)))
    return terms.reshape(logits.shape)


def _trained_truth(reference: CausalTransformer) -> SizedTruth:
    """The float64 truth of `reference`'s training call, each hyper-connection site's mapping rows sized by at
    least their terms through the cancellations inside them (`_mapped_terms`), which it reads beside its
    logits and gradients (`_probed`): a truth, a walk of its terms and those cancelled terms by a program each
    traced and compiled the model's float64 gradient three times a task."""
    model = float64_twin(reference)

    @jax.jit
    def sized(terms, beside, variables, ids, cotangent):
        logits, gradients = terms
        params = flatten_dict(gradients["params"])
        for (layer, site), floors in _mapped_terms(model.hyper_connections, variables["params"],
                                                   *beside).items():
            for name, floor in zip(("fn", "base", "scale"), floors, strict=True):
                if (path := (*layer, site, name)) in params:
                    params[path] = jnp.maximum(params[path], jnp.sqrt(floor))
        return logits, {**gradients, "params": unflatten_dict(params)}
    return SizedTruth(_probed(model), sized)


# Each path declares 320 seeds, its looks from 64 to 1,600 draws (`parity_stages.looks`), which its draws
# decide among: CI draws a look's wave only where the looks before leave it undecided, and the weighed check's
# units join the last look's wave alone. Declared at 64, its two looks (64 and 320) put every draw past the
# first 64 in that last wave, beside the weighed check's 1,280, each map task of which models its
# reference's rounding (`_rounded`, its walk compiled once a task, 470 s held and up to 1,000 s cold, then
# 0.7 s a draw): 128 of them a task, where 64 a task paid that walk's compile twenty times a path.
@pytest.mark.parametrize("label", [
    pytest.param("an eager loop scanned", id="eager-scanned",
                 marks=pytest.mark.check1_shards(
                     seeds=320, per_task=128, conditioning=256, conditioning_per_task=128)),
    pytest.param("an eager loop under a remat rung", id="eager-remat",
                 marks=pytest.mark.check1_shards(
                     seeds=320, per_task=128, conditioning=256, conditioning_per_task=128)),
    pytest.param("a recomputed loop", id="recomputed",
                 marks=pytest.mark.check1_shards(
                     seeds=320, per_task=128, conditioning=256, conditioning_per_task=128)),
    pytest.param("a recomputed cut window", id="recomputed-cut",
                 marks=pytest.mark.check1_shards(
                     seeds=320, per_task=128, conditioning=256, conditioning_per_task=128)),
    pytest.param("a cut window stepped a chunk of a span at a time", id="chunked-cut",
                 marks=pytest.mark.check1_shards(
                     seeds=320, per_task=128, conditioning=256, conditioning_per_task=128))])
def test_a_transitioned_loop_trains_alike_on_every_path(label, request):
    """A loop whose transitions and write control are drawn nonzero computes its logits and their gradients
    alike on every path a training call takes: its passes scanned as run plainly, and under a remat rung
    keeping named residuals (its later passes' write control a traced operand of the rung); its whole window
    recomputed (`Loop.remat`) as run eagerly; its cut window (`backprop_steps`) deduplicated across passes,
    and its spans' sub-blocks stepped in chunks (`RematPolicy.spanned_chunk`), as the cut run plainly."""
    model, layer_scan, reference = _trained_sites()[label]
    # A gradient of a few elements a layer (a hyper-connection's scale) sums its tokens' terms, which some
    # draws cancel to a residue: seed 31's layers_0 hc scale is 1/700 of the median draw's, every program's
    # error there 2 to 3% of it, the plain cut window's own among them. Each row is sized by its terms.
    # A GDN's decay leaves and a later prelude layer's hyper-connection bases, a few elements a layer, sum
    # their tokens' terms, one element ruling a draw's error: their pooled ratios' draws heavy-tailed about
    # parity, which the weighed check judges in units of the reference's rounding there. The last site's comb
    # rows cancel to float64's rounding inside each token's gradient, each sized by its comb's cotangent
    # (`_mapped_terms`; seed 1137's float64 noise sized them as rows on one host, every program 1e8 past).
    assert_as_exact(_trained(model, layer_scan), dew_path(_trained(reference, "plain")),
                    _routed_draw(_looping(), 0x7E0), label, seeds=marked_seeds(request),
                    truth_fn=_trained_truth(reference), conditioning_scale=_rounded(reference),
                    conditioning=request.node.get_closest_marker("check1_shards").kwargs["conditioning"])


def test_a_streamed_loops_refined_estimate_reads_its_writes_at_each_tokens_time():
    """A loop over hyper-connections' four streams, its write control and transitions drawn nonzero, computes
    its forward's refined estimate at τ (`loop_refining`) as its refined query from the point `refined_point`
    forms between its walk's ends, its prior writes `[1, B, S, H, d]` among them (row 20730's review: the
    forward laid its times over the streams, `[B, S, M]`, which no write broadcasts against)."""
    looped = _hybrid(dataclasses.replace(LOOP, router_deltas=False)).clone(mixture=None)
    draw = _active_draw(looped, 0x7E6)
    assert_as_exact(refined_estimate(looped, 0.25), dew_path(refined_query(looped, 0.25)),
                    lambda seed: draw(seed)[:2], "a streamed loop's refined estimate", seeds=SEEDS,
                    truth_fn=refined_query(float64_twin(looped), 0.25))


BESIDE = {"delta": (("attention",), "", ()),
          "attention2": (("attention",), "_attention", ("_attention2",)),
          "nested": (("first", "attention"), "_5-first_9-attention", ("_6-second_9-attention",)),
          "nested of unique names": (("first", "attention"), "_attention", ("_attn2",)),
          "an underscored sibling": (("left_q",), "_6-left_q", ("_4-left_1-q", "_5-right_1-q"))}
"""Each branch layer's form beside its attention (`_attentions`): the attention's branch path, and its
controller's and the other attentions' own names past their layer's (`pass_rules.controllers`): a layer's
own where it holds one site; each attention's own name where no two of a layer's share one, as releases
hold them; else each one's whole path, each branch's name after its length, `left_q`'s never `left/q`'s."""


def _attentions(*, wrapped: bool, beside: str = "delta") -> CausalTransformer:
    """An 8-layer attention decoder looped over layers 2 to 6 by `RULE`, every other layer's attention a
    parallel layer's branch where `wrapped` (Falcon-H1's form, `BESIDE`), whose output it scales by one, the
    rest's by zero: beside a delta net or a second attention; the first of two branches `first` and
    `second`, each a parallel layer of an attention beside a delta net, their attentions of one name or each
    its own; or a branch `left_q` beside branches `left` and `right`, each an attention `q` beside a delta
    net."""

    def parallel(name: str, mixer, aside: str, other) -> ParallelMixer:
        return ParallelMixer(branches=(ParallelBranch(name, mixer, 1.0, 1.0),
                                       ParallelBranch(aside, other, 1.0, 0.0)))

    def delta():
        return GatedDeltaNetMixer(linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=8,
                                  linear_value_head_dim=8)

    if beside == "nested":
        inner = parallel("attention", AttentionMixer(), "delta", delta())
        branch = parallel("first", inner, "second", inner)
    elif beside == "nested of unique names":
        branch = parallel("first", parallel("attention", AttentionMixer(), "delta", delta()),
                          "second", parallel("attn2", AttentionMixer(), "delta", delta()))
    elif beside == "an underscored sibling":
        inner = parallel("q", AttentionMixer(), "d", delta())
        branch = ParallelMixer(branches=(ParallelBranch("left_q", AttentionMixer(), 1.0, 1.0),
                                         ParallelBranch("left", inner, 1.0, 0.0),
                                         ParallelBranch("right", inner, 1.0, 0.0)))
    else:
        other = delta() if beside == "delta" else AttentionMixer()
        branch = parallel("attention", AttentionMixer(), beside, other)
    return CausalTransformer(
        vocab_size=VOCAB, num_layers=8, emb_features=16, num_heads=2, num_kv_heads=1, head_dim=8,
        mlp_features=32, max_seq_len=16, layer_types=("direct", "branch") * 4,
        kinds={"direct": LayerKind(mixer=AttentionMixer()),
               "branch": LayerKind(mixer=branch if wrapped else AttentionMixer())},
        loop=dataclasses.replace(LOOP, remat=False, backprop_steps=None, router_deltas=False),
        dtype=jnp.float32)


@pytest.mark.parametrize("beside", list(BESIDE))
def test_write_control_reaches_a_parallel_layers_attention_branch(beside):
    """Write control reaches an attention that is a parallel layer's branch as it reaches one that is a
    layer's own mixer (`pass_rules.write_sites`): a loop of both, its write control and transitions drawn
    nonzero, computes what the loop of direct attentions computes with the same attention leaves, its
    logits and their gradients. Beside a second attention, each branch is a site of its own, its prior its
    own writes: the first branch's controller and writes are what the direct attention's are, whatever the
    second's. Each controller holds the name `BESIDE` states: an attention's own where a layer's are
    distinct, nested or not (the names releases hold), its whole path where two share one, a sibling's of
    underscores never another's (`pass_rules.controllers`)."""
    plain, wrapped = _attentions(wrapped=False), _attentions(wrapped=True, beside=beside)
    init = jax.jit(lambda key, ids: nn.unbox(wrapped.init(key, ids, train=False)))
    site, controller, asides = BESIDE[beside]

    def unwrapped(params):
        # The branch layers' attention leaves, and their branch's controller, as a direct attention holds
        # them; the other attentions' own aside.
        def own(name: str) -> str | None:
            # A branch layer's controller's name past its layer's, None for any other leaf.
            layer = name.removeprefix("loop_write_").partition("_")[0]
            return name.removeprefix(f"loop_write_{layer}") if name.startswith("loop_write_") else None

        held = {name: ({**tree, "self_attn": functools.reduce(operator.getitem, site, tree["self_attn"])}
                       if name.startswith("layers_") and int(name.split("_")[1]) % 2 else tree)
                for name, tree in params.items() if own(name) not in asides}
        assert all(own(name) in (None, "", controller) for name in held), sorted(held)
        return {(name.removesuffix(controller) if own(name) == controller else name): tree
                for name, tree in held.items()}

    def draw(seed):
        ids = _tokens(seed)
        variables = _drawn_fresh(init(jax.random.fold_in(jax.random.key(0), seed), ids),
                                 jax.random.fold_in(jax.random.key(2), seed))
        return variables, ids, _cotangent(seed, 0x7E5)

    def trained(model: CausalTransformer, held=lambda params: params):
        def logits(variables, ids):
            return model.apply({**variables, "params": held(variables["params"])}, ids, train=True,
                               loop_passes=jnp.int32(PASSES))
        return _differentiated(logits)

    # The branch beside, scaled by zero, trains no leaf: its gradients are exact zeros in every program,
    # which no terms size (`terms=False`, whose float64 trace of the looped stack the gate would run else).
    assert_as_exact(trained(wrapped), dew_path(trained(plain, unwrapped)), draw,
                    f"write control through a parallel layer's attention branch beside {beside}",
                    seeds=TRAINED_SEEDS, truth_fn=trained(float64_twin(plain), unwrapped), terms=False)


def test_a_transitioned_loop_reads_packed_documents_as_it_reads_them_apart():
    """Two documents packed in a row loop as each does alone: no transition, write or memory reads across
    the document boundary."""
    looped = _looping()
    eager = dataclasses.replace(_with_loop(looped, remat=False, backprop_steps=None), remat=None)
    half = LENGTH // 2
    positions = jnp.tile(jnp.arange(half, dtype=jnp.int32), 2)[None]
    segments = jnp.repeat(jnp.array([1, 2], jnp.int32), half)[None]
    coordinates = build_coordinates((1, LENGTH), positions=positions, segments=segments, max_segments=2)
    init = jax.jit(lambda key, ids: nn.unbox(eager.init(key, ids, train=False)))

    def draw(seed):
        ids = _tokens(seed)
        variables = _drawn_fresh(init(jax.random.fold_in(jax.random.key(0), seed), ids),
                                 jax.random.fold_in(jax.random.key(2), seed))
        return variables, ids[:1, :half], ids[1:, :half]

    def packed(model):
        def run(variables, first, second):
            out = model.apply(variables, jnp.concatenate([first, second], axis=1), train=False,
                              coordinates=coordinates)
            return out[:, :half], out[:, half:]
        return run

    def apart(model):
        return lambda variables, first, second: (model.apply(variables, first, train=False),
                                                 model.apply(variables, second, train=False))

    assert_as_exact(packed(eager), dew_path(apart(eager)), draw,
                    "packed documents through a transitioned loop", seeds=SEEDS,
                    truth_fn=apart(float64_twin(eager)))


def test_a_transitioned_loop_round_trips_through_its_config_and_release():
    """A transitioned loop's config and its release (`loop_release`) rebuild the model they were made of:
    the config the same function of the same leaves, bit for bit; the release the model without the options
    that only train (`remat`, `backprop_steps`), which it states none of, and every leaf as it was saved; a
    release loaded over a bfloat16 base keeps its transition and write control in float32."""
    looped, loop_vars = _looped()
    variables = _drawn_fresh(loop_vars, jax.random.key(4))
    ids = _tokens(0)
    logits = looped.apply(variables, ids, train=False)
    rebuilt = ModelConfig.from_dict(json.loads(json.dumps(ModelConfig.from_model(looped).record()))).build()
    assert rebuilt.loop.rule == RULE
    np.testing.assert_array_equal(rebuilt.apply(variables, ids, train=False), logits)

    stock = _stock()[0]
    stated = loop_release.section(looped)
    assert loop_release.looped(stated, stock).rule == RULE
    config = {"model_type": "test"}
    base, tensors = loop_release.loop_split(looped, variables, config)
    reloaded, held = loop_release.loaded(stock, base, stated, tensors, config, "float32")
    released = _with_loop(looped, remat=False, backprop_steps=None).loop
    assert reloaded == dataclasses.replace(stock, loop=released)
    saved, read = leaves_by_path(variables["params"]), leaves_by_path(held["params"])
    assert read.keys() == saved.keys()
    for path, leaf in saved.items():
        np.testing.assert_array_equal(np.asarray(read[path]), np.asarray(leaf), str(path), strict=True)
    low = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16) if jnp.issubdtype(leaf.dtype, jnp.floating)
                       else leaf, base)
    _, low_held = loop_release.loaded(stock, low, stated, tensors, config, "bfloat16")
    kept = {path: jnp.asarray(leaf) for path, leaf in leaves_by_path(low_held["params"]).items()}
    for path in (("loop_transition", "scale_out"), ("loop_write_3", "w_beta"), ("layers_2", "mlp", "gate",
                                                                                  "pass_delta")):
        assert kept[path].dtype == jnp.float32, path


def test_muon_steps_the_write_and_transition_matrices_and_adamw_their_vectors():
    """Muon takes each knot's write-control matrix and the transition's projections, a matrix a knot apart
    (`muon_axes.BATCH_AXES`), and AdamW the controls' per-knot bias and scale stacks, vectors."""
    from dew.nn.sharding import boxed, boxed_axes

    drawn = _initialized(_looping(), 3)
    with boxed(boxed_axes(drawn)):
        numbers = flatten_dict(muon_weight_dimension_numbers(unboxed(drawn)["params"]))
    writes = [path for path in numbers if path[0].startswith("loop_write_")]
    assert writes
    for path in writes:
        assert (numbers[path] is None) == (path[-1] in ("b_beta", "b_gate_1", "b_gate_out", "s_logit")), path
    for name in ("proj", "scale_out", "shift_out"):
        assert numbers[("loop_transition", name)] is not None, name


def test_a_refined_querys_count_holds_its_write_control_at_each_knot_it_contracts():
    """A refined query's count holds its write control's products once for a pass's or a scalar time, one
    mixture of its knots' tables, and once a knot at a row's or a token's own time (`own_time`), which
    contracts every knot's table a token apart (`pass_rules.weighed_rows`): the count with write control
    less the count without it is, at a time of its own, as many of the first as the reads' rows."""
    rule = dataclasses.replace(RULE, read_at=dataclasses.replace(RULE.read_at, knots=8))
    lengths = np.full((ROWS,), LENGTH)

    def control(*, own_time: bool) -> float:
        counted = [_hybrid(dataclasses.replace(LOOP, rule=dataclasses.replace(rule, write_control=write)))
                   .refined_flops(lengths, own_time=own_time) for write in (True, False)]
        return counted[0] - counted[1]

    once, every = control(own_time=False), control(own_time=True)
    assert once > 0 and every == rule.read_at.rows * once, (once, every, rule.read_at.rows)


def test_a_pass_transition_reads_bfloat16_inputs_in_float32():
    """A pass transition encodes a bfloat16 summary and step in float32 and reads them out in float32: its
    outputs over bfloat16 inputs are its outputs over those inputs widened, bit for bit, at a token's
    weights and at a scalar's, which state the stream's dtype or leave it the inputs'."""
    transition = PassTransition(rows=2, features=16, rank=6)
    keys = jax.random.split(jax.random.key(56), 5)
    summary, step = (jax.random.normal(key, (2, 4, 16), jnp.bfloat16) for key in keys[:2])
    tokens = jax.nn.softmax(jax.random.normal(keys[2], (2, 4, 2), jnp.float32), axis=-1)
    params = {name: jnp.asarray(leaf)
              for name, leaf in unboxed(transition.init(keys[3], summary, step, tokens))["params"].items()}
    drawn = jax.random.split(keys[4], len(params))
    params = {name: (0.2 * jax.random.normal(key, leaf.shape, leaf.dtype) if not np.any(np.asarray(leaf))
                     else leaf)
              for (name, leaf), key in zip(params.items(), drawn, strict=True)}
    applied = functools.partial(transition.apply, {"params": params})
    encoded = applied(summary, step, tokens, jnp.bfloat16, method=transition.encode)
    assert jnp.asarray(encoded).dtype == jnp.float32
    wide = applied(summary.astype(jnp.float32), step.astype(jnp.float32), tokens, jnp.float32)
    for got, want in zip(applied(summary, step, tokens, jnp.bfloat16), wide, strict=True):
        np.testing.assert_array_equal(got, want)
    scalar = jnp.array([0.3, 0.7], jnp.float32)
    stated = applied(summary, step, scalar, jnp.bfloat16)
    for got, want in zip(applied(summary, step, scalar), stated, strict=True):
        np.testing.assert_array_equal(got, want)


def test_a_bfloat16_transitioned_loop_scans_its_cut_window_as_it_runs_plainly():
    """In bfloat16, a recomputed cut window scanned (its compact offsets and transitions widened before
    their cotangents meet) computes its logits and gradients alike to the cut window run plainly."""
    looped = _hybrid(LOOP, dtype=jnp.bfloat16)
    cut = _hybrid(dataclasses.replace(LOOP, remat=False), dtype=jnp.bfloat16)
    assert_as_exact(_trained(looped, "scanned"), dew_path(_trained(cut, "plain")),
                    _active_draw(looped, 0x7E1), "a bfloat16 recomputed cut window", seeds=TRAINED_SEEDS,
                    truth_fn=_trained(float64_twin(cut), "plain", counted=False))


@functools.cache
def _grouped() -> tuple:
    """A mixture of 8 experts adapted by grouped expert LoRA (2 groups) and by per-expert LoRA, each also
    over the base computing in float64, the truth."""
    base = _experts()
    base_vars = unboxed(_initialized(base, 32))

    def adapted(model, groups: int | None):
        lora = LoRA(rank=4, modules=("q_proj", "gate_proj", "up_proj"), alpha=8.0, expert_groups=groups)
        return lora.apply(model, base_vars, key=jax.random.key(33))

    wide = float64_twin(base)
    return (base, base_vars, adapted(base, 2), adapted(base, None), adapted(wide, 2).model,
            adapted(wide, None).model)


def _tied(params):
    """Grouped factors as the per-expert ones they stand for: each group's factor its experts' (4 a group)."""
    return jax.tree_util.tree_map_with_path(
        lambda path, leaf: (jnp.repeat(leaf, 4, axis=0)
                            if path[-1].key in ("lora_A", "lora_B") and leaf.ndim == 3 else leaf), params)


def _factors_draw(adapted, salt: int):
    """Check 1's draw of an adapter's call: its factors drawn nonzero, its frozen base, tokens and a
    cotangent on the logits."""
    def draw(seed):
        variables = _drawn_factors(adapted.variables, jax.random.fold_in(jax.random.key(34), seed))
        return variables["params"], variables[FROZEN], _tokens(seed), _cotangent(seed, salt)
    return draw


def test_grouped_expert_lora_is_its_experts_tied_lora():
    """Grouped expert LoRA is per-expert LoRA whose experts in a group share their factors: its logits and
    its factors' gradients, each group's the sum of its experts'. Its merge is the base with the updates
    added; saved and loaded, it is the adapter it was."""
    base, _, grouped, tied, grouped64, tied64 = _grouped()
    params = leaves_by_path(grouped.variables["params"])
    shapes = {path[-1]: jnp.shape(leaf) for path, leaf in params.items()
              if "gate_proj" in path and jnp.ndim(leaf) == 3}
    assert shapes["lora_A"][::2] == (2, 4) and shapes["lora_B"][:2] == (2, 4), shapes

    def adapted(model, tie=lambda params: params):
        def logits(params, frozen, ids):
            return model.apply({FROZEN: frozen, "params": tie(params)}, ids, train=True)
        return _differentiated(logits)

    assert_as_exact(adapted(grouped.model), dew_path(adapted(tied.model, _tied)),
                    _factors_draw(grouped, 0x7E2),
                    "grouped expert LoRA against its tied per-expert LoRA", seeds=SEEDS,
                    truth_fn=adapted(tied64, _tied))

    def merged(params, frozen, ids):
        return base.apply(grouped.merge({FROZEN: frozen, "params": params}), ids, train=False)

    def applied(model):
        return lambda params, frozen, ids: model.apply({FROZEN: frozen, "params": params}, ids, train=False)

    draw = _factors_draw(grouped, 0x7E3)
    assert_as_exact(merged, dew_path(applied(grouped.model)), lambda seed: draw(seed)[:3],
                    "grouped expert LoRA merged", seeds=SEEDS, truth_fn=applied(grouped64))


def test_grouped_expert_lora_saves_and_loads_as_it_was(tmp_path: Path):
    base, base_vars, grouped, *_ = _grouped()
    variables = _drawn_factors(grouped.variables, jax.random.key(34))
    grouped.save(variables, tmp_path)
    reloaded = LoRA.load(base, base_vars, tmp_path)
    ids = _tokens(0)
    np.testing.assert_array_equal(reloaded.model.apply(reloaded.variables, ids, train=False),
                                  grouped.model.apply(variables, ids, train=False))


def _base_layouts(variables) -> dict[str, WeightLayout]:
    """External layouts of a mixture's base kernels alone, its experts' gate and up projections one fused
    bank (`gate_up_proj`, as Qwen3.5-MoE, Qwen4-Exp and Llama 4 store them) beside their down projection."""
    params = {path: jnp.asarray(leaf) for path, leaf in leaves_by_path(unboxed(variables)["params"]).items()}
    layouts: dict[str, WeightLayout] = {}
    for path, leaf in params.items():
        if path[-1] != "kernel" or leaf.ndim not in (2, 3) or path[-3:-1] == ("experts", "up_proj"):
            continue
        stem = ".".join(path[:-2])
        if path[-3:-1] == ("experts", "gate_proj"):
            up = params[(*path[:-2], "up_proj", "kernel")]
            layouts[f"{stem}.gate_up_proj"] = WeightLayout(
                f"{stem}.gate_up_proj", (("params", *path), ("params", *path[:-2], "up_proj", "kernel")),
                (leaf.shape[0], leaf.shape[2] + up.shape[2], leaf.shape[1]), (0, 2, 1), concatenate=-2)
        elif path[-3:-1] == ("experts", "down_proj"):
            name = ".".join(path[:-1])
            layouts[name] = WeightLayout(name, (("params", *path),),
                                         (leaf.shape[0], leaf.shape[2], leaf.shape[1]), (0, 2, 1))
        else:
            name = ".".join(path[:-1])
            layouts[name] = WeightLayout(f"{name}.weight", (("params", *path),),
                                         (*leaf.shape[:-2], leaf.shape[-1], leaf.shape[-2]),
                                         (*range(leaf.ndim - 2), leaf.ndim - 1, leaf.ndim - 2))
    return layouts


def test_grouped_expert_lora_adapts_a_transitioned_loop_drawn_before_it(tmp_path: Path):
    """A trainer's order: the transitioned loop drawn first, then grouped expert LoRA over the base's
    external layouts (a fused gate and up bank among them) training the loop's own leaves whole. The
    experts' every projection takes factors, the loop's leaves and the routers' pass deltas train, the base
    stays frozen; saved and loaded, the adapter is the one it was."""
    base_vars = _grouped()[1]
    looped = _experts(dataclasses.replace(LOOP, steps=3, remat=False, backprop_steps=None))
    loop_vars = _into_loop(base_vars, _initialized(looped, 35))
    trained = tuple(".".join(path) for path in leaves_by_path(loop_vars["params"]) if _fresh(path))
    layouts = _base_layouts(base_vars)
    lora = LoRA(rank=4, modules=("q_proj", "gate_proj", "up_proj", "down_proj"), alpha=8.0, expert_groups=2,
                trained=trained)
    composed = lora.apply(looped, loop_vars, key=jax.random.key(36), layouts=layouts)
    params, frozen = (leaves_by_path(composed.variables[name]) for name in ("params", FROZEN))
    _assert_expert_factors(params)
    assert {("loop_transition", "scale_out"), ("loop_write_2", "w_beta")} <= set(params)
    assert any(path[-1] == "pass_delta" for path in params)
    assert frozen and not any(read_scope(path[0]) or path[-1] == "pass_delta" for path in frozen)

    variables = _drawn_factors(_drawn_fresh(composed.variables, jax.random.key(37)), jax.random.key(38))
    composed.save(variables, tmp_path)
    reloaded = LoRA.load(looped, loop_vars, tmp_path, layouts=layouts)
    ids = _tokens(0)
    np.testing.assert_array_equal(reloaded.model.apply(reloaded.variables, ids, train=False),
                                  composed.model.apply(variables, ids, train=False))


def _assert_expert_factors(params) -> None:
    """Each expert projection a grouped adapter targets holds its factors."""
    for projection in ("gate_proj", "up_proj", "down_proj"):
        held = [path for path in params if projection in path and "experts" in path and path[-1] == "lora_A"]
        assert held, projection


HF = Path(__file__).resolve().parent / "fixtures" / "hf"


@pytest.mark.parametrize("fixture", ["llama4-tiny", "qwen4-exp-tiny"])
def test_grouped_expert_lora_adapts_a_sources_fused_expert_banks(fixture, tmp_path: Path):
    """A source storing its experts as fused banks named apart from `.weight` (Llama 4's `[E, in, out]` down
    projection and packed gate and up, Qwen4-Exp's transposed ones) takes grouped expert LoRA on each
    projection: merged, it is the adapted model; saved and loaded, the adapter it was."""
    source = PretrainedDecoder.load(HF / fixture, dtype=jnp.float32, param_dtype=jnp.float32)
    lora = LoRA(rank=2, modules=("gate_proj", "up_proj", "down_proj"), alpha=4.0, expert_groups=2)
    adapted = source.adapt(lora, key=jax.random.key(39))
    _assert_expert_factors(leaves_by_path(adapted.variables["params"]))

    def draw(seed):
        variables = _drawn_factors(adapted.variables, jax.random.fold_in(jax.random.key(391), seed))
        return variables, _tokens(seed, (1, 4)) % source.model.vocab_size

    def merged(variables, ids):
        return source.model.apply(adapted.adapter.merge(variables), ids, train=False)

    def applied(variables, ids):
        return adapted.model.apply(variables, ids, train=False)

    def truth(variables, ids):
        return float64_twin(source.model).apply(adapted.adapter.merge(variables), ids, train=False)

    assert_as_exact(merged, dew_path(applied), draw, f"{fixture}'s grouped expert LoRA merged", seeds=SEEDS,
                    truth_fn=truth)
    variables = draw(0)[0]
    adapted.adapter.save(variables, tmp_path)
    reloaded = LoRA.load(source.model, source.variables, tmp_path, layouts=source.layouts)
    ids = draw(0)[1]
    np.testing.assert_array_equal(reloaded.model.apply(reloaded.variables, ids, train=False),
                                  adapted.model.apply(variables, ids, train=False))


def test_grouped_expert_lora_reloads_a_source_writing_each_expert_apart(tmp_path: Path):
    """A source writing each expert apart (Qwen3-MoE's `experts.{e}.gate_proj`) saves grouped expert LoRA as
    each expert's copy of its group's pair and loads it back as it was, as a spec of its groups does; a spec
    of no groups refuses it, and so does a file whose experts of one group write two pairs, over the base's
    variables or their shapes alike (its tensors its own either way). A spec of groups
    refuses a file adapting no expert bank, as does a file whose config states groups over none (row 20730's
    review: the last expert written bound its group's pair, and a spec or a config of groups took a file it
    did not describe)."""
    from safetensors.numpy import load_file, save_file

    from dew.lora import PEFT_CONFIG, PEFT_WEIGHTS

    source = PretrainedDecoder.load(HF / "qwen3-moe-tiny", dtype=jnp.float32, param_dtype=jnp.float32)
    lora = LoRA(rank=2, modules=("gate_proj", "up_proj", "down_proj"), alpha=4.0, expert_groups=2)
    adapted = source.adapt(lora, key=jax.random.key(396))
    variables = _drawn_factors(adapted.variables, jax.random.key(397))
    adapted.adapter.save(variables, tmp_path)
    ids = _tokens(0, (1, 4)) % source.model.vocab_size
    for reloaded in (LoRA.load(source.model, source.variables, tmp_path, layouts=source.layouts),
                     source.adapt(dataclasses.replace(lora, source=str(tmp_path)), key=0)):
        np.testing.assert_array_equal(reloaded.model.apply(reloaded.variables, ids, train=False),
                                      adapted.model.apply(variables, ids, train=False))
    with pytest.raises(ValueError):
        source.adapt(dataclasses.replace(lora, expert_groups=None, source=str(tmp_path)), key=0)
    # Expert 1's gate projection, of expert 0's group, written apart from expert 0's.
    weights = load_file(tmp_path / PEFT_WEIGHTS)
    name = next(name for name in weights if ".experts.1.gate_proj.lora_A" in name)
    weights[name] = weights[name] + 1
    save_file(weights, tmp_path / PEFT_WEIGHTS)
    # Over the base's variables and over their shapes alike: the file's tensors are its own either way.
    abstract = jax.eval_shape(lambda: source.variables)
    for base in (source.variables, abstract):
        with pytest.raises(ValueError):
            LoRA.load(source.model, base, tmp_path, layouts=source.layouts)

    attention = LoRA(rank=2, modules=("q_proj",), alpha=4.0)
    plain = tmp_path / "attention"
    held = source.adapt(attention, key=jax.random.key(398))
    held.adapter.save(_drawn_factors(held.variables, jax.random.key(399)), plain)
    with pytest.raises(ValueError):
        source.adapt(dataclasses.replace(attention, expert_groups=2, source=str(plain)), key=0)
    config = json.loads((plain / PEFT_CONFIG).read_text())
    (plain / PEFT_CONFIG).write_text(json.dumps({**config, "expert_groups": 2}))
    with pytest.raises(ValueError):
        LoRA.load(source.model, source.variables, plain, layouts=source.layouts)


def test_an_adapter_set_of_grouped_expert_lora_holds_a_factor_a_group_and_runs_each_rows_adapter():
    """A set of grouped expert LoRA adapters of one group and of two over a bank of four experts
    (`AdapterSet.of`) holds each bank's factors a group of their finest shared grouping, two, never one an
    expert (row 20730's review: a 256-expert bank of two groups held each factor 128 times), and each row
    computes what its own adapter computes alone, the base's row the base's (check 1)."""
    from dew.lora import FACTORS, AdapterSet

    source = PretrainedDecoder.load(HF / "qwen3-moe-tiny", dtype=jnp.float32, param_dtype=jnp.float32)
    modules = ("gate_proj", "up_proj", "down_proj")
    adapters = {f"{groups}": source.adapt(LoRA(rank=2, modules=modules, alpha=4.0, expert_groups=groups),
                                          key=jax.random.key(400 + groups)).adapter for groups in (1, 2)}
    drawn = {name: dataclasses.replace(adapter, variables=_drawn_factors(adapter.variables,
                                                                         jax.random.key(410 + int(name))))
             for name, adapter in adapters.items()}
    held = AdapterSet.of(drawn)
    shapes = {path: np.shape(leaf) for path, leaf in leaves_by_path(held.variables["params"]).items()}
    banks = {shape[-4] for path, shape in shapes.items()
             if path[-1] in FACTORS and len(shape) >= 4 and shape[-3] == len(drawn) + 1}
    assert banks == {2}, banks
    rows = jnp.asarray([0, 1, -1])

    def draw(seed):
        ids = jax.random.randint(jax.random.key(seed), (3, 6), 0, source.model.vocab_size)
        return held.variables, *(adapter.variables for adapter in drawn.values()), source.variables, ids

    def served(model):
        def run(set_variables, *own):
            return model.apply(set_variables, own[-1], adapters=rows)
        return jax.jit(run)

    def apart(models):
        def run(set_variables, *own):
            *alone, base, ids = own
            outputs = [model.apply(variables, ids[row:row + 1]) for row, (model, variables) in
                       enumerate(zip(models[:-1], alone, strict=True))]
            return jnp.concatenate([*outputs, models[-1].apply(base, ids[-1:])], axis=0)
        return jax.jit(run)

    models = [adapter.model for adapter in drawn.values()] + [source.model]
    assert_as_exact(served(held.model), dew_path(apart(models)), draw,
                    "an adapter set of grouped expert LoRA, a row each adapter's", seeds=SEEDS,
                    truth_fn=apart([float64_twin(model) for model in models]))


def test_plain_lora_names_no_routed_expert_of_a_fused_bank():
    """Per-expert LoRA over Llama 4 names no routed expert of its fused banks: neither factors nor a trained
    leaf (`modules_to_save`), its shared expert's modules alone; naming the fused banks alone refuses, as
    does a source whose projections no module names (Phi-3's packed `qkv_proj`)."""
    source = PretrainedDecoder.load(HF / "llama4-tiny", dtype=jnp.float32, param_dtype=jnp.float32)
    plain = source.adapt(LoRA(rank=2, modules=("q_proj", "gate_proj", "up_proj"), trained=("down_proj",)),
                         key=jax.random.key(394)).adapter
    for names in (plain.layouts, plain.trained):
        assert names and not any(".experts." in name for name in names), names
    assert any("shared_expert.gate_proj" in name for name in plain.layouts)
    assert any("shared_expert.down_proj" in name for name in plain.trained)
    experts = {name: layout for name, layout in source.layouts.items() if ".experts." in name}
    with pytest.raises(ValueError):
        LoRA(rank=2, modules=("experts.down_proj",)).apply(source.model, source.variables,
                                                           key=jax.random.key(395), layouts=experts)
    phi3 = PretrainedDecoder.load(HF / "phi3-tiny", dtype=jnp.float32, param_dtype=jnp.float32)
    with pytest.raises(ValueError):
        phi3.adapt(LoRA(rank=2, modules=("q_proj",)), key=jax.random.key(393))


# The exchange's draws spread over map tasks (`map_judge`), the trained sites' five looks' worth, a look a
# task: its six layers' leaves of a few elements a layer resolve no sooner. A draw holds 128 tokens
# (`EXCHANGED`): of 24, a frozen expert got one now and then, whose kernel's gradient rows are that token's
# inputs times one row each, so a row's error was its input's, which cancellation upstream amplifies alike in
# both arms (gate_proj's and up_proj's worst rows both 2.721e-02 of their size). One value ruling the row left
# a group over two devices undecided at every look, past 1,600 draws and its weighed check's 1,280; at 128
# tokens it decides by 512. It keeps that check (`assert_as_exact`'s `conditioning`, sized paired at 256 on
# the fleet).
EXCHANGED = (8, 16)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize(("experts", "groups", "devices"), [
    pytest.param(8, 2, 2, id="8-2-2", marks=pytest.mark.check1_shards(seeds=320, per_task=64)),
    pytest.param(8, 2, 4, id="8-2-4", marks=pytest.mark.check1_shards(
        seeds=320, per_task=64, conditioning=256, conditioning_per_task=64)),
    pytest.param(6, 2, 3, id="6-2-3", marks=pytest.mark.check1_shards(seeds=320, per_task=64)),
    pytest.param(8, 8, 2, id="8-8-2", marks=pytest.mark.check1_shards(seeds=320, per_task=64))])
def test_grouped_expert_lora_exchanges_experts_as_one_device_runs_them(experts, groups, devices, request):
    """Grouped expert LoRA over an expert mesh is its one-device call, logits and gradients: groups a
    device holds whole or in part, a device's experts across groups (6 over 3 devices in 2 groups), and a
    group an expert."""
    base = _experts(experts=experts)
    base_vars = unboxed(_initialized(base, 42, EXCHANGED))
    lora = LoRA(rank=4, modules=("gate_proj", "up_proj"), alpha=8.0, expert_groups=groups)
    adapted = lora.apply(base, base_vars, key=jax.random.key(43))
    wide = lora.apply(float64_twin(base), base_vars, key=jax.random.key(43)).model
    mesh = MeshSpec(expert=devices).build(jax.devices()[:devices])

    def applied(model):
        return lambda params, frozen, ids: model.apply({FROZEN: frozen, "params": params}, ids, train=True)

    logits = applied(adapted.model)
    # One program for every draw, traced and compiled once under the mesh it always runs under.
    stepped = jax.jit(_differentiated(logits))

    def meshed(params, frozen, ids, cotangent):
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
            return stepped(params, frozen, ids, cotangent)

    def draw(seed):
        variables = _drawn_factors(adapted.variables, jax.random.fold_in(jax.random.key(44), seed))
        ids = _tokens(seed, EXCHANGED)
        cotangent = jnp.asarray(np.random.default_rng([0x7E4, seed]).normal(size=(*EXCHANGED, VOCAB)),
                                jnp.float32)
        return variables["params"], variables[FROZEN], ids, cotangent

    @jax.jit
    def sown(params, frozen, ids):
        return adapted.model.apply({FROZEN: frozen, "params": params}, ids, train=True,
                                   mutable=[ROUTER_COLLECTION])[1][ROUTER_COLLECTION]

    def clears(inputs):
        # Each draw's routing clear of its ties, so the exchanged and the one-device call route alike.
        params, frozen, ids, _ = inputs
        return routing_margin(jax.device_get(sown(params, frozen, ids)), {}, base.mixture.top_k) >= MARGIN

    # The routers' and norms' leaves, a few elements a layer, sum their tokens' terms: each row sized by them.
    assert_as_exact(as_given(meshed), dew_path(_differentiated(logits)), clearing(draw, clears),
                    f"grouped expert LoRA, {experts} experts in {groups} groups over {devices} devices",
                    seeds=marked_seeds(request), truth_fn=_differentiated(applied(wide)), terms=True,
                    conditioning=request.node.get_closest_marker("check1_shards").kwargs.get("conditioning"))


@pytest.mark.mesh(devices=2)
def test_write_control_over_explicit_tensor_parallel_heads_is_its_one_device_call():
    """Write control over heads an Explicit mesh splits is its one-device call, its output and the
    gradients of its context, its prior and its tables, at a scalar's weights and at a token's."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    controller = WriteController(rows=2, num_heads=4, head_dim=8)
    keys = jax.random.split(jax.random.key(50), 4)
    context, prior = (jax.random.normal(key, (2, 4, 4, 8), jnp.float32) for key in keys[:2])
    params = {name: jnp.asarray(leaf) for name, leaf in
              unboxed(controller.init(keys[3], context, prior, jnp.array([0.3, 0.7])))["params"].items()}
    mesh = Mesh(np.array(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    heads, whole = NamedSharding(mesh, P(None, None, "tensor", None)), NamedSharding(mesh, P())

    def written(context, prior, tables, weights):
        return control_attention_write(context, WriteSlot((prior,), (tables,), weights))[0]

    stepped = jax.jit(with_gradients(written))

    def split(context, prior, tables, weights, cotangent):
        with jax.set_mesh(mesh):
            placed = (jax.device_put(context, heads), jax.device_put(prior, heads),
                      jax.device_put(tables, whole), jax.device_put(weights, whole),
                      jax.device_put(cotangent, heads))
            return stepped(*placed)

    def draw(seed, *, by_token: bool):
        drawn = jax.random.split(jax.random.fold_in(jax.random.key(51), seed), 5)
        keys = jax.random.split(drawn[0], len(params))
        values = {name: 0.1 * jax.random.normal(key, leaf.shape, leaf.dtype)
                  for (name, leaf), key in zip(params.items(), keys, strict=True)}
        tables = controller.apply({"params": values}, method=controller.read_parameters)
        weights = (jax.nn.softmax(jax.random.normal(drawn[1], (2, 4, 2)), axis=-1) if by_token
                   else jnp.array([0.3, 0.7], jnp.float32))
        context, prior, cotangent = (jax.random.normal(key, (2, 4, 4, 8)) for key in drawn[2:])
        return context, prior, tables, weights, cotangent

    for by_token in (False, True):
        assert_as_exact(as_given(split), dew_path(with_gradients(written)),
                        functools.partial(draw, by_token=by_token),
                        f"write control over tensor-parallel heads, by {'token' if by_token else 'scalar'}",
                        seeds=SEEDS)


def _hlo_knot_shapes(walked, required: tuple[int, ...], token_dims: tuple[int, ...]) -> list:
    """Return HLO ops whose output (or tuple-0) shape holds every dimension in `required` plus one in
    `token_dims`."""
    from dew.telemetry import hlo

    found = []
    for op in hlo.instructions(walked):
        shapes = op.proto.shape.tuple_shapes or (op.proto.shape,)
        for shape in shapes:
            dims = tuple(shape.dimensions)
            if dims and all(d in dims for d in required) and any(t in dims for t in token_dims):
                found.append((op.name, op.opcode, dims))
    return found


def _assert_tree_near(got, ref, label: str) -> None:
    """Assert every leaf of `got` matches float64 `ref` within `assert_rows_near` scaled tolerance."""
    from reference_error import assert_rows_near

    for g, t in zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True):
        ga, ta = np.asarray(g, np.float64), np.asarray(t)
        assert_rows_near(ga.reshape(-1, ga.shape[-1] if ga.ndim else 1),
                         ta.reshape(-1, ta.shape[-1] if ta.ndim else 1), label, scaled=5e-5)


def _check_shared_decode_parity(tr_small: PassTransition, tr_p, rng, batch_wt, knots: int) -> None:
    """Shared bottleneck features `[1, S, R]` decoded with independent batch-row weights `[B, 1, K]`."""
    f64 = functools.partial(np.asarray, dtype=np.float64)
    shared_feat = rng.normal(size=(1, 6, 6)).astype(np.float32) * 0.3

    def decode_got(feat, params, weights):
        dg, shift = tr_small.apply({"params": params}, feat, weights, method=tr_small.decode)
        return jnp.sum(jnp.sin(dg) + jnp.cos(shift)), (dg, shift)

    def decode_naive_f64(feat, params, weights):
        dg = jnp.tanh(jnp.einsum("...r,krd,...k->...d", feat, params["scale_out"], weights))
        shift = jnp.einsum("...r,krd,...k->...d", feat, params["shift_out"], weights)
        return jnp.sum(jnp.sin(dg) + jnp.cos(shift)), (dg, shift)

    with jax.default_matmul_precision("highest"):
        got_dec = jax.value_and_grad(decode_got, argnums=(0, 1, 2), has_aux=True)(
            jnp.asarray(shared_feat), jax.tree.map(jnp.asarray, tr_p), jnp.asarray(batch_wt))
    with jax.enable_x64(new_val=True):
        ref_dec = jax.value_and_grad(decode_naive_f64, argnums=(0, 1, 2), has_aux=True)(
            f64(shared_feat), jax.tree.map(f64, tr_p), f64(batch_wt))
    _assert_tree_near(got_dec, ref_dec, f"PassTransition.decode shared features K={knots}")


def _check_per_token_transition_and_write_parity(knots: int) -> None:
    """Verify factored per-token and batch-row `PassTransition` and `WriteController` (`K=5`) match
    independent unfactored float64 formulas in forward and backward."""
    rng = np.random.default_rng(20922)
    f64 = functools.partial(np.asarray, dtype=np.float64)
    tr_small = PassTransition(rows=knots, features=16, rank=6)
    sum_np = rng.normal(size=(2, 6, 16)).astype(np.float32) * 0.3
    del_np = rng.normal(size=(2, 6, 16)).astype(np.float32) * 0.3
    tr_p = jax.tree.map(
        lambda leaf: 0.15 * rng.normal(size=np.shape(leaf)).astype(np.float32),
        unboxed(tr_small.init(
            jax.random.key(3), sum_np, del_np, np.ones((2, 6, knots), np.float32)))["params"],
    )

    def tr_got_fn(summary, delta, params, weights):
        dg, shift = tr_small.apply({"params": params}, summary, delta, weights)
        return jnp.sum(jnp.sin(dg) + jnp.cos(shift)), (dg, shift)

    def tr_naive_f64(summary, delta, params, weights):
        s_n = summary * jax.lax.rsqrt(jnp.mean(summary * summary, axis=-1, keepdims=True) + 1e-6)
        d_n = delta * jax.lax.rsqrt(jnp.mean(delta * delta, axis=-1, keepdims=True) + 1e-6)
        joined = jnp.concatenate([s_n, d_n], axis=-1)
        hidden = jnp.einsum("...i,kio,...k->...o", joined, params["proj"], weights)
        q, k, v, c, b_log = jnp.split(hidden, 5, axis=-1)
        beta = jax.nn.sigmoid(b_log)
        feat = beta * (jax.nn.silu(q) * v) + (1.0 - beta) * k + c
        dg = jnp.tanh(jnp.einsum("...r,krd,...k->...d", feat, params["scale_out"], weights))
        shift = jnp.einsum("...r,krd,...k->...d", feat, params["shift_out"], weights)
        return jnp.sum(jnp.sin(dg) + jnp.cos(shift)), (dg, shift)

    wc_small = WriteController(rows=knots, num_heads=4, head_dim=8)
    ctx_np = rng.normal(size=(2, 6, 4, 8)).astype(np.float32) * 0.3
    pri_np = rng.normal(size=(2, 6, 4, 8)).astype(np.float32) * 0.3
    wc_p = jax.tree.map(
        lambda leaf: 0.15 * rng.normal(size=np.shape(leaf)).astype(np.float32),
        unboxed(wc_small.init(
            jax.random.key(4), ctx_np, pri_np, np.ones((2, 6, knots), np.float32)))["params"],
    )

    def wc_got_fn(context, prior, params, weights):
        tables = wc_small.apply({"params": params}, method=wc_small.read_parameters)
        out, _ = control_attention_write(context, WriteSlot((prior,), (tables,), weights))
        return jnp.sum(jnp.sin(out)), out

    def wc_naive_f64(context, prior, params, weights):
        w_b = jnp.broadcast_to(weights, (context.shape[0], context.shape[1], knots))
        ms_c = jnp.mean(context * context, axis=-1, keepdims=True)
        ms_p = jnp.mean(prior * prior, axis=-1, keepdims=True)
        n_c, n_p = jnp.sqrt(ms_c + 1e-6), jnp.sqrt(ms_p + 1e-6)
        p_hat = prior / n_p
        cos_cp = jnp.mean(context * p_hat, axis=-1, keepdims=True) / n_c
        rho_c = jnp.sqrt(jnp.mean(ms_c[..., 0], axis=-1, keepdims=True) + 1e-6)[..., None]
        rho_p = jnp.sqrt(jnp.mean(ms_p[..., 0], axis=-1, keepdims=True) + 1e-6)[..., None]
        feat = jnp.concatenate([jnp.log(n_c[..., 0]), jnp.log(n_p[..., 0]), cos_cp[..., 0]], axis=-1)
        beta = jnp.einsum("bsi,kih->bskh", feat, params["w_beta"]) + params["b_beta"]
        beta = jnp.tanh(jnp.einsum("bskh,bsk->bsh", beta, w_b))[..., None]
        s_val = jnp.tanh(jnp.einsum("bsk,k->bs", w_b, params["s_logit"][..., 0]))[..., None, None]
        u_base = jnp.exp(s_val * jnp.clip(jnp.log(rho_p) - jnp.log(rho_c), -6.0, 6.0)) * context
        u_delta = u_base - beta * jnp.mean(u_base * p_hat, axis=-1, keepdims=True) * p_hat
        w_u = params["w_gate_u"].reshape(knots, 4, 8, -1)
        w_o = params["w_gate_out"].reshape(knots, -1, 4, 8)
        b_o = params["b_gate_out"].reshape(knots, 4, 8)
        hid = (jnp.einsum("bshd,khdr->bskr", u_delta, w_u)
               + jnp.einsum("bsf,kfr->bskr", feat, params["w_gate_f"]) + params["b_gate_1"])
        gate = jax.nn.silu(jnp.einsum("bskr,bsk->bsr", hid, w_b))
        dg = jnp.tanh(jnp.einsum("bskhd,bsk->bshd", jnp.einsum("bsr,krhd->bskhd", gate, w_o) + b_o, w_b))
        out = u_delta + dg * u_delta
        return jnp.sum(jnp.sin(out)), out

    weight_forms = (
        ("token", np.asarray(jax.nn.softmax(rng.normal(size=(2, 6, knots)).astype(np.float32), axis=-1))),
        ("batch", np.asarray(jax.nn.softmax(rng.normal(size=(2, 1, knots)).astype(np.float32), axis=-1))),
    )
    for label, wt_np in weight_forms:
        for name, got_fn, ref_fn, a_np, b_np, p_np in (
            ("PassTransition", tr_got_fn, tr_naive_f64, sum_np, del_np, tr_p),
            ("WriteController", wc_got_fn, wc_naive_f64, ctx_np, pri_np, wc_p),
        ):
            with jax.default_matmul_precision("highest"):
                got = jax.value_and_grad(got_fn, argnums=(0, 1, 2, 3), has_aux=True)(
                    jnp.asarray(a_np), jnp.asarray(b_np), jax.tree.map(jnp.asarray, p_np), jnp.asarray(wt_np))
            with jax.enable_x64(new_val=True):
                ref = jax.value_and_grad(ref_fn, argnums=(0, 1, 2, 3), has_aux=True)(
                    f64(a_np), f64(b_np), jax.tree.map(f64, p_np), f64(wt_np))
            _assert_tree_near(got, ref, f"{name} K={knots} {label}")
    _check_shared_decode_parity(tr_small, tr_p, rng, weight_forms[1][1], knots)


def test_per_token_write_control_and_pass_transition_avoid_knot_width_intermediates_on_sm103():
    """Compile per-token (`K=5`) `control_attention_write` and `PassTransition` value+grad on a compile-only
    B300 (`sm103`) at production widths (`B=2, S=4096, H=32, d_h=128` / `D=2048`): neither materializes a
    `K`-multiplied `[B, S, K, H, d_h]` or `[B, S, K, D]` intermediate, and both match independent float64
    unfactored formulas in forward and backward."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import generation, refusals
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import hlo_module

    b, s, knots, heads, head_dim, width, rank = 2, 4096, 5, 32, 128, 2048, 64
    wc_controller = WriteController(rows=knots, num_heads=heads, head_dim=head_dim)
    wc_specs = (
        jax.ShapeDtypeStruct((b, s, heads, head_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((b, s, heads, head_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((b, s, knots), jnp.float32),
    )
    wc_params = unboxed(jax.eval_shape(wc_controller.init, jax.random.key(0), *wc_specs))["params"]

    def wc_loss(context, prior, params, weights):
        tables = wc_controller.apply({"params": params}, method=wc_controller.read_parameters)
        out, _ = control_attention_write(context, WriteSlot((prior,), (tables,), weights))
        return jnp.sum(jnp.sin(out.astype(jnp.float32)))

    with generation.assumed("sm103"), refusals.scope():
        wc_exe = lowered_for(
            jax.value_and_grad(wc_loss, argnums=(0, 1, 2, 3)),
            (wc_specs[0], wc_specs[1], wc_params, wc_specs[2]), "sm103").compile()
    wc_walked = hlo.walk(hlo_module(wc_exe))
    knot_head_ops = _hlo_knot_shapes(wc_walked, (knots, heads, head_dim), (s, b * s))
    assert not knot_head_ops, knot_head_ops
    wc_mem = hlo.memory_analysis(wc_exe)
    assert wc_mem is not None and wc_mem.temp_size_in_bytes < b * s * knots * heads * head_dim * 4, wc_mem

    transition = PassTransition(rows=knots, features=width, rank=rank)
    tr_specs = (
        jax.ShapeDtypeStruct((b, s, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((b, s, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((b, s, knots), jnp.float32),
    )
    tr_params = unboxed(jax.eval_shape(transition.init, jax.random.key(1), *tr_specs))["params"]

    def tr_loss(summary, delta, params, weights):
        dg, shift = transition.apply({"params": params}, summary, delta, weights)
        return jnp.sum(jnp.sin(dg) + jnp.cos(shift))

    with generation.assumed("sm103"), refusals.scope():
        tr_exe = lowered_for(
            jax.value_and_grad(tr_loss, argnums=(0, 1, 2, 3)),
            (tr_specs[0], tr_specs[1], tr_params, tr_specs[2]), "sm103").compile()
    tr_walked = hlo.walk(hlo_module(tr_exe))
    knot_width_ops = _hlo_knot_shapes(tr_walked, (knots, width), (s, b * s))
    assert not knot_width_ops, knot_width_ops
    tr_mem = hlo.memory_analysis(tr_exe)
    assert tr_mem is not None and tr_mem.temp_size_in_bytes < 7 * b * s * width * 4, tr_mem
    # Verify `_transition_decode` fuses `scale_out` and `shift_out` into one forward `2 * width` decode GEMM
    # (rather than two separate `width` decode GEMMs reading `features` twice), and verify
    # `CrossPassMemory.update` fuses `qb` and `qm` into one `[lanes, 1 + lanes, width]` contraction reading
    # `lanes` once.
    with generation.assumed("sm103"), refusals.scope():
        tr_fwd_exe = lowered_for(
            lambda summary, delta, params, weights: transition.apply({"params": params}, summary, delta,
                                                                     weights),
            (tr_specs[0], tr_specs[1], tr_params, tr_specs[2]), "sm103").compile()
    tr_fwd_dots = [
        tuple((inst.proto.shape.tuple_shapes[0] if inst.proto.shape.tuple_shapes
               else inst.proto.shape).dimensions)
        for inst in hlo.instructions(hlo.walk(hlo_module(tr_fwd_exe)))
        if inst.opcode == "dot" or (
            inst.opcode == "custom-call" and inst.proto.custom_call_target.startswith("__cublas"))
    ]
    assert any(2 * width in dims and (b * s in dims or s in dims) for dims in tr_fwd_dots), tr_fwd_dots
    assert not any(width in dims and (b * s in dims or s in dims) for dims in tr_fwd_dots), tr_fwd_dots
    _check_memory_update_joined_query_on_sm103()
    _check_per_token_transition_and_write_parity(knots)


def _check_memory_update_joined_query_on_sm103() -> None:
    """Verify `CrossPassMemory.update` fuses `qb` (`[H, D]`) and `qm` (`[H, H, D]`) into a single
    elementwise-fused `_fused_lane_dots` pass on `sm103` (zero `while` loops, zero FP32 cuBLAS
    materialization of `[H, B, S, D]` lanes) and holds float64 forward/backward parity."""
    import math

    from kernel_compile import lowered_for

    from dew.nn.activations import logistic
    from dew.nn.hyper_connections import softmax_sinkhorn
    from dew.nn.kernels import generation, refusals
    from dew.nn.pass_rules import CrossPassMemory, _lane_last, _rows_and_inverse, mixed_lanes, mixed_table
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import hlo_module
    from dew.training.live_buffers import assignment_of

    b, s, lanes_n, knots, width = 2, 1024, 4, 3, 2048
    memory = CrossPassMemory(rows=knots, update_rows=knots, lanes=lanes_n, features=width)
    specs = (
        jax.ShapeDtypeStruct((lanes_n, b, s, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((b, s, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((b, s, knots), jnp.float32),
    )
    params = unboxed(jax.eval_shape(
        lambda key, lanes_in, total_in, weights_in: memory.init(
            key, lanes_in, total_in, weights_in, method=CrossPassMemory.update),
        jax.random.key(7), *specs))["params"]

    def mem_loss(lanes_in, total_in, weights_in, params_in):
        out = memory.apply({"params": params_in}, lanes_in, total_in, weights_in,
                           method=CrossPassMemory.update)
        return jnp.sum(jnp.sin(jnp.asarray(out, jnp.float32)))

    with generation.assumed("sm103"), refusals.scope():
        exe = lowered_for(jax.value_and_grad(mem_loss, argnums=(0, 1, 2, 3)),
                          (*specs, params), "sm103").compile()
    walked = hlo.walk(hlo_module(exe))
    insts = list(hlo.instructions(walked))
    assert not any(ins.entry and ins.opcode == "while" for ins in insts), [
        ins.name for ins in insts if ins.entry and ins.opcode == "while"
    ]
    dot_shapes = [
        tuple((inst.proto.shape.tuple_shapes[0] if inst.proto.shape.tuple_shapes
               else inst.proto.shape).dimensions)
        for inst in insts
        if inst.opcode == "dot" or (
            inst.opcode == "custom-call" and inst.proto.custom_call_target.startswith("__cublas"))
    ]
    assert not any(lanes_n + 1 in dims and lanes_n in dims for dims in dot_shapes), dot_shapes
    wide_f32_lanes = [
        (iv.shape, iv.op_name) for iv in assignment_of(exe).intervals()
        if iv.dtype == "f32" and math.prod(iv.shape) >= lanes_n * b * s * width
    ]
    assert not wide_f32_lanes, wide_f32_lanes

    rng = np.random.default_rng(20922)
    sm = CrossPassMemory(rows=knots, update_rows=knots, lanes=lanes_n, features=32)
    lanes_np = rng.normal(size=(lanes_n, 2, 6, 32)).astype(np.float32) * 0.3
    total_np = rng.normal(size=(2, 6, 32)).astype(np.float32) * 0.3
    w_np = jax.nn.softmax(rng.normal(size=(2, 6, knots)).astype(np.float32), axis=-1)
    sm_vars = sm.init(jax.random.key(9), jnp.asarray(lanes_np), jnp.asarray(total_np), w_np,
                      method=CrossPassMemory.update)
    sm_p = {k: jax.tree.map(lambda leaf: jnp.asarray(rng.normal(size=leaf.shape).astype(np.float32) * 0.2), v)
            for k, v in sm_vars["params"].items()}

    def got_fn(lanes_in, total_in, w_in, p_in):
        out = sm.apply({"params": p_in}, lanes_in, total_in, w_in, method=CrossPassMemory.update)
        return jnp.sum(jnp.sin(jnp.asarray(out)))

    def ref_fn(lanes_in, total_in, w_in, p_in):
        rows, inv = _rows_and_inverse(lanes_in, sm.norm_eps)
        qb = jnp.stack([p_in[f"q_beta_{i}"] for i in range(lanes_n)])
        bb = jnp.stack([p_in[f"update_rate_{r}"] for r in range(knots)])
        qm = jnp.stack([jnp.stack([p_in[f"q_mix_{i}_{j}"] for j in range(lanes_n)]) for i in range(lanes_n)])
        bm = jnp.stack([jnp.stack([p_in[f"update_mix_{r}_{i}"] for i in range(lanes_n)])
                        for r in range(knots)])
        scale = _lane_last(inv) * (32 ** -0.5)
        rate = logistic(jnp.einsum("h...d,hd->...h", rows, qb) * scale + mixed_table(w_in, bb))
        logits = jnp.einsum("h...d,hjd->...hj", rows, qm) * scale[..., None] + mixed_table(w_in, bm)
        mix = softmax_sinkhorn(logits, sm.sinkhorn_iters, 1e-6)
        return jnp.sum(jnp.sin(mixed_lanes(lanes_in, mix, rate, total_in)))

    with jax.enable_x64(new_val=True):
        args64 = jax.tree.map(lambda leaf: jnp.asarray(np.asarray(leaf), jnp.float64),
                              (lanes_np, total_np, w_np, sm_p))
        ref_vg = jax.value_and_grad(ref_fn, argnums=(0, 1, 2, 3))(*args64)
    got_vg = jax.value_and_grad(got_fn, argnums=(0, 1, 2, 3))(
        jnp.asarray(lanes_np), jnp.asarray(total_np), w_np, sm_p)
    _assert_tree_near(got_vg, ref_vg, "CrossPassMemory.update fused qb+qm")
