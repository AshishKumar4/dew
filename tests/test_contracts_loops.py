"""Derivative contracts of a looped block's own seams (`contract_support.assert_contract`): a residual-read
pass's span (`dew.nn.backbones.spanned`)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from contract_support import assert_contract, normal_draw
from flax import linen as nn

from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import ResidualReads, TimeReads


def _draw_loop_tangent_sample(init_fn, seed: int, *, offset: int, vocab: int, moved_reads):
    """Draw `(variables, tokens, cotangent, tangent)` for looped Check-1 VJP/JVP parity."""
    import numpy as np

    rng = np.random.default_rng(seed + offset)
    tok = jnp.asarray(rng.integers(1, vocab, (2, 12)), jnp.int32)
    cot = jax.random.normal(jax.random.key(seed + offset + 1), (*tok.shape, vocab), jnp.float32) * 0.1
    v = moved_reads(init_fn(jax.random.key(seed + offset), tok), seed + offset)
    p_leaves, p_def = jax.tree.flatten(v["params"])
    keys = jax.random.split(jax.random.key(seed + offset + 2), len(p_leaves))
    tan = p_def.unflatten([jax.random.normal(k, x.shape, x.dtype) * 0.1
                           for k, x in zip(keys, p_leaves, strict=True)])
    return v, tok, cot, tan


def _run_manual_moe_step(model, variables, tokens, *, passes: int):
    """Run an all-Manual `shard_map(check_vma=True)` MoE step with `ROUTER_COLLECTION` sows."""
    import numpy as np

    from dew.nn.kernels import generation, options
    from dew.nn.moe import ROUTER_COLLECTION

    manual_mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("data",))

    @functools.partial(jax.shard_map, mesh=manual_mesh,
                       in_specs=(jax.sharding.PartitionSpec(), jax.sharding.PartitionSpec("data")),
                       out_specs=jax.sharding.PartitionSpec("data"), check_vma=True)
    def _manual(v_in, batch_tokens):
        def loss(params):
            y, st = model.apply({**v_in, "params": params}, batch_tokens, train=True,
                                mutable=[ROUTER_COLLECTION], loop_passes=jnp.int32(passes))
            aux = sum((jnp.sum(jnp.square(a)) for a in jax.tree.leaves(st)
                       if jnp.issubdtype(a.dtype, jnp.floating)), jnp.asarray(0.0, jnp.float32))
            return jnp.sum(y ** 2) + 0.01 * aux

        val, grads = jax.value_and_grad(loss)(v_in["params"])
        return val[None] + sum((jnp.sum(g ** 2) for g in jax.tree.leaves(grads)),
                               jnp.asarray(0.0, jnp.float32))[None]

    with generation.chosen(layer_scan="scanned"):
        return options.jit(_manual)(
            variables, jax.device_put(tokens, jax.sharding.NamedSharding(
                manual_mesh, jax.sharding.PartitionSpec("data"))))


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


def test_a_cut_residual_read_window_deduplicates_adjacent_endpoints():
    """A cut `SpanOffsets` window (`loop_window._dedup_window_passes`) over grouped sub-blocks (size 3)
    with MoE `ROUTER_COLLECTION` sows (floating scores + inert indices/ran) matches plain un-rematted value,
    VJP, and JVP across `K=2, 4, 6`, and stores one `[W, blocks, ...]` endpoint history."""
    import dataclasses

    from reference_error import as_given, assert_as_exact, dew_path
    from test_loop import VOCAB, tiny
    from test_residual_reads import moved_reads

    from dew.nn.backbones import loop_window
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, Mixture
    from dew.nn.moe import ROUTER_COLLECTION
    from dew.nn.programs import equations

    rule = ResidualReads(
        block_size=3, read_at=TimeReads(knots=2, anchor_shift=True),
        previous_weight=0.0, adapter_rank=4, memory_lanes=1,
        identity_keys=True, core_read=True,
    )
    pol = dataclasses.replace(REMAT_POLICIES["minimal_with_context"], spanned_local=True, spanned_chunk=2)
    loop_d = Loop(steps=6, layers=(1, 7), step_norm=False, remat=True, backprop_steps=4, sampler="exp",
                  exits=False, rule=rule)
    loop_r = dataclasses.replace(loop_d, remat=False)
    mix = Mixture(experts=4, top_k=2)
    m_dedup = tiny(num_layers=8, dtype="float32", mixture=mix, remat=pol, loop=loop_d)
    m_ref = tiny(num_layers=8, dtype="float32", mixture=mix, remat=None, loop=loop_r)
    m_f64 = tiny(num_layers=8, dtype="float64", mixture=mix, remat=None, loop=loop_r)

    init_dedup = jax.jit(lambda k, tok: m_ref.init(k, tok, train=True))

    def _draw(seed):
        return _draw_loop_tangent_sample(init_dedup, seed, offset=20, vocab=VOCAB, moved_reads=moved_reads)

    def _eval(model, *, wide: bool = False, forward_jvp: bool = False):
        w_dt = jnp.float64 if wide else jnp.float32

        def _run(v, tok, cot, tan, k_passes):
            v_in = jax.tree.map(lambda a: a.astype(jnp.float64), v) if wide else v
            t_in = jax.tree.map(lambda a: a.astype(w_dt), tan)
            c_in = cot.astype(w_dt)

            def loss(p):
                y, st = model.apply({**v_in, "params": p}, tok, train=True,
                                    mutable=[ROUTER_COLLECTION], loop_passes=k_passes)
                aux = sum((jnp.sum(a.astype(w_dt)) for a in jax.tree.leaves(st)
                           if jnp.issubdtype(a.dtype, jnp.floating)), jnp.asarray(0.0, w_dt))
                return jnp.sum(y.astype(w_dt) * c_in) + 0.01 * aux, y

            (val, y), grads = jax.value_and_grad(loss, has_aux=True)(v_in["params"])
            if forward_jvp:
                _, dy = jax.jvp(lambda p: loss(p)[0], (v_in["params"],), (t_in,))
            else:
                dy = sum((jnp.sum(t.astype(w_dt) * g.astype(w_dt))
                          for t, g in zip(jax.tree.leaves(t_in), jax.tree.leaves(grads), strict=True)),
                         jnp.asarray(0.0, w_dt))
            return (val, dy, y, *jax.tree.leaves(grads))

        return jax.jit(_run)

    run_dedup = _eval(m_dedup, forward_jvp=True)
    run_ref = dew_path(_eval(m_ref, forward_jvp=False))
    run_f64 = as_given(_eval(m_f64, wide=True, forward_jvp=False))
    for k_passes in (2, 4, 6):
        k_arr = jnp.int32(k_passes)
        assert_as_exact(
            run_dedup,
            run_ref,
            lambda seed, _k=k_arr: (*_draw(seed), _k),
            f"dedup window endpoints K={k_passes}",
            seeds=8,
            truth_fn=run_f64,
        )

    # Confirm `_dedup_window_passes` actually ran (did not return None) and emits one endpoint history.
    v0, t0, c0, _ = _draw(0)
    calls: list[bool] = []
    orig_dedup = loop_window._dedup_window_passes

    def _spy(*a, **kw):
        out = orig_dedup(*a, **kw)
        calls.append(out is not None)
        return out

    loop_window._dedup_window_passes = _spy
    try:
        def _loss0(params):
            y, st = m_dedup.apply({**v0, "params": params}, t0, train=True,
                                  mutable=[ROUTER_COLLECTION], loop_passes=jnp.int32(6))
            aux = sum((jnp.sum(a.astype(jnp.float32)) for a in jax.tree.leaves(st)
                       if jnp.issubdtype(a.dtype, jnp.floating)), jnp.asarray(0.0, jnp.float32))
            return jnp.sum(y.astype(jnp.float32) * c0) + 0.01 * aux

        vg_jaxpr = jax.make_jaxpr(jax.value_and_grad(_loss0))(v0["params"]).jaxpr
    finally:
        loop_window._dedup_window_passes = orig_dedup
    assert calls and all(calls), calls
    ep_shape = (4, 2, t0.shape[0], t0.shape[1], m_dedup.emb_features)
    scan_ep_outs = [
        sum(1 for v in eqn.outvars if getattr(v.aval, "shape", None) == ep_shape)
        for eqn in equations(vg_jaxpr) if eqn.primitive.name == "scan"
    ]
    assert max(scan_ep_outs, default=0) == 1, scan_ep_outs


def _window_rule() -> ResidualReads:
    """The cut windows' residual reads (`test_a_cut_residual_read_window_*`): blocks of three layers read
    at two knots, an adapter of rank 4, one memory lane, identity keys and the core read."""
    return ResidualReads(block_size=3, read_at=TimeReads(knots=2, anchor_shift=True), previous_weight=0.0,
                         adapter_rank=4, memory_lanes=1, identity_keys=True, core_read=True)


def _window_tokens(vocab: int) -> jax.Array:
    """The cut windows' four rows of 13 tokens."""
    return jnp.asarray(np.random.default_rng(7).integers(1, vocab, (4, 13)), jnp.int32)


def _window_policy():
    """The cut windows' rematerialization: the minimal policy keeping its context, spanned locally in
    chunks of two."""
    import dataclasses

    from dew.nn.backbones.decoder_block import REMAT_POLICIES

    return dataclasses.replace(REMAT_POLICIES["minimal_with_context"], spanned_local=True, spanned_chunk=2)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("exits", [False, True], ids=["passes", "exits"])
def test_a_cut_residual_read_window_deduplicates_on_fsdp_mesh(exits):
    """A `Trainer`'s step over a gathered cut window on an FSDP=2 mesh, its passes sampled, its experts'
    router sowing `ExpertBalance` under `spanned_chunk=2`: its window's passes deduplicated
    (`_dedup_window_passes`), or with `exits=True` its histories under Explicit sharding, neither
    deduplicated nor recomputed; its loss finite."""
    import optax
    from test_loop import VOCAB, tiny

    from dew.distributed.batches import shard_batch
    from dew.layout import coordinates
    from dew.nn.backbones import loop_window
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.kernels import generation
    from dew.objectives.lm import LMObjective
    from dew.objectives.routing import ExpertBalance
    from dew.training import Layout, MeshSpec, SampledPasses, Trainer, TrainerAdvanced

    segs = jnp.asarray([[1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0]] * 4, jnp.int32)
    pos = jnp.asarray([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0]] * 4, jnp.int32)
    raw_batch = {"text": _window_tokens(VOCAB),
                 "text_coordinates": coordinates(segments=segs, positions=pos, valid=segs > 0,
                                                 max_segments=2)}
    sampled = SampledPasses(law="discrete", cap=6, choices=(2, 4, 6), weights=(0.2, 0.5, 0.3))
    mesh = MeshSpec(fsdp=2)
    built_mesh = mesh.build(jax.devices()[:2])
    remat, layers = (False, 9) if exits else (True, 8)
    loop_g = Loop(steps=6, layers=(1, 7), gathered=True, step_norm=False, remat=remat,
                  backprop_steps=4, sampler="exp", exits=exits, rule=_window_rule())
    m_g = tiny(num_layers=layers, dtype="bfloat16", mixture=Mixture(experts=4, top_k=2),
               remat=_window_policy(), loop=loop_g)
    obj = LMObjective(m_g, 12, balance=ExpertBalance(aux_loss_alpha=0.001),
                      pass_weights="mean" if exits else None)
    trainer = Trainer(obj, optax.adam(1e-3), split=1, key=jax.random.key(0), mesh=mesh,
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0),
                                               sampled_passes=sampled),
                      checkpoints=None, tracker=None)
    trainer.device_mesh = built_mesh
    orig_dedup = loop_window._dedup_window_passes
    orig_recomp = loop_window.recomputed_pass
    fsdp_calls: list[bool] = []
    recomp_calls: list[bool] = []

    def _spy_fsdp(*a, **kw):
        out = orig_dedup(*a, **kw)
        fsdp_calls.append(out is not None)
        return out

    def _spy_recomp(*a, **kw):
        recomp_calls.append(True)
        return orig_recomp(*a, **kw)

    loop_window._dedup_window_passes = _spy_fsdp
    loop_window.recomputed_pass = _spy_recomp
    try:
        with generation.chosen(layer_scan="scanned"):
            state = trainer.place()[0]
            batch = shard_batch(built_mesh, raw_batch)
            _, loss_v, *_ = trainer.compile(state, batch)(state, batch)
    finally:
        loop_window._dedup_window_passes = orig_dedup
        loop_window.recomputed_pass = orig_recomp
    if exits:
        assert not fsdp_calls and not recomp_calls, (fsdp_calls, recomp_calls)
    else:
        assert fsdp_calls and all(fsdp_calls), fsdp_calls
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(loss_v)), loss_v


@pytest.mark.mesh(devices=2)
def test_a_cut_residual_read_window_steps_under_a_checked_manual_map():
    """A cut window's mixture step within a checked Manual map over its batch (`shard_map`,
    `check_vma=True`): its skipped passes' zeros, its router's sows and its reverse accumulators keep
    `.varying`, its loss and gradients finite."""
    from test_loop import VOCAB, tiny

    from dew.nn.backbones.decoder_block import Mixture

    tokens = _window_tokens(VOCAB)[:, :12]
    loop_m = Loop(steps=6, layers=(1, 7), step_norm=False, remat=True, backprop_steps=4,
                  sampler="exp", exits=False, rule=_window_rule())
    m_m = tiny(num_layers=8, dtype="float32", mixture=Mixture(experts=4, top_k=2), remat=_window_policy(),
               loop=loop_m)
    v_m = nn.unbox(m_m.init(jax.random.key(3), tokens, train=True))
    manual_out = _run_manual_moe_step(m_m, v_m, tokens, passes=2)
    assert np.isfinite(np.asarray(manual_out)).all(), manual_out


@pytest.mark.mesh(devices=2)
def test_a_deduplicated_cut_window_differentiates_its_exit_coda_on_fsdp():
    """A deduplicated cut window (`_dedup_window_passes`) on a gathered Explicit FSDP=2 mesh differentiates
    the exit coda's leaves it holds static (`static_params`, the caller's mesh's), their gradients not all
    zero and on par with the window run without deduplication."""
    import optax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near
    from test_loop import VOCAB, tiny

    from dew.nn.backbones import loop_window
    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.backbones.layer_names import group_layers
    from dew.nn.kernels import generation
    from dew.nn.residuals import Residual
    from dew.nn.sharding import placing
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced

    loop_ex = Loop(steps=4, layers=(1, 7), gathered=True, step_norm=False, remat=True,
                   backprop_steps=2, sampler="exp", exits=True, rule=_window_rule())
    pol_ex = RematPolicy(save=(Residual.Q_PROJ, Residual.K_PROJ, Residual.V_PROJ), spanned_local=True)
    m_ex = tiny(num_layers=8, dtype="float32", remat=pol_ex, loop=loop_ex)
    layout_ex = Layout(min_shard=1, tolerance=1.0)
    obj_ex = LMObjective(m_ex, 12, pass_weights="mean")
    tr_ex = Trainer(obj_ex, optax.adam(1e-3), split=1, key=jax.random.key(41), mesh=MeshSpec(fsdp=2),
                    advanced=TrainerAdvanced(layout=layout_ex),
                    checkpoints=None, tracker=None)
    built_mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
    tr_ex.device_mesh = built_mesh
    v_ex = tr_ex.place()[0].variables
    row_sh = NamedSharding(built_mesh, P("fsdp", None))
    cot_sh = NamedSharding(built_mesh, P("fsdp", None, None))
    ids = _window_tokens(VOCAB)[:, :12]
    ids_sh = jax.device_put(ids, row_sh)
    cot = jax.device_put(
        jax.random.normal(jax.random.key(42), (*ids.shape, VOCAB), jnp.float32) * 0.1, cot_sh)

    def run_grad(*, dedup: bool):
        orig = loop_window._dedup_window_passes
        seen_static: list[set[str]] = []
        if not dedup:
            loop_window._dedup_window_passes = lambda *a, **kw: None
        else:
            orig_split = loop_window._split_window_params

            def _spy_split(model, views):
                act, stat = orig_split(model, views)
                seen_static.append({k for k, v in stat.items() if jax.tree.leaves(v)})
                return act, stat

            loop_window._split_window_params = _spy_split
        try:
            def loss(p):
                y, st = m_ex.apply({**v_ex, "params": p}, ids_sh, train=True, mutable=["exits"],
                                   loop_passes=jnp.int32(4))
                ex = sum((jnp.sum(a ** 2) for a in jax.tree.leaves(st)
                          if jnp.issubdtype(a.dtype, jnp.floating)), jnp.asarray(0.0, jnp.float32))
                return jnp.sum(y * cot) + 0.1 * ex

            with jax.set_mesh(built_mesh), placing(layout_ex), generation.chosen(layer_scan="scanned"):
                return jax.jit(jax.grad(loss))(v_ex["params"]), seen_static
        finally:
            loop_window._dedup_window_passes = orig
            if dedup:
                loop_window._split_window_params = orig_split

    g_dedup, seen_static = run_grad(dedup=True)
    g_ref, _ = run_grad(dedup=False)
    coda_keys = [k for k in g_dedup if (run_r := group_layers(k)) is not None and 7 in run_r]
    assert coda_keys, list(g_dedup)
    assert seen_static and any("layers_0" in keys for keys in seen_static), seen_static
    assert any(float(np.max(np.abs(np.asarray(leaf)))) > 0.0
               for k in coda_keys for leaf in jax.tree.leaves(g_dedup[k])), coda_keys
    for a, b in zip(jax.tree.leaves(g_dedup), jax.tree.leaves(g_ref), strict=True):
        arr_a, arr_b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        a2 = arr_a.reshape(-1, arr_a.shape[-1]) if arr_a.ndim else arr_a.reshape(1, 1)
        b2 = arr_b.reshape(-1, arr_b.shape[-1]) if arr_b.ndim else arr_b.reshape(1, 1)
        assert_rows_near(a2, b2, "dedup exit-coda grad", scaled=1e-4)


def test_through_taps_reads_mixed_frozen_and_plain_trees_alike():
    """`pass_rules._through_taps` maps a tap over mixed `FrozenDict`/`dict` subtrees and bare array leaves,
    a `None` tap leaving its leaf as it is."""
    from flax.core import freeze

    from dew.nn.pass_rules import _through_taps

    arr_a, arr_b = jnp.ones((2,)), jnp.full((2,), 3.0)
    mixed = _through_taps(
        lambda leaf, tap: leaf + tap,
        {"sub": freeze({"k": arr_a, "skip": arr_b}), "leaf": arr_a},
        {"sub": {"k": arr_b, "skip": None}, "leaf": arr_b},
    )
    np.testing.assert_array_equal(np.asarray(mixed["sub"]["k"]), np.asarray([4.0, 4.0]))
    np.testing.assert_array_equal(np.asarray(mixed["sub"]["skip"]), np.asarray([3.0, 3.0]))
    np.testing.assert_array_equal(np.asarray(mixed["leaf"]), np.asarray([4.0, 4.0]))


def test_a_spanned_q_and_its_window_endpoints_offload_to_the_host_on_sm103():
    """Compile 6-layer all-loop models (`layers=(0, 6)`, zero prelude/coda layers) with public `jax.jit` on
    `sm103` to verify (a) `RematPolicy(spanned_local=True, offload=(Residual.Q_PROJ,))` offloads `Q_PROJ`
    inside the span (not prelude/coda), and (b) both dedup (`step_gate=False`) and fallback
    (`step_gate=True`) windows honor host endpoint offloading under public `jax.jit`."""
    import dataclasses

    from test_loop import VOCAB, tiny

    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.kernels import generation
    from dew.nn.residuals import Residual

    rule, ids = _window_rule(), _window_tokens(VOCAB)[:, :12]
    pol_off = RematPolicy(save=(Residual.K_PROJ, Residual.V_PROJ), offload=(Residual.Q_PROJ,),
                          spanned_local=True)
    pol_save = RematPolicy(save=(Residual.Q_PROJ, Residual.K_PROJ, Residual.V_PROJ), offload=(),
                           spanned_local=True)
    gpu_mesh = jax.sharding.Mesh(np.asarray(generation.compile_only_gpus("sm103", 1)), ("data",))
    spec = jax.sharding.NamedSharding(gpu_mesh, jax.sharding.PartitionSpec())
    abs_ids = jax.ShapeDtypeStruct(ids.shape, ids.dtype, sharding=spec)
    abs_cot = jax.ShapeDtypeStruct((*ids.shape, VOCAB), jnp.float32, sharding=spec)
    abs_k = jax.ShapeDtypeStruct((), jnp.int32, sharding=spec)

    def compile_all_loop(pol, use_rule, *, steps: int = 3, loop_remat: bool = True,
                         backprop_steps: int | None = 2):
        rule_2 = dataclasses.replace(use_rule, block_size=2)
        model = tiny(num_layers=4, dtype="float32", remat=pol,
                     loop=Loop(steps=steps, layers=(0, 4), step_norm=False, remat=loop_remat,
                               backprop_steps=backprop_steps, sampler="exp", exits=False, rule=rule_2))
        params = nn.unbox(model.init(jax.random.key(43), ids, train=True))["params"]
        abs_p = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=spec), params)
        with (generation.assumed("sm103"), generation.chosen(layer_scan="scanned", attention="xla"),
              jax.set_mesh(gpu_mesh)):
            return jax.jit(lambda p, x, c, k: jax.value_and_grad(
                lambda w: jnp.sum(model.apply({"params": w}, x, train=True, loop_passes=k) * c))(p)
            ).lower(abs_p, abs_ids, abs_cot, abs_k).compile()

    # (a) With `loop_remat=False` and `layers=(0, 4)` (zero prelude/coda, zero window endpoint offloads),
    # positive host temp bytes under `pol_off` vs zero under `pol_save` directly proves `Q_PROJ` inside the
    # spanned loop is offloaded to host memory.
    an_q_save = compile_all_loop(
        pol_save, rule, steps=2, loop_remat=False, backprop_steps=None).memory_analysis()
    an_q_off = compile_all_loop(
        pol_off, rule, steps=2, loop_remat=False, backprop_steps=None).memory_analysis()
    assert an_q_save is not None and an_q_save.host_temp_size_in_bytes == 0, an_q_save
    assert an_q_off is not None and an_q_off.host_temp_size_in_bytes > 0, an_q_off

    # (b) With `loop_remat=True`, both dedup (`step_gate=False`) and fallback (`step_gate=True`) windows
    # honor host endpoint offloading under public `jax.jit`.
    an_save = compile_all_loop(pol_save, rule).memory_analysis()
    an_off = compile_all_loop(pol_off, rule).memory_analysis()
    assert an_save is not None and an_save.host_temp_size_in_bytes == 0, an_save
    assert an_off is not None and an_off.host_temp_size_in_bytes > 0, an_off
    an_fb = compile_all_loop(pol_off, dataclasses.replace(rule, step_gate=True)).memory_analysis()
    assert an_fb is not None and an_fb.host_temp_size_in_bytes > 0, an_fb


def test_a_later_pass_without_loop_remat_reuses_saved_pullbacks():
    """With `Loop.remat=False` and a saving `RematPolicy`, later residual-read passes retain their sub-block
    pullbacks via `jax.vjp(..., saveable_args=False)` without duplicating `finished`/`fixed` across
    sub-blocks, on par with an independent unrolled (`layer_scan='plain'`) reference on both VJP and JVP
    (check 1, K=2); at K=6, whose float32 errors resolve no paired ratio within 512 seeds (its scalars and
    two gradients), computing the reference's function in float64 (`_assert_one_function`)."""
    from reference_error import as_given, assert_as_exact, dew_path
    from test_loop import VOCAB, tiny
    from test_residual_reads import moved_reads

    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.kernels import generation
    from dew.nn.programs import equations

    rule = ResidualReads(
        block_size=3, read_at=TimeReads(knots=2, anchor_shift=True),
        previous_weight=0.0, adapter_rank=4, memory_lanes=1,
        identity_keys=True, core_read=True,
    )
    pol = REMAT_POLICIES["save_dot_with_context_except_mlp"]
    loop_cfg = Loop(steps=6, layers=(1, 7), step_norm=False, remat=False, backprop_steps=4,
                    sampler="exp", exits=False, rule=rule)
    wide_kw = {"num_layers": 8, "emb_features": 32, "num_heads": 4, "num_kv_heads": 2, "head_dim": 8,
               "mlp_features": 64, "loop": loop_cfg}
    m_saved = tiny(**wide_kw, dtype="float32", remat=pol)
    m_ref = tiny(**wide_kw, dtype="float32", remat=None)
    m_f64 = tiny(**wide_kw, dtype="float64", remat=None)

    init_saved = jax.jit(lambda k, tok: m_ref.init(k, tok, train=True))

    def _draw(seed):
        return _draw_loop_tangent_sample(init_saved, seed, offset=40, vocab=VOCAB, moved_reads=moved_reads)

    def _eval(model, *, scan_mode: str, wide: bool = False, forward_jvp: bool = False):
        w_dt = jnp.float64 if wide else jnp.float32

        def _run(v, tok, cot, tan, k_passes):
            v_in = jax.tree.map(lambda a: a.astype(jnp.float64), v) if wide else v
            t_in = jax.tree.map(lambda a: a.astype(w_dt), tan)
            c_in = cot.astype(w_dt)

            def loss(p):
                with generation.chosen(layer_scan=scan_mode):
                    y = model.apply({**v_in, "params": p}, tok, train=True, loop_passes=k_passes)
                return jnp.sum(y.astype(w_dt) * c_in), y

            (val, y), grads = jax.value_and_grad(loss, has_aux=True)(v_in["params"])
            if forward_jvp:
                _, dy = jax.jvp(lambda p: loss(p)[0], (v_in["params"],), (t_in,))
            else:
                dy = sum((jnp.sum(t.astype(w_dt) * g.astype(w_dt))
                          for t, g in zip(jax.tree.leaves(t_in), jax.tree.leaves(grads), strict=True)),
                         jnp.asarray(0.0, w_dt))
            return (val, dy, y, *jax.tree.leaves(grads))

        return jax.jit(_run)

    run_saved = _eval(m_saved, scan_mode="scanned", forward_jvp=True)
    run_ref = dew_path(_eval(m_ref, scan_mode="plain", forward_jvp=False))
    run_f64 = as_given(_eval(m_f64, scan_mode="plain", wide=True, forward_jvp=False))
    assert_as_exact(run_saved, run_ref, lambda seed: (*_draw(seed), jnp.int32(2)),
                    "saved later-pass pullbacks K=2", seeds=SAVED_PULLBACK_SEEDS, truth_fn=run_f64)
    wide_saved = _eval(m_saved.clone(dtype=jnp.float64), scan_mode="scanned", wide=True, forward_jvp=True)
    draws = [(*_draw(seed), jnp.int32(6)) for seed in range(2)]
    with jax.enable_x64(new_val=True):
        theirs = [_eval(m_f64, scan_mode="plain", wide=True)(*given) for given in draws]
    _assert_one_function(wide_saved, draws, theirs, "saved later-pass pullbacks K=6")

    # Confirm no sub-block scan duplicates the `[blocks, B, S, D]` finished bank across sub-blocks.
    v0, t0, c0, _ = _draw(0)
    with generation.chosen(layer_scan="scanned"):
        vg_jaxpr = jax.make_jaxpr(jax.value_and_grad(
            lambda p: jnp.sum(jnp.asarray(m_saved.apply(
                {**v0, "params": p}, t0, train=True, loop_passes=jnp.int32(6)), jnp.float32) * c0)
        ))(v0["params"]).jaxpr
    quad_shape = (2, 2, t0.shape[0], t0.shape[1], m_saved.emb_features)
    bad = [eqn for eqn in equations(vg_jaxpr) if eqn.primitive is jax.lax.scan_p
           and any(getattr(v.aval, "shape", None) == quad_shape for v in eqn.outvars)]
    assert not bad, bad


def test_a_residual_read_span_its_mesh_stacks_as_no_run_reads_each_sub_block_apart():
    """A training step's residual-read passes over six layers read by sub-blocks of three, scanned, under an
    Explicit mesh on which one layer's leaves lie on none (placed on a device alone): its layers stack as no
    one run there (`decoder_stages.span_stackable`, row 17118), so each pass reads its sub-blocks apart,
    decided before a span's bank is made (row 19275: the bank made, the stack refused, its layers ran a layer
    at a time handed a bank none of them reads), and the step computes the function its unrolled step does
    (`_assert_one_function`, in float64)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec
    from model_support import scanning, with_logit_cotangent
    from test_loop import VOCAB, _logits_and_gradients, drawn, tiny
    from test_residual_reads import moved_reads

    loop = Loop(3, step_norm=False, rule=ResidualReads(3, TimeReads(3)), sampler="spread")
    model = tiny(num_layers=6, loop=loop, dtype="float64")
    mesh = jax.make_mesh((1,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:1])
    with jax.enable_x64(new_val=True):
        variables, ids, cotangent = with_logit_cotangent(drawn(model), VOCAB, 0x19275)(0)
        variables, cotangent = moved_reads(variables, 0), cotangent.astype(np.float64)
        placed = jax.device_put(variables, NamedSharding(mesh, PartitionSpec()))
        apart = jax.device_put(variables["params"]["layers_4"], jax.devices()[0])
        params = {**placed["params"], "layers_4": apart}
        unrolled = _logits_and_gradients(model, train=False)(variables, ids, cotangent)
        with jax.set_mesh(mesh):
            _assert_one_function(scanning(_logits_and_gradients(model)),
                                 [({**placed, "params": params}, ids, cotangent)], [unrolled],
                                 "an off-mesh span's step")


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("axis", ["explicit", "manual"])
def test_a_reverse_rules_zero_for_a_reduced_matrix_is_typed_as_its_cotangent(axis):
    """A reverse rule's zero cotangent (`derivatives.zero_cotangent`, what the loop window's, the host
    switch's and the span walk's rules return for an operand they move nothing of) of a matrix reduced over
    the FSDP axis it was gathered over, on an Explicit mesh (`sharding.gathered_over`, a gathered loop's
    weights) or a `shard_map`'s Manual axis whose values' variance it checks (`lax.pcast` to reduced), is
    typed as its cotangent is: unreduced over that axis, as every gradient reaching the matrix is, where a
    zero of the matrix's own type would be reduced and a zero of its shape invariant."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.derivatives import zero_cotangent
    from dew.nn.sharding import gathered_over

    mesh = jax.make_mesh((2,), ("fsdp",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    typed = {}

    def zeroed(held):
        zero = zero_cotangent(held)
        typed.update(held=jax.typeof(held), zero=jax.typeof(zero))

    def whole(x):
        zeroed(jax.lax.pcast(x, "fsdp", to="reduced"))
        return x

    def reduced(x):
        if axis == "explicit":
            zeroed(gathered_over(x, PartitionSpec("fsdp", None), "fsdp"))
            return x
        return jax.shard_map(whole, in_specs=PartitionSpec(), out_specs=PartitionSpec(),
                             check_vma=True)(jax.reshard(x, PartitionSpec()))

    with jax.set_mesh(mesh):
        rows = jax.device_put(jnp.ones((4, 8)), NamedSharding(mesh, PartitionSpec("fsdp", None)))
        jax.jit(reduced).trace(rows)
    held, zero = typed["held"], typed["zero"]
    assert "fsdp" in held.sharding.spec.reduced | held.mat.reduced, typed
    assert zero == held.to_ct_aval() and "fsdp" in zero.sharding.spec.unreduced | zero.mat.unreduced, typed


SAVED_PULLBACK_SEEDS = 512
"""The saved later-pass pullbacks site's seeds at K=2, sized by `seeds_for` paired (armada, 12-21)."""


def _assert_one_function(dew_fn, draws, theirs, site: str) -> None:
    """Dew's float64 program `dew_fn` the reference's float64 function, leaf by leaf, on each of `draws`,
    `theirs` its reference's outputs there: each leaf within float64's rounding of the computation
    (`reference_error.certifier`), the gate's route where no count of draws resolves a site's float32
    errors (docs/design/testing.md, `tests/recorded_truths.py`'s, the reference's truth computed live)."""
    from reference_error import certifier
    from truth_sketch import truth_sketch

    def named(fn):
        return lambda *given: {str(place): leaf for place, leaf in enumerate(jax.tree.leaves(fn(*given)))}

    for index, (given, held) in enumerate(zip(draws, theirs, strict=True)):
        leaves = {str(place): np.asarray(leaf, np.float64)
                  for place, leaf in enumerate(jax.tree.leaves(held))}
        shapes = {name: np.asarray(leaf.shape) for name, leaf in leaves.items()}
        _, certified = certifier(site, named(dew_fn), shapes,
                                 lambda seed, name, leaves=leaves: truth_sketch(leaves[name], seed))
        certified(index, *given)


@pytest.mark.mesh(devices=2)
def test_an_unrolled_offloaded_pass_scan_matches_device_and_compiles_for_gpu():
    """With `Loop.remat=False` and an offloading `RematPolicy`, `_Passes.scan` unrolls only the outer pass
    scan before AD (`_unrolled_outer_scan`), matching device-saving `nn.scan` across cut windows (`K=2,4,6`,
    MoE sows), non-window `counted_step` with dropout + post-loop RNG draws, `shard_map(check_vma=True)`, and
    off-GPU `sm103` XLA GPU compilation (zero `HostOffloader` errors, no outer `window_passes` while)."""
    import numpy as np
    from reference_error import as_given, assert_as_exact, dew_path
    from test_loop import VOCAB, tiny
    from test_residual_reads import moved_reads

    from dew.nn.backbones.decoder_block import Mixture, RematPolicy
    from dew.nn.kernels import generation
    from dew.nn.moe import ROUTER_COLLECTION
    from dew.nn.residuals import Residual

    rule = ResidualReads(
        block_size=1, read_at=TimeReads(knots=2, anchor_shift=True),
        previous_weight=0.0, adapter_rank=4, memory_lanes=1,
        identity_keys=True, core_read=True,
    )
    pol_save, pol_off = RematPolicy(save=(Residual.Q_PROJ,)), RematPolicy(offload=(Residual.Q_PROJ,))
    mix = Mixture(experts=2, top_k=2)

    # 1. Cut window (`window_passes`, K=2 skipped + K=4 held & full) + MoE router sows vs float64 truth.
    loop_win = Loop(steps=4, layers=(1, 3), step_norm=False, remat=False, backprop_steps=2,
                    sampler="exp", exits=False, rule=rule)
    wide_kw = {"num_layers": 4, "emb_features": 32, "num_heads": 4, "num_kv_heads": 2, "head_dim": 8,
               "mlp_features": 64}
    m_save = tiny(**wide_kw, dtype="float32", mixture=mix, remat=pol_save, loop=loop_win)
    m_off = tiny(**wide_kw, dtype="float32", mixture=mix, remat=pol_off, loop=loop_win)
    m_f64 = tiny(**wide_kw, dtype="float64", mixture=mix, remat=None, loop=loop_win)

    m_init = tiny(**wide_kw, dtype="float32", mixture=mix, remat=None, loop=loop_win)
    init_win = jax.jit(lambda k, tok: nn.unbox(m_init.init(k, tok, train=True)))

    def _draw_win(seed, k_val):
        tok = jnp.asarray(np.random.default_rng(seed + 170).integers(1, VOCAB, (4, 8)), jnp.int32)
        cot = jax.random.normal(jax.random.key(seed + 171), (*tok.shape, VOCAB), jnp.float32) * 0.1
        v = moved_reads(init_win(jax.random.key(seed + 172), tok), seed + 172)
        return v, tok, cot, jnp.int32(k_val)

    def _eval_win(model, *, wide: bool = False):
        w_dt = jnp.float64 if wide else jnp.float32

        def _run(v, tok, cot, k_passes):
            v_in = jax.tree.map(lambda a: a.astype(jnp.float64), v) if wide else v
            c_in = cot.astype(w_dt)

            def loss(p):
                y, st = model.apply({**v_in, "params": p}, tok, train=True,
                                    mutable=[ROUTER_COLLECTION], loop_passes=k_passes)
                aux = sum((jnp.sum(jnp.square(a.astype(w_dt))) for a in jax.tree.leaves(st)
                           if jnp.issubdtype(a.dtype, jnp.floating)), jnp.asarray(0.0, w_dt))
                return jnp.sum(y.astype(w_dt) * c_in) + 0.01 * aux, (y, st)

            with generation.chosen(layer_scan="scanned"):
                (_, (y, st)), grads = jax.value_and_grad(loss, has_aux=True)(v_in["params"])
            sows = [a for a in jax.tree.leaves(st) if jnp.issubdtype(a.dtype, jnp.floating)]
            return (y, *sows, *jax.tree.leaves(grads))

        return as_given(jax.jit(_run)) if wide else jax.jit(_run)

    run_off = _eval_win(m_off)
    run_save = dew_path(_eval_win(m_save))
    run_f64 = _eval_win(m_f64, wide=True)
    for k_val in (2, 4):
        assert_as_exact(run_off, run_save, lambda s, _k=k_val: _draw_win(s, _k),
                        f"unrolled offloaded window K={k_val}", seeds=16, truth_fn=run_f64)

    # 2. Non-window `counted_step` + dropout RNG split & post-loop counter parity.
    loop_drop = Loop(steps=3, layers=(1, 3), step_norm=False, remat=False, backprop_steps=None,
                     sampler="exp", exits=False, rule=rule)
    md_save = tiny(**wide_kw, dtype="float32", attention_dropout_rate=0.2, remat=pol_save, loop=loop_drop)
    md_off = tiny(**wide_kw, dtype="float32", attention_dropout_rate=0.2, remat=pol_off, loop=loop_drop)
    md_f64 = tiny(**wide_kw, dtype="float64", attention_dropout_rate=0.2, remat=None, loop=loop_drop)

    def _call_with_after(decoder_mod, ids, k_passes):
        y = decoder_mod(ids, train=True, loop_passes=k_passes)
        noise = jax.random.normal(decoder_mod.make_rng("dropout"), y.shape, jnp.float32).astype(y.dtype)
        return y + noise * 0.05

    md_init = tiny(**wide_kw, dtype="float32", attention_dropout_rate=0.2, remat=None, loop=loop_drop)
    init_drop = jax.jit(
        lambda pk, dk, tok: nn.unbox(md_init.init({"params": pk, "dropout": dk}, tok, train=True)))

    def _draw_drop(seed):
        tok = jnp.asarray(np.random.default_rng(seed + 190).integers(1, VOCAB, (4, 8)), jnp.int32)
        cot = jax.random.normal(jax.random.key(seed + 191), (*tok.shape, VOCAB), jnp.float32) * 0.1
        v = moved_reads(init_drop(jax.random.key(seed + 192), jax.random.key(seed + 193), tok), seed + 192)
        return v, tok, cot, jnp.int32(seed + 194)

    def _eval_drop(decoder, *, wide: bool = False):
        w_dt = jnp.float64 if wide else jnp.float32

        def _run(v, tok, cot, drop_seed):
            v_in = jax.tree.map(lambda a: a.astype(jnp.float64), v) if wide else v
            c_in = cot.astype(w_dt)

            def loss(p):
                y = decoder.apply({**v_in, "params": p}, tok, jnp.int32(2),
                                  rngs={"dropout": jax.random.key(drop_seed)}, method=_call_with_after)
                return jnp.sum(y.astype(w_dt) * c_in), y

            with generation.chosen(layer_scan="scanned"):
                (_, y), grads = jax.value_and_grad(loss, has_aux=True)(v_in["params"])
            return (y, *jax.tree.leaves(grads))

        return as_given(jax.jit(_run)) if wide else jax.jit(_run)

    assert_as_exact(_eval_drop(md_off), dew_path(_eval_drop(md_save)), _draw_drop,
                    "unrolled offloaded counted_step dropout", seeds=8,
                    truth_fn=_eval_drop(md_f64, wide=True))

    v0, tok0, cot0, _ = _draw_win(0, 3)
    _check_offloaded_manual_and_sm103(m_off, v0, tok0, cot0)


def _check_offloaded_manual_and_sm103(model, variables, tok, cot):
    """Verify `shard_map(check_vma=True)` Manual axes and off-GPU `sm103` XLA `HostOffloader` acceptance
    with no outer `window_passes` while loop while keeping inner `spanned_run` rolled."""
    import numpy as np

    from dew.nn.kernels import generation
    from dew.nn.moe import ROUTER_COLLECTION
    from dew.telemetry.instrumentation import hlo_instructions

    manual_out = _run_manual_moe_step(model, variables, tok, passes=4)
    assert np.isfinite(np.asarray(manual_out)).all(), manual_out

    gpu_devs = generation.compile_only_gpus("sm103", 1)
    gpu_mesh = jax.sharding.Mesh(np.asarray(gpu_devs), ("data",))
    spec_all = jax.sharding.NamedSharding(gpu_mesh, jax.sharding.PartitionSpec())
    abs_p = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=spec_all),
                         variables["params"])

    def _gpu_step(params, ids, c, k_passes):
        def loss(p):
            y, st = model.apply({"params": p}, ids, train=True,
                                mutable=[ROUTER_COLLECTION], loop_passes=k_passes)
            aux = sum((jnp.sum(jnp.square(a)) for a in jax.tree.leaves(st)
                       if jnp.issubdtype(a.dtype, jnp.floating)), jnp.asarray(0.0, jnp.float32))
            return jnp.sum(y * c) + 0.01 * aux

        return jax.value_and_grad(loss)(params)

    with generation.assumed("sm103"), generation.chosen(layer_scan="scanned"), jax.set_mesh(gpu_mesh):
        compiled = jax.jit(_gpu_step).lower(
            abs_p, jax.ShapeDtypeStruct(tok.shape, tok.dtype, sharding=spec_all),
            jax.ShapeDtypeStruct(cot.shape, cot.dtype, sharding=spec_all),
            jax.ShapeDtypeStruct((), jnp.int32, sharding=spec_all)).compile()
    instrs = hlo_instructions(compiled)
    outer_whiles = [name for name, inst in instrs.items()
                    if inst.op == "while" and any("window_passes" in t for t in inst.traced)]
    assert not outer_whiles, outer_whiles
    assert any(inst.op == "while" for inst in instrs.values())
    assert any(inst.op == "custom-call" and inst.target == "AllocateBuffer" for inst in instrs.values())
    analysis = compiled.memory_analysis()
    assert analysis is not None and analysis.host_temp_size_in_bytes > 0, analysis


LOOP_SHAPES = {
    "a block's later reads one bank, its passes gathered": ("sharded", 8, 2, 9, 1),
    "three sub-blocks one scan a pass, its passes sharded": (False, 4, 4, 13, 2),
    "three sub-blocks one scan a pass, its passes gathered": ("sharded", 4, 4, 13, 2)}
"""A residual-read loop's shapes (`test_a_looped_steps_reads_sum_their_tables_gradients_once_a_step`): how its
passes read their block, its block size, its passes, the end of its looped layers (from the second) and the
passes it differentiates."""


@pytest.mark.parametrize("shape", list(LOOP_SHAPES))
def test_a_looped_steps_reads_sum_their_tables_gradients_once_a_step(shape):
    """A residual-read loop's training step compiled for two compile-only B300s whose fsdp axis splits its
    batch and every weight, its passes reading their block sharded or gathered (`LOOP_SHAPES`): its eight
    looped layers' later reads one bank's scan (a block of eight), or each pass's three sub-blocks one scan
    over two passes it differentiates, whose reads a B300 takes in XLA's arithmetic
    (`attention_residuals.scalar_time_prefers_xla`): no all-reduce runs more than once a step. Each read's
    tables are held as one copy a device (`sharding.Replicas`), so each read, a row walk's map or XLA's
    arithmetic on each shard's rows, leaves its device's partial gradient in its copy and the
    copies' broadcast sums them once, where a map's transpose or XLA's partitioner summed the tables whole
    over the devices at every read, once a layer a pass (row 19614)."""
    import optax
    from test_compile_ahead import gpus
    from token_support import token_rows

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels import generation
    from dew.objectives.lm import LMObjective
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
    from dew.training.ahead import compile_ahead

    gathered, block, steps, end, backprop = LOOP_SHAPES[shape]
    rule = ResidualReads(block_size=block, read_at=TimeReads(knots=2, anchor_shift=True), previous_weight=0.0,
                         adapter_rank=4, memory_lanes=1, identity_keys=True, core_read=True)
    loop = Loop(steps=steps, layers=(1, end), backprop_steps=backprop, remat=False, gathered=gathered,
                step_norm=False, rule=rule)
    model = CausalTransformer(vocab_size=256, num_layers=end + 1, emb_features=128, num_heads=2,
                              num_kv_heads=1, head_dim=64, mlp_features=256, max_seq_len=64, dtype="bfloat16",
                              loop=loop)
    # Every weight split over the fsdp axis, however small (`Layout.min_shard`): a weight the layout keeps
    # whole is read whole by its projection's map, whose sum is its own.
    trainer = Trainer(LMObjective(model, 64), optax.adam(1e-3), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=2).build(gpus("sm103", 2)), checkpoints=None, tracker=None,
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
    with generation.chosen(layer_scan="scanned"):
        ahead = compile_ahead(trainer, token_rows(256, 4, 65))
    program = trainer.executable if trainer.executable is not None else ahead.executable
    reduced = [(name, op) for name, op in hlo_instructions(program).items()
               if collective(op.op) == "all-reduce" and not op.op.endswith("-done")
               and not (op.groups and all(len(group) == 1 for group in op.groups))]
    assert reduced, "a split batch's gradients are summed over its devices"
    looped = [(name, op.runs, max((traced.op_name for traced in op.traced), key=len, default="")[-160:])
              for name, op in reduced if op.runs > 1]
    assert not looped, looped
