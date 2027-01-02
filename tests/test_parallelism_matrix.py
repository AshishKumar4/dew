"""Layout parity on the meshes that exercise distinct reductions, and a real cache replay."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from process_support import REPO_ROOT, relayed, worker_env
from tool_support import load


# Group placements by model so they share the one-device reference and every float64 draw.
# JEPA pools two draws because its shift-invariant key bias has a near-zero gradient.
@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize(("model", "layouts", "seeds", "window"), [
    ("dense_dpo", ("fsdp4",), 64, 1),
    ("jepa", ("data4_explicit",), 128, 2),
    # A dense loop's block read gathered over the axes its tokens split too: fsdp beside a sequence split.
    ("looped_gathered", ("fsdp4", "fsdp2_explicit", "fsdp2_sequence2"), 64, 1),
    ("mla_dpo", ("sequence4",), 16, 1),
])
def test_each_layout_of_a_model_matches_one_device_or_is_refused(model, layouts, seeds, window, tmp_path):
    """Check loss, gradients, initialization and FLOP balance against one device."""
    compare(model, layouts, seeds, window, tmp_path)
    if model == "looped_gathered":
        accumulated_layouts()


def compare(model, layouts, seeds, window, directory):
    tool = load("layout_parity")
    draws = tool.References(directory if len(layouts) > 1 else None, prepare=True, reserve=4 << 30)
    with jax.enable_x64(new_val=True):
        rows = tool.run([model], layouts, dtype="float32", seeds=seeds, windows=window, mixture={},
                        objective={}, references=draws, speak=lambda line: None, keep=lambda rows: None)
    assert [row["status"] for row in rows] == ["works"] * len(layouts), rows


def accumulated_layouts():
    """Only active token axes hold partial sums, including packed pairs with two final targets."""
    import optax
    from test_dpo import PAIR
    from test_loop import VOCAB, tiny
    from token_support import repeated_token_batch

    from dew.data.preferences import windows
    from dew.distributed.batches import shard_batch
    from dew.mesh import bound_rules
    from dew.nn.backbones import loop_gathering
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.protocols import GATHERED_COPY
    from dew.nn.sharding import placing
    from dew.objectives.lm import LMObjective
    from dew.objectives.rl import DPOObjective
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.narrow import handed_in

    model = tiny(num_layers=3, loop=Loop(2, layers=(0, 2), gathered=True))

    def run(objective, rows, sequence, axes, *, data: int = 1, tensor: int = 1,
            explicit: tuple[str, ...] = ()):
        devices = max(4, data * 2 * tensor * sequence)
        mesh = MeshSpec(fsdp=2, tensor=tensor, sequence=sequence, explicit=explicit).build(
            jax.devices()[:devices])
        layout = Layout(min_shard=1, data_axes=axes)
        trainer = Trainer(objective, optax.sgd(.01), key=0, accumulation=2, split=1,
                          mesh=mesh, layout=layout)
        state = trainer.place()[0]
        with bound_rules(layout.axis_rules):
            batch = shard_batch(mesh, rows)
        step = trainer.compile(state, batch)
        pending = step(state, batch)[0]
        handed = handed_in(jax.tree.map(lambda a: a.sharding, pending.compute)) if pending.compute else None
        assert int(pending.updates) == 0 and int(step(pending, batch)[0].updates) == 1
        return handed, pending.compute

    # Only active token axes hold partial sums (bypassed `data` is excluded; stacked on `fsdp` alone).
    lm_rows = next(repeated_token_batch(VOCAB, 8, 16))
    handed_lm, _ = run(LMObjective(model, 15), lm_rows, 1, ("fsdp",))
    assert handed_lm is not None and handed_lm.axes == ("fsdp",), handed_lm
    handed_dpo, _ = run(DPOObjective(model, 16), windows([PAIR] * 4, 17, inputs=32), 2, ())
    assert handed_dpo is not None and set(handed_dpo.axes) == {"fsdp", "sequence"}, handed_dpo

    # Row 17651: FSDP x TP retains tensor shards inside handed copies for accumulation windows and queries.
    for data, explicit, axes, expected in (
        (1, (), ("fsdp",), ("fsdp",)),
        (2, ("data",), (), ("data", "fsdp")),
    ):
        handed_tp, compute_tp = run(LMObjective(model, 15), lm_rows, 1, axes,
                                    data=data, tensor=2, explicit=explicit)
        assert handed_tp is not None and set(handed_tp.axes) == set(expected), (explicit, handed_tp)
        tp_leaves = jax.tree.leaves((compute_tp or {}).get(GATHERED_COPY, {}))
        assert any("tensor" in str(leaf.sharding.spec) for leaf in tp_leaves), (explicit, tp_leaves)
    tp_mesh = MeshSpec(fsdp=2, tensor=2).build(jax.devices()[:4])
    tp_layout = Layout(min_shard=1, data_axes=("fsdp",))
    tp_vars = jax.device_put(model.init(jax.random.key(0), lm_rows["text"][:, :-1]),
                             tp_layout.shardings(tp_mesh, jax.eval_shape(
                                 model.init, jax.random.key(0), lm_rows["text"][:, :-1])))
    with jax.set_mesh(tp_mesh), bound_rules(tp_layout.axis_rules), placing(tp_layout):
        queried = jax.jit(
            lambda v: loop_gathering.query_weights(model, v, (8, 15)))(tp_vars)
    assert GATHERED_COPY in queried, queried.keys()
    q_leaves = jax.tree.leaves(queried[GATHERED_COPY])
    assert any(leaf.sharding is not None and "tensor" in str(leaf.sharding.spec) for leaf in q_leaves), (
        q_leaves)
    _check_tp_and_mixed_dim_handed_copies()
    _check_retained_exchange_meshes()


def _check_tp_and_mixed_dim_handed_copies() -> None:
    """Row 17651: `handed_over` retains tensor-parallel shards on Auto and mixed meshes via canonical leaf
    placement, and mixed `(fsdp, tensor)` dimensions (such as `q_proj` / `gate_proj` heads) move once at
    handoff and invert cleanly at `with_partials` / `folded_partials` without silently excluding them."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.nn.backbones.loop_gathering import handed_copy
    from dew.nn.sharding import explicit_over, gathered_over, handed_over
    from dew.training import MeshSpec
    from dew.training.narrow import HandedCopies
    from dew.training.transaction import folded_partials, with_partials

    weight = np.arange(64, dtype=np.float32).reshape(8, 8)
    own_grad = np.arange(1, 65, dtype=np.float32).reshape(8, 8)
    columns = np.arange(32, dtype=np.float32).reshape(4, 8)
    for explicit in ((), ("fsdp",), ("fsdp", "tensor")):
        mesh = MeshSpec(fsdp=2, tensor=2, explicit=explicit).build(jax.devices()[:4])
        for spec in (P("fsdp", "tensor"), P(("fsdp", "tensor"), None), P(("tensor", "fsdp"), None)):
            with jax.set_mesh(mesh):
                held = jax.device_put(weight, NamedSharding(mesh, spec))
                own = jax.device_put(own_grad, NamedSharding(mesh, spec))
                rows = jax.device_put(columns, NamedSharding(mesh, P("fsdp", None)))
                copy = jax.jit(lambda w, m=mesh, s=spec: handed_copy(w, {"fsdp"}, m, spec=s))(held)
                expected_tp = (P(("fsdp",), None, "tensor") if spec == P("fsdp", "tensor")
                               else P(("fsdp",), "tensor", None))
                assert copy.shape == (2, 8, 8)
                assert copy.sharding.is_equivalent_to(NamedSharding(mesh, expected_tp), copy.ndim), (
                    explicit, spec, copy.sharding.spec)

                seen_inside: list[P] = []

                def read_inside(r, c=copy, s=spec, seen=seen_inside):
                    w = handed_over(c, {"fsdp"}, spec=s)
                    seen.append(jax.typeof(w).sharding.spec)
                    return r @ w.T

                out = jax.jit(lambda r, fn=read_inside: explicit_over(fn, r))(rows)
                np.testing.assert_array_equal(np.asarray(out), columns @ weight.T)
                assert any("tensor" in str(p) for p in seen_inside), (explicit, spec, seen_inside)

                shares = jax.jit(jax.grad(
                    lambda c, r, s=spec: jnp.sum(explicit_over(
                        lambda x: x @ handed_over(c, {"fsdp"}, spec=s).T, r))))(copy, rows)
                handed = HandedCopies((("w",),), ("fsdp",), mesh)
                laid = {"w": NamedSharding(mesh, spec)}
                total = jax.jit(lambda o, sh, h=handed, ld=laid: folded_partials(
                    with_partials({"w": o}, {"w": sh}, h, ld), h, ld))(own, shares)["w"]
                np.testing.assert_array_equal(np.asarray(total), own_grad + np.asarray(shares).sum(0))
                # Sibling unhanded `gathered_over` also aligns mixed `(fsdp, tensor)` dims and preserves TP.
                g_out, g_grad = jax.jit(jax.value_and_grad(
                    lambda w, r, s=spec: jnp.sum(explicit_over(
                        lambda x: x @ gathered_over(w, s, {"fsdp"}, reduced=True).T, r))))(held, rows)
                np.testing.assert_array_equal(np.asarray(g_out), np.sum(columns @ weight.T))
                np.testing.assert_array_equal(np.asarray(g_grad), np.broadcast_to(columns.sum(0), (8, 8)))

    # Native `sm103` HLO witness for unhanded `gathered_over(..., dtype=bf16)` on mixed `(fsdp, tensor)`:
    # confirms BF16 all-gather + FP32 reduce-scatter (zero FP32 full-matrix gather, zero full all-reduce).
    from dew.nn.kernels import generation
    from dew.telemetry.instrumentation import hlo_instructions

    sm103_mesh = MeshSpec(fsdp=2, tensor=2, explicit=("fsdp", "tensor")).build(
        generation.compile_only_gpus("sm103", 4))
    abs_w = jax.ShapeDtypeStruct((16, 16), jnp.float32,
                                 sharding=NamedSharding(sm103_mesh, P(("fsdp", "tensor"), None)))
    abs_r = jax.ShapeDtypeStruct((4, 16), jnp.bfloat16,
                                 sharding=NamedSharding(sm103_mesh, P("fsdp", None)))
    with generation.assumed("sm103"), jax.set_mesh(sm103_mesh):
        comp_g = jax.jit(jax.value_and_grad(
            lambda w, r: jnp.sum(explicit_over(
                lambda x: (x @ gathered_over(w, P(("fsdp", "tensor"), None), {"fsdp"},
                                             reduced=True, dtype=jnp.bfloat16).T).astype(jnp.float32),
                r)))).lower(abs_w, abs_r).compile()
    g_insts = list(hlo_instructions(comp_g).values())
    assert any(i.op == "all-gather" and i.element == "bf16" for i in g_insts), g_insts
    assert any(i.op == "reduce-scatter" and i.element == "f32" for i in g_insts), g_insts
    assert not any(i.op == "all-gather" and i.element == "f32" and tuple(i.dims) == (16, 16)
                   for i in g_insts), g_insts


def _check_retained_exchange_meshes() -> None:
    """Verify default sequence+fsdp keeps fsdp in place (sequence-only gather/RS in both CPU and native sm103
    HLO), data+fsdp split=2 skips GATHERED_COPY with zero planned gather bytes, and handed_copies honors
    ExpertBox(dispatch='global') outside an existing dispatch table."""
    import optax
    from flax import linen as nn
    from jax.core import ShapedArray
    from sharded import between_devices
    from test_loop import VOCAB, tiny
    from token_support import repeated_token_batch

    from dew.distributed.batches import shard_batch
    from dew.mesh import DEFAULT_RULES, spec_partitions
    from dew.nn.backbones import loop_gathering
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.kernels import generation
    from dew.nn.programs import equations
    from dew.nn.protocols import GATHERED_COPY
    from dew.nn.sharding import placing
    from dew.objectives.lm import LMObjective
    from dew.telemetry.trace import collective
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.ahead import compile_ahead
    from dew.training.stages import gathering_planned

    layout, experts = Layout(min_shard=1), 16
    whole, half = {(experts, 32, 64), (experts, 64, 32)}, {(8, 32, 64), (8, 64, 32)}

    def moe_model(*, dispatch: str = "auto", gathered: bool = True):
        return tiny(num_layers=3, loop=Loop(2, layers=(1, 3), gathered=gathered), dtype="bfloat16",
                    mixture=Mixture(experts=experts, top_k=experts, layers=(1,), dispatch=dispatch),
                    kv_shared_layers=(1,))

    auto_model, planned_model = moe_model(), moe_model(gathered=False)
    # 17 tokens -> 16 input positions, divisible by sequence=2.
    batch16 = next(repeated_token_batch(VOCAB, 8, 17))

    # 1. sequence=2 + fsdp=2: state_spec folds (fsdp, sequence) onto exp; only sequence moves (8, not 16).
    seq_mesh = MeshSpec(fsdp=2, sequence=2).build(jax.devices()[:4])
    seq_run = Trainer(LMObjective(auto_model, 16), optax.adam(1e-3), key=0, mesh=seq_mesh, checkpoints=None,
                      tracker=None, layout=layout)
    seq_state, seq_batch = seq_run.place()[0], shard_batch(seq_mesh, batch16)
    exp_specs = [spec_partitions(leaf.sharding.spec, leaf.ndim)[0]
                 for p, leaf in jax.tree_util.tree_leaves_with_path(seq_state.variables["params"])
                 if "experts" in str(p)]
    assert exp_specs and all(s == ("fsdp", "sequence") for s in exp_specs), exp_specs
    seq_plan = gathering_planned(LMObjective(planned_model, 16), seq_state.variables, seq_mesh, layout=layout)
    seq_exp = [r for r in (seq_plan.leaves if seq_plan else ()) if "experts" in r.path]
    assert len(seq_exp) == 3 and all(r.shape[0] == 8 for r in seq_exp), seq_exp
    seq_step = seq_run.compile(seq_state, seq_batch)
    assert seq_run._compiled is not None and seq_run._compiled.planned.candidate.traced is not None
    seq_traced = [(eq.primitive.name, tuple(out.shape), read.dtype)
                  for eq in equations(seq_run._compiled.planned.candidate.traced)
                  if eq.primitive.name in ("all_gather", "reduce_scatter")
                  and isinstance(out := eq.outvars[0].aval, ShapedArray)
                  and isinstance(read := eq.invars[0].aval, ShapedArray) and len(out.shape) == 3]
    assert not [m for m in seq_traced if m[1] in whole], seq_traced
    assert (sum(n == "all_gather" and s in half and dt == jnp.bfloat16 for n, s, dt in seq_traced),
            sum(n == "reduce_scatter" and s[0] == 4 and dt == jnp.float32 for n, s, dt in seq_traced)
            ) == (3, 3), seq_traced
    _, seq_loss, *_ = seq_step(seq_state, seq_batch)
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(seq_loss)), seq_loss

    # Native sm103 compiled HLO for sequence=2 + fsdp=2: sequence-only bf16 all-gather (8) and f32 RS (4).
    sm_mesh = MeshSpec(fsdp=2, sequence=2).build(generation.compile_only_gpus("sm103", 4, 2**36))
    sm_run = Trainer(LMObjective(auto_model, 16), optax.adam(1e-3), key=0, mesh=sm_mesh, checkpoints=None,
                     tracker=None, layout=layout)
    compile_ahead(sm_run, batch16)
    assert sm_run.executable is not None
    sm_hlo = [(kind, shape, el, op.runs) for op in between_devices(sm_run.executable)
              if (kind := collective(op.op)) and not op.op.endswith("-start")
              for shape, el in zip(op.shapes, op.arrays, strict=True) if len(shape) == 3]
    assert not [m for m in sm_hlo if m[1] in whole], sm_hlo
    assert (sum(r for k, s, el, r in sm_hlo if k == "all-gather" and s in half and el == "bf16"),
            sum(r for k, s, el, r in sm_hlo if k == "reduce-scatter" and s[0] == 4 and el == "f32")
            ) == (3, 3), sm_hlo

    # 2. data=2 + fsdp=4 split=2: expert banks hand over ('data',) alone keeping fsdp in place; 0 full AG.
    df_mesh = MeshSpec(fsdp=4).build(jax.devices()[:8])
    assert df_mesh.shape["data"] == 2 and df_mesh.shape["fsdp"] == 4, df_mesh.shape
    df_run = Trainer(LMObjective(auto_model, 16), optax.adam(1e-3), split=2, key=0, mesh=df_mesh,
                     checkpoints=None, tracker=None, layout=layout)
    df_state = df_run.place()[0]
    df_batch = shard_batch(df_mesh, next(repeated_token_batch(VOCAB, 16, 17)))
    df_plan = gathering_planned(LMObjective(planned_model, 16), df_state.variables, df_mesh, layout=layout)
    df_exp = [r for r in (df_plan.leaves if df_plan else ()) if "experts" in r.path]
    assert len(df_exp) == 3 and all(r.extra == 0 for r in df_exp), df_exp
    df_step = df_run.compile(df_state, df_batch)
    assert df_run._compiled is not None and df_run._compiled.planned.candidate.traced is not None
    handed = (df_run._compiled.planned.candidate.prepared.compute or {}).get(GATHERED_COPY, {})
    exp_handed = [leaf for p, leaf in jax.tree_util.tree_leaves_with_path(handed) if "experts" in str(p)]
    assert len(exp_handed) == 3 and all(leaf.shape[0] == 2 for leaf in exp_handed), exp_handed
    df_moved = [eq for eq in equations(df_run._compiled.planned.candidate.traced)
                if eq.primitive.name in ("all_gather", "reduce_scatter")
                and isinstance(out := eq.outvars[0].aval, ShapedArray) and tuple(out.shape) in whole]
    assert not df_moved, df_moved
    _, df_loss, *_ = df_step(df_state, df_batch)
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(df_loss)), df_loss

    # 3. handed_copies outside an existing dispatch table honors ExpertBox(dispatch='global') vs 'auto'.
    fsdp2 = MeshSpec(fsdp=2).build(jax.devices()[:2])
    for dispatch, expected_banks in (("global", 3), ("auto", 0)):
        m = moe_model(dispatch=dispatch)
        raw_vars = jax.eval_shape(m.init, jax.random.key(0), jnp.zeros((2, 8), jnp.int32))
        with jax.set_mesh(fsdp2), nn.logical_axis_rules(DEFAULT_RULES), placing(layout):
            hc = jax.eval_shape(
                lambda held, fn=m.summed_reads: loop_gathering.handed_copies(
                    held, ("fsdp",), jax.sharding.get_abstract_mesh(), fn, scope=("params",)),
                raw_vars["params"])
        got = sum("experts" in str(p) for p, _ in jax.tree_util.tree_leaves_with_path(hc))
        assert got == expected_banks, (dispatch, got)


def test_a_layouts_step_read_back_from_the_compilation_cache_runs_as_compiled(tmp_path):
    """Load in a new process. Losing collective ordering in the cached thunk deadlocked this layout."""
    cache = tmp_path / "cache"
    suites = ("PYTEST_ADDOPTS", "DEW_TEST_NO_CACHE", "DEW_XLA_CACHE_URL", "DEW_XLA_CACHE_TOKEN")
    environment = {name: value for name, value in worker_env(8).items() if name not in suites}
    environment.update(JAX_COMPILATION_CACHE_DIR=str(cache), JAX_ENABLE_COMPILATION_CACHE="true",
                       XDG_CACHE_HOME=str(tmp_path), PYTHONPATH=f"{REPO_ROOT / 'src'}:{REPO_ROOT / 'tests'}")
    written = []
    for run in ("compiled", "read back"):
        # Owned by the suite: a child that hangs is aborted for its stacks, its output's tail failing it.
        ran = relayed([sys.executable, "-c", "from test_parallelism_matrix import compare; "
                       "compare('mamba1_packed', ('fsdp2_explicit',), 8, 1, None)"], environment, timeout=600)
        assert ran.returncode == 0, (run, ran.output[-4000:])
        written.append(sorted(path.name for path in cache.rglob("*-cache")))
    assert written[0] and written[1] == written[0], written


def _assert_no_mxfp8_expert_gathers(obj, mesh, batch_raw, layout):
    """Compile and step `obj` on `mesh`, asserting 0 all-gathers on 16-expert 3D banks and finite loss."""
    import optax
    from jax.core import ShapedArray

    from dew.distributed.batches import shard_batch
    from dew.nn.programs import equations
    from dew.training import Trainer

    run = Trainer(obj, optax.adam(1e-3), key=0, mesh=mesh, checkpoints=None, tracker=None, layout=layout)
    state, batch = run.place()[0], shard_batch(mesh, batch_raw)
    step = run.compile(state, batch)
    assert run._compiled is not None and run._compiled.planned.candidate.traced is not None
    gathers = [eq for eq in equations(run._compiled.planned.candidate.traced)
               if eq.primitive.name == "all_gather"
               and isinstance(out := eq.outvars[0].aval, ShapedArray)
               and len(out.shape) == 3 and out.shape[0] == 16]
    assert not gathers, gathers
    _, loss, *_ = step(state, batch)
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(loss)), loss
    return state


def _check_packed_and_engram_gathered(layout) -> None:
    """Rows 21759, 21760, 21765: packed MXFP8 expert banks keep exchange splits, coded Engram tables stay
    in place, and gathered Bf16Window quantization planes are priced with zero gradient."""
    import optax
    from flax import linen as nn
    from jax.core import ShapedArray
    from test_host_placement import looked_up_model
    from test_loop import VOCAB, tiny
    from token_support import repeated_token_batch

    from dew import quantization
    from dew.distributed.batches import shard_batch
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.programs import equations
    from dew.objectives.lm import LMObjective
    from dew.training import MeshSpec, Trainer
    from dew.training.stages import gathering_planned

    fsdp2 = MeshSpec(fsdp=2).build(jax.devices()[:2])
    batch = next(repeated_token_batch(VOCAB, 4, 17))

    # 21759: packed MXFP8 expert banks + dispatch='exchange' in gathered loop on fsdp=2.
    mx_model = tiny(num_layers=3, loop=Loop(2, layers=(1, 3), gathered=True), dtype="bfloat16",
                    mixture=Mixture(experts=16, top_k=4, layers=(1,), dispatch="exchange"))
    mx_raw = nn.unbox(jax.jit(mx_model.init)(jax.random.key(0), batch["text"][:, :-1]))
    mx_vars = quantization.mxfp8_experts(mx_raw)
    _assert_no_mxfp8_expert_gathers(LMObjective(mx_model, 16, variables=mx_vars), fsdp2, batch, layout)

    # 21760 / 21807: coded Engram lookup table planes stay sharded in place on fsdp=2 (0 planned extra,
    # 0 compiled all-gathers on shape 168, and no traced reshard assembling a 168-row plane replicated).
    from sharded import between_devices

    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.telemetry.trace import collective

    eg_loop = Loop(2, layers=(1, 3), gathered=True, step_norm=False, rule=ResidualReads(1, TimeReads(3)))
    eg_model, eg_raw, _, eg_tables = looked_up_model("engram", loop=eg_loop)
    eg_site = "/".join(eg_tables[0][:-1])
    eg_vars = quantization.frozen_storage(eg_model, eg_raw, jnp.ones((1, 8), jnp.int32), tables=(eg_site,))
    eg_obj = LMObjective(eg_model, 8, variables=eg_vars)
    eg_run = Trainer(eg_obj, optax.adam(1e-3), key=0, mesh=fsdp2, checkpoints=None, tracker=None,
                     layout=layout)
    eg_state = eg_run.place()[0]
    eg_batch = shard_batch(fsdp2, next(repeated_token_batch(eg_model.vocab_size, 2, 9)))
    eg_planned_loop = Loop(2, layers=(1, 3), gathered=False, step_norm=False,
                           rule=ResidualReads(1, TimeReads(3)))
    eg_planned_obj = LMObjective(eg_model.clone(loop=eg_planned_loop), 8, variables=eg_vars)
    eg_plan = gathering_planned(eg_planned_obj, eg_state.variables, fsdp2, layout=layout)
    assert eg_plan is not None and not any("engram" in r.path and "embedding" in r.path
                                           for r in eg_plan.leaves), eg_plan
    eg_run.compile(eg_state, eg_batch)
    assert eg_run._compiled is not None and eg_run._compiled.planned.candidate.traced is not None
    eg_compiled_gathers = [op for op in between_devices(eg_run.executable)
                           if collective(op.op) == "all-gather" and not op.op.endswith("-start")
                           and any(s and s[0] == 168 for s in op.shapes)]
    assert not eg_compiled_gathers, eg_compiled_gathers
    eg_plane_reshards = [
        out for eq in equations(eg_run._compiled.planned.candidate.traced)
        if eq.primitive.name == "reshard"
        and isinstance(out := eq.outvars[0].aval, ShapedArray) and out.shape and out.shape[0] == 168
        and isinstance(out.sharding, jax.sharding.NamedSharding)
    ]
    assert len({aval.shape for aval in eg_plane_reshards}) >= 2, eg_plane_reshards
    assert all(aval.sharding.spec and aval.sharding.spec[0] == "fsdp" for aval in eg_plane_reshards), (
        eg_plane_reshards)

    # 21765: gathered Bf16Window quantization planes are priced by gathering_planned with summed=False.
    win_model = tiny(num_layers=3, emb_features=128, mlp_features=256,
                     loop=Loop(2, layers=(1, 3), gathered=False))
    win_raw = nn.unbox(jax.jit(win_model.init)(jax.random.key(0), batch["text"][:, :-1]))
    win_params = jax.tree_util.tree_map_with_path(
        lambda p, leaf: jnp.asarray(leaf, jnp.bfloat16) if "mlp" in str(p) and leaf.ndim == 2 else leaf,
        win_raw["params"])
    win_sites = sorted({jax.tree_util.keystr(p[:-1], simple=True, separator="/")
                        for p, leaf in jax.tree_util.tree_leaves_with_path(win_params)
                        if "mlp" in str(p) and leaf.ndim == 2})
    win_vars = quantization.frozen_storage(win_model, {**win_raw, "params": win_params},
                                           batch["text"][:, :-1], windows=win_sites)
    win_plan = gathering_planned(LMObjective(win_model, 16, variables=win_vars), win_vars, fsdp2,
                                 layout=layout)
    win_leaves = [r for r in (win_plan.leaves if win_plan else ()) if "mlp" in r.path]
    assert win_leaves and all(r.extra > 0 and not r.summed for r in win_leaves), win_leaves


def _assert_handed_accum(run, state, batch, *, dense_lead: int | None = None,
                         commit_op: str = "reduce-scatter") -> None:
    """Compile and step a split-accumulated exchange run, asserting handed expert copies avoid microbatch
    gathers/reductions (0 in step, 3 `commit_op` at commit) and optionally checking dense handed leads."""
    from sharded import between_devices

    from dew.nn.protocols import GATHERED_COPY
    from dew.telemetry.trace import collective

    def expert_ops(executable, kind: str, lead: int = 4) -> int:
        return sum(op.runs for op in between_devices(executable)
                   if collective(op.op) == kind and not op.op.endswith("-start")
                   for s in op.shapes if len(s) == 3 and s[0] == lead)

    step = run.compile(state, batch)
    assert run._compiled is not None and run._compiled.planned.commit is not None
    handed = (run._compiled.planned.candidate.prepared.compute or {}).get(GATHERED_COPY, {})
    exp = [leaf for p, leaf in jax.tree_util.tree_leaves_with_path(handed) if "experts" in str(p)]
    assert len(exp) == 3 and all(leaf.shape[0] == 2 for leaf in exp), exp
    if dense_lead is not None:
        dense = [leaf for p, leaf in jax.tree_util.tree_leaves_with_path(handed) if "experts" not in str(p)]
        assert dense and all(leaf.shape[0] == dense_lead for leaf in dense), dense
    step_ops = expert_ops(run.executable, commit_op) + expert_ops(run.executable, "all-gather", lead=8)
    commit_ops = expert_ops(run._compiled.planned.commit.executable, commit_op)
    assert step_ops == 0 and commit_ops == 3, (step_ops, commit_ops)
    _, loss, *_ = step(state, batch)
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(loss)), loss


def _check_seq_odd_decision_handed_and_memory(layout) -> None:
    """Rows 21761, 21762, 21763, 21764: indivisible seq_len=15 releases storage-only sequence, DecisionModel
    honors stored_at('backbone'), sequence+fsdp split=4 hands sequence-only copies reducing once at commit,
    and gathered_layer_bytes sizes partial expert gathers at 8 experts instead of 16."""
    import itertools

    import optax
    from decision_support import brief_joint_row, decision_rows, fitted
    from jax.core import ShapedArray
    from test_decision_consistency import NEGATED
    from test_decision_objective import EXAMPLES, SPECIALS, TOKENIZER
    from test_loop import VOCAB, tiny
    from token_support import repeated_token_batch

    from dew.data.dataset import DataPartition
    from dew.decision import DecisionObjective, JointSchemaHead
    from dew.distributed.batches import shard_batch
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.programs import equations
    from dew.objectives.lm import LMObjective
    from dew.training import MeshSpec, Trainer
    from dew.training.memory import gathered_layer_bytes
    from dew.training.stages import gathering_planned

    def moe_model(*, dispatch: str = "exchange", gathered: bool = True, max_seq_len: int = 32):
        return tiny(num_layers=3, max_seq_len=max_seq_len,
                    loop=Loop(2, layers=(1, 3), gathered=gathered), dtype="bfloat16",
                    mixture=Mixture(experts=16, top_k=16, layers=(1,), dispatch=dispatch),
                    kv_shared_layers=(1,))

    seq_mesh = MeshSpec(fsdp=2, sequence=2).build(jax.devices()[:4])
    whole = {(16, 32, 64), (16, 64, 32)}

    # 21761: indivisible odd seq_len=15 on fsdp=2, sequence=2 with explicit dispatch='exchange'.
    odd_batch = next(repeated_token_batch(VOCAB, 8, 16))
    odd_model = moe_model(dispatch="exchange")
    odd_run = Trainer(LMObjective(odd_model, 15), optax.adam(1e-3), key=0, mesh=seq_mesh, checkpoints=None,
                      tracker=None, layout=layout)
    odd_state, odd_sharded = odd_run.place()[0], shard_batch(seq_mesh, odd_batch)
    odd_step = odd_run.compile(odd_state, odd_sharded)
    assert odd_run._compiled is not None and odd_run._compiled.planned.candidate.traced is not None
    odd_full = [eq for eq in equations(odd_run._compiled.planned.candidate.traced)
                if eq.primitive.name in ("all_gather", "reduce_scatter")
                and isinstance(out := eq.outvars[0].aval, ShapedArray) and tuple(out.shape) in whole]
    assert not odd_full, odd_full
    _, odd_loss, *_ = odd_step(odd_state, odd_sharded)
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(odd_loss)), odd_loss

    # 21764: gathered_layer_bytes charges 8 experts (not 16) on fsdp=2, sequence=2.
    auto_obj = LMObjective(moe_model(dispatch="auto"), 16)
    glob_obj = LMObjective(moe_model(dispatch="global"), 16)
    auto_bytes = gathered_layer_bytes(auto_obj, odd_state.variables)
    glob_state = Trainer(glob_obj, optax.adam(1e-3), key=0, mesh=seq_mesh, checkpoints=None, tracker=None,
                         layout=layout).place()[0]
    glob_bytes = gathered_layer_bytes(glob_obj, glob_state.variables)
    assert auto_bytes is not None and glob_bytes is not None
    assert glob_bytes - auto_bytes == 3 * 8 * 32 * 64 * 4, (auto_bytes, glob_bytes)

    # 21763: fsdp=2, sequence=2, split=4 hands sequence-only copies; reduce-scatter runs once at commit.
    acc_run = Trainer(LMObjective(moe_model(dispatch="auto"), 16), optax.adam(1e-3), split=4, key=0,
                      mesh=seq_mesh, checkpoints=None, tracker=None, layout=layout)
    acc_state = acc_run.place()[0]
    acc_batch = shard_batch(seq_mesh, next(repeated_token_batch(VOCAB, 16, 17)))
    _assert_handed_accum(acc_run, acc_state, acc_batch)

    # 21762: DecisionObjective applies backbone under stored_at('backbone') with 0 expert bank gathers.
    from test_decision_objective import tiny_backbone

    dec_layout = fitted(brief_joint_row(), TOKENIZER, SPECIALS, [NEGATED, *EXAMPLES])
    dec_base = tiny_backbone().clone(
        num_layers=3, max_seq_len=dec_layout.max_len, dtype="bfloat16",
        mixture=Mixture(experts=16, top_k=16, layers=(1,), dispatch="exchange"))
    backbone = dec_base.clone(loop=Loop(2, layers=(1, 3), gathered=True))
    head = JointSchemaHead(32, width=32, routing_layers=1, layers=1, heads=2, feedforward=32)
    dec_obj = DecisionObjective(backbone, tokenizer=TOKENIZER, specials=SPECIALS, layout=dec_layout,
                                head=head)
    [dec_raw] = list(itertools.islice(
        decision_rows([NEGATED] * 4, 2, objective=dec_obj.data()).train(DataPartition()), 1))
    fsdp2 = MeshSpec(fsdp=2).build(jax.devices()[:2])
    dec_run = Trainer(dec_obj, optax.adam(1e-3), key=0, mesh=fsdp2, checkpoints=None, tracker=None,
                      layout=layout)
    dec_state, dec_batch = dec_run.place()[0], shard_batch(fsdp2, dec_raw)
    dec_plan = gathering_planned(
        DecisionObjective(dec_base.clone(loop=Loop(2, layers=(1, 3), gathered=False)),
                          tokenizer=TOKENIZER, specials=SPECIALS, layout=dec_layout, head=head),
        dec_state.variables, fsdp2, layout=layout)
    dec_exp = [r for r in (dec_plan.leaves if dec_plan else ()) if "experts" in r.path]
    assert len(dec_exp) == 3 and all(r.extra == 0 for r in dec_exp), dec_exp
    dec_step = dec_run.compile(dec_state, dec_batch)
    assert dec_run._compiled is not None and dec_run._compiled.planned.candidate.traced is not None
    dec_whole = {(16, 32, 48), (16, 48, 32)}
    dec_moved = [eq for eq in equations(dec_run._compiled.planned.candidate.traced)
                 if eq.primitive.name in ("all_gather", "reduce_scatter")
                 and isinstance(out := eq.outvars[0].aval, ShapedArray) and tuple(out.shape) in dec_whole]
    assert not dec_moved, dec_moved
    _, dec_loss, *_ = dec_step(dec_state, dec_batch)
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(dec_loss)), dec_loss


def _check_minshard_aux_and_ppo(layout) -> None:
    """Rows 21793, 21794, 21795: default min_shard=65536 MXFP8 split codes + replicated scales,
    DecisionObjective auxiliary input_lm under stored_at('backbone'), and PPO actor/critic under
    stored_at('policy'/'critic')."""
    import itertools

    import optax
    from decision_support import brief_joint_row, decision_rows, fitted
    from flax import linen as nn
    from rl_cases import packed
    from test_decision_consistency import NEGATED
    from test_decision_objective import EXAMPLES, SPECIALS, TOKENIZER, tiny_backbone
    from test_loop import VOCAB, tiny
    from token_support import repeated_token_batch

    from dew import quantization
    from dew.data.dataset import DataPartition
    from dew.decision import DecisionObjective, JointSchemaHead
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.backbones.decoder_stack import Loop
    from dew.objectives.lm import LMObjective
    from dew.objectives.rl import PPOObjective, ValueHead
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.memory import gathered_layer_bytes

    fsdp2 = MeshSpec(fsdp=2).build(jax.devices()[:2])
    batch = next(repeated_token_batch(VOCAB, 4, 17))

    # 21793: default Layout(min_shard=65536) + mxfp8_experts (split codes, replicated small scales).
    mx_big = tiny(num_layers=3, emb_features=64, mlp_features=128,
                  loop=Loop(2, layers=(1, 3), gathered=True), dtype="bfloat16",
                  mixture=Mixture(experts=16, top_k=4, layers=(1,), dispatch="exchange"))
    mx_raw = nn.unbox(jax.jit(mx_big.init)(jax.random.key(0), batch["text"][:, :-1]))
    mx_vars = quantization.mxfp8_experts(mx_raw)
    mx_obj = LMObjective(mx_big, 16, variables=mx_vars)
    mx_state = _assert_no_mxfp8_expert_gathers(mx_obj, fsdp2, batch, Layout())
    mx_glob = LMObjective(mx_big.clone(mixture=Mixture(experts=16, top_k=4, layers=(1,), dispatch="global")),
                          16, variables=mx_vars)
    mx_glob_state = Trainer(mx_glob, optax.adam(1e-3), key=0, mesh=fsdp2, checkpoints=None, tracker=None,
                            layout=Layout()).place()[0]
    ex_bytes = gathered_layer_bytes(mx_obj, mx_state.variables)
    gl_bytes = gathered_layer_bytes(mx_glob, mx_glob_state.variables)
    assert gl_bytes is not None and (ex_bytes is None or gl_bytes > ex_bytes), (ex_bytes, gl_bytes)

    # 21794 / 21806: DecisionObjective auxiliary input_lm binds stored_at('backbone') for packed MXFP8
    # experts (joined variables + mlp_features=64 so mxfp8_experts actually packs backbone banks).
    from dew.nn.dense import QUANTIZATION
    from dew.objectives.base import joined

    dec_layout = fitted(brief_joint_row(), TOKENIZER, SPECIALS, [NEGATED, *EXAMPLES])
    dec_bb = tiny_backbone().clone(
        num_layers=3, mlp_features=64, max_seq_len=dec_layout.max_len, dtype="bfloat16",
        loop=Loop(2, layers=(1, 3), gathered=True),
        mixture=Mixture(experts=16, top_k=4, layers=(1,), dispatch="exchange"))
    dec_head = JointSchemaHead(32, width=32, routing_layers=1, layers=1, heads=2, feedforward=32)
    dec_init = nn.unbox(jax.jit(dec_bb.init)(jax.random.key(0),
                                             jnp.zeros((2, dec_layout.max_len), jnp.int32)))
    dec_packed = quantization.mxfp8_experts(dec_init)
    assert QUANTIZATION in dec_packed, dec_packed.keys()
    dec_obj = DecisionObjective(dec_bb, tokenizer=TOKENIZER, specials=SPECIALS, layout=dec_layout,
                                head=dec_head, input_lm=0.5, variables=joined({"backbone": dec_packed}))
    [dec_raw] = list(itertools.islice(
        decision_rows([NEGATED] * 4, 2, objective=dec_obj.data()).train(DataPartition()), 1))
    dec_state = _assert_no_mxfp8_expert_gathers(dec_obj, fsdp2, dec_raw, layout)
    assert QUANTIZATION in dec_state.variables and "backbone" in dec_state.variables[QUANTIZATION], (
        dec_state.variables.keys())

    # 21795: PPOObjective binds stored_at('policy'/'critic') for gathered MXFP8 expert actor.
    ppo_actor = tiny(num_layers=3, loop=Loop(2, layers=(1, 3), gathered=True), dtype="bfloat16",
                     mixture=Mixture(experts=16, top_k=4, layers=(1,), dispatch="exchange"))
    ppo_critic = ValueHead(tiny(num_layers=2, dtype="bfloat16"))
    ppo_probe, ppo_raw = packed(lambda seq_len: PPOObjective(ppo_actor, seq_len, critic=ppo_critic))
    ppo_a_init = nn.unbox(jax.jit(ppo_actor.init)(jax.random.key(0), ppo_raw["input_ids"][:, :-1]))
    ppo_obj = PPOObjective(ppo_actor, ppo_probe.seq_len, critic=ppo_critic,
                           variables=quantization.mxfp8_experts(ppo_a_init))
    ppo_batch_raw = {**ppo_raw,
                     "old_values": np.zeros_like(ppo_raw["response_mask"], np.float32),
                     "returns": np.zeros_like(ppo_raw["response_mask"], np.float32)}
    _assert_no_mxfp8_expert_gathers(ppo_obj, fsdp2, ppo_batch_raw, layout)


def _check_stage_adapt_and_native(layout) -> None:
    """Rows 21792, 21796, 21797: stage-local gathered_layer_bytes on fsdp+stage, ChunkAdaptation
    handed-copy geometry on data+fsdp, and native replica/zero/zero2 gathered_layer_bytes + threshold."""
    import optax
    from flax import linen as nn
    from test_layout_validation import NATIVE, native
    from test_loop import VOCAB, tiny
    from token_support import repeated_token_batch

    from dew.batch import unboxed
    from dew.distributed.batches import shard_batch
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.continuum import ContinuumLevel
    from dew.nn.kernels import generation
    from dew.nn.protocols import GATHERED_COPY
    from dew.nn.sharding import boxed, placing
    from dew.objectives.lm import ChunkAdaptation, LMObjective
    from dew.training import MeshSpec, Trainer
    from dew.training.memory import GATHER_THRESHOLD, gathered_layer_bytes, step_options

    # 21792: stage-local 4L CausalTransformer on MeshSpec(fsdp=2, stage=2) sizes without StoredRow crash.
    stage_mesh = MeshSpec(fsdp=2, stage=2).build(jax.devices()[:4])
    stage_obj = LMObjective(tiny(num_layers=4, loop=None), 16)
    stage_run = Trainer(stage_obj, optax.adam(1e-3), key=0, mesh=stage_mesh, checkpoints=None,
                        tracker=None, layout=layout)
    stage_state = stage_run.place()[0]
    assert "stages" in stage_state.variables["params"], stage_state.variables["params"].keys()
    with stage_run._staging.held():
        stage_bytes = gathered_layer_bytes(stage_obj, stage_state.variables)
    assert stage_bytes is not None and stage_bytes > 0, stage_bytes

    # 21796: ChunkAdaptation on 4 devices MeshSpec(fsdp=2) (data=2, fsdp=2), split=2, 8 rows.
    df_mesh = MeshSpec(fsdp=2).build(jax.devices()[:4])
    df_batch = shard_batch(df_mesh, next(repeated_token_batch(VOCAB, 8, 17)))
    cont_model = tiny(num_layers=3, loop=Loop(2, layers=(1, 3), gathered=True),
                      continuum=ContinuumLevel(hidden=8))
    cont_run = Trainer(LMObjective(cont_model, 16, adaptation=ChunkAdaptation(window=4, rate=0.5)),
                       optax.adam(1e-3), split=2, key=0, mesh=df_mesh, checkpoints=None, tracker=None,
                       layout=layout)
    cont_state = cont_run.place()[0]
    cont_step = cont_run.compile(cont_state, df_batch)
    assert cont_run._compiled is not None
    cont_handed = (cont_run._compiled.planned.candidate.prepared.compute or {}).get(GATHERED_COPY, {})
    assert any(leaf.shape[0] == 4 for leaf in jax.tree.leaves(cont_handed)), cont_handed
    _, cont_loss, *_ = cont_step(cont_state, df_batch)
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(cont_loss)), cont_loss

    layer_model = tiny(num_layers=3, loop=Loop(2, layers=(1, 3), gathered=True))
    layer_run = Trainer(
        LMObjective(layer_model, 16, adaptation=ChunkAdaptation(window=4, rate=0.5, layers=(0,))),
        optax.adam(1e-3), split=2, key=0, mesh=df_mesh, checkpoints=None, tracker=None, layout=layout)
    layer_state = layer_run.place()[0]
    layer_step = layer_run.compile(layer_state, df_batch)
    assert layer_run._compiled is not None
    assert GATHERED_COPY not in (layer_run._compiled.planned.candidate.prepared.compute or {})
    _, layer_loss, *_ = layer_step(layer_state, df_batch)
    assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(layer_loss)), layer_loss

    # 21797: native replica/zero/zero2 mesh prices gathered_layer_bytes > 0 and emits combine threshold.
    nat_mesh = native(jax.devices()[:8])
    nat_obj = LMObjective(tiny(num_layers=2), 16)
    nat_shapes = unboxed(jax.eval_shape(nat_obj.init, jax.random.key(0)))
    with boxed(nat_obj.parameter_axes), placing(NATIVE), nn.logical_axis_rules(NATIVE.axis_rules):
        nat_laid = NATIVE.shardings(nat_mesh, nat_shapes)
        nat_placed = jax.tree.map(lambda s, sh: jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=sh),
                                  nat_shapes, nat_laid)
        nat_bytes = gathered_layer_bytes(nat_obj, nat_placed)
        assert nat_bytes is not None and nat_bytes > 0, nat_bytes
        with generation.assumed("sm90"):
            nat_opts = dict(step_options(nat_obj, {"text": np.zeros((8, 17), np.int32)}, nat_placed,
                                         nat_mesh, nat_bytes) or {})
        assert nat_opts.get(GATHER_THRESHOLD) == -(-nat_bytes // 2 ** 20) * 2 ** 20, nat_opts


def _check_supplied_context_and_distill(layout) -> None:
    """Rows 21799, 21800, 21801: supplied accumulation state on fsdp=4 split=2, DecisionObjective
    live-backbone context encoder with MXFP8 exchange experts, and DistillationObjective gathered MXFP8
    teacher forward."""
    import itertools

    import optax
    from decision_support import decision_rows
    from flax import linen as nn
    from test_decision_context import SPECIALS as CTX_SPECIALS, examples as ctx_examples
    from test_decision_objective import tiny_backbone
    from test_loop import VOCAB, tiny
    from token_support import repeated_token_batch

    from dew import quantization
    from dew.data.dataset import DataPartition, Loader
    from dew.data.text import ByteTokenizer
    from dew.decision import DecisionObjective, SegmentLayout
    from dew.distributed.batches import shard_batch
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.cross_attention import CrossAttention
    from dew.nn.dense import QUANTIZATION
    from dew.objectives.base import joined
    from dew.objectives.distillation import DistillationObjective
    from dew.objectives.lm import LMObjective
    from dew.training import MeshSpec, Trainer

    # 21799: supplying a returned 16-expert gathered LM state on 8 devices (fsdp=4, split=2) to a second
    # Trainer.fit preserves per-leaf stacking placements across supplied_shapes.
    fsdp4 = MeshSpec(fsdp=4).build(jax.devices()[:8])
    sup_model = tiny(num_layers=3, max_seq_len=32, loop=Loop(2, layers=(1, 3), gathered=True),
                     dtype="bfloat16", mixture=Mixture(experts=16, top_k=4, layers=(1,), dispatch="exchange"))
    sup_obj = LMObjective(sup_model, 16)
    sup_data = Loader(train=lambda _part: repeated_token_batch(VOCAB, 16, 17), val=None,
                      records=None, batch=16)
    sup_fit1 = Trainer(sup_obj, optax.adam(1e-3), split=2, key=0, mesh=fsdp4, checkpoints=None,
                       tracker=None, layout=layout)
    first_state = sup_fit1.fit(sup_data, steps=1)
    assert first_state.compute is None and first_state.accumulation is not None
    first_copy = jax.tree.map(lambda x: x.copy() if isinstance(x, jax.Array) else x, first_state)
    sup_fit2 = Trainer(sup_obj, optax.adam(1e-3), split=2, key=0, mesh=fsdp4, checkpoints=None,
                       tracker=None, layout=layout)
    second_state = sup_fit2.fit(sup_data, steps=2, state=first_state)
    assert int(second_state.step) == 2

    # 21837: supplying a returned split=2 state (closed window) OR an occupied mid-accumulation state from
    # 8-device `fsdp=4` (data=2) to `Trainer.fit` on 8-device `fsdp=2` (data=4) normalizes closed windows
    # and folds occupied donor stacks on their donor mesh so destination validation and commit match.
    from dew.state import occupied

    fsdp2_8 = MeshSpec(fsdp=2).build(jax.devices()[:8])
    xmesh_fit = Trainer(sup_obj, optax.adam(1e-3), split=2, key=0, mesh=fsdp2_8, checkpoints=None,
                        tracker=None, layout=layout)
    xmesh_closed = xmesh_fit.fit(sup_data, steps=2, state=first_copy)
    assert int(xmesh_closed.step) == 2

    occ_ref = Trainer(sup_obj, optax.sgd(0.1), accumulation=2, key=0, mesh=fsdp4, checkpoints=None,
                      tracker=None, layout=layout).fit(sup_data, steps=2)
    occ_half = Trainer(sup_obj, optax.sgd(0.1), accumulation=2, key=0, mesh=fsdp4, checkpoints=None,
                       tracker=None, layout=layout).fit(sup_data, steps=1)
    assert occupied(occ_half.window) == 1
    occ_got = Trainer(sup_obj, optax.sgd(0.1), accumulation=2, key=0, mesh=fsdp2_8, checkpoints=None,
                      tracker=None, layout=layout).fit(sup_data, steps=2, state=occ_half)
    assert int(occ_got.updates) == 1
    _assert_params_near(occ_got.variables["params"], occ_ref.variables["params"], "21837 occupied cross-mesh")

    # 21800: DecisionObjective(context_encoder='backbone', CrossAttention, Loop(gathered=True), MXFP8
    # exchange experts) binds stored_at('backbone') around _conditioned (context + schema-in-context).
    fsdp2 = MeshSpec(fsdp=2).build(jax.devices()[:2])
    ctx_bb = tiny_backbone().clone(
        num_layers=3, vocab_size=256, mlp_features=64, max_seq_len=64, dtype="bfloat16",
        cross_attention=CrossAttention((0,), 32),
        loop=Loop(2, layers=(1, 3), gathered=True),
        mixture=Mixture(experts=16, top_k=4, layers=(1,), dispatch="exchange"))
    ctx_init = nn.unbox(jax.jit(ctx_bb.init)(jax.random.key(0), jnp.zeros((2, 32), jnp.int32)))
    ctx_packed = quantization.mxfp8_experts(ctx_init)
    assert QUANTIZATION in ctx_packed, ctx_packed.keys()
    ctx_obj = DecisionObjective(
        ctx_bb, tokenizer=ByteTokenizer(), specials=CTX_SPECIALS, context_encoder="backbone",
        layout=SegmentLayout.state_first_row(option_text="described", max_len=64),
        variables=joined({"backbone": ctx_packed}))
    [ctx_raw] = list(itertools.islice(
        decision_rows(ctx_examples()[:4], 2, objective=ctx_obj.data()).train(DataPartition()), 1))
    ctx_state = _assert_no_mxfp8_expert_gathers(ctx_obj, fsdp2, ctx_raw, layout)
    assert QUANTIZATION in ctx_state.variables and "backbone" in ctx_state.variables[QUANTIZATION]

    # 21801: DistillationObjective with gathered heterogeneous MXFP8 teacher on fsdp=2 rebinds teacher boxes
    # for both selected (teacher.predict) and full (teacher.final_states) distillation paths.
    dist_batch = next(repeated_token_batch(VOCAB, 4, 17))
    dist_student = LMObjective(tiny(num_layers=2, emb_features=32, mlp_features=64, dtype="bfloat16"), 16)
    dist_teacher_bb = tiny(num_layers=3, emb_features=32, mlp_features=64, dtype="bfloat16",
                           loop=Loop(2, layers=(1, 3), gathered=True),
                           mixture=Mixture(experts=16, top_k=4, layers=(1,), dispatch="exchange"))
    dist_t_raw = nn.unbox(jax.jit(dist_teacher_bb.init)(jax.random.key(0), dist_batch["text"][:, :-1]))
    dist_t_mx = quantization.mxfp8_experts(dist_t_raw)
    assert QUANTIZATION in dist_t_mx
    for divergence in ("selected", "full"):
        dist_obj = DistillationObjective(
            dist_student, LMObjective(dist_teacher_bb, 16, variables=dist_t_mx),
            alpha=0.5, divergence=divergence)
        dist_run = Trainer(dist_obj, optax.adam(1e-3), key=0, mesh=fsdp2, checkpoints=None, tracker=None,
                           layout=layout)
        dist_state = dist_run.place()[0]
        dist_sharded = shard_batch(fsdp2, dist_batch)
        dist_step = dist_run.compile(dist_state, dist_sharded)
        _, dist_loss, *_ = dist_step(dist_state, dist_sharded)
        assert all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(dist_loss)), (
            divergence, dist_loss)


def _check_odd_accum_and_banked_accounting(layout) -> None:
    """Rows 21802, 21808: odd-length seq_len=15 + accumulation handing sequence-split matrices once per
    update, and banked distillation teacher gathered_layer_bytes + Layout.validate exchange accounting."""
    import optax
    from test_loop import VOCAB, tiny
    from token_support import repeated_token_batch

    from dew.distributed.batches import shard_batch
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.backbones.decoder_stack import Loop
    from dew.objectives.distillation import DistillationObjective
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.memory import gathered_layer_bytes

    # 21802: odd seq_len=15 + accumulation (split=4) on 8 devices (data=2, fsdp=2, sequence=2) hands
    # sequence-split dense (lead=4) and exchange-expert (lead=2) matrices once per update, with 0 microbatch
    # reduce-scatter on handed expert banks and 3 at commit.
    odd_mesh = MeshSpec(fsdp=2, sequence=2).build(jax.devices()[:8])
    odd_model = tiny(num_layers=3, max_seq_len=32, loop=Loop(2, layers=(1, 3), gathered=True),
                     dtype="bfloat16", mixture=Mixture(experts=16, top_k=4, layers=(1,), dispatch="exchange"))
    odd_acc_run = Trainer(LMObjective(odd_model, 15), optax.adam(1e-3), split=4, key=0, mesh=odd_mesh,
                          checkpoints=None, tracker=None, layout=layout)
    odd_acc_state = odd_acc_run.place()[0]
    odd_acc_batch = shard_batch(odd_mesh, next(repeated_token_batch(VOCAB, 16, 16)))
    _assert_handed_accum(odd_acc_run, odd_acc_state, odd_acc_batch, dense_lead=4, commit_op="all-reduce")

    # 21838: opening an accumulation window with `gathered='sharded'` on `fsdp=2, sequence=2, seq_len=15`
    # and continuing with `gathered=True` triggers `relaid -> with_partials` with released `sequence`;
    # assembling released axes before stacking must match uninterrupted `gathered='sharded'` exactly.
    from dew.data.dataset import Loader
    from dew.state import occupied

    odd_data = Loader(train=lambda _part: repeated_token_batch(VOCAB, 16, 16), val=None,
                      records=None, batch=16)
    sharded_odd_obj = LMObjective(
        odd_model.clone(loop=Loop(2, layers=(1, 3), gathered="sharded")), 15)
    gathered_odd_obj = LMObjective(odd_model, 15)
    odd_ref = Trainer(sharded_odd_obj, optax.sgd(0.1), accumulation=2, key=0, mesh=odd_mesh,
                      checkpoints=None, tracker=None, layout=layout).fit(odd_data, steps=2)
    odd_half = Trainer(sharded_odd_obj, optax.sgd(0.1), accumulation=2, key=0, mesh=odd_mesh,
                       checkpoints=None, tracker=None, layout=layout).fit(odd_data, steps=1)
    assert occupied(odd_half.window) == 1
    odd_got = Trainer(gathered_odd_obj, optax.sgd(0.1), accumulation=2, key=0, mesh=odd_mesh,
                      checkpoints=None, tracker=None, layout=layout).fit(odd_data, steps=2, state=odd_half)
    assert int(odd_got.updates) == 1
    _assert_params_near(odd_got.variables["params"], odd_ref.variables["params"],
                        "21838 relaid released-axis")

    # 21808, 21839: banked distillation teacher (layers_0_1 repeated 16-expert layers on fsdp=2, sequence=2)
    # sizes its 8-expert sequence gather consistently with unbanked layers, and Layout.validate resolves
    # physical bank rows so it charges sequence (not fsdp) for the exchange-owned banked teacher.
    seq_mesh = MeshSpec(fsdp=2, sequence=2).build(jax.devices()[:4])
    rep_teacher = tiny(num_layers=2, emb_features=32, mlp_features=64, loop=None, dtype="bfloat16",
                       mixture=Mixture(experts=16, top_k=4, layers=(0, 1), dispatch="exchange"))
    t_only_obj = LMObjective(rep_teacher, 16)
    t_state = Trainer(t_only_obj, optax.adam(1e-3), key=0, mesh=seq_mesh, checkpoints=None, tracker=None,
                      layout=Layout(min_shard=1, stage_local=False)).place()[0]
    unbanked_teacher_bytes = gathered_layer_bytes(t_only_obj, t_state.variables)
    assert unbanked_teacher_bytes is not None
    rep_obj = rep_state = None
    for student_layers in (1, 2):
        rep_obj = DistillationObjective(
            LMObjective(tiny(num_layers=student_layers, emb_features=32, mlp_features=64, loop=None,
                             dtype="bfloat16"), 16),
            LMObjective(rep_teacher, 16))
        rep_state = Trainer(rep_obj, optax.adam(1e-3), key=0, mesh=seq_mesh, checkpoints=None, tracker=None,
                            layout=layout).place()[0]
        assert "layers_0_1" in rep_state.variables["teacher"]["params"], (
            rep_state.variables["teacher"]["params"].keys())
        banked_bytes = gathered_layer_bytes(rep_obj, rep_state.variables)
        assert banked_bytes == unbanked_teacher_bytes, (student_layers, banked_bytes, unbanked_teacher_bytes)
    assert rep_obj is not None and rep_state is not None
    banked_exp = {"teacher": {"params": {
        "layers_0_1": {"mlp": {
            "experts": rep_state.variables["teacher"]["params"]["layers_0_1"]["mlp"]["experts"]}},
        "indexed": {0: jax.device_put(
            jnp.zeros((2, 4), jnp.float32),
            jax.sharding.NamedSharding(seq_mesh, jax.sharding.PartitionSpec()),
        )},
    }}}
    with rep_obj.boxes():
        banked_val = layout.validate(seq_mesh, banked_exp)
    assert "all-gather" in banked_val.collectives.get("sequence", ()) and "all-gather" not in (
        banked_val.collectives.get("fsdp", ())), banked_val.collectives
    experts_tree = t_state.variables["params"]["layers_0"]["mlp"]["experts"]
    exp_only = {"params": {"layers_0": {"mlp": {"experts": experts_tree}}}}
    with t_only_obj.boxes():
        val = layout.validate(seq_mesh, exp_only)
    assert "all-gather" in val.collectives.get("sequence", ()) and "all-gather" not in val.collectives.get(
        "fsdp", ()), val.collectives


def _assert_params_near(got_params, ref_params, label: str, *, scaled: float = 1e-3) -> None:
    from reference_error import assert_rows_near

    for (p_path, g_leaf), (_, r_leaf) in zip(
            jax.tree_util.tree_leaves_with_path(got_params),
            jax.tree_util.tree_leaves_with_path(ref_params), strict=True):
        assert_rows_near(np.asarray(g_leaf, np.float64).reshape(-1, 1),
                         np.asarray(r_leaf, np.float64).reshape(-1, 1),
                         f"{label} {p_path}", scaled=scaled)


@pytest.mark.mesh(devices=8)
def test_gathered_loop_expert_and_quantized_placement_invariants():
    """Rows 21759-21765, 21792-21797, 21806, 21807: packed MXFP8 experts (min_shard=1 and 65536), coded
    Engram tables, indivisible seq_len=15, DecisionModel + auxiliary input_lm and PPO stored_at, per-bank
    non-exchange handoff + ChunkAdaptation geometry, stage-local and native-mesh gathered_layer_bytes, and
    gathered QUANTIZATION window pricing."""
    from dew.training import Layout

    layout = Layout(min_shard=1)
    _check_packed_and_engram_gathered(layout)
    _check_seq_odd_decision_handed_and_memory(layout)
    _check_minshard_aux_and_ppo(layout)
    _check_stage_adapt_and_native(layout)


@pytest.mark.mesh(devices=8)
def test_gathered_loop_handoff_context_distill_and_accounting():
    """Rows 21799-21802, 21808: supplied accumulation state handoff, DecisionObjective live-backbone context
    encoder with MXFP8 exchange experts, DistillationObjective gathered MXFP8 teacher, odd-length seq_len=15
    accumulation with storage-only released axes, and banked teacher sizing + Layout.validate."""
    from dew.training import Layout

    layout = Layout(min_shard=1)
    _check_supplied_context_and_distill(layout)
    _check_odd_accum_and_banked_accounting(layout)
