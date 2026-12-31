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

    # 2. data=2 + fsdp=4 split=2: 0 planned extra bytes, skips GATHERED_COPY, 0 bank collectives.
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
    assert not any("experts" in str(p) for p, _ in jax.tree_util.tree_leaves_with_path(handed)), handed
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
