"""Layout parity on the meshes that exercise distinct reductions, and a real cache replay."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import compiled_init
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
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
    from dew.training.narrow import handed_in

    model = tiny(num_layers=3, loop=Loop(2, layers=(0, 2), gathered=True))

    def run(objective, rows, sequence, axes, *, data: int = 1, tensor: int = 1,
            explicit: tuple[str, ...] = ()):
        devices = max(4, data * 2 * tensor * sequence)
        mesh = MeshSpec(fsdp=2, tensor=tensor, sequence=sequence, explicit=explicit).build(
            jax.devices()[:devices])
        layout = Layout(min_shard=1, data_axes=axes)
        trainer = Trainer(objective, optax.sgd(.01), key=0, accumulation=2, split=1,
                          mesh=mesh, advanced=TrainerAdvanced(layout=layout))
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
    tp_vars = jax.device_put(compiled_init(model, jax.random.key(0), lm_rows["text"][:, :-1]),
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
