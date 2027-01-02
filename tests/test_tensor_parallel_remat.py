"""A step over several GPUs re-gathers no sharded weight to fit them: its plan fits it by Dew's own ladder,
XLA's rematerialization pass off (`dew.training.memory.COLLECTIVES`, row 1307)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.kernels import generation
from dew.nn.kernels.generation import compile_only_gpus
from dew.objectives.lm import LMObjective
from dew.telemetry.instrumentation import exchanged
from dew.training import MeshSpec, Trainer
from dew.training.ahead import compile_ahead

ROWS, LENGTH = 4, 2048
"""The step's rows and their tokens."""


def compiled(memory: int):
    """A four-layer decoder's step, its compute bf16, over four compile-only H100s split fsdp 2 by tensor 2,
    each stating `memory` bytes, compiled ahead as a run on them plans it, its narrow copies off: the step
    held as it compiled (`AheadOfTime`) and the executable."""
    model = CausalTransformer(vocab_size=32000, emb_features=1024, num_layers=4, num_heads=8, num_kv_heads=4,
                              head_dim=128, mlp_features=4096, max_seq_len=LENGTH, dtype=jnp.bfloat16)
    trainer = Trainer(LMObjective(model, seq_len=LENGTH), optax.adamw(1e-4), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=2, tensor=2), split=1, checkpoints=None, tracker=None)
    trainer.device_mesh = trainer.mesh.build(list(compile_only_gpus("sm90", 4, memory)))
    # No narrow copies, which a plan drops where its room is short: one program at any room.
    with generation.chosen(narrow_copies="off"):
        ahead = compile_ahead(trainer, {"text": np.zeros((ROWS, LENGTH + 1), np.int32)})
    return ahead, trainer.executable


def test_a_tensor_parallel_step_at_its_rooms_edge_gathers_what_it_gathers_with_room_to_spare():
    """With less room, the sharded step must keep its computation and overlap without gathering
    weights again. Count one transfer per asynchronous pair in the executable's actual schedule."""
    roomy, spared = compiled(80 * 2 ** 30)
    ahead, executable = compiled(int(1.2 * (roomy.temp_bytes + roomy.argument_bytes)))
    assert ahead.plan["remat"] is None, ahead.plan["remat"]
    def transfers(step):
        read = exchanged(step, lambda number, element: None)
        assert read is not None
        moving = read.every
        for kind in ("all-gather", "reduce-scatter"):
            assert any(op.kind == kind and op.hidden for op in moving), kind
        return sorted(op.bytes for op in moving if op.kind == "all-gather")

    gathered = transfers(executable)
    assert gathered == transfers(spared)
    dumped = iter((executable.as_text() or "").splitlines())
    assert transfers(dumped) == gathered


def test_a_step_rimes_plugin_compiles_takes_no_xla_option_and_no_place_apart_by_one():
    """A step over eight GPUs that Rime's PJRT plugin compiles (`generation.assumed`'s `rime`, `xla_lowers`
    false: it reads none of XLA's options, rime-pjrt's `Options::read`) takes none of XLA's GPU options (the
    collectives', the dot merger's, Triton's) and no effort, so its plan's ladder asks no place apart by them
    (`memory.pipelines`, `FitSearch.own_defaults`): each was another compile of the same plan. On XLA's GPU
    compiler it takes them."""
    from dew.training import memory

    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=1, num_heads=2, mlp_features=64,
                              max_seq_len=16)
    objective = LMObjective(model, 16)

    def stated(*, rime: bool) -> tuple[dict, bool]:
        with generation.assumed("sm100", rime=rime):
            options = memory.step_compiler_options(objective, devices=8)
            return dict(options or {}), memory.pipelines(8)

    (xla, xla_effort), (rime, rime_effort) = stated(rime=False), stated(rime=True)
    assert set(memory.COLLECTIVES) <= set(xla) and xla_effort, xla
    assert rime == dict(memory.compiler_options() or {}) and not rime_effort, rime


def test_gpu_steps_price_frozen_dots_by_shape_and_schedule_expert_exchanges_with_compute(monkeypatch):
    """A full training step's options on a GPU (`step_compiler_options`) turn XLA's dot merger off, its dots
    that share an input run apart, where a step measured faster so or none measured (an RTX 4080's, sm89; a
    B200's, sm100), and leave XLA's default where its steps measured on par either way (an A100's and an
    H100's, `GpuTarget.dot_merger`, row 15446). Frozen products at equal token volumes have different
    measured winners. A step exchanging expert rows takes the same overlap as a dense step. Its
    all-gathers combine up to its largest layer's split parameters
    (`gathered_layer_bytes`) but a table the layer reads rows of (an engram's n-gram table, its first axis
    the vocabulary's), never gathered whole: grown a hundredfold, it gathers what it gathered (row 16550: a
    layer's lookup table raised the threshold past every layer's gathers)."""
    from jax.sharding import AbstractMesh

    from dew.batch import FROZEN, unboxed
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.backbones.decoder_stack import stack_layers
    from dew.nn.engram import Engram
    from dew.nn.hyper_connections import HyperConnections
    from dew.nn.sharding import boxed
    from dew.training import Layout
    from dew.training.memory import ASYNC_COMPUTE, LATENCY_HIDING, gathered_layer_bytes, step_options

    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=1, num_heads=2, mlp_features=64,
                              max_seq_len=16)
    objective = LMObjective(model, 16)

    def merger(target: str, shape=None, axis="fsdp") -> object:
        batch, length = (2, 1024) if shape is None else shape
        task = LMObjective(model.clone(max_seq_len=length), length)
        micro = {"text": np.zeros((batch, length + 1), np.int32)}
        weights = {} if shape is None else {
            FROZEN: {"projection": jax.ShapeDtypeStruct((32, 64), jnp.bfloat16)}}
        with generation.assumed(target):
            options = step_options(task, micro, weights, AbstractMesh((2,), (axis,)))
        return dict(options or {}).get("xla_gpu_dot_merger_threshold_mb")

    assert {target: merger(target) for target in ("sm80", "sm89", "sm90", "sm100")} == {
        "sm80": None, "sm89": 0, "sm90": None, "sm100": 0}
    assert merger("sm89", (2, 128)) != merger("sm89", (4, 64)) == merger("sm89", (8, 32))
    assert merger("sm89", (1, 128), "sequence") == merger("sm89", (2, 64)) != merger("sm89", (2, 128))
    assert merger("sm89", (8, 32), "diloco") == merger("sm89", (8, 32)) != merger("sm89", (16, 32))

    limit = "xla_gpu_experimental_parallel_collective_overlap_limit"
    single = AbstractMesh((1,), ("fsdp",))
    gpu, = compile_only_gpus("sm90", 1)
    host = jax.sharding.make_single_device_sharding(gpu, memory_kind="pinned_host")
    placement = {"opt_state": (host, host, host.with_memory_kind("device")), "ema": host}
    with generation.assumed("sm90"):
        assert ASYNC_COMPUTE not in (step_options(objective, {}, {}, single) or {})
        for mesh in (single, AbstractMesh((2,), ("fsdp",))):
            options = dict(step_options(objective, {}, {}, mesh, hosted=placement) or {})
            assert options[LATENCY_HIDING] and options[ASYNC_COMPUTE] == 6

    mixed = LMObjective(CausalTransformer(vocab_size=64, emb_features=32, num_layers=1, num_heads=2,
                                          mlp_features=64, max_seq_len=16, mixture=Mixture(experts=8)), 16)

    def overlap(objective, variables=None, **axes: int) -> object:
        variables = variables or jax.eval_shape(lambda: unboxed(objective.init(jax.random.key(0))))
        with generation.assumed("sm90"):
            options = step_options(objective, {"text": np.zeros((8, 17), np.int32)}, variables,
                                   AbstractMesh(tuple(axes.values()), tuple(axes)))
        return dict(options or {}).get(limit)

    meshes = ({"fsdp": 8}, {"expert": 4, "fsdp": 2})
    for axes in meshes:
        assert overlap(mixed, **axes) == overlap(objective, **axes) == 2
    # A store holding its layers' run stacked (`layers_0_1`), as a scanned decoder's does, read under that
    # scan: a layer's experts past the run's dimension, read per layer all the same.
    stacked = LMObjective(CausalTransformer(vocab_size=64, emb_features=32, num_layers=2, num_heads=2,
                                            mlp_features=64, max_seq_len=16, mixture=Mixture(experts=8)), 16)
    drawn = jax.eval_shape(lambda: unboxed(stacked.init(jax.random.key(0))))
    params = dict(drawn["params"])
    run = [params.pop(f"layers_{index}") for index in range(2)]
    banked = {**drawn, "params": {**params, "layers_0_1": unboxed(jax.eval_shape(stack_layers, *run))}}
    with generation.chosen(layer_scan="scanned"):
        assert [overlap(stacked, banked, **axes) for axes in meshes] == [2, 2]

    mesh = MeshSpec(fsdp=2).build(list(compile_only_gpus("sm90", 2, 2 ** 36)))

    def gathered(buckets: int) -> tuple[int | None, int]:
        lookup = Engram(layer_ids=(1,), num_embeddings=(), max_ngram_size=3, vocab_size=buckets, n_heads=2,
                        head_dim=4, compressed_vocab_size=64)
        engrammed = LMObjective(model.clone(num_layers=2, engram=lookup, hyper_connections=HyperConnections(
            hc_mult=2, head="weighted")), 16)
        shapes = unboxed(jax.eval_shape(engrammed.init, jax.random.key(0)))
        with boxed(engrammed.parameter_axes):
            placement = Layout(min_shard=1).shardings(mesh, shapes)
        placed = jax.tree.map(lambda leaf, laid: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=laid),
                              shapes, placement)
        table = sum(leaf.size for path, leaf in jax.tree_util.tree_flatten_with_path(shapes)[0]
                    if jax.tree_util.keystr(path).endswith("['engram']['embed']['embedding']"))
        return gathered_layer_bytes(engrammed, placed), table

    (small, rows), (large, more) = gathered(16), gathered(4096)
    assert more > 100 * rows and small is not None and large == small

    _check_gathered_layer_copy_bytes(model, mesh)

    monkeypatch.setenv("XLA_FLAGS", f"--{limit}=3 --xla_gpu_dot_merger_threshold_mb=5 "
                                   f"--{LATENCY_HIDING}=false --{ASYNC_COMPUTE}=3")
    with generation.assumed("sm90"):
        explicit = step_options(objective, {}, {}, single, hosted=placement) or {}
        assert LATENCY_HIDING not in explicit and ASYNC_COMPUTE not in explicit
    assert overlap(mixed, expert=4, fsdp=2) is None
    assert merger("sm89", (2, 128)) is None


def _check_gathered_layer_copy_bytes(model: CausalTransformer, mesh) -> None:
    """Row 18762: `gathered_layer_bytes` sizes each gathered leaf from canonical traced compute copies
    (`narrow.program_reads` / `Candidate.copies`), unfolded with `stored_layers`: BF16 MoE routers
    (`gate/kernel`), BF16 Mamba rank-2 FP32 `A_log`, norms/biases, and FP32 distillation teachers all
    remain at their exact stored FP32 byte width."""
    from dew.batch import TEXT_KEY, unboxed
    from dew.distributed.placement import Layout
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.backbones.layer_names import StoredRow, stored_layers
    from dew.nn.mixers.mamba import MambaMixer
    from dew.nn.moe import pass_weighed
    from dew.nn.sharding import boxed
    from dew.objectives.base import Step
    from dew.objectives.distillation import DistillationObjective
    from dew.training.memory import gathered_layer_bytes
    from dew.training.narrow import program_reads

    def _trace_copies(obj: LMObjective, placed_vars):
        sample = {TEXT_KEY: jax.ShapeDtypeStruct((2, 17), jnp.int32)}
        plain = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), placed_vars)
        step = Step(jnp.asarray(0, jnp.int32), jax.random.key(0), None)
        closed = jax.make_jaxpr(lambda variables, batch: obj.loss(variables, batch, step)[0])(plain, sample)
        return program_reads(closed, plain, within=("params",)).casts

    def _placed_of(obj):
        shapes = unboxed(jax.eval_shape(obj.init, jax.random.key(0)))
        with boxed(obj.parameter_axes):
            placement = Layout(min_shard=1).shardings(mesh, shapes)
        return jax.tree.map(lambda leaf, laid: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=laid),
                            shapes, placement)

    def _layer0_leaf_bytes(obj, placed_vars, predicate) -> int:
        unfolded = jax.eval_shape(
            lambda tree: jax.tree.map(
                lambda leaf: jnp.zeros(leaf.shape, leaf.dtype) if isinstance(leaf, StoredRow) else leaf,
                stored_layers(obj, tree, banks=True)),
            jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), placed_vars))
        return sum(
            leaf.size * jnp.dtype(leaf.dtype).itemsize
            for path, leaf in jax.tree_util.tree_flatten_with_path(unfolded)[0]
            if any(str(k.key) == "layers_0" for k in path if isinstance(k, jax.tree_util.DictKey))
            and predicate(tuple(str(k.key) for k in path[1:] if isinstance(k, jax.tree_util.DictKey)))
        )

    moe_bf16 = LMObjective(model.clone(num_layers=2, dtype=jnp.bfloat16,
                                       mixture=Mixture(experts=4, top_k=2)), 16)
    moe_fp32 = LMObjective(model.clone(num_layers=2, dtype=jnp.float32,
                                       mixture=Mixture(experts=4, top_k=2)), 16)
    moe_placed = _placed_of(moe_bf16)
    moe_copies = _trace_copies(moe_bf16, moe_placed)
    moe_bf16_bytes = gathered_layer_bytes(moe_bf16, moe_placed, copies=moe_copies)
    moe_fp32_bytes = gathered_layer_bytes(moe_fp32, moe_placed)
    router_keys = [
        tuple(str(k.key) for k in path[1:] if isinstance(k, jax.tree_util.DictKey))
        for path, _ in jax.tree_util.tree_flatten_with_path(moe_placed)[0]
        if pass_weighed(tuple(str(k.key) for k in path[1:] if isinstance(k, jax.tree_util.DictKey)))
    ]
    router_bytes = _layer0_leaf_bytes(moe_bf16, moe_placed, pass_weighed)
    assert router_keys and router_bytes > 0 and moe_bf16_bytes is not None and moe_fp32_bytes is not None
    assert all(key not in moe_copies for key in router_keys)
    # Flipping ONLY the FP32 router leaf to BF16 in `copies` drops gathered layer bytes by exactly half the
    # router's stored FP32 bytes (proving the router is charged at full FP32 without name/rank guessing).
    with_narrow_router = gathered_layer_bytes(
        moe_bf16, moe_placed, copies={**moe_copies, **{k: jnp.dtype(jnp.bfloat16) for k in router_keys}})
    assert with_narrow_router is not None
    assert moe_bf16_bytes - with_narrow_router == router_bytes // 2, (
        moe_bf16_bytes, with_narrow_router, router_bytes)
    assert moe_bf16_bytes < moe_fp32_bytes

    # Sharded BF16 Mamba decoder: rank-2 FP32 `A_log` is read in FP32 (`mixers/mamba.py`) so `program_reads`
    # omits it from `copies` and `gathered_layer_bytes` charges it at full FP32 (not BF16).
    mamba_bf16 = LMObjective(
        model.clone(
            num_layers=2, dtype=jnp.bfloat16, layer_types=("mamba", "mamba"),
            kinds={"mamba": {"mixer": MambaMixer(
                intermediate_size=64, state_size=8, time_step_rank=4, conv_kernel=4)}}),
        16,
    )
    mamba_placed = _placed_of(mamba_bf16)
    mamba_copies = _trace_copies(mamba_bf16, mamba_placed)
    a_log_entries = [
        (tuple(str(k.key) for k in path[1:] if isinstance(k, jax.tree_util.DictKey)), leaf)
        for path, leaf in jax.tree_util.tree_flatten_with_path(mamba_placed)[0]
        if any(str(k.key) == "A_log" for k in path if isinstance(k, jax.tree_util.DictKey))
    ]
    a_log_bytes = _layer0_leaf_bytes(mamba_bf16, mamba_placed, lambda names: "A_log" in names)
    assert a_log_entries and a_log_bytes > 0
    assert all(leaf.dtype == jnp.float32 for _, leaf in a_log_entries)
    assert all(key not in mamba_copies for key, _ in a_log_entries)
    mamba_bytes = gathered_layer_bytes(mamba_bf16, mamba_placed, copies=mamba_copies)
    mamba_narrow_a_log = gathered_layer_bytes(
        mamba_bf16, mamba_placed,
        copies={**mamba_copies, **{k: jnp.dtype(jnp.bfloat16) for k, _ in a_log_entries}})
    assert mamba_bytes is not None and mamba_narrow_a_log is not None
    assert mamba_bytes - mamba_narrow_a_log == a_log_bytes // 2, (
        mamba_bytes, mamba_narrow_a_log, a_log_bytes)

    distill = DistillationObjective(moe_bf16, moe_fp32)
    distill_placed = _placed_of(distill)
    # Teacher runs fp32 so its layer stays at fp32 width rather than inheriting student's bf16 copies.
    assert gathered_layer_bytes(distill, distill_placed, copies=moe_copies) == moe_fp32_bytes


def test_all_finite_tree_plan_signature_loop_runs_and_detached_distill_temperature():
    """Row 18762: `all_finite` reduces in a balanced tree (zero `concatenate_p`),
    `StepCompiler.plan_signature` is invariant across uncounted/`counted` batches under `SampledPasses`,
    `DecoderRunConfig._resumed_as` normalizes `Loop.remat`/`gathered` inside bound `ModelConfig` via `RUNS`
    metadata, and `head_distillation` detaches `temperature`."""
    from dew.config import DecoderRunConfig, ModelConfig
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.finite import all_finite
    from dew.objectives.lm.chunked import head_distillation
    from dew.training.compiler import RunShape, StepCompiler
    from dew.training.phase_passes import PhasePasses, SampledPasses

    leaves = [jnp.ones((4,), jnp.float32) for _ in range(128)]
    closed = jax.make_jaxpr(all_finite)(leaves)
    assert all(eqn.primitive is not jax.lax.concatenate_p for eqn in closed.jaxpr.eqns)
    assert bool(all_finite(leaves))
    bad = list(leaves)
    bad[97] = jnp.asarray([1.0, jnp.nan, 2.0, 3.0], jnp.float32)
    assert not bool(all_finite(bad))
    bad_inf = list(leaves)
    bad_inf[127] = jnp.asarray([1.0, jnp.inf, 2.0, 3.0], jnp.float32)
    assert not bool(all_finite(bad_inf))

    looped = CausalTransformer(vocab_size=64, emb_features=32, num_layers=4, num_heads=2, mlp_features=64,
                               max_seq_len=16, loop=Loop(steps=4, layers=(1, 3)))
    obj = LMObjective(looped, 16)
    passes = PhasePasses(obj, SampledPasses(law="discrete", cap=4, choices=(2, 4), weights=(0.5, 0.5)), 0)
    compiler = StepCompiler(obj, (), None, passes, "auto")
    raw = {"tokens": jax.ShapeDtypeStruct((4, 16), jnp.int32)}
    shape = RunShape(rows=(4,), split=2, examples=None)
    assert compiler.plan_signature(raw, shape) == compiler.plan_signature(compiler.counted(raw), shape)

    import functools

    bound_a = DecoderRunConfig(
        model=ModelConfig(functools.partial(CausalTransformer, loop=Loop(
            steps=4, layers=(1, 3), remat=True, gathered=True))),
    )
    bound_b = DecoderRunConfig(
        model=ModelConfig(functools.partial(CausalTransformer, loop=Loop(
            steps=4, layers=(1, 3), remat=False, gathered=False))),
    )
    assert bound_a._resumed_as() == bound_b._resumed_as()

    from dew.nn.protocols import OutputTable

    rng = np.random.default_rng(18762)
    hidden = jnp.asarray(rng.normal(size=(2, 4, 16)), jnp.float32)
    ref_h = jnp.asarray(rng.normal(size=(2, 4, 16)), jnp.float32)
    table = jnp.asarray(rng.normal(size=(32, 16)), jnp.float32)
    head = OutputTable(table, vocab_major=True)
    targets = jnp.asarray([[1, 2, 3, 4], [5, 6, 7, 8]], jnp.int32)
    weights = jnp.ones((2, 4), jnp.float32)
    kept = jnp.ones((2, 4), jnp.bool_)

    def temp_loss(temp):
        _, distilled = head_distillation(hidden, head, targets, weights, ref_h, head, kept, temp,
                                         tile=(4, 32), predict=False)
        return jnp.sum(distilled.divergence)

    assert float(jax.grad(temp_loss)(jnp.asarray(2.0, jnp.float32))) == 0.0

