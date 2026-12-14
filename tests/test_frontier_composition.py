"""Dew's composed-stack gate: one small decoder stacking the features a frontier run composes, run end to end.

The decoder (`frontier`) is a 3:1 hybrid, three gated delta nets then attention whose keys a QSA indexer
picks, its feed-forwards routed experts, an engram lookup at its third layer, four residual streams
(manifold hyper-connections), and a looped block of four layers read across its passes by residual reads,
trained under Muon. Each feature is tested alone elsewhere; this file holds them together where their seams
meet: the trainer's lifecycle on fully sharded and expert-parallel meshes (`test_a_frontier_decoder_...`),
its step lowered for GPUs free of the performance cliffs a whole-model profile found
(`test_a_frontier_step_lowered_...`, `test_a_qsa_decoder_...`), and every mixer, expert dispatch and
attention arm traced inside a gathered loop's Explicit region (`test_each_...`)."""

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from recording import RecordingTracker
from test_mixers import KIND_FIELDS
from token_support import token_rows

from dew.nn import precision
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.engram import Engram
from dew.nn.hyper_connections import HyperConnections
from dew.nn.pass_rules import ResidualReads, TimeReads
from dew.optim import Muon, OptimConfig

WIDTH, VOCAB, SEQ, ROWS = 64, 256, 16, 8

GATED_DELTA = {"linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 16,
               "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4}
QSA = {"indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 4, "indexer_compress_ratio": 2}
HYBRID = {"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": GATED_DELTA}},
          "full_attention": {"mixer": {"class": "qsa_attention", "fields": QSA}}}
PERIOD = ("linear_attention",) * 3 + ("full_attention",)

SHAPE = {"vocab_size": VOCAB, "emb_features": WIDTH, "num_heads": 4, "num_kv_heads": 2, "head_dim": 16,
         "mlp_features": 2 * WIDTH, "max_seq_len": SEQ, "dtype": "float32"}


def looped(block: tuple[int, int], *, gathered: bool) -> Loop:
    """Four passes of `block`, the first two backpropagated, their count spread over a run's steps, each
    pass reading the earlier passes' residuals block by block (`ResidualReads`)."""
    reads = ResidualReads(block_size=4, read_at=TimeReads(knots=3, anchor_shift=True, shortcut=True),
                          adapter_rank=4, step_gate=True, memory_lanes=4)
    return Loop(4, layers=block, step_norm=False, backprop_steps=2, exits=False, sampler="spread",
                rule=reads, gathered=gathered)


EXPERTS = Mixture(experts=4, top_k=2)
"""The frontier's routed experts, four a layer, two a token."""


def frontier(prelude: int, block: int, coda: int, *, gathered: bool = False, **shape) -> CausalTransformer:
    """The composed decoder over `prelude`, `block` and `coda` periods of `PERIOD`, its block looped, its
    feed-forwards `EXPERTS`' routed experts, `shape` over `SHAPE`."""
    layers = 4 * (prelude + block + coda)
    lookup = Engram(layer_ids=(2,), num_embeddings=(), max_ngram_size=3, vocab_size=VOCAB, n_heads=2,
                    head_dim=8, compressed_vocab_size=VOCAB)
    return CausalTransformer(**{**SHAPE, **shape}, num_layers=layers, layer_types=PERIOD * (layers // 4),
                             kinds=HYBRID, mixture=EXPERTS, engram=lookup,
                             hyper_connections=HyperConnections(),
                             loop=looped((4 * prelude, 4 * (prelude + block)), gathered=gathered))


def trainer_of(model, mesh, steps: int | None = None, **given):
    """A trainer of `model` under Muon on `mesh`, its optimizer built over `steps` where a compile ahead asks
    it, as `fit` builds it over its own."""
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, Trainer, TrainerAdvanced

    optimizer = OptimConfig(optimizer=Muon(), lr=1e-3)
    return Trainer(LMObjective(model, SEQ), optimizer if steps is None else optimizer.build(steps), key=0,
                   mesh=mesh, advanced=TrainerAdvanced(layout=Layout(min_shard=1)), **given)


MESHES = {"fsdp": {"fsdp": 8}, "expert": {"expert": 4, "fsdp": 2}}
"""The lifecycle's meshes over eight devices: every weight split eight ways, and the experts four ways beside
a split of two."""


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("mesh", sorted(MESHES))
def test_a_frontier_decoder_trains_evaluates_saves_resumes_and_scores_on_its_mesh(mesh, tmp_path,
                                                                                    monkeypatch):
    """A run as a user starts one (`prepare_process`), two steps evaluated after each, the second's state
    saved, then resumed for a third: the first evaluation warms the validation programs beside training
    (`Trainer._warmed`), every loss and score is finite, the checkpoint holds the step it saved, and the
    resumed third step computes what a run that never stopped computes, its parameters and its loss. The
    fully sharded run gathers its loop. A run compared with itself resumed takes the library's own CPU
    arithmetic, none of the tests' wide sums (`precision.WIDE_CPU_ARITHMETIC`), whose pullback lowers a
    float64 product outside x64 in a gathered region until the JAX pin with row 16545's fix."""
    from dew.checkpoints import Checkpoints
    from dew.data.dataset import Loader, replayed
    from dew.training import MeshSpec, prepare_process

    monkeypatch.setenv(precision.WIDE_CPU_ARITHMETIC, "0")
    prepare_process(multi_host=False)
    model = frontier(1, 1, 1, gathered=mesh == "fsdp")
    batch = token_rows(VOCAB, ROWS, SEQ + 1)
    data = Loader(train=replayed(lambda partition: iter(lambda: batch, None)),
                  val=lambda partition: iter([batch]), batch=ROWS, records=None)
    spec = MeshSpec(**MESHES[mesh])

    def run(steps, tracker, directory=None, **fit):
        checkpoints = None if directory is None else Checkpoints(str(directory))
        trainer = trainer_of(model, spec, tracker=tracker, checkpoints=checkpoints)
        return trainer.fit(data, steps=steps, log_every=1, eval_every=1, **fit)

    first, resumed, whole = RecordingTracker(), RecordingTracker(), RecordingTracker()
    state = run(2, first, tmp_path)
    assert int(state.step) == 2 and Checkpoints(str(tmp_path)).latest == 2
    later = run(3, resumed, tmp_path, resume="require")
    unbroken = run(3, whole)
    assert int(later.step) == 3 == int(unbroken.step)

    def logged(tracker, name):
        return {step: scalars[name] for step, scalars in tracker.scalars if name in scalars}

    trained, scored = logged(first, "train/loss"), logged(first, "val/loss")
    assert sorted(trained) == [1, 2] and sorted(scored) == [1, 2], first.scalars
    assert sorted(logged(resumed, "train/loss")) == [3] and 3 in logged(resumed, "val/loss"), resumed.scalars
    values = [*trained.values(), *scored.values(), *logged(resumed, "val/loss").values()]
    assert all(np.isfinite(value) for value in values), values
    assert logged(resumed, "train/loss")[3] == logged(whole, "train/loss")[3]
    assert logged(resumed, "val/loss")[3] == logged(whole, "val/loss")[3]
    same = jax.tree.map(lambda one, other: bool(np.array_equal(one, other)), *jax.device_get(
        (later.variables["params"], unbroken.variables["params"])))
    assert all(jax.tree.leaves(same))


def lowered_step(model, target: str, devices: int, mesh, length: int = SEQ) -> jax.stages.Lowered:
    """`model`'s training step, its loss's value and gradient over four rows of `length` tokens, lowered for
    `devices` GPUs of `target` split as `mesh` splits them, as their programs are compiled, its parameters
    placed as a run's layout places them (`test_each_..._explicit_region`'s contexts), under
    'tensorfloat32'."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from kernel_compile import compiling_for

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.training import Layout

    built = mesh.build(compile_only_gpus(target, devices))
    whole = NamedSharding(built, P())
    ids = jax.ShapeDtypeStruct((4, length), jnp.int32, sharding=whole)
    drawn = jax.eval_shape(model.init, jax.random.key(0), ids)
    tree = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=whole),
                        nn.unbox(drawn))
    rest = {name: value for name, value in tree.items() if name != "params"}

    def loss(params, rest, ids):
        return jnp.mean(jnp.asarray(model.apply({**rest, "params": params}, ids, train=True), jnp.float32))

    with (compiling_for(target, built), nn.logical_axis_rules(DEFAULT_RULES), boxed(boxed_axes(drawn)),
          placing(Layout(min_shard=1)), jax.default_matmul_precision("tensorfloat32")):
        return jax.jit(jax.value_and_grad(loss)).trace(tree["params"], rest, ids).lower()


def tensor_types(values) -> tuple:
    """Each of a lowered operation's operands or results `values` as its MLIR tensor type."""
    from jax.extend.mlir import ir

    return tuple(ir.RankedTensorType(value.type) for value in values)


def test_a_frontier_step_lowered_for_gpus_holds_none_of_the_known_cliffs():
    """A bf16 frontier decoder's training step under 'tensorfloat32', lowered for four H100s split by experts
    and weights, as their programs are compiled, holds none of the performance cliffs a whole-model profile
    found: its vocabulary head multiplies bf16 operands into fp32 sums, forward and back, never states
    widened to an fp32 product (row 16615); every expert exchange cuts its runs into more updates than the
    shards, so the collective fills the GPU's multiprocessors, and moves back over its own runs, no
    all-to-all of their offsets; no reordering of the experts' rows scatters back with atomic adds, a
    scatter onto as many rows as it scatters (row 16616); the slots sort by expert under an unsigned key,
    a radix sort's, never a signed 16-bit one's bitonic network (row 16639); and each expert bank's gradient
    sums across its shards in bf16, the dtype its dispatch reads the bank in, as a dense kernel's does,
    never widened to fp32 for its derivative, twice the bytes over the wire (row 16705)."""
    from jax.extend.mlir import ir

    from dew.nn.kernels.lowered import read_operations
    from dew.training import MeshSpec

    lowered = lowered_step(frontier(1, 1, 1, dtype="bfloat16"), "sm90", 4, MeshSpec(expert=2, fsdp=2))

    def read(operation):
        # A product of the vocabulary head's table or forming its gradient, an exchange's offsets (one an
        # update), an all-to-all, and a scatter of floats onto as many rows as it scatters.
        name = operation.name
        if name == "stablehlo.dot_general":
            shaped = tensor_types([*operation.operands, *operation.results])
            if any(tuple(typed.shape) in ((VOCAB, WIDTH), (WIDTH, VOCAB)) for typed in shaped):
                return "head", tuple(str(typed.element_type) for typed in shaped[:2]), tuple(
                    tuple(typed.shape) for typed in shaped)
        if name == "stablehlo.custom_call" and ir.StringAttr(
                operation.attributes["call_target_name"]).value == "ragged_all_to_all":
            return "exchange", tensor_types(operation.operands)[2].shape[0], None
        if name == "stablehlo.all_to_all":
            return "all-to-all", None, None
        if name == "stablehlo.sort":
            return "sort", str(tensor_types(operation.operands)[0].element_type), None
        if name == "stablehlo.scatter" and not ir.BoolAttr(operation.attributes["unique_indices"]).value:
            target, *_, updates = tensor_types(operation.operands)
            if isinstance(target.element_type, ir.FloatType) and target.shape == updates.shape:
                return "permuted back", tuple(updates.shape), None
        if name == "stablehlo.reduce_scatter":
            (summed,) = tensor_types(operation.operands)
            if len(summed.shape) == 3:
                # An expert bank's gradient, `[experts, in, out]`, summed onto its shards.
                return "bank gradient", str(summed.element_type), tuple(summed.shape)
        return None

    found = read_operations(lowered, read)
    heads = [(dtypes, shapes) for kind, dtypes, shapes in found if kind == "head"]
    assert heads and {dtypes for dtypes, _ in heads} == {("bf16", "bf16")}, heads
    updates = [count for kind, count, _ in found if kind == "exchange"]
    assert updates and all(count > 2 for count in updates), found
    assert not [each for each in found if each[0] in ("all-to-all", "permuted back")], found
    keys = {key for kind, key, _ in found if kind == "sort"}
    assert "ui16" in keys and "i16" not in keys, keys
    banks = [(dtype, shape) for kind, dtype, shape in found if kind == "bank gradient"]
    assert banks and {dtype for dtype, _ in banks} == {"bf16"}, banks


RUNS = 72
"""Runs a query past what a GPU walk holds in registers (`attention_mosaic_program.streamed_runs`): a QSA
query's 71 windows and its own run."""


def test_a_qsa_decoder_selecting_more_runs_than_a_walk_holds_hands_its_kernels_their_keys_bits():
    """A bf16 decoder of one QSA attention layer that keeps 71 windows a query, 72 runs with the query's own,
    more than a GPU walk holds in registers: its training step lowered for an H100 builds the runs' keys'
    bits under a bitwise-or scatter (`attention.key_bits`) and hands its attention kernels those bits, never
    the runs' bounds, which a walk would stream from memory every step, forward and back (row 16618)."""
    from dew.nn.kernels.lowered import kernel_calls, read_operations
    from dew.training import MeshSpec

    keys = 256
    selecting = {**QSA, "indexer_budget": QSA["indexer_compress_ratio"] * (RUNS - 1)}
    attention = {"full_attention": {"mixer": {"class": "qsa_attention", "fields": selecting}}}
    model = CausalTransformer(**{**SHAPE, "max_seq_len": keys, "dtype": "bfloat16"}, num_layers=1,
                              layer_types=("full_attention",), kinds=attention)
    lowered = lowered_step(model, "sm90", 1, MeshSpec(), keys)

    def ored(operation):
        # A scatter of unsigned words whose update ors each into its place.
        if operation.name != "stablehlo.scatter":
            return None
        update = [inner.operation.name for block in operation.regions[0].blocks for inner in block.operations]
        return str(tensor_types(operation.operands)[0].element_type), "stablehlo.or" in update

    assert ("ui32", True) in read_operations(lowered, ored), read_operations(lowered, ored)
    kernels = [call for call in kernel_calls(lowered) if call.kind == "mosaic_gpu"]
    bounded = [(call.name, shape) for call in kernels for shape, kind in call.signature[0]
               if kind == "i32" and RUNS in shape]
    assert kernels and not bounded, (len(kernels), bounded)


def explicit_cases() -> dict[str, dict]:
    """Every registered mixer's decoder (`dew.registry.mixers`, its fields `KIND_FIELDS`'), each expert
    dispatch on a mesh splitting experts, each attention arm, and the frontier decoder itself."""
    from dew.registry import mixers

    cases: dict[str, dict] = {}
    for kind in sorted(mixers.paths):
        fields, overrides = KIND_FIELDS.get(kind, ({}, {}))
        cases[kind] = {"model": {"mixer": mixers.build(kind, **fields), **overrides}}
    for dispatch in ("global", "exchange"):
        cases[f"experts {dispatch}"] = {"model": {"mixture": Mixture(experts=4, top_k=2, dispatch=dispatch)},
                                        "mesh": {"expert": 2, "fsdp": 2}}
    # cuDNN's arm lowers only where a cuDNN library loads, which a CPU's tier does not.
    for arm in ("template", "xla", "reference"):
        cases[f"attention {arm}"] = {"model": {"dtype": "bfloat16"}, "chosen": {"attention": arm}}
    cases["frontier"] = {"frontier": True}
    return cases


EXPLICIT = explicit_cases()


@pytest.mark.parametrize("case", sorted(EXPLICIT))
def test_each_mixer_dispatch_and_arm_traces_inside_a_gathered_loops_explicit_region(case):
    """A training step of a two-layer decoder looped twice over both layers, gathered (`Loop.gathered`: its
    passes read each weight gathered once, inside a region where every mesh axis is Explicit and the copies'
    gradients stay reduced over fsdp), traced for an assumed H100 with its parameters placed as a run's
    layout places them and its program rewritten into Dew's kernels as the compile point rewrites it
    (`dew.algebra.rewritten`): it traces, and its passes read the weights gathered."""
    from dew.algebra.program import rewritten
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import generation
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.programs import equations
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.training import Layout, MeshSpec

    stated = EXPLICIT[case]
    if stated.get("frontier"):
        model = frontier(1, 1, 1, gathered=True)
    else:
        model = CausalTransformer(**{**SHAPE, "num_layers": 2, **stated["model"],
                                     "loop": Loop(2, layers=(0, 2), gathered=True)})
    mesh = MeshSpec(**stated.get("mesh", {"fsdp": 4})).build(compile_only_gpus("sm90", 4)).abstract_mesh
    ids = jax.ShapeDtypeStruct((4, SEQ), jnp.int32)
    drawn = jax.eval_shape(model.init, jax.random.key(0), ids)
    tree = nn.unbox(drawn)
    rest = {name: value for name, value in tree.items() if name != "params"}

    def loss(params, rest, ids):
        return jnp.mean(jnp.asarray(model.apply({**rest, "params": params}, ids, train=True), jnp.float32))

    contexts = (jax.sharding.use_abstract_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES),
                boxed(boxed_axes(drawn)), placing(Layout(min_shard=1)), generation.assumed("sm90"),
                generation.chosen(**stated.get("chosen", {})))
    with contextlib.ExitStack() as stack:
        for context in contexts:
            stack.enter_context(context)
        program = jax.jit(rewritten(jax.grad(loss), kernels=True)).trace(tree["params"], rest, ids).jaxpr
    gathered = [equation for equation in equations(program.jaxpr) if equation.primitive.name == "all_gather"]
    assert gathered, case
