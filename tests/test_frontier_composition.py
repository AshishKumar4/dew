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
import dataclasses
import functools
import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from recording import RecordingTracker
from test_confidence_exit import _perturbed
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


def looped(block: tuple[int, int], *, gathered: bool, recomputed: bool = False) -> Loop:
    """Four passes of `block`, the first two backpropagated, their count spread over a run's steps, each
    pass reading the earlier passes' residuals block by block (`ResidualReads`), its routers changing by
    pass (`Loop.router_deltas`), each pass recomputed in its backward where `recomputed` (`Loop.remat`)."""
    reads = ResidualReads(block_size=4, read_at=TimeReads(knots=3, anchor_shift=True, shortcut=True),
                          adapter_rank=4, step_gate=True, memory_lanes=4)
    return Loop(4, layers=block, step_norm=False, backprop_steps=2, exits=False, sampler="spread",
                rule=reads, gathered=gathered, router_deltas=True, remat=recomputed)


EXPERTS = Mixture(experts=4, top_k=2)
"""The frontier's routed experts, four a layer, two a token."""


def frontier(prelude: int, block: int, coda: int, *, gathered: bool = False, recomputed: bool = False,
             kinds: dict = HYBRID, **shape) -> CausalTransformer:
    """The composed decoder over `prelude`, `block` and `coda` periods of `PERIOD`, its block looped (its
    passes recomputed where `recomputed`), its feed-forwards `EXPERTS`' routed experts, its mixers `kinds`,
    `shape` over `SHAPE`."""
    layers = 4 * (prelude + block + coda)
    lookup = Engram(layer_ids=(2,), num_embeddings=(), max_ngram_size=3, vocab_size=VOCAB, n_heads=2,
                    head_dim=8, compressed_vocab_size=VOCAB)
    return CausalTransformer(**{**SHAPE, **shape}, num_layers=layers, layer_types=PERIOD * (layers // 4),
                             kinds=kinds, mixture=EXPERTS, engram=lookup,
                             hyper_connections=HyperConnections(),
                             loop=looped((4 * prelude, 4 * (prelude + block)), gathered=gathered,
                                         recomputed=recomputed))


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
    resumed third step computes what a run that never stopped computes, the first run trained on from its
    own state, its parameters and its loss (its programs its own, as a third run's compiled anew were). The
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
        return trainer, trainer.fit(data, steps=steps, log_every=1, eval_every=1, **fit)

    first, resumed = RecordingTracker(), RecordingTracker()
    trainer, state = run(2, first, tmp_path)
    assert int(state.step) == 2 and Checkpoints(str(tmp_path)).latest == 2
    _, later = run(3, resumed, tmp_path, resume="require")
    # The run that never stopped: the first trained on from the state it holds.
    unbroken = trainer.fit(data, state=state, steps=3, log_every=1, eval_every=1)
    assert int(later.step) == 3 == int(unbroken.step)

    def logged(tracker, name):
        return {step: scalars[name] for step, scalars in tracker.scalars if name in scalars}

    trained, scored = logged(first, "train/loss"), logged(first, "val/loss")
    assert sorted(trained) == [1, 2, 3] and sorted(scored) == [1, 2, 3], first.scalars
    assert sorted(logged(resumed, "train/loss")) == [3] and 3 in logged(resumed, "val/loss"), resumed.scalars
    values = [*trained.values(), *scored.values(), *logged(resumed, "val/loss").values()]
    assert all(np.isfinite(value) for value in values), values
    assert logged(resumed, "train/loss")[3] == trained[3]
    assert logged(resumed, "val/loss")[3] == scored[3]
    same = jax.tree.map(lambda one, other: bool(np.array_equal(one, other)), *jax.device_get(
        (later.variables["params"], unbroken.variables["params"])))
    assert all(jax.tree.leaves(same))


@pytest.mark.mesh(devices=8)
def test_a_scanned_frontier_steps_every_parameter_by_a_finite_nonzero_gradient():
    """Every parameter of the composed decoder takes a finite, nonzero gradient of its objective's loss
    on eight devices that split every weight, its block's later passes each one scan of their sub-blocks
    (`spanned.spanned_run`), its first pass's among them, each pass recomputed in its backward (`Loop.remat`)
    under a save list whose spans' reverses recompute each sub-block outside it (`RematPolicy.spanned_local`).
    Its routers' rows of change by
    pass (`Loop.router_deltas`) take theirs from the walk's prediction alone, which that reverse, recomputing
    its sub-blocks outside the pass's router weights, left at zero (its refinement term's query, which
    evaluates the block apart, trained them all the same; a span keeping its sub-blocks' pullbacks from its
    forward differentiated them under the weights).
    The objective is the one such a loop trains under: its prediction and its refinement term, whose query
    at each row's drawn time and step length reads every knot's rows (`TimeReads.shortcut`'s jumps among
    them), where the walk alone reads those at its backpropagated passes' times; each row of its memory's
    update tables, a knot's, trains where an evaluation that reads the memory applies its update there (a
    pass, the query), none at a step's length (row 17067)."""
    from flax.traverse_util import flatten_dict
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.mesh import DEFAULT_RULES
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.objectives.base import Step
    from dew.objectives.lm import LMObjective
    from dew.objectives.refinement import RefinementLoss
    from dew.training import Layout, MeshSpec

    model = frontier(1, 1, 1, recomputed=True,
                     remat=dataclasses.replace(REMAT_POLICIES["minimal"], spanned_local=True))
    predicting, objective = LMObjective(model, SEQ), LMObjective(model, SEQ, refinement=RefinementLoss(0.5))
    batch = token_rows(VOCAB, ROWS, SEQ + 1)
    drawn = model.init(jax.random.key(0), jnp.asarray(batch["text"][:, :SEQ]))
    mesh = MeshSpec(fsdp=8).build()
    whole = NamedSharding(mesh, P())
    # Every weight moved off its initialization, where a branch initialized to zero (a read's adapter, its
    # gates) leaves the leaves behind it no gradient: a step at a generic point, as a run's after its first.
    variables, batch = jax.device_put((_perturbed(nn.unbox(drawn), jax.random.key(17044)), batch), whole)
    rest = {name: tree for name, tree in variables.items() if name != "params"}
    step = Step(step=jnp.int32(0), key=jax.random.key(1), ema=None)

    def gradient(objective):
        def loss(params):
            return objective.reduce_loss(objective.loss({**rest, "params": params}, batch, step)[0])[0]
        return jax.grad(loss)

    with (jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), boxed(boxed_axes(drawn)),
          placing(Layout(min_shard=1))):
        predicted, gradients = map(flatten_dict, jax.device_get(jax.jit(
            lambda params: (gradient(predicting)(params), gradient(objective)(params)))(variables["params"])))
    deltas = {"/".join(path): bool(np.any(leaf))
              for path, leaf in predicted.items() if path[-1] == "pass_delta"}
    assert deltas and all(deltas.values()), deltas
    # Each leaf by its whole path, each row of a memory's update tables its own (`CrossPassMemory`: a row the
    # pass that applies its update reads, row 17067), so no leaf of one bank stands for another's of its name
    # (row 17187: a prelude layer's moved leaf stood for a loop's or a coda's). A QSA indexer's weights choose
    # its keys alone, which no derivative reads, and no loss of the objective's trains them
    # (`IndexerTraining` takes an MLA indexer or MSA's selection): every other leaf takes one.
    unmoved = sorted("/".join(path) for path, leaf in gradients.items()
                     if "indexer" not in path and not np.any(leaf))
    infinite = sorted("/".join(path) for path, leaf in gradients.items() if not np.isfinite(leaf).all())
    assert not unmoved and not infinite, f"unmoved {unmoved}, infinite {infinite}"


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("accumulation", [1, 2], ids=["gathered", "handed"])
def test_a_bf16_frontier_steps_through_a_compute_copy_of_each_matrix_it_reads_narrow(accumulation,
                                                                                    monkeypatch):
    """A bf16 frontier decoder over fp32 masters, its weights split eight ways and its loop gathered, its
    copies on, steps through a compute copy of each matrix it reads narrow, wherever it reads it: its
    experts' banks, which their dispatch reads in a per-shard map behind its own derivative, and its looped
    block's matrices, which each pass reads again, gathered once a step or handed once a window of two
    microbatches (its stacked copies then in the compute dtype); none of what its forward reads as stored (a
    norm's scale, a delta net's `A_log`, `dt_bias` and convolution). Its loss is finite (row 16708: the loop's
    and the dispatch's matrices took no copy, cast at every read, every step). It takes the library's CPU
    arithmetic, as the lifecycle's gathered run does, for the reason that test states."""
    from dew.nn.kernels.generation import chosen
    from dew.nn.protocols import GATHERED_COPY
    from dew.training import MeshSpec
    from dew.training.narrow import held_copies

    monkeypatch.setenv(precision.WIDE_CPU_ARITHMETIC, "0")
    model = frontier(1, 1, 1, gathered=True, dtype="bfloat16")
    batch = token_rows(VOCAB, ROWS, SEQ + 1)
    with chosen(narrow_copies="on"):
        trainer = trainer_of(model, MeshSpec(fsdp=8), steps=1, accumulation=accumulation)
        state = trainer.initial_state()
        stepped, loss, *_ = trainer.compile(state, batch)(state, batch)
    assert np.isfinite(np.asarray(loss)), loss
    copies = held_copies(stepped.compute)
    handed = {tuple(key.key for key in path): leaf.dtype for path, leaf in
              jax.tree_util.tree_flatten_with_path(stepped.compute.get(GATHERED_COPY, {}))[0]}
    leaves = {tuple(key.key for key in path): leaf
              for path, leaf in jax.tree_util.tree_flatten_with_path(stepped.variables["params"])[0]}
    banks = [path for path, leaf in leaves.items() if "experts" in path and leaf.ndim == 3]
    block = [path for path in leaves if path[0] in {f"layers_{index}" for index in range(4, 8)}
             and path[-2] in ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")]
    assert banks and block, sorted(leaves)
    # Each read through a copy, a handed matrix's its stack alone (`forward_copies`), held once.
    uncopied = [path for path in (*banks, *block) if handed.get(path, copies.get(path)) != jnp.bfloat16]
    assert not uncopied, uncopied
    assert not set(handed) & set(copies), sorted(set(handed) & set(copies))
    stored = [path for path in copies if path[-1] in ("scale", "A_log", "dt_bias") or "conv1d" in path]
    assert not stored, stored
    assert (accumulation > 1) == bool(set(block) & set(handed)), sorted(handed)


def lowered_step(model, target: str, devices: int, mesh, length: int = SEQ, *,
                 jit=jax.jit) -> jax.stages.Lowered:
    """`model`'s training step, its loss's value and gradient over four rows of `length` tokens, traced by
    `jit` and lowered for `devices` GPUs of `target` split as `mesh` splits them, as their programs are
    compiled (`_stepping`)."""
    with _stepping(model, target, devices, mesh, length) as (step, operands):
        return jit(step).trace(*operands).lower()


@contextlib.contextmanager
def _stepping(model, target: str, devices: int, mesh, length: int):
    """`model`'s training step, its loss's value and gradient over four rows of `length` tokens, and its
    operands, for `devices` GPUs of `target` split as `mesh` splits them, its parameters placed as a run's
    layout places them (`test_each_..._explicit_region`'s contexts), under 'tensorfloat32', within the
    contexts it is traced and lowered in."""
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
        yield jax.value_and_grad(loss), (tree["params"], rest, ids)


def test_a_frontier_step_lowered_for_gpus_holds_none_of_the_known_cliffs():
    """A bf16 frontier decoder's training step under 'tensorfloat32', lowered for four H100s split by experts
    and weights, as their programs are compiled, holds none of the performance cliffs a whole-model profile
    found: its vocabulary head multiplies bf16 operands into fp32 sums, forward and back, never states
    widened to an fp32 product (row 16615); every expert exchange cuts its runs into more updates than the
    shards, so the collective fills the GPU's multiprocessors, and moves back over its own runs, no
    all-to-all of their offsets; no reordering of the experts' rows scatters back with atomic adds, a
    scatter onto as many rows as it scatters (row 16616); the slots sort by expert under an unsigned key,
    a radix sort's, never a signed 16-bit one's bitonic network (row 16639); each device holds its experts
    whole, the four split over the expert and weight axes together, so no expert bank's gradient is summed
    onto shards across the wire, where a bank split within its experts reduce-scattered it (rows 16442,
    16509; in bf16 there, never widened to fp32, row 16705); and every expert MLP's route is decided, never
    refused unpriced (row 16713): apart, as no launch takes its pair."""
    from moe_support import exchange_read

    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import read_operations, typed
    from dew.training import MeshSpec

    with generation.routes() as routes:
        lowered = lowered_step(frontier(1, 1, 1, dtype="bfloat16"), "sm90", 4, MeshSpec(expert=2, fsdp=2))
    # The step's own routes: its variables' shapes are drawn on the host first, which runs no kernel.
    experts = [route for route in routes if route.choice == "gated_mlp" and route.target == "sm90"
               and route.site.endswith(":fuses_grouped")]
    assert experts and not [route for route in experts if route.refusal is not None], experts

    def read(operation):
        # A product of the vocabulary head's table or forming its gradient, an expert bank's gradient summed
        # onto its shards, and the experts' exchange's operations (`exchange_read`).
        if operation.name == "stablehlo.dot_general":
            arrays = typed([*operation.operands, *operation.results])
            if any(shape in ((VOCAB, WIDTH), (WIDTH, VOCAB)) for shape, _ in arrays):
                return "head", tuple(kind for _, kind in arrays[:2])
        if operation.name == "stablehlo.reduce_scatter":
            ((shape, kind),) = typed(operation.operands)
            if len(shape) == 3:
                # An expert bank's gradient, `[experts, in, out]`, summed onto its shards.
                return "bank gradient", kind, shape
        return exchange_read(operation)

    found = read_operations(lowered, read)
    heads = {entry[1] for entry in found if entry[0] == "head"}
    assert heads == {("bf16", "bf16")}, heads
    updates = [entry[1] for entry in found if entry[0] == "exchange"]
    assert updates and all(count > 2 for count in updates), found
    # No all-to-all, and no permutation of float rows scattered back with atomic adds.
    permuted = [entry for entry in found
                if entry[0] == "float scatter" and entry[1] == entry[2] and not entry[3]]
    assert not permuted and not [entry for entry in found if entry[0] == "all-to-all"], found
    keys = {entry[1] for entry in found if entry[0] == "sort"}
    assert "ui16" in keys and "i16" not in keys, keys
    banks = [(entry[1], entry[2]) for entry in found if entry[0] == "bank gradient"]
    assert not banks, banks


def norm_reverses_streams_read(lowered: jax.stages.Lowered, streams: int) -> list[tuple[int, float]]:
    """Each collapsed norm reverse's call in `lowered`'s StableHLO (`rms_norm_backward`'s launch reading each
    row's `streams` weights) the step reaches, each lowered once with the times a step runs it
    (`lowered.kernel_launches`: a function every layer calls, once a call), as a device's typed operands
    state it: how many arrays of its streams' layout (the rows' streams laid side by side, its cotangent's
    own) it reads. Its streams themselves, one; the residual streams' cotangent its hook adds to its own,
    another: one the call left to an add outside it reads none beside them."""
    from dew.nn.kernels.lowered import kernel_launches

    found = []
    for call, times in kernel_launches(lowered):
        operands, results = call.signature
        laid = max((shape for shape, _ in results), key=math.prod, default=())
        if (call.name.startswith("rms_norm_backward") and laid
                and (laid[0], streams) in {shape for shape, _ in operands}):
            found.append((sum(shape == laid for shape, _ in operands), times))
    return found


def test_a_frontier_steps_read_norms_reverse_with_their_streams_cotangent_sum_in_their_launch():
    """The frontier decoder in bf16, its training step through its compile point (`dew.jit`, the algebra
    pass's `hooked.written`) for four compile-only B200s under fully sharded weights: each
    hyper-connection read's norm (`norm_swiglu.collapsed_rms_norm`) reverses with the residual streams'
    cotangent added to its own in its launch's hook, a stream's tile each, so in its lowered program every
    collapsed norm reverse's call reads that cotangent beside its streams (`norm_reverses_streams_read`),
    none leaving the `[t, streams, width]` add after it (sm103's largest boundary row: an add and convert
    after each read norm's reverse), one norm's as another's; as `jax.jit` traces the step, each reads its
    streams alone, the add XLA's after it. The two launch as many, site for site: a norm whose reverse the
    pass left to XLA's operations would launch none."""
    import dew
    from dew.training import MeshSpec

    model, mesh = frontier(1, 1, 1, dtype="bfloat16"), MeshSpec(fsdp=4)
    streams = model.hyper_connections.hc_mult
    written = norm_reverses_streams_read(lowered_step(model, "sm100", 4, mesh), streams)
    rewritten = norm_reverses_streams_read(lowered_step(model, "sm100", 4, mesh, jit=dew.jit), streams)
    assert written and {reads for reads, _ in written} == {1}, written
    assert rewritten and min(reads for reads, _ in rewritten) >= 2, (rewritten, written)
    assert sum(times for _, times in rewritten) == sum(times for _, times in written), (rewritten, written)


def test_a_frontier_step_compiled_for_eight_sm103_gpus_takes_every_route_it_prices():
    """The frontier decoder in bf16 at a release's head widths, its training step
    compiled as a run compiles it before it starts (`compile_ahead`) for eight
    compile-only sm103 GPUs under fully sharded weights, its loop gathered in a manual region: it compiles,
    no value made concrete where a compile-only device runs nothing (a fused GEMM's filled operand in a
    manual region on a compile-only client); and every route takes the kernel its target prefers
    (`Route.kernel == Route.preferred`), none generic for a refusal no one named, but a derivative handed to
    the ordinary products and the grouped hooks Rime's GEMMs do not take yet (row 19967). Its experts'
    exchange and scatter cliffs are the H100 step's, which lowers its dispatch alike
    (`test_a_frontier_step_lowered_for_gpus_holds_none_of_the_known_cliffs`)."""
    from dew.nn.kernels.generation import compile_only_gpus, routes
    from dew.training import MeshSpec
    from dew.training.ahead import compile_ahead

    # A release's widths: attention heads 256 wide, a quarter turned, the indexer's 64-wide heads
    # turned by the layer's own tables over as many dims (`rope.rotate`); the gated delta nets' heads 128
    # wide, their short conv's normalised pieces too.
    indexed = {"mixer": {"class": "qsa_attention", "fields": {**QSA, "indexer_head_dim": 64}}}
    delta = {"mixer": {"class": "gated_delta_net", "fields": {
        **GATED_DELTA, "linear_key_head_dim": 128, "linear_value_head_dim": 128}}}
    model = frontier(1, 1, 1, gathered=True, kinds={"linear_attention": delta, "full_attention": indexed},
                     dtype="bfloat16", head_dim=256, partial_rotary_factor=0.25,
                     partial_rotary_type="default")
    trainer = trainer_of(model, MeshSpec(fsdp=8).build(compile_only_gpus("sm103", 8, 2**36)), steps=4)
    with routes() as taken:
        ahead = compile_ahead(trainer, token_rows(VOCAB, ROWS, SEQ + 1))
    assert ahead.starts
    # A reverse pass's derivative products Rime's GEMMs hand to the ordinary ones are the selector's by design
    # (a handoff); its grouped products whose hooks Rime's element programs do not say (a side read over whole
    # columns) are XLA's, refused under that code alone, until those programs say them (row 19967). The rest
    # of its grouped products are Rime's.
    generic = [(route.site, route.kernel, route.preferred, route.refusal) for route in taken
               if route.target == "sm103" and route.kernel != route.preferred
               and (route.refusal is None or route.refusal.kind != "handoff")
               and not (route.choice == "grouped_matmul" and route.refusal.code == "program")]
    assert taken and not generic, generic
    assert any(route.choice == "grouped_matmul" and route.kernel == "rime" for route in taken
               if route.target == "sm103"), taken


RUNS = 72
"""Runs a query past what a GPU walk holds in registers: a QSA query's 71 windows and its own run."""


def test_a_qsa_decoder_selecting_more_runs_than_a_walk_holds_hands_its_kernels_their_keys_bits():
    """A bf16 decoder of one QSA attention layer that keeps 71 windows a query, 72 runs with the query's own,
    more than a GPU walk holds in registers: its training step lowered for an H100 packs its selection's
    keys as bits with no runs (`selected_bits`; no bitwise-or scatter of runs into words, row 16707) and
    hands its attention kernels those bits as it writes them (`key_words`, `KeyBits.bounded`: no pad or
    clip of them between), a word to 32 keys of each query, never runs' bounds, which a walk would stream
    from memory every step, forward and back (row 16618). Compiled, the step runs Rime's attention kernels
    forward, delta and back, each its ABI's operands: a word past the keys, and an f32 cotangent of a bf16
    call's output, each failed it, and XLA inlined each launch's composite (a 32K-key B300 step's attention
    looped over its key blocks in XLA's fusions)."""
    from dew.nn.attention_masks import key_words
    from dew.nn.kernels.lowered import kernel_calls, read_operations, typed
    from dew.nn.kernels.templates import assembled
    from dew.training import MeshSpec

    keys = 256
    selecting = {**QSA, "indexer_budget": QSA["indexer_compress_ratio"] * (RUNS - 1)}
    attention = {"full_attention": {"mixer": {"class": "qsa_attention", "fields": selecting}}}
    model = CausalTransformer(**{**SHAPE, "max_seq_len": keys, "dtype": "bfloat16"}, num_layers=1,
                              layer_types=("full_attention",), kinds=attention)
    with _stepping(model, "sm90", 1, MeshSpec(), keys) as (step, operands):
        lowered = jax.jit(step).trace(*operands).lower()
        compiled = lowered.compile()

    def ored(operation):
        # A scatter of unsigned words whose update ors each into its place.
        if operation.name != "stablehlo.scatter":
            return None
        update = [inner.operation.name for block in operation.regions[0].blocks for inner in block.operations]
        return typed(operation.operands)[0][1], "stablehlo.or" in update

    assert ("ui32", True) not in read_operations(lowered, ored), read_operations(lowered, ored)
    # Rime's attention launches, forward and back (`rime.attention`'s directions), each reading the keys'
    # bits, `[B, W, Q]` words of 32 keys over every key (`attention_masks.key_words`), and none the runs'
    # bounds.
    attending = [call for call in kernel_calls(lowered) if call.kind == "rime" and call.name == "attention"]
    forward, backward = ([call for call in attending if f'direction = "{direction}"' in call.config]
                         for direction in ("forward", "backward"))
    launches = forward + backward
    bits = ((4, key_words(keys), keys), "i32")

    def rewritten(operation):
        # A pass over a value of the bits' shape: a pad growing it, or an and narrowing it (`clipped_bits`).
        if operation.name not in ("stablehlo.pad", "stablehlo.and"):
            return None
        (shape, _), source = typed(operation.results)[0], typed(operation.operands)[0]
        grown = operation.name == "stablehlo.and" or source[0] != shape
        return shape if shape == bits[0] and grown else None

    passes = read_operations(lowered, rewritten)
    unread = [call.name for call in launches if bits not in call.signature[0]]
    bounded = [(call.name, shape) for call in launches for shape, kind in call.signature[0]
               if kind == "i32" and RUNS in shape]
    assert forward and backward and not unread and not bounded, ([call.name for call in launches], unread,
                                                                 bounded)
    assert not passes, passes
    kernels = [binary.kernel for binary in assembled.binaries(compiled)]
    assert all(any(name.startswith(f"rime_s4_attn_{direction}") for name in kernels)
               for direction in ("fwd", "delta", "bwd")), kernels


def test_a_qsa_decoders_step_states_its_attentions_work_at_the_keys_its_selection_keeps():
    """A bf16 decoder of one QSA attention layer, its training step lowered for a B300 (sm103): each of
    Rime's attention launches states its work (`common.Work`, which MFU's FLOP count reads) bounded at the
    keys its selection lets a query read, its kept windows' and its unfinished prefix's (`QSA.kept_keys`, its
    bits' `KeyBits.reads`), of those its causality leaves it (`KeySpans.reached`); never every pair of the
    square, which its static mask, full over spans, leaves it, eight times its work at a release's budget."""
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.qsa import QSA as Spec
    from dew.training import MeshSpec

    keys, batch = 256, 4
    attention = {"full_attention": {"mixer": {"class": "qsa_attention", "fields": QSA}}}
    model = CausalTransformer(**{**SHAPE, "max_seq_len": keys, "dtype": "bfloat16"}, num_layers=1,
                              layer_types=("full_attention",), kinds=attention)
    lowered = lowered_step(model, "sm103", 1, MeshSpec(), keys)
    attending = [call for call in kernel_calls(lowered) if call.kind == "rime" and call.name == "attention"]
    stated = {direction: {call.flops for call in attending if f'direction = "{direction}"' in call.config}
              for direction in ("forward", "backward")}
    kept = Spec(**QSA).kept_keys
    # Two FLOPs a multiply-add over each row's (its batch's and heads') reached pairs; the forward one product
    # at the queries' width and one at the values', the backward two of each and the scores it recomputes.
    width = SHAPE["head_dim"]
    pairs = 2.0 * batch * SHAPE["num_heads"] * sum(min(query + 1, kept) for query in range(keys))
    assert stated == {"forward": {pairs * 2 * width}, "backward": {pairs * 5 * width}}, (stated, pairs, kept)


@pytest.mark.parametrize(("window", "sinks"), [(None, False), (64, False), (64, True)],
                         ids=["documents", "window", "window and sinks"])
def test_a_causal_call_over_spans_states_its_launches_work_within_its_causality_and_window(window, sinks):
    """A causal bf16 attention call whose spans narrow its keys (packed documents, a sliding window) on
    Rime's launches for a B300 (sm103), forward and back: each launch states its work (`common.Work`, which
    MFU's FLOP count reads) within the call's causality and window (`KeySpans.reached` and `reads`), which
    its static mask, full over spans, does not state; never every pair of the square, twice a causal call's
    work and `S / W` times a windowed one's. A call with sinks takes its delta's products form, which
    recomputes the scores and `dP` over the same pairs."""
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_calls

    batch, length, heads, width = 2, 256, 4, 64
    narrowed = {"sliding_window": window} if window is not None else {}

    def attended(query, key, value, documents, logits):
        given = narrowed or {"segment_ids": documents}
        out = scaled_dot_product_attention(query, key, value, implementation="rime", causal=True,
                                           sinks=logits if sinks else None, **given)
        return jnp.sum(out.astype(jnp.float32))

    operands = [jax.ShapeDtypeStruct((batch, length, heads, width), jnp.bfloat16)] * 3
    documents = jax.ShapeDtypeStruct((batch, length), jnp.int32)
    logits = jax.ShapeDtypeStruct((heads,), jnp.float32)
    with generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]):
        lowered = jax.jit(jax.grad(attended, argnums=(0, 1, 2))).lower(*operands, documents, logits)
    attending = [call for call in kernel_calls(lowered) if call.kind == "rime" and call.name == "attention"]
    stated = {direction: {call.flops for call in attending if f'direction = "{direction}"' in call.config}
              for direction in ("forward", "delta", "backward")}
    # Two FLOPs a multiply-add over each row's (its batch's and heads') pairs within its causality and
    # window; the forward one product at the queries' width and one at the values', the backward two of each
    # and the scores it recomputes; the delta's output form none, its products form the forward's again.
    pairs = 2.0 * batch * heads * sum(min(query + 1, window or length) for query in range(length))
    assert stated == {"forward": {pairs * 2 * width}, "delta": {pairs * 2 * width if sinks else 0.0},
                      "backward": {pairs * 5 * width}}, (stated, pairs)


def test_a_release_qsa_layer_over_32k_keys_takes_every_route_an_sm103_gpu_prefers():
    """A bf16 decoder of one QSA attention layer at a release's widths (heads 256 wide, a quarter
    turned; four 128-wide indexer heads keeping 2048 keys a query in blocks of four), its training step over
    32768 keys lowered for a B300 (sm103): every route it prices, its attention's forward and back, its
    selection's top-k, takes the kernel its target prefers (`Route.kernel == Route.preferred`), none generic
    for a cap a launch's width or a selection's width named."""
    from dew.nn.kernels.generation import routes
    from dew.training import MeshSpec

    keys = 32768
    release = {"indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 2048,
               "indexer_compress_ratio": 4}
    attention = {"full_attention": {"mixer": {"class": "qsa_attention", "fields": release}}}
    model = CausalTransformer(**{**SHAPE, "max_seq_len": keys, "dtype": "bfloat16", "head_dim": 256,
                                 "partial_rotary_factor": 0.25, "partial_rotary_type": "default"},
                              num_layers=1, layer_types=("full_attention",), kinds=attention)
    with routes() as taken:
        lowered_step(model, "sm103", 1, MeshSpec(), keys)
    generic = [(route.site, route.kernel, route.preferred, route.refusal) for route in taken
               if route.target == "sm103" and route.kernel != route.preferred]
    assert any(route.choice == "attention" for route in taken) and not generic, (taken, generic)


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
    for arm in ("rime", "xla", "reference"):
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


def test_a_large_width_hybrid_looped_step_emits_no_singleton_scatter_or_scalar_adapted_walks():
    """Rows 18758 and 18759: a 2048-wide 4-layer 3:1 linear/sparse hybrid decoder with MoE, 4-stream
    gated hyper-connections, and 4-pass adapted `ResidualReads` compiled on `sm103` (`MeshSpec(fsdp=8)`)
    emits zero singleton-group `scatter-add` (`axes.at_rows`) kernels over wide `[T, 2048]` rows, zero slow
    scalar `mixed_anchored_adapted*` row/column walks, and zero register spills."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from kernel_compile import compiling_for, kernel_calls, lowered_for

    from dew.mesh import DEFAULT_RULES
    from dew.nn.hyper_connections import HyperConnections
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.templates import assembled, axes as side_axes
    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import Layout, MeshSpec

    # Direct singleton-group `axes.at_rows` backward witness (row 18758): G == 1 expands via
    # `broadcast_in_dim` whose transpose reduces in parallel without any scatter instruction.
    def singleton_loss(bias, grad_out, sizes):
        return jnp.sum(side_axes.at_rows(bias, (side_axes.GROUPS, "columns"), sizes, 8192) * grad_out)

    specs = (jax.ShapeDtypeStruct((1, 2048), jnp.float32),
             jax.ShapeDtypeStruct((8192, 2048), jnp.float32),
             jax.ShapeDtypeStruct((1,), jnp.int32))
    compiled_at = lowered_for(jax.grad(singleton_loss), specs, "sm103").compile()
    at_insts = list(hlo_instructions(compiled_at).values())
    assert any("reduce" in inst.op for inst in at_insts), at_insts
    assert not [inst for inst in at_insts if "scatter" in inst.op or "scatter" in inst.fused], at_insts

    built = MeshSpec(fsdp=8).build(compile_only_gpus("sm103", 8))
    gdn = {"linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
           "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4}
    qsa = {"indexer_n_heads": 8, "indexer_head_dim": 128, "indexer_budget": 512,
           "indexer_compress_ratio": 1}
    kinds = {
        "linear_attention": {"mixer": {"class": "gated_delta_net", "fields": gdn}},
        "full_attention": {"mixer": {"class": "qsa_attention", "fields": qsa}},
    }
    read_at = TimeReads(knots=2, anchor_shift=True, shortcut=False)
    rule = ResidualReads(
        block_size=2,
        read_at=read_at,
        previous_weight=0.0,
        adapter_rank=32,
        step_gate=False,
        memory_lanes=1,
        identity_keys=True,
        core_read=True,
    )
    seq_len, batch = 1024, 8
    model = CausalTransformer(
        vocab_size=4096,
        emb_features=2048,
        num_heads=16,
        num_kv_heads=2,
        head_dim=256,
        partial_rotary_factor=0.25,
        partial_rotary_type="default",
        mlp_features=512,
        max_seq_len=seq_len,
        dtype="bfloat16",
        num_layers=4,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        kinds=kinds,
        mixture=Mixture(experts=16, top_k=4, shared_features=512),
        hyper_connections=HyperConnections(hc_mult=4, hc_lowrank=320, head="gated"),
        pre_norms=False,
        final_norm=False,
        loop=Loop(steps=4, layers=(0, 4), step_norm=False, remat=True, backprop_steps=4,
                  gathered=False, exits=False, router_deltas=True, rule=rule, sampler="exp"),
    )
    whole = NamedSharding(built, P())
    row_sharded = NamedSharding(built, P("fsdp", None))
    ids = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32, sharding=row_sharded)
    seg = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32, sharding=row_sharded)
    pos = jax.ShapeDtypeStruct((batch, seq_len), jnp.int32, sharding=row_sharded)
    drawn = jax.eval_shape(model.init, jax.random.key(0), ids)
    tree = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=whole),
                        nn.unbox(drawn))
    rest = {name: value for name, value in tree.items() if name != "params"}

    def loss(params, rest, tok, s, po):
        out = model.apply({**rest, "params": params}, tok, train=True, segment_ids=s, positions=po)
        logits = out[0] if isinstance(out, tuple) else out
        return jnp.mean(jnp.asarray(logits, jnp.float32) ** 2)

    with (
        compiling_for("sm103", built),
        nn.logical_axis_rules(DEFAULT_RULES),
        boxed(boxed_axes(drawn)),
        placing(Layout(min_shard=1)),
        jax.default_matmul_precision("tensorfloat32"),
    ):
        lowered = jax.jit(jax.value_and_grad(loss)).trace(tree["params"], rest, ids, seg, pos).lower()
        launched_calls = kernel_calls(lowered, unrun=True)
        calls = {call.name.split("__")[0] for call in launched_calls}
        compiled = lowered.compile()
        bins = assembled.binaries(compiled)
    _assert_hybrid_looped_sm103_contracts(
        lowered, launched_calls, calls, compiled, bins, batch=batch, seq_len=seq_len, fsdp=8,
        knots=read_at.knots, rank=rule.adapter_rank, width=2048)


def _check_adapted_dots_and_launches(lowered, launched_calls, calls: set[str], *,
                                     local_rows: int, global_rows: int, knots: int, rank: int,
                                     width: int) -> None:
    """Verify forward/reverse adapted ResidualReads contractions and per-shard launches (Rime's GEMMs)."""
    import math

    from dew.nn.kernels.lowered import read_operations, typed

    valid_rows = (local_rows, global_rows)
    depth = knots * rank
    dots = read_operations(
        lowered,
        lambda op: (typed(op.operands), typed(op.results)) if op.name == "stablehlo.dot_general" else None,
    )

    def _is_low(sh: tuple[int, ...], dt: str) -> bool:
        return dt == "bf16" and (
            (len(sh) >= 3 and sh[-2:] == (knots, rank) and math.prod(sh[:-2]) in valid_rows)
            or (len(sh) >= 2 and sh[-1] == depth and math.prod(sh[:-1]) in valid_rows)
            or (len(sh) == 2 and sh[0] == depth and sh[1] in valid_rows))

    def _is_b(sh: tuple[int, ...]) -> bool:
        return sh[-2:] in ((depth, width), (width, depth)) or sh[-3:] == (knots, rank, width)

    def _is_a_grad(ops: Sequence[tuple[tuple[int, ...], str]],
                   res: Sequence[tuple[tuple[int, ...], str]]) -> bool:
        """Unambiguous 3D `dA` `dot_general` (`normed [T, width]` x `d_low [T, knots, rank]` -> 3D
        permutation of `(knots, width, rank)`), mathematically disjoint from 2D `dB` `grouped_tgmm`."""
        a_shapes = ((knots, width, rank), (width, knots, rank), (knots, rank, width))
        if not any(sh in a_shapes for sh, _ in res):
            return False
        x_rows = {math.prod(sh[:-1]) for sh, dt in ops
                  if dt == "bf16" and len(sh) >= 2 and 0 < math.prod(sh[:-1]) <= local_rows
                  and sh[-1] == width}
        low_rows = {math.prod(sh[:-2]) for sh, dt in ops
                    if dt == "bf16" and len(sh) >= 3 and sh[-2:] == (knots, rank)}
        return bool(x_rows & low_rows)

    def _is_b_grad(ops: Sequence[tuple[tuple[int, ...], str]],
                   res: Sequence[tuple[tuple[int, ...], str]]) -> bool:
        """Unambiguous 2D `dB` contraction (`low [local_rows, depth]` x `d_out [local_rows, width]` ->
        `[(1,) depth, width]`), mathematically disjoint from 3D `dA`."""
        return (any(sh[-2:] in ((depth, width), (width, depth)) for sh, _ in res)
                and any(dt == "bf16" and len(sh) >= 2 and sh[-1] == depth
                        and math.prod(sh[:-1]) in valid_rows for sh, dt in ops)
                and any(dt == "bf16" and len(sh) >= 2 and math.prod(sh[:-1]) in valid_rows
                        and sh[-1] == width for sh, dt in ops))

    gmm = [c for c in launched_calls if c.kind == "rime" and c.name in ("gemm", "grouped_gmm")]
    tgmm = [c for c in launched_calls if c.kind == "rime" and c.name == "grouped_tgmm"]
    fwd_a = any(any(sh == (knots, width, rank) and dt == "bf16" for sh, dt in ops)
                and any(math.prod(sh[:-1]) in valid_rows and sh[-1] == width and dt == "bf16"
                        for sh, dt in ops) for ops, _ in dots)
    fwd_b = (any(any(_is_b(sh) and dt == "bf16" for sh, dt in ops)
                 and any(_is_low(sh, dt) for sh, dt in ops) for ops, _ in dots)
             or any(any(_is_low(sh, dt) for sh, dt in c.signature[0])
                    and any(_is_b(sh) and dt == "bf16" for sh, dt in c.signature[0]) for c in gmm))
    rev_a = any(_is_a_grad(ops, res) for ops, res in dots)
    b_tgmm = [c for c in tgmm if _is_b_grad(c.signature[0], c.signature[1])]
    assert fwd_a and fwd_b and rev_a and b_tgmm, (
        fwd_a, fwd_b, rev_a, [(c.name, c.signature) for c in tgmm],
        [(ops, res) for ops, res in dots if any(width in sh and rank in sh for sh, _ in (*ops, *res))][:8],
    )
    for b_call in b_tgmm:
        low_ops = [sh for sh, dt in b_call.signature[0]
                   if dt == "bf16" and len(sh) >= 2 and sh[-1] == depth]
        out_ops = [sh for sh, dt in b_call.signature[0]
                   if dt == "bf16" and len(sh) >= 2 and sh[-1] == width]
        assert (low_ops and out_ops
                and all(math.prod(sh[:-1]) <= local_rows for sh in (*low_ops, *out_ops))), (
            b_call.name, b_call.signature)
    assert "grouped_tgmm" in calls and calls & {"gemm", "grouped_gmm"}, calls
    assert not any(name.startswith("mixed_anchored_adapted") for name in calls), calls
    adapted_fwd = [c for c in launched_calls if any(_is_b(sh) for sh, _ in c.signature[0])
                   and any(len(sh) >= 2 and sh[-1] == width for sh, _ in c.signature[1])]
    assert adapted_fwd, sorted(calls)
    for adapted_call in adapted_fwd:
        rowed = [(sh, dt) for sh, dt in (*adapted_call.signature[0], *adapted_call.signature[1])
                 if len(sh) >= 2 and sh[-1] == width and not _is_b(sh)]
        assert rowed and all(sh[0] <= local_rows for sh, _ in rowed), (adapted_call.name, rowed)


def _assert_hybrid_looped_sm103_contracts(lowered, launched_calls, calls: set[str], compiled, bins, *,
                                          batch: int, seq_len: int, fsdp: int, knots: int, rank: int,
                                          width: int) -> None:
    """Verify row 18758/18759/19006 contracts on compiled hybrid `sm103` HLO and binaries: positive forward
    and reverse evidence at the adapted ResidualReads site, FSDP-local row placement, zero singleton scatters,
    zero spills, and bounded compiled temporary memory."""
    import math

    from dew.nn.pass_rules import READ_SITES
    from dew.telemetry.instrumentation import hlo_instructions

    global_rows = batch * seq_len * 4
    local_rows = (batch // fsdp) * seq_len * 4
    depth = knots * rank
    _check_adapted_dots_and_launches(
        lowered, launched_calls, calls, local_rows=local_rows, global_rows=global_rows,
        knots=knots, rank=rank, width=width)
    insts = list(hlo_instructions(compiled).values())

    def adapted(inst, rows: int) -> bool:
        # The adapted reads' own instructions (traced in a layer's read, `READ_SITES`) over `rows` rows, not a
        # mixer's of the same shape (a gated delta net's per-shard chunk states on Rime's route).
        return (any(READ_SITES in traced.op_name for traced in inst.traced)
                and ((len(inst.dims) >= 3 and math.prod(inst.dims[:-2]) == rows
                      and inst.dims[-2:] == (knots, rank))
                     or (len(inst.dims) >= 2 and math.prod(inst.dims[:-1]) == rows
                         and inst.dims[-1] == depth)))

    local_adapted = [inst for inst in insts if adapted(inst, local_rows)]
    replicated_adapted = [inst for inst in insts if adapted(inst, global_rows)]
    assert local_adapted and not replicated_adapted, (local_adapted[:4], replicated_adapted[:4])
    singleton_scatters = [inst for inst in insts
                          if ("scatter" in inst.op or "scatter" in inst.fused)
                          and inst.element in ("bf16", "f32")
                          and len(inst.dims) >= 2 and inst.dims[-1] == width
                          and math.prod(inst.dims[:-1]) == 1]
    assert not singleton_scatters, singleton_scatters[:6]
    assert bins and not any(b.spills or b.frame for b in bins), [
        (b.kernel, b.registers, b.spills, b.frame) for b in bins if b.spills or b.frame]
    assert compiled.memory_analysis().temp_size_in_bytes < 4 * 1024 * 1024 * 1024, (
        compiled.memory_analysis().temp_size_in_bytes)


@pytest.mark.mesh(devices=2)
def test_an_offloaded_loop_over_explicit_fsdp_and_manual_experts_steps_as_its_saving_twin():
    """Rows 19027 & 19028: composed `Loop(remat=False) + RematPolicy(offload=(Residual.Q_PROJ,)) + Explicit
    FSDP + all-Manual Mixture + ROUTER_COLLECTION`, plus lazy PJRT host memory defaults and
    `xla_gpu_enable_pipelined_host_offloading` without `xla_gpu_pipeline_all_gather`: a case of its own, as
    the sm103 hybrid step's case held it past its group's target (row 16719)."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.nn.backbones.decoder_block import REMAT_POLICIES, RematPolicy
    from dew.nn.kernels import generation
    from dew.nn.moe import ROUTER_COLLECTION
    from dew.nn.residuals import Residual
    from dew.training import MeshSpec

    assert REMAT_POLICIES["q_proj_offloaded"].offload == (Residual.Q_PROJ,)
    assert Residual.Q_PROJ in REMAT_POLICIES["minimal_with_context_offload_q_proj"].offload
    rule = ResidualReads(
        block_size=2, read_at=TimeReads(knots=2, anchor_shift=True),
        previous_weight=0.0, adapter_rank=4, memory_lanes=1,
        identity_keys=True, core_read=True,
    )
    off_policy = RematPolicy(offload=(Residual.Q_PROJ,))
    save_policy = RematPolicy(save=(Residual.Q_PROJ,))
    loop_cfg = Loop(steps=4, layers=(0, 4), step_norm=False, remat=False, backprop_steps=2,
                    sampler="exp", exits=False, rule=rule)
    common = {
        "vocab_size": 32, "num_layers": 4, "emb_features": 32, "num_heads": 4, "num_kv_heads": 2,
        "head_dim": 8, "mlp_features": 64, "max_seq_len": 16, "dtype": "float32",
        "mixture": Mixture(experts=4, top_k=2), "loop": loop_cfg,
    }
    m_off = CausalTransformer(**common, remat=off_policy)
    m_save = CausalTransformer(**common, remat=save_policy)
    m_f64 = CausalTransformer(**{**common, "dtype": "float64"}, remat=save_policy)
    initialized = jax.jit(functools.partial(m_off.init, train=True))

    def drawn(seed):
        tokens = jnp.asarray(np.random.default_rng(19027 + seed).integers(1, 32, (4, 8)), jnp.int32)
        cotangent = jax.random.normal(jax.random.key(19027 + seed), (4, 8, 32), jnp.float32) * 0.1
        return nn.unbox(initialized(jax.random.key(19028 + seed), tokens)), tokens, cotangent

    # Explicit FSDP mesh with `Loop(remat=False) + RematPolicy(offload=...) + Mixture + ROUTER_COLLECTION`.
    from reference_error import as_given, assert_as_exact, dew_path

    fsdp_mesh = MeshSpec(fsdp=2, explicit=("fsdp",)).build(jax.devices()[:2])
    row_sh = NamedSharding(fsdp_mesh, P("fsdp", None))
    cot_sh_spec = NamedSharding(fsdp_mesh, P("fsdp", None, None))
    rep_sh = NamedSharding(fsdp_mesh, P())

    def _eval_fsdp(model, *, wide: bool = False):
        w_dt = jnp.float64 if wide else jnp.float32

        def _fn(v_in, ids_in, c_in):
            v_cast = jax.tree.map(lambda a: a.astype(w_dt), v_in) if wide else v_in
            c_cast = c_in.astype(w_dt)

            def loss(p):
                y, st = model.apply({**v_cast, "params": p}, ids_in, train=True,
                                    mutable=[ROUTER_COLLECTION], loop_passes=jnp.int32(3))
                aux = sum((jnp.sum(a.astype(w_dt)) for a in jax.tree.leaves(st)
                           if jnp.issubdtype(a.dtype, jnp.floating)), jnp.asarray(0.0, w_dt))
                return jnp.sum(y.astype(w_dt) * c_cast) + 0.01 * aux, y

            (_, y), g = jax.value_and_grad(loss, has_aux=True)(v_cast["params"])
            return (y, *jax.tree.leaves(g))

        jitted = jax.jit(_fn)

        def _run(v_in, ids_in, c_in):
            with generation.chosen(layer_scan="scanned"), jax.set_mesh(fsdp_mesh):
                return jitted(
                    jax.tree.map(lambda a: jax.device_put(a, rep_sh), v_in),
                    jax.device_put(ids_in, row_sh),
                    jax.device_put(c_in, cot_sh_spec),
                )

        return _run

    assert_as_exact(
        as_given(_eval_fsdp(m_off)),
        dew_path(as_given(_eval_fsdp(m_save))),
        drawn,
        "composed offloaded loop Explicit FSDP MoE",
        seeds=8,
        truth_fn=as_given(_eval_fsdp(m_f64, wide=True)),
    )

    _check_offloaded_manual_and_host_defaults(m_off, m_save, *drawn(0))


def _check_offloaded_manual_and_host_defaults(m_off, m_save, variables, tok, cot) -> None:
    """All-Manual `shard_map(check_vma=True)` offloaded MoE parity + compiled `sm103` HLO offload witness
    + GPU pipelined host-offload compiler options + derived multi-rank/low-cgroup host-memory defaults
    + stable `_cache.OFFLOADED` registration order (rows 19027, 19028)."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew import _cache
    from dew.nn.kernels import generation
    from dew.nn.moe import ROUTER_COLLECTION
    from dew.objectives.lm.objective import LMObjective
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import memory as memory_mod

    def run_step(model, v_in, ids_in, c_in):
        def loss(p):
            y, st = model.apply({**v_in, "params": p}, ids_in, train=True,
                                mutable=[ROUTER_COLLECTION], loop_passes=jnp.int32(3))
            aux = sum((jnp.sum(a) for a in jax.tree.leaves(st)
                       if jnp.issubdtype(a.dtype, jnp.floating)), jnp.asarray(0.0, jnp.float32))
            return jnp.sum(y * c_in) + 0.01 * aux, y

        (_, y), g = jax.value_and_grad(loss, has_aux=True)(v_in["params"])
        return y, g

    manual_mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("fsdp",))

    def make_manual(model):
        @functools.partial(jax.shard_map, mesh=manual_mesh,
                           in_specs=(P(), P("fsdp"), P("fsdp", None, None)),
                           out_specs=(P("fsdp", None, None), P()), check_vma=True)
        def manual_step(v_in, ids_in, c_in):
            y, g = run_step(model, v_in, ids_in, c_in)
            return y, jax.lax.psum(g, "fsdp")

        return manual_step

    tok_m = jax.device_put(tok, NamedSharding(manual_mesh, P("fsdp", None)))
    cot_m = jax.device_put(cot, NamedSharding(manual_mesh, P("fsdp", None, None)))
    with generation.chosen(layer_scan="scanned"):
        off_y, off_g = jax.jit(make_manual(m_off))(variables, tok_m, cot_m)
        save_y, save_g = jax.jit(make_manual(m_save))(variables, tok_m, cot_m)
    assert_rows_near(np.asarray(off_y, np.float64).reshape(-1, 32),
                     np.asarray(save_y, np.float64).reshape(-1, 32),
                     "all-Manual offloaded MoE output", scaled=1e-4)
    for a, b in zip(jax.tree.leaves(off_g), jax.tree.leaves(save_g), strict=True):
        arr_a, arr_b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        a2 = arr_a.reshape(-1, arr_a.shape[-1]) if arr_a.ndim else arr_a.reshape(1, 1)
        b2 = arr_b.reshape(-1, arr_b.shape[-1]) if arr_b.ndim else arr_b.reshape(1, 1)
        assert_rows_near(a2, b2, "all-Manual offloaded MoE grad", scaled=1e-3)

    # Compile public `jax.jit(gpu_manual)` on `sm103` and verify pinned-host allocation & unrolled scan.
    gpu_mesh = jax.sharding.Mesh(np.asarray(generation.compile_only_gpus("sm103", 2)), ("fsdp",))
    spec_rep = NamedSharding(gpu_mesh, P())
    spec_row = NamedSharding(gpu_mesh, P("fsdp", None))
    spec_cot = NamedSharding(gpu_mesh, P("fsdp", None, None))
    abs_v = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=spec_rep), variables)

    @functools.partial(jax.shard_map, mesh=gpu_mesh,
                       in_specs=(P(), P("fsdp"), P("fsdp", None, None)),
                       out_specs=(P("fsdp", None, None), P()), check_vma=True)
    def gpu_manual(v_in, ids_in, c_in):
        y, g = run_step(m_off, v_in, ids_in, c_in)
        return y, jax.lax.psum(g, "fsdp")

    with generation.assumed("sm103"), generation.chosen(layer_scan="scanned"), jax.set_mesh(gpu_mesh):
        compiled = jax.jit(gpu_manual).lower(
            abs_v, jax.ShapeDtypeStruct(tok.shape, tok.dtype, sharding=spec_row),
            jax.ShapeDtypeStruct(cot.shape, cot.dtype, sharding=spec_cot)).compile()
    instrs = hlo_instructions(compiled)
    assert any(i.op == "custom-call" and i.target == "AllocateBuffer" for i in instrs.values())
    assert not [n for n, i in instrs.items()
                if i.op == "while" and any("window_passes" in t for t in i.traced)]
    analysis = compiled.memory_analysis()
    assert analysis is not None and analysis.host_temp_size_in_bytes > 0, analysis

    off_obj = LMObjective(m_off, 7, head_chunks=1, ema_decay=None)
    save_obj = LMObjective(m_save, 7, head_chunks=1, ema_decay=None)
    with generation.assumed("sm103"):
        off_opts = memory_mod.step_compiler_options(off_obj, 512, frozen=False, devices=8)
        save_opts = memory_mod.step_compiler_options(save_obj, 512, frozen=False, devices=8)
    assert off_opts is not None and off_opts.get("xla_gpu_enable_pipelined_host_offloading") is True
    assert "xla_gpu_pipeline_all_gather" not in off_opts
    assert save_opts is None or "xla_gpu_enable_pipelined_host_offloading" not in save_opts

    # `_cache.OFFLOADED` is appended after `NAMED_DECISIONS` so existing context IDs never shift.
    assert _cache._CONTEXTS.index(_cache.OFFLOADED) > _cache._CONTEXTS.index(_cache.NAMED_DECISIONS)
    _check_host_memory_defaults()


def _check_host_memory_defaults() -> None:
    """Verify `preallocate_gpu_pool` derives per-rank pinned host memory from `_pool.slurm_tasks_here`,
    `SLURM_NTASKS_PER_NODE`, and cgroup/RAM limits without flooring above measured share."""
    import os

    from dew import _devices

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_devices, "backend_open", lambda: False)
        mp.setattr(_devices, "cuda_plugin", lambda: True)
        for env_key in ("LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE", "SLURM_STEP_TASKS_PER_NODE",
                        "SLURM_TASKS_PER_NODE", "SLURM_NODEID", "OMPI_COMM_WORLD_LOCAL_SIZE",
                        "MV2_COMM_WORLD_LOCAL_SIZE", "MPI_LOCALNRANKS", "PALS_LOCAL_SIZE",
                        "PMI_LOCAL_SIZE", "SLURM_NNODES", "SLURM_STEP_NUM_NODES", "SLURM_NTASKS",
                        _devices.HOST_PREALLOCATE, _devices.HOST_LIMIT_MB):
            mp.delenv(env_key, raising=False)
        mp.setattr(_devices, "host_memory_bytes", lambda: 64 * 1024 ** 3)
        mp.setenv("SLURM_STEP_TASKS_PER_NODE", "4(x2),2")
        mp.setenv("SLURM_NODEID", "1")
        _devices.preallocate_gpu_pool()
        assert os.environ[_devices.HOST_PREALLOCATE] == "false"
        assert int(os.environ[_devices.HOST_LIMIT_MB]) == int(64 * 1024 * 0.75 // 4)
        mp.delenv(_devices.HOST_LIMIT_MB, raising=False)
        mp.setenv("SLURM_NODEID", "2")
        _devices.preallocate_gpu_pool()
        assert int(os.environ[_devices.HOST_LIMIT_MB]) == int(64 * 1024 * 0.75 // 2)
        mp.delenv(_devices.HOST_LIMIT_MB, raising=False)
        mp.delenv("SLURM_STEP_TASKS_PER_NODE", raising=False)
        mp.delenv("SLURM_NODEID", raising=False)
        mp.setenv("SLURM_NTASKS_PER_NODE", "8(x2)")
        _devices.preallocate_gpu_pool()
        assert int(os.environ[_devices.HOST_LIMIT_MB]) == int(64 * 1024 * 0.75 // 8)
        mp.delenv(_devices.HOST_LIMIT_MB, raising=False)
        mp.delenv("SLURM_NTASKS_PER_NODE", raising=False)
        mp.setattr(_devices, "host_memory_bytes", lambda: 512 * 1024 ** 2)
        _devices.preallocate_gpu_pool()
        assert int(os.environ[_devices.HOST_LIMIT_MB]) == int(512 * 0.75)
