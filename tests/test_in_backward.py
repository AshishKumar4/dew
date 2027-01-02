"""A scanned decoder's step that updates each layer's weights in its backward (`dew.nn.in_backward`, row
4796): the same step as the one that takes the whole gradient first, without holding it."""

import dataclasses
import functools
from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from map_judge import marked_seeds
from model_support import TINY_DECODER, saved_past_arguments, stacked_as, under_kernels, unrolled
from reference_error import assert_as_exact, assert_rows_near, dew_path, widened
from token_support import token_rows

from dew.batch import merge
from dew.distributed.batches import shard_batch
from dew.nn.backbones.layer_names import group_layers
from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.precision import at_least_fp32, rounding_alone
from dew.objectives.base import Objective, Ratio
from dew.objectives.lm import LMObjective
from dew.optim import AdamW, OptimConfig, ParamGroup
from dew.registry import models
from dew.training import Layout, MeshSpec, Trainer
from dew.training.ahead import compile_ahead

VOCAB, SEQ, BATCH = 128, 8, 8
"""The decoder's vocabulary, each row's length and the step's rows."""

TINY_SHARD = 1
"""The smallest leaf the layout shards, so the tiny decoder's are."""

def decoder(*, dtype: str = "float32", num_layers: int = 3, **wider):
    """The tiny decoder `wider` widens, which scans its run of like layers (a plain arm runs it under
    `unrolled`)."""
    fields = {**TINY_DECODER, "vocab_size": VOCAB, "max_seq_len": SEQ, "num_layers": num_layers, **wider}
    return models.build("causal_transformer", **fields, dtype=dtype)


ADAMW = OptimConfig(optimizer=AdamW(weight_decay=0.1), lr=1e-2)

GROUPED = OptimConfig(optimizer=AdamW(weight_decay=0.1), lr=1e-2,
                      param_groups=(ParamGroup("embedding", ("*embed_tokens*",), learning_rate_multiplier=.5),
                                    ParamGroup("attention", ("*self_attn*",), learning_rate_multiplier=2.0),
                                    ParamGroup("rest", ("*",))))
"""Adamw over three groups (`optax.multi_transform`), whose moments each group holds masked where another
steps: the embedding's holds none in the scanned run, the attention's some of it."""


RUN_SEEDS = 64
"""Check 1's declared seeds for a run updating in its backward against the whole step's update, sized by
`seeds_for` paired on armada: the two updates share the layers' weights and moments, and the reference
compared with itself does not resolve within 512 seeds."""
RUN_CONDITIONING = 8
"""The weighed check's declared seeds for the same site (`seeds_for(..., conditioning=True)` on armada):
adamw's first step moves a weight by its rate times g / (|g| + eps), so at a gradient a few eps across the
update turns on the gradient's last bits; where the unweighted check stays undecided, or one element rules
a worst row, each element is weighed by the whole step's own rounding there (row 8752: a norm scale's
element at seed 170, whose two float32 gradients were 1.98e-8 and 1.30e-8 from float64, ruled its row's
worst on CUDA, the reference's own arithmetic against itself deciding the same rule red in 3 of 8 runs,
row 10145)."""


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("barriered", [False, True], ids=["marked", "barriered"])
def test_a_run_updating_in_its_backward_moves_as_the_whole_steps_update_would(barriered):
    """A scanned run of three layers that updates in its backward (`dew.nn.in_backward.scanned_run`) under
    adamw, each layer's update the optimizer's on the layer alone, moves each layer's weights as adamw's
    update of the whole tree a layer at a time moves them, on par with it (check 1): two programs, the scanned
    one never holding the run's gradient whole, a layer below reading the layer above as its forward did. On
    both paths of precision's error-free transforms: their arithmetic marked to round alone, and behind a
    barrier (`dew._cache.BARRIERED`, row 8378)."""
    from dew.nn import in_backward

    scanned = decoder()
    plain, wide = scanned, scanned.clone(dtype=jnp.float64)
    ids = jnp.zeros((2, SEQ), jnp.int32)
    # Stored a layer at a time, as both stacks read them: the scan stacks its run as it reads it.
    layered = nn.unbox(scanned.init(jax.random.key(0), ids))["params"]
    layers = [f"layers_{index}" for index in range(3)]
    solver = optax.adamw(1e-2, weight_decay=0.1)

    def update(path, index, gradient, weights, moments):
        state = (optax.ScaleByAdamState(count=jnp.zeros((), jnp.int32), mu=moments["mu"], nu=moments["nu"]),
                 optax.EmptyState(), optax.EmptyState())
        moved, after = solver.update(gradient, state, weights)
        return optax.apply_updates(weights, moved), {"mu": after[0].mu, "nu": after[0].nu}

    def loss(model, params, extra, tokens):
        # In float32 at least, a float64 truth's own float64.
        logits = model.apply({"params": params, **extra}, tokens, train=True)
        return jnp.mean(logits.astype(jnp.promote_types(logits.dtype, jnp.float32)) ** 2)

    def in_backward_step(tokens):
        zeros = jax.tree.map(jnp.zeros_like, layered)
        norms = {name: {"sumsq": jnp.zeros(()), "nonfinite": jnp.zeros(())} for name in layers}
        extra = {"mu": zeros, "nu": zeros, in_backward.NORMS: norms}
        with in_backward.planned(in_backward.InBackward(update=update, moments=("mu", "nu"))):
            moved = jax.grad(lambda params: loss(scanned, params, extra, tokens))(layered)
        return [moved[name] for name in layers]

    def whole_step(model, params):
        def step(tokens):
            gradient = jax.grad(lambda params: loss(model, params, {}, tokens))(params)
            moved = optax.apply_updates(params, solver.update(gradient, solver.init(params), params)[0])
            return [moved[name] for name in layers]
        return step

    def draw(seed):
        return (jax.random.randint(jax.random.key(seed), (2, SEQ), 0, VOCAB),)

    from dew import _cache

    with _cache.BARRIERED(new_value=barriered):
        # The whole step's arms a layer at a time (`unrolled`).
        assert_as_exact(jax.jit(in_backward_step), dew_path(unrolled(jax.jit(whole_step(plain, layered)))),
                        draw, "a run updating in its backward", seeds=RUN_SEEDS,
                        truth_fn=unrolled(jax.jit(whole_step(wide, widened(layered)))),
                        conditioning=RUN_CONDITIONING)


PERIODIC = {"num_layers": 4, "layer_types": ("sliding_attention", "full_attention") * 2,
            "kinds": {"sliding_attention": {"window": 4}}}
"""A decoder of four layers whose scan repeats a period of two (`PipelineStage`), its norms and its layers
under its positions."""


def _frozen_stage(**fields):
    """A decoder held by stage as a one-stage state holds it (`StackView.stage_form`), one leaf of each layer
    frozen on its stored layer beside its run, as `FROZEN` keeps a frozen base that `thaw` joins into the
    parameters and the scan reads a row an iteration where it lies (`LAYER_ROWS`): the decoder, its stage
    site, its run's name, its trained parameters and its frozen rows."""
    from flax.traverse_util import flatten_dict, unflatten_dict

    from dew.nn.backbones.layer_names import stacked_rows

    scanned = decoder(**{"num_layers": 3, **fields})
    layered = nn.unbox(scanned.init(jax.random.key(0), jnp.zeros((2, SEQ), jnp.int32)))["params"]
    [site] = scanned.stage_sites({"params": layered}, 1)
    staged = site.view.stage_form("params", layered, stacked_rows)
    [run] = staged["stages"]
    layers = [f"layers_{index}" for index in range(scanned.num_layers)]
    # A layer's first leaf, under each position of a period's bank.
    inner = sorted(flatten_dict(layered[layers[0]]))[0]
    rows = {name: unflatten_dict({inner: flatten_dict(layered[name])[inner]}) for name in layers}
    bank = {path: leaf for path, leaf in flatten_dict(staged["stages"][run]).items()
            if path[-len(inner):] != inner}
    return scanned, site, run, {**staged, "stages": {run: unflatten_dict(bank)}}, rows


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("fields", [{}, PERIODIC], ids=["like layers", "a period of two"])
def test_a_run_reading_frozen_rows_where_they_lie_updates_its_weights_in_its_backward(fields):
    """A scanned run held by stage, one leaf of each layer frozen on its stored layer (`_frozen_stage`), which
    the scan reads a row an iteration where it lies (`LAYER_ROWS`), updates its trained weights in its
    backward (`dew.nn.in_backward.scanned_run`), a run of like layers and one repeating a period alike: each
    layer's step the one the whole gradient of the ordinary scan, reading the same rows, takes, and each
    slot's norm, where its row owner lays it (`RunRows.norms`), its trained weights' gradient's alone, the
    rows never differentiated."""
    from flax.traverse_util import flatten_dict

    from dew.batch import FROZEN
    from dew.nn import in_backward
    from dew.nn.backbones.decoder_stages import row_owners
    from dew.nn.sharding import held_by_stage

    scanned, site, run, trained, rows = _frozen_stage(**fields)
    with held_by_stage([site]):
        owner = row_owners({"params": trained, FROZEN: rows})[("stages", run)]
    count = jax.tree.leaves(trained["stages"][run])[0].shape[1]
    tokens = jax.random.randint(jax.random.key(1), (2, SEQ), 0, VOCAB)

    def loss(params, extra):
        logits = scanned.apply({"params": merge(rows, params), **extra}, tokens, train=True)
        return jnp.mean(logits ** 2)

    def update(path, index, gradient, weights, moments):
        return jax.tree.map(jnp.subtract, weights, gradient), {}

    plan = in_backward.InBackward(update=update, moments=(), norms_at=lambda path: owner.norms)
    zeros = {"sumsq": jnp.zeros((1, count)), "nonfinite": jnp.zeros((1, count))}
    norms = {"stages": {run: functools.reduce(lambda held, key: {key: held}, reversed(owner.norms), zeros)}}
    with in_backward.planned(plan):
        moved, written = jax.jit(jax.grad(loss, argnums=(0, 1)))(trained, {in_backward.NORMS: norms})
    assert plan.handled, "the run updates in its backward"
    gradient = jax.jit(jax.grad(loss))(trained, {})["stages"][run]
    taken = flatten_dict(jax.tree.map(jnp.subtract, moved["stages"][run], trained["stages"][run]))
    for path, leaf in flatten_dict(gradient).items():
        assert_rows_near(np.asarray(taken[path]).reshape(count, -1), -np.asarray(leaf).reshape(count, -1),
                         str(path), scaled=1e-6)
    squares = sum(np.sum(np.square(np.asarray(leaf).reshape(count, -1)), axis=1)
                  for leaf in jax.tree.leaves(gradient))
    held = written[in_backward.NORMS]["stages"][run]
    held = functools.reduce(lambda tree, key: tree[key], owner.norms, held)
    assert_rows_near(np.asarray(held["sumsq"]).reshape(count, 1), np.reshape(squares, (count, 1)), "norms",
                     scaled=1e-6)


@pytest.mark.usefixtures("scanned_stacks")
def test_a_steps_plan_takes_a_run_reading_its_frozen_base_as_rows_and_none_holding_it_in_its_bank():
    """The runs a step updates in its backward (`Transaction.planned`) are those whose trained weights are
    their bank alone (`_in_backward_runs`): a run whose frozen base `FROZEN` keeps on its stored layers, which
    its scan reads as rows, is planned; one whose frozen leaves lie in a bank beside its trained ones, which
    `thaw` would join into the weights its walk moves, is not, and its step trains as before."""
    from dew.batch import FROZEN
    from dew.nn.backbones.layer_names import stacked_rows
    from dew.nn.sharding import held_by_stage
    from dew.objectives.base import Aux
    from dew.state import TrainState
    from dew.training.transaction import Transaction

    scanned, site, run, trained, rows = _frozen_stage()
    optimizer = optax.adamw(1e-2, weight_decay=0.1)
    transaction = Transaction(LMObjective(scanned, SEQ, ema_decay=None), optimizer, 1,
                              (jax.ShapeDtypeStruct((), jnp.float32), Aux({})))

    def planned(frozen):
        zero = jnp.zeros((), jnp.int32)
        state = TrainState(step=zero, microstep=zero, updates=zero,
                           variables={"params": trained, FROZEN: frozen}, opt_state=optimizer.init(trained),
                           ema=None, key=jax.random.key(0), scale=None, window_size=jnp.ones((), jnp.int32))
        with held_by_stage([site]):
            return transaction.planned(state)

    taken = planned(rows)
    assert taken is not None and set(taken.runs) == {("stages", run)}, taken
    assert planned(site.view.stage_form(FROZEN, rows, stacked_rows)) is None


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("accumulation", [1, 2], ids=["update", "pool"])
def test_a_step_over_a_period_with_a_frozen_base_reads_its_runs_once_and_takes_its_plan(accumulation):
    """A step of a decoder repeating a period, a leaf of each layer frozen on its stored layer
    (`_frozen_stage`), updating its run in its backward (a window of one) or pooling its gradient there (a
    window of two) keeps its plan past its check that the loss reads each run once (`Transaction._read_once`):
    each operand of the run's rule read where the plan laid it, its norms under its period's first position
    (`InBackward.norms_at`), as `RunRows.norms` lays them."""
    from dew.batch import FROZEN
    from dew.nn.sharding import held_by_stage
    from dew.objectives.base import Aux, Ratio, Step
    from dew.state import Accumulation, TrainState
    from dew.training.transaction import Transaction

    scanned, site, run, trained, rows = _frozen_stage(**PERIODIC)
    optimizer = optax.adamw(1e-2, weight_decay=0.1)
    stats = Ratio(jax.ShapeDtypeStruct((), jnp.float32), jax.ShapeDtypeStruct((), jnp.float32))
    transaction = Transaction(LMObjective(scanned, SEQ, ema_decay=None), optimizer, accumulation,
                              (stats, Aux({})))
    zero = jnp.zeros((), jnp.int32)
    window = None if accumulation == 1 else Accumulation(
        gradient=jax.tree.map(jnp.zeros_like, trained), mass=jnp.zeros(()), statistics=(), effects=(),
        qk_stats=None, batches=None, variables=None, attempts=None)
    state = TrainState(step=zero, microstep=zero, updates=zero, variables={"params": trained, FROZEN: rows},
                       opt_state=optimizer.init(trained), ema=None, key=jax.random.key(0), scale=None,
                       window_size=jnp.full((), accumulation, jnp.int32), accumulation=window)
    batch = jax.tree.map(jnp.asarray, token_rows(VOCAB, 2, SEQ + 1))
    with held_by_stage([site]):
        taken = transaction.planned(state)
        assert taken is not None and set(taken.runs) == {("stages", run)}, taken
        assert transaction._read_once(taken, state.variables, batch, Step(zero, jax.random.key(1), None),
                                      jnp.ones((), jnp.float32))


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("generation, dtype, width", [("sm80", "bfloat16", None), ("sm80", "bfloat16", 512)])
def test_a_scanned_step_holds_no_more_than_a_layer_at_a_time(generation, dtype, width):
    """The scanned step that updates in its backward (row 4098), compiled for a GPU (`compile_ahead`), under
    bf16 copies of float32 weights too, where the masters' update is the backward's, holds no layer's gradient
    past its update: as its layers grow from half to all of `LAYERS`, its temporaries grow by less than the
    layers' gradient does (each of the layers' weights at the dtype the step differentiates it in, its compute
    copy's where the step reads one), which a step holding every layer's gradient to its update grows by at
    least: the same scanned step under global-norm clipping, whose compile holds the layers' gradient whole,
    the bound's witness where its gradient is its temporaries' (at width 512; the narrow model's clipped step
    holds its few gradient bytes elsewhere). Its premise: what each layer's forward saves for its reverse
    (`model_support.saved_past_arguments`), which the step holds a layer of beside its update, grows by less
    than the layers' gradient, so the growth measures a gradient held alone. What is constant in depth
    cancels: one layer's update and every per-layer temporary of its walk, its attention's reverse among
    them, whose Rime launches on sm80 (row 20211) left the clipped step 4 MB leaner than XLA's walk of its
    composites, past a bound read off that step's whole temporaries. It catches a walk that kept slices of the
    stacks past a layer's writes (row 8389), which grow by a layer's rows a layer."""
    wider = {} if width is None else {"emb_features": width, "mlp_features": 4 * width,
                                      "num_heads": max(2, width // 64)}
    tokens = jax.ShapeDtypeStruct((1, SEQ), jnp.int32)

    def built(optimizer: OptimConfig | optax.GradientTransformation, layers: int) -> tuple[Trainer, int]:
        """A run of `layers` and its step's temporaries."""
        gpu = compile_only_gpus(generation, 1, 80 * 2**30)
        model = decoder(dtype=dtype, num_layers=layers, **wider)
        run = Trainer(LMObjective(model, SEQ), optimizer, key=jax.random.key(0), mesh=MeshSpec().build(gpu),
                      layout=Layout(min_shard=TINY_SHARD), split=1,
                      checkpoints=None,
                      tracker=None)
        run.validate(steps=8)
        return run, compile_ahead(run, token_rows(VOCAB, 1, SEQ + 1)).temp_bytes

    def layer_leaves(tree) -> list:
        # The layers' leaves: under a layer's own tree (`layers_<i>`) or a run's stacked one
        # (`layers_<a>_<b>`, a staged start's `stages/<run>`), `group_layers`'s names.
        leaves = [leaf for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]
                  if any(isinstance(key, jax.tree_util.DictKey) and isinstance(key.key, str)
                         and group_layers(key.key) is not None for key in path)]
        assert leaves, jax.tree_util.tree_structure(tree)
        return leaves

    def held(leaves) -> int:
        return sum(int(np.prod(leaf.shape)) * np.dtype(leaf.dtype).itemsize for leaf in leaves)

    def read(run: Trainer):
        # The parameters as the step reads them: each its compute copy where the step holds one.
        executable = run.executable
        assert executable is not None
        (state, *_), _ = executable.args_info
        return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype),
                            merge(state.variables["params"], (state.compute or {}).get("params", {})))

    def gradient(run: Trainer) -> int:
        # The layers' gradient as its backward forms it: in its compute copy's dtype where the step reads one.
        return held(layer_leaves(read(run)))

    def saved(run: Trainer) -> int:
        # What the model's forward saves for its reverse over its tokens, each value whose shape holds their
        # rows and positions side by side: its rows' activations, never a parameter's copy, which the step
        # reads as its argument.
        model = run.objective.model
        variables = run.objective.model_variables(run.objective.drawn_shapes())
        constants = {key: value for key, value in variables.items() if key != "params"}

        def loss(params, tokens):
            return jnp.sum(jnp.asarray(model.apply({"params": params, **constants}, tokens), jnp.float32))

        return sum(aval.size * aval.dtype.itemsize for aval in saved_past_arguments(loss, read(run), tokens)
                   if any(aval.shape[at:at + 2] == tokens.shape for at in range(aval.ndim - 1)))

    depths = (LAYERS // 2, LAYERS)
    updating = [built(ADAMW, layers) for layers in depths]
    grown = updating[1][1] - updating[0][1]
    gradients = gradient(updating[1][0]) - gradient(updating[0][0])
    saves = saved(updating[1][0]) - saved(updating[0][0])
    assert saves < gradients, (saves, gradients)
    assert grown < gradients, (grown, gradients, saves)
    if width is not None:
        clipped = [built(optax.chain(dataclasses.replace(ADAMW, clip=1.0).build(8)), layers)[1]
                   for layers in depths]
        assert clipped[1] - clipped[0] >= gradients, (clipped, gradients)


LAYERS = 8
"""The scanned run's layers, a row of each of its stacked leaves each."""


PLANNED_SEEDS = 256
"""Check 1's declared seeds for the scanned steps updating in their backward against a layer at a time's,
sized by `seeds_for` paired on armada (256 for each update): the two arms share every draw's state and
batch. Each update a site of its own, drawn in armada's map tasks of 128 (`check1_shards`, its count this
one): each cell took 466 to 595 s whole (CI 11-14), a task of 64 draws 175 s cold, 76 s of it compiling
its three arms, which a task of 128 compiles once for twice the draws. AdamW's ungrouped state steps in the
frozen scalar's cell, every layer weight's slice of it updated as a plain AdamW cell's was (595 s a cell,
CI 1799)."""


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize(("optimizer", "fields"), [
    pytest.param(GROUPED, {}, id="groups", marks=pytest.mark.check1_shards(seeds=256, per_task=128)),
    pytest.param(ADAMW, {"layer_scalar": "frozen"}, id="frozen-scalar",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=128)),
])
def test_a_scanned_step_updating_in_its_backward_trains_as_a_layer_at_a_time(optimizer, fields):
    """Two steps of a decoder whose one stage scans its layers, each updating them in its backward
    (`Transaction.planned`: the step runs `in_backward.scanned_run`), leave its variables, optimizer state
    as a checkpoint holds them on par with the same steps a layer at a time, whose update reads the
    whole gradient (check 1, against one device's float64): the plan's update of a layer's slice of the
    state is the whole update's (row 4857), a layer reading a read-only collection beside its weights (a
    frozen layer scalar's) as the ordinary scan does. That the plan engages is the step's memory
    (`test_a_scanned_step_holds_no_more_than_a_layer_at_a_time`): a scanned step taking its whole gradient
    first holds more than a layer at a time does."""
    from test_stage_local import decoder as stage_decoder, draw, initials, stepped

    scanned, plain = stage_decoder(**fields), stage_decoder(**fields)
    # No average beside them: an EMA two steps old is its draw's, whose rounding both arms share.
    initial = initials(plain, optimizer, ema=None)
    one_stage = MeshSpec(fsdp=2)
    # Hold the arithmetic fixed while changing where the step updates. CPU fusion
    # may still combine operations, but cannot contract marked products into adds.
    updating = rounding_alone()(stepped(scanned, optimizer, one_stage, 2, initial, ema=None))
    whole = rounding_alone()(unrolled(stepped(plain, optimizer, one_stage, 2, initial, ema=None)))
    truth = unrolled(stepped(plain, optimizer, MeshSpec(), 1, initial, exact=True, ema=None))
    assert_as_exact(updating, dew_path(whole), draw, "a scanned step updating in its backward",
                    seeds=PLANNED_SEEDS,
                    truth_fn=truth)


class _Detached(LMObjective):
    """An LM whose loss scores its decoder's output detached (`jax.lax.stop_gradient`) beside a term on its
    token embeddings: the decoder runs in training, its stacked runs' backward never runs."""

    def loss(self, variables, batch, step):
        stats, aux = super().loss(variables, batch, step)
        assert isinstance(stats, Ratio), type(stats)
        embedded = sum(jnp.sum(jnp.square(leaf)) for path, leaf in jax.tree_util.tree_leaves_with_path(
            variables["params"]) if "embed_tokens" in jax.tree_util.keystr(path))
        return Ratio(jax.lax.stop_gradient(stats.total) + 1e-3 * embedded * stats.mass, stats.mass), aux


class _Twice(LMObjective):
    """An LM whose loss scores its decoder twice, its statistics summed: each stacked run read twice."""

    def loss(self, variables, batch, step):
        stats, aux = super().loss(variables, batch, step)
        again, _ = super().loss(variables, batch, step)
        return jax.tree.map(lambda first, second: first + second, stats, again), aux


def _layer_weights(variables, laid) -> dict:
    """`variables` with each of its layers' weights `laid(path, leaf)`, a layer at a time or stacked alike
    (`group_layers`' names)."""
    def each(path, leaf):
        stacked = any(isinstance(key, jax.tree_util.DictKey) and isinstance(key.key, str)
                      and group_layers(key.key) is not None for key in path)
        return laid(leaf) if stacked else leaf
    return {**variables, "params": jax.tree_util.tree_map_with_path(each, variables["params"])}


class _Permuted(LMObjective):
    """An LM whose model reads each of its layers' square weights through a reshape that permutes its last
    two axes first (`jax.lax.reshape`'s `dimensions`): a transpose by another name."""

    def loss(self, variables, batch, step):
        def permuted(leaf):
            if leaf.ndim < 2 or leaf.shape[-1] != leaf.shape[-2]:
                return leaf
            order = (*range(leaf.ndim - 2), leaf.ndim - 1, leaf.ndim - 2)
            return jax.lax.reshape(leaf, leaf.shape, dimensions=order)
        return super().loss(_layer_weights(variables, permuted), batch, step)


class _Returned(LMObjective):
    """An LM whose statistics hold its layers' query projections beside its own, which its reduction reads
    as a term on the weights: a read of them outside the loss's program."""

    def loss(self, variables, batch, step):
        stats, aux = super().loss(variables, batch, step)
        queries = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(variables["params"])
                   if "q_proj" in jax.tree_util.keystr(path)]
        return (stats, queries), aux

    def reduce_loss(self, stats):
        held, queries = stats
        value, mass = super().reduce_loss(held)
        return value + 1e-3 * sum(jnp.sum(jnp.square(leaf)) for leaf in queries), mass


class _Transposed(LMObjective):
    """An LM whose model reads each of its layers' square weights transposed on its last two axes (its
    attention's projections, `TINY_DECODER`'s 32 by 32), a layer at a time or stacked alike: a layout its
    runs' window sum does not take, which no backward may pool into it."""

    def loss(self, variables, batch, step):
        def transposed(leaf):
            square = leaf.ndim >= 2 and leaf.shape[-1] == leaf.shape[-2]
            return jnp.swapaxes(leaf, -1, -2) if square else leaf
        return super().loss(_layer_weights(variables, transposed), batch, step)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize(("generation", "dtype", "dropout"),
                         [("sm90", "float32", 0.0), ("sm80", "bfloat16", 0.0), ("sm90", "float32", 0.1)],
                         ids=["sm90-f32", "sm80-bf16", "sm90-f32-dropout"])
def test_an_accumulating_scanned_step_holds_no_extra_gradient_buffer(generation, dtype, dropout):
    """A scanned step that accumulates its update over microbatches, its batches or its batch's split,
    pools each layer's gradient into the window's accumulator as its backward walks the layer
    (`Transaction._planned_accumulation`): its temporaries hold no stacked `[L, ...]` gradient beside the
    accumulator, nor the scan's forward residuals unrematerialized, past what a one-microbatch step holds
    (row 12080: an sm90 f32 step held 5.6 MB more, an sm80 bf16 one 2.4 MB). One whose layers drop out
    draws its masks as Linen's scan does, which a layer applied alone in its backward would draw otherwise:
    it pools none, and holds the stacked gradient as an unpooled step does (`_DRAWS`). Nor does one whose
    loss reads a run beside a term on its weights, in a loop, within a nested jit, through a transpose of
    its weights or a permuting reshape, with two weights swapped or one replaced by a constant
    (`Transaction._read_once`): each accumulates as an unscanned step does, whose numerics a branched
    loss's witnesses (`test_an_accumulating_scanned_step_matches_unrolled`)."""

    wide = {**TINY_DECODER, "num_layers": 5, "emb_features": 64, "mlp_features": 1024}
    model = models.build("causal_transformer", vocab_size=96, **wide, num_kv_heads=2, dtype=dtype)

    def ahead(accumulation: int, split: int, rows: int, dropped: float = 0.0, kind: type = LMObjective):
        gpu = compile_only_gpus(generation, 1, 64 * 2**30)
        run = Trainer(kind(model.clone(dropout_rate=dropped), 16, pad_id=0),
                      OptimConfig(optimizer=AdamW(), lr=1e-3),
                      key=jax.random.key(0), mesh=MeshSpec().build(gpu),
                      accumulation=accumulation, split=split,
                      layout=Layout(min_shard=256))
        run.validate(steps=8)
        return compile_ahead(run, token_rows(96, rows, 17))

    one = ahead(1, 1, 1)
    accumulated = ahead(4, 1, 1, dropout)
    split = ahead(1, 2, 2, dropout)
    shapes = jax.eval_shape(model.init, jax.random.key(0), jnp.zeros((1, 16), jnp.int32))["params"]
    narrow = 2 * sum(leaf.size for leaf in jax.tree.leaves(shapes))

    def beside(ahead) -> int:
        """What a step holds beside its arguments: its outputs that alias none and its temporaries, so a
        second stacked sum held as an unaliased output counts as one held among its temporaries does."""
        return ahead.output_bytes - ahead.alias_bytes + ahead.temp_bytes

    # Against a one-microbatch step dropping nothing out, whose runs update in their backward.
    pooled = not dropout
    assert (beside(accumulated) - beside(one) < narrow) == pooled, (beside(accumulated), beside(one), narrow)
    assert (beside(split) - beside(one) < narrow) == pooled, (beside(split), beside(one), narrow)
    if generation == "sm90" and dtype == "float32" and pooled:
        for name in ("penalized", "repeated", "nested", "transposed", "permuted", "swapped", "substituted"):
            unpooled = beside(ahead(4, 1, 1, kind=OBJECTIVES[name]))
            assert unpooled - beside(one) >= narrow, (name, unpooled, beside(one), narrow)


ACCUMULATING_SEEDS = 64
"""Check 1's seeds for a scanned step pooling in its backward against the unrolled step's window: the
layer-at-a-time sites' (`RUN_SEEDS`), whose judgement the map judge widens where it needs more units."""


class _Penalized(LMObjective):
    """An LM whose loss adds a term on its stacked layers' parameters themselves, read where they lie beside
    the layers' scan: a run whose parameters another term reads pools nothing in its backward
    (`Transaction._read_once`)."""

    def loss(self, variables, batch, step):
        stats, aux = super().loss(variables, batch, step)
        assert isinstance(stats, Ratio), type(stats)
        stacked = [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(variables["params"])
                   if "layers" in jax.tree_util.keystr(path)]
        penalty = sum(jnp.sum(jnp.square(leaf.astype(at_least_fp32(leaf.dtype)))) for leaf in stacked)
        return Ratio(stats.total + 1e-3 * penalty * stats.mass, stats.mass), aux


class _Branched(LMObjective):
    """An LM whose loss runs its decoder in a branch its batch chooses (`jax.lax.cond`): a batch whose first
    token is even is scored, an odd one's counted, its tokens' mass kept, the decoder never run, its loss
    none. A run read in a branch pools nothing in its backward (`Transaction._read_once`)."""

    def loss(self, variables, batch, step):
        def scored(held):
            return LMObjective.loss(self, held, batch, step)

        stats, aux = jax.eval_shape(scored, variables)

        def counted(held):
            del held
            mass = jnp.sum(batch["text"][:, 1:] != 0).astype(stats.mass.dtype)
            return (Ratio(jnp.zeros(stats.total.shape, stats.total.dtype), mass),
                    jax.tree.map(lambda shape: jnp.zeros(shape.shape, shape.dtype), aux))
        return jax.lax.cond(batch["text"][0, 0] % 2 == 0, scored, counted, variables)


class _Repeated(LMObjective):
    """An LM whose loss reads its batch twice in a loop (`jax.lax.scan`), its two passes' statistics summed:
    a run read in a loop pools nothing in its backward (`Transaction._read_once`)."""

    def loss(self, variables, batch, step):
        def scored(carry, _):
            return carry, LMObjective.loss(self, variables, batch, step)
        _, (stats, aux) = jax.lax.scan(scored, None, None, length=2)
        assert isinstance(stats, Ratio), type(stats)
        return (Ratio(jnp.sum(stats.total), jnp.sum(stats.mass)), jax.tree.map(lambda leaf: leaf[0], aux))


_NESTED_LOSS = jax.jit(lambda objective, held, rows, step: LMObjective.loss(objective, held, rows, step),
                       static_argnums=0)
"""An LM's loss within one jit of its own (`_Nested`), whose cache each trace of a step after the first
reads without calling the run again."""


class _Nested(LMObjective):
    """An LM whose loss runs within a jit of its own, defined once (`_NESTED_LOSS`), so the step's traces
    after the first (its gate's, its gradient's) read its program from the jit's cache: a run read within
    a nested jit pools nothing in its backward (`Transaction._read_once`)."""

    def loss(self, variables, batch, step):
        return _NESTED_LOSS(self, variables, batch, step)


class _Scalar(LMObjective):
    """An LM whose loss is its microbatch's mean alone, a scalar the step pools with a mass of one
    (`Objective.reduce_loss`): its gate reduces it as the step does."""

    def loss(self, variables, batch, step):
        stats, aux = super().loss(variables, batch, step)
        assert isinstance(stats, Ratio), type(stats)
        return stats.mean()[0], aux

    def reduce_loss(self, stats):
        # A scalar's own value, as any objective's (`Objective.reduce_loss`); the LM's reads a ratio.
        return Objective.reduce_loss(self, stats)


class _Substituted(LMObjective):
    """An LM whose model reads each layer's query projection as a constant in place of the weight, drawn
    as an initializer draws one (a fixed normal draw of 0.02's spread, each layer's the same), read from
    nothing of the state: the weight's gradient none, the constant's no weight's."""

    def loss(self, variables, batch, step):
        def substituted(node):
            if not isinstance(node, Mapping):
                return node
            held = {key: substituted(value) for key, value in node.items()}
            if "q_proj" in held:
                # One draw of a layer's shape, every layer's alike, read a layer at a time or stacked.
                held["q_proj"] = jax.tree.map(lambda leaf: jnp.broadcast_to(jnp.asarray(
                    np.random.default_rng(0).normal(0.0, 0.02, leaf.shape[-2:]), leaf.dtype), leaf.shape),
                    held["q_proj"])
            return held
        return super().loss({**variables, "params": substituted(variables["params"])}, batch, step)


class _Swapped(LMObjective):
    """An LM whose model reads each layer's query projection where its output projection lies and the other
    way about, both 32 by 32: the same leaves, each read where the other's call states it."""

    def loss(self, variables, batch, step):
        def swapped(node):
            if not isinstance(node, Mapping):
                return node
            held = {key: swapped(value) for key, value in node.items()}
            if "q_proj" in held and "o_proj" in held:
                held["q_proj"], held["o_proj"] = held["o_proj"], held["q_proj"]
            return held
        return super().loss({**variables, "params": swapped(variables["params"])}, batch, step)


OBJECTIVES = {"lm": LMObjective, "penalized": _Penalized, "branched": _Branched, "repeated": _Repeated,
              "nested": _Nested, "scalar": _Scalar, "transposed": _Transposed, "detached": _Detached,
              "twice": _Twice, "permuted": _Permuted, "swapped": _Swapped, "substituted": _Substituted,
              "returned": _Returned}
"""Each accumulating witness's objective: the LM and its scalar mean, whose runs pool in their backward,
and those whose runs the step accumulates ordinarily, read beside a term on the weights, in a branch, in a
loop or within a nested jit."""


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("dtype", "clip", "periodic", "objective"), [
    pytest.param("float32", 0.0, False, "lm", id="fp32",
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32)),
    pytest.param("bfloat16", 1.0, False, "lm", id="bf16-clipped",
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32)),
    # Sized at 128 (a qualification run at the attention fix-forward of train 1473, 6475891db6): train 1368's
    # F2, a masked call's hidden keys -inf and its massless rows weighed nothing on the reference path,
    # moved the periodic stack's rounding, and 64 seeds left it Inconclusive.
    pytest.param("float32", 0.0, True, "lm", id="periodic",
                 marks=pytest.mark.check1_shards(seeds=128, per_task=32)),
    pytest.param("float32", 0.0, False, "branched", id="branched",
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32)),
    pytest.param("float32", 0.0, False, "scalar", id="scalar-loss",
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32)),
])
def test_an_accumulating_scanned_step_matches_unrolled(dtype, clip, periodic, objective, request):
    """A scanned step accumulating a window of two batches each split in two, its parts of unequal token
    counts (padding scored as none), leaves its parameters and optimizer state after two updates on par
    with the unrolled step's (check 1, against one device's float64 unrolled step), on two devices
    splitting its parameters: pooling its gradient in its backward (`Transaction._planned_accumulation`),
    clipped with narrow copies, over a periodic stack or under a scalar loss; or accumulating it as an
    unscanned step does where its loss reads a run in a branch (`_read_once`), which every loss whose runs
    pool nothing shares (`test_an_accumulating_scanned_step_holds_no_extra_gradient_buffer` holds which
    pool none)."""
    _on_par_unrolled(dtype, clip, objective, periodic=periodic, batches=2, split=2,
                     seeds=marked_seeds(request))


def _on_par_unrolled(dtype: str, clip: float, objective: str, *, periodic: bool, batches: int, split: int,
                     seeds: int = ACCUMULATING_SEEDS):
    """Check 1 of a scanned step against the unrolled step, each over four batches of four rows, an update
    every `batches` of them each split in `split`, `objective`'s loss (`OBJECTIVES`), in `dtype`, clipped
    at `clip`, over a periodic stack where `periodic`, on two devices splitting its parameters, against
    one device's float64 unrolled step."""
    from test_stage_local import drawn_states

    extra = ({"num_layers": 4, "layer_types": ("sliding_attention", "full_attention") * 2,
              "kinds": {"sliding_attention": {"window": 4}}}
             if periodic else {"num_layers": 2})
    optimizer = OptimConfig(optimizer=AdamW(weight_decay=0.1), lr=1e-2, clip=clip)

    def built(*, exact: bool = False) -> Trainer:
        model = decoder(dtype="float64" if exact else dtype, **extra)
        mesh = MeshSpec() if exact else MeshSpec(fsdp=2)
        scored = OBJECTIVES[objective](model, SEQ, pad_id=0)
        run = Trainer(scored, optimizer, key=jax.random.key(0), mesh=mesh,
                      accumulation=batches, split=split, checkpoints=None, tracker=None,
                      layout=Layout(min_shard=TINY_SHARD))
        run.device_mesh = mesh.build(jax.devices()[:1 if exact else 2])
        run.validate(steps=4)
        return run

    initial = drawn_states(lambda: unrolled(built)().initial_state(), decoder(dtype=dtype, **extra).init,
                           jnp.zeros((1, SEQ), jnp.int32))

    def draw(seed):
        # Four batches of four rows, two updates of two batches each, no token the padding one. Each batch
        # splits into its even rows and its odd ones, the odd part's second row ending in padding of the
        # batch's own length, so no two parts count as many tokens; each batch's first token even where it
        # is the first of its update and odd where it is the second, so a branching loss takes both of its
        # ways in one update.
        batches = []
        for at in range(4):
            rows = token_rows(VOCAB, 4, SEQ + 1, seed=4 * seed + at, low=1)["text"]
            rows[3, SEQ + 1 - (at + 2):] = 0
            rows[0, 0] = 2 if at % 2 == 0 else 1
            batches.append(rows)
        return np.stack(batches), np.int64(seed)

    def pairings(inputs):
        # The two microbatches take alternate rows. Try all three pairings of four rows in
        # both arms. A nearly cancelling first gradient can move Adam by a full learning rate.
        rows, seed = inputs
        return inputs, (rows[:, [0, 2, 1, 3]], seed), (rows[:, [0, 1, 3, 2]], seed)

    compared_steps(built, initial, lambda rows, _: ({"text": row} for row in rows), draw,
                   f"a scanned step over {objective}", seeds=seeds, updates=4 // batches, dtype=dtype,
                   orders=pairings if periodic else None)


def compared_steps(build, initial, data, draw, label, *, seeds, updates, dtype=None, backbone=False,
                   orders=None):
    """One executable per arm. Give every arm its own copy of the same draw before donation."""
    from arm_forms import as_given, dew_programs
    from test_stage_local import wide

    def stepped(scan, *, exact=False):
        stack = "scanned" if scan else "plain"
        copies = "on" if dtype == "bfloat16" and not exact else "off"
        mode = stacked_as(stack) if dtype is None else under_kernels(layer_scan=stack, narrow_copies=copies)
        trainer = program = None

        @(as_given if exact else dew_programs)
        @mode
        def run(*inputs):
            nonlocal trainer, program
            if trainer is None:
                trainer = build(exact=exact)
            first = initial(int(inputs[-1]))
            state = trainer._as_step(wide(first) if exact else jax.tree.map(jnp.copy, first))
            for batch in data(*inputs):
                placed = shard_batch(trainer.device_mesh, batch)
                if program is None:
                    program = trainer.compile(state, placed)
                state, *_ = program(state, placed)
            saved = trainer.stored(state)
            moments = saved.opt_state
            if backbone:
                # The head's shift-invariant bias has only rounding noise in its second moment.
                moments = jax.tree_util.tree_map_with_path(
                    lambda path, leaf: leaf if "backbone" in jax.tree_util.keystr(path) else None, moments)
            assert int(saved.updates) == updates
            return jax.device_get({"params": saved.variables["params"], "opt_state": moments})
        return run

    assert_as_exact(stepped(scan=True), dew_path(stepped(scan=False)), draw, label, seeds=seeds,
                    truth_fn=stepped(scan=False, exact=True), orders=orders)
