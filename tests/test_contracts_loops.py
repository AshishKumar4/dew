"""Derivative contracts of a looped block's own seams (`contract_support.assert_contract`): a residual-read
pass's span (`dew.nn.backbones.spanned`); and of the window a cut's gradient reads (`loop_window`)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from contract_support import assert_contract, normal_draw
from flax import linen as nn
from map_judge import marked_seeds
from reference_error import as_given, assert_as_exact, assert_rows_near, dew_path, widened

from dew.nn.backbones.decoder_block import REMAT_POLICIES, Mixture, RematPolicy
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.kernels import generation
from dew.nn.moe import ROUTER_COLLECTION
from dew.nn.pass_rules import ResidualReads, TimeReads
from dew.nn.programs import equations, scan_counts
from dew.nn.residuals import Residual

WINDOW_READS = ResidualReads(block_size=3, read_at=TimeReads(knots=2, anchor_shift=True), previous_weight=0.0,
                             adapter_rank=4, memory_lanes=1, identity_keys=True, core_read=True)
"""The rule of the window tests' later passes: every read a residual-read pass makes, its sub-blocks three
layers each."""

NARROW = {"num_layers": 8, "emb_features": 32, "num_heads": 4, "num_kv_heads": 2, "head_dim": 8,
          "mlp_features": 64}
"""A decoder whose keys and values its queries' heads share in pairs."""


WINDOWS = 33
"""The independent windows a check-1 draw of `_windows` holds. A loop's memory has scalar rates and a step's
forward derivative is one number, whose errors a window gives once: counted a window a draw, two passes left
a rate's undecided at 128 draws, and a scalar's test wants 32 examples a draw (`reference_error`)."""


def _draws(model, shape: tuple[int, int] = (2, 12)):
    """Draws of a window's step at each of a sequence of places, stacked on a leading axis and made at once:
    `model`'s parameters, their reads moved off their starts, tokens of `shape`, a cotangent of its logits and
    a tangent of its parameters, each place's from its own key and NumPy stream. A window's draws made one a
    call were a check-1 draw's 33 initializations, moves and transfers apart."""
    from test_loop import VOCAB
    from test_residual_reads import moved_reads

    @jax.jit
    @jax.vmap
    def started(seed, tokens):
        return moved_reads(nn.unbox(model.init(jax.random.key(seed), tokens, train=True)), seed)

    def drawn(places) -> tuple:
        streams = [np.random.default_rng([19425, place]) for place in places]
        tokens = np.stack([stream.integers(1, VOCAB, shape) for stream in streams]).astype(np.int32)
        variables = started(jnp.asarray(list(places), jnp.int32), jnp.asarray(tokens))
        tangent = jax.tree.map(lambda leaf: jnp.asarray(
            np.stack([0.1 * stream.normal(size=leaf.shape[1:]) for stream in streams]), leaf.dtype),
            variables["params"])
        cotangent = np.stack([0.1 * stream.normal(size=(*shape, VOCAB)) for stream in streams])
        return variables, jnp.asarray(tokens), jnp.asarray(cotangent, jnp.float32), tangent
    return drawn


def _drawn(model, shape: tuple[int, int] = (2, 12)):
    """A draw of a window's step at a seed: the seed's alone of `_draws`."""
    draws = _draws(model, shape)
    return lambda seed: jax.tree.map(lambda leaf: leaf[0], draws([seed]))


def _first_window(draws) -> tuple:
    """Place 0's draw of `draws` (`_draws`), of the program a check-1 draw of `_windows` compiled."""
    return jax.tree.map(lambda leaf: leaf[0], draws(range(WINDOWS)))


def _windows(draws, last):
    """A check-1 draw of `WINDOWS` windows `draws` draws apart (`_draws`), `last(place)` each one's last
    operand: the first axis of every leaf is the windows', as `_each` takes them and `assert_as_exact`'s
    `examples` counts them."""
    def drawn(seed: int):
        places = range(WINDOWS * seed, WINDOWS * (seed + 1))
        return (*draws(places), jnp.asarray([last(place) for place in places], jnp.int32))
    return drawn


def _each(step):
    """`step` of each of a draw's windows (`_windows`), one after another."""
    return lambda *windows: jax.lax.map(lambda window: step(*window), windows)


def _step(model, *, scan: str | None = None, forward: bool = False):
    """`model`'s training step at a count of passes given per call, its layers' runs as the run chooses or as
    `scan` names, its loss the logits along a draw's cotangent and a hundredth of its routers' scores'
    squares: the loss's derivative along the draw's tangent, taken forward where `forward`, else read off the
    gradients; its logits, those scores and every gradient. A site of it traces no terms: the only rows its
    truth holds at zero are the token table's that no token reads, zero in every arm."""
    def run(variables, tokens, cotangent, tangent, count):
        def loss(params):
            logits, sown = model.apply({**variables, "params": params}, tokens, train=True,
                                       mutable=[ROUTER_COLLECTION], loop_passes=count)
            scores = [leaf for leaf in jax.tree.leaves(sown) if jnp.issubdtype(leaf.dtype, jnp.floating)]
            balance = sum((jnp.sum(jnp.square(leaf)) for leaf in scores), jnp.zeros((), logits.dtype))
            return jnp.sum(logits * cotangent) + 0.01 * balance, (logits, scores)

        with generation.chosen(**({} if scan is None else {"layer_scan": scan})):
            if forward:
                # Apply the same linear map in both directions. Its
                # transpose is what grad constructs, without running
                # a second primal just to take the directional derivative.
                value, push, (logits, scores) = jax.linearize(loss, variables["params"], has_aux=True)
                along = push(tangent)
                gradients, = jax.linear_transpose(push, tangent)(jnp.ones_like(value))
            else:
                gradients, (logits, scores) = jax.grad(loss, has_aux=True)(variables["params"])
                along = sum(jnp.vdot(leaf, held) for leaf, held in zip(
                    jax.tree.leaves(tangent), jax.tree.leaves(gradients), strict=True))
        return along, logits, scores, gradients
    return run


def _window_shapes(model, shape: tuple[int, int]):
    """One step's operands for tracing or lowering. A tangent has its
    parameters' tree and a cotangent has one row per predicted logit.
    """
    ids = jax.ShapeDtypeStruct(shape, jnp.int32)
    variables = jax.eval_shape(lambda x: nn.unbox(model.init(jax.random.key(0), x, train=True)), ids)
    scores = jax.ShapeDtypeStruct((*shape, model.vocab_size), jnp.float32)
    return variables, ids, scores, variables["params"], jax.ShapeDtypeStruct((), jnp.int32)


def _endpoint_rows(program, passes: int, stream: tuple[int, ...]) -> int:
    """The most endpoint rows one scan saves per pass, counting both whole banks and runs saved beside
    them. The entry stream has one row and a chunk's internal endpoints have an extra axis."""
    def rows(scan):
        _, carried = scan_counts(scan)
        saved = scan.outvars[carried:]
        return sum(shape[1] for out in saved if (shape := getattr(out.aval, "shape", ()))[2:] == stream
                   and shape[1] > 1)

    return max((rows(eqn) for eqn in equations(program)
                if eqn.primitive is jax.lax.scan_p and eqn.params["length"] == passes), default=0)


def _manual_step(model, draw, *, passes: int) -> jax.Array:
    """`_step` of `model` at `passes` passes on each half of a draw's rows, inside a `shard_map` whose Manual
    axis it checks (`check_vma`): each half's logits' and gradients' squares, summed."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.kernels import options

    mesh, rows = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("data",)), PartitionSpec("data")
    variables, tokens, cotangent, tangents = draw

    @functools.partial(jax.shard_map, mesh=mesh, in_specs=(PartitionSpec(), rows, rows, PartitionSpec()),
                       out_specs=rows, check_vma=True)
    def halves(variables, tokens, cotangent, tangents):
        _, logits, _, gradients = _step(model)(variables, tokens, cotangent, tangents, jnp.int32(passes))
        return sum(jnp.sum(jnp.square(leaf)) for leaf in jax.tree.leaves((logits, gradients)))[None]

    placed = jax.device_put((tokens, cotangent), NamedSharding(mesh, rows))
    with generation.chosen(layer_scan="scanned"):
        return options.jit(halves)(variables, *placed, tangents)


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
    from model_support import initialized
    from test_loop import tiny

    from dew.nn.cross_attention import CrossAttention
    from dew.nn.inputs import CONTEXT, CONTEXT_LENGTHS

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
    variables = initialized(model, ids, **conditioning)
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


CHUNKED = dataclasses.replace(REMAT_POLICIES["minimal_with_context"], spanned_local=True, spanned_chunk=2)
"""A rung under which a span's reverse recomputes its sub-blocks, two at once."""


def _window(*, remat: bool, exits: bool = False, gathered: bool = False, dtype="float32", blocks=2,
            outer=1, **fields):
    """A decoder of experts looping its sub-blocks six passes, its gradient cut to the last four, its
    passes recomputed under `CHUNKED` where `remat`, else keeping what they save. The window has `outer`
    layers on either side."""
    from test_loop import tiny

    end = outer + blocks * WINDOW_READS.block_size
    loop = Loop(6, layers=(outer, end), step_norm=False, remat=remat, backprop_steps=4, sampler="exp",
                exits=exits, gathered=gathered, rule=WINDOW_READS)
    return tiny(**{"num_layers": end + outer, "dtype": dtype, "loop": loop,
                   "remat": CHUNKED if remat else None, "mixture": Mixture(experts=4, top_k=2), **fields})


@pytest.mark.parametrize("blocks", [
    pytest.param(2, id="one-run", marks=pytest.mark.check1_shards(seeds=8, per_task=8)),
    # Its twelve layers' three programs take most of a task to trace and compile: two tasks draw its seeds.
    pytest.param(4, id="two-runs", marks=pytest.mark.check1_shards(seeds=8, per_task=4))])
def test_a_cut_residual_read_window_computes_what_keeping_its_residuals_does(blocks, request):
    """A cut window whose recomputed passes read their residuals over grouped sub-blocks of experts
    (`loop_window._dedup_window_passes`) computes what the window keeping its residuals does, at counts of 2,
    4 and 6 passes: its loss, logits, routers' scores and gradients, and its derivative forward."""
    # The first case crosses both boundaries of the window. The second
    # crosses the bank boundary inside it, with two full banks of experts.
    recomputed, kept = (_window(remat=remat, blocks=blocks, bank_layers=6, outer=int(blocks == 2))
                        for remat in (True, False))
    assert_as_exact(_each(_step(recomputed, forward=True)), dew_path(_each(_step(kept))),
                    _windows(_draws(kept), lambda place: (2, 4, 6)[place % 3]),
                    "a window's one history of endpoints", seeds=marked_seeds(request), terms=False,
                    truth_fn=_each(_step(kept.clone(dtype=jnp.float64))), examples=True)


HOSTING = {"an offloaded residual": dataclasses.replace(REMAT_POLICIES["minimal_with_context_offload_q_proj"],
                                                       spanned_local=True, spanned_chunk=2),
           "its passes alone": dataclasses.replace(CHUNKED, spanned_offload=True)}
"""Rungs that keep a cut window's recomputed passes in pinned host memory (`spanned.offloads`), each `CHUNKED`
but for a residual it offloads (`RematPolicy.offload`) or for its loop's passes alone
(`RematPolicy.spanned_offload`)."""


HOSTED = [*((name, False) for name in HOSTING), ("its passes alone", True)]
"""`HOSTING`'s rungs, and its loop's passes alone under a multimodal wrapper (row 20791: the wrapper keeps on
the host what its decoder does, stating no remat of its own)."""
HOSTED_IDS = [name + ", wrapped" * wrap for name, wrap in HOSTED]


def _hosted(hosting: str, wrap: bool):
    """`_window`'s cut window keeping its passes on the device (`CHUNKED`) and its twin under
    `HOSTING[hosting]`, both under a multimodal wrapper where `wrap`."""
    from block_support import wrapped

    device = _window(remat=True)
    host = device.clone(remat=HOSTING[hosting])
    return (wrapped(device), wrapped(host)) if wrap else (device, host)


@pytest.mark.parametrize(("hosting", "wrap"), HOSTED, ids=HOSTED_IDS)
def test_a_cut_window_keeping_its_passes_on_the_host_computes_what_it_does_on_the_device(hosting, wrap):
    """A cut window whose rung keeps its recomputed passes in host memory (`HOSTING`: each pass's entering
    stream, bank and buffers beside its endpoints, `loop_window._window_dedup_forward`) computes what keeping
    them on the device does (`CHUNKED`), value for value, its decoder bare or under a multimodal wrapper: its
    loss along a tangent, logits, routers' scores and gradients, at two passes, its window's earlier steps
    idle, and at six."""
    device, host = _hosted(hosting, wrap)
    draw = _drawn(device)(0)
    # A program a model, which both counts run: a step made again a count was traced and loaded again.
    kept, offloaded = (jax.jit(_step(model)) for model in (device, host))
    for passes in (2, 6):
        want, got = (step(*draw, jnp.int32(passes)) for step in (kept, offloaded))
        for mine, theirs in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
            np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))


@pytest.mark.parametrize(("hosting", "wrap"), HOSTED, ids=HOSTED_IDS)
def test_a_cut_window_keeping_its_passes_on_the_host_keeps_each_pass_stream_there(hosting, wrap):
    """A cut window whose rung keeps its recomputed passes in host memory (`HOSTING`) saves there each of its
    passes' entering streams beside their endpoints, its window's scan's `[passes, *stream]` rows (traced,
    never compiled), its decoder bare or under a multimodal wrapper; and the step a run compiles of it
    pipelines XLA's host offloads, the wrapper answering whether its step keeps anything there as its decoder
    does (`KeepsOnHost`, row 20791)."""
    from jax.core import ShapedArray

    from dew.objectives.lm import LMObjective
    from dew.training import memory

    _, model = _hosted(hosting, wrap)
    decoder = _window(remat=True)
    shape, window = (2, 12), decoder.loop.backprop_steps
    program = jax.make_jaxpr(_step(model))(*_window_shapes(model, shape)).jaxpr
    rows = [aval for eqn in equations(program)
            if eqn.primitive is jax.lax.scan_p and eqn.params["length"] == window
            for out in eqn.outvars[scan_counts(eqn)[1]:]
            if isinstance(aval := out.aval, ShapedArray)
            and aval.shape == (window, *shape, decoder.emb_features)]
    assert rows and all(aval.memory_space is jax.memory.Space.Host for aval in rows), rows
    with generation.assumed("sm103"):
        options = memory.step_compiler_options(LMObjective(model, seq_len=8), devices=1)
    assert options is not None and options.get("xla_gpu_enable_pipelined_host_offloading") is True, options


@pytest.mark.parametrize("blocks", [2, 4], ids=["one run", "two runs"])
def test_a_cut_residual_read_window_keeps_one_history_of_endpoints(blocks):
    """A cut window whose recomputed passes read their residuals over grouped sub-blocks of experts stacks one
    `[passes, sub-blocks, ...]` history of its passes' endpoints, each pass's end the next one's start, where
    two adjacent banks a pass kept them twice: traced, never compiled."""
    recomputed = _window(remat=True, blocks=blocks, bank_layers=6)
    shape = (2, 12)
    program = jax.make_jaxpr(_step(recomputed))(*_window_shapes(recomputed, shape)).jaxpr
    assert _endpoint_rows(program, 4, (*shape, recomputed.emb_features)) == blocks


def _gathering(model, **objective):
    """A trainer of `model`'s gathered loop over two devices' FSDP, its rows' counts of passes drawn."""
    import optax

    from dew.objectives.lm import LMObjective
    from dew.training import Layout, MeshSpec, SampledPasses, Trainer

    mesh = MeshSpec(fsdp=2)
    trainer = Trainer(LMObjective(model, 12, **objective), optax.adam(1e-3), split=1, key=jax.random.key(0),
                      mesh=mesh, checkpoints=None, tracker=None, layout=Layout(min_shard=1, tolerance=1.0),
                      sampled_passes=SampledPasses(law="discrete", cap=6, choices=(2, 4, 6),
                                                   weights=(0.2, 0.5, 0.3)))
    trainer.device_mesh = mesh.build(jax.devices()[:2])
    return trainer


@pytest.mark.mesh(devices=2)
def test_a_gathered_window_trains_on_one_history_of_endpoints():
    """A bf16 run over two devices' FSDP whose gathered window's passes are recomputed, its experts balanced,
    its rows two packed documents each and their counts of passes drawn: its step stacks one history of its
    passes' endpoints, and its loss is finite."""
    from test_loop import VOCAB

    from dew.distributed.batches import shard_batch
    from dew.layout import coordinates
    from dew.objectives.routing import ExpertBalance

    segments = jnp.asarray([[1] * 6 + [2] * 6 + [0]] * 4, jnp.int32)
    positions = jnp.asarray([[*range(6), *range(6), 0]] * 4, jnp.int32)
    text = jnp.asarray(np.random.default_rng(7).integers(1, VOCAB, (4, 13)), jnp.int32)
    run = _gathering(_window(remat=True, gathered=True, dtype="bfloat16"),
                     balance=ExpertBalance(aux_loss_alpha=0.001))
    batch = shard_batch(run.device_mesh, {"text": text, "text_coordinates": coordinates(
        segments=segments, positions=positions, valid=segments > 0, max_segments=2)})
    with generation.chosen(layer_scan="scanned"):
        state = run.place()[0]
        _, loss, *_ = run.compile(state, batch)(state, batch)
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(loss)), loss
    assert _endpoint_rows(run._compiled.planned.candidate.traced, 4, (4, 12, 32)) == 2


@pytest.mark.mesh(devices=2)
def test_a_gathered_windows_gradients_are_those_of_one_that_keeps_its_residuals():
    """Over two devices' FSDP, every pass exiting through the coda, a gathered window whose passes are
    recomputed has the gradients of one that keeps its residuals, the coda's among them, whose leaves lie on
    the caller's mesh."""
    from jax.sharding import NamedSharding, PartitionSpec
    from test_loop import VOCAB

    from dew.nn.backbones.layer_names import group_layers
    from dew.nn.sharding import placing
    from dew.training import Layout

    exiting = {remat: _window(remat=remat, gathered=True, exits=True, mixture=None)
               for remat in (True, False)}
    trainer = _gathering(exiting[True], pass_weights="mean")
    mesh, variables = trainer.device_mesh, trainer.place()[0].variables
    rows, rng = NamedSharding(mesh, PartitionSpec("fsdp")), np.random.default_rng(42)
    tokens = jax.device_put(jnp.asarray(rng.integers(1, VOCAB, (4, 12)), jnp.int32), rows)
    cotangent = jax.device_put(jnp.asarray(0.1 * rng.normal(size=(4, 12, VOCAB)), jnp.float32), rows)

    def gradients(model):
        def loss(params):
            logits, sown = model.apply({**variables, "params": params}, tokens, train=True, mutable=["exits"],
                                       loop_passes=jnp.int32(6))
            return jnp.sum(logits * cotangent) + 0.1 * sum(
                jnp.sum(jnp.square(state)) for state in sown["exits"]["states"])

        with (jax.set_mesh(mesh), placing(Layout(min_shard=1, tolerance=1.0)),
              generation.chosen(layer_scan="scanned")):
            return jax.jit(jax.grad(loss))(variables["params"])

    ours, theirs = (gradients(exiting[remat]) for remat in (True, False))
    coda = [leaves for name, leaves in ours.items() if 7 in (group_layers(name) or ())]
    assert coda and all(np.any(np.asarray(leaf) != 0) for leaf in jax.tree.leaves(coda))
    for mine, held in zip(jax.tree.leaves(ours), jax.tree.leaves(theirs), strict=True):
        mine, held = (np.atleast_2d(np.asarray(leaf, np.float64)) for leaf in (mine, held))
        assert_rows_near(mine.reshape(-1, mine.shape[-1]), held.reshape(-1, held.shape[-1]),
                         "a gathered window's gradients", scaled=1e-4)


@pytest.mark.mesh(devices=2)
def test_a_cut_residual_read_window_steps_under_a_checked_manual_map():
    """A cut window of experts steps inside a `shard_map` whose Manual axis it checks: its skipped passes'
    zeros, its routers' scores and its reverse's sums vary as they must, its loss and gradients finite."""
    window = _window(remat=True)
    assert np.isfinite(np.asarray(_manual_step(window, _drawn(window, (4, 12))(0), passes=2))).all()


def _on_a_b300(model, tokens: tuple[int, int], *, scan: str = "scanned", **kernels):
    """`_step` of `model` over `tokens` rows of tokens, compiled for a B300 off it."""
    from jax.sharding import NamedSharding, PartitionSpec

    mesh = jax.sharding.Mesh(np.asarray(generation.compile_only_gpus("sm103", 1)), ("data",))
    placement = NamedSharding(mesh, PartitionSpec())
    given = jax.tree.map(lambda leaf: leaf.update(sharding=placement), _window_shapes(model, tokens))
    with generation.assumed("sm103"), generation.chosen(**kernels), jax.set_mesh(mesh):
        return jax.jit(_step(model, scan=scan)).lower(*given).compile()


B300_OFFLOADS = {"a span's own, saving": ("saving", False, False),
                 "a span's own, offloading": ("offloading", False, False),
                 "a cut window's endpoints, saving": ("saving", True, False),
                 "a cut window's endpoints, offloading": ("offloading", True, False),
                 "a cut window's banks a pass, offloading": ("offloading", True, True),
                 "a span's own, its passes hosted": ("hosting", False, False),
                 "a cut window's history, its passes hosted": ("hosting", True, False)}
"""The B300 compiles of `test_an_offloading_rungs_spans_and_windows_offload_on_a_b300`, a case each (each
compile a cold train's minutes): a rung saving or offloading a residual, or saving every one and keeping its
loop's recomputed passes on the host (`RematPolicy.spanned_offload`), its passes recomputed by none or a cut
window's, its reads gated a step apart."""


@pytest.mark.parametrize("case", list(B300_OFFLOADS))
def test_an_offloading_rungs_spans_and_windows_offload_on_a_b300(case):
    """A looped step's compile for a B300, its whole stack its loop's block, holds host memory only under a
    rung that offloads a residual (`RematPolicy.offload`), or that keeps its loop's passes on the host
    (`RematPolicy.spanned_offload`) where the loop recomputes them (`Loop.checkpoints`): a span's own, where
    its passes are recomputed by none, and a cut window's recomputed passes, whether it keeps one history of
    their endpoints or, its reads gated a step apart (`ResidualReads.step_gate`), a bank a pass."""
    from test_loop import tiny

    named, recomputed, gated = B300_OFFLOADS[case]
    kept = (Residual.K_PROJ, Residual.V_PROJ)
    saving = RematPolicy(save=(Residual.Q_PROJ, *kept), spanned_local=True)
    rung = {"saving": saving, "hosting": dataclasses.replace(saving, spanned_offload=True),
            "offloading": RematPolicy(save=kept, offload=(Residual.Q_PROJ,), spanned_local=True)}[named]
    # Two passes in the window, of four: a cut a window takes (`loop_window.window_taken`).
    loop = {"steps": 4, "remat": True, "backprop_steps": 2} if recomputed else {"steps": 2, "remat": False}
    rule = dataclasses.replace(WINDOW_READS, block_size=2, step_gate=gated)
    model = tiny(num_layers=4, dtype="float32", remat=rung,
                 loop=Loop(**loop, layers=(0, 4), step_norm=False, sampler="exp", rule=rule))
    used = _on_a_b300(model, (4, 12), attention="xla").memory_analysis().host_temp_size_in_bytes
    assert (used > 0) is (named == "offloading" or (named == "hosting" and recomputed)), (case, used)


def test_a_layers_taps_add_to_it_whichever_mapping_holds_it():
    """A layer's parameters read through their taps (`pass_rules._through_taps`), a frozen mapping among plain
    ones, each leaf beside its own tap and one of no tap as it is."""
    from flax.core import freeze

    from dew.nn.pass_rules import _through_taps

    ones, threes = jnp.ones((2,)), jnp.full((2,), 3.0)
    read = _through_taps(lambda leaf, tap: leaf + tap,
                         {"held": freeze({"tapped": ones, "bare": threes}), "leaf": ones},
                         {"held": {"tapped": threes, "bare": None}, "leaf": threes})
    for got, expected in ((read["held"]["tapped"], 4.0), (read["held"]["bare"], 3.0), (read["leaf"], 4.0)):
        np.testing.assert_array_equal(np.asarray(got), np.full((2,), expected))


SAVED_PULLBACK_SEEDS = 512
"""The saved later-pass pullbacks site's seeds at two passes, a window a draw, sized by `seeds_for` paired
(armada, 12-21)."""


def _saved_later_passes():
    """A loop of six of its eight layers, its later passes reading their residuals, with `Loop.remat` off:
    under a rung that saves (`RematPolicy`), and keeping every residual."""
    from test_loop import tiny

    loop = Loop(6, layers=(1, 7), step_norm=False, backprop_steps=4, sampler="exp", rule=WINDOW_READS)
    saved = tiny(**NARROW, dtype="float32", loop=loop,
                 remat=REMAT_POLICIES["save_dot_with_context_except_mlp"])
    return saved, saved.clone(remat=None)


def test_a_later_pass_without_loop_remat_reuses_saved_pullbacks():
    """With `Loop.remat` off and a rung that saves (`RematPolicy`), later residual-read passes keep their
    sub-blocks' pullbacks (`jax.vjp(..., saveable_args=False)`): at two passes on par with the layers traced
    one by one, its derivative forward and back (check 1)."""
    saved, kept = _saved_later_passes()
    draw = _drawn(kept)
    assert_as_exact(_step(saved, scan="scanned", forward=True), dew_path(_step(kept, scan="plain")),
                    lambda seed: (*draw(seed), jnp.int32(2)), "saved later-pass pullbacks at two passes",
                    seeds=SAVED_PULLBACK_SEEDS, terms=False,
                    truth_fn=_step(kept.clone(dtype=jnp.float64), scan="plain"))


def test_a_later_pass_without_loop_remat_at_six_passes_is_its_references_function():
    """`test_a_later_pass_without_loop_remat_reuses_saved_pullbacks`'s loop at six passes, two of whose
    gradients' float32 errors resolve no paired ratio within 512 seeds, computes the layers traced one by
    one's function in float64 (`_assert_one_function`), stacking no bank of the pass's finished offsets a
    sub-block."""
    saved, kept = _saved_later_passes()
    draw, truth = _drawn(kept), _step(kept.clone(dtype=jnp.float64), scan="plain")
    with jax.enable_x64(new_val=True):
        draws = [(*widened(draw(seed)), jnp.int32(6)) for seed in range(2)]
        theirs = [jax.jit(truth)(*given) for given in draws]
    _assert_one_function(jax.jit(_step(saved.clone(dtype=jnp.float64), scan="scanned", forward=True)), draws,
                         theirs, "saved later-pass pullbacks at six passes")
    variables, tokens, *rest = draw(0)
    program = jax.make_jaxpr(_step(saved, scan="scanned"))(variables, tokens, *rest, jnp.int32(6)).jaxpr
    assert not _endpoint_rows(program, 2, (*tokens.shape, saved.emb_features))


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


def _offloading_window():
    """A four-layer loop of a cut window over two experts, its later passes reading every read of
    `WINDOW_READS` a layer at a time, and the rungs that save and offload its queries' projections
    (`RematPolicy`): the window an unrolled offloaded pass scan is held on."""
    from test_loop import tiny

    rule = dataclasses.replace(WINDOW_READS, block_size=1)
    saving, offloading = (RematPolicy(**{kind: (Residual.Q_PROJ,)}) for kind in ("save", "offload"))
    window = tiny(**{**NARROW, "num_layers": 4}, dtype="float32", mixture=Mixture(experts=2, top_k=2),
                  loop=Loop(4, layers=(1, 3), step_norm=False, backprop_steps=2, sampler="exp", rule=rule))
    return window, saving, offloading


@pytest.mark.mesh(devices=2)
def test_an_unrolled_offloaded_pass_scan_matches_device():
    """With `Loop.remat` off and a rung that offloads (`RematPolicy.offload`), a loop unrolls its scan of
    passes alone before it differentiates (`_Passes.scan`), computing what the rung that saves the residual on
    the device does: over a cut window of experts at a skipped and a full count (check 1), and under a
    `shard_map` whose Manual axis it checks. A count of its passes that cuts nothing and draws dropout masks:
    `test_an_unrolled_offloaded_counts_dropout_draws_what_the_saving_rungs_do`."""
    window, saving, offloading = _offloading_window()
    draws = _draws(window, (4, 8))
    assert_as_exact(_each(_step(window.clone(remat=offloading), scan="scanned")),
                    dew_path(_each(_step(window.clone(remat=saving), scan="scanned"))),
                    _windows(draws, lambda place: (2, 4)[place % 2]), "an unrolled offloading window",
                    seeds=8,
                    truth_fn=_each(_step(window.clone(dtype=jnp.float64), scan="scanned")), terms=False,
                    examples=True)
    offloaded = window.clone(remat=offloading)
    assert np.isfinite(np.asarray(_manual_step(offloaded, _first_window(draws), passes=4))).all()


def test_an_unrolled_offloaded_pass_scan_compiles_for_gpu():
    """`test_an_unrolled_offloaded_pass_scan_matches_device`'s loop compiled for a B300: with no while loop of
    its passes, its sub-blocks' own kept, and offloading."""
    from dew.telemetry.instrumentation import hlo_instructions

    window, _, offloading = _offloading_window()
    compiled = _on_a_b300(window.clone(remat=offloading), (4, 8))
    instructions = hlo_instructions(compiled).values()
    whiles = [each for each in instructions if each.op == "while"]
    assert whiles and not [each for each in whiles if any("window_passes" in at for at in each.traced)]
    assert compiled.memory_analysis().host_temp_size_in_bytes > 0


def test_an_unrolled_offloaded_counts_dropout_draws_what_the_saving_rungs_do():
    """An offloading rung's unrolled scan of passes
    (`test_an_unrolled_offloaded_pass_scan_matches_device`) over a count that cuts
    nothing, whose passes draw dropout masks, a draw after the loop from the same stream among them: its
    logits and gradients are the saving rung's (check 1)."""
    window, saving, offloading = _offloading_window()
    dropping = window.clone(attention_dropout_rate=0.2, mixture=None, loop=dataclasses.replace(
        window.loop, steps=3, backprop_steps=None))

    def drawing(module, tokens):
        logits = module(tokens, train=True, loop_passes=jnp.int32(2))
        noise = jax.random.normal(module.make_rng("dropout"), logits.shape, jnp.float32)
        return logits + 0.05 * noise.astype(logits.dtype)

    def dropped(model):
        def run(variables, tokens, cotangent, _, seed):
            def loss(params):
                logits = model.apply({**variables, "params": params}, tokens, method=drawing,
                                     rngs={"dropout": jax.random.key(seed)})
                return jnp.sum(logits * cotangent), logits

            with generation.chosen(layer_scan="scanned"):
                (_, logits), gradients = jax.value_and_grad(loss, has_aux=True)(variables["params"])
            return logits, gradients
        return run

    # The truth draws its float32 noise as the arms do and adds it in float64, so it runs as given.
    assert_as_exact(_each(dropped(dropping.clone(remat=offloading))),
                    dew_path(_each(dropped(dropping.clone(remat=saving)))),
                    _windows(_draws(dropping, (4, 8)), lambda place: place),
                    "an unrolled offloading count's dropout", seeds=8, examples=True,
                    truth_fn=as_given(jax.jit(_each(dropped(dropping.clone(dtype=jnp.float64))))))


LOOP_SHAPES = {
    "a block's later reads one bank, its passes gathered": ("sharded", 8),
    "two sub-blocks one scan a pass, its passes gathered": ("sharded", 4)}
"""A residual-read loop's shapes (`test_a_looped_steps_reads_sum_their_tables_gradients_once_a_step`): how its
passes read their block of eight layers, and its sub-blocks' size."""


@pytest.mark.parametrize("shape", list(LOOP_SHAPES))
def test_a_looped_steps_reads_sum_their_tables_gradients_once_a_step(shape):
    """A residual-read loop's training step compiled for two compile-only B300s whose fsdp axis splits its
    batch and every weight, its passes reading their block gathered, its batch two microbatches
    (`LOOP_SHAPES`): its eight looped layers' later reads one bank's scan (a block of eight), or each pass's
    two sub-blocks one scan, whose reads a B300 takes in XLA's arithmetic
    (`attention_residuals.scalar_time_prefers_xla`): no all-reduce runs more than once a step. Each read's
    tables are held as one copy a device (`sharding.Replicas`), so each read, a row walk's map or XLA's
    arithmetic on each shard's rows, leaves its device's partial gradient in its copy and the copies'
    broadcast sums them once, where a map's transpose summed the tables whole over the devices at every read,
    once a layer a pass (row 19614)."""
    import optax
    from test_compile_ahead import gpus
    from token_support import token_rows

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels import generation
    from dew.objectives.lm import LMObjective
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.ahead import compile_ahead

    gathered, block = LOOP_SHAPES[shape]
    rule = ResidualReads(block_size=block, read_at=TimeReads(knots=2, anchor_shift=True), previous_weight=0.0,
                         adapter_rank=4, memory_lanes=1, identity_keys=True, core_read=True)
    loop = Loop(steps=2, layers=(1, 9), backprop_steps=1, remat=False, gathered=gathered, step_norm=False,
                rule=rule)
    model = CausalTransformer(vocab_size=256, num_layers=10, emb_features=128, num_heads=2, num_kv_heads=1,
                              head_dim=64, mlp_features=256, max_seq_len=64, dtype="bfloat16", loop=loop)
    # Every weight split over the fsdp axis, however small (`Layout.min_shard`): a weight the layout keeps
    # whole is read whole by its projection's map, whose sum is its own.
    trainer = Trainer(LMObjective(model, 64), optax.adam(1e-3), key=jax.random.key(0), split=2,
                      mesh=MeshSpec(fsdp=2).build(gpus("sm103", 2)), checkpoints=None, tracker=None,
                      layout=Layout(min_shard=1, tolerance=1.0))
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


def _tiny_looped_moe():
    """A looped mixture of four layers whose middle two loop three passes under residual reads, its routers
    changing by pass, its parameters drawn with the reads' leaves away from their zero draw."""
    from test_loop import tiny

    rule = ResidualReads(block_size=1, read_at=TimeReads(knots=2, anchor_shift=True), previous_weight=0.0,
                         adapter_rank=4, memory_lanes=1, identity_keys=True, core_read=True)
    loop = Loop(steps=3, layers=(1, 3), step_norm=False, remat=False, backprop_steps=None, sampler="exp",
                exits=False, router_deltas=True, rule=rule)
    model = tiny(num_layers=4, mixture=Mixture(experts=4, top_k=2), dtype="float32", loop=loop)
    ids = jnp.asarray([[1, 2, 3, 4, 5, 6]], jnp.int32)
    variables = nn.unbox(jax.jit(model.init)(jax.random.key(7), ids))
    rng = np.random.default_rng(707)

    def drawn(path, leaf):
        keys = tuple(str(getattr(key, "key", key)) for key in path)
        if len(keys) > 1 and keys[1].startswith("loop_"):
            return jnp.asarray(rng.normal(0.0, 0.2, leaf.shape), leaf.dtype)
        return leaf

    return model, ids, jax.tree_util.tree_map_with_path(drawn, variables)


def test_a_looped_mixtures_routing_record_holds_an_entry_each_time_a_layer_runs():
    """`CausalTransformer.routing_visits` sizes a routing replay's record as the stack reads it
    (`looping.routed_layers`): the stack's four layers, then each later pass's block of two, at the loop's
    three passes or at a count an engine states; and a record replaying pass 1's own entries (4 and 5)
    otherwise than another, the stack's entries alike, scores otherwise: each pass replays its own."""
    from dew.nn.backbones.looping import routed_layers
    from dew.objectives.rl.sessions import per_entry_routing

    model, ids, variables = _tiny_looped_moe()
    assert model.routing_visits() == routed_layers(model.loop, model.num_layers) == 8
    truncated = model.with_passes(backprop_steps=2)
    assert [truncated.routing_visits(steps) for steps in (1, 2, 3)] == [4, 6, 8]
    with pytest.raises(ValueError):
        model.routing_visits(0)
    routes = np.zeros((1, 6, 8, 2), np.int32)
    routes[..., 1] = 1
    moved = routes.copy()
    moved[:, :, 4:6] = (2, 3)
    session = _routed_session(0, (4, 5, 6, 7), 1.0)
    compact = dataclasses.replace(session.calls[0], routed_experts=moved[0, :, :model.routing_visits(2)])
    expanded = per_entry_routing(dataclasses.replace(session, calls=(compact,)), model, 2)
    np.testing.assert_array_equal(expanded.calls[0].routed_experts, moved[0])
    # One program both records run, where op by op each primitive compiled apart.
    applied = jax.jit(lambda record: model.apply(variables, ids, train=False, loop_passes=3,
                                                 routed_experts=record, routed=jnp.ones((1, 6), jnp.bool_)))
    scored = [applied(jnp.asarray(record)) for record in (routes, moved)]
    assert not np.array_equal(*map(np.asarray, scored))


def _distilling_loop():
    """The looped mixture, its parameters, and a GRPO objective over rows of eight ids that distills its
    reference on its own top ids (OPRD)."""
    from dew.inference.tasks import ResumedSource
    from dew.objectives.rl.grpo import GRPOObjective

    model, _ids, variables = _tiny_looped_moe()
    resumed = ResumedSource(model, variables, (), None)
    return model, variables, GRPOObjective(resumed, seq_len=7, policy_loss="cispo", beta=0.02,
                                           oprd_lambda=0.1, oprd_decay_steps=2, oprd_top_k=4,
                                           oprd_chunk_tokens=4, oprd_teacher_passes=3)


def _routed_session(sample: int, tokens: tuple[int, ...], reward: float):
    """One group's sample `sample`: a call of three prompt ids and `tokens`, drawn at two passes, with its
    experts recorded at every entry of the loop's record (R3)."""
    from dew.inference.rollouts import Draw
    from dew.objectives.rl.sessions import Call, Session, Status

    routes = np.zeros((2 + len(tokens), 8, 2), np.int32)
    routes[:, :, 1] = 1
    drawn = Draw((1, 2, 3), tokens, (-1.0,) * len(tokens), "stop", 0, routed_experts=routes, loop_passes=2)
    return Session("t0", "g0", sample, 0, (Call.of(drawn),), Status.COMPLETED, reward)


def test_distillations_columns_score_beside_the_proximal_policy_under_the_recorded_routing():
    """`scored_rows_with_oprd` scores a call's packed rows, each with its recorded experts and count of
    passes, from one student forward and one teacher forward: its proximal column bit for bit `scored_rows`',
    the student's top four ids and the teacher's finite log-probabilities over them at every trained token;
    a teacher of more passes than the loop runs is refused, and a group whose rewards differ by a float's
    rounding alone is no varied group (`varies`)."""
    from dew.batch import LOOP_PASSES
    from dew.nn.progress import Progress
    from dew.objectives.rl.grpo import GRPOObjective
    from dew.objectives.rl.scheduler import scored_rows, scored_rows_with_oprd
    from dew.objectives.rl.sessions import (
        RESPONSE_MASK_KEY,
        ROUTED_EXPERTS_KEY,
        ROUTED_KEY,
        Session,
        Status,
        pack,
        varies,
    )

    model, variables, objective = _distilling_loop()
    first, second = _routed_session(0, (4, 5, 6), 1.0), _routed_session(1, (4, 5, 7), 0.0)
    packed = pack([first, second], width=8, rows=2)
    packed[LOOP_PASSES] = np.full(2, 2, np.int32)
    assert ROUTED_EXPERTS_KEY in packed and ROUTED_KEY in packed
    updates = Progress(jnp.asarray(0, jnp.int32))
    alone = scored_rows(objective, variables, packed, updates)
    beside, top_ids, teacher = scored_rows_with_oprd(objective, variables, variables, packed, updates)
    np.testing.assert_array_equal(beside, alone)
    assert top_ids.shape == teacher.shape == (2, 8, 4)
    trained = packed[RESPONSE_MASK_KEY] != 0
    assert np.all(top_ids[trained] >= 0) and np.all(np.isfinite(teacher[trained]))
    assert np.all(top_ids[:, 0] == -1)

    # In a one-pass training phase the teacher still runs the original
    # three passes. Compare to two independent full vocabulary scores.
    from rl_split_support import nudged_tree

    short = objective.substituted((model.with_passes(1),))
    frozen = nudged_tree(variables, 5)
    plain = {name: value for name, value in packed.items()
             if name not in (LOOP_PASSES, ROUTED_EXPERTS_KEY, ROUTED_KEY)}
    # A shorter teacher is an explicit choice, independent of the student phase.
    same = GRPOObjective(model, 7, oprd_lambda=0.1, oprd_top_k=4, oprd_teacher_passes=1,
                         variables=variables).substituted((short.model,))
    for student, teacher in ((short, objective), (same, short)):
        assert_distilled_logits(student, teacher, variables, frozen, plain, updates)
    rounded = Session("t0", "g0", 0, 0, first.calls, Status.COMPLETED, 1.0 + 1e-8)
    assert not varies([first, rounded]) and varies([first, second])
    with pytest.raises(ValueError):
        GRPOObjective(model, seq_len=7, oprd_lambda=0.1, oprd_top_k=4, oprd_teacher_passes=4,
                      variables=variables)


def assert_distilled_logits(student, teacher, variables, frozen, batch, progress):
    """Top IDs from the full student head and the full teacher head normalized over those IDs."""
    from dew.objectives.rl.scheduler import scored_rows_with_oprd
    from dew.objectives.rl.sessions import IDS_KEY, RESPONSE_MASK_KEY, packed_coordinates

    inputs, layout = jnp.asarray(batch[IDS_KEY], jnp.int32), packed_coordinates(batch)

    def logits(actor, params):
        return actor.token_scores(params, inputs, coordinates=layout, logits=True).logits

    _, expected = jax.lax.top_k(logits(student, variables), student.oprd_top_k)
    live = batch[RESPONSE_MASK_KEY][:, 1:] != 0
    _, ids, log_probs = scored_rows_with_oprd(student, variables, frozen, batch, progress)
    np.testing.assert_array_equal(ids[:, 1:][live], np.asarray(expected)[live])
    selected = jnp.take_along_axis(logits(teacher, frozen), expected, axis=-1)
    assert_rows_near(log_probs[:, 1:][live], np.asarray(jax.nn.log_softmax(selected))[live],
                     "teacher log-probabilities on the student's support", scaled=2e-5)


def test_distillations_columns_scored_a_chunk_at_a_time_score_as_the_whole_batch():
    """A call's packed rows rescored a chunk at a time (`scored_rows` and `scored_rows_with_oprd` under
    `chunk_rows`), each row's recorded experts and pass count with it, score as the whole batch does: the
    student's top ids alike, its likelihoods and the teacher's within the rounding a batch of another size may
    lay out otherwise, a short last chunk filled to one shape. A chunk's rows score bit for bit as those rows
    do alone, in their order."""
    from rl_split_support import nudged_tree

    from dew.batch import LOOP_PASSES
    from dew.nn.progress import Progress
    from dew.objectives.rl.scheduler import scored_rows, scored_rows_with_oprd
    from dew.objectives.rl.sessions import pack

    _model, variables, objective = _distilling_loop()
    teacher, updates = nudged_tree(variables, 5), Progress(jnp.asarray(0, jnp.int32))
    # Chains of six, eight, five and seven ids, no two of which share a row of eight.
    sampled = ((4, 5, 6), (4, 5, 7, 6, 3), (7, 2), (6, 6, 1, 4))
    sessions = [_routed_session(sample, tokens, float(sample % 2)) for sample, tokens in enumerate(sampled)]
    packed = pack(sessions, width=8, rows=4)
    packed[LOOP_PASSES] = np.full(4, 2, np.int32)

    def scored(rows, chunk_rows=None):
        return (scored_rows(objective, variables, rows, updates, chunk_rows=chunk_rows),
                *scored_rows_with_oprd(objective, variables, teacher, rows, updates, chunk_rows=chunk_rows))

    whole = scored(packed)
    alone = [scored({name: column[rows] for name, column in packed.items()})
             for rows in (slice(0, 2), slice(2, 4))]
    columns = ("likelihoods", "likelihoods beside the teacher", "top ids", "teacher likelihoods")
    for chunk_rows in (2, 3):
        chunked = scored(packed, chunk_rows=chunk_rows)
        for column, once, cut, parts in zip(columns, whole, chunked, zip(*alone, strict=True), strict=True):
            if chunk_rows == 2:
                np.testing.assert_array_equal(cut, np.concatenate(parts), err_msg=column)
            if column == "top ids":
                np.testing.assert_array_equal(cut, once)
            else:
                assert_rows_near(cut.reshape(-1, cut.shape[-1]), once.reshape(-1, once.shape[-1]),
                                 f"{column} scored {chunk_rows} rows at a time", scaled=1e-5)


def test_replayed_cross_pass_memory_matches_forward_gradients_and_drops_carried_sm103_lanes():
    """`_Passes.once` replays `CrossPassMemory` outside `one_pass` through `derivatives.bind` so
    `[lanes, ...]` banks are never retained across recomputed passes: verify exact float64 forward, reverse,
    and forward-mode JVP parity across `backprop_steps` cuts and `step_gate` settings (including
    `SpanOffsets`), and verify compiled sm103 peak live buffers carry zero `loop_memory` lane banks."""
    from cold_compiles import uncached
    from kernel_compile import lowered_for
    from test_residual_reads import VOCAB, ids, moved_reads

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.kernels import generation
    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.nn.protocols import REFINEMENT
    from dew.training.memory import LiveSet

    tokens = ids()
    for step_gate, backprop_steps in ((True, 2), (True, None), (True, 1), (True, 3), (False, 2),
                                      (False, None)):
        reads = ResidualReads(
            block_size=1, read_at=TimeReads(knots=3, anchor_shift=True, shortcut=True),
            adapter_rank=4, step_gate=step_gate, memory_lanes=4)
        loop = Loop(4, step_norm=False, backprop_steps=backprop_steps, exits=False, sampler="spread",
                    rule=reads, remat=True)
        model = CausalTransformer(
            vocab_size=VOCAB, num_layers=2, emb_features=32, num_heads=4, num_kv_heads=2,
            head_dim=8, mlp_features=64, max_seq_len=16, dtype="float64", loop=loop)
        with jax.enable_x64(new_val=True):
            variables = moved_reads(jax.jit(model.init)(jax.random.key(0), tokens), 21830)
            params64 = jax.tree.map(
                lambda x: x.astype(jnp.float64) if jnp.issubdtype(x.dtype, jnp.floating) else x,
                variables["params"])

            def loss_replayed(params, model=model, variables=variables):
                out = model.apply({**variables, "params": params}, tokens, train=True)
                return jnp.sum(jnp.square(jnp.asarray(out)))

            def loss_carried(params, model=model, variables=variables):
                # Mutable `REFINEMENT` keeps the exact same `once()` path with carried `lanes` as truth.
                out, _ = model.apply({**variables, "params": params}, tokens, train=True,
                                     mutable=[REFINEMENT])
                return jnp.sum(jnp.square(jnp.asarray(out)))

            got_val, got_grad = jax.jit(jax.value_and_grad(loss_replayed))(params64)
            ref_val, ref_grad = jax.jit(jax.value_and_grad(loss_carried))(params64)
            if step_gate and backprop_steps == 2:
                tangents = jax.tree.map(jnp.ones_like, params64)
                got_jvp = jax.jit(lambda p, t: jax.jvp(loss_replayed, (p,), (t,))[1])(params64, tangents)
                ref_jvp = jax.jit(lambda p, t: jax.jvp(loss_carried, (p,), (t,))[1])(params64, tangents)
                assert_rows_near(np.asarray(got_jvp, np.float64).reshape(1, 1),
                                 np.asarray(ref_jvp, np.float64).reshape(1, 1),
                                 "replayed memory jvp", scaled=1e-11)
        label = f"replayed memory step_gate={step_gate} cut={backprop_steps}"
        assert_rows_near(np.asarray(got_val, np.float64).reshape(1, 1),
                         np.asarray(ref_val, np.float64).reshape(1, 1), label, scaled=1e-11)
        assert any(np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(got_grad["loop_memory"])), label
        for (path, g_leaf), (_, r_leaf) in zip(
                jax.tree_util.tree_leaves_with_path(got_grad),
                jax.tree_util.tree_leaves_with_path(ref_grad), strict=True):
            assert_rows_near(np.asarray(g_leaf, np.float64).reshape(-1, 1),
                             np.asarray(r_leaf, np.float64).reshape(-1, 1),
                             f"{label} {path}", scaled=1e-11)

    # Compiled sm103 bf16 witness: no `loop_memory` lane bank stays live at the step's memory peak across
    # recomputed passes.
    batch, seq, width, lanes = 2, 256, 256, 4
    reads = ResidualReads(
        block_size=1, read_at=TimeReads(knots=3, anchor_shift=True, shortcut=True),
        adapter_rank=4, step_gate=True, memory_lanes=lanes)
    big = CausalTransformer(
        vocab_size=128, num_layers=3, emb_features=width, num_heads=4, num_kv_heads=2,
        head_dim=width // 4, mlp_features=4 * width, max_seq_len=seq, dtype="bfloat16",
        loop=Loop(4, layers=(1, 2), step_norm=False, backprop_steps=2, exits=False, sampler="spread",
                  rule=reads, remat=True))
    tok_sp = jax.ShapeDtypeStruct((batch, seq), jnp.int32)
    v_big = jax.eval_shape(big.init, jax.random.key(0), tok_sp)

    def sm103_loss(params, toks):
        out = jnp.asarray(big.apply({**v_big, "params": params}, toks, train=True), jnp.float32)
        return jnp.sum(jnp.square(out))

    with uncached(), generation.chosen(attention="xla"):
        comp = lowered_for(jax.value_and_grad(sm103_loss), (v_big["params"], tok_sp), "sm103").compile()
    live = LiveSet.of(comp, frozenset(), profiled=True)
    assert live is not None
    lane_bytes = lanes * batch * seq * width * 2
    peak_mem_updates = [(sz, cnt, op) for sz, cnt, op, _ in live.heaviest(40)
                        if "loop_memory" in op and sz >= lane_bytes]
    assert not peak_mem_updates, peak_mem_updates
    from dew.telemetry.instrumentation import hlo_instructions

    mem_loops = [ins.op for ins in hlo_instructions(comp).values()
                 if ins.op in ("while", "dynamic-update-slice")
                 and any("loop_memory" in tr.op_name for tr in ins.traced)]
    assert not mem_loops, mem_loops
