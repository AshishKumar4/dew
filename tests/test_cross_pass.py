"""Cross-pass messages (`Loop.messages`, `dew.nn.cross_pass`): a looped block whose passes each enter at the
block's input and couple through the bank of block summaries the pass before left, merged into every
sublayer input of the next. A merge is its formula; at its gates' draw (zero) the loop computes the decoder
it repeats; at drawn gates it computes the passes unrolled from the stack's own spans, scanned, cut,
recomputed and decoded alike; and it trains, resumes and loads as a loop does (check 1 throughout)."""

import dataclasses
import functools
from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import selection_margins
from flax import linen as nn
from map_judge import marked_seeds
from model_support import (
    TINY_DECODER,
    assert_leaves_equal,
    attending,
    compiled_apply,
    decode_steps,
    decode_with,
    ids_beside,
    model_draw,
    prefixes_forward,
    with_logit_cotangent,
)
from reference_error import as_given, assert_as_exact, dew_path, equations, with_gradients

from dew.nn.attention_residuals import AttentionResiduals
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.embeddings import prepared_embeddings
from dew.nn.cross_pass import CrossPass, CrossPassMerge
from dew.nn.hyper_connections import HyperConnections
from dew.nn.pass_rules import TimeReads
from dew.optim import AdamW
from dew.registry import mixers
from dew.training import TrainerAdvanced

VOCAB = 37

DELTA_NETS = {'linear_attention': {'mixer': {'class': 'gated_delta_net', 'fields': {
    'linear_num_key_heads': 2, 'linear_num_value_heads': 4, 'linear_key_head_dim': 6,
    'linear_value_head_dim': 8, 'linear_conv_kernel_dim': 4}}}}
"""Gated delta nets, a hybrid's recurrent layers, whose one input site their mixer reads."""

SEEDS = {"merge": 8, "zero gates": 32, "decode": 32, "packed": 8, "packed gradients": 8, "packed watched": 8,
         "retrofitted": 8, "shared cache": 8}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` on armada (XP-SIZE, the most
any of a site's cases asked)."""

MESSAGES = CrossPass(block_size=2, rank=4)
"""Messages over blocks of two layers through a controller of rank 4."""

CLOCKED = dataclasses.replace(MESSAGES, memory_lanes=2, read_at=TimeReads(3), core_read=True)
"""`MESSAGES` reading a memory of two lanes beside its bank, its controllers on a pass clock of three knots,
and each pass's output once more as it leaves the block."""

QSA_INDEXER = {"indexer_n_heads": 2, "indexer_head_dim": 16, "indexer_budget": 4, "indexer_compress_ratio": 2}
"""A QSA layer's indexer keeping two blocks of two keys and the last keys past them: it picks among a row's
keys from six on."""


SCANNED_FORMS = ("scanned", "periodic")
"""The forms whose decoder scans its stack (`decoder`)."""


@pytest.fixture(autouse=True)
def scanned_forms(request):
    """A test of a form `decoder` scans (`SCANNED_FORMS`, its `form` or its case's first element) runs its
    decoders' stacks scanned (`generation.chosen(layer_scan="scanned")`), every other form's a layer at a
    time."""
    from dew.nn.kernels import generation

    named = getattr(getattr(request.node, "callspec", None), "params", {})
    case = named.get("case")
    form = named.get("form", case[0] if isinstance(case, tuple) else None)
    with generation.chosen(layer_scan="scanned" if form in SCANNED_FORMS else "plain"):
        yield


def decoder(form: str, **loop) -> CausalTransformer:
    """A tiny decoder of four layers in `form`: attention alone ('attention'), a hybrid of gated delta nets
    and attention ('hybrid'), attention under Kimi K3's attention residuals in blocks of two ('depth'),
    attention over four hyper-connection streams ('streams'), the hybrid whose attention is QSA's, each
    layer reading the keys its indexer picks (`QSA_INDEXER`), passing `CLOCKED` ('clocked'), or
    six attention layers scanned as one run ('scanned'), or a hybrid whose block of four is
    two periods of a delta net and an attention layer, scanned (a periodic run, 'periodic'), each scanned
    as its test runs it (`scanned_forms`); its block
    [`first`, end) looped as `loop` says where it says anything, passing `MESSAGES` (blocks of four where
    scanned)."""
    fields = {"vocab_size": VOCAB, **TINY_DECODER, "num_layers": 4,
              "tie_embeddings": False}
    if form == "scanned":
        fields |= {"num_layers": 6}
    if form == "periodic":
        fields |= {"num_layers": 5, "kinds": DELTA_NETS,
                   "layer_types": ("full_attention",) + ("linear_attention", "full_attention") * 2}
    if form in ("hybrid", "clocked"):
        fields |= {"layer_types": ("linear_attention", "full_attention") * 2, "kinds": DELTA_NETS}
    if form == "depth":
        fields |= {"attention_residuals": AttentionResiduals(block_size=2)}
    if form == "streams":
        fields |= {"hyper_connections": HyperConnections()}
    if form == "clocked":
        fields |= {"mixer": mixers.build("qsa_attention", **QSA_INDEXER)}
    if loop:
        block = {"depth": (2, 4), "scanned": (1, 6), "periodic": (1, 5)}.get(form, (1, 4))
        scanned = form in ("scanned", "periodic")
        messages = (dataclasses.replace(MESSAGES, block_size=4) if scanned else CLOCKED if form == "clocked"
                    else MESSAGES)
        loop = {"messages": messages, "step_norm": False, "layers": block, **loop}
        fields["loop"] = Loop(**loop)
    return CausalTransformer(**fields)


def gated(variables, seed: int):
    """`variables` with every merge's gates drawn off zero, small normals (`CrossPassMerge`'s forget, gain
    and added projections, its depth mixture's kernel), so each later pass reads the bank."""
    rng = np.random.default_rng(seed)

    def drawn(path, leaf):
        names = [getattr(key, "key", "") for key in path]
        merged = any(str(name).startswith("cross_pass_") for name in names) and names[-1] in (
            "forget", "gain", "added", "kernel", "clock")
        if merged or "loop_core_read" in names:
            return jnp.asarray(rng.normal(scale=0.3, size=leaf.shape), leaf.dtype)
        return leaf
    return jax.tree_util.tree_map_with_path(drawn, variables)


def test_a_messaged_loops_rows_exiting_whole_run_each_later_pass_with_their_memory_over_those_looping():
    """A loop passing messages beside memory lanes (`CLOCKED`), its rows exiting whole at its threshold
    (`exit_by='row'`), runs each later pass over the least of the batch's halvings holding its rows still
    looping (`loop_stopping.compacted`), the lanes' rows (`[lanes, B, S, D]`) gathered and scattered with the
    bank's: its threshold between the fourth and fifth rows' first exit chances, the later passes run on four
    rows, its logits those of a call whose passes run over every row (one opening a collection beside the exit
    passes)."""
    from dew.nn.protocols import EXIT_PASSES, EXITS

    looped = decoder("clocked", steps=3, exit_gate=True, exit_at="block", exit_by="row", exit_threshold=0.5)
    ids = jnp.asarray(np.random.default_rng(0x12927).integers(0, VOCAB, (8, 6)), jnp.int32)
    drawn = gated(looped.init(jax.random.key(0), ids), 0x1292B)
    gate = np.random.default_rng(0x1292C).normal(0, 2.0, (looped.emb_features + 1,))
    variables = {**drawn, "params": {**drawn["params"], "early_exit_gate": {
        "kernel": jnp.asarray(gate[:-1, None], jnp.float32), "bias": jnp.asarray(gate[-1:], jnp.float32)}}}
    _, sown = looped.apply(variables, ids, mutable=[EXITS])
    logit = np.asarray(sown[EXITS]["logits"][0], np.float64).reshape(8, -1)[:, 0]
    first = np.sort(1 / (1 + np.exp(-logit)))
    threshold = float((first[3] + first[4]) / 2)
    looped = looped.clone(loop=dataclasses.replace(looped.loop, exit_threshold=threshold))

    def scored(opened):
        return jax.jit(lambda values: looped.apply(values, ids, mutable=opened))(variables)
    (logits, compacted), (whole, _) = scored([EXIT_PASSES]), scored([EXIT_PASSES, "intermediates"])
    (widths,) = compacted[EXIT_PASSES]["widths"]
    assert 4 in np.asarray(widths).tolist(), widths
    np.testing.assert_array_equal(np.asarray(logits), np.asarray(whole))


def gated_draw(model, shape=(2, 12), salt=0):
    """`model_draw`'s draw with the merges' gates drawn off zero (`gated`)."""
    draw = model_draw(model, shape, VOCAB)

    def drawn(seed):
        variables, ids = draw(seed)
        return gated(variables, seed + salt), ids
    return drawn


def _messages_by_hand(module, ids):
    """`module`'s logits with its messages' passes unrolled from the stack's own spans: the prelude once,
    then each pass from the block's input a message block at a time at its clock, each block's summary
    banked for the next pass beside its memory's read, its output read once more, the next pass moving the
    memory toward its last summary at its own clock before reading it, the bank and memory the pass
    `backprop_steps` cuts at held from the gradient, and the coda on the last pass's output."""
    from dew.nn.backbones.call_metadata import call_metadata
    from dew.nn.cross_pass import clocked

    loop = module.loop
    first, end = loop.layers or (0, module.num_layers)
    inputs = {"train": False, "decode": False, "per_layer_input": None,
              "attention_metadata": call_metadata(module, ids, *(False, *(None,) * 9))}
    x = module._expand(prepared_embeddings(module.scaled_embeddings(module.token_embeddings(ids)), None))
    entered = module.stack(x, span=(0, first), **inputs) if first else x
    cut = None if loop.backprop_steps is None else loop.steps - loop.backprop_steps
    spec = loop.messages
    bank, lanes, pending, h = None, None, None, entered
    for step in range(loop.steps):
        bank, lanes, pending = jax.lax.stop_gradient((bank, lanes, pending)) if step == cut else (
            bank, lanes, pending)
        at = spec.clock(step)
        read = bank
        if lanes is not None:
            lanes = module.loop_memory.update(lanes, pending, at)
            read = jnp.concatenate([bank, module.loop_memory.read(lanes, at).astype(bank.dtype)[:, :, None]],
                                   axis=2)
        h, summaries = entered, []
        with clocked(at):
            for span in spec.blocks(first, end):
                h = module.stack(h, span=span, prior_bank=read, **inputs)
                summaries.append(module.residual_summary(h))
        if spec.core_read:
            sources = (module.residual_summary(entered), *summaries)
            h = module.residual_moved(h, module.loop_core_read(sources, at))
        bank = jnp.stack(summaries, axis=2)
        if spec.memory_lanes:
            pending = summaries[-1]
            lanes = jnp.zeros((spec.memory_lanes, *pending.shape), pending.dtype) if lanes is None else lanes
    if end < module.num_layers:
        h = module.stack(h, span=(end, module.num_layers), **inputs)
    return module.logits_from_hidden(module.head_states(module.exit_states(module._collapse(h)[1])))


def _results(forward):
    """`forward`'s logits and every parameter's gradient under a cotangent of them, one program."""
    def run(variables, ids, cotangent):
        logits, gradients = with_gradients(lambda variables: forward(variables, ids))(variables, cotangent)
        return {"logits": logits, "gradients": gradients}
    return jax.jit(run)


def _step_draw(looped, *, selects: bool = False, shape=(2, 12)):
    """A seed's gated draw of `looped` and a cotangent of its logits; where its attention `selects` its keys
    (the 'clocked' form's QSA indexer, its keys the k site's input a pass's messages merge into), the seed's
    first draw whose selections clear `selection_margins.MARGIN`, so both runs compared select alike: near a
    tie the order each rounds in moves a block across the budget's edge."""
    draw = with_logit_cotangent(gated_draw(looped, shape, salt=0xC402), VOCAB, 0xC403 + looped.loop.steps)
    if not selects:
        return draw
    captured = selection_margins.capture(looped)

    def clears(inputs):
        variables, ids, _ = inputs
        return selection_margins.margin({}, captured(variables, ids), "the clocked decoder") >= (
            selection_margins.MARGIN)
    return selection_margins.clearing(draw, clears)


def _unrolled(looped, dtype):
    return _results(functools.partial(looped.clone(dtype=dtype).apply, method=_messages_by_hand))


@attending("reference")
@pytest.mark.parametrize("case", [
    pytest.param(("hybrid", {"steps": 2}), id="two",
                 marks=pytest.mark.check1_shards(seeds=8, per_task=40, conditioning=256,
                                                conditioning_per_task=128)),
    pytest.param(("hybrid", {"steps": 3, "remat": True}), id="recomputed",
                 marks=pytest.mark.check1_shards(seeds=512, per_task=128)),
    pytest.param(("attention", {"steps": 3}), id="attention",
                 marks=pytest.mark.check1_shards(seeds=512, per_task=128)),
    pytest.param(("depth", {"steps": 3}), id="depth residuals"),
    pytest.param(("streams", {"steps": 3}), id="streams",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=64)),
    pytest.param(("clocked", {"steps": 3}), id="clocked",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=64)),
    pytest.param(("clocked", {"steps": 4, "backprop_steps": 2}), id="clocked-cut",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=64)),
    pytest.param(("scanned", {"steps": 3}), id="scanned-layers",
                 marks=pytest.mark.check1_shards(seeds=128, per_task=32))])
def test_a_loop_passing_messages_computes_its_passes_unrolled(case, request):
    """With nonzero gates, compare logits and every gradient to the passes unrolled by hand.
    The two-pass depth gradients stay undecided after eight draws and their redraws. Against
    the reference as written, `seeds_for` sizes the weighed check at 256 independent draws.
    The clocked forms draw eight rows of 12 tokens: their passes sum in another order than the passes
    unrolled by hand, which agree to a few roundings (a median 3e-7 of in_proj_b's gradient, no draw past
    9e-7, each selection clear by 6e-4 or more), so at two rows of 12 each error is a handful of roundings
    and the ratio of two such errors spread past the tail test's 0.4."""
    form, loop = case
    looped = decoder(form, **loop)
    name = f"{form}, {loop}"
    marked = request.node.get_closest_marker("check1_shards")
    rows = 8 if form == "clocked" else 2
    assert_as_exact(_results(looped.apply), _unrolled(looped, jnp.float32),
                    _step_draw(looped, selects=form == "clocked", shape=(rows, 12)), name,
                    seeds=marked_seeds(request) if marked else 8, truth_fn=_unrolled(looped, jnp.float64),
                    conditioning=marked.kwargs.get("conditioning") if marked else None)


@attending("reference")
@pytest.mark.check1_shards(seeds=32, per_task=16)
def test_a_loop_passing_messages_decodes_as_it_prefills():
    """A hybrid decoder passing messages over three passes, its gates drawn off zero, each pass's cache its
    own, decodes token by token (a prefill of four, then one at a time) what its full passes over each
    prefix compute, its logits on par with theirs in float64 (check 1), its 32 seeds drawn 16 a map task
    (132 s whole in train 1180's CI, row 11793)."""
    looped = decoder("hybrid", steps=3)
    draw = gated_draw(looped, salt=0xC404)
    steps = decode_steps(looped)

    def decoded(variables, ids):
        return decode_with(steps, variables, ids[:, :4], ids[:, 4:], prefilled=True)

    assert_as_exact(decoded, dew_path(prefixes_forward(looped, 4)), draw, "decode", seeds=SEEDS["decode"],
                    truth_fn=prefixes_forward(looped.clone(dtype=jnp.float64), 4))


def _traced(fn, **_):
    """`fn` as it is, no program of its own: a truth's step, which the gate compiles whole."""
    return fn


def _prefilled(model, layers: dict[str, str], compiled=_traced):
    """`model`'s prefill of a draw's tokens from a fresh cache (`decode_steps`, each program `compiled`
    compiles: an arm's `without_ynn`, as the gate compiles two Dew arms): its logits and, for each name of
    `layers`, every entry of the cache layer it names, its cursors among them (check 1 holds an integer
    leaf exactly, so a cursor written back wrong fails beside logits that agree)."""
    made, step = decode_steps(model, compiled)

    def prefilled(variables, ids):
        logits, cache = step(variables, made(variables, ids.shape[0]), ids)
        return {"logits": logits, **{name: jax.tree.leaves(cache[layer]) for name, layer in layers.items()}}
    return prefilled


@attending("reference")
@pytest.mark.parametrize("form", ["hybrid", "periodic"])
def test_a_shared_cache_prefills_as_a_cache_a_pass_does(form):
    """A hybrid decoder passing messages over four passes, its gates drawn off zero, prefills with one
    cache its passes share (`shared_cache`, each pass starting from the cache the step found) what it
    prefills with a cache a pass, on par in float64 (check 1 between two layouts of one model's cache, its
    two programs rounding apart on an AVX2 host): the bank crosses its scanned passes as it crosses them
    apart, its block's layers one at a time or a periodic run of two periods (`PipelineStage`); and the
    hybrid's shared cache it leaves holds, layer by layer, its last pass's entries, those the cache a pass
    keeps of its last pass (`pass_offset`), and the prelude's alike."""
    from dew.nn.backbones.looping import pass_offset

    shared, apart = (decoder(form, steps=4, shared_cache=shared) for shared in (True, False))
    loop = apart.loop
    first, end = loop.layers
    offset = pass_offset(loop, apart.num_layers, loop.steps - 1)
    named = ({f"layers_{index}": f"layers_{index}" for index in range(first)} | {
        f"layers_{first + index}": f"layers_{offset + index}" for index in range(end - first)}
        if form == "hybrid" else {})
    from reference_error import without_ynn

    assert_as_exact(as_given(_prefilled(shared, {name: name for name in named}, without_ynn)),
                    as_given(_prefilled(apart, named, without_ynn)), gated_draw(shared, salt=0xC407),
                    f"{form} shared cache", seeds=SEEDS["shared cache"],
                    truth_fn=_prefilled(apart.clone(dtype=jnp.float64), named))


@attending("xla")
def test_a_loop_passing_messages_trains_sampled_counts_exits_and_narrow_copies():
    """A bf16 decoder passing messages over a block every pass exits through (an exit gate), its passes
    recomputed and drawn per microbatch (`SampledPasses`), its parameters read through narrow copies,
    trains: each step's loss finite, every count drawn its own program, and its merges' gates moved off
    zero, the bank reaching them."""
    from test_loop_sampled import TRAINED, token_batch
    from test_pass_weights import phased_trainer

    from dew.nn.kernels.generation import chosen
    from dew.training.interval import Interval

    model = CausalTransformer(vocab_size=256, emb_features=32, num_layers=3, num_heads=2, mlp_features=48,
                              max_seq_len=128, dtype=jnp.bfloat16,
                              loop=Loop(TRAINED.cap, step_norm=False, layers=(1, 3), exit_gate=True,
                                        remat=True, messages=CrossPass(block_size=1, rank=4)))
    batch = token_batch()
    with chosen(narrow_copies="on"):
        trainer = phased_trainer(model, 0, None, advanced=TrainerAdvanced(sampled_passes=TRAINED),
                                 accumulation=2)
        state, _, _ = trainer.place()
        step = trainer.compile(state, batch)
        interval = Interval(0.0, None, microbatches=0)
        drawn = []
        for index in range(6):
            step.drawn(interval, index)
            drawn.extend(step.counts)
            state, loss, *_ = step(state, batch)
            assert np.isfinite(float(loss)), (index, step.counts)
    assert len(set(drawn)) > 1, drawn
    named = [(jax.tree_util.keystr(path), leaf)
             for path, leaf in jax.tree_util.tree_leaves_with_path(state.variables["params"])]
    gains = [np.asarray(leaf) for name, leaf in named if "cross_pass_" in name and name.endswith("['gain']")]
    assert gains and any(np.any(gain != 0) for gain in gains)


_STEP_DEVICES = 2
"""The compile-only H100s a step-memory cell's rows split over (`_live_past_args`)."""


def _live_past_args(steps: int, messages: CrossPass | None) -> tuple[int, ...]:
    """Read the ordinary step and its MLP inspection step from the same compilation.
    The baseline without messages needs only its ordinary step. Its passes read the block where it lies,
    stated (`Loop.gathered`), as a loop passing messages reads it: no gathered program beside it compiled."""
    from step_memory import MIXER_HEAD, MIXER_LENGTH, MIXER_ROWS, MIXER_WIDTH, STEP_LAYOUT
    from token_support import token_rows

    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.objectives.lm import LMObjective
    from dew.optim import OptimConfig
    from dew.training import MeshSpec, Trainer
    from dew.training.ahead import compile_ahead
    from dew.training.inspection import Inspection

    inspection = Inspection(modules=("*MLP",), every=1) if messages is not None else None
    model = CausalTransformer(
        vocab_size=512, emb_features=MIXER_WIDTH, num_layers=2, num_heads=8, head_dim=MIXER_HEAD,
        mlp_features=4 * MIXER_WIDTH, max_seq_len=MIXER_LENGTH, dtype="bfloat16",
        remat=REMAT_POLICIES["full"],
        loop=Loop(steps, step_norm=False, layers=(0, 2), exit_gate=True, messages=messages,
                  gathered="sharded"))
    trainer = Trainer(LMObjective(model, MIXER_LENGTH, exit_entropy=0.1),
                      OptimConfig(optimizer=AdamW(), lr=1e-3).build(None), key=jax.random.key(0),
                      mesh=MeshSpec(fsdp=_STEP_DEVICES).build(
                          compile_only_gpus("sm90", _STEP_DEVICES, 2**36)),
                      advanced=TrainerAdvanced(layout=STEP_LAYOUT, inspection=inspection), split=1)
    ahead = compile_ahead(trainer, token_rows(512, MIXER_ROWS, MIXER_LENGTH + 1))
    ordinary = ahead.live_bytes - ahead.argument_bytes
    if inspection is None:
        return (ordinary,)
    sampled = ahead.sampled.executable.memory
    return ordinary, sampled.live - sampled.argument


@attending("reference")
def test_a_loop_passing_messages_bounds_its_step_memory_across_unrolled_passes():
    """Across four extra passes, the excess over a message-free loop may grow by the saved banks
    and their summed cotangents alone. Hold both the ordinary step and its MLP inspection step
    to this bound on two compile-only H100s, so a watch cannot defer the merges' gradients. Its attention is
    XLA's (`attending`), alike in both loops, so the four steps compile without the fused kernel's lowering
    (about a third of their time on the fleet)."""
    from step_memory import MIXER_LENGTH, MIXER_ROWS, MIXER_WIDTH

    spec = CrossPass(block_size=1, rank=64)
    # Three passes to seven, each program's later passes under one scan: two passes' one later pass is
    # traced alone, a scan of one being no program of its own (`looping._Passes.fixed`).
    bank_bytes = (MIXER_ROWS // _STEP_DEVICES) * MIXER_LENGTH * 2 * MIXER_WIDTH * 2

    def excess(steps):
        plain, = _live_past_args(steps, None)
        return tuple(memory - plain for memory in _live_past_args(steps, spec))

    # A tighter layout than the baseline at three passes lends the seven-pass bound nothing.
    for mode, three, seven in zip(("ordinary", "inspected"), excess(3), excess(7), strict=True):
        assert seven <= max(three, 0) + 4 * 2 * bank_bytes, (mode, three, seven)


@attending("reference")
def test_a_looped_decoder_runs_under_a_capture_of_every_method():
    """A capture filter may keep every method's output (`capture_intermediates=lambda module, method: True`),
    a method returning a submodule among them: a looped decoder's later pass reads its layers' stored
    variables alone, never what the capture sowed, so it runs and captures methods beside the calls (row
    11882: the layers' structures read the captured submodule as an array and refused it)."""
    model = decoder("attention", steps=2)
    ids = jnp.asarray(np.random.default_rng(11882).integers(0, VOCAB, (2, 12)), jnp.int32)
    variables = gated(model.init(jax.random.key(0), ids), 11882)
    _, captured = model.apply(variables, ids, capture_intermediates=lambda module, method: True,
                              mutable=["intermediates"])
    # Each capture is kept under its method's name: the decoder's `looped`, which runs its passes, among them.
    assert "looped" in captured["intermediates"], sorted(captured["intermediates"])


def products(closed) -> list:
    """`closed`'s dot products, every jaxpr's it holds."""
    return [eqn for eqn in equations(closed) if eqn.primitive.name == "dot_general"]


def qwix_unused(rules: Sequence[dict], spec: CrossPass = MESSAGES) -> list:
    """The rules no op matched (`get_unused_rules`) where a two-pass decoder passing messages by `spec`,
    quantized by Qwix's QAT provider of `rules` (`QtProvider`), its gates off zero (`gated`), takes its
    gradient."""
    qwix = pytest.importorskip("qwix")

    model = decoder("attention", steps=2, messages=spec)
    ids = jnp.asarray(np.random.default_rng(11716).integers(0, VOCAB, (2, 12)), jnp.int32)
    # Its jit off, where Qwix finds a weight by its value.
    made = qwix.QtProvider([qwix.QtRule(**rule) for rule in rules], disable_jit=True)
    quantized = qwix.quantize_model(model, made)
    variables = gated(quantized.init(jax.random.key(0), ids), 11716)

    def loss(params):
        return jnp.sum(jnp.square(quantized.apply({**variables, "params": params}, ids).astype(jnp.float32)))

    jax.grad(loss)(variables["params"])
    return made.get_unused_rules()


def test_a_bf16_merge_contracts_in_bf16_under_the_runs_precision():
    """A merge whose sublayer computes in bf16 takes every product of its depth read and its controller in
    bf16, at the precision the run gives bf16 operands (`dew.nn.precision.operand_precision`: a bf16 run's
    Tensor Cores), not widened to float32 at a precision of its own (row 12918)."""
    merge = CrossPassMerge(MESSAGES, 16, 1e-6)
    read = jnp.ones((2, 5, 16), jnp.bfloat16)
    bank = jnp.ones((2, 5, 3, 16), jnp.bfloat16)
    variables = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16),
                             nn.unbox(merge.init(jax.random.key(0), read, bank)))
    dots = products(jax.make_jaxpr(merge.apply)(variables, read, bank))
    assert dots
    assert {str(var.aval.dtype) for eqn in dots for var in eqn.invars} == {"bfloat16"}


@attending("reference")
def test_a_rule_over_a_merges_own_path_owns_its_matmuls_and_not_its_depth_mixtures_einsums():
    """Rules over a merge's own path (`cross_pass_<k>`, its depth child's not), one over its matmuls and one
    over einsums, which only its depth child computes: the matmuls' rule is used, the einsums' is not (a
    negative control of the merge-matmuls case, row 11805: its path owns no depth mixture)."""
    rules = [{"module_path": r".*cross_pass_[^/]+", "weight_qtype": jnp.int8, "act_qtype": jnp.int8,
              "op_names": (op,)} for op in ("dot_general", "einsum")]
    unused = qwix_unused(rules, dataclasses.replace(MESSAGES, additive=False))
    assert [tuple(rule.op_names) for rule in unused] == [("einsum",)]


def test_a_positional_spelling_keeps_the_fields_it_named_before_inkling_2s_options():
    """`CrossPass` spelled by position as before Inkling 2's options (`normalize_message`, `scaled`,
    `gained`) fills the fields it filled then, its input RMS and epsilon, those options at their defaults
    (row 13136), where options placed between them took its last values."""
    positions = (4, 64, True, True, False, 1e-5)
    assert CrossPass(*positions) == CrossPass(block_size=4, rank=64, additive=True, normalize_values=True,
                                              scale_by_input_rms=False, norm_eps=1e-5)


def merged_by_hand(params, read, bank, spec: CrossPass, eps: float, dtype=jnp.float64):
    """A merge's formula (the module doc of `dew.nn.cross_pass`) in `dtype`, from its parameters: in
    float32 the controller as Inkling 2 Mini's reference writes it, in float64 its truth."""
    with jax.default_matmul_precision("highest"):
        wide = {name: jnp.asarray(value, dtype) for name, value in params.items() if name != "depth"}
        read, bank = jnp.asarray(read, dtype), jnp.asarray(bank, dtype)
        keys = bank * jax.lax.rsqrt(jnp.mean(bank * bank, axis=-1, keepdims=True) + eps)
        depth = {name: jnp.asarray(value, dtype) for name, value in params["depth"].items()}
        query = depth["scale"] * depth["kernel"][:, 0]
        scores = keys @ query
        weights = jax.nn.softmax(scores / np.sqrt(keys.shape[-1]) if spec.scaled else scores, axis=-1)
        mixed = jnp.einsum("bsn,bsnd->bsd", weights, keys if spec.normalize_values else bank)
        message = mixed * jax.lax.rsqrt(jnp.mean(mixed * mixed, axis=-1, keepdims=True) + eps)
        sigma = jnp.sqrt(jnp.mean(read * read, axis=-1, keepdims=True) + eps)
        state = (read / sigma) @ wide["input_down"] + message @ wide["message_down"]
        sent = jnp.tanh(state @ wide["gain"]) * (message if spec.normalize_message else mixed)
        if spec.additive:
            sent = sent + jnp.tanh(state @ wide["added"])
        kept = (1 - jnp.tanh(state @ wide["forget"])) * read
        return kept + (sigma * sent if spec.scale_by_input_rms else sent)


@functools.cache
def _unlooped(form: str, dtype):
    """The decoder of `form` without its loop in `dtype`, its logits and the gradients of its own
    parameters, compiled once for every pass count the zero-gates cases judge against it."""
    model = decoder(form).clone(dtype=dtype)

    def run(variables, ids, cotangent):
        logits, gradients = with_gradients(lambda tree: model.apply(tree, ids))(
            {**variables, "params": _without_merges(variables["params"])}, cotangent)
        return {"logits": logits, "gradients": gradients}
    return jax.jit(run)


def _without_merges(params):
    """`params` without the merges' parameters and the loop's own message modules (`loop_memory`,
    `loop_core_read`), the decoder's own alone."""
    def kept(tree):
        if not isinstance(tree, dict):
            return tree
        return {name: kept(value) for name, value in tree.items()
                if not str(name).startswith("cross_pass_") and name not in ("loop_memory", "loop_core_read")}
    return kept(dict(params))


@pytest.mark.parametrize("spec", [MESSAGES, dataclasses.replace(MESSAGES, additive=False),
                                  dataclasses.replace(MESSAGES, scale_by_input_rms=False,
                                                      normalize_values=False),
                                  dataclasses.replace(MESSAGES, additive=False, scale_by_input_rms=False,
                                                      normalize_message=False),
                                  dataclasses.replace(MESSAGES, additive=False, scale_by_input_rms=False,
                                                      normalize_message=False, scaled=True)],
                         ids=["additive", "gained alone", "unit scale, raw values", "raw message",
                              "raw message, scaled scores"])
def test_a_merge_is_its_formula(spec):
    """A merge of a bank of three summaries into a sublayer input, every parameter drawn off its init,
    computes its formula (`merged_by_hand`) on par with the formula written in float32 (check 1 against
    it in float64), whether its message adds a term of its own, joins at the input's RMS, mixes the
    summaries normed or raw and joins at unit RMS or as the mixture left it, its scores over the root of the
    width or not (Inkling 2's, row 12939)."""
    merge = CrossPassMerge(spec, 16, 1e-6)

    def draw(seed):
        rng = np.random.default_rng([0xC405, seed])
        read = rng.normal(size=(2, 5, 16)).astype(np.float32)
        bank = rng.normal(size=(2, 5, 3, 16)).astype(np.float32)
        # Every parameter drawn off its init, its gates and its depth query among them.
        params = jax.tree.map(lambda leaf: jnp.asarray(rng.normal(scale=0.3, size=leaf.shape), leaf.dtype),
                              nn.unbox(merge.init(jax.random.key(seed), read, bank)))
        return params, read, bank

    def by_hand(dtype):
        def formula(params, read, bank):
            return merged_by_hand(params["params"], read, bank, spec, 1e-6, dtype)
        return jax.jit(formula)

    assert_as_exact(jax.jit(merge.apply), by_hand(jnp.float32), draw, "a merge", seeds=SEEDS["merge"],
                    truth_fn=by_hand(jnp.float64))


ZERO_GATES_TOKENS = (4, 24)
"""Each zero-gates draw's rows of tokens: four of 24. At two of 12 a hybrid's few-element leaves (its delta
nets' A_log and dt_bias, a head's one each) held a per-draw error of a handful of roundings, heavy-tailed on
AMD hosts past what more draws resolve; larger draws pool it."""


@attending("reference")
@pytest.mark.parametrize("steps, form", [
    (steps, form) for form in ("attention", "depth", "streams", "clocked", "one pass gaining messages")
    for steps in {"depth": (1, 2), "streams": (1, 3), "clocked": (1, 3)}.get(form, (1, 2, 3))])
def test_at_its_gates_draw_a_loop_passing_messages_computes_the_decoder_it_repeats(form, steps):
    """A decoder whose block passes messages, its merges as drawn (gates at zero), computes the decoder
    without the loop: its logits and the gradient of every parameter the decoder holds, the merges'
    gradients apart, on par with the decoder's own in float64 (check 1), whether its layers attend, mix a
    hybrid's delta nets or read Kimi K3's depth residuals, one pass or more (two a later pass traced
    alone, three a scan of them, whatever the layers: the hybrid's at three, the depth reads' at two); at
    one pass bit for bit. A one-pass loop gaining messages
    (`with_passes`) of more passes is the attention decoder's loop of them, which that case judges."""
    if form == "one pass gaining messages":
        # A loop of one pass, its step norm as `Loop` defaults it, gaining messages (`with_passes`).
        plain = decoder("attention")
        looped = dataclasses.replace(plain, loop=Loop(1, layers=(1, 4))).with_passes(steps, messages=MESSAGES)
        if steps > 1:
            assert looped.loop == decoder("attention", steps=steps).loop
            return
    else:
        plain, looped = decoder(form), decoder(form, steps=steps)
    draw = with_logit_cotangent(model_draw(looped, ZERO_GATES_TOKENS, VOCAB), VOCAB, 0xC401 + steps)
    if steps == 1:
        variables, ids, _ = draw(0)
        np.testing.assert_array_equal(
            np.asarray(compiled_apply(looped, variables, ids)),
            np.asarray(compiled_apply(plain, {"params": _without_merges(variables["params"])}, ids)))
        return
    looped_results = _results(looped.apply)

    def merged(variables, ids, cotangent):
        result = looped_results(variables, ids, cotangent)
        return {"logits": result["logits"], "gradients": {
            **result["gradients"], "params": _without_merges(result["gradients"]["params"])}}

    assert_as_exact(merged, dew_path(_unlooped(form, jnp.float32)), draw,
                    f"{form} at zero gates, {steps} passes", seeds=SEEDS["zero gates"],
                    truth_fn=_unlooped(form, jnp.float64))


@attending("reference")
def test_a_decoder_drawn_at_one_pass_holds_every_merge_a_later_pass_reads():
    """A decoder passing messages drawn at one pass, which reads no bank, holds every merge a later pass
    reads (each core layer's sites', their depth mixtures' among them), so the same parameters, the tree
    three passes draw, run it at three passes; the layer before its block holds what it holds unlooped, no
    merge (row 17450: the test listed the merges' names)."""
    once, thrice = decoder("clocked", steps=1), decoder("clocked", steps=3)
    ids = jnp.zeros((1, 6), jnp.int32)
    params = nn.unbox(once.init(jax.random.key(0), ids))["params"]
    drawn = nn.unbox(thrice.init(jax.random.key(0), ids))["params"]
    unlooped = nn.unbox(decoder("clocked").init(jax.random.key(0), ids))["params"]
    assert jax.tree.structure(params) == jax.tree.structure(drawn)
    assert jax.tree.structure(params["layers_0"]) == jax.tree.structure(unlooped["layers_0"])
    assert np.all(np.isfinite(np.asarray(thrice.apply({"params": params}, ids))))


def _every_knot(node, held: tuple[int, ...], knots: int, *, renamed: bool, core: bool = False, axis: int = 0):
    """`node` (a train state, a mapping, an optimizer's tuple) with its message clock's tables as an earlier
    Dew held them, a row a knot of `knots`: each table stacked over the rows `held` (a merge's clock, a core
    read's biases) a row a knot, a knot no count reaches zero; each core read's query at its knot's row, and
    a memory's tables, which their knots name, each beside a table of every knot none reaches (its first
    knot's plus seven, a mixer's its last's); and where not `renamed`, the memory's tables under the names a
    Dew gave them before row 17119 (`beta_bias_<knot>`, `mix_bias_<knot>_<lane>`). A core read's (`core`)
    biases are its table whatever else a tree holds of it (an average of them alone). A table's rows sit on
    `axis`: a DiLoCo group's state (`TrainState.inner`) stacks each group's on a first axis, and a scanned
    run's bank its layers' on the next (`layers_1_3`)."""
    import re

    from dew.nn.backbones.layer_names import group_layers, layer_index
    from dew.state import TrainState

    rowed = re.compile(r"(query|update_rate|pre_bias|update_mix)_(\d+)(_\d+)?")
    earlier = {} if renamed else {"update_rate": "beta_bias", "update_mix": "mix_bias"}
    if isinstance(node, TrainState):
        fields = ("variables", "opt_state", "ema")
        inner = None if node.inner is None else dataclasses.replace(node.inner, **{field: _every_knot(
            getattr(node.inner, field), held, knots, renamed=renamed, axis=1) for field in fields})
        return dataclasses.replace(node, inner=inner, **{
            field: _every_knot(getattr(node, field), held, knots, renamed=renamed) for field in fields})
    if isinstance(node, Mapping):
        tabled = any(rowed.fullmatch(str(key)) for key in node)
        # A memory's tables by their knots, whether its rows name them by knot or by place among the reached.
        rates = sorted(int(found[2]) for key in node if (found := rowed.fullmatch(str(key)))
                       and found[1] == "update_rate")
        by_knot = rates == list(held)
        out = {}
        for key, value in node.items():
            found = rowed.fullmatch(str(key))
            if found is None:
                if key == "clock" or (key == "bias" and (tabled or core)):
                    widened = jnp.zeros((*value.shape[:axis], knots, *value.shape[axis + 1:]), value.dtype)
                    out[key] = widened.at[(slice(None),) * axis + (np.asarray(held),)].set(value)
                else:
                    banked = group_layers(str(key)) is not None and layer_index(str(key)) is None
                    out[key] = _every_knot(value, held, knots, renamed=renamed, core=key == "loop_core_read",
                                           axis=axis + banked)
                continue
            name, row, lane = found.groups()
            knot = int(row) if by_knot and name != "query" else held[int(row)]
            out[f"{earlier.get(name, name)}_{knot}{lane or ''}"] = value
            missing = [each for each in range(knots) if each not in held]
            if knot == 0 and name != "update_mix":
                out.update({f"{earlier.get(name, name)}_{each}": value + 7 for each in missing})
            if name == "update_mix" and not renamed and knot == max(held):
                out.update({f"mix_bias_{each}{lane}": value for each in [*missing, 0]})
        return out
    if isinstance(node, tuple):
        children = [_every_knot(child, held, knots, renamed=renamed, axis=axis) for child in node]
        return type(node)(*children) if hasattr(node, "_fields") else tuple(children)
    return node


@pytest.mark.parametrize("renamed", [True, False], ids=["after the rename", "before the rename"])
def test_a_message_clocks_tables_of_a_row_a_knot_resume_and_load_as_their_reached_rows(tmp_path, renamed):
    """A loop passing messages on a clock of five knots, its weights and an optimizer's moments of them saved
    as an earlier Dew held its tables, a row a knot (`_every_knot`), its memory's under the names it gave them
    before row 17119 or after, restore through the run's template, each table the rows some count reaches
    (`CrossPass.clock_rows`) and nothing of the knot none reaches, and a saved model's read names them so
    (`SavedRun`'s, row 17204's), through the one migration a resume and a load share
    (`checkpoints._legacy.migration`, row 17181; its review: a step needing both the rename and the knots'
    selection, five `beta_bias` rows for four `update_rate` ones, was read by neither)."""
    import optax

    from dew.checkpoints import Checkpoints
    from dew.checkpoints._legacy import holds_legacy, migrated, migration

    spec = dataclasses.replace(CLOCKED, read_at=TimeReads(5))
    model = decoder("attention", steps=5, messages=spec)
    params = gated_draw(model)(0)[0]["params"]
    optimizer = optax.adam(1e-3)
    grads = jax.tree.map(lambda leaf: jnp.full_like(leaf, 0.5), params)
    _, moments = optimizer.update(grads, optimizer.init(params), params)
    state = {"params": params, "opt_state": moments}
    earlier = _every_knot(state, spec.clock_rows, 5, renamed=renamed)
    assert holds_legacy(earlier) and not holds_legacy(state)
    with Checkpoints(str(tmp_path / "run")) as checkpoints:
        checkpoints.save(1, earlier)
        checkpoints.wait()
        restored, _ = checkpoints.restore(jax.tree.map(jnp.zeros_like, state))
    for read in (restored, migrated(earlier, migration(state, earlier))):
        assert jax.tree.structure(read) == jax.tree.structure(state)
        for (path, want), got in zip(jax.tree_util.tree_leaves_with_path(state), jax.tree.leaves(read),
                                     strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want),
                                          err_msg=jax.tree_util.keystr(path))


@pytest.mark.mesh(devices=3)
@pytest.mark.parametrize("tracked", ["every leaf", "the core read's biases", "two groups' every leaf"])
def test_a_saved_message_loop_an_earlier_dew_wrote_reads_its_clocks_reached_rows(
        tmp_path, monkeypatch, tracked):
    """A run of a loop passing messages on a clock of nine knots, keeping a device average, whose step a Dew
    before row 17119 wrote (`_every_knot`: its memory's tables `beta_bias_<knot>` and `mix_bias_<knot>_<lane>`
    of every knot, its merges' clocks and core read's queries and biases a row a knot, the average's as byte
    planes of their differences from the weights) resumes, its weights, moments and average each the rows
    some count reaches (row 17315: the average's planes were read as its knots); and its saved run
    (`SavedRun`) reads its model's variables, live and averaged, on the host and placed over three devices
    by a layout that splits a table of nine rows and none of five, directly and through its placement of a
    host copy, each as its model holds it, so the decoder it rebuilds applies to them (rows 17181, 17320:
    the five rows a table keeps were placed as its nine were); an average of the core read's biases alone,
    none of its queries, takes the rows its weights keep (row 17320's review: its rows were derived on the
    average's own leaves, which count none); a DiLoCo run of two groups resumes each group's weights and
    average, stacked on a first axis, their rows on the next (row 17203's review: its tables were matched
    on the groups' axis). A run of one group loads as a public text task (`TextGeneration.from_run`),
    directly and placed over three devices, and draws what its model draws over its trained weights (row
    17434: the task's read of the step's paths ran a value migration over them, which dropped the leaves
    it takes rows of); its stored shapes, read off the step's metadata, draw no key on a device (row 17434's
    review: the model's shapes were drawn from a concrete key)."""
    import optax

    from dew.checkpoints import Checkpoints
    from dew.data import Loading, Memory
    from dew.data.compile import compile
    from dew.inference.tasks import SavedRun
    from dew.objectives.base import EMASpec
    from dew.objectives.lm import LMObjective
    from dew.training import DiLoCo, Layout, MeshSpec, Trainer

    spec = dataclasses.replace(CLOCKED, read_at=TimeReads(9))
    model = decoder("attention", steps=9, messages=spec)
    objective = LMObjective(model, seq_len=12, ema_decay=0.5)
    groups = 2 if tracked == "two groups' every leaf" else 1
    if tracked == "the core read's biases":
        objective.ema = EMASpec(optax.constant_schedule(0.5),
                                select=lambda path: path[-2:] == ("loop_core_read", "bias"))
    rows = [{"text": (np.arange(13, dtype=np.int32) + index) % VOCAB} for index in range(16)]
    data = compile(Memory(rows).repeat().batch(8), read="memory",
                   loading=Loading(workers=0, threads=1, read_buffer=1))

    class Earlier(Checkpoints):
        # Its steps written as the Dew before row 17119 wrote them.
        def save(self, step, state, *args, **kwargs):
            return super().save(step, _every_knot(state, spec.clock_rows, 9, renamed=False), *args, **kwargs)

    directory = str(tmp_path / "run")
    state = Trainer(objective, optax.sgd(0.1), key=0, checkpoints=Earlier(directory, keep=1),
                    advanced=TrainerAdvanced(diloco=DiLoCo(every=4) if groups > 1 else None),
                    mesh=(MeshSpec(diloco=groups) if groups > 1 else MeshSpec(fsdp=1)).build(
                        jax.devices()[:groups])).fit(
        data, steps=1, checkpoint_every=1, log_every=100)

    with Checkpoints(directory) as checkpoints:
        resumed, _ = checkpoints.restore(state)
    for field in ("variables", "opt_state", "ema", "inner"):
        assert_leaves_equal(getattr(resumed, field), getattr(state, field), f"resumed {field}")
    saved = SavedRun.pinned(directory)
    mesh, layout = MeshSpec(fsdp=3).build(jax.devices()[:3]), Layout(min_shard=1, tolerance=1.0)
    ids = jnp.asarray(np.arange(12, dtype=np.int32)[None] % VOCAB)
    for ema, want in ((False, state.variables), (True, state.averaged)):
        host = saved.variables(ema=ema, on_host=True)
        for read, where in ((host, "host"), (saved.variables(ema=ema, mesh=mesh, layout=layout), "placed"),
                            (saved.placement(mesh=mesh, layout=layout).place(host), "placed from the host")):
            assert_leaves_equal(read["params"], want["params"], f"{where}, ema={ema}")
            assert np.isfinite(np.asarray(model.apply(jax.device_get(read), ids))).all()
    if groups == 1:
        from jax.core import Tracer

        from dew.inference import TextGeneration
        from dew.sampling import Sampling, generate

        traced, made = [], jax.random.key

        def key(seed):
            drawn = made(seed)
            traced.append(isinstance(drawn, Tracer))
            return drawn

        with monkeypatch.context() as patched:
            patched.setattr(jax.random, "key", key)
            SavedRun.pinned(directory).stored(ema=False)
        assert traced and all(traced), traced

        greedy, prompt = Sampling(temperature=0.0), np.arange(4, dtype=np.int32)[None] % VOCAB
        drawn = np.asarray(generate(model, jax.device_get(state.variables), jnp.asarray(prompt), 4,
                                    key=jax.random.key(0), sampling=greedy).tokens)
        for placed in ({}, {"mesh": mesh, "layout": layout}):
            task = TextGeneration.from_run(directory, ema=False, **placed)
            # The request's own row, the task's bucket padding past it.
            served = np.asarray(task(prompt, 4, key=0, sampling=greedy).tokens)[:prompt.shape[0]]
            np.testing.assert_array_equal(served, drawn, err_msg=str(placed))


@pytest.mark.usefixtures("scanned_stacks")
def test_a_cpu_owned_lora_runs_banks_an_earlier_dew_wrote_resume_as_their_clocks_reached_rows(tmp_path):
    """A LoRA run over a loop passing messages on a clock of nine knots, its frozen base the CPU owns and
    stores in banks of its scanned runs (`Layout(host=("variables",))`, a bank's leaves its layers' on a
    first axis), whose step a Dew before row 17181 wrote (`_every_knot`: its banks' clocks a row a knot past
    their layers' axis), resumes, each bank's clocks the rows some count reaches (row 17388: the banks'
    layers were read as their knots, and the restore refused their shapes)."""
    import optax

    from dew.batch import FROZEN
    from dew.checkpoints import Checkpoints
    from dew.data import Loading, Memory
    from dew.data.compile import compile
    from dew.lora import LoRA
    from dew.nn.backbones.layer_names import group_layers
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, MeshSpec, Trainer

    spec = dataclasses.replace(CLOCKED, read_at=TimeReads(9))
    base = decoder("attention", steps=9, messages=spec)
    drawn = nn.unbox(base.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32)))
    adapter = LoRA(rank=2, modules=("q_proj", "v_proj")).apply(base, drawn, key=1)
    objective = LMObjective(adapter.model, 12, ema_decay=None,
                            variables=jax.tree.map(np.asarray, adapter.variables))
    rows = [{"text": (np.arange(13, dtype=np.int32) + index) % VOCAB} for index in range(16)]
    data = compile(Memory(rows).repeat().batch(8), read="memory",
                   loading=Loading(workers=0, threads=1, read_buffer=1))

    class Earlier(Checkpoints):
        # Its steps written as the Dew before row 17181 wrote them.
        def save(self, step, state, *args, **kwargs):
            return super().save(step, _every_knot(state, spec.clock_rows, 9, renamed=False), *args, **kwargs)

    directory = str(tmp_path / "run")
    state = Trainer(objective, optax.sgd(0.1), key=0, checkpoints=Earlier(directory, keep=1),
                    advanced=TrainerAdvanced(layout=Layout(host=("variables",), min_shard=1, tolerance=1.0)),
                    mesh=MeshSpec(fsdp=1).build(jax.devices()[:1])).fit(data, steps=1, checkpoint_every=1,
                                                                       log_every=100)
    assert any(len(group_layers(name) or ()) > 1 for name in state.variables[FROZEN])
    with Checkpoints(directory) as checkpoints:
        resumed, _ = checkpoints.restore(state)
    assert_leaves_equal(resumed.variables, state.variables, "resumed variables")

@pytest.mark.parametrize("knots", [2, 3, 5, 8, 9])
def test_a_message_clocks_rows_are_the_knots_its_clock_weighs_at_any_count_with_no_transfer(knots):
    """The rows a messaged loop's tables hold (`CrossPass.clock_rows`), the knots its traced clock weighs at
    some pass of a loop of any count, past the passes whose time rounds to the last knot (a grid of five
    knots skips its second, of nine its second, third, fourth and sixth), and the rows its later passes
    update its memory at with moved lanes (`memory_mixed`, their places among them), those it weighs at some
    pass from the second later one on, found with no array crossing between host and device: a module's
    setup reads them under an abstract or compile-only trace (row 17116: they were read back from a clock run
    on a device; row 17181: the tables held a row a knot, some no count reaches)."""
    from steady_state import guarded

    from dew.nn.pass_rules import halving_time, knot_weights

    spec = dataclasses.replace(MESSAGES, memory_lanes=2, read_at=TimeReads(knots))
    clock = jax.jit(lambda step: knot_weights(halving_time(jnp.maximum(step, 1)), knots))
    weighed = [np.asarray(clock(jnp.int32(step))) > 0 for step in range(40)]
    reached = tuple(int(row) for row in np.flatnonzero(np.any(weighed, axis=0)))
    later = tuple(int(row) for row in np.flatnonzero(np.any(weighed[2:], axis=0)))
    with guarded():
        assert spec.clock_rows == reached
        assert spec.memory_mixed == tuple(reached.index(row) for row in later)
    np.testing.assert_array_equal(np.asarray(jax.jit(spec.clock)(jnp.int32(4))),
                                  np.asarray(clock(jnp.int32(4)))[np.asarray(reached)])


@attending("reference")
def test_a_message_clocks_every_row_trains_in_a_loop_long_enough_to_reach_it():
    """A loop passing messages on a clock of five knots (`CrossPass.read_at`), its tables a row a knot some
    count of passes reaches (`CrossPass.clock_rows`: every knot but the second, which the halving walk's jump
    from 0 to 1/2 passes over), at every count of passes up to five, which reach them all, each pass the
    last of one (its core read moves the last pass's output alone, the passes before handing on their
    summaries): every row of every merge's clock, of its core read's queries and biases, and of its memory's
    rates, reads and mixers takes a nonzero gradient (row 17181: the tables held a row a knot, the second
    trained by no count)."""
    import re

    spec = dataclasses.replace(CLOCKED, read_at=TimeReads(5))
    assert spec.clock_rows == (0, 2, 3, 4)
    model = decoder("attention", steps=5, messages=spec)
    variables, ids = gated_draw(model)(0)
    cotangent = jnp.asarray(np.random.default_rng(17181).normal(size=(*ids.shape, VOCAB)), jnp.float32)

    def loss(params):
        return sum(jnp.sum(model.apply({**variables, "params": params}, ids, loop_passes=jnp.int32(count))
                           * cotangent) for count in range(1, 6))

    moved = {}
    for path, leaf in jax.tree_util.tree_leaves_with_path(jax.jit(jax.grad(loss))(variables["params"])):
        names = [str(getattr(key, "key", key)) for key in path]
        named = "/".join(names)
        if names[-1] == "clock" or ("loop_core_read" in names and names[-1] == "bias"):
            moved.update({f"{named}[{row}]": bool(np.any(each)) for row, each in enumerate(np.asarray(leaf))})
        elif {"loop_core_read", "loop_memory"} & set(names) and re.fullmatch(
                r"(query|update_rate|pre_bias|update_mix)_\d+(_\d+)?", names[-1]):
            moved[named] = bool(np.any(np.asarray(leaf)))
    assert len(moved) > 20 and all(moved.values()), sorted(name for name, any_moved in moved.items()
                                                           if not any_moved)


@attending("reference")
@pytest.mark.parametrize("refused", [
    lambda: Loop(2, messages=MESSAGES),
    lambda: Loop(2, step_norm=False, implicit=True, messages=MESSAGES),
    lambda: Loop(2, step_norm=False, layers=(1, 1), messages=MESSAGES),
    lambda: CrossPass(block_size=0),
    lambda: decoder("depth", steps=2, layers=(1, 4)).init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32)),
    lambda: dataclasses.replace(decoder("depth", steps=2), loop=Loop(
        2, step_norm=False, layers=(2, 4), messages=CrossPass(block_size=1))).init(
        jax.random.key(0), jnp.zeros((1, 4), jnp.int32)),
    lambda: decoder("attention", steps=2, messages=None).with_passes(3, messages=MESSAGES),
    lambda: dataclasses.replace(decoder("attention", steps=2), normed_residual=True).init(
        jax.random.key(0), jnp.zeros((1, 4), jnp.int32)),
    lambda: decoder("depth", steps=2, exit_gate=True).init(jax.random.key(0), jnp.zeros((1, 4), jnp.int32))],
    ids=["a step norm", "implicit", "an empty block", "an empty message block", "depth blocks misaligned",
         "a message block not the depth block", "messages joining a loop of passes",
         "a normed residual", "exits over depth residuals"])
def test_a_loop_whose_messages_cannot_summarize_its_blocks_is_refused(refused):
    """A loop passing messages is refused where its passes would not each enter at the block's input (a
    step norm, the θ-method), where it banks nothing (an empty block or message block), where under
    attention residuals a summary would not be a whole depth block's partial sum or a pass would exit
    through a depth state uncollapsed, and where
    it would join a loop already of several passes, changing what it computes at the merges' draw, and
    where a normed residual makes a sublayer's normed input the stream its merge would leave as it is."""
    with pytest.raises(ValueError):
        refused()


@attending("reference")
def test_a_loaded_decoder_gains_messages_that_leave_it_as_it_was_and_train_fresh():
    """A loaded decoder that gains a loop passing messages (`with_passes`, `Pretrained.with_model`) draws
    each merge fresh (`Pretrained.fresh`, the fresh group's alone) beside its loaded weights, which stay as
    they were, bit for bit, and at the merges' draw computes what the source computes (check 1 against it
    in float64); it exports to the source's format no more, its merges the source's format cannot hold."""
    from test_decision_context import LLAMA

    from dew.interop import Pretrained
    from dew.optim import OptimConfig, ParamGroup

    source = Pretrained.load(LLAMA, dtype="float32")
    layers = source.model.num_layers
    looped = source.with_model(source.model.with_passes(3, (1, layers), messages=MESSAGES), key=3)
    assert looped.fresh and all("cross_pass_" in path for path in looped.fresh)
    fresh = ParamGroup("fresh", fresh=True, learning_rate_multiplier=10.0, decay_norms_and_biases=False)
    claimed = OptimConfig(param_groups=(fresh, ParamGroup("base", ("*",),
                                                          decay_norms_and_biases=False))).with_fresh(
        (), looped.fresh).param_groups
    assert set(claimed[0].patterns) == set(looped.fresh)

    kept = _without_merges(looped.variables["params"])
    loaded = jax.tree_util.tree_leaves_with_path(source.variables["params"])
    for (path, held), (_, was) in zip(jax.tree_util.tree_leaves_with_path(kept), loaded, strict=True):
        np.testing.assert_array_equal(np.asarray(held), np.asarray(was), err_msg=jax.tree_util.keystr(path))

    def plain(dtype):
        return jax.jit(lambda _, ids: source.model.clone(dtype=dtype).apply(source.variables, ids))

    draw = ids_beside(looped.variables, source.model.vocab_size)
    assert_as_exact(jax.jit(looped.model.apply), dew_path(plain(jnp.float32)), draw,
                    "a loaded decoder retrofitted", seeds=SEEDS["retrofitted"], truth_fn=plain(jnp.float64))
    with pytest.raises(ValueError):
        looped.export()


@attending("xla")
def test_a_loop_passing_messages_resumes_as_it_never_stopped(tmp_path):
    """A run of a decoder passing messages stopped after two steps and resumed to four lands, bit for bit,
    where the run never stopped lands: its merges are parameters it checkpoints and resumes (`Loop.PASSED`
    holds no messages, so a resume compares them)."""
    from test_data_mixtures import assert_same, parameters
    from test_pass_weights import phased_draw, phased_loader, phased_trainer

    from dew.training import Checkpoints

    tokens, _ = phased_draw(0)
    model = CausalTransformer(vocab_size=256, emb_features=32, num_layers=3, num_heads=2, mlp_features=48,
                              max_seq_len=128,
                              loop=Loop(3, step_norm=False, layers=(1, 3), messages=CrossPass(block_size=1,
                                                                                               rank=4)))

    def fitted(directory, steps):
        return phased_trainer(model, 0, None, checkpoints=Checkpoints(str(directory), keep=8)).fit(
            phased_loader(tokens), steps=steps, log_every=100, checkpoint_every=1)

    whole = fitted(tmp_path / "whole", 4)
    fitted(tmp_path / "resumed", 2)
    resumed = fitted(tmp_path / "resumed", 4)
    assert int(resumed.step) == 4
    assert_same(parameters(whole), parameters(resumed), "the resumed run is not the run unstopped")
