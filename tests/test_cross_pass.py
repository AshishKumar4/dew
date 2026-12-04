"""Cross-pass messages (`Loop.messages`, `dew.nn.cross_pass`): a looped block whose passes each enter at the
block's input and couple through the bank of block summaries the pass before left, merged into every
sublayer input of the next. A merge is its formula; at its gates' draw (zero) the loop computes the decoder
it repeats; at drawn gates it computes the passes unrolled from the stack's own spans, scanned, cut,
recomputed and decoded alike; and it trains, resumes and loads as a loop does (check 1 throughout)."""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax.traverse_util import flatten_dict, unflatten_dict
from map_judge import marked_seeds
from model_support import (
    TINY_DECODER,
    attending,
    decode_steps,
    decode_with,
    model_draw,
    prefixes_forward,
    with_logit_cotangent,
)
from recorded_truths import assert_truths_as_recorded
from reference_error import as_given, assert_as_exact, recording, with_gradients

from dew.nn.attention_residuals import AttentionResiduals
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.backbones.embeddings import prepared_embeddings
from dew.nn.cross_pass import CrossPass
from dew.optim import AdamW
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

UNROLLED_SEEDS = {"two": 8, "four": 512, "recomputed": 512, "attention": 512, "depth residuals": 8,
                  "scanned layers": 128}
"""Check 1's declared seeds for each unrolled case, sized by `seeds_for` on armada (XP-SIZE); those of 512
drawn 128 a map task (`check1_shards`), the scanned layers' 128 drawn 32 a task (237 s whole in train 1156's
CI, row 10946)."""

MESSAGES = CrossPass(block_size=2, rank=4)
"""Messages over blocks of two layers through a controller of rank 4."""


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
    and attention ('hybrid'), attention under Kimi K3's attention residuals in blocks of two ('depth'), or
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
    if form == "hybrid":
        fields |= {"layer_types": ("linear_attention", "full_attention") * 2, "kinds": DELTA_NETS}
    if form == "depth":
        fields |= {"attention_residuals": AttentionResiduals(block_size=2)}
    if loop:
        block = {"depth": (2, 4), "scanned": (1, 6), "periodic": (1, 5)}.get(form, (1, 4))
        scanned = form in ("scanned", "periodic")
        messages = dataclasses.replace(MESSAGES, block_size=4) if scanned else MESSAGES
        loop = {"messages": messages, "step_norm": False, "layers": block, **loop}
        fields["loop"] = Loop(**loop)
    return CausalTransformer(**fields)


def gated(variables, seed: int):
    """`variables` with every merge's gates drawn off zero, small normals (`CrossPassMerge`'s forget, gain
    and added projections, its depth mixture's kernel), so each later pass reads the bank."""
    rng = np.random.default_rng(seed)

    def drawn(path, leaf):
        names = [getattr(key, "key", "") for key in path]
        if any(str(name).startswith("cross_pass_") for name in names) and names[-1] in (
                "forget", "gain", "added", "kernel"):
            return jnp.asarray(rng.normal(scale=0.3, size=leaf.shape), leaf.dtype)
        return leaf
    return jax.tree_util.tree_map_with_path(drawn, variables)


def gated_draw(model, shape=(2, 12), salt=0):
    """`model_draw`'s draw with the merges' gates drawn off zero (`gated`)."""
    draw = model_draw(model, shape, VOCAB)

    def drawn(seed):
        variables, ids = draw(seed)
        return gated(variables, seed + salt), ids
    return drawn


def _messages_by_hand(module, ids):
    """`module`'s logits with its messages' passes unrolled from the stack's own spans: the prelude once,
    then each pass from the block's input a message block at a time, each block's summary banked for the
    next pass, the bank the pass `backprop_steps` cuts at held from the gradient, and the coda on the last
    pass's output."""
    from dew.nn.backbones.call_metadata import call_metadata

    loop = module.loop
    first, end = loop.layers or (0, module.num_layers)
    inputs = {"train": False, "decode": False, "per_layer_input": None,
              "attention_metadata": call_metadata(module, ids, *(False, *(None,) * 9))}
    x = module._expand(prepared_embeddings(module.scaled_embeddings(module.token_embeddings(ids)), None))
    entered = module.stack(x, span=(0, first), **inputs) if first else x
    cut = None if loop.backprop_steps is None else loop.steps - loop.backprop_steps
    bank, h = None, entered
    for step in range(loop.steps):
        bank = jax.lax.stop_gradient(bank) if step == cut else bank
        h, summaries = entered, []
        for span in loop.messages.blocks(first, end):
            h = module.stack(h, span=span, prior_bank=bank, **inputs)
            summaries.append(h if module.attention_residuals is None else h[:, :, -1])
        bank = jnp.stack(summaries, axis=2)
    if end < module.num_layers:
        h = module.stack(h, span=(end, module.num_layers), **inputs)
    return module.logits_from_hidden(module.head_states(module.exit_states(module._collapse(h)[1])))


def _results(forward):
    """`forward`'s logits and every parameter's gradient under a cotangent of them, one program."""
    def run(variables, ids, cotangent):
        logits, gradients = with_gradients(lambda variables: forward(variables, ids))(variables, cotangent)
        return {"logits": logits, "gradients": gradients}
    return jax.jit(run)


@attending("reference")
@pytest.mark.parametrize("case, seeds", [
    pytest.param(("hybrid", {"steps": 2}), UNROLLED_SEEDS["two"], id="two"),
    pytest.param(("hybrid", {"steps": 4}), UNROLLED_SEEDS["four"], id="four",
                 marks=pytest.mark.check1_shards(seeds=512, per_task=128)),
    pytest.param(("hybrid", {"steps": 3, "remat": True}), UNROLLED_SEEDS["recomputed"], id="recomputed",
                 marks=pytest.mark.check1_shards(seeds=512, per_task=128)),
    pytest.param(("attention", {"steps": 3}), UNROLLED_SEEDS["attention"], id="attention",
                 marks=pytest.mark.check1_shards(seeds=512, per_task=128)),
    pytest.param(("depth", {"steps": 3}), UNROLLED_SEEDS["depth residuals"], id="depth residuals"),
    pytest.param(("scanned", {"steps": 3}), UNROLLED_SEEDS["scanned layers"], id="scanned-layers",
                 marks=pytest.mark.check1_shards(seeds=128, per_task=32))])
def test_a_loop_passing_messages_computes_its_passes_unrolled(case, seeds, request):
    """At gates drawn off zero, a loop passing messages computes its passes unrolled pass by pass from the
    stack's own spans (`_messages_by_hand`): its logits and every parameter's gradient, the prelude's and
    the merges' among them, on par in float64 (check 1), its later passes traced alone (two), scanned
    (four), cut where `backprop_steps` says (its bank held from the gradient, the prelude still training
    through every pass after the cut: `test_a_cut_loops_float64_step_is_its_passes_by_hand`) and recomputed
    (`remat`)."""
    form, loop = case
    looped = decoder(form, **loop)
    draw = with_logit_cotangent(gated_draw(looped, salt=0xC402), VOCAB, 0xC403 + loop["steps"])

    def by_hand(dtype):
        return _results(lambda variables, ids: looped.clone(dtype=dtype).apply(
            variables, ids, method=_messages_by_hand))

    name = f"{form}, {loop}"
    marked = request.node.get_closest_marker("check1_shards")
    assert_as_exact(_results(looped.apply), by_hand(jnp.float32), draw, name,
                    seeds=marked_seeds(request) if marked else seeds, truth_fn=by_hand(jnp.float64))


CUT = {"steps": 3, "backprop_steps": 1}
"""A hybrid's loop cut where `backprop_steps` says: three passes, the last trained, its bank held from the
gradient before it, the prelude still training through it."""

CUT_TRUTHS = Path(__file__).resolve().parent / "fixtures" / "cross_pass" / "cut_truths.npz"
"""The cut loop's passes by hand (`cut_passes`), their float64 truth recorded alone at a few draws
(tools/cross_pass_truths.py)."""

CUT_TRUTHS_LABEL = "cross pass cut"
"""The site's name in its truths recording."""

CUT_CERTIFIED_SEEDS = 2
"""The draws the cut loop's step is certified on (check 2): each a whole step, one primitive at a time."""

CUT_PART_SEEDS = 256
"""Check 1's declared seeds for the cut loop's resolving part (`cut_part`), sized by `seeds_for` on armada
(a 9684X)."""


def cut_draw():
    """The cut hybrid loop (`CUT`) and its draws by name, as a truths recording keeps them: its variables by
    path (`variables/<path>`), its tokens (`ids`) and a cotangent on its logits (`cotangent`), the gates
    drawn off zero as the unrolled cases draw theirs."""
    looped = decoder("hybrid", **CUT)
    draw = with_logit_cotangent(gated_draw(looped, salt=0xC402), VOCAB, 0xC403 + CUT["steps"])

    def named(seed):
        variables, ids, cotangent = draw(seed)
        held = flatten_dict(variables, sep="/")
        return {**{f"variables/{path}": np.asarray(leaf) for path, leaf in held.items()},
                "ids": np.asarray(ids), "cotangent": np.asarray(cotangent)}
    return looped, named


def cut_passes(looped):
    """The cut loop's passes unrolled by hand from the stack's own spans (`_messages_by_hand`), in float64."""
    wide = looped.clone(dtype=jnp.float64)
    return lambda variables, ids: wide.apply(variables, ids, method=_messages_by_hand)


def cut_leaves(forward):
    """`forward`'s logits and every parameter's gradient under the drawn cotangent (`_results`), on a named
    draw's inputs (`cut_draw`), each float input widened to float64, by name: a truths recording's leaves,
    traced as the recorded truth's certifier traces them."""
    run = _results(forward)

    def leaves(inputs):
        with jax.enable_x64(new_val=True):
            wide = {name: jnp.asarray(value, jnp.float64)
                    if jnp.issubdtype(jnp.result_type(value), jnp.floating) else jnp.asarray(value)
                    for name, value in inputs.items()}
            variables = unflatten_dict({name.removeprefix("variables/"): leaf for name, leaf in wide.items()
                                        if name.startswith("variables/")}, sep="/")
            return flatten_dict(run(variables, wide["ids"], wide["cotangent"]), sep="/")
    return leaves


@attending("reference")
def test_a_cut_loops_float64_step_is_its_passes_by_hand():
    """A hybrid loop passing messages, cut where `backprop_steps` says (`CUT`), at gates drawn off zero: its
    float64 logits and every parameter's gradient are its passes' unrolled by hand (`cut_passes`), their
    recorded float64 truth's at each recorded draw, each leaf within float64's rounding of the step
    (`assert_truths_as_recorded`): the cut's function. Its prelude still trains through the pass after the
    cut. Its float32 run holds no check 1 whole: there Dew's program equals its passes compiled unrewritten
    bit for bit, and its passes compiled as written land apart from both by draw, layer 2's backward into
    layer 1 amplifying each program's rounding 3 to 5 times, their log ratios spreading 0.57 past the 0.4
    the tail test sees at, at every size tried (row 15084); its step is certified element by element
    (`test_a_cut_loops_step_certifies_element_by_element`) and its resolving part held by check 1
    (`test_a_cut_loops_part_is_on_par_with_its_passes_by_hand`)."""
    looped, draw = cut_draw()
    truth = cut_leaves(looped.clone(dtype=jnp.float64).apply)
    assert_truths_as_recorded(recording(CUT_TRUTHS), CUT_TRUTHS_LABEL, truth)
    assert np.any(np.asarray(truth(draw(0))["gradients/params/layers_0/mlp/down_proj/kernel"]) != 0)


def test_a_cut_loops_step_certifies_element_by_element(monkeypatch):
    """The cut loop's float32 step (`CUT`), its logits and every parameter's gradient under a drawn
    cotangent, run one primitive at a time, every element of every operation within its own operation's
    certified bound (check 2), the program the library runs on every platform, without the test lane's
    wide CPU arithmetic."""
    from certified import assert_certified

    from dew.nn import precision

    monkeypatch.setenv(precision.WIDE_CPU_ARITHMETIC, "0")
    looped = decoder("hybrid", **CUT)

    def step(variables, ids, cotangent):
        return with_gradients(lambda variables: looped.apply(variables, ids))(variables, cotangent)

    draw = with_logit_cotangent(gated_draw(looped, salt=0xC402), VOCAB, 0xC403 + CUT["steps"])
    assert_certified(step, draw, "cut loop's step", seeds=CUT_CERTIFIED_SEEDS)


def cut_part(results):
    """The part of the cut loop's results (`_results`') whose float32 errors resolve: its logits and the
    gradients of its head (the final norm's and the unembedding's). Every gradient before the head is left
    undecided at 512 seeds, the loop's block's as its prelude's and its merges'."""
    return {name: leaf for name, leaf in flatten_dict(results, sep="/").items()
            if name == "logits" or name.split("/")[2] in ("norm", "lm_head")}


@attending("reference")
def test_a_cut_loops_part_is_on_par_with_its_passes_by_hand():
    """The cut loop's (`CUT`) logits and its head's gradients (`cut_part`), on par with its passes unrolled by
    hand (`_messages_by_hand`) in float64 (check 1): the part its float32 errors resolve
    (`test_a_cut_loops_float64_step_is_its_passes_by_hand`)."""
    looped = decoder("hybrid", **CUT)
    draw = with_logit_cotangent(gated_draw(looped, salt=0xC402), VOCAB, 0xC403 + CUT["steps"])

    def by_hand(dtype):
        run = _results(lambda variables, ids: looped.clone(dtype=dtype).apply(
            variables, ids, method=_messages_by_hand))
        return lambda *inputs: cut_part(run(*inputs))

    loop = _results(looped.apply)
    assert_as_exact(lambda *inputs: cut_part(loop(*inputs)), by_hand(jnp.float32), draw,
                    "hybrid cut, its part", seeds=CUT_PART_SEEDS, truth_fn=by_hand(jnp.float64))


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

    assert_as_exact(decoded, prefixes_forward(looped, 4), draw, "decode", seeds=SEEDS["decode"],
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


@pytest.mark.parametrize("watched", [False, True], ids=["unwatched", "watching its MLPs"])
def test_a_loop_passing_messages_bounds_its_step_memory_across_unrolled_passes(watched):
    """A bf16 decoder passing messages over an exit-gated loop (`Loop.messages`, `exit_gate=True`), every
    block rematerialized (`full`), compiled ahead on two compile-only H100s splitting its rows: its live
    memory past its arguments grows from three passes to seven by no more than a message-free loop's growth
    plus the added passes' saved banks, rather than holding deferred fp32 merge intermediates or un-summed
    bank cotangents live across its passes (row 11713); so too where the step watches its MLPs. Each a cell
    of its own (row 11902: their six compiles in one cell took 360 s), its loop two layers of a block each,
    two blocks as four layers of two are, each pass's body half theirs to compile (row 13685: four layers'
    four compiles took 400 s a cell on armada)."""
    from step_memory import MIXER_HEAD, MIXER_LENGTH, MIXER_ROWS, MIXER_WIDTH, STEP_LAYOUT
    from token_support import token_rows

    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.objectives.lm import LMObjective
    from dew.optim import OptimConfig
    from dew.training import MeshSpec, Trainer
    from dew.training.ahead import compile_ahead
    from dew.training.inspection import Inspection

    devices = 2
    spec = CrossPass(block_size=1, rank=64)

    def live_past_args(steps: int, messages: CrossPass | None, inspection=None) -> int:
        model = CausalTransformer(
            vocab_size=512, emb_features=MIXER_WIDTH, num_layers=2, num_heads=8, head_dim=MIXER_HEAD,
            mlp_features=4 * MIXER_WIDTH, max_seq_len=MIXER_LENGTH, dtype="bfloat16",
            remat=REMAT_POLICIES["full"],
            loop=Loop(steps, step_norm=False, layers=(0, 2), exit_gate=True, messages=messages))
        trainer = Trainer(LMObjective(model, MIXER_LENGTH, exit_entropy=0.1),
                          OptimConfig(optimizer=AdamW(), lr=1e-3).build(None),
                          key=jax.random.key(0),
                          mesh=MeshSpec(fsdp=devices).build(compile_only_gpus("sm90", devices, 2**36)),
                          advanced=TrainerAdvanced(layout=STEP_LAYOUT, inspection=inspection), split=1)
        ahead = compile_ahead(trainer, token_rows(512, MIXER_ROWS, MIXER_LENGTH + 1))
        if inspection is None:
            return ahead.live_bytes - ahead.argument_bytes
        # A run that inspects samples its watches in a step of its own, compiled ahead beside its step.
        memory = ahead.sampled.executable.memory
        return memory.live - memory.argument

    # Three passes to seven, each program's later passes under one scan: two passes' one later pass is
    # traced alone, a scan of one being no program of its own (`looping._Passes.fixed`).
    plain_two, plain_six = live_past_args(3, None), live_past_args(7, None)
    plain_growth = plain_six - plain_two
    # Four added passes each hold beyond a message-free loop's its saved bf16 bank [B/fsdp, S, blocks, D]
    # and that bank's one summed cotangent: two banks a pass.
    added_banks = 4 * (MIXER_ROWS // devices) * MIXER_LENGTH * 2 * MIXER_WIDTH * 2
    # So too where the step watches its MLPs (row 11820: a watch of other modules leaves the merges to their
    # own rules), its sampled step the one compiled.
    inspection = Inspection(modules=("*MLP",), every=1) if watched else None
    msg_two, msg_six = live_past_args(3, spec, inspection), live_past_args(7, spec, inspection)
    msg_growth = msg_six - msg_two
    assert msg_growth <= plain_growth + 2 * added_banks, (
        f"cross-pass live growth {msg_growth} B, watching {inspection}, exceeded plain growth "
        f"{plain_growth} B + 2 * added_banks {2 * added_banks} B "
        f"(msg: {msg_two} -> {msg_six}, plain: {plain_two} -> {plain_six})")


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


