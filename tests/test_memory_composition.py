"""The in-context memory (`dew.nn.memory`, ledger 1645) composed: as a decoder's layer kind, scanned,
rematted, decoded, under Muon, refused bidirectional, its remat marks, and recorded; its heads' networks
under the model's wrappers, an adapter on every head or one, a checkpoint's input quantization, a frozen
FP8 base, Qwix's quantized training and serving; its decode cache across the routes a call's wrappers
choose; its rows split over a mesh's data axis; and a memory held under a field named `network`."""


import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn, traverse_util
from memory_support import HEADS, LENGTH, ROWS, STEP, WIDTH, decoded, drawn, head_of, inner_sites, layer
from model_support import attending, scanning, unrolled
from port_support import row_names_port
from reference_error import as_given, assert_as_exact, dew_path, equations, widened

from dew.layout import coordinates
from dew.nn.inputs import AttentionMetadata, MixerCall
from dew.nn.memory import CARRY, CHUNK, Gate, InContextMemory, MLPMemory

pytestmark = pytest.mark.greedy_extraction
"""Memory decoders' steps and searches, their kernels' derivations extracted greedily as a run's are."""

SEEDS = {"scanned memory decoder gradient": 32, "rematted memory decoder gradient": 64,
         "adapted memory": 8, "rows split": 256, "rows split cms": 512,
         "served memory moving": 8, "served memory projections": 8, "served memory convolved": 8,
         "served quantized memory": 128, "served quantized memory alone": 128}
"""The sites' declared seeds where `seeds_for` on armada sizes them apart from the memories' 8, each
reference compared with itself: the continuum-memory level's rows split over a data axis at 512, the other
memories' at 256, an adapted memory decoder at 8;
and paired with the arm judged (`seeds_for(..., dew_fn=)`): each served memory (`SERVED`) at 8 with
quantized training, the scanned memory decoder's gradients, every parameter's leaf, at 32 and the rematted
one's at 64, and the quantized memory decoder served and alone against its full forward at 128 each
(armada IGMEM2 at main 4893fcdd3, where the gradients' unpaired 512 cost the rematted site 124 s)."""


def decoder(memory: InContextMemory | None = None, **fields):
    """A tiny decoder of two memory layers, Titans-style where `memory` is None, which a scanned stack
    scans as one group, then two attention layers."""
    from model_support import TINY_DECODER

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.layer_plan import LayerKind
    from dew.nn.mixers.memory import InContextMemoryMixer

    if memory is None:
        memory = InContextMemory(network=MLPMemory(hidden=(16,)), heads=2, head_features=8, chunk=4,
                                 normalize=True, learning_rate=Gate(scale=STEP), momentum=Gate(),
                                 retention=Gate(bias=-2.0))
    return CausalTransformer(**{"vocab_size": 37, **TINY_DECODER, "num_layers": 4, "dtype": jnp.float32,
                                "layer_types": ("memory", "memory", "attention", "attention"),
                                "kinds": {"memory": LayerKind(mixer=InContextMemoryMixer(memory))}, **fields})


def trained(model):
    """`model`'s logits and its parameters' gradient under a cotangent, compiled."""
    @jax.jit
    def run(variables, ids, cotangent):
        logits, pull = jax.vjp(lambda held: model.apply(held, ids), variables)
        return logits, pull(cotangent)[0]["params"]
    return run


def memory_draw(plain):
    """The decoder's drawn inputs (`model_draw`) and a drawn cotangent over its logits."""
    from model_support import model_draw

    draw_model = model_draw(plain, (ROWS, LENGTH), 37)

    def draw(seed: int):
        cotangent = np.random.default_rng([1648, seed]).standard_normal((ROWS, LENGTH, 37)).astype(np.float32)
        return *draw_model(seed), cotangent
    return draw_model, draw


@pytest.mark.check1_shards(seeds=64, per_task=32)
def test_a_rematted_memory_decoder_trains_as_the_plain_loop_reaching_every_memory():
    """The scanned memory decoder under a remat policy that keeps each memory's chunk carry (`CARRY`):
    its logits and gradient are the plain loop's, on par against float64 (check 1), the gradient reaching
    every memory's initial network."""
    from dew.nn.backbones.decoder_block import RematPolicy

    plain, rematted = decoder(), decoder(remat=RematPolicy(save=(CARRY,)))
    _, draw = memory_draw(plain)
    # One compiled arm, its check's and its gradient's.
    run = scanning(trained(rematted))
    assert_as_exact(run, dew_path(unrolled(trained(plain))), draw,
                    "rematted memory decoder gradient", seeds=SEEDS["rematted memory decoder gradient"],
                    truth_fn=unrolled(trained(decoder(dtype=jnp.float64))))
    gradient = run(*draw(0))[1]
    for index in (0, 1):
        layer = gradient[f"layers_{index}"]["self_attn"]
        assert all(np.abs(np.asarray(leaf)).max() > 0 for name in layer if head_of((name,)) is not None
                   for leaf in jax.tree.leaves(layer[name]))


ADAPTED = {"titans": ("titans", ("layers_0", "layers_1"), 2 * HEADS * 2),
           "titans head_0": ("titans", ("head_0.layers_0",), 2),
           "gated_linear_attention": ("gated_linear_attention", ("kernel",), 2 * HEADS),
           "delta_rule": ("delta_rule", ("kernel",), 2 * HEADS)}
"""Each case's configuration, the inner kernels an adapter targets by their module names
(`dew.lora.LoRA.modules`) and how many it targets over both memory layers: Titans' two MLP layers and a
linear memory's one map at every head, and the first layer of the first head alone, the other heads'
networks as they were."""


def initializer(model):
    """`model`'s init compiled, its boxes unwrapped: one program a test's draws and its fresh base share."""
    return jax.jit(lambda *args: nn.unbox(model.init(*args)))


def factor_draw(initialize, model, lora):
    """A draw of a seed's base weights for `model` as its init draws them (`initialize`, compiled), the
    factors of `lora` attached over them each drawn a tenth of a normal from zero, and its token rows."""
    ids = jnp.zeros((ROWS, LENGTH), jnp.int32)
    attached = traverse_util.flatten_dict(lora.apply(model, initialize(jax.random.key(0), ids), key=0)
                                          .variables["params"])

    def draw(seed: int):
        ids = np.random.default_rng([1649, seed]).integers(0, 37, (ROWS, LENGTH), dtype=np.int32)
        base = traverse_util.flatten_dict(initialize(jax.random.key(seed), ids)["params"])
        rng = np.random.default_rng([1650, seed])
        factors = {path: (0.1 * rng.standard_normal(leaf.shape)).astype(np.float32)
                   for path, leaf in attached.items() if path not in base}
        return {"params": traverse_util.unflatten_dict({**base, **factors})}, ids

    return draw


class _DroppedMemory(nn.Module):
    """A linear memory network whose input drops half its features (Flax's `Dropout`), drawing the call's
    `dropout` stream, as a user's network may."""

    dtype: jnp.dtype | None = None

    @nn.compact
    def __call__(self, x):
        dropped = nn.Dropout(0.5, deterministic=False)(x)
        return nn.Dense(x.shape[-1], use_bias=False, dtype=self.dtype)(dropped)


def test_a_looped_memory_decoders_training_step_draws_its_networks_dropout_in_every_pass():
    """A training step of a decoder looping its memory layers, the model drawing no dropout of its own and
    its memories' networks drawing theirs (Flax's `Dropout`), runs every pass with the call's streams: its
    gradients are the same at one key and other at another (row 15800: a step drawing no dropout of the
    model's ran its later passes as calls of one program, which carries no stream, and the networks'
    dropout found none)."""
    memory = InContextMemory(network=_DroppedMemory(), heads=2, head_features=8, chunk=4, normalize=True,
                             learning_rate=Gate(scale=STEP))
    model, variables, ids = _looped(memory)
    gradients = jax.jit(_step_gradients(model, variables, ids))
    first, again, other = (jax.tree.leaves(gradients(jax.random.key(seed))) for seed in (1, 1, 2))
    for one, two in zip(first, again, strict=True):
        np.testing.assert_array_equal(one, two)
    assert any(not np.array_equal(one, two) for one, two in zip(first, other, strict=True))


def test_a_looped_memory_decoders_decode_draws_its_parameters_and_its_networks_dropout():
    """A decoder looping its memory layers drawn for a decode (`init(..., decode=True)`) draws every pass's
    parameters, and its decode, its memories' networks drawing their dropout (Flax's `Dropout`), runs every
    pass with the call's streams: its logits the same at one key and other at another (row 17288's review:
    a decode's later passes ran as calls of one program, which carries no stream, so a parameter a later
    pass draws first found none to draw from, and the networks' dropout none either)."""
    memory = InContextMemory(network=_DroppedMemory(), heads=2, head_features=8, chunk=4, normalize=True,
                             learning_rate=Gate(scale=STEP))
    model, variables, ids = _looped(memory)
    drawn = nn.unbox(jax.jit(functools.partial(model.init, decode=True))(jax.random.key(0), ids))
    assert jax.tree.structure(drawn["params"]) == jax.tree.structure(variables["params"])

    @jax.jit
    def logits(key):
        return model.apply({**variables, "cache": drawn["cache"]}, ids, decode=True, mutable=["cache"],
                           rngs={"dropout": key})[0]

    first, again, other = (np.asarray(logits(jax.random.key(seed))) for seed in (1, 1, 2))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_a_looped_memory_decoders_cut_count_drawing_its_networks_dropout_draws_as_the_uncut_loop():
    """A count of passes given per call under a cut (`Loop.backprop_steps`) over a decoder looping its memory
    layers, the model drawing no dropout of its own and its memories' networks drawing theirs, computes the
    logits of the uncut count and of a loop of a fixed count, whose one scan gives each pass its own row of
    the step's key: a held pass draws the masks its run would (row 16817: a held scan and a window each
    split the key apart)."""
    from dew.nn.backbones.decoder_stack import Loop

    memory = InContextMemory(network=_DroppedMemory(), heads=2, head_features=8, chunk=4, normalize=True,
                             learning_rate=Gate(scale=STEP))
    cut = decoder(memory, loop=Loop(4, layers=(0, 2), backprop_steps=1))
    uncut = cut.clone(loop=Loop(4, layers=(0, 2)))
    ids = jax.random.randint(jax.random.key(3), (ROWS, LENGTH), 0, 37)
    variables = nn.unbox(cut.init(jax.random.key(0), ids))

    def logits(model, **given):
        return model.apply(variables, ids, train=True, rngs={"dropout": jax.random.key(3)}, **given)

    computed = {"cut count": logits(cut, loop_passes=jnp.int32(4)),
                "uncut count": logits(uncut, loop_passes=jnp.int32(4)), "fixed loop": logits(uncut)}
    assert {each: np.array_equal(computed["cut count"], value) for each, value in computed.items()} == (
        dict.fromkeys(computed, True))


def test_a_looped_memory_decoders_step_rounding_its_inner_gradients_traces_its_passes_apart():
    """A training step of a decoder looping its memory layers, the model drawing no dropout of its own and
    its memories' inner products rounding their gradients stochastically (Qwix's `stochastic_rounding`
    stream, which no scan of the passes carries), traces its passes apart, each drawing its own rounding:
    its compiled program holds no loop of the passes, though each memory draws every stream the call gives
    (`InContextMemory._keys`), its dropout's among them (row 15800's review: that draw sent the step to
    the scan)."""
    pytest.importorskip("qwix")
    from dew.quantization import Quantization
    from dew.telemetry.instrumentation import hlo_instructions

    model, variables, ids = _looped(None)
    rounding = Quantization(patterns=(INNER,), bwd_qtype="int8", bwd_stochastic_rounding="uniform")
    quantized = rounding.apply(model)
    compiled = jax.jit(_step_gradients(quantized, variables, ids)).lower(jax.random.key(1)).compile()
    assert not any("looped/while" in traced for instruction in hlo_instructions(compiled).values()
                   for traced in instruction.traced)


def _looped(memory: InContextMemory | None):
    """A `decoder` of `memory` looping its two memory layers three times, its variables drawn and its
    tokens."""
    from dew.nn.backbones.decoder_stack import Loop

    model = decoder(memory, loop=Loop(3, layers=(0, 2)))
    ids = jax.random.randint(jax.random.key(3), (ROWS, LENGTH), 0, 37)
    return model, nn.unbox(model.init(jax.random.key(0), ids)), ids


def _step_gradients(model: nn.Module, variables, ids):
    """`model`'s training step's gradient of its logits' squared sum over `ids`, a function of the step's key
    (`training_rngs`: every stream a run's step gives)."""
    from dew.objectives.base import training_rngs

    def gradients(key):
        def loss(held):
            return jnp.sum(jnp.square(model.apply(held, ids, train=True, rngs=training_rngs(key))))
        return jax.grad(loss)(variables)
    return gradients


@pytest.mark.parametrize("name", sorted(ADAPTED))
def test_an_adapter_on_a_memorys_inner_kernels_trains_drops_and_merges(name):
    """LoRA on inner kernels of two memory layers (`dew.lora`), every head's or one head's alone: fresh,
    the decoder's logits are the base's bit for bit; its loss's gradient reaches every targeted B
    factor; a forward that carries the dropout stream drops the branches' inputs, so its logits move;
    and with drawn factors the adapted decoder computes its merge, on par against the merge in float64
    (check 1): a retention forgets the adapter's update as it forgets W_0's, and a linear memory's
    recurrence reads the adapted map."""
    from dew.lora import LoRA

    configuration, modules, targets = ADAPTED[name]
    model, wide = decoder(layer(configuration)), decoder(layer(configuration), dtype=jnp.float64)
    lora = LoRA(rank=2, modules=modules, dropout=0.5)
    # Every program compiled once and shared: the init the draws and the fresh base take, and the adapted
    # forward the fresh adapter, the dropped forward's reference and check 1's arm take.
    initialize = initializer(model)
    draw = factor_draw(initialize, model, lora)
    ids = jnp.asarray(draw(0)[1])
    base = initialize(jax.random.key(0), ids)
    adapter = lora.apply(model, base, key=0)
    adapted = adapter.model
    forward = jax.jit(adapted.apply)
    np.testing.assert_array_equal(np.asarray(forward(adapter.variables, ids)),
                                  np.asarray(jax.jit(model.apply)(base, ids)))

    @jax.jit
    def gradient_of(factors):
        return jax.grad(lambda factors: jnp.sum(adapted.apply({**adapter.variables, "params": factors}, ids)
                                                ** 2))(factors)

    gradient = gradient_of(adapter.variables["params"])
    inner = [leaf for path, leaf in traverse_util.flatten_dict(gradient).items()
             if path[-1] == "lora_B" and head_of(path) is not None]
    assert len(inner) == targets
    assert all(np.abs(np.asarray(leaf)).max() > 0 for leaf in inner)

    drawn_factors, ids = draw(0)
    dropped = jax.jit(lambda variables, ids, key: adapted.apply(variables, ids, rngs={"dropout": key}))(
        drawn_factors, ids, jax.random.key(3))
    assert not np.array_equal(np.asarray(dropped), np.asarray(forward(drawn_factors, ids)))

    def merged(model):
        return jax.jit(lambda variables, ids: model.apply(adapter.merge(variables), ids))

    assert_as_exact(forward, dew_path(merged(model)), draw,
                    f"adapted {name} memory", seeds=SEEDS["adapted memory"], truth_fn=merged(wide))


SCALE = 0.125
"""The FP8 input scale of the quantized checks' inner sites: inputs of a unit's spread take E4M3's
coarse steps at 8 to 16 times it."""


def explicit_rows_run(module: InContextMemory):
    """`module`'s forward over whole rows, the gradients of its weights and stream under a cotangent,
    its forward over rows packing two documents (`segments`), and a prefill of six tokens continued one
    a cached call (`decoded`)."""
    cached = decoded(module)

    @jax.jit
    def run(x, params, cotangent, segments):
        full, pull = jax.vjp(lambda held, x: module.apply(held, x), params, x)
        laid = coordinates(segments=segments, max_segments=2)
        call = MixerCall(metadata=AttentionMetadata(coordinates=laid))
        return full, pull(cotangent), module.apply(params, x, call), cached(x, params)

    return run


MESHED = {"titans": layer("titans"), "titans committed": layer("titans").clone(commit="chunk"),
          "ttt_linear": layer("ttt_linear"), "titans_linear": layer("titans_linear"),
          "gated_linear_attention": layer("gated_linear_attention"),
          "cms": layer("cms").clone(normalize=True, learning_rate=Gate(scale=STEP))}
"""The memories the mesh check splits: Titans' each token reading its own step or its chunk's start,
TTT-Linear's linear memory and Titans' on their mini-batched forms, a linear memory on the
recurrence, and a continuum-memory level, an existing gated MLP over the stream committing per chunk,
its keys and queries normalized as the papers' and at their step (over the raw stream, at the level's
own hundredth or the papers' step, its weights' gradients do not resolve within 512 seeds)."""


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("name", "axis"), [
    ("titans", "Explicit"), ("titans committed", "Explicit"),
    pytest.param("ttt_linear", "Explicit", id="ttt_linear-Explicit",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=32)),
    ("titans_linear", "Explicit"), ("gated_linear_attention", "Explicit"),
    pytest.param("cms", "Explicit", id="cms-Explicit",
                 marks=pytest.mark.check1_shards(seeds=512, per_task=128)),
    pytest.param("cms", "Auto", id="cms-Auto", marks=pytest.mark.check1_shards(seeds=512, per_task=128))])
def test_a_memory_runs_its_rows_split_over_a_data_axis(name, axis):
    """Rows split over a data axis, Explicit or Auto, as a run's batch is: a memory's forward, the
    gradients of its weights and stream, its forward over packed documents and a prefill continued token
    by token through its cache, each on the general chunk scan (each token reading its own step, or its
    chunk's start), the token scan or a linear memory's recurrence, are what one device computes, on
    par against float64 (check 1). On an Auto mesh a gated MLP's activations are placed per token as its
    rank names them."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    module = MESHED[name]
    mesh = jax.make_mesh((2,), ("data",), axis_types=(getattr(AxisType, axis),), devices=jax.devices()[:2])
    run, draw = explicit_rows_run(module), drawn(module)
    segments = np.broadcast_to(np.where(np.arange(LENGTH) < 5, 1, 2), (ROWS, LENGTH)).astype(np.int32)

    def placed(seed: int):
        x, params = draw(seed)
        cotangent = np.random.default_rng([1651, seed]).standard_normal((*x.shape[:2], WIDTH))
        return x, params, cotangent.astype(np.float32), segments

    @as_given
    def split(x, params, cotangent, segments):
        with jax.set_mesh(mesh):
            rows, whole = NamedSharding(mesh, PartitionSpec("data")), NamedSharding(mesh, PartitionSpec())
            return jax.device_get(run(jax.device_put(x, rows), jax.device_put(params, whole),
                                      jax.device_put(cotangent, rows), jax.device_put(segments, rows)))

    assert_as_exact(split, run, placed, f"{name} memory rows split over {axis}",
                    seeds=SEEDS["rows split cms" if name == "cms" else "rows split"],
                    truth_fn=explicit_rows_run(module.clone(dtype=jnp.float64)))


INNER = r"(.*/)?head_\d+/.*"
"""A Qwix pattern selecting every inner Dense of a memory's heads' networks."""


class ConvolvedMemory(nn.Module):
    """An inner network that convolves the view's vector as a one-channel signal, width kept: a memory's
    network that runs a convolution rather than a matmul."""

    dtype: jnp.dtype | None = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return nn.Conv(1, (3,), padding="SAME", dtype=self.dtype, name="conv")(x[..., None])[..., 0]


class GeneralMemory(nn.Module):
    """An inner network that maps the view's vector through a rank-three kernel (`DenseGeneral`),
    width kept: a matmul a weight-only rule quantizes whose kernel is no [in, out] matrix."""

    dtype: jnp.dtype | None = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return nn.DenseGeneral((2, x.shape[-1] // 2), use_bias=False, dtype=self.dtype,
                               name="general")(x).reshape(x.shape)


SERVED = {"moving": ((INNER,), None, True), "projections": ((r".*self_attn/[qkvo]_proj",), None, False),
          "convolved": ((INNER,), ConvolvedMemory(), True)}
"""The served-memory cases: the patterns serving quantizes, the memory's inner network (None: Titans'
MLP), and whether those weights move."""


def served_site(case: str):
    """The served-memory site `case` (`SERVED`): the served decoder over its stored tree, from seed 0's
    serving preparation, and check 1's arms over each seed's: the served decoder, quantized training
    from the stored W_0, and that training in float64, with the draw."""
    from model_support import model_draw

    from dew.quantization import Quantization, decoded_stored, quantize_for_serving

    patterns, network, moving = SERVED[case]
    memory = None if network is None else InContextMemory(
        network=network, heads=2, head_features=8, chunk=4, normalize=True,
        learning_rate=Gate(scale=STEP), momentum=Gate(), retention=Gate(bias=-2.0))
    model, wide = decoder(memory), decoder(memory, dtype=jnp.float64)
    spec = Quantization(patterns=patterns)
    draw_model = model_draw(model, (ROWS, LENGTH), 37)
    variables, ids = draw_model(0)
    served = quantize_for_serving(model, variables, spec, ids)[0]

    def draw(seed: int):
        variables, ids = draw_model(seed)
        stored = quantize_for_serving(model, variables, spec, ids)[1]
        start = {**variables, "params": decoded_stored(stored)["params"]} if moving else variables
        return stored, start, ids

    return (served, lambda stored, start, ids: served.apply(stored, ids),
            dew_path(lambda stored, start, ids: spec.apply(model).apply(start, ids)), draw,
            lambda stored, start, ids: spec.apply(wide).apply(start, ids))


@pytest.mark.parametrize("case", SERVED)
def test_a_served_memory_computes_the_quantized_memory_from_its_stored_w0(case):
    """Serving quantization (`quantize_for_serving`) of two memory layers' inner networks stores each
    head's W_0 quantized, the steps starting from the float it decodes to (`decoded_stored`), and rounds
    every product of the moving weights, a matmul's or a convolution's, as quantized training does
    (`moving_weights`): the served decoder computes what quantized training (`Quantization.apply`)
    computes from the stored W_0, on par against that training in float64 (check 1). Its projections,
    which no step moves, serve as quantized training computes them from their float weights. The same
    tree after a round trip through the host computes the same program bit for bit."""
    pytest.importorskip("qwix")
    from dew.quantization import Annotated

    served, dew_fn, reference_fn, draw, truth_fn = served_site(case)
    held, _, ids = draw(0)
    assert any(isinstance(leaf, Annotated)
               for leaf in jax.tree.leaves(held, is_leaf=lambda leaf: isinstance(leaf, Annotated)))
    reloaded = jax.tree.map(jnp.asarray, jax.device_get(held))
    np.testing.assert_array_equal(np.asarray(served.apply(reloaded, ids)),
                                  np.asarray(served.apply(held, ids)))
    assert_as_exact(dew_fn, reference_fn, draw, f"served memory {case}", seeds=SEEDS[f"served memory {case}"],
                    truth_fn=truth_fn)


@attending("reference")
def test_a_server_serves_a_quantized_memory_decoder_on_par_with_its_full_forward():
    """A memory decoder served quantized (`TextGeneration.quantized`: every inner Dense of its heads'
    networks, weights and activations) through a server's two slots draws tokens whose likelihoods are on
    par with the served decoder's full forward over the same tokens, against quantized training from its
    stored W_0 in float64 (check 1; `assert_served_as_exact`), as is the lone task's over its own draws.
    The tokens scored are each one's own: a moving weight's quantization rounds at boundaries that a 1e-7
    relative change of the weights crosses, moving the likelihoods by 1.2e-2 where the unquantized
    decoder moves by 1.4e-6, so a lone task batched with itself already moves its likelihoods by 8.8e-4
    and no two programs of it draw alike by rule (ledger 2032; armada probes IG2032 and IG2032c at main
    4c22ca953)."""
    pytest.importorskip("qwix")
    from model_support import Digits
    from serving_support import Served, assert_served_as_exact

    from dew.inference import RunProcessor, TextGeneration
    from dew.quantization import Quantization, decoded_stored
    from dew.sampling import Sampling

    model = decoder().clone(max_seq_len=64)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    spec = Quantization(patterns=(INNER,))
    task = TextGeneration(model, params, RunProcessor(Digits()), sampling=Sampling(temperature=0))
    bound = task.quantized(spec)
    # The served decoder computes quantized training from the float its stored W_0 decodes to (`served_site`),
    # each code times its scale in float64 for the truth, as the decoder's own decode computes it exactly.
    with jax.enable_x64(new_val=True):
        start = decoded_stored(widened(bound.variables))
    assert_served_as_exact(bound, (Served(3), Served(5)), "served quantized memory",
                           serving={"slots": 2, "capacity": 64}, alone=False,
                           seeds=(SEEDS["served quantized memory"], SEEDS["served quantized memory alone"]),
                           truth=(spec.apply(model), start))


@pytest.mark.parametrize("continuations", [1, 2])
@pytest.mark.parametrize(("network", "weight_only", "stochastic"),
                         [(None, False, True), ("dense-general", True, True)],
                         ids=["stochastic", "weight-only-dense-general"])
def test_a_served_memorys_prefix_is_its_rounding_streams_alone(network, weight_only, stochastic,
                                                               continuations):
    """A paged server's prefix cache shares a memory decoder's prompt state across requests where the
    state is the tokens' alone: a memory that rounds deterministically (unquantized) keeps no rounding
    key, so a second key reuses the first's prefix; one whose quantized backward rounds stochastically,
    a weight-only rule's matmuls of any rank among them, keeps its request's key in the cache
    (`dew.nn.kv_cache.ROUNDING_KEYS`) and serves, and only its own key reuses its prefix (ledger 2036): a
    request's continuations past its first (`TextGeneration.n`) fold its key again, so each is a key of
    its own, which reuses no other continuation's prefix."""
    from model_support import Digits

    from dew.inference import RunProcessor, TextGeneration
    from dew.inference.serving import Server
    from dew.inference.serving_caches import PagedKV
    from dew.sampling import Sampling

    memory = None if network is None else InContextMemory(
        network=GeneralMemory(), heads=2, head_features=8, chunk=4, normalize=True,
        learning_rate=Gate(scale=STEP), momentum=Gate(), retention=Gate(bias=-2.0))
    model = decoder(memory).clone(max_seq_len=64)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    task = TextGeneration(model, params, RunProcessor(Digits()),
                          sampling=Sampling(temperature=0, eos_token_ids=12), n=continuations)
    if weight_only is not None:
        pytest.importorskip("qwix")
        from dew.quantization import Quantization

        task = task.quantized(Quantization(patterns=(INNER,), weight_only=weight_only, bwd_qtype="int8",
                                           bwd_stochastic_rounding="uniform"))
    # A slot, and the prefix state it keeps, a continuation of each of two keys: both keys' states held.
    server = Server.from_task(task, slots=2 * continuations, capacity=64,
                              cache=PagedKV(page_size=16, prefix_cache=True))
    prompt = "1" * 33

    def reused(key: int | jax.Array) -> int:
        before = server.prefix_hits
        server(prompt, 2, key=key)
        return server.prefix_hits - before

    assert (reused(1) > 0) == (continuations > 1 and not stochastic)
    assert (reused(2) > 0) is not stochastic
    assert reused(1) > 0
    # Under a key given as an array too, by its bits: another array of the same ones reuses its prefix.
    seventh, again = jax.block_until_ready([jax.random.key(7), jax.random.key(7)])
    assert (reused(seventh) > 0) is not stochastic
    assert reused(again) > 0


def test_a_memory_decoder_marks_and_climbs_by_the_paths_it_can_take(capsys):
    """A memory kind marks (`MixerBase.marks`) the residuals of every path its configuration can take,
    since a wrapper the kind cannot see takes a linear memory off the recurrence: each name a decoder of
    the kind marks, as a policy saving that name alone keeps for the backward more than a policy saving
    nothing, is among them, wrapped or not, and the decoder's remat ladder skips by them. A linear
    memory on the delta rule marks the rule's port's decay, inverse and memory on the recurrence, and
    its chunk scan's carry under an input quantization of its first head, which takes it off the
    recurrence; its ladder takes the recurrence rung, which recomputes the rule's memory (its one recurrence
    memory: no log-linear levels). Titans' memory marks its
    carry and its chunks' own values (row 6577), and its ladder has no such rung: it climbs through
    `save_dot_except_mlpwi`, which keeps the chunks, to `full`, the one rung that recomputes them."""
    from jax.ad_checkpoint import print_saved_residuals
    from model_support import TINY_DECODER

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.mixers.memory import InContextMemoryMixer
    from dew.nn.residuals import DELTA_RESIDUALS, MEMORY_RESIDUALS
    from dew.quantization import QUANTIZATION, InputQuantization

    ids = jax.random.randint(jax.random.key(3), (2, LENGTH), 0, 37)

    def kept(memory: InContextMemory, *, quantized: bool = False) -> tuple[set[str], list]:
        kind = InContextMemoryMixer(memory)
        model = CausalTransformer(**{"vocab_size": 37, **TINY_DECODER, "dtype": jnp.float32, "mixer": kind})
        variables = nn.unbox(model.init(jax.random.key(4), ids))
        if quantized:
            sites = tuple((site, "fp8") for site in inner_sites(variables["params"], heads=(0,)))
            record = InputQuantization(sites=sites)
            model = record.apply(model)
            scales = jax.tree.map(lambda _: np.float32(SCALE), record.declared())
            variables = {**variables, QUANTIZATION: scales}

        def saved(names: tuple[str, ...]) -> str:
            capsys.readouterr()
            loss = jax.checkpoint(lambda held: jnp.sum(model.apply(held, ids) ** 2),
                                  policy=RematPolicy(save=names).checkpoint_policy())
            print_saved_residuals(loss, variables)
            return capsys.readouterr().out

        nothing = saved(())
        marked = {name for name in (*DELTA_RESIDUALS, *MEMORY_RESIDUALS) if saved((name,)) != nothing}
        assert marked and marked <= set(kind.marks())
        climbed = [model]
        while (stronger := climbed[-1].recompute_more()) is not None:
            climbed.append(stronger)
        return marked, [rung.recompute_record() for rung in climbed]

    with row_names_port("gated_delta_rule", "fla"):
        delta, delta_rungs = kept(layer("delta_rule"))
        quantized, _ = kept(layer("delta_rule"), quantized=True)
    titans, titans_rungs = kept(layer("titans"))
    assert set(DELTA_RESIDUALS) <= delta and "all_but_recurrence_memory" in delta_rungs
    assert CARRY in quantized
    assert {CARRY, CHUNK} <= titans and "all_but_recurrence_memory" not in titans_rungs
    # Every rung that changes what its layers keep, in order: the norms' outputs kept, then not (`minimal`),
    # the gate projection's output held on the host (`minimal_offload_gate`), `save_dot_except_mlpwi` keeps
    # the chunks (and the MLP's names no more but its down projection's), `full` alone recomputes them (train
    # 933 F2: kept alike, the climb skipped one).
    assert titans_rungs == [None, CONTEXT_RUNG, "minimal", "minimal_offload_gate", "save_dot_except_mlpwi",
                            "full"]


@pytest.mark.parametrize("scan, mixer", [("plain", "gated_delta_net"), ("scanned", "kimi_delta_attention")])
def test_a_rung_recomputing_the_delta_memory_holds_less_at_the_steps_peak(scan, mixer):
    """Two delta rule layers over 256 tokens compiled for an H100 at four microbatches, their port's (fla's
    gated delta rule, a decay a head; its Kimi delta attention, a decay a key dimension): the step whose
    rung recomputes the delta rule's memory in its backward ('all_but_delta_memory') holds fewer bytes of
    temporaries than the step keeping it, whether the stack is unrolled or scanned (row 15043: unrolled,
    XLA formed each layer's recomputed memory where the forward's residuals stood, the peak holding it as
    the step keeping it did, to the byte)."""
    import optax
    from test_compile_ahead import gpus

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels import generation
    from dew.nn.kernels.generation import assumed
    from dew.objectives.lm import LMObjective
    from dew.registry import mixers
    from dew.training import MeshSpec, Trainer
    from dew.training.ahead import compile_ahead

    fields = ({"linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 8,
               "linear_value_head_dim": 8} if mixer == "gated_delta_net"
              else {"linear_num_heads": 2, "linear_head_dim": 8, "linear_conv_kernel_dim": 4})
    batch = {"text": jnp.asarray((np.arange(32 * 257).reshape(32, 257) * 7) % 64, jnp.int32)}

    def temporaries(remat: str | None) -> int:
        model = CausalTransformer(vocab_size=64, emb_features=64, num_layers=2, num_heads=2, mlp_features=128,
                                  max_seq_len=256, mixer=mixers.build(mixer, **fields),
                                  **({} if remat is None else {"remat": remat}))
        trainer = Trainer(LMObjective(model, seq_len=256), optax.sgd(1e-2), key=jax.random.key(0),
                          mesh=MeshSpec().build(gpus("sm90")), split=4)
        with assumed("sm90"), generation.chosen(layer_scan=scan), row_names_port("gated_delta_rule", "fla"):
            return compile_ahead(trainer, batch).temp_bytes

    assert temporaries("all_but_delta_memory") < temporaries(None)


@pytest.mark.parametrize("memory", [None, "delta_rule"])
def test_a_served_memory_rounds_its_moving_gradients_from_its_requests_stream(memory):
    """A memory decoder served quantized (`TextGeneration.quantized`) under a spec that rounds the
    backward stochastically (`bwd_qtype`, `bwd_stochastic_rounding`) draws its inner steps' rounding
    from its request's own key (`dew.sampling.text.rounding_keys`), Titans' MLP and a linear memory
    whose cache holds the recurrence's state alike: a task call and one live server each repeat a
    request alike, and another key moves its likelihoods though greedy decoding draws nothing. The
    server is built with RBG the default and serves outside that context, its streams of the
    implementation its cache was opened with (3943). A row's stream is its own
    (`test_a_cached_memorys_rounding_is_each_rows_own`). Without the stream the decode raised in Qwix's
    make_rng (ledger 2020)."""
    pytest.importorskip("qwix")
    from model_support import Digits

    from dew.inference import RunProcessor, TextGeneration
    from dew.inference.serving import Server
    from dew.quantization import Quantization
    from dew.sampling import Sampling

    model = decoder(None if memory is None else layer(memory)).clone(max_seq_len=64)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    task = TextGeneration(model, params, RunProcessor(Digits()),
                          sampling=Sampling(temperature=0, eos_token_ids=12))
    bound = task.quantized(Quantization(patterns=(INNER,), bwd_qtype="int8",
                                        bwd_stochastic_rounding="uniform"))
    with jax.default_prng_impl("rbg"):
        server = Server.from_task(bound, slots=2, capacity=64)

    def likelihoods(result) -> np.ndarray:
        return np.asarray(result.raw_log_probs)

    for generate in (lambda prompts, key: [bound(prompt, 4, key=key) for prompt in prompts],
                     lambda prompts, key: server(prompts, 4, key=key)):
        (first,), (again,), (moved,) = generate(["12"], 3), generate(["12"], 3), generate(["12"], 4)
        np.testing.assert_array_equal(likelihoods(again), likelihoods(first))
        assert not np.array_equal(likelihoods(moved), likelihoods(first))


def test_a_request_under_a_key_still_computed_is_served_waiting_for_none(monkeypatch):
    """A request whose key an earlier program is still computing, to a server that names its prefixes by it:
    it is seated at once, reads nothing of the key and so shares no prefix, and draws what it draws alone;
    the same key once computed shares its prefix again (row 19533: the submit read the key, so it waited out
    the program)."""
    pytest.importorskip("qwix")
    from model_support import Digits
    from serving_support import assert_same_draws

    from dew.inference import PagedKV, RunProcessor, Server, TextGeneration
    from dew.quantization import Quantization
    from dew.sampling import Sampling

    model = decoder().clone(max_seq_len=64)
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 2), jnp.int32)))
    task = TextGeneration(model, params, RunProcessor(Digits()),
                          sampling=Sampling(temperature=0, eos_token_ids=12)).quantized(
        Quantization(patterns=(INNER,), bwd_qtype="int8", bwd_stochastic_rounding="uniform"))
    server = Server.from_task(task, slots=2, capacity=64, cache=PagedKV(page_size=16, prefix_cache=True))
    prompt, key = "1" * 33, jax.block_until_ready(jax.random.key(5))
    alone = task(prompt, 2, key=key)

    def reused() -> int:
        before = server.prefix_hits
        (own,) = server(prompt, 2, key=key)
        assert_same_draws(own, alone)
        return server.prefix_hits - before

    assert reused() == 0 and reused() > 0
    with monkeypatch.context() as computing:
        # Every array as one a program is still computing.
        computing.setattr(type(jax.random.key_data(key)), "is_ready", lambda array: False)
        assert reused() == 0
    assert reused() > 0
    # A pool of twelve pages of eight, four of them the prompt's own and eight a longer row's: the request
    # finds no page to be seated in while its key is computed, and shares its prefix once both are there.
    server = Server.from_task(task, slots=2, capacity=64, cache=PagedKV(page_size=8, pages=12,
                                                                       prefix_cache=True))
    assert reused() == 0
    before = server.prefix_hits
    with monkeypatch.context() as computing:
        computing.setattr(type(jax.random.key_data(key)), "is_ready", lambda array: False)
        server.submit("2" * 57, 2, key=1)
        waiting = server.submit(prompt, 2, key=key)
        server.step()
        assert (server.occupancy, server.queued) == (1, 1)
    server.run()
    assert_same_draws(waiting.result(), alone)
    assert server.prefix_hits > before


NORMED_RUNG = "minimal_with_normed_delta_proj_scan_and_conv"
"""A rung an earlier ladder climbed to keeping each pre-norm's output (`Residual.NORMED`), not the
attention's context (`RETIRED_RUNGS`)."""
MIXER_NORMED_RUNG = "minimal_with_mixer_normed_delta_proj_scan_and_conv"
"""One keeping a mixer's own norm's output beside them (`Residual.MIXER_NORMED`), retired alike."""
CONTEXT_RUNG = "minimal_with_context_mixer_normed_delta_proj_scan_and_conv"
"""The rung keeping every product's output and the attention's context beside the norms', which recomputes
no product (row 19633)."""
UNNORMED_RUNG = "minimal_with_context_delta_proj_scan_and_conv"
"""The rung above it, keeping every product's output and the attention's context but no norm's output, which
recomputes no product either (row 20922)."""


def _two_layers(remat: str | None = None, *, delta: bool = True):
    """Two layers of a gated delta net's decoder, or an attention decoder's, at `remat`."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.registry import mixers

    fields = {"linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 8,
              "linear_value_head_dim": 8}
    return CausalTransformer(vocab_size=64, emb_features=64, num_layers=2, num_heads=2, mlp_features=128,
                             max_seq_len=32, **({"mixer": mixers.build("gated_delta_net", **fields)}
                                                if delta else {}),
                             **({} if remat is None else {"remat": remat}))


def _climbed(model) -> list:
    """`model`'s rung and every rung its ladder climbs to, by their records."""
    climbed = [model]
    while (stronger := climbed[-1].recompute_more()) is not None:
        climbed.append(stronger)
    return [rung.recompute_record() for rung in climbed]


def _formed(remat: str | None, primitive: str, *, delta: bool = True) -> int:
    """The `primitive` equations the step's gradient of `_two_layers` at `remat` holds, its backward's
    recomputed ones among them."""
    model = _two_layers(remat, delta=delta)
    ids = jnp.asarray(np.arange(2 * 16).reshape(2, 16) % 64, jnp.int32)
    variables = nn.unbox(model.init(jax.random.key(0), ids))
    traced = jax.make_jaxpr(jax.grad(lambda params: jnp.sum(
        model.apply({**variables, "params": params}, ids))))(variables["params"])
    return sum(equation.primitive.name == primitive for equation in equations(traced, platform="cpu"))


def test_a_rung_keeping_a_delta_nets_projections_recomputes_none_of_their_products():
    """A gated delta net's decoder climbs from 'all_but_delta_memory' to the rung that keeps the net's
    projections' outputs (`Residual.DELTA_PROJ`) beside 'minimal_with_scan_and_conv''s saves, whose backward
    recomputes none of the projections that rung's recomputes; an attention decoder, which marks no such
    output, never stands on it (row 15472: a step that fit with them recomputed every delta-net layer's
    projections)."""
    rung = "minimal_with_delta_proj_scan_and_conv"
    assert _climbed(_two_layers("all_but_delta_memory"))[:5] == [
        "all_but_delta_memory", CONTEXT_RUNG, UNNORMED_RUNG, rung, "minimal_with_scan_and_conv"]
    assert rung not in _climbed(_two_layers(delta=False))
    # Each of the two layers' five projections (queries, keys and values as one; its output gate; its two
    # gates, apart on a CPU; its output) formed once, where the next rung's backward forms each again.
    assert _formed("minimal_with_scan_and_conv", "dot_general") - _formed(rung, "dot_general") == 2 * 5


@pytest.mark.parametrize("delta", [True, False], ids=["gated delta net", "attention"])
def test_a_rung_past_the_norms_outputs_recomputes_no_product_and_forms_only_the_norms_again(delta):
    """A decoder climbs from 'all_but_recurrence_memory' past the rung keeping every name to the one keeping
    every product's output and the attention's context but no norm's (row 20922: the norms hold more than the
    context, which the rungs dropping it first replayed every attention's forward for), a gated delta net's
    and an attention decoder's alike: its backward forms each layer's two pre-norms again, and a delta net's
    gated norm, for the rows its projections' weight gradients read, and no product the rung below forms
    none of."""
    climbed = _climbed(_two_layers("all_but_recurrence_memory", delta=delta))
    assert climbed[1:3] == [CONTEXT_RUNG, UNNORMED_RUNG], climbed
    # The norms inside a layer's mixer (its queries' and keys' heads) are replayed on both rungs alike: two
    # layers' two pre-norms, and each delta net's gated norm, each one root, are the difference.
    assert _formed(UNNORMED_RUNG, "rsqrt", delta=delta) - _formed(CONTEXT_RUNG, "rsqrt", delta=delta) == (
        2 * 2 + (2 if delta else 0))
    assert _formed(UNNORMED_RUNG, "dot_general", delta=delta) == _formed(CONTEXT_RUNG, "dot_general",
                                                                         delta=delta)


def test_a_rung_an_earlier_ladder_kept_the_norms_on_restores_itself_and_climbs_on_past_its_successor():
    """A checkpoint recording a rung an earlier ladder climbed to, keeping the norms' outputs and not the
    attention's context (`RETIRED_RUNGS`), restores as itself, its backward forming each delta net's gated
    norm once where the pre-norms' rung forms it again (row 15425), and climbs on from the rung that took its
    place, past its context, to the rung keeping a delta net's projections."""
    restored = _two_layers().restore_recompute(MIXER_NORMED_RUNG)
    assert _climbed(restored)[:2] == [MIXER_NORMED_RUNG, "minimal_with_delta_proj_scan_and_conv"]
    assert _formed(NORMED_RUNG, "rsqrt") - _formed(MIXER_NORMED_RUNG, "rsqrt") == 2


def test_a_decoder_norming_no_sublayers_input_never_stands_on_the_normed_rung():
    """A decoder none of whose blocks runs a pre-norm (one layer reading its attention's input unnormed, with
    no feed-forward) marks no pre-norm's output, so its ladder never compiles the rung keeping them: it
    stands on the rung above, which keeps all it marks."""
    from dew.nn.backbones.causal_transformer import CausalTransformer

    bare = CausalTransformer(vocab_size=64, emb_features=64, num_layers=1, num_heads=2, mlp_features=0,
                             max_seq_len=32, first_attention_norm=False)
    assert "normed" not in bare.marked_residuals()
    assert CONTEXT_RUNG not in _climbed(bare)
