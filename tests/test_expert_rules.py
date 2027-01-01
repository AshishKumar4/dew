"""A mixture's experts under a quantization (`dew.nn.expert_rules`, row 21492): dense ones train in the rule
over them, each expert as a Dense of its own rows and matrix, and a release's packed ones refuse a rule or a
recipe, which their codes would pass by."""

import contextlib
import functools
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from low_precision_support import nvfp4
from reference_error import assert_rows_near, equations

from dew.nn.dense import Dense, RuleRefused
from dew.nn.kernels import formats, generation
from dew.nn.kernels.generation import run_precision
from dew.nn.kernels.selection import KernelRefused
from dew.nn.moe import ExpertMLP, expert_projection
from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics, RecipeRefused, projection_role
from dew.quantization import QUANTIZATION, Quantization

pytest.importorskip("qwix")

SIZES = (16, 0, 48, 24)
"""The rows of each expert: one reads none, and rows past them all are no expert's."""


class _Grouped(nn.Module):
    """Expert-sorted rows through each expert's matrix, as a mixture multiplies them."""

    @nn.compact
    def __call__(self, x):
        kernel = self.param("kernel", nn.initializers.normal(), (len(SIZES), 64, 32), jnp.float32)
        return expert_projection(x, kernel, jnp.asarray(SIZES, jnp.int32), jnp.bfloat16, "auto", None)


@pytest.mark.parametrize("spec", [
    Quantization(), Quantization(dtype="fp8"), Quantization(calibration="absmax,0.8"),
    Quantization(tile_size=16), Quantization(weight_only=True), Quantization(bwd_qtype="int8")],
    ids=["int8", "fp8", "clipped", "tiled", "weights alone", "gradients too"])
def test_an_expert_a_rule_quantizes_computes_as_a_dense_of_its_rows_and_matrix(spec):
    """Each expert's output and gradients under a run's `Quantization`, on par with a Dense of its matrix over
    its rows alone under the same: every setting of the spec, not its dtype alone, an expert's scales its own
    whatever magnitude another's matrix and rows have."""
    rng = np.random.default_rng(21492)
    magnitudes = np.repeat([1.0, 1.0, 16.0, 0.125], SIZES)[:, None]
    rows = np.concatenate([rng.standard_normal((sum(SIZES), 64)) * magnitudes, rng.standard_normal((8, 64))])
    x, kernels = jnp.asarray(rows, jnp.bfloat16), jnp.asarray(
        rng.standard_normal((4, 64, 32)) * np.array([0.125, 1, 1, 16])[:, None, None], jnp.float32)
    pulled = jnp.asarray(rng.standard_normal((len(rows), 32)), jnp.bfloat16)

    @functools.partial(jax.jit, static_argnums=0)
    def learned(model, kernel, x, pulled):
        out, pull = jax.vjp(lambda kernel, x: jnp.asarray(model.apply({"params": {"kernel": kernel}}, x)),
                            kernel, x)
        return out, *pull(pulled)

    grouped = [np.asarray(jnp.asarray(leaf, jnp.float32)) for leaf in learned(
        spec.apply(_Grouped()), kernels, x, pulled)]
    alone = spec.apply(Dense(32, use_bias=False, dtype=jnp.bfloat16))
    start = 0
    for expert, size in enumerate(SIZES):
        own = slice(start, start := start + size)
        if not size:
            continue
        stated = learned(alone, kernels[expert], x[own], pulled[own])
        for name, found, expected in zip(("output", "kernel's gradient", "rows' gradient"),
                                         (grouped[0][own], grouped[1][expert], grouped[2][own]), stated,
                                         strict=True):
            scale = float(np.max(np.abs(np.asarray(expected, np.float32))))
            assert_rows_near(found / scale, np.asarray(expected, np.float32) / scale,
                             f"expert {expert}'s {name}", scaled=2.0**-6)
    assert not grouped[0][start:].any() and not grouped[2][start:].any() and not grouped[1][1].any()


@pytest.mark.parametrize("spec", [Quantization(), Quantization(dtype="fp8"), Quantization(weight_only=True),
                                  Quantization(tile_size=16)], ids=["int8", "fp8", "weights alone", "tiled"])
def test_an_expert_quantized_for_serving_computes_as_a_dense_of_its_rows_and_matrix_served(spec):
    """Served (`quantize_for_serving`), the experts' matrices are stored quantized, as a Linear's kernel is,
    and each expert's rows multiply its matrix as a Dense of that matrix served under the same spec computes
    them, each expert's scales its own whatever magnitude another's matrix and rows have; rows past every
    expert's give nothing (row 21493: the experts stayed in float)."""
    from dew.quantization import quantize_for_serving

    rng = np.random.default_rng(21493)
    magnitudes = np.repeat([1.0, 1.0, 16.0, 0.125], SIZES)[:, None]
    rows = np.concatenate([rng.standard_normal((sum(SIZES), 64)) * magnitudes, rng.standard_normal((8, 64))])
    x, kernels = jnp.asarray(rows, jnp.bfloat16), jnp.asarray(
        rng.standard_normal((4, 64, 32)) * np.array([0.125, 1, 1, 16])[:, None, None], jnp.float32)
    model, stored = quantize_for_serving(_Grouped(), {"params": {"kernel": kernels}}, spec, x)
    held = jax.tree.leaves(stored["params"]["kernel"])
    assert any(jnp.dtype(leaf.dtype) == jnp.dtype(jnp.int8 if spec.dtype == "int8" else jnp.float8_e4m3fn)
               for leaf in held), held
    grouped = np.asarray(jnp.asarray(model.apply(stored, x), jnp.float32))
    plain = np.asarray(jnp.asarray(_Grouped().apply({"params": {"kernel": kernels}}, x), jnp.float32))
    alone = Dense(32, use_bias=False, dtype=jnp.bfloat16)
    start = 0
    for expert, size in enumerate(SIZES):
        own = slice(start, start := start + size)
        if not size:
            continue
        served, kept = quantize_for_serving(alone, {"params": {"kernel": kernels[expert]}}, spec, x[own])
        expected = np.asarray(jnp.asarray(served.apply(kept, x[own]), jnp.float32))
        scale = float(np.max(np.abs(expected)))
        # Within a bf16 rounding of the Dense's: the scales multiply in another order before it.
        assert_rows_near(grouped[own] / scale, expected / scale, f"expert {expert}'s output", scaled=2.0**-7)
        assert np.abs(grouped[own] - plain[own]).max() > 0, expert
    assert not grouped[start:].any()


@pytest.mark.parametrize("spec", [Quantization(), Quantization(weight_only=True)],
                         ids=["int8", "weights alone"])
@pytest.mark.parametrize("kind", ["mixture", "gpt-oss"])
def test_a_mixture_quantized_for_serving_holds_its_banks_quantized_and_serves_them(kind, spec):
    """A mixture served (`quantize_for_serving`: `ExpertMLP`'s banks, each a module of its own, and
    GPT-OSS's, its own parameters) holds each expert bank stored quantized, as the rule over its grouped
    products stores it where the layer reads it (`expert_rules.served_bank`, row 21493: they stayed in
    float), and serves what the mixture over those banks dequantized computes, its rows rounded where the
    rule rounds them; one whose patterns leave its experts holds them in float."""
    import qwix

    from dew.nn.gpt_oss import GptOssExperts
    from dew.quantization import Annotated, quantize_for_serving

    if kind == "mixture":
        layer, call, names = _layer(), _call(), ("gate_proj", "up_proj", "down_proj")
    else:
        layer, names = GptOssExperts(64, 64, EXPERTS, dtype=jnp.bfloat16), ("gate_up_proj", "down_proj")
        call = (jnp.asarray(np.random.default_rng(4).standard_normal((16, 64)), jnp.bfloat16),
                jnp.full((16, 2), 0.5, jnp.float32),
                jnp.asarray(np.random.default_rng(5).integers(0, EXPERTS, (16, 2)), jnp.int32))
    params = _drawn(layer, call)

    def bank(tree, name):
        return tree["params"][name]["kernel"] if kind == "mixture" else tree["params"][name]

    def with_banks(banks: dict) -> dict:
        held = {**params["params"]}
        for name, value in banks.items():
            held[name] = {**held[name], "kernel": value} if kind == "mixture" else value
        return {**params, "params": held}

    model, stored = quantize_for_serving(layer, params, spec, *call)
    assert all(isinstance(bank(stored, name), Annotated)
               and jnp.dtype(bank(stored, name).array.qvalue.dtype) == jnp.int8 for name in names)
    served = np.asarray(jnp.asarray(model.apply(stored, *call), jnp.float32))
    plain = np.asarray(jnp.asarray(layer.apply(params, *call), jnp.float32))
    # Each bank's values as the served mixture reads them: its scales in the compute dtype, as a served
    # Linear's kernel's are.
    dequantized = with_banks({name: qwix.dequantize(bank(stored, name).array.astype(jnp.bfloat16))
                              for name in names})
    decoded = np.asarray(jnp.asarray(layer.apply(dequantized, *call), jnp.float32))
    scale = float(np.max(np.abs(plain)))
    assert np.abs(served - plain).max() > 0
    # Weights alone: the banks' values; else their rows rounded too, within int8's rounding of them.
    assert_rows_near(served / scale, decoded / scale, f"{kind} served",
                     scaled=2.0**-7 if spec.weight_only else 2.0**-4)
    _, kept = quantize_for_serving(layer, params, Quantization(patterns=("another",)), *call)
    assert all(isinstance(bank(kept, name), jax.Array) for name in names)


WIDTH, EXPERTS = 512, 4


def _layer(**fields):
    return ExpertMLP(**{"num_experts": EXPERTS, "hidden_features": WIDTH, "out_features": WIDTH,
                        "dtype": jnp.bfloat16, **fields})


def _call(rows=32):
    rng = np.random.default_rng(3)
    return (jnp.asarray(rng.standard_normal((rows, WIDTH)), jnp.bfloat16),
            jnp.full((rows, 2), 0.5, jnp.float32),
            jnp.asarray(rng.integers(0, EXPERTS, (rows, 2)), jnp.int32))


def _drawn(layer, call):
    return jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float32),
                        nn.unbox(layer.init(jax.random.key(0), *call)))


class _Twice(nn.Module):
    """One bound mixture called on its own output: two routed passes over one layer's banks."""

    @nn.compact
    def __call__(self, x, weights, ids):
        experts = _layer(name="experts")
        return experts(experts(x, weights, ids), weights, ids)


def test_a_mixture_called_twice_is_served_by_the_banks_its_first_call_stored():
    """A model calling one bound mixture twice, quantized for serving: its first call stores each bank
    quantized and its second reads the one stored, serving what the mixture served alone computes twice (row
    21805: the second call stored its setup's float bank again over the annotation, which Qwix refused)."""
    from dew.quantization import Annotated, quantize_for_serving

    spec, call = Quantization(weight_only=True), _call()
    params = _drawn(_Twice(), call)
    model, stored = quantize_for_serving(_Twice(), params, spec, *call)
    assert all(isinstance(stored["params"]["experts"][name]["kernel"], Annotated)
               for name in ("gate_proj", "up_proj", "down_proj"))
    alone, kept = quantize_for_serving(_layer(), {"params": params["params"]["experts"]}, spec, *call)
    np.testing.assert_array_equal(model.apply(stored, *call),
                                  alone.apply(kept, alone.apply(kept, *call), *call[1:]))


def _stack(layers: int = 2, **fields):
    """A bfloat16 decoder of `layers` like mixtures of `EXPERTS` experts (`fields` its own beside them), and
    tokens it reads."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture

    model = CausalTransformer(**{"vocab_size": 64, "emb_features": 64, "num_layers": layers, "num_heads": 4,
                                 "mlp_features": 128, "max_seq_len": 64, "dtype": jnp.bfloat16,
                                 "tie_embeddings": False, "mixture": Mixture(experts=EXPERTS, top_k=2),
                                 **fields})
    return model, jnp.asarray(np.random.default_rng(layers).integers(0, 64, (2, 8)), jnp.int32)


def _served(spec: Quantization, layers: int = 2, **fields):
    """`_stack`'s decoder quantized for serving under `spec`: the served model, its stored tree and tokens."""
    from dew.quantization import quantize_for_serving

    model, tokens = _stack(layers, **fields)
    drawn = nn.unbox(model.init(jax.random.key(0), tokens))
    served, stored = quantize_for_serving(model, drawn, spec, tokens)
    return served, stored, tokens


def _logits(model: nn.Module, variables, tokens, scan: str) -> np.ndarray:
    """`model`'s logits over `tokens`, its stack run a layer at a time (`plain`) or scanned, as fp32."""
    with generation.chosen(layer_scan=scan):
        return np.asarray(jnp.asarray(model.apply(variables, tokens), jnp.float32))


@pytest.mark.parametrize("spec, fields", [
    (Quantization(patterns=("layers_[0-9]+/mlp/experts",)), {}),
    (Quantization(weight_only=True, patterns=("layers_[0-9]+/mlp/experts",)), {}),
    (Quantization(patterns=("layers_[0-9]+/mlp/experts",)),
     {"layers": 4, "layer_types": ("sliding_attention", "full_attention") * 2,
      "kinds": {"sliding_attention": {"window": 4}}}),
    (Quantization(weight_only=True, patterns=("layers_0/mlp/experts", "layers_1/mlp/experts")), {})],
    ids=["int8", "weights alone", "int8 over a periodic run", "a pattern each layer"])
def test_a_scanned_run_of_layers_serves_the_rule_that_names_each_of_its_layers(spec, fields):
    """A stack of mixtures quantized for serving under a rule naming its layers by index: its scanned run of
    them (`layers_0_1`; a periodic run's position, `layers_0_3/layers_1`, at each of its repeats) reads the
    rule of the layers it holds, as the model stores them, its rows' rounding too, and serves what the stack
    run a layer at a time serves (row 21804: the run's own path matched no rule, and a float product read the
    banks stored quantized; row 21830: a periodic run's position matched none either; row 21832: a pattern
    each layer, of one recipe, was refused)."""
    from dew.quantization import Annotated

    served, stored, tokens = _served(spec, **fields)
    assert all(isinstance(stored["params"][f"layers_{layer}"]["mlp"]["experts"][name]["kernel"], Annotated)
               for layer in range(fields.get("layers", 2)) for name in ("gate_proj", "up_proj", "down_proj"))
    np.testing.assert_array_equal(_logits(served, stored, tokens, "scanned"),
                                  _logits(served, stored, tokens, "plain"))


def test_a_stack_trained_quantized_at_one_layer_draws_alike_and_runs_that_layer_apart():
    """A stack of like mixtures under quantized training whose pattern names one layer's experts: it draws as
    one scanned run, whose draw keeps nothing a rule changes, and runs the layer the rule selects apart from
    the one it leaves, each as a stack run a layer at a time runs it, its experts quantized (row 21832: the
    draw's run read a rule for one layer and none for the other, and was refused)."""
    model, tokens = _stack()
    quantized = Quantization(patterns=("layers_0/mlp/experts",)).apply(model)
    variables = nn.unbox(quantized.init(jax.random.key(0), tokens))
    scanned = _logits(quantized, variables, tokens, "scanned")
    np.testing.assert_array_equal(scanned, _logits(quantized, variables, tokens, "plain"))
    assert np.abs(scanned - _logits(model, variables, tokens, "plain")).max() > 0


@pytest.mark.mesh(devices=2)
def test_a_pipelined_stack_quantizes_the_experts_its_patterns_name_at_every_stage():
    """A stack of like fp32 mixtures under quantized training naming every layer's experts by index, run over
    two pipeline stages in two microbatches: each stage's layer reads the rule of the layers it stands for
    (`sharding.stored_paths`), so the pipeline computes what it computes under a pattern its stages' own
    paths match, its experts quantized, not what the float experts compute (row 21831: a stage's layer
    matched no rule, and its experts ran in float). Naming the middle two layers' weights alone, the stages
    repeat the two, the first and last layers, left in float, each on every stage (`split_stages`): the
    pipeline quantizes the two as any pattern naming them does, and neither the float stack's nor every
    layer's quantized (row 21859: a stage paired a layer the rule selects with one it leaves, whose rules
    refused)."""
    from dew.nn.sharding import pipeline_microbatches
    from dew.training import Layout, MeshSpec

    model, tokens = _stack(4, dtype=jnp.float32)
    mesh = MeshSpec(stage=2).build(jax.devices()[:2])
    variables = nn.unbox(model.init(jax.random.key(0), tokens))
    placed = jax.device_put(variables, Layout().shardings(mesh, variables))

    def staged(model: nn.Module) -> np.ndarray:
        with jax.set_mesh(mesh), pipeline_microbatches(2):
            return np.asarray(jax.jit(model.apply)(placed, tokens), np.float32)

    named, matched = (staged(Quantization(patterns=(pattern,)).apply(model))
                      for pattern in ("layers_[0-9]+/mlp/experts", ".*/mlp/experts"))
    np.testing.assert_array_equal(named, matched)
    assert np.abs(named - staged(model)).max() > 0
    # The middle two quantized, however named, the first and last layers left as they are.
    patterns = ("layers_[12]/mlp/experts", "layers_(1|2)/mlp/experts", "layers_[0-9]+/mlp/experts")
    middle, spelled, every = (staged(Quantization(weight_only=True, patterns=(pattern,)).apply(model))
                              for pattern in patterns)
    np.testing.assert_array_equal(middle, spelled)
    assert np.abs(middle - staged(model)).max() > 0 and np.abs(middle - every).max() > 0


def test_a_scanned_run_reading_its_attention_from_the_host_serves_its_experts_as_stored():
    """A stack of like mixtures quantized for serving, its attention's parameters in host memory and its
    experts' banks on the device: its scanned run fetches each layer's attention and hands it its experts'
    banks whole beside its layer (`expert_parameters.Layered`), read at that layer as stored
    (`expert_rules.stored_bank`), so it serves what the stack run a layer at a time serves (row 21835: the
    banks handed whole refused)."""
    from dew.nn.host_memory import hosted

    served, stored, tokens = _served(Quantization(weight_only=True, patterns=("layers_[0-9]+/mlp/experts",)))
    params = {name: {**tree, "self_attn": hosted(tree["self_attn"])} if name.startswith("layers_") else tree
              for name, tree in stored["params"].items()}
    np.testing.assert_array_equal(_logits(served, {**stored, "params": params}, tokens, "scanned"),
                                  _logits(served, stored, tokens, "plain"))


def test_an_exchanges_rounds_read_a_served_bank_as_it_stores_its_scales():
    """A mixture's bfloat16 banks quantized for serving, read by an expert exchange whose rounds read their
    parameters wide (`expert_parameters._read_wide`, a copy beside each 16-bit matrix): a served bank passes
    as stored, so an adapter's trained experts set into it quantize by its own recipe as into the bank itself
    (`kept_slices.with_slices`; row 21833: each bfloat16 scale became a copy beside its master, three leaves
    where the recipe made two, and the exchange's step refused)."""
    from dew.nn.copies import WideCopy
    from dew.nn.expert_parameters import _read_wide
    from dew.nn.kept_slices import with_slices
    from dew.quantization import quantize_for_serving

    layer, call = _layer(), _call()
    params = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), _drawn(layer, call))
    _, stored = quantize_for_serving(layer, params, Quantization(weight_only=True), *call)
    bank, beside = stored["params"]["gate_proj"]["kernel"], params["params"]["up_proj"]["kernel"]
    leaves, wide, read = _read_wide((bank, beside), deferred=True, accepts_wide=True)
    held, copied = read(leaves, wide)
    assert isinstance(copied, WideCopy)
    rows = jnp.asarray(np.random.default_rng(21833).standard_normal((1, *bank.shape[1:])), jnp.bfloat16)
    jax.tree.map(np.testing.assert_array_equal, with_slices(held, jnp.asarray([2]), rows),
                 with_slices(bank, jnp.asarray([2]), rows))


@pytest.mark.parametrize("scale", [jnp.bfloat16, jnp.float32], ids=["bfloat16 scales", "fp32 scales"])
def test_a_served_fp8_stacks_layer_read_where_it_lies_is_qwixs_weight_only_product(scale):
    """A served FP8 stack's layer (its codes `[layers, experts, in, out]` under a scale a column) read where
    the stack holds it on Rime's GEMM (`served.served_product`, its program interpreted on the host, the
    layer's matrices from `layer * experts`): Qwix's weight-only product of the layer's matrices, bit for
    bit, each code times its column's scale rounded to bfloat16 as Qwix dequantizes them, the products summed
    in fp32; an int8 stack, whose codes Rime's GEMM reads no element of, is none of its reads."""
    from dew.nn.kernels._gemm import served

    rng = np.random.default_rng(1346)
    layers, experts, depth, width = 3, 4, 128, 64
    codes = jnp.asarray(rng.standard_normal((layers, experts, depth, width)) * 16, jnp.float8_e4m3fn)
    scales = jnp.asarray(rng.uniform(1, 2, (layers, experts, 1, width)) * 2.0**-9, scale)
    rows = jnp.asarray(rng.standard_normal((16, depth)), jnp.bfloat16)
    sizes = jnp.asarray([5, 0, 7, 4], jnp.int32)
    with generation.assumed("sm90"):
        read, coded = (served.served_product(rows, held, scales, jnp.int32(1), sizes, jnp.bfloat16,
                                             interpret_on_cpu=True)
                       for held in (codes, codes.astype(jnp.int8)))
    values = codes[1].astype(jnp.bfloat16) * scales[1].astype(jnp.bfloat16)
    assert read is not None and coded is None
    want = jax.lax.ragged_dot(rows, values, sizes, preferred_element_type=jnp.float32)
    np.testing.assert_array_equal(np.asarray(read), np.asarray(want))


def _decoded(model: nn.Module, variables, tokens, scan: str) -> jax.Array:
    """`model`'s logits prefilling `tokens`' first six and decoding the rest a token a step, its stack run a
    layer at a time (`plain`) or scanned, in fp32."""
    with generation.chosen(layer_scan=scan):
        cache = model.apply(variables, tokens.shape[0], method="init_cache", mutable=["cache"])[1]["cache"]
        logits = []
        for start, stop in ((0, 6), (6, 7), (7, 8)):
            out, held = model.apply({**variables, "cache": cache}, tokens[:, start:stop], decode=True,
                                    mutable=["cache"])
            cache = held["cache"]
            logits.append(jnp.asarray(out[:, -1:], jnp.float32))
    return jnp.concatenate(logits, 1)


def test_a_served_fp8_decode_reads_each_layers_experts_where_their_stack_holds_them():
    """A stack of like mixtures quantized for serving, FP8 weights alone: its scanned decode hands each
    iteration its experts' stacks whole beside the layer (`expert_parameters.Layered`), read there on Rime's
    GEMM where its target takes the read (`served.SERVED_BANK`, an H100's), and decodes what the stack run a
    layer at a time decodes (row 1346's cost: a served decode's scan cut each layer's codes out of their stack
    and Qwix widened them into a bfloat16 bank, every layer, every step)."""
    spec = Quantization(dtype="fp8", weight_only=True, patterns=("layers_[0-9]+/mlp/experts",))
    served, stored, tokens = _served(spec)
    np.testing.assert_array_equal(_decoded(served, stored, tokens, "scanned"),
                                  _decoded(served, stored, tokens, "plain"))
    with generation.assumed("sm90"), generation.routes() as routes:
        jax.eval_shape(lambda variables: _decoded(served, variables, tokens, "scanned"), stored)
    assert {route.kernel for route in routes if route.choice == generation.Choice.GROUPED_MATMUL} == {"rime"}


def test_a_bfloat16_mixture_quantized_for_serving_routes_its_tokens_in_float():
    """A mixture of bfloat16 weights, as a release's are, quantized for serving under a rule over every
    product: its router's logits, whose top-k a rounded product reorders, stay in float, its kernel stored as
    it was beside its experts' banks stored quantized, and the model serves (row 21810: its router's kernel
    was stored quantized, whose read refused it, and no server of the model started)."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.quantization import Annotated, quantize_for_serving

    model = CausalTransformer(vocab_size=64, emb_features=64, num_layers=1, num_heads=4, mlp_features=128,
                              max_seq_len=64, dtype=jnp.bfloat16, mixture=Mixture(experts=EXPERTS, top_k=2))
    tokens = jnp.asarray(np.random.default_rng(21810).integers(0, 64, (2, 8)), jnp.int32)
    drawn = nn.unbox(model.init(jax.random.key(0), tokens))
    variables = {**drawn, "params": jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), drawn["params"])}
    served, stored = quantize_for_serving(model, variables, Quantization(weight_only=True), tokens)
    mixture, drawn_mixture = (tree["params"]["layers_0"]["mlp"] for tree in (stored, variables))
    np.testing.assert_array_equal(mixture["gate"]["kernel"], drawn_mixture["gate"]["kernel"])
    assert isinstance(mixture["experts"]["gate_proj"]["kernel"], Annotated)
    assert np.isfinite(np.asarray(jnp.asarray(served.apply(stored, tokens), jnp.float32))).all()


def test_a_mixture_trained_quantized_launches_no_plain_product_of_its_experts():
    """On an H100 a mixture's experts under a rule over them are Qwix's int8 products, never the template's
    launch of the float ones, and with the experts left out of the patterns the launches of the unquantized
    layer. A grouped launch chosen by name is refused over them, XLA's, the rule's own, run."""
    layer, call = _layer(), _call()
    params = _drawn(layer, call)

    def traced(model):
        with generation.assumed("sm90"):
            graph = jax.make_jaxpr(lambda x: model.apply(params, x, *call[1:]))(call[0])
        return {each.params["name"] for each in equations(graph) if each.primitive.name == "composite"
                and each.params["name"].endswith("gmm")}

    launched = traced(layer)
    assert launched and traced(Quantization().apply(layer)) == set()
    assert traced(Quantization(patterns=("another",)).apply(layer)) == launched
    # A grouped launch chosen by name takes no product a rule forms; XLA's, which it is, runs.
    with generation.chosen(grouped_matmul="xla"):
        assert traced(Quantization().apply(layer)) == set()
    with generation.chosen(grouped_matmul="rime"):
        with pytest.raises(KernelRefused) as refused:
            traced(Quantization().apply(layer))
        assert (refused.value.choice, refused.value.kernel, refused.value.first.code) == (
            generation.Choice.GROUPED_MATMUL.value, "rime", "quantization_rule")
        # The layer's own implementation names XLA's over the run's choice.
        assert traced(Quantization().apply(_layer(implementation="xla"))) == set()


@pytest.mark.parametrize("spec", [Quantization(), Quantization(bwd_qtype="int8")],
                         ids=["int8", "gradients too"])
def test_a_rematerialized_quantized_mixture_learns_as_the_plain_one(spec):
    """A quantized expert layer recomputed in the backward, past the call its rule was asked in, computes and
    learns what the layer that keeps its products does, and not what the unquantized one does."""
    layer, call = _layer(), _call()
    params = _drawn(layer, call)

    @functools.partial(jax.jit, static_argnums=0)
    def learned(model, params, x):
        def loss(params, x):
            return jnp.sum(jnp.square(jnp.asarray(model.apply(params, x, *call[1:]), jnp.float32)))

        return jax.value_and_grad(loss, argnums=(0, 1))(params, x)

    class Recomputed(nn.Module):
        @nn.compact
        def __call__(self, x, weights, ids):
            experts = nn.remat(ExpertMLP)(EXPERTS, WIDTH, WIDTH, dtype=jnp.bfloat16, name="experts")
            return experts(x, weights, ids)

    kept = learned(spec.apply(layer), params, call[0])
    held = {"params": {"experts": params["params"]}}
    value, (grads, moved) = learned(spec.apply(Recomputed()), held, call[0])
    again = value, ({"params": grads["params"]["experts"]}, moved)
    jax.tree.map(lambda one, other: np.testing.assert_array_equal(
        np.asarray(one, np.float32), np.asarray(other, np.float32)), again, kept)
    assert float(kept[0]) != float(learned(layer, params, call[0])[0])


def _learned(model: nn.Module, params, x: jax.Array, rest: tuple,
             cotangent: jax.Array | None = None) -> list[np.ndarray]:
    """`model`'s output of `x` (`rest` the rest of its call) and the gradients of its squares' sum in
    `params` and `x`, or of its product with `cotangent` where given, jitted, each as fp32."""
    def loss(params, x):
        out = jnp.asarray(model.apply(params, x, *rest), jnp.float32)
        return (jnp.sum(jnp.square(out)) if cotangent is None else jnp.vdot(out, cotangent)), out

    (_, out), grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))(params, x)
    return [np.asarray(leaf, np.float32) for leaf in jax.tree.leaves((out, grads))]


@pytest.mark.mesh(devices=4)
def test_quantized_experts_split_over_devices_compute_and_learn_as_on_one():
    """Experts a mesh splits, their rows exchanged, quantize as on one device, forward and backward: no scale
    of an expert's spans the experts beside it, so none depends on which devices hold them."""
    from jax.sharding import PartitionSpec as P

    spec, call = Quantization(bwd_qtype="int8"), _call()
    params = _drawn(_layer(), call)
    params = jax.tree.map(lambda leaf: leaf * jnp.exp2(4.0 * jnp.arange(EXPERTS) - 6)[:, None, None], params)
    mesh = jax.make_mesh((EXPERTS,), ("expert",), devices=jax.devices()[:EXPERTS])

    def learned(dispatch, placed):
        return _learned(spec.apply(_layer(dispatch=dispatch)), placed(params), placed(call[0]), call[1:])

    with jax.set_mesh(mesh):
        split = learned("exchange", lambda tree: jax.device_put(tree, jax.sharding.NamedSharding(
            mesh, P("expert"))))
    for found, expected in zip(split, learned("global", lambda tree: tree), strict=True):
        peak = np.max(np.abs(expected), axis=tuple(range(1, expected.ndim)), keepdims=True)
        scale = np.maximum(peak, 1e-30)
        assert_rows_near(found / scale, expected / scale, "split experts", scaled=2.0**-6)



@pytest.mark.mesh(devices=4)
def test_an_expert_product_over_an_explicit_mesh_computes_and_learns_as_on_one():
    """One grouped projection under a rule, its rows over an Explicit mesh's data axis and its matrices' width
    over the tensor axis, outside any map: placed where it lands, forward and backward as on one device."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    rng = np.random.default_rng(3)
    x = jnp.asarray(rng.standard_normal((sum(SIZES) + 8, 64)), jnp.bfloat16)
    kernel = jnp.asarray(rng.standard_normal((len(SIZES), 64, 32)), jnp.float32)
    model = Quantization(bwd_qtype="int8").apply(_Grouped())
    mesh = jax.make_mesh((2, 2), ("data", "tensor"), devices=jax.devices()[:4],
                         axis_types=(AxisType.Explicit, AxisType.Explicit))

    def learned(kernel, x):
        return _learned(model, {"params": {"kernel": kernel}}, x, ())

    with jax.set_mesh(mesh):
        placed = learned(jax.device_put(kernel, NamedSharding(mesh, P(None, None, "tensor"))),
                         jax.device_put(x, NamedSharding(mesh, P("data"))))
    for found, expected in zip(placed, learned(kernel, x), strict=True):
        scale = np.maximum(np.max(np.abs(expected)), 1e-30)
        assert_rows_near(found / scale, expected / scale, "a projection over an Explicit mesh",
                         scaled=2.0**-6)


@pytest.mark.mesh(devices=4)
def test_quantized_experts_over_an_explicit_mesh_compute_and_learn_as_on_one():
    """Experts an Explicit mesh places, rows over its data axis, the second shard's far larger, and each
    matrix's hidden width over its tensor axis, multiplied in no exchange (`dispatch="global"`): quantized as
    on one device, forward and backward, every statistic over all of its expert's rows on both shards."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    spec, call = Quantization(bwd_qtype="int8"), _call()
    rows = call[0].at[16:].multiply(64)
    params = _drawn(_layer(), call)
    mesh = jax.make_mesh((2, 2), ("data", "tensor"), devices=jax.devices()[:4],
                         axis_types=(AxisType.Explicit, AxisType.Explicit))

    def learned(placed):
        return _learned(spec.apply(_layer(dispatch="global")), *placed(params), call[1:])

    def split(params):
        def matrix(path, leaf):
            down = "down_proj" in jax.tree_util.keystr(path)
            hidden = P(None, "tensor", None) if down else P(None, None, "tensor")
            return jax.device_put(leaf, NamedSharding(mesh, hidden))

        return (jax.tree_util.tree_map_with_path(matrix, params),
                jax.device_put(rows, NamedSharding(mesh, P("data"))))

    with jax.set_mesh(mesh):
        placed = learned(split)
    for found, expected in zip(placed, learned(lambda params: (params, rows)), strict=True):
        peak = np.max(np.abs(expected), axis=tuple(range(1, expected.ndim)), keepdims=True)
        scale = np.maximum(peak, 1e-30)
        assert_rows_near(found / scale, expected / scale, "experts over an Explicit mesh", scaled=2.0**-6)


@pytest.mark.mesh(devices=2)
def test_quantized_experts_under_a_checked_map_splitting_their_rows_learn_as_on_one():
    """Experts a rule trains (`bwd_qtype="int8"`), in no exchange (`dispatch="global"`), their rows split by
    an enclosing checked map over its data axis, one row of the second shard's cotangent far larger in one
    column: quantized as on one device, forward and backward, every statistic of an expert's weight gradient
    (each column's over its rows) over all of its rows on both shards, where each shard's own rounded the
    first shard's column at a scale of its own (row 21633)."""
    # In float32, whose sums every layout takes alike to far within the gap a statistic of other rows makes.
    spec, call = Quantization(bwd_qtype="int8"), _call()
    rows = call[0].astype(jnp.float32)
    cotangent = jnp.ones((32, WIDTH), jnp.float32).at[20, 0].set(64.0)
    params = _drawn(_layer(dtype=jnp.float32), call)
    model = spec.apply(_layer(dispatch="global", dtype=jnp.float32))

    mapped = _row_mapped(model, jax.sharding.PartitionSpec("data"))
    split = _learned(mapped, params, rows, call[1:], cotangent)
    for found, expected in zip(split, _learned(model, params, rows, call[1:], cotangent), strict=True):
        scale = np.maximum(np.max(np.abs(expected)), 1e-30)
        assert_rows_near(found.reshape(len(found), -1) / scale, expected.reshape(len(expected), -1) / scale,
                         "experts under a row map", scaled=2.0**-16)


def _row_mapped(model, spec):
    """`model` under a checked map over two devices' axis `data` splitting its rows, weights and experts drawn
    as `spec` lays them."""
    from jax.sharding import AxisType, PartitionSpec as P

    mesh = jax.make_mesh((2,), ("data",), devices=jax.devices()[:2], axis_types=(AxisType.Auto,))

    def mapped(params, x, *rest):
        return jax.shard_map(model.apply, mesh=mesh, in_specs=(P(), spec, spec, spec), out_specs=spec)(
            params, x, *rest)

    return types.SimpleNamespace(apply=mapped)


@pytest.mark.mesh(devices=2)
def test_tiled_expert_gradients_under_a_map_splitting_their_sequences_take_their_order():
    """A rule tiling each expert's weight gradient over its rows (`bwd_weight_grad_tile_size`), its experts'
    rows two sequences an enclosing checked map splits in halves, each device's rows two runs of the
    positions apart: computes and learns as on one device where the map states the positions' placement
    (`moe.rows_placed`), every tile the run of positions it is there (row 21633); refused where it states
    none, an order no device order tells, one jitted step traced under the statement traced again outside it;
    and the sequences split whole, each device's rows one run, in its devices' order, stated or not."""
    import qwix
    from jax.sharding import PartitionSpec as P

    from dew.mesh import LayoutRefused
    from dew.nn.moe import rows_placed

    # In float32, whose sums every layout takes alike to far within the gap a tile of other rows makes.
    rng = np.random.default_rng(21633)
    x = jnp.asarray(rng.standard_normal((2, 16, WIDTH)) * np.arange(1, 33).reshape(2, 16, 1), jnp.float32)
    rest = (jnp.full((2, 16, 2), 0.5, jnp.float32),
            jnp.asarray(rng.integers(0, EXPERTS, (2, 16, 2)), jnp.int32))
    params = _drawn(_layer(dtype=jnp.float32), (x, *rest))
    rule = qwix.QtRule(weight_qtype=jnp.int8, act_qtype=jnp.int8, bwd_qtype=jnp.int8,
                       bwd_weight_grad_tile_size=8)
    model = qwix.quantize_model(_layer(dispatch="global", dtype=jnp.float32), qwix.QtProvider([rule]))
    expected = _learned(model, params, x, rest)

    def held(found, name):
        for each, wanted in zip(found, expected, strict=True):
            scale = np.maximum(np.max(np.abs(wanted)), 1e-30)
            assert_rows_near(each.reshape(len(each), -1) / scale, wanted.reshape(len(wanted), -1) / scale,
                             name, scaled=2.0**-16)

    halves = P(None, "data")
    with rows_placed(halves):
        held(_learned(_row_mapped(model, halves), params, x, rest), "sequences halved, placed")
    mapped = _row_mapped(model, halves)
    step = jax.jit(jax.grad(lambda params, x: jnp.sum(jnp.square(mapped.apply(params, x, *rest)))))
    with rows_placed(halves):
        step(params, x)
    with pytest.raises(LayoutRefused):
        step(params, x)
    held(_learned(_row_mapped(model, P("data")), params, x, rest), "sequences whole")
    with rows_placed(P("data")):
        held(_learned(_row_mapped(model, P("data")), params, x, rest), "sequences whole, stated")


@pytest.mark.mesh(devices=4)
def test_tiled_expert_gradients_over_split_positions_take_their_order():
    """A rule that tiles each expert's weight gradient over its rows (a QtRule's `bwd_weight_grad_tile_size`)
    over experts whose positions an Explicit mesh splits computes and learns as on one device, every tile the
    run of positions it is there: the batch alone split, each device one run of the positions, in the
    dispatch's map as they stand, and an exchange whose axis splits the positions innermost, which lands an
    expert's rows in their order; a batch and sequence split, each device several runs, and an exchange
    landing rows of runs apart, by their places (`expert_rules.placed_rows`); and positions a sequence axis
    splits beside an expert axis splitting the experts alone, each device of it projecting its own experts'
    rows at their places."""
    import qwix
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.mesh import bound_rules

    # In float32, whose sums every layout takes alike to far within the gap a tile of other rows makes.
    rng = np.random.default_rng(5)
    x = jnp.asarray(rng.standard_normal((4, 8, WIDTH)) * np.arange(1, 33).reshape(4, 8, 1), jnp.float32)
    weights = jnp.full((4, 8, 2), 0.5, jnp.float32)
    drawn = jnp.asarray(rng.integers(0, EXPERTS, (4, 8, 2)), jnp.int32)
    # For an exchange, each position's two experts two apart, in turn: a device sends each expert's devices no
    # more than a round's share (`exchange_share`), so an expert's rows land in one round, whose statistics a
    # skew past it would take round by round (row 21528).
    turn = np.arange(8) % EXPERTS
    turns = jnp.asarray(np.broadcast_to(np.stack([turn, (turn + 2) % EXPERTS], -1), (4, 8, 2)), jnp.int32)
    params = _drawn(_layer(dtype=jnp.float32), (x, weights, drawn))
    rule = qwix.QtRule(weight_qtype=jnp.int8, act_qtype=jnp.int8, bwd_qtype=jnp.int8,
                       bwd_weight_grad_tile_size=8)
    mesh = jax.make_mesh((2, 2), ("data", "sequence"), devices=jax.devices()[:4],
                         axis_types=(AxisType.Explicit, AxisType.Explicit))
    experts = jax.make_mesh((4,), ("expert",), devices=jax.devices()[:4], axis_types=(AxisType.Explicit,))

    def model(dispatch="global"):
        return qwix.quantize_model(_layer(dispatch=dispatch, dtype=jnp.float32), qwix.QtProvider([rule]))

    def learned(model, params, x, weights, ids):
        def loss(params, x):
            out = jnp.asarray(model.apply(params, x, weights, ids), jnp.float32)
            return jnp.sum(jnp.square(out)), out

        (_, out), grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))(params, x)
        return [np.asarray(leaf, np.float32) for leaf in jax.tree.leaves((out, grads))]

    def placed(mesh, spec, ids):
        return [jax.device_put(each, NamedSharding(mesh, spec)) for each in (x, weights, ids)]

    # On one device, outside every mesh, whose logical rules would split the rows as the mesh's do.
    expected = {id(ids): learned(model(), params, x, weights, ids) for ids in (drawn, turns)}

    def held(found, ids, name):
        for each, wanted in zip(found, expected[id(ids)], strict=True):
            scale = np.maximum(np.max(np.abs(wanted)), 1e-30)
            assert_rows_near(each.reshape(len(each), -1) / scale, wanted.reshape(len(wanted), -1) / scale,
                             name, scaled=2.0**-16)

    batch_alone = (("activation_batch", ("data", "sequence")), ("activation_length", None))
    with jax.set_mesh(mesh), bound_rules(batch_alone):
        held(learned(model(), params, *placed(mesh, P(("data", "sequence")), drawn)), drawn, "a batch split")
    with jax.set_mesh(mesh):
        held(learned(model(), params, *placed(mesh, P("data", "sequence"), drawn)), drawn,
             "a batch and sequence split")
    with jax.set_mesh(experts):
        banks = jax.device_put(params, NamedSharding(experts, P("expert")))
        held(learned(model("exchange"), banks, *placed(experts, P("expert"), turns)), turns, "an exchange")
    # Positions a sequence axis splits, several runs a device, its rows every device of an expert axis
    # holds, over experts that axis splits: each projects its own experts' rows at their own places
    # (`own_experts.OwnExperts`).
    owners = jax.make_mesh((2, 2), ("expert", "sequence"), devices=jax.devices()[:4],
                           axis_types=(AxisType.Explicit, AxisType.Explicit))
    sequence_alone = (("activation_batch", None), ("activation_length", "sequence"), ("exp", "expert"))
    with jax.set_mesh(owners), bound_rules(sequence_alone):
        banks = jax.device_put(params, NamedSharding(owners, P("expert")))
        held(learned(model(), banks, *placed(owners, P(None, "sequence"), drawn)), drawn,
             "each device's own experts")
    # The batch over the experts' axis, then the data's: an expert's rows land from the devices of one data
    # index, runs of the positions apart, beside the other data index's.
    across = jax.make_mesh((2, 2), ("data", "expert"), devices=jax.devices()[:4],
                           axis_types=(AxisType.Explicit, AxisType.Explicit))
    experts_first = (("activation_batch", ("expert", "data")), ("activation_length", None), ("exp", "expert"))
    with jax.set_mesh(across), bound_rules(experts_first):
        banks = jax.device_put(params, NamedSharding(across, P("expert")))
        held(learned(model("exchange"), banks, *placed(across, P(("expert", "data")), turns)), turns,
             "an exchange its batch's runs apart")

def _packed(kind: str, seed: int):
    if kind == "nvfp4":
        parts = [nvfp4(seed + at, WIDTH, WIDTH, scale=0.25)[0] for at in range(EXPERTS)]
        return jax.tree.map(lambda *leaves: jnp.stack(leaves), *parts)
    drawn = np.random.default_rng(seed).standard_normal((EXPERTS, WIDTH, WIDTH)).astype(np.float32)
    if kind == "mxfp8":
        return formats.MxFp8Bank.of(drawn)
    return formats.Fp8Bank(jnp.asarray(np.swapaxes(drawn, 1, 2), jnp.float8_e4m3fn),
                           jnp.ones((EXPERTS, WIDTH // 128, WIDTH), jnp.float32))


@pytest.mark.parametrize("kind", ["nvfp4", "mxfp8", "fp8"])
def test_packed_experts_refuse_a_rule_or_a_recipe_over_them(kind):
    """Experts held as a release's codes refuse the run's recipe where it takes the experts, and a rule over
    their layer, in place of serving past either in silence; a recipe or a rule over other layers leaves them
    their product."""
    layer, call = _layer(input_format="fp8_128" if kind == "fp8" else None), _call()
    banks = {QUANTIZATION: {name: {"kernel": _packed(kind, 10 * at)} for at, name in enumerate(
        ("gate_proj", "up_proj", "down_proj"))}}

    def run(model=layer, *roles):
        recipe = LowPrecision(recipe="nvfp4", roles=roles) if roles else None
        with (run_precision(Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=recipe)),
              projection_role("mlp"), generation.assumed("sm90")):
            return jax.eval_shape(lambda x: model.apply(banks, x, *call[1:]), call[0])

    usual = run()
    assert run(layer, "mlp") == run(Quantization(patterns=("another",)).apply(layer)) == usual
    with pytest.raises(RecipeRefused):
        run(layer, "experts")
    with pytest.raises(RuleRefused):
        run(Quantization().apply(layer))


def test_a_rule_and_a_recipe_over_the_same_experts_are_refused():
    """Dense experts a rule quantizes, which the run's low-precision recipe takes too, train in neither."""
    layer, call = _layer(), _call()
    params = _drawn(layer, call)
    recipe = LowPrecision(recipe="nvfp4", roles=("experts",))
    model = Quantization().apply(layer)
    for low_precision, refused in ((None, contextlib.nullcontext()), (recipe, pytest.raises(RecipeRefused))):
        with refused, run_precision(Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=low_precision)):
            jax.eval_shape(lambda x: model.apply(params, x, *call[1:]), call[0])
