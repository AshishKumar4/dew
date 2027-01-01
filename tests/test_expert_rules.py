"""A mixture's experts under a quantization (`dew.nn.expert_rules`, row 21492): dense ones train in the rule
over them, each expert as a Dense of its own rows and matrix, and a release's packed ones refuse a rule or a
recipe, which their codes would pass by."""

import functools
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from reference_error import assert_rows_near

from dew.nn.dense import Dense
from dew.nn.kernels import generation
from dew.nn.moe import ExpertMLP, expert_projection
from dew.quantization import Quantization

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


@pytest.mark.parametrize("spec", [Quantization(patterns=("layers_[0-9]+/mlp/experts",)),
                                  Quantization(weight_only=True, patterns=("layers_[0-9]+/mlp/experts",))],
                         ids=["int8", "weights alone"])
def test_a_scanned_run_of_layers_serves_the_rule_that_names_each_of_its_layers(spec):
    """A stack of like mixtures quantized for serving under a rule naming its layers by index: its scanned run
    of them (`layers_0_1`) reads the rule of the layers it holds, as the model stores them, its rows'
    rounding too, and serves what the stack run a layer at a time serves (row 21804: the run's own path
    matched no rule, and a float product read the banks stored quantized)."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.quantization import Annotated, quantize_for_serving

    model = CausalTransformer(vocab_size=64, emb_features=64, num_layers=2, num_heads=4, mlp_features=128,
                              max_seq_len=64, dtype=jnp.bfloat16, tie_embeddings=False,
                              mixture=Mixture(experts=EXPERTS, top_k=2))
    tokens = jnp.asarray(np.random.default_rng(21804).integers(0, 64, (2, 8)), jnp.int32)
    variables = nn.unbox(model.init(jax.random.key(0), tokens))
    served, stored = quantize_for_serving(model, variables, spec, tokens)
    assert all(isinstance(stored["params"][f"layers_{layer}"]["mlp"]["experts"][name]["kernel"], Annotated)
               for layer in range(2) for name in ("gate_proj", "up_proj", "down_proj"))
    logits = {}
    for scan in ("plain", "scanned"):
        with generation.chosen(layer_scan=scan):
            logits[scan] = np.asarray(jnp.asarray(served.apply(stored, tokens), jnp.float32))
    np.testing.assert_array_equal(logits["scanned"], logits["plain"])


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
