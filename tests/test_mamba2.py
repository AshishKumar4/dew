"""Mamba-2 against transformers' recorded (tools/mamba2_reference.py, `write_seeded`): its scan
(`mamba2_chunk_scan`, `mamba2_selective_state_update`), one `Mamba2Mixer` layer and a seeded
`Mamba2ForCausalLM` (modeling_mamba2.py) on seeded draws at each site (`ssd_support`'s), in fp32 (bf16 for
the layer too) with their float64 truth. Each of Dew's forms (chunked or recurrent, a cut sequence, chunk
sizes, decoding, padding, packing, forward mode, the model's padded rows and decode) is held to the site's
recording (check 1, `assert_recorded_as_exact`), and a computation that leaves out what a site checks moves
past its rounding (`assert_recorded_moves`). Nothing here imports torch.
"""



import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from forks_support import LAYOUTS, assert_forks_as_own_rows
from model_support import attending, decode_through
from reference_error import (
    assert_as_exact,
    assert_fp32_reduction_bound,
    assert_moves,
    declared_seeds,
    indexed_recording,
    recorded_weighing,
    recording,
    widened,
    with_gradients,
)
from sequence_split_support import SPLIT_ROWS, assert_split_as_whole
from ssd_support import (
    CUTS,
    FIXTURES,
    LAYER_GEOMETRY,
    LAYER_SHAPES,
    PAUSED,
    PREFILL,
    SCAN_STARTS,
    mamba2_layer,
    mamba2_layer_draw,
    mamba2_layer_params,
    mamba2_model,
    mamba2_model_draw,
    mamba2_model_hidden,
    mamba2_model_variables,
    mamba2_site,
    padded_layout,
)

from dew.batch import coordinates
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.inputs import AttentionMetadata, MixerCall, ModelInputs
from dew.nn.mixers.mamba2 import chunk_ssd, recurrent_ssd
from dew.objectives.lm import LMObjective
from dew.training import MeshSpec

SEEDED = FIXTURES / "ssd_seeded.npz"


@pytest.fixture(scope="module")
def reference():
    return dict(np.load(FIXTURES / "ssd.npz"))


@pytest.fixture(scope="module")
def seeded_reference():
    return recording(SEEDED)


def _recorded(reference, site):
    """The site's declared seeds, and its draw, recorded transformers arm and truth (`indexed_recording`):
    the truth Dew's float64 twin, which the recorder held to transformers' float64 at every seed."""
    seeds = declared_seeds(SEEDED)[site]
    inputs_of, twin = mamba2_site(site)
    return seeds, *indexed_recording(reference, site, seeds, inputs_of=inputs_of,
                                     truth_fn=jax.jit(lambda inputs: twin(site, inputs)))


def assert_recorded_as_exact(reference, site, run=None, label: str | None = None, weighed: bool = False):
    """Dew's `run(inputs)` (the site's own computation by default, Dew's float64 twin's in the inputs' dtype:
    `ssd_support.mamba2_site`) on par with transformers' recorded at the site (check 1); `weighed` where it
    stays undecided, at the recording's declared `<site>.conditioning` seeds, its rounding scale the one
    recorded beside transformers' outputs (`<site>.scale.*`, its own computation's)."""
    seeds, draw, recorded, truth = _recorded(reference, site)
    _, twin = mamba2_site(site)
    run = (lambda inputs: twin(site, inputs)) if run is None else run
    assert_as_exact(jax.jit(lambda index, inputs: run(inputs)), recorded, draw,
                    label or f"transformers {site}", seeds=seeds, truth_fn=truth,
                    **(recorded_weighing(reference, site) if weighed else {}))


def assert_recorded_moves(reference, site, changed, label: str):
    """`changed(inputs)`, the site's computation leaving out what it checks, moved past transformers'
    recorded rounding at the site (`assert_moves`), so the site tells the computation it checks from it."""
    seeds, draw, recorded, truth = _recorded(reference, site)
    assert_moves(recorded, jax.jit(lambda index, inputs: changed(inputs)), draw, label, seeds=seeds,
                 truth_fn=truth)


@attending("reference")
def test_the_chunked_scan_matches_the_reference(seeded_reference):
    assert_recorded_as_exact(seeded_reference, "scan")


@attending("reference")
def test_a_carried_state_matches_the_reference(seeded_reference):
    assert_recorded_as_exact(seeded_reference, "carried")


@attending("reference")
def test_one_recurrent_step_matches_selective_state_update(seeded_reference):
    assert_recorded_as_exact(seeded_reference, "step")


def scan_operands(arrays):
    """A scan draw's operands as the module hands them to the scan: the step through softplus with its
    bias."""
    names = ("x", "dt", "A", "B", "C", "D", "dt_bias")
    x, dt, A, B, C, D, bias = (jnp.asarray(arrays[name]) for name in names)
    return x, jax.nn.softplus(dt + bias), A, B, C, D


@attending("reference")
def test_the_recurrent_form_matches_the_reference(seeded_reference):
    """The scan token by token from a carried state, against transformers' chunk scan from it ('carried')."""
    def recurrent(arrays):
        output, final = recurrent_ssd(*scan_operands(arrays), jnp.asarray(arrays["h0"]))
        return {"output": output, "final": final}

    assert_recorded_as_exact(seeded_reference, "carried", recurrent, "the recurrent form")


@attending("reference")
def test_a_sequence_split_in_two_carries_its_state_across_the_cut(seeded_reference):
    """Chunk boundaries that do not line up with the cut: 70 tokens as 30 then 40 at a chunk of 32, the second
    half from the first's final state, against transformers' scan of the whole sequence ('scan')."""
    def cut(arrays):
        x, step, A, B, C, D = scan_operands(arrays)
        head, carried = chunk_ssd(x[:, :30], step[:, :30], A, B[:, :30], C[:, :30], D, None, 32)
        tail, final = chunk_ssd(x[:, 30:], step[:, 30:], A, B[:, 30:], C[:, 30:], D, carried, 32)
        return {"output": jnp.concatenate([head, tail], axis=1), "final": final}

    assert_recorded_as_exact(seeded_reference, "scan", cut, "the cut sequence")


@attending("reference")
@pytest.mark.parametrize("size", [7, 256])
def test_the_chunk_size_does_not_change_the_scan(seeded_reference, size):
    """The scan at chunks of 7 and of 256 tokens against transformers' scan at its own 32 ('scan')."""
    def chunked(arrays):
        output, final = chunk_ssd(*scan_operands(arrays), None, size)
        return {"output": output, "final": final}

    assert_recorded_as_exact(seeded_reference, "scan", chunked, f"a chunk of {size}")


def fixture_layer_params(reference) -> dict:
    """The ssd.npz layer's weights (`layer.`-prefixed torch names) under Dew's names."""
    return mamba2_layer_params({name.removeprefix("layer."): value for name, value in reference.items()})


@attending("reference")
def test_the_layer_matches_mamba2_mixer(seeded_reference):
    """The whole mixer on transformers' weights, fresh at each seed: the projection, the conv with its bias,
    the step, the scan with two heads per group, the D skip, the gated norm and the output projection, its
    weights loaded under Dew's names (check 1 against the recorded mixer)."""
    variables = mamba2_layer_params(mamba2_layer_draw(0))
    width = LAYER_SHAPES["hidden"][-1]
    template = nn.unbox(jax.eval_shape(mamba2_layer().init, jax.random.key(0), jnp.zeros((1, 4, width))))
    assert jax.tree.map(jnp.shape, variables) == jax.tree.map(jnp.shape, template)
    assert_recorded_as_exact(seeded_reference, "layer")


ON_A_TPU = pytest.mark.tpu(reason="the layer as a TPU runs it, its scan the Pallas kernel (row 678)")


@attending("reference")
@pytest.mark.parametrize("site", [pytest.param("layer", marks=ON_A_TPU, id="layer-tpu"),
                                  pytest.param("layer_bf16", marks=ON_A_TPU, id="layer_bf16-tpu")])
def test_the_layer_on_a_tpu_matches_mamba2_mixer(seeded_reference, site):
    """The mixer's forward on a TPU, its scan the route's (`recurrence_chunk.SCAN`: the Pallas kernel,
    `ssd._chunk_scan`), against transformers' recorded mixer, the truth the float64 twin on the host (check
    1): the step a TPU runs, not its lowering's printed calls (row 678)."""
    assert_recorded_as_exact(seeded_reference, site)


@ON_A_TPU
def test_the_layers_gradient_on_a_tpu_is_as_exact_as_its_portable_math():
    """The mixer's output and the gradients of its every weight and its hidden states on a TPU, its scan the
    route's Pallas kernel, against the same mixer with its scan the portable math (`generation.chosen`) on the
    TPU, the truth the float64 mixer on the host (check 1): the backward a TPU runs (row 678)."""
    from dew.nn.kernels import generation

    def draw(seed):
        arrays = mamba2_layer_draw(seed)
        cotangent = np.random.default_rng(np.random.SeedSequence([seed, 3])).standard_normal(
            LAYER_SHAPES["hidden"]).astype(np.float32)
        return mamba2_layer_params(arrays), jnp.asarray(arrays["hidden"]), jnp.asarray(cotangent)

    def run(variables, hidden):
        return mamba2_layer(hidden.dtype).apply(variables, hidden)

    def portable(variables, hidden):
        with generation.chosen(ssd="xla"):
            return run(variables, hidden)

    assert_as_exact(jax.jit(with_gradients(run)), jax.jit(with_gradients(portable)), draw,
                    "the Mamba-2 mixer's gradient on a TPU", seeds=64,
                    truth_fn=jax.jit(with_gradients(portable)))


def _read_totals(function, *args) -> list[bool]:
    """Whether the program of `function(*args)` reads each output launch's emitted totals (its second output):
    an equation reads it, followed out of each call that returns it (`programs.bodies` whose results are the
    call's), so a wrapper returning it unread counts as no read."""
    from jax.extend import core
    from kernel_outputs import LAUNCHES

    from dew.nn import programs

    read: list[bool] = []

    def unread(jaxpr) -> set[int]:
        # The positions of `jaxpr`'s results that carry totals no equation of it reads.
        carried = set()
        for equation in jaxpr.eqns:
            named = str(equation.params.get("name_and_src_info", equation.params.get("name", "")))
            if equation.primitive in LAUNCHES and "output" in named and len(equation.outvars) == 2:
                carried.add(equation.outvars[1])
            for body in programs.bodies(equation):
                inner = body.jaxpr if isinstance(body, core.ClosedJaxpr) else body
                if len(inner.outvars) == len(equation.outvars):
                    carried |= {equation.outvars[index] for index in unread(inner)}
        reads = {v for e in jaxpr.eqns for v in e.invars if isinstance(v, core.Var)}
        read.extend(True for v in carried if v in reads)
        return {index for index, v in enumerate(jaxpr.outvars) if v in carried and v not in reads}

    read.extend(False for _ in unread(jax.make_jaxpr(function)(*args).jaxpr))
    return read


@pytest.mark.parametrize(("order", "forms"), [("gate_first", "fast"), ("norm_first", "fast"),
                                             ("gate_first", "accurate")])
def test_a_grouped_norms_statistics_come_from_its_scans_output_launch(order, forms):
    """A bf16 Mamba-2 mixer whose gated norm spans groups of two heads (Nemotron-H's `norm_groups`), in each
    order of gate and norm, its scan on the recurrence template, interpreted, over 300 tokens (a chunk's four
    blocks of rows each holding tokens, the last chunk ragged) and heads 256 wide (four value blocks of 64),
    no derivative taken: its output launch emits each head's sums of squares of its rows (`Normed.emits`: a
    second output, fp32 `[heads, rows]`), the gate-after norm's each the sum of its row's squared stored
    values, which the mixer's program reads to finish its norm, the mixer's output on par (check 1) with the
    same mixer's norm after the portable math's scan, the float64 mixer the truth (row 15329: the layer ran
    its norm after the scan, the launch emitting nothing). Under the accurate forms its skip is added after
    the launch, so the norm follows it there, the launch emitting nothing, on par alike (train 1631's
    review of 0734d870478: the epilogue asked before the skip failed the template's planning)."""
    from kernel_outputs import launched_outputs

    from dew.nn.kernels import generation
    from dew.nn.mixers.mamba2 import Mamba2
    from dew.nn.precision import Numerics

    tokens, heads, width = 300, 4, 256

    def layer(dtype):
        return Mamba2(emb_features=32, num_heads=heads, head_dim=width, state_size=64, n_groups=2,
                      conv_kernel=4, norm_groups=2, norm_order=order, dtype=dtype)

    def draw(seed):
        hidden = np.random.default_rng(np.random.SeedSequence([seed, 15329])).standard_normal((1, tokens, 32))
        hidden = jnp.asarray(hidden, jnp.float32)
        return layer(jnp.float32).init(jax.random.key(seed), hidden), hidden

    def on(kernel, compute):
        def run(variables, hidden):
            with generation.chosen(ssd=kernel), generation.run_precision(Numerics(forms=forms)):
                return layer(compute).apply(variables, hidden.astype(compute)).astype(hidden.dtype)
        return run

    assert_as_exact(jax.jit(on("mosaic_gpu", jnp.bfloat16)), jax.jit(on("xla", jnp.bfloat16)), draw,
                    f"a grouped norm ({order}) finished from its scan's output launch", seeds=16,
                    truth_fn=jax.jit(on("xla", jnp.float64)))
    fused = on("mosaic_gpu", jnp.bfloat16)
    if forms == "accurate":
        assert _read_totals(fused, *draw(0)) == []
        return
    assert _read_totals(fused, *draw(0)) == [True]
    ((stored, totals),) = [outputs for name, outputs in launched_outputs(fused, *draw(0))
                           if "output" in name and len(outputs) == 2]
    # Its rows as the launch lays them, two chunks of 256 (four blocks of a Hopper role's 64 rows each),
    # padding among them: the tokens' positive, the padding's none.
    assert totals.shape == (heads, 512) and totals.dtype == np.float32 and np.all(totals >= 0), totals
    assert np.all((totals > 0).sum(axis=1) == tokens), (totals > 0).sum(axis=1)
    if order == "norm_first":
        # Each head's rows' fp32 sum of its stored values' squares (each exact in fp32), the gate read after
        # the norm: within an fp32 reduction's bound of their float64 sum.
        squares = np.square(stored.astype(np.float64)).reshape(stored.shape[0], heads, -1).sum(axis=-1).T
        assert_fp32_reduction_bound(totals, squares, squares, terms=width)


def test_a_grouped_norm_after_the_skip_reads_the_scans_output_as_the_portable_math_rounds_it():
    """Mamba-2's chunked scan (`_chunked`) with a two-head grouped norm, gate after and weight rounded, under
    the accurate forms: its keys and queries zero, so the output is its skip `D x` alone, exact in either
    route; the template, its skip added after its launch, the norm after it, bit for bit the portable math's
    (train 1631's re-review of 8131f5bb427: the norm read the fp32 landing, 0.734375 where the layer's
    rounding gives 0.73046875)."""
    from dew.nn import norms
    from dew.nn.kernels import generation
    from dew.nn.mixers.mamba2 import _chunked
    from dew.nn.precision import Numerics

    tokens, heads, width, state = 64, 2, 64, 64
    x = jnp.ones((1, tokens, heads, width), jnp.bfloat16)
    keys = jnp.zeros((1, tokens, 1, state), jnp.bfloat16)
    dt, A, D = jnp.full((1, tokens, heads), 0.5), -jnp.ones(heads), jnp.ones(heads)
    norm = norms.OutputNorm(0.0, 'silu', read_in='bfloat16', gate_first=False, rounded=True, heads=heads)
    gate, weight = jnp.ones((1, tokens, heads, width), jnp.bfloat16), jnp.full((heads, width), 1.003)

    def scanned(kernel):
        with generation.chosen(ssd=kernel), generation.run_precision(Numerics(forms="accurate")):
            out, _ = _chunked(x, dt, A, keys, keys, D, dtype=jnp.bfloat16, normed=norm, gate=gate,
                              weight=weight)
        return np.asarray(out.astype(jnp.float32))

    np.testing.assert_array_equal(scanned("mosaic_gpu"), scanned("xla"))


def test_a_grouped_norms_layer_trains_on_the_template_under_the_accurate_forms():
    """A bf16 Mamba-2 mixer of two-head norm groups, its scan forced onto the recurrence template,
    interpreted, under the accurate forms: its gradient taken, the template's narrow output read by its norm,
    finite (train 1631's review of 0734d870478: a grouped norm widened the scan the norm differentiates,
    which the template's accurate backward refuses, its forward asking the epilogue before its skip)."""
    from dew.nn.kernels import generation
    from dew.nn.mixers.mamba2 import Mamba2
    from dew.nn.precision import Numerics

    layer = Mamba2(emb_features=32, num_heads=4, head_dim=64, state_size=64, n_groups=2, conv_kernel=4,
                   norm_groups=2, dtype=jnp.bfloat16)
    hidden = jnp.asarray(np.random.default_rng(1631).standard_normal((1, 64, 32)), jnp.bfloat16)
    variables = layer.init(jax.random.key(0), hidden)

    def loss(variables):
        with generation.chosen(ssd="mosaic_gpu"), generation.run_precision(Numerics(forms="accurate")):
            return jnp.sum(layer.apply(variables, hidden).astype(jnp.float32))

    gradient = jax.jit(jax.grad(loss))(variables)
    assert all(np.all(np.isfinite(leaf)) for leaf in jax.tree.leaves(gradient))


def test_a_masked_rows_readout_reaches_no_grouped_norms_weight_gradient():
    """An fp32 Mamba-2 mixer of two heads under one norm group, its one token masked out (`valid`), its
    decays' logs 100 (each head's decay -inf, the masked token's step zero, its readout NaN, -inf * 0): its
    norm's weight's gradient zero, the readout masked before the norm reads it (train 1631's review of
    0734d870478: the grouped norm read it unmasked, 0 * NaN in the weight's gradient)."""
    from dew.nn.mixers.mamba2 import Mamba2

    layer = Mamba2(emb_features=8, num_heads=2, head_dim=4, state_size=4, n_groups=1, conv_kernel=4,
                   norm_groups=1, dtype=jnp.float32)
    hidden = jnp.ones((1, 1, 8), jnp.float32)
    params = layer.init(jax.random.key(0), hidden)["params"]
    params = {**params, "A_log": jnp.full_like(params["A_log"], 100.0)}
    call = MixerCall(AttentionMetadata(coordinates=coordinates(valid=jnp.asarray([[False]]))))

    def loss(weight):
        return jnp.sum(layer.apply({"params": {**params, "norm": {"weight": weight}}}, hidden, call))

    gradient = jax.grad(loss)(params["norm"]["weight"])
    assert np.all(np.isfinite(gradient)) and not np.any(gradient), gradient


def _grouped_layer(dtype):
    """A Mamba-2 mixer of four 64-wide heads in two norm groups, two heads each (`Mamba2._in_scan`)."""
    from dew.nn.mixers.mamba2 import Mamba2

    return Mamba2(emb_features=32, num_heads=4, head_dim=64, state_size=16, n_groups=2, conv_kernel=4,
                  norm_groups=2, dtype=dtype)


@pytest.mark.mesh
def test_a_grouped_norms_layer_trains_with_its_rows_split_over_an_explicit_axis():
    """The mixer of two-head norm groups, its rows split over an Explicit data axis of two: its output and
    the gradients of its weights and hidden states on par (check 1) with the same mixer on one device, the
    float64 mixer the truth (train 1631's re-review of 7873a5d2e3e: the group's reshape split the heads and
    joined their values at once, which an Explicit mesh refuses where it splits the rows)."""
    mesh = jax.make_mesh((2,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,),
                         devices=jax.devices()[:2])
    rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))

    def draw(seed):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1631]))
        hidden, cotangent = (jnp.asarray(rng.standard_normal((2, 32, 32)), jnp.float32) for _ in range(2))
        return _grouped_layer(jnp.float32).init(jax.random.key(seed), hidden), hidden, cotangent

    def run(dtype):
        return with_gradients(lambda variables, hidden: _grouped_layer(dtype).apply(
            variables, hidden.astype(dtype)).astype(hidden.dtype))

    split = jax.jit(run(jnp.float32))

    def on_mesh(variables, hidden, cotangent):
        with jax.set_mesh(mesh):
            return jax.device_get(split(variables, jax.device_put(hidden, rows),
                                        jax.device_put(cotangent, rows)))

    assert_as_exact(on_mesh, jax.jit(run(jnp.float32)), draw,
                    "a grouped norm's mixer, its rows split over an Explicit axis", seeds=16,
                    truth_fn=jax.jit(run(jnp.float64)))


@pytest.mark.mesh
@pytest.mark.parametrize("split", ["rows", "heads", "gate"])
def test_a_grouped_norm_of_values_an_explicit_axis_splits_is_on_par_with_the_unsplit_norm(split):
    """The grouped norm (`norms.output_normed` over three groups of two heads) of fp32 values and their gate
    an Explicit axis of two splits: by their rows, by their heads (three a device, the split cutting a group)
    or by the gate's heads alone (the values whole, the gated rows split as the gate is): its output and the
    gradients of the values, the gate and the weight on par (check 1) with the norm unsplit, the float64 norm
    the truth, the output placed as the gated rows are (train 1631's re-review of 7873a5d2e3e and its confirm
    of c9b347db13a: a group's reshape refused each split, the last where the values were whole)."""
    from dew.nn import norms

    spec = jax.sharding.PartitionSpec
    heads = spec(None, None, "x")
    values, gate = {"rows": (spec("x"), spec("x")), "heads": (heads, heads), "gate": (spec(), heads)}[split]
    mesh = jax.make_mesh((2,), ("x",), axis_types=(jax.sharding.AxisType.Explicit,),
                         devices=jax.devices()[:2])
    norm = norms.OutputNorm(1e-5, 'silu', gate_first=True, heads=2)

    def draw(seed):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 15329]))
        out, z, cotangent = (jnp.asarray(rng.standard_normal((2, 8, 6, 64)), jnp.float32) for _ in range(3))
        return out, z, jnp.asarray(rng.uniform(0.5, 2.0, (6, 64)), jnp.float32), cotangent

    def normed(dtype):
        return with_gradients(lambda out, z, weight: norms.output_normed(norm, out, z, weight, dtype, dtype))

    split_fn = jax.jit(normed(jnp.float32))

    def placed(out, z, weight, cotangent):
        def put(array, where):
            return jax.device_put(array, jax.sharding.NamedSharding(mesh, where))
        return put(out, values), put(z, gate), weight, put(cotangent, gate)

    def on_mesh(*inputs):
        with jax.set_mesh(mesh):
            return jax.device_get(split_fn(*placed(*inputs)))

    with jax.set_mesh(mesh):
        inputs = placed(*draw(0))
        found = split_fn(*inputs)[0]
        assert jax.typeof(found).sharding.spec == jax.typeof(inputs[1]).sharding.spec, jax.typeof(found)
    assert_as_exact(on_mesh, jax.jit(normed(jnp.float32)), draw,
                    f"a grouped norm of values split by their {split}", seeds=8,
                    truth_fn=jax.jit(normed(jnp.float64)))


def test_a_grouped_norms_weight_is_made_where_an_apply_makes_parameters():
    """The mixer of two-head norm groups applied with every parameter but its norm's weight, making
    parameters (`mutable`, a parameter key): the weight made as an initialization makes it, ones over its
    heads' values (train 1631's re-review of 7873a5d2e3e: the scan's norm looked the weight up unmade)."""
    layer = _grouped_layer(jnp.float32)
    hidden = jnp.asarray(np.random.default_rng(3).standard_normal((1, 32, 32)), jnp.float32)
    params = {name: leaf for name, leaf in layer.init(jax.random.key(0), hidden)["params"].items()
              if name != "norm"}
    _, made = layer.apply({"params": params}, hidden, rngs={"params": jax.random.key(1)}, mutable=["params"])
    np.testing.assert_array_equal(made["params"]["norm"]["weight"], np.ones(4 * 64, np.float32))


@attending("reference")
def test_the_layer_in_bfloat16_matches_the_reference_in_bfloat16(seeded_reference):
    """Compute in bfloat16 with fp32 parameters, against the reference run in bfloat16 end to end; the scan
    itself is fp32 in both (check 1 against the recorded mixer)."""
    assert_recorded_as_exact(seeded_reference, "layer_bf16")


@attending("reference")
@pytest.mark.check1_shards(seeds=64, per_task=32)
def test_the_layer_decodes_as_it_prefills(seeded_reference):
    """A prefill against the cache and single-token steps after it, against transformers' mixer at each step's
    width ('decoded'): the conv tail and the SSM state both cross the step boundary. Its 64 recorded seeds,
    a decode's prefill and steps compiled at each seed's widths, took 115 s of 143 cold on armada's CI CPU:
    CI draws them in map tasks of 32 (ledger 3821)."""
    module = mamba2_layer()
    variables = mamba2_layer_params(mamba2_layer_draw(0))
    hidden = jnp.asarray(mamba2_layer_draw(0)["hidden"])
    _, cache, _ = decode_through(module, variables, hidden, prefill=PREFILL)
    assert all(not jnp.any(leaf) for leaf in jax.tree.leaves(cache))

    def decoded(arrays):
        return {"output": decode_through(module, mamba2_layer_params(arrays), jnp.asarray(arrays["hidden"]),
                                         prefill=PREFILL)[0]}

    assert_recorded_as_exact(seeded_reference, "decoded", decoded, "decoded")


@attending("reference")
def test_the_layer_takes_forward_mode(seeded_reference):
    """`jax.jvp` through the layer, as MeanFlow and consistency training trace a model: its tangent along a
    drawn direction against transformers' (`torch.func.jvp`, 'tangent'). The D skip's custom VJP refused
    forward mode on every target (row 1933), so a hybrid with Mamba-2 layers trained on neither. Its SSD
    scan's output cancels on some tokens, so every arm's rounding is amplified unevenly and the unweighted
    pool stays heavy-tailed at any count: undecided there, the site is judged weighed, its scale
    transformers' own computation's, recorded beside its outputs (row 5287)."""
    assert_recorded_as_exact(seeded_reference, "tangent", label="the layer's tangent", weighed=True)


@attending("reference")
def test_padded_rows_preserve_the_state_and_the_history(seeded_reference):
    """A row paused on padding neither writes its state nor advances its conv history, and its padded slots
    emit zero: each row's stream, the second's with the holes closed, against transformers' mixer on the
    closed rows ('padded')."""
    module = mamba2_layer()
    paused = jnp.asarray(PAUSED)

    def padded(arrays):
        call = MixerCall(AttentionMetadata(coordinates=coordinates(valid=paused)))
        out = module.apply(mamba2_layer_params(arrays), jnp.asarray(arrays["hidden"])[:, :12], call)
        return {"first": out[0], "second": out[1][PAUSED[1]]}

    arrays = mamba2_layer_draw(0)
    call = MixerCall(AttentionMetadata(coordinates=coordinates(valid=paused)))
    out = module.apply(mamba2_layer_params(arrays), jnp.asarray(arrays["hidden"])[:, :12], call)
    assert not jnp.any(out[1][~PAUSED[1]])
    assert_recorded_as_exact(seeded_reference, "padded", padded, "the padded rows")


SPLIT_SEEDS = {"all_valid": 64, "right_padded": 128, "left_padded": 128, "gaps": 128, "packed": 256,
               "empty_shard": 256, "empty_shard_packed": 64}
"""Each row's declared draws, sized by `seeds_for` on armada paired with the unsplit layer: the two arms
share every upstream rounding (the same weights and hidden states), and the gradients of `A_log`, `D`
and the conv's parameters, sums of the whole draw into a few values, are heavy-tailed across draws, so
that the unsplit layer against itself resolves none of them within 512 draws."""


@pytest.mark.mesh
@pytest.mark.parametrize("row", sorted(SPLIT_ROWS))
def test_a_layer_split_over_the_sequence_runs_padded_and_packed_rows_as_whole_ones(reference, row):
    """Under a sequence axis of 4, the layer runs rows with padding as `held_scan` runs them on one
    device (`assert_split_as_whole`). A pool of processes always carries validity, so this is every
    multi-host run."""
    assert_split_as_whole(mamba2_layer(), fixture_layer_params(reference), row, SPLIT_SEEDS[row],
                          f"mamba2 split over the sequence, {row}", width=LAYER_GEOMETRY["hidden_size"])


@pytest.mark.mesh
@pytest.mark.parametrize("masked", [False, True], ids=["whole rows", "valid rows"])
def test_a_layer_split_over_the_sequence_names_its_scan_for_remat(reference, masked):
    """Under a sequence axis of 4, the layer's scan output carries both names a remat policy keeps it by,
    a mixer's 'context' and a recurrence's 'scan', with or without the rows' validity, as on one device
    (`Mamba2.residuals`): a checkpoint saving either name alone holds more residuals for its backward
    (the pullback's arrays, traced) than one saving nothing."""
    from dew.nn.backbones.decoder_block import RematPolicy

    module = mamba2_layer()
    variables = fixture_layer_params(reference)
    fields = {"valid": jnp.ones((2, 32), bool)} if masked else {}
    call = MixerCall(AttentionMetadata(coordinates=coordinates((2, 32), **fields)))
    drawn = np.random.default_rng(0).standard_normal((2, 32, LAYER_GEOMETRY["hidden_size"]))
    hidden = jnp.asarray(drawn, jnp.float32)
    mesh = MeshSpec(sequence=4).build(jax.devices()[:4])

    def loss(params):
        return jnp.sum(module.apply(params, hidden, call) ** 2)

    def kept(names) -> int:
        """The residual arrays the pullback holds under a policy saving `names`, traced, not run."""
        checkpointed = jax.checkpoint(loss, policy=RematPolicy(save=names).checkpoint_policy())
        with jax.set_mesh(mesh):
            pull = jax.eval_shape(lambda params: jax.vjp(checkpointed, params)[1], variables)
        return len(jax.tree.leaves(pull))

    nothing = kept(())
    assert [name for name in ("context", "scan") if kept((name,)) <= nothing] == []


@attending("reference")
def test_packed_documents_run_as_if_each_ran_alone(seeded_reference):
    """A row of packed documents computes, for each document, what that document computes alone: neither the
    SSM state nor the conv's taps cross a segment change, against transformers' mixer on each document alone
    ('packed'). The same row without segment ids carries the state and the conv across the cuts, far outside
    the rule."""
    module = mamba2_layer()
    segments = jnp.asarray(np.repeat(np.arange(1, 4), np.diff(CUTS))[None], jnp.int32)
    call = MixerCall(AttentionMetadata(coordinates=coordinates(segments=segments)))

    def packed(arrays):
        return {"output": module.apply(mamba2_layer_params(arrays), jnp.asarray(arrays["hidden"])[:1], call)}

    assert_recorded_as_exact(seeded_reference, "packed", packed, "the packed row")
    assert_recorded_moves(seeded_reference, "packed", lambda arrays: {"output": module.apply(
        mamba2_layer_params(arrays), jnp.asarray(arrays["hidden"])[:1])}, "the row without segment ids")


@attending("reference")
@pytest.mark.parametrize("form", ["chunked", "recurrent"])
def test_the_chunked_and_recurrent_forms_reset_alike(seeded_reference, form):
    """Document starts drop the state in both forms, including a start on the first token of a chunk and one
    inside it, against transformers' scan on each document alone ('starts'); the scan without the starts far
    outside the rule."""
    starts = jnp.asarray(SCAN_STARTS)

    def reset(arrays):
        operands = (*scan_operands(arrays), jnp.asarray(arrays["h0"]))
        output, final = (recurrent_ssd(*operands, starts=starts) if form == "recurrent"
                         else chunk_ssd(*operands, 32, starts=starts))
        return {"output": output, "final": final}

    assert_recorded_as_exact(seeded_reference, "starts", reset, f"{form} with starts")

    def unreset(arrays):
        output, final = chunk_ssd(*scan_operands(arrays), jnp.asarray(arrays["h0"]), 32)
        return {"output": output, "final": final}

    assert_recorded_moves(seeded_reference, "starts", unreset, "the scan without starts")


@attending("reference")
def test_padded_packed_rows_reset_at_each_document(seeded_reference):
    """Padding slots and packed documents together: every real token of the padded row computes what its
    document computes alone, the second document starting fresh after the gap, through the model's
    `hidden_and_mtp_inputs` and through `LMObjective.token_scores` with both token fields, against
    transformers' model on each document alone ('model_padded', 'model_scored'). The padded row without its
    segment ids, as the layer computed before it passed segments to its stateful path, sits far outside the
    rule."""
    model = mamba2_model().model
    valid, segments = padded_layout(16)

    def padded(arrays):
        tokens = jnp.asarray(arrays["ids"])[:1, :16]
        hidden = mamba2_model_hidden(model, mamba2_model_variables(arrays), tokens, attention_mask=valid,
                                     segment_ids=segments)
        return {"hidden": hidden[0][valid[0]]}

    assert_recorded_as_exact(seeded_reference, "model_padded", padded, "the padded packed row")

    def unsegmented(arrays):
        tokens = jnp.asarray(arrays["ids"])[:1, :16]
        hidden = mamba2_model_hidden(model, mamba2_model_variables(arrays), tokens, attention_mask=valid)
        return {"hidden": hidden[0][valid[0]]}

    assert_recorded_moves(seeded_reference, "model_padded", unsegmented, "the row without segment ids")

    valid_17, segments_17 = padded_layout(17)
    kept = valid_17[0, :-1]

    def scored(arrays):
        fields = {"attention_mask": jnp.asarray(valid_17), "segment_ids": jnp.asarray(segments_17)}
        scores = LMObjective(model, 16).token_scores(mamba2_model_variables(arrays),
                                                     ModelInputs(jnp.asarray(arrays["ids"])[:1, :17], fields))
        return {"hidden": scores.hidden[0][kept]}

    assert_recorded_as_exact(seeded_reference, "model_scored", scored, "the scored padded row")


@attending("reference")
def test_the_model_decodes_as_it_scores_in_parallel(seeded_reference):
    """A prefill of four tokens and eight single-token steps, every layer's state riding the flax cache
    collection, against transformers' model on the same twelve tokens at each step's width
    ('model_decoded')."""
    model = mamba2_model().model

    def decoded(arrays):
        params, ids = mamba2_model_variables(arrays), jnp.asarray(arrays["ids"])[:, :12]
        cache = model.apply(params, 2, method=CausalTransformer.init_cache, mutable=["cache"])[1]["cache"]
        logits, mutated = model.apply({**params, "cache": cache}, ids[:, :4], decode=True, mutable=["cache"])
        steps = [logits[:, -1]]
        for position in range(4, 12):
            logits, mutated = model.apply({**params, **mutated}, ids[:, position:position + 1], decode=True,
                                          mutable=["cache"])
            steps.append(logits[:, -1])
        return {"logits": jnp.stack(steps, axis=1)}

    params = mamba2_model_variables(mamba2_model_draw(0))
    cache = model.apply(params, 2, method=CausalTransformer.init_cache, mutable=["cache"])[1]["cache"]
    assert all(not jnp.any(leaf) for leaf in jax.tree.leaves(cache))
    assert_recorded_as_exact(seeded_reference, "model_decoded", decoded, "the decoded logits")


def ssd_lm() -> CausalTransformer:
    """Two SSD layers at widths the TPU's Pallas scan takes (`ssd_kernel_runs`): 4 heads of 64
    channels, a state of 64, chunks of 64 over 128 tokens, a residual of 128 apart from every inner
    width, in bf16 as a hybrid's step runs them."""
    config = {"vocab_size": 64, "emb_features": 128, "num_layers": 2, "num_heads": 4, "mlp_features": 0,
              "max_seq_len": 128, "tie_embeddings": False, "qk_norm": False, "dtype": jnp.bfloat16,
              "mixer": {"class": "mamba2", "fields": {"num_heads": 4, "head_dim": 64, "state_size": 64,
                        "n_groups": 1, "chunk_size": 64}}}
    return CausalTransformer(**config)


def stepped(model):
    """`model`'s training step: the next-token loss's gradient over every parameter and the logits,
    from the parameters and a row of 129 ids, compiled once."""
    def loss(params, ids):
        logits = model.apply({"params": params}, ids[:, :-1])
        wide = jax.nn.log_softmax(logits.astype(jnp.promote_types(logits.dtype, jnp.float32)))
        return -jnp.mean(jnp.take_along_axis(wide, ids[:, 1:, None], axis=-1)), logits
    return jax.jit(jax.grad(loss, has_aux=True))


def rowed(value) -> np.ndarray:
    """`value` as rows over its last axis, float64; a vector one row."""
    value = np.asarray(value, np.float64)
    return value.reshape(-1, value.shape[-1]) if value.ndim > 1 else value[None]


@pytest.mark.skipif(jax.default_backend() != "tpu",
                    reason="needs a tpu, the one backend the ssd kernel runs on")
def test_a_training_step_on_a_tpu_mesh_is_as_exact_with_the_ssd_kernel_as_with_the_xla_scan():
    """A Mamba-2 model's training step compiled on the TPU, its rows split over a mesh of every device
    the process holds (each shard's scan its own Pallas call, `manual_map`): the logits and every
    parameter's gradient against the same step on the XLA scan, its kernels chosen as on a CPU
    (`generation.assumed`), both from the float64 step on the host. Over ORDERS orders of the
    residual stream (tests/residual_orders.py), an exact symmetry, so only the rounding moves: each
    output's RMS within FACTOR of the reference's and its worst row within ROW_FACTOR
    (tests/reference_error.py's over-orders rules); the float64 step under an order first held to
    the identity's within float64 rounding."""
    from reference_error import (
        ORDERS,
        assert_as_exact_over_orders,
        assert_computes_the_oracle,
        assert_rows_as_exact_over_orders,
        chain_roundings,
    )
    from residual_orders import model_axes, orders, permuted, residual_width

    from dew.nn.kernels import generation
    from dew.nn.kernels.ssd import ssd_kernel_runs

    assert ssd_kernel_runs(64, 64, 64, "tpu", dtype=jnp.float32)
    model, devices = ssd_lm(), jax.devices()
    ids = np.asarray(jax.random.randint(jax.random.key(0), (2 * len(devices), 129), 0, 64))
    variables = jax.device_get(nn.unbox(model.init(jax.random.key(1), jnp.asarray(ids[:, :-1]))))
    axes = model_axes(model, jnp.asarray(ids[:, :-1]))
    units = residual_width(variables, axes)

    def ordered(result, order):
        """The step's gradients with the residual's units in `order`, and its logits, which no order
        moves."""
        gradients, logits = result
        return permuted({"params": gradients}, order, axes)["params"], logits

    # The float64 oracle runs on the host: a TPU emulates float64.
    with jax.enable_x64(new_val=True), jax.default_device(jax.devices("cpu")[0]):
        wide = stepped(model.clone(dtype=jnp.float64))
        exact = jax.device_get(wide(widened(variables["params"]), ids))
        last = orders(units, 2, seed=0)[-1]
        found = jax.device_get(wide(permuted(widened(variables), last, axes)["params"], ids))
        roundings = chain_roundings(jax.make_jaxpr(wide)(widened(variables["params"]), ids))
        for (path, leaf), true in zip(jax.tree_util.tree_leaves_with_path(found),
                                      jax.tree.leaves(ordered(exact, last)), strict=True):
            assert_computes_the_oracle(np.asarray(leaf), np.asarray(true),
                                       f"the residual order {jax.tree_util.keystr(path)}",
                                       roundings=roundings)

    mesh = jax.sharding.Mesh(np.array(devices), ("data",))
    placed = jax.device_put(ids, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data")))
    whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    kernel, xla = stepped(model), stepped(model)
    distances: dict = {}
    with jax.set_mesh(mesh):
        for order in orders(units, ORDERS, seed=1):
            params = jax.device_put(permuted(variables, order, axes)["params"], whole)
            truth = jax.tree_util.tree_leaves_with_path(ordered(exact, order))
            found = {"dew": jax.device_get(kernel(params, placed))}
            with generation.assumed("cpu"):
                found["reference"] = jax.device_get(xla(params, placed))
            for side, result in found.items():
                for (path, held), leaf in zip(truth, jax.tree.leaves(result), strict=True):
                    name = jax.tree_util.keystr(path)
                    distances.setdefault((name, side), []).append(
                        np.sqrt(np.mean(np.square(rowed(leaf) - rowed(held)), axis=1)))
                    distances[name, "size"] = np.sqrt(np.mean(np.square(rowed(held)), axis=1))
    for name in sorted({name for name, side in distances if side == "dew"}):
        mine, theirs = np.stack(distances[name, "dew"]), np.stack(distances[name, "reference"])
        assert_as_exact_over_orders(np.sqrt(np.mean(np.square(mine), axis=1)),
                                    np.sqrt(np.mean(np.square(theirs), axis=1)), f"the step's {name}")
        assert_rows_as_exact_over_orders(mine, theirs, f"the step's {name} row by row",
                                         sizes=distances[name, "size"])


@pytest.mark.parametrize("scale_wide", [False, True], ids=["weighted-narrow", "weighted-wide"])
def test_a_gated_norm_broadcasts_its_gate_in_either_order(scale_wide):
    """Falcon-H1's gated norm (`MambaRMSNormGated`, modeling_falcon_h1.py:256-282) over two groups computes
    as the RMS norm's arithmetic orders it (`rms_statistics`, `rms_weighted`), where the module computes
    in float64 over fp32 inputs (ledger 3627), bit for bit: norm first, each group normalized in fp32 and
    weighted, the weighted norm rounded to fp32 before a gate broadcast over it multiplies it; gate first,
    over a gate broadcasting the input's leading axis, the norm of the gated values' shape. The gate's silu
    is the module's own (`activations.silu`)."""
    from dew.nn.activations import silu
    from dew.nn.mixers.mamba2 import MambaRMSNormGated
    from dew.nn.precision import rms_statistics

    rng = np.random.default_rng(0x3627)
    with jax.enable_x64(new_val=True):
        x = jnp.asarray(rng.normal(size=(2, 4, 8)), jnp.float32)
        gate = jnp.asarray(rng.normal(size=(2, 4, 1)), jnp.float32)
        weight = jnp.asarray(rng.normal(size=(8,)), jnp.float32)
        norm = MambaRMSNormGated(groups=2, gate_after=True, scale_wide=scale_wide, dtype=jnp.float64)
        out = norm.apply({"params": {"weight": weight}}, x, gate)
        grouped = x.reshape(2, 4, 2, 4)
        normalized = (grouped * rms_statistics(grouped, 1e-5)[1]).reshape(x.shape)
        weighted = (normalized * weight if scale_wide
                    else normalized.astype(jnp.float64) * weight.astype(jnp.float64))
        expected = (weighted.astype(jnp.float32) * silu(gate)).astype(jnp.float64)
        assert out.dtype == jnp.float64
        np.testing.assert_array_equal(np.asarray(out), np.asarray(expected))
        # The gate-first order over a gate that broadcasts the input's leading axis: the norm takes the
        # gated values' shape.
        wide = jnp.asarray(rng.normal(size=(2, 4, 8)), jnp.float32)
        first = MambaRMSNormGated(groups=2, scale_wide=scale_wide, dtype=jnp.float64)
        gated = x[:1] * silu(wide)
        grouped = gated.reshape(2, 4, 2, 4)
        normalized = (grouped * rms_statistics(grouped, 1e-5)[1]).reshape(gated.shape)
        expected = (normalized * weight if scale_wide
                    else normalized.astype(jnp.float64) * weight.astype(jnp.float64)).astype(jnp.float64)
        np.testing.assert_array_equal(np.asarray(first.apply({"params": {"weight": weight}}, x[:1], wide)),
                                      np.asarray(expected))


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_documents_that_continue_another_read_its_state_and_history_as_their_own_rows_do(layout):
    """The Mamba-2 layer over forks (`dew.batch.Forks`) gives each document's tokens, and the gradients
    through them, what its own row of its ancestors and itself gives (check 1; `forks_support`), a document
    of one token through the chunked scan."""
    hidden = mamba2_layer_draw(0)["hidden"]
    assert_forks_as_own_rows(mamba2_layer(), mamba2_layer_params(mamba2_layer_draw(0)), hidden.shape[-1],
                               layout, "Mamba-2")


@pytest.mark.check1_shards(seeds=8, per_task=2)
@pytest.mark.parametrize("conv_bias", [True, False])
def test_a_decode_token_on_the_fused_step_is_the_layers_own(conv_bias):
    """A Mamba-2 mixer's decode tokens through the recurrence's fused step (the decode kernel
    named 'fused', interpreted on a CPU, its conv, gates and update in one launch), on par (check 1) with the
    layer's own unfused tokens, from the float64 layer's: the decode matrix's cell on a CPU
    (`delta_decode_matrix.on_par`), with its conv's bias and without it (`use_conv_bias`), whose fused step
    read a bias the module has none of."""
    import delta_decode_matrix

    delta_decode_matrix.on_par(('sm90', 'mamba2', 'fused', 'float32'),
                               delta_decode_matrix.initialized('mamba2', use_conv_bias=conv_bias))


@pytest.mark.parametrize("kernel", ["fused", "xla"])
def test_a_16_bit_layers_decode_token_is_in_its_compute_dtype(kernel):
    """A bf16 Mamba-2's decode token on the fused step and on the unfused one: the scan's output, named for
    the remat policy (`Residual.SCAN`, `linear.held_scan`'s), in the layer's compute dtype on both, as its
    prefill's (`_ssd`), and the recurrent state its cache keeps in the cache's fp32 (row 11726: the fused
    step left its output in fp32 where the unfused one rounded it to the compute dtype), read off the token's
    typed program."""
    import delta_decode_matrix
    from jax.extend.core import primitives

    from dew.nn import programs
    from dew.nn.kernels import generation
    from dew.nn.residuals import Residual

    layer = delta_decode_matrix.initialized('mamba2', dtype=jnp.bfloat16)
    module = layer.make()
    variables, cache, tokens = layer.drawn(0, jnp.float32)

    def token(variables, cache, token):
        return module.apply({**variables, "cache": cache}, token, MixerCall(decode=True), mutable=["cache"])

    with generation.chosen(delta_decode=kernel, **delta_decode_matrix.REFERENCES):
        traced, (_, after) = jax.make_jaxpr(token, return_shape=True)(variables, cache, tokens[:, :1])
    scanned = [equation.invars[0].aval.dtype for equation in programs.equations(traced.jaxpr)
               if equation.primitive is primitives.name_p and equation.params["name"] == Residual.SCAN]
    assert scanned == [jnp.dtype(jnp.bfloat16)]
    assert after["cache"][layer.state].dtype == jnp.float32


@pytest.mark.parametrize("platform", ["gpu", "rocm"])
def test_rocm_target_does_not_admit_cuda_recurrence_ports_and_keeps_triton_gemm(platform):
    """A ROCm gfx target lowers portable Pallas Triton (`triton_runs`), but recurrence's CUDA-tuned `PORT`
    and `SCAN` schedules require `cuda_at_least(8, 0)` (no ROCm native qualification): default selection
    routes to XLA with `'triton'` refused, `Mamba2Mixer.keeps_triton_gemm` stays True, even explicitly
    named port calls interpret rather than emitting ROCm Triton custom calls, and named CPU interpretation
    remains intact."""
    from jax.experimental.pallas import triton

    from dew.nn.kernels import generation, recurrence_chunk
    from dew.nn.kernels.lowered import custom_calls
    from dew.nn.mixers.mamba2 import Mamba2Mixer
    from dew.nn.precision import Numerics

    device = jax.sharding.AbstractDevice("gfx942", None, platform, "gfx942")
    mesh = jax.sharding.AbstractMesh((1,), ("x",), abstract_device=device)
    q = jax.ShapeDtypeStruct((1, 64, 2, 64), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 64, 2, 64), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, 64, 2, 64), jnp.bfloat16)
    g = jax.ShapeDtypeStruct((1, 64, 2), jnp.float32)
    beta = jax.ShapeDtypeStruct((1, 64, 2), jnp.bfloat16)
    x = jax.ShapeDtypeStruct((1, 64, 2, 16), jnp.bfloat16)
    dt = jax.ShapeDtypeStruct((1, 64, 2), jnp.float32)
    A = jax.ShapeDtypeStruct((2,), jnp.float32)
    B = jax.ShapeDtypeStruct((1, 64, 1, 16), jnp.bfloat16)
    C = jax.ShapeDtypeStruct((1, 64, 1, 16), jnp.bfloat16)
    D = jax.ShapeDtypeStruct((2,), jnp.float32)

    with generation.assumed("sm80"):
        assert not Mamba2Mixer().keeps_triton_gemm

    with jax.sharding.use_abstract_mesh(mesh):
        assert generation.triton_runs()
        assert not generation.cuda_at_least(8, 0)
        assert Mamba2Mixer().keeps_triton_gemm
        with generation.routes() as seen:
            jax.eval_shape(recurrence_chunk.chunk_gated_delta_rule, q, k, v, g, beta)
        gdn_routes = [route for route in seen if route.choice == recurrence_chunk.GATED_DELTA.choice]
        assert gdn_routes and all(route.kernel == "xla" for route in gdn_routes), gdn_routes
        with generation.routes() as seen:
            jax.eval_shape(lambda x, dt, A, B, C, D: chunk_ssd(x, dt, A, B, C, D, chunk_size=16),
                           x, dt, A, B, C, D)
        ssd_routes = [route for route in seen if route.choice == recurrence_chunk.SCAN.choice]
        assert ssd_routes and all(route.kernel == "xla" for route in ssd_routes), ssd_routes
        # Named ROCm traces in fp32 under accurate forms verify `_port_precision` and route selection
        # actually reach `'fla'` and `'pallas'` (not an XLA handoff) while interpreting without Triton calls.
        qf, kf, vf = (jax.ShapeDtypeStruct(s.shape, jnp.float32) for s in (q, k, v))
        betaf = jax.ShapeDtypeStruct(beta.shape, jnp.float32)
        xf, Bf, Cf = (jax.ShapeDtypeStruct(s.shape, jnp.float32) for s in (x, B, C))
        triton_target = triton.CUSTOM_CALL_TARGET_NAME
        with generation.run_precision(Numerics("32-true", forms="accurate", matmul="default")):
            with generation.chosen(gated_delta_rule="fla"), generation.routes() as seen:
                lowered_gdn = jax.jit(recurrence_chunk.chunk_gated_delta_rule).trace(
                    qf, kf, vf, g, betaf).lower(lowering_platforms=("rocm",))
            named_gdn = [route for route in seen if route.choice == recurrence_chunk.GATED_DELTA.choice]
            assert named_gdn and all(route.kernel == "fla" for route in named_gdn), named_gdn
            assert not any(call.target == triton_target for call in custom_calls(lowered_gdn))
            with generation.chosen(ssd="pallas"), generation.routes() as seen:
                lowered_ssd = jax.jit(lambda x, dt, A, B, C, D: chunk_ssd(
                    x, dt, A, B, C, D, chunk_size=16)).trace(
                        xf, dt, A, Bf, Cf, D).lower(lowering_platforms=("rocm",))
            named_ssd = [route for route in seen if route.choice == recurrence_chunk.SCAN.choice]
            assert named_ssd and all(route.kernel == "pallas" for route in named_ssd), named_ssd
            assert not any(call.target == triton_target for call in custom_calls(lowered_ssd))

    # Named CPU interpretation actually routes to the ports and remains intact for both PORT and SCAN.
    q_c = jax.random.normal(jax.random.key(0), (1, 16, 1, 16), jnp.float32)
    k_c = jax.random.normal(jax.random.key(1), (1, 16, 1, 16), jnp.float32)
    v_c = jax.random.normal(jax.random.key(2), (1, 16, 1, 16), jnp.float32)
    g_c = -jnp.abs(jax.random.normal(jax.random.key(3), (1, 16, 1), jnp.float32))
    b_c = jax.nn.sigmoid(jax.random.normal(jax.random.key(4), (1, 16, 1), jnp.float32))
    with generation.chosen(gated_delta_rule="fla"), generation.routes() as seen:
        out_fla, state_fla = recurrence_chunk.chunk_gated_delta_rule(q_c, k_c, v_c, g_c, b_c)
    cpu_gdn = [route for route in seen if route.choice == recurrence_chunk.GATED_DELTA.choice]
    assert cpu_gdn and all(route.kernel == "fla" for route in cpu_gdn), cpu_gdn
    assert jnp.all(jnp.isfinite(out_fla)) and jnp.all(jnp.isfinite(state_fla))
    x_c = jax.random.normal(jax.random.key(5), (1, 16, 2, 16), jnp.float32)
    dt_c = jax.nn.softplus(jax.random.normal(jax.random.key(6), (1, 16, 2), jnp.float32))
    A_c = -jnp.abs(jax.random.normal(jax.random.key(7), (2,), jnp.float32))
    B_c = jax.random.normal(jax.random.key(8), (1, 16, 1, 16), jnp.float32)
    C_c = jax.random.normal(jax.random.key(9), (1, 16, 1, 16), jnp.float32)
    D_c = jax.random.normal(jax.random.key(10), (2,), jnp.float32)
    with generation.chosen(ssd="pallas"), generation.routes() as seen:
        out_ssd, state_ssd = chunk_ssd(x_c, dt_c, A_c, B_c, C_c, D_c, chunk_size=16)
    cpu_ssd = [route for route in seen if route.choice == recurrence_chunk.SCAN.choice]
    assert cpu_ssd and all(route.kernel == "pallas" for route in cpu_ssd), cpu_ssd
    assert jnp.all(jnp.isfinite(out_ssd)) and jnp.all(jnp.isfinite(state_ssd))
