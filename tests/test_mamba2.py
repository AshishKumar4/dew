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
from forks_support import FORKED_ROWS, LAYOUTS, assert_forks_as_own_rows
from jax.core import ShapedArray
from model_support import attending, decode_through
from reference_error import (
    assert_as_exact,
    assert_fp32_reduction_bound,
    declared_seeds,
    indexed_recording,
    recorded_weighing,
    recording,
    with_gradients,
)
from ssd_support import (
    FIXTURES,
    LAYER_SHAPES,
    PREFILL,
    mamba2_layer,
    mamba2_layer_draw,
    mamba2_layer_params,
    mamba2_site,
)

from dew.layout import coordinates
from dew.nn.inputs import AttentionMetadata, MixerCall
from dew.nn.mixers.mamba2 import chunk_ssd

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


@attending("reference")
def test_the_chunked_scan_matches_the_reference(seeded_reference):
    assert_recorded_as_exact(seeded_reference, "scan")


@attending("reference")
def test_a_carried_state_matches_the_reference(seeded_reference):
    assert_recorded_as_exact(seeded_reference, "carried")


def scan_operands(arrays):
    """A scan draw's operands as the module hands them to the scan: the step through softplus with its
    bias."""
    names = ("x", "dt", "A", "B", "C", "D", "dt_bias")
    x, dt, A, B, C, D, bias = (jnp.asarray(arrays[name]) for name in names)
    return x, jax.nn.softplus(dt + bias), A, B, C, D


@attending("reference")
@pytest.mark.parametrize("size", [7, 256])
def test_the_chunk_size_does_not_change_the_scan(seeded_reference, size):
    """The scan at chunks of 7 and of 256 tokens against transformers' scan at its own 32 ('scan')."""
    def chunked(arrays):
        output, final = chunk_ssd(*scan_operands(arrays), None, size)
        return {"output": output, "final": final}

    assert_recorded_as_exact(seeded_reference, "scan", chunked, f"a chunk of {size}")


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
    order of gate and norm, its scan on the recurrence template, interpreted, over 300 tokens (the last chunk
    ragged) and heads 256 wide (four value blocks of 64),
    no derivative taken: its output launch emits each head's sums of squares of its rows (`Normed.emits`: a
    second output, fp32 `[heads, rows]`), the gate-after norm's each the sum of its row's squared stored
    values, which the mixer's program reads to finish its norm, the mixer's output on par (check 1) with the
    same mixer's norm after the portable math's scan, the float64 mixer the truth (row 15329: the layer ran
    its norm after the scan, the launch emitting nothing). Under the accurate forms its skip is added after
    the launch, so the norm follows it there, the launch emitting nothing, on par alike (the epilogue asked
    before the skip failed the template's planning)."""
    from kernel_outputs import launched_outputs

    from dew.nn.kernels import generation
    from dew.nn.mixers.mamba2 import Mamba2
    from dew.nn.numerics import Numerics

    tokens, heads, width = 300, 4, 256

    def layer(dtype):
        return Mamba2(emb_features=32, num_heads=heads, head_dim=width, state_size=64, n_groups=2,
                      conv_kernel=4, norm_groups=2, norm_order=order, dtype=dtype)

    initialized = jax.jit(layer(jnp.float32).init)

    def draw(seed):
        hidden = np.random.default_rng(np.random.SeedSequence([seed, 15329])).standard_normal((1, tokens, 32))
        hidden = jnp.asarray(hidden, jnp.float32)
        return initialized(jax.random.key(seed), hidden), hidden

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
    # Its rows as the launch lays them, the stored output's: whole chunks of a Hopper role's 64-row blocks,
    # padding past the last token, the tokens' positive and the padding's none.
    rows = stored.shape[0]
    assert totals.shape == (heads, rows) and rows % 64 == 0, (totals.shape, stored.shape)
    assert totals.dtype == np.float32 and np.all(totals >= 0), totals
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
    (the norm read the fp32 landing, 0.734375 where the layer's rounding gives 0.73046875)."""
    from dew.nn import norms
    from dew.nn.kernels import generation
    from dew.nn.mixers.mamba2 import _chunked
    from dew.nn.numerics import Numerics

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
    finite (a grouped norm widened the scan the norm differentiates, which the template's accurate backward
    refuses, its forward asking the epilogue before its skip)."""
    from dew.nn.kernels import generation
    from dew.nn.mixers.mamba2 import Mamba2
    from dew.nn.numerics import Numerics

    layer = Mamba2(emb_features=32, num_heads=4, head_dim=64, state_size=64, n_groups=2, conv_kernel=4,
                   norm_groups=2, dtype=jnp.bfloat16)
    hidden = jnp.asarray(np.random.default_rng(1631).standard_normal((1, 64, 32)), jnp.bfloat16)
    variables = layer.init(jax.random.key(0), hidden)

    def loss(variables):
        with generation.chosen(ssd="mosaic_gpu"), generation.run_precision(Numerics(forms="accurate")):
            return jnp.sum(layer.apply(variables, hidden).astype(jnp.float32))

    gradient = jax.jit(jax.grad(loss))(variables)
    assert all(np.all(np.isfinite(leaf)) for leaf in jax.tree.leaves(gradient))


def test_a_watched_grouped_norm_runs_as_its_modules_call():
    """An fp32 Mamba-2 mixer of two-head norm groups, whose norm the scan takes where nothing watches it
    (`Mamba2._in_scan`), over an unmasked batch: a training inspection naming the norm (`inspection.watching`)
    sows its output's statistics, and a Flax interceptor zeroing the norm's output makes every token's output
    the output projection's of zero (row 15592: the norm's only call was `weight`, the inspection sowed
    nothing and the interceptor changed nothing)."""
    from dew.nn import inspection
    from dew.nn.mixers.mamba2 import Mamba2, MambaRMSNormGated

    layer = Mamba2(emb_features=8, num_heads=4, head_dim=4, state_size=4, n_groups=2, conv_kernel=4,
                   norm_groups=2, dtype=jnp.float32)
    hidden = jnp.asarray(np.random.default_rng(15592).standard_normal((1, 8, 8)), jnp.float32)
    variables = layer.init(jax.random.key(0), hidden)
    with inspection.watching(("MambaRMSNormGated",)):
        _, state = layer.apply(variables, hidden, mutable=[inspection.INSPECTED])
    assert inspection.SOWN in state[inspection.INSPECTED]["norm"], state

    def zeroed(next_fun, args, kwargs, context):
        output = next_fun(*args, **kwargs)
        if isinstance(context.module, MambaRMSNormGated) and context.method_name == "__call__":
            return jnp.zeros_like(output)
        return output

    plain = layer.apply(variables, hidden)
    with nn.intercept_methods(zeroed):
        intercepted = np.asarray(layer.apply(variables, hidden))
    assert not np.array_equal(intercepted, plain)
    np.testing.assert_array_equal(intercepted, np.broadcast_to(intercepted[:, :1], intercepted.shape))


def test_a_masked_rows_readout_reaches_no_grouped_norms_weight_gradient():
    """An fp32 Mamba-2 mixer of two heads under one norm group, its one token masked out (`valid`), its
    decays' logs 100 (each head's decay -inf, the masked token's step zero, its readout NaN, -inf * 0): its
    norm's weight's gradient zero, the readout masked before the norm reads it (the grouped norm read it
    unmasked, 0 * NaN in the weight's gradient)."""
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
@pytest.mark.parametrize("split", ["rows", "heads", "gate"])
def test_a_grouped_norm_of_values_an_explicit_axis_splits_is_on_par_with_the_unsplit_norm(split):
    """The grouped norm (`norms.output_normed` over three groups of two heads) of fp32 values and their gate
    an Explicit axis of two splits: by their rows, by their heads (three a device, the split cutting a group)
    or by the gate's heads alone (the values whole, the gated rows split as the gate is): its output and the
    gradients of the values, the gate and the weight on par (check 1) with the norm unsplit, the float64 norm
    the truth, the output placed as the gated rows are (a group's reshape refused each split, the last
    where the values were whole)."""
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

    def split_fn(out, z, weight, cotangent):
        # The values and the gate split over the axis in the step, the cotangent as the gated rows are.
        reshard = jax.sharding.reshard
        return normed(jnp.float32)(reshard(out, values), reshard(z, gate), weight, reshard(cotangent, gate))

    def padded(where) -> tuple:
        return (*where, *(None,) * (4 - len(where)))

    with jax.set_mesh(mesh):
        found = jax.jit(split_fn)(*draw(0))[0]
        assert padded(jax.typeof(found).sharding.spec) == padded(gate), jax.typeof(found)
        assert_as_exact(jax.jit(split_fn), jax.jit(normed(jnp.float32)), draw,
                        f"a grouped norm of values split by their {split}", seeds=8,
                        truth_fn=jax.jit(normed(jnp.float64)))


def test_a_grouped_norms_weight_is_made_where_an_apply_makes_parameters():
    """The mixer of two-head norm groups applied with every parameter but its norm's weight, making
    parameters (`mutable`, a parameter key): the weight made as an initialization makes it, ones over its
    heads' values (the scan's norm looked the weight up unmade)."""
    layer = _grouped_layer(jnp.float32)
    hidden = jnp.asarray(np.random.default_rng(3).standard_normal((1, 32, 32)), jnp.float32)
    params = {name: leaf for name, leaf in layer.init(jax.random.key(0), hidden)["params"].items()
              if name != "norm"}
    _, made = layer.apply({"params": params}, hidden, rngs={"params": jax.random.key(1)}, mutable=["params"])
    np.testing.assert_array_equal(made["params"]["norm"]["weight"], np.ones(4 * 64, np.float32))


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


FORKED_GRADIENT_SEEDS = {"permuted": 64, "one token each": 256, "tree": 128}
"""Check 1's declared seeds for the Mamba-2 layer's gradients over forks by layout (`forks_support`), sized by
`seeds_for` on armada."""

FORKED_GRADIENT_ROWS = {"one token each": 32}
"""The rows a layout's draw lays it out in where `FORKED_ROWS` leaves a gradient unresolved: over the
one-token layout's eight rows `A_log`'s gradient, a sum over each row's six tokens alone, drew log ratios
spread 0.45 on an Intel A10 over 1280 seeds, past the 0.4 check 1's tail test reads at (its typical draw
0.986), where check 1 asks for larger inputs; 32 rows, as Mamba's layer runs, sum four times the tokens."""


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_documents_that_continue_another_read_its_state_and_history_as_their_own_rows_do(layout):
    """The Mamba-2 layer over forks (`dew.layout.Forks`) gives each document's tokens, and the gradients
    through them, what its own row of its ancestors and itself gives (check 1; `forks_support`), a document
    of one token through the chunked scan."""
    hidden = mamba2_layer_draw(0)["hidden"]
    assert_forks_as_own_rows(mamba2_layer(), mamba2_layer_params(mamba2_layer_draw(0)), hidden.shape[-1],
                             layout, "Mamba-2", gradient_seeds=FORKED_GRADIENT_SEEDS[layout],
                             rows=FORKED_GRADIENT_ROWS.get(layout, FORKED_ROWS))




@pytest.mark.mesh
def test_a_layer_trains_with_its_rows_split_over_an_explicit_axis():
    """A Mamba-2 mixer of four 64-wide heads in two groups, its rows split over an Explicit data axis of two
    in the step: its output and the gradients of its weights and hidden states on par (check 1) with the
    same mixer unsplit, the float64 mixer the truth (row 15340: the walk's map met a seed and resets made
    whole beside the rows split over "data" and refused the step)."""
    from dew.nn.mixers.mamba2 import Mamba2

    rows = jax.sharding.PartitionSpec("data")
    mesh = jax.make_mesh((2,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,),
                         devices=jax.devices()[:2])

    def layer(dtype):
        return Mamba2(emb_features=32, num_heads=4, head_dim=64, state_size=16, n_groups=2, conv_kernel=4,
                      dtype=dtype)

    initialized = jax.jit(layer(jnp.float32).init)

    def draw(seed):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 15340]))
        hidden, cotangent = (jnp.asarray(rng.standard_normal((2, 32, 32)), jnp.float32) for _ in range(2))
        return jax.device_get(initialized(jax.random.key(seed), hidden)), hidden, cotangent

    def run(dtype):
        return with_gradients(lambda variables, hidden: layer(dtype).apply(
            variables, hidden.astype(dtype)).astype(hidden.dtype))

    def split(variables, hidden, cotangent):
        # The rows split over the axis in the step, as a sharded run's batch arrives.
        reshard = jax.sharding.reshard
        return run(jnp.float32)(variables, reshard(hidden, rows), reshard(cotangent, rows))

    with jax.set_mesh(mesh):
        assert_as_exact(jax.jit(split), jax.jit(run(jnp.float32)), draw,
                        "a Mamba-2 mixer, its rows split over an Explicit axis", seeds=16,
                        truth_fn=jax.jit(run(jnp.float64)))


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
    scanned = [aval.dtype for equation in programs.equations(traced.jaxpr)
               if equation.primitive is primitives.name_p and equation.params["name"] == Residual.SCAN
               and isinstance(aval := equation.invars[0].aval, ShapedArray)]
    assert scanned == [jnp.dtype(jnp.bfloat16)]
    assert after["cache"][layer.state].dtype == jnp.float32
