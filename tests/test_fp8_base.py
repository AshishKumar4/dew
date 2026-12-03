"""A LoRA run's frozen base multiplied in FP8 (`LoRA.fp8_base`).

The sites a record names (`InputQuantization.frozen_fp8`) hold their frozen
kernels packed once, from the base the adapter freezes, as E4M3 rows for the
forward product and for the input gradient (`frozen_fp8_leaves`); each such
Dense computes its output from them inside the adapter's branch, its input's
rows cast by the same FP8 block cast (`dew.interop.codecs`). The product is
held to the float64 product of those exact operands, on one device and split
over fsdp, every site of a model is checked to take it, and a run with an FP8
base resumes and scans as one with a bf16 base does. A whole run split over
fsdp is not held to one device's: a last-bit difference upstream moves an
activation across an E4M3 rounding boundary. Where FP8 pays is a GPU's
measurement (`measured_fp8_sites`), recorded with the generation it was
taken on.
"""


import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Replaying
from flax import linen as nn
from flax.traverse_util import flatten_dict
from model_support import TINY_DECODER, stacked
from process_support import fresh, keeping_picks
from reference_error import as_given, assert_as_exact
from test_stage_local import LORA_OPTIMIZER, SEEDS, draw, initials, lora, stepped

from dew.batch import FROZEN
from dew.data.dataset import Loader
from dew.interop.codecs import quantize_fp8_blocks
from dew.lora import LoRA, unadapted
from dew.nn.kernels.generation import device_generation, fp8_tensor_cores
from dew.objectives.lm import LMObjective
from dew.quantization import (
    FROZEN_FP8,
    QUANTIZATION,
    InputQuantization,
    frozen_fp8_kernel,
    frozen_fp8_leaves,
    frozen_fp8_product,
)
from dew.registry import models
from dew.training import Checkpoints, Layout, MeshSpec, Trainer, TrainerAdvanced

VOCAB, SEQ, BATCH = 64, 16, 8
FEATURES, MLP = 64, 128
FP8_SITES = ("q_proj", "gate_proj", "up_proj", "down_proj", "lm_head")
"""The FP8 sites, the untargeted vocabulary head among them."""


def decoder(**overrides):
    fields = {**TINY_DECODER, "vocab_size": VOCAB, "emb_features": FEATURES, "mlp_features": MLP,
              "dtype": "bfloat16", "tie_embeddings": False}
    return models.build("causal_transformer", **{**fields, **overrides})


def ids():
    return jnp.asarray(np.random.default_rng(0).integers(0, VOCAB, (BATCH, SEQ)), jnp.int32)


def record(variables, generation=None) -> InputQuantization:
    """The FP8 sites of the tiny decoder as a hand-written record, measured
    on this process's own backend, where it multiplies them."""
    kernels = flatten_dict(variables["params"], sep="/")
    return InputQuantization(
        frozen_fp8=tuple(path.removesuffix("/kernel") for path in kernels
                         if path.endswith("/kernel") and path.split("/")[-2] in FP8_SITES),
        measured_on=generation or device_generation())


def sites(adapter) -> tuple[str, ...]:
    """The frozen FP8 sites of the record `adapter`'s model computes under."""
    return adapter.model._dew_wrapped._dew_wrapper().frozen_fp8


def adapters(model=None, generation=None):
    """One adapter over a bf16 base and one over the same base in FP8, its record measured on
    `generation` (this process's own by default)."""
    model = decoder() if model is None else model
    variables = model.init(jax.random.key(0), ids())
    spec = LoRA(rank=4, modules=("q_proj", "v_proj"))
    return (spec.apply(model, variables, key=1),
            spec.apply(model, variables, key=1, fp8_base=record(variables, generation)))


@pytest.mark.mesh(devices=1)
def test_a_one_stage_scan_reads_a_frozen_fp8_base_where_it_lies():
    """A LoRA run over an FP8 base, its layers scanned on one stage, reads the packed frozen kernels where
    they lie, a row an iteration (`QUANTIZATION` among its `LAYER_ROWS`), and holds no more temporaries for
    its step than the same run over the layers unscanned, under no rung and under `full`: it stacked every
    layer's packed kernels each step (row 4751: 40.8 MB against 21.8 MB, eight layers)."""
    rows = {"text": jnp.asarray(np.random.default_rng(1).integers(0, VOCAB, (BATCH, SEQ + 1)), jnp.int32)}
    for remat in (None, "full"):
        held = {}
        for scan in (True, False):
            with stacked(scan):
                _, adapter = adapters(decoder(num_layers=4, remat=remat))
                run = Trainer(LMObjective(adapter.model, SEQ, variables=adapter.variables), optax.sgd(1e-3),
                              key=jax.random.key(0), mesh=MeshSpec(), checkpoints=None, tracker=None,
                              advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0,
                                                                     stage_local=True)))
                run.device_mesh = MeshSpec().build(jax.devices()[:1])
                state, _, _ = run.place()
                run.compile(state, rows)
                held[scan] = run.executable.memory_analysis().temp_size_in_bytes
        assert held[True] <= held[False], (remat, held)


def trained(run):
    """`run`'s steps (`stepped`, `per_step`) as what they train: each step's loss and optimizer state, whose
    first moment holds that step's gradient of the adapter's factors, and the factors they leave."""
    def factors(tokens, seed):
        held = run(tokens, seed)
        return {"params": held["variables"]["params"], "losses": held["losses"], "moments": held["moments"]}
    return as_given(factors)


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.mesh(devices=1)
def test_a_one_stage_scan_over_an_fp8_base_trains_its_adapter_as_one_holding_no_stage_state():
    """A LoRA run over an FP8 base, its layers scanned on one stage and stage-local, reading its packed frozen
    kernels a row an iteration where they lie (`QUANTIZATION` among its `LAYER_ROWS`), trains its factors
    two steps on par with the same run holding no stage-local state, against that whole run's float64, the
    FP8 cast of its own values its one rounding (`quantization._fp8_rows_exactly`, check 1, row 14107; a
    cast of float64 values may decide a block apart from a bfloat16 arm's, which the check's budget then
    holds), reading no row the way the stage-local arm does: each iteration reads its own layer's packed
    rows, each layer drawn apart (row 14082: the memory bound alone holds a wrong row read), each step's
    loss and gradient held, not the run's end alone (train 1455's review)."""
    model = decoder(num_layers=4)
    adapted, given = lora(0, model, record)
    # No EMA: what the check holds is the factors' training (an FP8 base's average is its own test's).
    initial = initials(adapted, LORA_OPTIMIZER, lambda seed: lora(seed, model, record)[1], ema=None)
    local, whole = (trained(stepped(adapted, LORA_OPTIMIZER, MeshSpec(), 1, initial, variables=given,
                                    stage_local=held, ema=None, per_step=True)) for held in (True, False))
    truth = trained(stepped(adapted, LORA_OPTIMIZER, MeshSpec(), 1, initial, variables=given, exact=True,
                            stage_local=False, ema=None, per_step=True))
    assert_as_exact(local, whole, draw, "an FP8 base's rows read where they lie", seeds=SEEDS, truth_fn=truth)


ELSEWHERE = "sm90" if device_generation() == "sm80" else "sm80"
"""A generation other than this process's: an A100's record runs on an H100, anything else's on an A100."""


def calls(model, variables, inputs):
    """Every Dense call of `model`'s forward: its path, the module unbound, its input and its output. The
    decoder runs the plain loop, each layer's Dense under its own path (`layers_N`): a scan runs a run's
    layers as one traced body, under the run's path, whose values no interceptor reads (row 4099)."""
    seen = {}

    def capture(next_fun, args, kwargs, context):
        output = next_fun(*args, **kwargs)
        if context.method_name == "__call__" and isinstance(context.module, nn.Dense):
            seen["/".join(context.module.path)] = (context.module.clone(parent=None), args[0], output)
        return output

    with nn.intercept_methods(capture), stacked(scanned=False):
        model.apply(variables, inputs)
    return seen


SCANNED_SEEDS = 8
"""The scanned stack's declared draws, sized by `seeds_for` (on armada)."""
"""The frozen product's declared draws (check 1, `assert_as_exact`), sized by `seeds_for`: the fewest for
which the float32 reference compared with itself resolves the factor."""


def exactly(codes, scales) -> np.ndarray:
    """What FP8 rows `codes` scaled a row by `scales` `[rows, 1]` stand for, in float64: each code times
    its row's scale, unrounded."""
    return np.asarray(codes).astype(np.float64) * np.asarray(scales).astype(np.float64)


@as_given
def exact_products(x, forward, forward_scale, dgrad, dgrad_scale, cotangent):
    """The float64 products of the FP8 block cast's rows and the packed rows, each code times its scale
    in float64, as the codes stand for them."""
    def product(values, rows, row_scales):
        codes, scales = quantize_fp8_blocks(np.asarray(values, np.float32), (1, values.shape[1]))
        return exactly(codes, scales) @ exactly(rows, row_scales).T

    return product(x, forward, forward_scale), product(cotangent, dgrad, dgrad_scale)


TANGENT_SEEDS = 16
"""The forward-mode product's declared draws (check 1, `assert_as_exact`), sized by `seeds_for` (on
armada): the fewest for which the float32 reference compared with itself resolves the factor."""


def tangents(x, forward, forward_scale, dgrad, dgrad_scale, direction):
    """Dew's frozen product in forward mode (`jax.jvp`): its value and its tangent along `direction`."""
    return jax.jvp(lambda x: frozen_fp8_product(x, forward, forward_scale, dgrad, dgrad_scale), (x,),
                   (direction,))


@pytest.mark.parametrize("measured_on", [None, ELSEWHERE], ids=["here", "elsewhere"])
def test_every_named_site_computes_from_its_packed_kernel_inside_the_branch(measured_on):
    """A fresh adapter's branch adds zero (B starts at 0), so each named
    site's output is the frozen product of its own input, the adapted ones
    included, and every other Dense computes as the bf16 base's does. Where
    the record's sites were measured is provenance: one measured on another
    generation computes the same products here."""
    plain, fp8 = adapters(generation=measured_on)
    seen, base = calls(fp8.model, fp8.variables, ids()), calls(plain.model, plain.variables, ids())
    named = set(sites(fp8))
    assert named and named <= set(seen)
    packed = flatten_dict(fp8.variables[QUANTIZATION], sep="/")
    frozen = fp8.variables[FROZEN]
    for path, (module, x, output) in seen.items():
        if path in named:
            leaves = [packed[f"{path}/{leaf}"] for leaf in FROZEN_FP8]
            expected = frozen_fp8_product(x.reshape(-1, x.shape[-1]), *leaves).astype(output.dtype)
        else:
            own = frozen
            for name in path.split("/"):
                own = own[name]
            expected = module.apply({"params": own}, x)
        np.testing.assert_array_equal(np.asarray(output), np.asarray(expected).reshape(output.shape))
    assert set(base) == set(seen)


def fit(adapter, steps, directory=None, ema=None):
    objective = LMObjective(adapter.model, SEQ, variables=adapter.variables, ema_decay=ema)
    batches = np.random.default_rng(2).integers(0, VOCAB, (8, BATCH, SEQ + 1)).astype(np.int32)

    mesh = MeshSpec()
    trainer = Trainer(objective, optax.adam(1e-2), key=jax.random.key(0), mesh=mesh,
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)),
                      checkpoints=None if directory is None else Checkpoints(str(directory)))
    trainer.device_mesh = mesh.build(jax.devices()[:1])
    def windows(position):
        return {"text": batches[position % len(batches)]}

    return trainer.fit(Loader(lambda partition: Replaying(windows), None, None, BATCH), steps=steps,
                       checkpoint_every=None if directory is None else 2)


def test_lora_packs_the_frozen_base_once_in_place_of_its_kernels_and_training_moves_neither():
    """The packed leaves are the frozen kernels' (`frozen_fp8_leaves`) and
    stand in their place, so the state holds no FP8 site's kernel; a merge
    reads the kernel the products ran on (`frozen_fp8_kernel`); and a run
    trains the factors alone: the frozen tree and the packing come out as
    they went in."""
    plain, fp8 = adapters()
    base = flatten_dict(plain.variables[FROZEN], sep="/")
    frozen = flatten_dict(fp8.variables[FROZEN], sep="/")
    packed = flatten_dict(fp8.variables[QUANTIZATION], sep="/")
    merged = flatten_dict(fp8.merge(fp8.variables)["params"], sep="/")
    for site in sites(fp8):
        assert f"{site}/kernel" not in frozen
        leaves = frozen_fp8_leaves(base[f"{site}/kernel"])
        for leaf, value in leaves.items():
            np.testing.assert_array_equal(np.asarray(packed[f"{site}/{leaf}"]).view(np.uint8),
                                          np.asarray(value).view(np.uint8))
        np.testing.assert_array_equal(np.asarray(merged[f"{site}/kernel"]), frozen_fp8_kernel(leaves))
    state = fit(fp8, 3)
    for tree, before in ((state.variables[FROZEN], frozen), (state.variables[QUANTIZATION], packed)):
        assert set(flatten_dict(tree, sep="/")) == set(before)
        for path, value in flatten_dict(tree, sep="/").items():
            np.testing.assert_array_equal(np.asarray(value).view(np.uint8),
                                          np.asarray(before[path]).view(np.uint8))


def test_a_merged_fp8_base_computes_the_kernels_its_training_moved():
    """A merge decodes each FP8 site's kernel and adds its trained delta, and
    the codes go with the kernel they stood for: the model without its
    adapter computes the merged tree as the plain decoder computes its
    kernels, which the trained deltas moved off the decoded base. The head is
    tied, so no packed vocabulary head plays a part."""
    model = decoder(tie_embeddings=True)
    _, fp8 = adapters(model)
    state = fit(fp8, 3)
    merged = fp8.merge(state.variables)
    expected = np.asarray(model.apply({"params": merged["params"]}, ids()), np.float32)
    np.testing.assert_array_equal(np.asarray(unadapted(fp8.model).apply(merged, ids()), np.float32), expected)
    base = fp8.merge(fp8.variables)["params"]
    assert not np.array_equal(expected, np.asarray(model.apply({"params": base}, ids()), np.float32))


def test_a_resumed_fp8_base_run_trains_what_an_uninterrupted_one_does(tmp_path):
    _, fp8 = adapters()
    whole = fit(fp8, 4)
    fit(fp8, 2, tmp_path)
    resumed = fit(fp8, 4, tmp_path)
    for got, want in zip(jax.tree.leaves(resumed.variables), jax.tree.leaves(whole.variables), strict=True):
        np.testing.assert_array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))


FP8_CORES = fp8_tensor_cores(device_generation())


QUALIFY = """
import json
import jax
import jax.numpy as jnp
import numpy as np
from dew import _cache
from dew.nn.kernels.generation import device_generation
from dew.quantization import frozen_fp8_leaves, frozen_fp8_product, measured_fp8_sites
from dew.telemetry.instrumentation import hlo_instructions

if not _cache.measures_picks():
    print(json.dumps(None))
    raise SystemExit
variables = {"params": {"wide": {"kernel": jnp.zeros((4096, 12288), jnp.float32)},
                        "narrow": {"kernel": jnp.zeros((1024, 1024), jnp.float32)}}}
measured = measured_fp8_sites(variables, ("wide", "narrow"), 8192)
rng = np.random.default_rng(3)
leaves = [jnp.asarray(value) for value in
          frozen_fp8_leaves(rng.standard_normal((4096, 12288)).astype(np.float32) * 0.02).values()]

def step(x, cotangent, *leaves):
    output, pull = jax.vjp(lambda x: frozen_fp8_product(x, *leaves), x)
    return output, pull(cotangent.astype(output.dtype))[0]

x = jnp.asarray(rng.standard_normal((8192, 4096)), jnp.bfloat16)
cotangent = jnp.asarray(rng.standard_normal((8192, 12288)), jnp.bfloat16)
program = hlo_instructions(jax.jit(step).lower(x, cotangent, *leaves).compile().as_text())
gemms = sum(instruction.target == "__cublas$lt$matmul$f8" for instruction in program.values())
print(json.dumps({"sites": list(measured.frozen_fp8), "measured_on": measured.measured_on,
                  "generation": device_generation(), "fp8_gemms": gemms}))
"""
"""The qualification, run by a process of its own (`fresh`): the suite's deterministic ops keep its
own process from measuring (`dew._cache.keeps_picks`)."""


def a_frozen_sites_products_take_no_fp8_gemm_whose_sum_is_narrower(tmp_path):
    """On a GPU with FP8 tensor cores the frozen product's forward and input gradient compile to no
    cuBLASLt FP8 GEMM, whose running sum on Hopper is narrower than fp32's (`_fp8_rows`), even at the
    wide projection, and the measurement records the sites it took on this generation. The packed
    leaves and the gradient are the step's arguments, as a train state's are. It runs in a process
    without the suite's deterministic ops, as a run that measures does; a GPU shared with other work
    (`READ_ONLY`) measures nothing, fairly, and skips."""
    found = fresh(QUALIFY, cache_dir=tmp_path, flags=keeping_picks())
    if found is None:
        pytest.skip("this GPU is shared with other work (gpu-run -n 0.5), where no process measures")
    assert set(found["sites"]) <= {"wide", "narrow"} and found["measured_on"] == found["generation"]
    assert found["fp8_gemms"] == 0
