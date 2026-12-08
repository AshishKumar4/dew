"""Source-format decoder lifecycles on committed tiny fixtures.

One real Trainer step under LMObjective is exported through Pretrained.save,
reloaded by Dew, and read by the declared Transformers implementation. Tests
enforce source names, layouts, tokenizer assets, numerical bounds and gradient
coverage; tools/decoder_export_reference.py reports per-run measurements.

tools/decoder_export_reference.py owns the pipeline and prints the numbers:

    JAX_PLATFORMS=cpu PYTHONPATH=src python tools/decoder_export_reference.py

Observed on CPU in fp32, every position's argmax equal and the tolerance
1e-4 on logits of magnitude 6, over the trained export:

| family       | source tensors | per-expert | max abs logit difference |
| ------------ | -------------- | ---------- | ------------------------ |
| mixtral      |             41 |         24 |                  2.9e-06 |
| qwen3_moe    |             46 |         12 |                  2.0e-06 |
| glm4_moe     |            103 |         48 |                  2.2e-06 |
| glm_moe_dsa  |            298 |        144 |                  3.8e-06 |
| deepseek_v2  |             48 |         24 |                  3.2e-06 |
| deepseek_v3  |             53 |         24 |                  5.1e-06 |
| deepseek_v32 |             63 |         24 |                  3.4e-06 |
| kimi_k2      |             65 |         36 |                  2.6e-06 |
| kimi_k25     |            100 |         36 |                  2.9e-06 |
| llama4_text  |             45 |          0 |                  4.2e-06 |
| olmo3        |             47 |          0 |                  3.6e-06 |
| qwen3_next   |            195 |         96 |                  1.4e-04 |

Llama 4 ships one fused `experts.gate_up_proj` per routed layer instead of
one tensor per expert, so its export runs the fused path and holds no
indexed binding. transformers' Glm4Moe and GlmMoeDsa have no MTP depth and
ignore those tensors of the GLM checkpoints, so the reference agrees on the
trunk and the depth's own weights are held to account through the dew
reload. OLMo 3 is the dense case, and the one whose rotary differs between
its layer kinds: its fixture carries the released 7B YaRN on the
full-attention layers alone, so the export has to write that per-kind rope
back and not one table for the model. Qwen3-Next ships its prediction layer
as mtp.* tensors transformers ignores on load
(modeling_qwen3_next.py:877), so like GLM's depth it is held to account
through the dew reload and the MTP loss term of the training step; its
larger residue is the delta net layers' fp32 rounding, as Qwen3.5's is
(tests/test_hf_decoder_hybrids.py certifies that step element by element).

glm_moe_dsa and kimi_k25 are also held to the reference's gradients: dew's
gradient of the next-token cross entropy, written into the source layout
through the same bindings the export uses, against the reference's `.grad`
(the per-expert tensors read their slice of the fused parameters).
Observed max scaled error 1.5e-06 over 224 tensors for glm_moe_dsa and
4.5e-07 over 64 for kimi_k25, both at the 1e-4 bound. DeepSeek V4 compares
the actual LMObjective gradients including its executable prediction depth,
covering every source parameter except independently checked no-gradient
selector leaves. Its 361 tensors are bound, including 168 expert tensors;
the reference depth follows the official raw-stream MTPBlock composition.

transformers 5.16.1 registers no `kimi_k2` config, so the tool names the
class Kimi's release points its `auto_map` at, `DeepseekV3ForCausalLM`,
which is also the class transformers itself substitutes where it reads the
name (`Kimi_K25Config.__post_init__`). It registers that class's own
per-expert tensor conversion under the checkpoint's model_type, since
transformers keys the conversion by model_type; without it the release's
one tensor per expert reaches no converter and the loading report names 2
missing and 36 unexpected keys.

kimi_k25 is the Kimi K2.5 repo: the same decoder nested under
`language_model.model.*` inside a vision wrapper, so 35 of its 100 tensors
are the tower and the projector, which this has no counterpart for. They
are retained by name at load and written back byte for byte, and the
reference is `Kimi_K25ForConditionalGeneration` on input_ids alone, which
is that wrapper's text half. Media placeholder ids follow its token-zero
embedding rule; no vision or projector computation is claimed.

The tiny checkpoints carry no tokenizer, so the tokenizer half of an export
is exercised on a copy of one with the committed byte-level BPE beside it.

Fused and per-expert layouts exercise their respective inverse mappings.
Prediction tensors omitted by upstream trunk classes are checked separately,
not treated as evidence of an executed upstream prediction layer. Gradient
scope is stated by each gate. Released-scale and tied-selector behavior are
not established by the tiny untied-cutoff fixtures.
"""

import builtins
import dataclasses
import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import ml_dtypes
import numpy as np
import pytest
from lane_environment import outside_suite
from interop_support import assert_restores, clearing_selections, reference_read, token_draw
from model_support import (
    attending,
    cached_round_trips,
    encoded_form,
    flat_tree,
    prediction_logits,
    streamed_export,
)
from process_support import raised
from reference_error import (
    FACTOR,
    ORDERS,
    as_given,
    assert_as_exact,
    assert_as_exact_over_orders,
    assert_computes_the_oracle,
    distance,
    widened,
    within,
)
from residual_orders import model_axes, orders, permuted, residual_width

from dew.interop import Pretrained, PretrainedDecoder
from dew.interop.safetensors_io import save_hf_layout
from dew.interop.sources import load_shards
from dew.registry import ModelConfig
from tools import decoder_export_reference as tool

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "hf"
LOGITS = 1e-4
"""Cross-framework fp32 parity, relative to the logit scale: the two forwards
sum in different orders, and that noise grows with the logits. Absolute,
the same bound fails the untrained qwen3_next fixture (1.18e-4 at max
|logit| 6.4) with identical code on either side of an unrelated change."""
# The families whose checkpoint names one tensor per expert, which the load
# stacks and the export slices back apart, one of each naming. Llama 4 fuses
# its experts instead and is covered by every other case here.
INDEXED = ("mixtral", "deepseek_v3", "deepseek_v4", "qwen3_next", "glm5_next")


CASES = {case.name: case for case in tool.CASES}
EXPORTED = ("mixtral", "glm_moe_dsa", "deepseek_v3", "deepseek_v4", "kimi_k25", "qwen3_next", "glm5_next",
            "llama4_text", "gpt_neox", "mamba2", "opt")
"""The families each round-trip claim is held on, one of each layout an export writes back: per-expert
tensors (Mixtral's), latent attention with routed experts (DeepSeek V3's), sparse attention (GLM DSA's),
compressed attention (DeepSeek V4's), Kimi's, a gated delta net hybrid (Qwen3-Next's), GLM-5's prediction
depths, fused experts (Llama 4's), a dense decoder of each attention layout (GPT-NeoX's, OPT's) and a state
space model (Mamba 2's)."""
BALANCED = ("deepseek_v3", "deepseek_v4", "kimi_k25", "glm5_next")
"""The balanced families the bias's movement is held on: every balanced family went red at once (one event),
so one of each router a balance moves (DeepSeek V3's, V4's, Kimi's, GLM-5's)."""
assert all(CASES[name].balance_rate is not None for name in BALANCED)
# GLM-4 and GLM DSA ship embedding/head copies; GLM-5.3-Flash and Qwen do not.
COPIED_MTP = ("glm4_moe", "glm_moe_dsa")
# The families whose training claim is held to the reference's gradients
# too: dew's gradient of the next-token cross entropy, written back into
# the source's tensor layout, against the reference's `.grad`.
GRADIENTS = ("glm_moe_dsa", "deepseek_v4", "kimi_k25", "qwen3_next", "glm5_next")
# Every case runs each train since the export checks compile Dew's forward (ledgers 2182, 2278): GLM-5's
# released standalone export, 173 s in train 279's CI before, is 99 s on armada at 7f18417b3 after; the
# gradients and the cases reading GLM-5 Next's round trip 41-55 s.


EXPORT_SEEDS = {"mixtral": 8, "qwen3_moe": 8, "glm4_moe": 8, "glm_moe_dsa": 32, "deepseek_v2": 8,
                "deepseek_v3": 8, "deepseek_v32": 8, "deepseek_v4": 32, "kimi_k2": 8, "kimi_k25": 8,
                "llama4_text": 8, "olmo3": 8, "opt": 8, "gpt_neox": 8, "mamba2": 8, "glm5_next": 16}
"""Each family's check-1 seeds over its trained export's logits (`export_logits_site`), the fewest whose
verdict resolves, paired with Dew's arm (`reference_error.seeds_for`, armada's CPU, 2026-11-20)."""


def export_logits_site(trip, label: str):
    """Check 1's site of a trained export's logits (row 1305: it held one draw, the fixture's own ids): Dew's
    forward over the trained weights, and transformers' over the exported files (`interop_support
    .reference_read`), on ids drawn in the fixture's own range (`token_draw`: 23 to 246, clear of every
    family's special and media placeholder ids, whose rules the two implementations read apart), redrawn
    where a selection would break apart between the runs (`clearing_selections`: a mixture's routing, a
    lightning indexer's top-k); the truth transformers in float64 over the same files. Its arms, draw and
    truth, as `assert_as_exact` and `seeds_for` take them."""
    forward = jax.jit(trip.source.model.apply)
    ids = np.asarray(trip.ids)
    drawn = token_draw(0xDE0, int(ids.max()) + 1, ids.shape, low=int(ids.min()))
    return (as_given(lambda tokens: np.asarray(forward(trip.trained, tokens), np.float64)),
            reference_read(trip.case, trip.export, wide=False),
            clearing_selections(trip.reloaded, drawn, label),
            reference_read(trip.case, trip.export, wide=True))


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    return tmp_path_factory.mktemp("decoder-export")


@pytest.fixture(scope="module")
def trips(workspace):
    """Each family trained and exported once, shared by every case here.

    A second training step over the same checkpoint would buy nothing, and
    the family-specific claims read the same round trip the parameterized
    ones do.
    """
    return cached_round_trips(tool.round_trip, CASES, workspace)


@pytest.fixture(params=EXPORTED, ids=EXPORTED)
def trip(request, trips):
    return trips(request.param)


@pytest.fixture(params=INDEXED, ids=INDEXED)
def indexed(request, trips):
    """A family whose checkpoint holds one tensor per expert, with them."""
    found = trips(request.param)
    bindings = [layout for layout in found.source.weight_layouts
                if layout.expert_index is not None]
    assert bindings, f"{request.param} binds no per-expert tensor"
    return found, bindings


@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
def test_every_source_tensor_is_bound_or_retained_and_written_back(trip):
    """No tensor of the checkpoint disappears on the way out: each one is
    either bound to a leaf or retained by name, and the export holds the
    same table the source did. GPT-NeoX binds no layout: the decoder
    export's encoder writes its whole table, which the last half holds."""
    bound = [layout.name for layout in trip.source.weight_layouts]
    retained = set(trip.source.retained_tensors)

    if trip.case.name != "gpt_neox":
        assert len(bound) == len(set(bound)), "a source tensor is bound twice"
        assert not retained & set(bound), "a tensor is both bound and retained"
        assert set(bound) | retained == set(trip.source_tensors)
    assert set(trip.exported_tensors) == set(trip.source_tensors)
    for name, tensor in trip.source_tensors.items():
        assert trip.exported_tensors[name].shape == tensor.shape, name
        if name in retained or name.endswith('.tid2eid'):
            np.testing.assert_array_equal(trip.exported_tensors[name], tensor, err_msg=name)
            assert trip.exported_tensors[name].dtype == tensor.dtype, name


@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
def test_the_trained_export_reloads_leaf_for_leaf_and_recomputes_the_logits(trip):
    """`Pretrained.load` reads the export back into the same model with the
    trained values bit for bit, so it computes the same logits."""
    assert_restores(trip.source.model, trip.trained, trip.reloaded, trip.ids)


@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
def test_transformers_reads_the_trained_export(trip, tmp_path):
    """The export is a checkpoint the reference implementation loads with a
    clean report (`tool.reference_model`), and Dew's trained logits are as
    exact as transformers' own over the exported files: tests/reference_error.py's
    rule, against transformers in float64 over the same files. A case with
    `orders` is held over ORDERS residual orders of the trained weights, each
    exported and read by transformers, after checking in float64 that an
    order computes the same logits."""
    directory = FIXTURES / trip.case.fixture
    assert json.loads((trip.export / "config.json").read_text()) == json.loads(
        (directory / "config.json").read_text())
    source_file = directory / "generation_config.json"
    exported_file = trip.export / "generation_config.json"
    expected = json.loads(source_file.read_text()) if source_file.exists() else {}
    actual = json.loads(exported_file.read_text()) if exported_file.exists() else {}
    assert actual == expected
    label = f"{trip.case.name} logits"
    if not trip.case.orders:
        ours, theirs, draw, truth = export_logits_site(trip, label)
        assert_as_exact(ours, theirs, draw, label, seeds=EXPORT_SEEDS[trip.case.name], truth_fn=truth)
        return
    forward = jax.jit(trip.source.model.apply)  # one compile for every order
    mine, theirs = [], [distance(trip.theirs, trip.truth)]
    axes = model_axes(trip.source.model)
    for k, order in enumerate(orders(residual_width(trip.trained, axes), ORDERS, tool.SEED)):
        variables, export = permuted(trip.trained, order, axes), tmp_path / str(k)
        mine.append(distance(np.asarray(forward(variables, trip.ids)), trip.truth))
        if k == 0:
            continue
        trip.source.save(export, variables=variables)
        theirs.append(distance(tool.reference_logits(trip.case, export, trip.ids), trip.truth))
        if k == 1:
            model = trip.source.model
            roundings = model.num_layers * (model.emb_features + trip.ids.shape[1]) + model.emb_features
            assert_computes_the_oracle(tool.reference_logits(trip.case, export, trip.ids, wide=True),
                                       trip.truth, f"{label} in order 1", roundings=roundings)
    assert_as_exact_over_orders(mine, theirs, label)


def test_a_bfloat16_source_exports_its_trained_float32_masters(tmp_path):
    """A bfloat16 checkpoint loads into float32 masters, and one training
    step leaves them between bfloat16 values. The export writes each weight
    at its leaf's float32 width, so the reload holds the trained masters bit
    for bit; only the int64 token-to-expert tables keep their stored width."""
    fixture = FIXTURES / "deepseek-v4-tiny"
    directory = tmp_path / "bfloat16"
    save_hf_layout({name: tensor.astype(ml_dtypes.bfloat16) if tensor.dtype == np.float32 else tensor
                    for name, tensor in load_shards(fixture).items()},
                   json.loads((fixture / "config.json").read_text()), directory)
    (directory / "input_ids.npy").write_bytes((fixture / "input_ids.npy").read_bytes())
    source, ids, trained, reloaded = tool.trained_export(
        directory, tmp_path / "export", functools.partial(tool.train, CASES["deepseek_v4"]))

    assert source.weight_layouts, "deepseek_v4 writes its export through the source layout"
    stored = load_shards(directory)
    for name, tensor in load_shards(tmp_path / "export").items():
        assert tensor.dtype == (np.float32 if stored[name].dtype == ml_dtypes.bfloat16
                                else stored[name].dtype), name
    assert_restores(source.model, trained, reloaded, ids)


@attending("reference")
@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
def test_a_rotated_expert_index_writes_a_model_that_disagrees(indexed, tmp_path):
    """`expert_index` decides which slice of a stacked leaf a per-expert
    tensor holds. Rotating every index writes the same tensor table with
    each expert's weights under its neighbour's name, and the model that
    comes back computes something else."""
    trip, bindings = indexed
    mixture = trip.source.model.mixture
    assert mixture is not None
    rotated = tuple(
        dataclasses.replace(layout, expert_index=(layout.expert_index + 1) % mixture.experts)
        if layout.expert_index is not None else layout
        for layout in trip.source.weight_layouts)

    export = tmp_path / "rotated"
    dataclasses.replace(trip.source, weight_layouts=rotated).save(
        export, variables=trip.trained)
    again = Pretrained.load(str(export), dtype="float32")

    assert set(load_shards(export)) == set(trip.source_tensors), (
        "the rotation changed the tensor table, so the difference below is not numerical")
    # The unrotated export's reload, read alike: an export that ignored the rotation would leave the two the
    # same program over the same weights, bit for bit.
    assert not np.array_equal(tool.logits(again, again.variables, trip.ids),
                              tool.logits(trip.reloaded, trip.reloaded.variables, trip.ids)), (
        f"rotating {len(bindings)} experts left the logits as they were")


@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", COPIED_MTP, ids=COPIED_MTP)
def test_the_mtp_copies_carry_the_trained_embedding_and_head(name, trips):
    """GLM's prediction depth ships copies of the trunk's embedding and
    head, which it shares. The export writes the trained weights into both
    names, so a reload still sees a depth that shares them."""
    trip = trips(name)
    exported, source = trip.exported_tensors, trip.source_tensors
    depth = f"model.layers.{trip.source.model.num_layers}"

    for copy, trunk in ((f"{depth}.embed_tokens.weight", "model.embed_tokens.weight"),
                        (f"{depth}.shared_head.head.weight", "lm_head.weight")):
        assert np.array_equal(exported[copy], exported[trunk]), copy
        assert not np.array_equal(exported[copy], source[copy]), f"{copy} still holds the checkpoint's values"


@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", ["glm5_next"])
def test_glm5_next_trained_prediction_depth_reads_its_export(name, trips):
    """The trained depth's logits, compiled (op by op they took 44 s of the test, ledger 3842), read
    as the reference's composition reads the export; keyed by its family, with the other tests reading its
    round trip (`shared_setup`)."""
    trip = trips(name)
    model = trip.source.model
    states, _ = jax.eval_shape(functools.partial(model.apply, method=model.states_and_logits), trip.trained,
                               trip.ids)
    assert states.shape == (*trip.ids.shape, model.emb_features)
    actual = np.asarray(jax.jit(functools.partial(prediction_logits, model))(trip.trained, trip.ids))
    expected = tool.glm5_prediction_logits(trip.case, trip.export, trip.ids)
    np.testing.assert_array_equal(actual.argmax(-1), expected.argmax(-1))
    difference = float(np.max(np.abs(actual - expected)))
    assert difference < LOGITS, f"max |prediction-logit difference| {difference:.3e}"
    projection = f'model.layers.{model.num_layers}.eh_proj.weight'
    assert np.any(trip.exported_tensors[projection] != trip.source_tensors[projection])


@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", GRADIENTS, ids=GRADIENTS)
def test_the_gradients_match_the_reference_implementation(name, trips):
    """Compare all trunk next-token CE gradients by source tensor name.

    This gate does not claim prediction-loss gradient parity for the
    ordinary reference classes, which do not execute those depths; V4 is
    the exception, whose raw-stream depth runs under the actual
    LMObjective loss and whose depth gradients are therefore compared too.
    Selector gradients must be absent in the reference and exactly zero in
    Dew. The helper starts from every non-None upstream gradient and
    enforces the source/layout bijection before reporting errors.

    The gradients are held to the reference's in float64 by the float64
    rule: Dew's deviation from them, entry by entry relative to
    max(1, |truth|) and pooled over every compared tensor, within FACTOR of
    the reference's own. Pooled, one tensor's rounding draw does not decide
    it, and a wrong tensor still adds its whole error: Dew and the reference
    each sit about 6e-5 from float64 on qwen3_next's first conv taps on an
    H100, and 1.05e-4 apart, which a constant bound between the two read as
    a failure, Dew the nearer.
    """
    trip = trips(name)
    errors = tool.gradient_parity(trip)
    mine, theirs = (np.concatenate([pair[side] for pair in errors.values()]) for side in (0, 1))
    assert np.all(np.isfinite(mine)), sorted(tensor for tensor, (ours, _) in errors.items()
                                             if not np.all(np.isfinite(ours)))
    worst = max(errors, key=lambda tensor: float(np.max(np.abs(errors[tensor][0]))))
    assert within(distance(mine, 0), FACTOR * distance(theirs, 0)), (
        f"dew is {distance(mine, 0):.3e} from float64, the reference {distance(theirs, 0):.3e}; "
        f"dew's largest deviation is on {worst}")


@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", BALANCED, ids=BALANCED)
def test_the_balancing_bias_moves_by_its_rate_and_lands_in_the_export(name, trips):
    """The routers' balancing bias is state the step moves, not a
    parameter. It is a sign step of the balance rate, taken in float32 and
    rounded once to the bias's dtype (`routing._updated_bias`), so every
    entry of the exported bias is, bit for bit, where the checkpoint left
    it or that one step away, and some expert's entry has moved."""
    trip = trips(name)
    rate = CASES[name].balance_rate
    assert rate is not None
    biases = [layout.name for layout in trip.source.weight_layouts
              if layout.paths[0][-1] == "e_score_correction_bias"]
    assert biases, f"{name} carries no balancing bias"

    for bias in biases:
        source, exported = trip.source_tensors[bias], trip.exported_tensors[bias]
        assert exported.dtype == source.dtype, bias
        wide = source.astype(np.float32)
        held = [source, *((wide + np.float32(sign) * np.float32(rate)).astype(source.dtype)
                          for sign in (-1, 1))]
        bits = np.dtype(f"u{source.dtype.itemsize}")
        stepped = [np.asarray(candidate).view(bits) == exported.view(bits) for candidate in held]
        assert np.all(np.logical_or.reduce(stepped)), f"{bias} moved by other than one whole rate step"
        assert not np.all(stepped[0]), f"{bias} did not move"


@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", ["deepseek_v4"])
def test_deepseek_v4_trained_mtp_export_matches_reference(name, trips):
    import torch

    from tools.deepseek_v4_reference import load_mtp_reference

    trip = trips(name)
    model = trip.source.model
    # Compiled: op by op the reads took most of the test's Dew side (ledger 3842).
    actual = jax.jit(functools.partial(prediction_logits, model))(trip.trained, trip.ids)
    reference, _ = tool.reference_model(trip.case, trip.export)
    reference.eval()
    reference.set_attn_implementation('eager')
    captured = []

    def capture(module, args, output):
        captured.append(output)

    handle = reference.model.layers[-1].register_forward_hook(capture)
    ids = torch.from_numpy(trip.ids.astype(np.int64))
    # The trained step puts indexer scores on exact ties, which torch's
    # top-k and jax's break differently; the reference runs under Dew's
    # tie rule so the comparison is of the composition, not of the split.
    try:
        with torch.no_grad(), tool.lower_index_ties(reference):
            reference(input_ids=ids, use_cache=False)
    finally:
        handle.remove()
    # The depth's own layer is sliding attention and selects nothing, so
    # the contract scopes the trunk run alone, which is what ties the
    # streams it reads.
    depth = load_mtp_reference(trip.export, reference.config)
    with torch.no_grad():
        expected = depth(reference, captured[0][:, :-1], ids[:, 1:]).numpy()
    np.testing.assert_allclose(actual, expected, atol=LOGITS, rtol=0)
    for projection in ('e_proj', 'h_proj'):
        name = f'mtp.0.{projection}.weight'
        assert np.max(np.abs(trip.exported_tensors[name] - trip.source_tensors[name])) > 0


SYNTHETIC_CHECKPOINT = """
import sys
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
from dew.interop import Pretrained, PretrainedDecoder

source = Pretrained.load(sys.argv[1], dtype="float32")
model = source.model.clone(num_layers=12, layer_types=("full_attention",) * 12, vocab_size=16000,
                           emb_features=1024, num_heads=16, num_kv_heads=8, head_dim=64, mlp_features=3072)
variables = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16),
                         model.init(jax.random.key(0), np.zeros((1, 4), np.int32)))
PretrainedDecoder.from_model(model, variables).save(sys.argv[2])
for asset in Path(sys.argv[1]).glob("tokenizer*"):
    (Path(sys.argv[2]) / asset.name).write_bytes(asset.read_bytes())
"""


def test_a_sharded_export_holds_a_few_shards_on_the_host(tmp_path):
    """A 320 MB bfloat16 decoder written by one process, then loaded onto a
    mesh and saved in 50 MB shards by a fresh one
    (tools/benchmark_streaming_export.py), so no heap the writer freed is
    there for the save to reuse. Each host tensor is built as its shard is
    written, so RSS over the save rises by the shard's tensors, their
    serialized bytes and one transient tensor, four shards at most
    (measured 0.12-0.13 GB); building the whole export first rises by the
    model (0.32 GB on this checkpoint, 0.57 GB of Qwen3-0.6B's 1.11)."""
    measured = streamed_export(SYNTHETIC_CHECKPOINT, FIXTURES / "qwen3-tiny", tmp_path, "50MB")
    assert measured["shards"] > 4
    assert measured["rise_gb"] < 4 * 50e6 / 2**30, measured


def test_a_failed_export_ends_with_its_own_error(tmp_path):
    """tools/benchmark_streaming_export.py samples the host's memory from a thread while it saves: a save
    that fails (its directory here a file) ends the process with the save's error, the sampler stopped with
    it, where the sampler, stopped only after a save that succeeded, kept the process from exiting (row
    1579). The deadline is the test's own, past the tiny checkpoint's seconds."""
    out = tmp_path / "out"
    out.write_text("a file where the export's directory goes\n")
    environment = outside_suite(os.environ)
    run = subprocess.run([sys.executable, str(REPO_ROOT / "tools" / "benchmark_streaming_export.py"),
                          str(FIXTURES / "qwen3-tiny"), "main", str(out)], capture_output=True, text=True,
                         env=environment | {"JAX_PLATFORMS": "cpu", "PYTHONPATH": str(REPO_ROOT / "src")},
                         timeout=300)
    # The save's own error, a file system's (`OSError`), where the out directory is a file.
    errors = [name for name in raised(run) if isinstance(getattr(builtins, name, None), type)
              and issubclass(getattr(builtins, name), OSError)]
    assert errors, run.stderr[-2000:]


@attending("reference")
def test_a_quantized_source_exports_trained_weights_in_its_original_format(tmp_path):
    """The source config describes real FP8 bytes after a training update."""
    import torch
    from safetensors.torch import load_file, save_file

    directory = tmp_path / "fp8"
    source = FIXTURES / "deepseek-v3-tiny"
    tensors = load_shards(source)
    config = json.loads((source / "config.json").read_text())
    scaled = "model.layers.0.self_attn.o_proj.weight"
    rounded = torch.from_numpy(np.array(tensors[scaled], copy=True)).to(
        torch.float8_e4m3fn
    )
    dense_tensors = {**tensors, scaled: rounded.float().numpy()}
    expected_directory = tmp_path / "dequantized"
    save_hf_layout(dense_tensors, config, expected_directory)
    config["quantization_config"] = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "weight_block_size": [128, 128],
    }
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(config))
    packed = {
        name: torch.from_numpy(np.array(value, copy=True))
        for name, value in tensors.items()
    }
    packed[scaled] = rounded
    packed[scaled + "_scale_inv"] = torch.ones((1, 1), dtype=torch.float32)
    save_file(packed, str(directory / "model.safetensors"))
    quantized = Pretrained.load(directory, dtype="float32")
    expected = Pretrained.load(
        expected_directory, dtype="float32"
    )
    ids = np.load(source / "input_ids.npy")
    np.testing.assert_array_equal(
        tool.logits(quantized, quantized.variables, ids),
        tool.logits(expected, expected.variables, ids),
    )
    state = tool.train(CASES["deepseek_v3"], quantized, ids)
    destination = tmp_path / "exported"
    quantized.save(destination, variables=state.variables)
    packed_export = load_file(str(destination / "model.safetensors"))
    assert packed_export[scaled].dtype == torch.float8_e4m3fn
    assert json.loads((destination / "config.json").read_text()) == config
    float_export = {
        name: value.float().numpy()
        for name, value in packed_export.items()
        if name != scaled + "_scale_inv"
    }
    float_export[scaled] = (
        packed_export[scaled].float() * packed_export[scaled + "_scale_inv"][0, 0]
    ).numpy()
    original_quantized = dense_tensors[scaled]
    assert not np.array_equal(float_export[scaled], original_quantized)
    plain_config = {name: value for name, value in config.items() if name != "quantization_config"}
    plain_directory = tmp_path / "decoded-export"
    save_hf_layout(float_export, plain_config, plain_directory)
    decoded = Pretrained.load(plain_directory, dtype="float32")
    reloaded = Pretrained.load(destination, dtype="float32")
    np.testing.assert_array_equal(tool.logits(reloaded, reloaded.variables, ids),
                                  tool.logits(decoded, decoded.variables, ids))
    for layout in quantized.weight_layouts:
        if layout.name != scaled:
            np.testing.assert_array_equal(float_export[layout.name], layout.export(state.variables))
    without_provenance = dataclasses.replace(quantized, quantized={})
    with pytest.raises(ValueError):
        without_provenance.save(tmp_path / "refused", variables=state.variables)


@attending("reference")
def test_mxfp4_source_reexports_the_trained_experts_and_preserves_float_tensors(tmp_path):
    """A GPT OSS source shipped MXFP4 writes its trained experts back as
    blocks and scales the released reader decodes, and every float tensor
    -- biases, router, sinks, embeddings -- as itself."""
    import torch
    from safetensors.numpy import load_file
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    from dew.interop.codecs import MXFP4

    source = FIXTURES / "gpt-oss-tiny"
    tensors = load_file(str(source / "model.safetensors"))
    stems = tuple(name for name in tensors if name.endswith((".experts.gate_up_proj", ".experts.down_proj")))
    packed = encoded_form(MXFP4, tensors, stems)
    config = json.loads((source / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "mxfp4"}
    directory = tmp_path / "source"
    save_hf_layout(packed, config, directory)
    loaded = Pretrained.load(directory, dtype="float32")
    ids = np.load(source / "input_ids.npy")
    state = tool.train(tool.Case("gpt_oss", "gpt-oss-tiny"), loaded, ids)
    destination = tmp_path / "export"
    loaded.save(destination, variables=state.variables)
    emitted = load_file(str(destination / "model.safetensors"))
    assert set(emitted) == set(packed)
    assert json.loads((destination / "config.json").read_text()) == config
    decoded = {name: value for name, value in emitted.items()
               if not name.endswith(("_blocks", "_scales"))}
    for stem in stems:
        decoded[stem] = convert_moe_packed_tensors(
            torch.from_numpy(emitted[stem + "_blocks"]),
            torch.from_numpy(emitted[stem + "_scales"])).float().numpy()
    assert any(not np.array_equal(decoded[layout.name], layout.export(loaded.variables))
               for layout in loaded.weight_layouts if layout.name in stems)
    for layout in loaded.weight_layouts:
        if layout.name not in stems:
            np.testing.assert_array_equal(decoded[layout.name], layout.export(state.variables))
    plain_directory = tmp_path / "decoded"
    plain_config = {name: value for name, value in config.items() if name != "quantization_config"}
    save_hf_layout(decoded, plain_config, plain_directory)
    plain = Pretrained.load(plain_directory, dtype="float32")
    reloaded = Pretrained.load(destination, dtype="float32")
    np.testing.assert_array_equal(tool.logits(plain, plain.variables, ids),
                                  tool.logits(reloaded, reloaded.variables, ids))
    missing = dataclasses.replace(loaded, quantized={})
    with pytest.raises(ValueError):
        missing.save(tmp_path / "missing-provenance", variables=state.variables)


@attending("reference")
def test_diffusion_gemma_source_export_resolves_omitted_embedding_tie_default(tmp_path):
    from shutil import copytree

    from dew.interop.diffusion_gemma import export_weights

    source = copytree(FIXTURES / "diffusion-gemma-workflow", tmp_path / "source")
    config = json.loads((source / "config.json").read_text())
    del config["text_config"]["tie_word_embeddings"]
    (source / "config.json").write_text(json.dumps(config))
    loaded = Pretrained.load(source, dtype="float32")
    destination = tmp_path / "export"
    loaded.save(destination)
    restored = Pretrained.load(destination, dtype="float32")
    for expected, actual in zip(jax.tree.leaves(loaded.variables),
                                jax.tree.leaves(restored.variables), strict=True):
        np.testing.assert_array_equal(actual, expected)
    for stated in (False, None):
        # An explicit null is the reference's own False, not the family's
        # tied default (configuration_utils.py reads the key it is given).
        disagreeing = {**config, "text_config": {**config["text_config"],
                                                 "tie_word_embeddings": stated}}
        with pytest.raises(ValueError):
            export_weights(loaded.model, loaded.variables, disagreeing)


def glm5_native_export_case(variant):
    import jax.numpy as jnp
    from flax.core import unfreeze

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.dsa_kpool import KPoolSparseAttentionMixer
    from dew.nn.kda import KimiDeltaAttentionMixer

    source = Pretrained.load(FIXTURES / "glm5-next-tiny", dtype="float32")
    model, variables = source.model, unfreeze(dict(source.variables))
    assert isinstance(model, CausalTransformer)
    params = variables["params"]
    if variant == "native_geometry":
        assert model.kinds is not None
        kinds = dict(model.kinds)
        linear, sparse = kinds["linear_attention"].mixer, kinds["full_attention"].mixer
        assert isinstance(linear, KimiDeltaAttentionMixer) and isinstance(sparse, KPoolSparseAttentionMixer)
        kinds["linear_attention"] = dataclasses.replace(
            kinds["linear_attention"], mixer=dataclasses.replace(linear, linear_lower_bound=None))
        kinds["full_attention"] = dataclasses.replace(
            kinds["full_attention"], mixer=dataclasses.replace(
                sparse, index_kpool=3, index_topk=6, index_kpool_always_select_tail=False))
        assert model.mixture is not None
        model = model.clone(
            kinds=kinds,
            tie_embeddings=True,
            index_share_for_mtp_iteration=False,
            mixture=dataclasses.replace(model.mixture, layers=(1, 3, 4), norm_topk_prob=False),
        )
        del params["lm_head"]
        params["layers_1"]["mlp"] = jax.tree.map(lambda leaf: leaf, params["layers_4"]["mlp"])
        variables["moe"]["layers_1"] = jax.tree.map(lambda leaf: leaf, variables["moe"]["layers_4"])
        for block in (params["layers_3"], params["mtp_0"]["block"]):
            indexer = block["self_attn"]["indexer"]
            ape = indexer["index_kpool_compress_ape"]
            indexer["index_kpool_compress_ape"] = jnp.concatenate([ape, ape[:1]], axis=0)
    elif variant == "dense":
        model = model.clone(mixture=None, num_nextn_predict_layers=0, index_share_for_mtp_iteration=False)
        for index in (3, 4):
            params[f"layers_{index}"]["mlp"] = jax.tree.map(lambda leaf: leaf, params["layers_0"]["mlp"])
        del params["mtp_0"]
        del variables["moe"]
    params["norm"]["scale"] = params["norm"]["scale"] * jnp.float32(1.125)
    for index in range(model.num_layers):
        for site in ("attn_hc", "ffn_hc"):
            params[f"layers_{index}"][site]["scale"] = (
                params[f"layers_{index}"][site]["scale"] * jnp.float32(0.8) + jnp.float32(0.1))
    if model.num_nextn_predict_layers:
        params["mtp_0"]["final_norm"]["scale"] = params["mtp_0"]["final_norm"]["scale"] * jnp.float32(1.25)
    if "moe" in variables:
        variables["moe"] = jax.tree.map(
            lambda leaf: leaf + jnp.linspace(-0.01, 0.01, leaf.size, dtype=leaf.dtype).reshape(leaf.shape),
            variables["moe"])
    ids = np.load(FIXTURES / "glm5-next-tiny" / "input_ids.npy")
    return model, variables, ids


def glm5_exported(variant: str, directory: Path):
    """`variant`'s GLM-5 decoder (`glm5_native_export_case`), its variables and ids, written standalone to
    `directory` with its caches' collections (`PretrainedDecoder.from_model`) and loaded back."""

    model, variables, ids = glm5_native_export_case(variant)
    cache = model.apply(variables, ids.shape[0], method="init_cache", mutable=["cache"])[1]
    if model.num_nextn_predict_layers:
        cache = model.apply({**variables, **cache}, ids.shape[0], method="init_mtp_cache",
                            mutable=["cache"])[1]
    PretrainedDecoder.from_model(model, {**variables, **cache}).save(directory)
    return model, variables, ids, Pretrained.load(directory, dtype="float32")


GLM5_EXPORT_SEEDS = {"released": 16, "native_geometry": 8, "dense": 16}
"""Each standalone GLM-5 export's declared draws of ids for transformers' read of it (check 1), sized by
`seeds_for` paired with Dew's logits on an AMD host."""


@pytest.fixture(scope="module")
@attending("reference")
def glm5_exports(workspace):
    """Each GLM-5 variant written standalone once (`glm5_exported`) and its directory, shared by the tests
    reading it, which a group keyed by the variant holds together (`shared_setup`)."""
    made = {}

    def exported(variant: str):
        if variant not in made:
            directory = workspace / f"glm5-{variant}"
            made[variant] = (*glm5_exported(variant, directory), directory)
        return made[variant]
    return exported


@attending("reference")
@pytest.mark.shared_setup("glm5_standalone", by=r"[a-z_]+")
@pytest.mark.parametrize("variant", ["released", "native_geometry", "dense"])
def test_standalone_glm5_export_preserves_native_and_source_computation(variant, glm5_exports):
    """A GLM-5 decoder written standalone reloads to its own logits and leaves, bit for bit (the same
    program over the same weights), and transformers' read of the export is on par with its logits over
    drawn ids (check 1, transformers in float64 the truth); its prediction depths' logits and drafts are
    the next tests', apart so each fits its group (ledger 4287), the variant's export written once for the
    three (`glm5_exports`)."""
    import jax.numpy as jnp

    model, variables, ids, restored, directory = glm5_exports(variant)
    forward = jax.jit(model.apply)
    expected = np.asarray(forward(variables, jnp.asarray(ids)))
    actual = np.asarray(jax.jit(restored.model.apply)(restored.variables, jnp.asarray(ids)))
    np.testing.assert_array_equal(actual, expected)
    label = f"GLM-5 {variant} export read by transformers"
    drawn = token_draw(0x615, int(ids.max()) + 1, ids.shape, low=int(ids.min()))
    # A routed variant's draws redrawn clear of its routing's ties; the dense one routes nothing to clear.
    draw = drawn if model.mixture is None else clearing_selections(restored, drawn, label)
    assert_as_exact(as_given(lambda tokens: np.asarray(forward(variables, tokens), np.float64)),
                    reference_read(CASES["glm5_next"], directory, wide=False), draw, label,
                    seeds=GLM5_EXPORT_SEEDS[variant],
                    truth_fn=reference_read(CASES["glm5_next"], directory, wide=True))
    written = json.loads((directory / "config.json").read_text())
    assert written["index_share_for_mtp_iteration"] == model.index_share_for_mtp_iteration
    for collection in ("params", "moe"):
        if collection in variables:
            actual_leaves = flat_tree(restored.variables[collection])
            for name, value in flat_tree(variables[collection]).items():
                np.testing.assert_array_equal(actual_leaves[name], value)


@attending("reference")
@pytest.mark.shared_setup("glm5_standalone", by=r"[a-z_]+")
@pytest.mark.parametrize("variant", ["released", "native_geometry"])
def test_a_standalone_glm5_exports_prediction_depths_that_draft_as_they_did(variant, glm5_exports):
    """A GLM-5 decoder with prediction depths, written standalone: the reload drafts speculatively the
    greedy tokens the original decodes."""
    import jax.numpy as jnp

    from dew.sampling import Sampling, Speculative, generate

    model, variables, ids, restored, _ = glm5_exports(variant)
    assert model.num_nextn_predict_layers and restored.model.num_nextn_predict_layers
    ordinary = generate(model, variables, jnp.asarray(ids[:, :5]), 4, key=jax.random.key(0),
                        sampling=Sampling(temperature=0)).host()
    speculative = restored.text_generation(sampling=Sampling(temperature=0))(
        ids[:, :5], max_new_tokens=4, key=0,
        sampling=Sampling(temperature=0, strategy=Speculative(block=3))).host()
    np.testing.assert_array_equal(speculative.tokens, ordinary.tokens)
    np.testing.assert_array_equal(speculative.lengths, ordinary.lengths)


GLM5_DEPTH_SEEDS = {"released": 8, "native_geometry": 16}
"""Check 1's declared seeds for a standalone GLM-5 export's depth logits against transformers', each
variant's, sized by `seeds_for` (armada's CPU, 2026-12-04)."""


@attending("reference")
@pytest.mark.shared_setup("glm5_standalone", by=r"[a-z_]+")
@pytest.mark.parametrize("variant", ["released", "native_geometry"])
def test_a_standalone_glm5_exports_prediction_depths_whose_logits_are_its_own(variant, glm5_exports):
    """A GLM-5 decoder with prediction depths (the dense variant has none), written standalone: its reload is
    the decoder bit for bit, depth logits and all (`interop_support.assert_restores`), and transformers'
    depth logits over the export are on par with Dew's over drawn ids, check 1 from the depths' float64
    logits; that the reload drafts as the original decodes is the test beside it (row 7452)."""
    import jax.numpy as jnp

    model, variables, ids, restored, directory = glm5_exports(variant)
    assert model.num_nextn_predict_layers and restored.model.num_nextn_predict_layers
    assert_restores(model, variables, restored, ids)
    # Each forward compiled once, as a user runs it, not op by op.
    depths = jax.jit(functools.partial(prediction_logits, model))
    np.testing.assert_array_equal(
        np.asarray(jax.jit(functools.partial(prediction_logits, restored.model))(restored.variables,
                                                                                 jnp.asarray(ids))),
        np.asarray(depths(variables, jnp.asarray(ids))))
    with jax.enable_x64(new_val=True):
        wide = ModelConfig.from_model(model).with_dtype("float64").build()
        wide_depths, wide_variables = jax.jit(functools.partial(prediction_logits, wide)), widened(variables)

    def truth(tokens):
        with jax.enable_x64(new_val=True):
            return np.asarray(wide_depths(wide_variables, jnp.asarray(tokens)))

    drawn = token_draw(0x7452, int(ids.max()) + 1, ids.shape, low=int(ids.min()))
    assert_as_exact(as_given(lambda tokens: np.asarray(depths(variables, jnp.asarray(tokens)), np.float64)),
                    as_given(lambda tokens: np.asarray(tool.glm5_prediction_logits(CASES["glm5_next"],
                                                                                   directory, tokens))),
                    drawn, f"{variant}'s depth logits against transformers'", seeds=GLM5_DEPTH_SEEDS[variant],
                    truth_fn=as_given(truth))
