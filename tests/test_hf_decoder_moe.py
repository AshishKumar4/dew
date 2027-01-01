"""Hugging Face decoders with routed experts or latent attention: GPT OSS,
DeepSeek V2/V4, Kimi K2 and K2.5, GLM 4.5 and GLM-5, Llama 4 and Gemma 4's
routed size, each against transformers' logits (see test_hf_decoders).
"""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from flax.traverse_util import flatten_dict
from interop_support import clearing_selections, fixture_ids, transformers_arms, transformers_model
from model_support import attending, flat_tree, predicted, prediction_logits, unrolled
from one_draw import assert_as_exact_as_the_reference
from reference_error import as_given, assert_as_exact, assert_moves, recording
from test_hf_decoders import causal_logits, fixture_config

from dew.interop import Pretrained, PretrainedDecoder
from dew.interop.codecs import dequantize_mxfp4, quantize_mxfp4
from dew.interop.hf_decoders import translate_config
from dew.quantization import packed_values

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hf"


# --------------------------------------------------------------------------
# GPT OSS: attention sinks, biased interleaved experts, YaRN over GQA
# --------------------------------------------------------------------------

GPT_OSS = FIXTURES / "gpt-oss-tiny"

GPT_OSS_SEEDS = 8
"""GPT OSS's declared draws of ids against transformers' logits (check 1), sized by `seeds_for` paired with
Dew's logits on the CPU."""


@attending("xla")
def test_gpt_oss_logits_match_the_reference_implementation():
    """fp32 parity through xla sink attention: Dew's logits over drawn ids in the fixture's shape are on par
    with transformers' run in the test, against its float64 twin (check 1)."""
    pretrained = Pretrained.load(str(GPT_OSS), dtype="float32")
    model, variables = pretrained.model, pretrained.variables
    forward = jax.jit(model.apply)
    theirs, truth = transformers_arms(transformers_model(GPT_OSS), causal_logits)
    assert_as_exact(lambda ids: forward(variables, ids), theirs, fixture_ids(GPT_OSS), "GPT OSS's logits",
                    seeds=GPT_OSS_SEEDS, truth_fn=truth)
    flat = flat_tree(variables["params"])
    assert flat["layers_0.self_attn.sinks"].shape == (4,)
    assert flat["layers_1.mlp.experts.gate_up_proj_bias"].shape == (4, 128)


PACKED_CONFIG = {**fixture_config("gpt-oss-tiny"), "hidden_size": 256, "intermediate_size": 256,
                 "num_attention_heads": 4, "head_dim": 64, "quantization_config": {"quant_method": "mxfp4"}}
"""A GPT-OSS whose experts are whole NVFP4 stages deep (256, `formats.NVFP4_STAGE`), the packed products'
own step."""


def _mxfp4_gpt_oss(directory: Path, config: dict = PACKED_CONFIG) -> Path:
    """A GPT-OSS checkpoint in the released MXFP4 layout under `directory`, `config`'s geometry, its weights
    a draw of the model exported (`PretrainedDecoder.save`) and its experts packed by the released encoder
    (`quantize_mxfp4`)."""
    from safetensors.numpy import load_file, save_file

    dense = {key: value for key, value in config.items() if key != "quantization_config"}
    model = translate_config(dense).value
    variables = nn.unbox(model.init(jax.random.key(0), np.zeros((1, 4), np.int32)))
    PretrainedDecoder.from_model(model, variables).save(directory / "dense")
    packed = {}
    for name, tensor in load_file(str(directory / "dense" / "model.safetensors")).items():
        if name.endswith(("gate_up_proj", "down_proj")):
            blocks, scales = (np.asarray(part) for part in quantize_mxfp4(jnp.asarray(tensor)))
            packed[name + "_blocks"], packed[name + "_scales"] = blocks, scales
        else:
            packed[name] = tensor
    (directory / "mxfp4").mkdir()
    save_file(packed, str(directory / "mxfp4" / "model.safetensors"))
    (directory / "mxfp4" / "config.json").write_text(json.dumps(config))
    return directory / "mxfp4"


def decoded_in_float64(source):
    """The logits of the GPT-OSS at `source` loaded with its experts decoded, computed in float64 over the
    stored values (each MXFP4 value exact in float32, as the packed bank holds it): the truth of a packed
    or decoded load's."""
    from arm_arithmetic import float64_held
    from model_support import float64_twin

    loaded = Pretrained.load(str(source), dtype="float32")
    model, variables = float64_twin(loaded.model), float64_held(loaded.variables)
    return jax.jit(lambda tokens: model.apply(variables, tokens))


@attending("xla")
def test_an_mxfp4_gpt_oss_served_packed_is_on_par_with_it_decoded(tmp_path):
    """An MXFP4 GPT-OSS loaded with its experts packed (`Pretrained.load`'s `packed_weights`, row 4516):
    each expert matrix an NVFP4 bank in the `QUANTIZATION` collection, no parameter beside it, holding
    exactly the values the dequantizing load decodes; its logits on par with that load's, both bf16 with
    the stored weights' own dtype (check 1, truth the decoded load in float64); and its export the source's
    MXFP4 values."""
    from dew.nn.kernels.formats import NvFp4
    from dew.quantization import QUANTIZATION

    source = _mxfp4_gpt_oss(tmp_path)
    packed, decoded = (Pretrained.load(str(source), dtype="bfloat16", param_dtype="auto",
                                       packed_weights=served)
                       for served in (True, False))
    banks = {".".join(path): bank for path, bank in flatten_dict(
        dict(packed.variables[QUANTIZATION]), is_leaf=lambda _, leaf: isinstance(leaf, NvFp4)).items()}
    assert sorted(banks) == sorted(path for path in flat_tree(decoded.variables["params"])
                                   if path.endswith(("gate_up_proj", "down_proj")))
    params = flat_tree(packed.variables["params"])
    for path, bank in banks.items():
        assert isinstance(bank, NvFp4) and path not in params
        values = np.asarray(packed_values(bank), np.float32)
        held = flat_tree(decoded.variables["params"])[path]
        np.testing.assert_array_equal(values, np.asarray(held, np.float32))

    def draw(seed: int):
        return (jax.random.randint(jax.random.key(seed), (2, 8), 0, PACKED_CONFIG["vocab_size"]),)

    def logits(loaded):
        return jax.jit(lambda tokens: loaded.model.apply(loaded.variables, tokens))

    assert_as_exact(logits(packed), logits(decoded), draw, "packed GPT-OSS experts", seeds=8,
                    truth_fn=decoded_in_float64(source))
    from safetensors.numpy import load_file

    stored = load_file(str(source / "model.safetensors"))
    exported = packed.export()
    # The released encoder takes a group's scale from its largest value, which a group whose codes reach
    # half the format's largest alone states at half the stored scale: its values, not its bytes.
    for stem in {name.removesuffix("_blocks") for name in stored if name.endswith("_blocks")}:
        np.testing.assert_array_equal(
            np.asarray(dequantize_mxfp4(exported[stem + "_blocks"], exported[stem + "_scales"])),
            np.asarray(dequantize_mxfp4(stored[stem + "_blocks"], stored[stem + "_scales"])))


def _spread_powers(source: Path, *, all_banks: bool = True) -> None:
    """Give two nonzero groups of an expert incompatible exponents."""
    from safetensors.numpy import load_file, save_file

    path = source / "model.safetensors"
    tensors = load_file(str(path))
    for name in sorted(tensors):
        if name.endswith("_blocks"):
            blocks = tensors[name].copy()
            scales = tensors[name.removesuffix("_blocks") + "_scales"].copy()
            blocks[0, 0, :2] = 0x22
            scales[0, 0, :2] = [118, 136]
            tensors[name] = blocks
            tensors[name.removesuffix("_blocks") + "_scales"] = scales
            if not all_banks:
                break
    save_file(tensors, str(path))


@attending("xla")
@pytest.mark.mesh(devices=2)
def test_an_mxfp4_gpt_oss_packed_on_a_mesh_places_each_bank_by_its_experts_axis(tmp_path):
    """An MXFP4 GPT-OSS loaded packed onto a mesh whose expert axis takes two devices (`packed_weights`
    with `mesh`): each bank's three leaves placed by its dense matrix's axes as the bank lays them out
    (`served_weights.expert_leaf_axes`), its words, block scales and tensor scales sharded on the expert
    axis as the dense matrix's experts are, and its logits on par with the unplaced packed load's
    (check 1)."""
    from dew.distributed.placement import Layout, MeshSpec
    from dew.nn.kernels.formats import NvFp4
    from dew.quantization import QUANTIZATION

    source = _mxfp4_gpt_oss(tmp_path)
    mesh = MeshSpec(expert=2)
    placed = Pretrained.load(str(source), dtype="bfloat16", param_dtype="auto",
                             packed_weights=True, mesh=mesh)
    held = Pretrained.load(str(source), dtype="bfloat16", param_dtype="auto",
                           packed_weights=True)
    dense = Pretrained.load(str(source), dtype="bfloat16", param_dtype="auto",
                            mesh=mesh)
    params = dict(flatten_dict(dict(dense.variables["params"])))
    banks = flatten_dict(dict(placed.variables[QUANTIZATION]),
                         is_leaf=lambda _, leaf: isinstance(leaf, NvFp4))
    sharded = 0
    for path, bank in banks.items():
        experts = params[path].sharding.spec[0]
        assert experts is not None
        for leaf in (bank.words, bank.scales, bank.scale):
            # A leaf under the layout's least sharded size stays whole, as a dense one does
            # (`Layout.min_shard`): the gate-up banks' words are past it.
            first = None if leaf.size < Layout().min_shard else experts
            assert (tuple(leaf.sharding.spec) or (None,))[0] == first, (path, leaf.shape, leaf.sharding)
            sharded += first is not None
    assert sharded

    def draw(seed: int):
        return (jax.random.randint(jax.random.key(seed), (2, 8), 0, PACKED_CONFIG["vocab_size"]),)

    def logits(loaded):
        return jax.jit(lambda tokens: loaded.model.apply(loaded.variables, tokens))

    assert_as_exact(logits(placed), logits(held), draw, "placed packed GPT-OSS", seeds=8,
                    truth_fn=decoded_in_float64(source))


@attending("xla")
@pytest.mark.usefixtures("scanned_stacks")
def test_an_mxfp4_gpt_oss_scanned_packed_is_its_unscanned_packed_load():
    """An MXFP4 GPT-OSS loaded packed with its layers scanned (`packed_weights`, row 4861): the scan stacks
    each bank's three leaves as it stacks a dense matrix and slices a layer's back, so its logits and their
    gradient are the same load's run a layer at a time (`unrolled`) bit for bit."""
    import tempfile

    source = _mxfp4_gpt_oss(Path(tempfile.mkdtemp()))
    scanned = plain = Pretrained.load(str(source), dtype="bfloat16", packed_weights=True)
    tokens = jax.random.randint(jax.random.key(0), (2, 8), 0, PACKED_CONFIG["vocab_size"])

    def loss(loaded):
        return jax.jit(jax.value_and_grad(
            lambda params: jnp.sum(loaded.model.apply({**loaded.variables, "params": params}, tokens) ** 2)))(
                loaded.variables["params"])

    # A scan is how the model runs, its stored tree the same.
    (scanned_loss, scanned_grad), (plain_loss, plain_grad) = loss(scanned), unrolled(loss)(plain)
    np.testing.assert_array_equal(np.asarray(scanned_loss), np.asarray(plain_loss))
    jax.tree.map(lambda left, right: np.testing.assert_array_equal(np.asarray(left), np.asarray(right)),
                 scanned_grad, plain_grad)


def _packed_run(source: Path, directory: Path, steps: int):
    """A run of `steps` steps of the MXFP4 GPT-OSS at `source` served packed (`packed_weights`), its
    parameters trained by Adam around its frozen banks, each step checkpointed, and the state it ends with."""
    import optax

    from dew.checkpoints import Checkpoints
    from dew.data import Loading, Memory
    from dew.data.compile import compile
    from dew.distributed.placement import Layout, MeshSpec
    from dew.inference.tasks import ResumedStep, saved_model
    from dew.nn.kernels.formats import NvFp4
    from dew.objectives.lm import LMObjective
    from dew.quantization import QUANTIZATION
    from dew.training import Trainer

    checkpoints = Checkpoints(str(directory), keep=3)
    with checkpoints:
        resumed = ResumedStep.of(checkpoints, str(directory))
    if resumed is None:
        loaded = Pretrained.load(str(source), dtype="bfloat16", packed_weights=True)
        model, variables = loaded.model, loaded.variables
    else:
        model, variables = saved_model(resumed.run.record, None).build(), resumed.shapes
        from dew.inference.banks import CheckpointBanks
        from dew.quantization import decoded_packed

        layout = Layout(min_shard=1, tolerance=1.0)
        mesh = MeshSpec(expert=2).build(jax.devices()[:2])
        host = resumed.run.variables(ema=False, on_host=True)
        assert jax.tree.structure(host) == jax.tree.structure(variables)
        with checkpoints:
            raw, _ = checkpoints.restore()
            jax.tree.map(np.testing.assert_array_equal, host, raw["variables"])
            omitted = next(iter(host[QUANTIZATION]))
            partial = checkpoints.variables(ema=False, on_host=True, unread=((QUANTIZATION, omitted),))
            assert set(partial.get(QUANTIZATION, {})) == set(host[QUANTIZATION]) - {omitted}
        placed = resumed.run.variables(ema=False, mesh=MeshSpec(fsdp=2).build(jax.devices()[:2]),
                                       layout=layout)
        jax.tree.map(np.testing.assert_array_equal, host, placed)
        packed_host = Layout(host_parameters=("quantization/layers_*",), min_shard=1, tolerance=1.0)
        offloaded = CheckpointBanks(str(directory)).place(model, mesh=mesh, layout=packed_host)
        assert {leaf.sharding.memory_kind for leaf in jax.tree.leaves(offloaded[QUANTIZATION])} == {
            "pinned_host"}
        assert all(leaf.sharding.memory_kind == "device" for leaf in jax.tree.leaves(offloaded["params"]))
        for values in (resumed.run.variables(ema=False, mesh=mesh, layout=layout), offloaded):
            leaves = jax.tree.leaves(values[QUANTIZATION], is_leaf=lambda x: isinstance(x, NvFp4))
            assert any(isinstance(bank, NvFp4) for bank in leaves)
            for bank in leaves:
                if isinstance(bank, NvFp4):
                    words = bank.words
                    assert isinstance(words, jax.Array)
                    assert words.addressable_shards[0].data.shape[-3] * 2 == words.shape[-3]
        wide = Pretrained.from_saved(resumed.run, dtype="float32", ema=False)
        decoded = decoded_packed(host)
        jax.tree.map(np.testing.assert_array_equal, wide.variables, decoded)
        from dew.nn.backbones.layer_names import StoredRow, stored_layers

        scales = Layout(host_parameters=("quantization/layers_*/scales",), min_shard=1, tolerance=1.0)
        dense = CheckpointBanks(str(directory)).place(wide.model, mesh=mesh, layout=scales)
        served = stored_layers(wide.model, dense, banks=True)
        for path, leaf in jax.tree_util.tree_leaves_with_path(host[QUANTIZATION],
                                                               is_leaf=lambda x: isinstance(x, NvFp4)):
            if isinstance(leaf, NvFp4):
                logical = served["params"]
                for key in path:
                    logical = logical[key.key]
                bank = logical.bank if isinstance(logical, StoredRow) else logical
                assert bank.sharding.memory_kind == "pinned_host"
                assert bank.addressable_shards[0].data.shape[-3] * 2 == bank.shape[-3]
        jax.tree.map(np.testing.assert_array_equal, served, decoded)
    objective = LMObjective(model, seq_len=8, ema_decay=None, variables=variables)
    rows = [{"text": (np.arange(9, dtype=np.int32) + index) % PACKED_CONFIG["vocab_size"]}
            for index in range(16)]
    batches = compile(Memory(rows).shuffle(0).repeat().batch(8), read="memory",
                      loading=Loading(workers=0, threads=1, read_buffer=1))
    state = Trainer(objective, optax.adam(1e-3), key=0, checkpoints=checkpoints).fit(
        batches, steps=steps, checkpoint_every=1, log_every=100)
    checkpoints.wait()
    return state


@attending("xla")
@pytest.mark.mesh(devices=2)
def test_a_resumed_run_over_packed_experts_trains_on_bitwise_as_an_uninterrupted_run(tmp_path):
    """A run over an MXFP4 GPT-OSS served packed: two steps, a resume and a third land where three
    uninterrupted steps do, every leaf of the state bitwise, the banks among them restored as written."""
    source = _mxfp4_gpt_oss(tmp_path)
    _spread_powers(source, all_banks=False)
    whole = _packed_run(source, tmp_path / "whole", 3)
    _packed_run(source, tmp_path / "resumed", 2)
    source.rename(tmp_path / "removed")
    resumed = _packed_run(source, tmp_path / "resumed", 3)
    for left, right in zip(jax.tree.leaves((whole.variables, whole.opt_state)),
                           jax.tree.leaves((resumed.variables, resumed.opt_state)), strict=True):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))


@attending("xla")
@pytest.mark.network
def test_gpt_oss_20b_matches_transformers_on_the_real_weights():
    """The released MXFP4 checkpoint through the loader, its weights in the bf16 the blocks decode to
    (`param_dtype="auto"`, 42 GB on the device, where FP32 master weights would take 84), on the prompt
    the recording read: Dew's bf16 logits as near the float64 truth as transformers' own bf16 forward
    on a GPU, its experts dequantized as Dew's are (the one-draw rule, ledger 1719). Both are recorded
    by tools/gpt_oss_20b_reference.py: the truth holds the released weights in float64, 168 GB, which
    no test process holds."""
    from tools.gpt_oss_20b_reference import FIXTURE, RELEASED

    recorded = recording(FIXTURE)
    ids, reference, truth = (recorded[name] for name in ("input_ids", "reference", "truth"))
    repo, revision = RELEASED
    pretrained = Pretrained.load(repo, dtype="bfloat16", param_dtype="auto",
                                 max_seq_len=int(ids.shape[1]), revision=revision)
    logits = np.asarray(pretrained.model.apply(pretrained.variables, jnp.asarray(ids)), np.float32)[0]
    assert_as_exact_as_the_reference(logits, reference, truth, "GPT OSS 20B logits")


# --------------------------------------------------------------------------
# Kimi K2.5: a vision wrapper whose decoder is Kimi K2's, text half only
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# GLM 4.5: a half rotary over biased GQA, DeepSeek V3 routing, an MTP depth
# --------------------------------------------------------------------------

GLM4_MOE = FIXTURES / "glm4-moe-tiny"


GLM_DEPTH_SEEDS = {"glm4_moe": 8, "glm_moe_dsa": 8}
"""Each GLM depth's declared draws of ids for check 1 against the released composition, sized by `seeds_for`
paired with Dew's depth on an AMD host."""


@attending("reference")
def test_the_glm4_moe_mtp_depth_matches_the_reference_composition():
    """The checkpoint's model.layers.2.* depth loads as mtp_0 with the trunk's routing and is on par with the
    composition the engines running the released weights compute (`glm_depth_site`). Swapping its two norms,
    the order today's from-scratch code had, moves its logits beyond rounding (`assert_moves`)."""
    source, depth_logits, draw, truth = glm_depth_site("glm4_moe", GLM4_MOE, "GLM 4.5's depth",
                                                       experts=(8, 32, 16))
    assert "mtp_0" in source.variables["moe"]

    depth = source.variables["params"]["mtp_0"]
    swapped = {**source.variables, "params": {**source.variables["params"], "mtp_0": {
        **depth, "enorm": depth["hnorm"], "hnorm": depth["enorm"]}}}
    assert_moves(depth_logits(source.variables), depth_logits(swapped), draw,
                 "GLM 4.5's depth, its norms swapped", seeds=GLM_DEPTH_SEEDS["glm4_moe"], truth_fn=truth)


def released_depth(name: str, *, wide: bool = False):
    """The released composition of the first prediction depth of `name`'s fixture (its
    `decoder_export_reference` case, `depth_forward`), in fp32 or, `wide`, in float64, run as given on a
    draw's ids."""
    from tools.decoder_export_reference import CASES, depth_forward

    case = next(case for case in CASES if case.name == name)
    return as_given(depth_forward(case, FIXTURES / case.fixture, wide=wide))


def glm_depth_site(name: str, directory: Path, label: str, *, experts):
    """Check 1 of the first prediction depth of `name`'s checkpoint at `directory`, loaded as `mtp_0` with
    its routed experts' `experts` shape: Dew's depth logits (`prediction_logits`) on par with the released
    composition's (`released_depth`) over ids drawn in the fixture's shape, redrawn where a selection, the
    trunk's or the depth's own, would break apart between the runs (`clearing_selections`), the composition
    in float64 the truth. The source, Dew's depth logits under any variables, the draw and the truth, for
    the caller's own checks of them."""
    source = Pretrained.load(directory, dtype="float32")
    depth = source.variables["params"]["mtp_0"]
    assert set(depth) == {"enorm", "hnorm", "eh_proj", "block", "final_norm"}
    assert depth["block"]["mlp"]["experts"]["gate_proj"]["kernel"].shape == experts

    def depth_logits(variables):
        return lambda ids: prediction_logits(source.model, variables, ids)

    draw = clearing_selections(source, fixture_ids(directory), label, method=predicted)
    truth = released_depth(name, wide=True)
    assert_as_exact(depth_logits(source.variables), released_depth(name), draw, label,
                    seeds=GLM_DEPTH_SEEDS[name], truth_fn=truth)
    return source, depth_logits, draw, truth


# --------------------------------------------------------------------------
# GLM-5 (glm_moe_dsa): V3.2's sparse MLA with an interleaved indexer,
# IndexShare layers and the MTP depth
# --------------------------------------------------------------------------

GLM_MOE_DSA = FIXTURES / "glm-moe-dsa-tiny"


@attending("reference")
def test_the_glm_moe_dsa_mtp_depth_matches_the_reference_composition():
    """The checkpoint's model.layers.8.* depth loads as mtp_0 with its own indexer and the trunk's routing,
    and is on par with the composition the engines running the released weights compute (`glm_depth_site`:
    hf_reference_b's GlmMTP over a GlmMoeDsaDecoderLayer)."""
    glm_depth_site("glm_moe_dsa", GLM_MOE_DSA, "GLM DSA's depth", experts=(8, 32, 12))


# --------------------------------------------------------------------------
# DeepSeek V4: mHC's residual streams over the sliding, compressed sparse
# and heavily compressed kinds, with hash-routed first layers
# --------------------------------------------------------------------------

DEEPSEEK_V4 = FIXTURES / "deepseek-v4-tiny"


DEEPSEEK_V4_MTP_SEEDS = 8
"""The DeepSeek V4 depth's declared draws of ids for check 1 against the released composition, sized by
`seeds_for` paired with Dew's depth on an AMD host."""
DEEPSEEK_V4_MTP_IDS = (8, 16)
"""Each draw's rows of ids and their length: eight of 16, more of each draw's logits than the fixture's two of
12."""


@attending("reference")
def test_deepseek_v4_mtp_matches_released_raw_stream_composition():
    """The depth's logits over the trunk's raw streams, and the same depth decoded in windows through its
    cache, are each on par with the released composition (`decoder_export_reference.depth_forward`) over ids
    drawn clear of the trunk's and the depth's selections (check 1), its float64 run the truth; the depth
    refuses the trunk's normed states."""
    source = Pretrained.load(DEEPSEEK_V4, dtype='float32')
    model = source.model

    # Each call one program (row 11764: called op by op, each layer's every span compiled its own).
    def called(method, **options):
        return jax.jit(lambda variables, *args: model.apply(variables, *args, method=method, **options))

    inputs, mtp_logits = called(model.hidden_and_mtp_inputs), called(model.mtp_logits)
    step = called(model.mtp_step, decode=True, mutable=['cache'])

    def whole(ids):
        return prediction_logits(model, source.variables, ids)

    @as_given
    def windowed(ids):
        ids = jnp.asarray(ids)
        streams = inputs(source.variables, ids)[1]
        cache = model.apply(source.variables, ids.shape[0], method=model.init_mtp_cache,
                            mutable=['cache'])[1]['cache']
        start, parts = 0, []
        for size in (3, 1, 5, ids.shape[1] - 10):
            window = streams[:, start:start + size], ids[:, start + 1:start + size + 1]
            (logits, prediction), updated = step({**source.variables, 'cache': cache}, *window)
            assert prediction.shape == window[0].shape
            parts.append(np.asarray(logits))
            cache, start = updated['cache'], start + size
        return np.concatenate(parts, axis=1)

    reference, truth = released_depth("deepseek_v4"), released_depth("deepseek_v4", wide=True)
    draw = clearing_selections(source, fixture_ids(DEEPSEEK_V4, shape=DEEPSEEK_V4_MTP_IDS),
                               "DeepSeek V4's depth", method=predicted)
    assert_as_exact(whole, reference, draw, "DeepSeek V4's depth", seeds=DEEPSEEK_V4_MTP_SEEDS,
                    truth_fn=truth)
    assert_as_exact(windowed, reference, draw, "DeepSeek V4's depth decoded in windows",
                    seeds=DEEPSEEK_V4_MTP_SEEDS, truth_fn=truth)
    ids = jnp.asarray(np.load(DEEPSEEK_V4 / 'input_ids.npy'))
    with pytest.raises(ValueError):
        mtp_logits(source.variables, inputs(source.variables, ids)[0], ids)
