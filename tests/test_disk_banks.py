"""Disk-backed MoE banks read at execution, not once at trace or load time."""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending
from reference_error import assert_as_exact, dew_path, widened

from dew.inference.banks import HeldBanks
from dew.interop.hf_decoders import translate_config, translate_weights
from dew.interop.safetensors_io import read_weights
from dew.registry import models
from dew.sampling.text import Sampling, generate
from dew.training import Layout, MeshSpec

import_module("dew.nn.backbones")  # registers the fixture kind


FIXTURE = Path(__file__).parent / "fixtures" / "hf" / "mixtral-tiny"
DEVICE = Layout(min_shard=1, tolerance=1.0)


def single_mesh():
    return MeshSpec().build([jax.devices()[0]])


def decoder(config, bank_layers, dtype="float32"):
    record = {**translate_config(config), "dtype": dtype}
    return models.build("causal_transformer", {**record,
                                               "bank_layers": bank_layers})


BANKED_SEEDS = 8


def assert_streamed_as_resident(model, streamed, resident, config: dict, shape: tuple[int, ...], label: str,
                                **fields):
    """`model`'s logits over its `streamed` banks on par with its `resident` weights' (check 1) from the
    float64 twin over the resident weights (`model`'s `fields` beside `config`'s), over tokens drawn at
    `shape` from the vocabulary of `config` (a source's): two programs of one function, which XLA promises
    no common bits."""
    vocab = translate_config(config)["vocab_size"]
    with jax.enable_x64(new_val=True):
        wide = decoder(config, None, "float64").clone(**fields)
        wide_variables = widened(jax.device_get(resident))

    def truth(drawn):
        with jax.enable_x64(new_val=True):
            return wide.apply(wide_variables, jnp.asarray(drawn))

    def draw(seed):
        return (np.random.default_rng([2540, seed]).integers(0, vocab, shape, np.int32),)

    assert_as_exact(lambda drawn: model.apply(streamed, drawn),
                    dew_path(lambda drawn: model.apply(resident, drawn)), draw, label, seeds=BANKED_SEEDS,
                    truth_fn=truth)


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("bank_layers", [None, 1])
@pytest.mark.parametrize("read_ahead", [True, False])
def test_disk_moe_logits_and_cached_decode_equal_resident(bank_layers, read_ahead):
    """A decoder streamed from disk scores what the resident one does, as exact against float64 (check 1:
    two programs of one function, whether a bank holds each layer or the stack whole, ledger 2540).
    Loading and tracing read no weight, and a compiled program rereads each one."""
    from dew.inference.banks import SafetensorsBanks

    with SafetensorsBanks(FIXTURE, cache_bytes=0, param_dtype="float32", read_ahead=read_ahead) as source:
        model = decoder(source.config, bank_layers)
        weights = translate_weights(read_weights(FIXTURE), translate_config(source.config), "mixtral")
        resident = HeldBanks(weights).place(model, mesh=single_mesh(), layout=DEVICE)
        streamed = source.stream(model, mesh=single_mesh(), layout=DEVICE)
        assert source.stats().misses == 0  # No decoder weight is read by loading or tracing.
        tokens = jax.device_put(np.load(FIXTURE / "input_ids.npy"), jax.devices()[0])
        jax.jit(model.apply).lower(streamed, tokens)
        assert source.stats().misses == 0
        assert_streamed_as_resident(model, streamed, resident, source.config, tokens.shape,
                                    "a disk-banked MoE decoder's logits")
        assert source.stats().misses > 0  # A compiled executable rereads uncached rows.

        def drawn(variables):
            return generate(model, variables, tokens[:1, :2], key=jax.random.key(1),
                            max_new_tokens=3, sampling=Sampling(temperature=0.0))

        np.testing.assert_array_equal(drawn(streamed).tokens, drawn(resident).tokens)
        assert source.stats().cache_bytes == 0


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("bank_layers", [None, 1])
def test_a_disk_decoder_whose_later_passes_read_its_first_passs_keys_scores_as_resident(bank_layers):
    """A decoder streamed from disk whose loop's later passes read their first pass's keys beside their own
    (`Loop.pass_kv_window`) scores what the resident one does (check 1 against float64): each layer's rows
    of what its first pass published ride its prefetched run beside the weights it reads from disk."""
    from dew.inference.banks import SafetensorsBanks
    from dew.nn.backbones.decoder_stack import Loop

    loop = Loop(3, step_norm=False, pass_kv_window=3)
    with SafetensorsBanks(FIXTURE, cache_bytes=0, param_dtype="float32") as source:
        model = decoder(source.config, bank_layers).clone(loop=loop)
        weights = translate_weights(read_weights(FIXTURE), translate_config(source.config), "mixtral")
        resident = HeldBanks(weights).place(model, mesh=single_mesh(), layout=DEVICE)
        streamed = source.stream(model, mesh=single_mesh(), layout=DEVICE)
        tokens = np.load(FIXTURE / "input_ids.npy")
        assert_streamed_as_resident(model, streamed, resident, source.config, tokens.shape,
                                    "a disk-banked looped decoder over its first pass's keys", loop=loop)
        assert source.stats().misses > 0


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("bank_layers", [1, None])
def test_a_float64_bank_streams_on_a_thread_that_never_enabled_x64(bank_layers):
    """`jax.enable_x64` is thread-local, and JAX narrows what a callback returns by it on the thread XLA
    runs the callback on: one of XLA's workers where the graph before the fetch is wide (a recurrence's
    pairs summed in halves put a decision release's fourth fetch on one, ledger 2467). A float64 forward
    compiled under x64 and run on a thread without it streams its rows as it does where x64 is set, bit
    for bit, whether a bank holds a layer or the stack whole."""
    from dew.inference.banks import SafetensorsBanks

    with SafetensorsBanks(FIXTURE, cache_bytes=0, param_dtype="float64", read_ahead=False) as source:
        with jax.enable_x64(new_val=True):
            model = decoder(source.config, bank_layers, "float64")
            streamed = source.stream(model, mesh=single_mesh(), layout=DEVICE)
            tokens = jnp.asarray(np.load(FIXTURE / "input_ids.npy"))
            compiled = jax.jit(model.apply).lower(streamed, tokens).compile()
        with ThreadPoolExecutor(max_workers=1) as thread:
            actual = thread.submit(compiled, streamed, tokens).result()
        with jax.enable_x64(new_val=True):
            expected = compiled(streamed, tokens)
        assert actual.dtype == expected.dtype == jnp.float64
        np.testing.assert_array_equal(actual, expected)
        assert source.stats().misses >= 2 * model.num_layers


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_a_config_naming_expert_dtype_alone_streams_as_the_unquantized_load(tmp_path):
    """`expert_dtype` names a quantized source's expert storage only beside its quantization config
    (`codecs.source_quantization`): a config that states it alone is the unquantized checkpoint the
    loader reads, and the banks stream it as the resident load computes it, on par (check 1: two programs
    of one function, ledger 2540)."""
    from dew.inference.banks import SafetensorsBanks

    config = {**json.loads((FIXTURE / "config.json").read_text()), "expert_dtype": "fp4"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    shutil.copy2(FIXTURE / "model.safetensors", tmp_path / "model.safetensors")
    with SafetensorsBanks(tmp_path, cache_bytes=0, param_dtype="float32") as source:
        model = decoder(source.config, 1)
        resident = HeldBanks(translate_weights(
            read_weights(FIXTURE), translate_config(config), "mixtral"
        )).place(model, mesh=single_mesh(), layout=DEVICE)
        streamed = source.stream(model, mesh=single_mesh(), layout=DEVICE)
        assert_streamed_as_resident(model, streamed, resident, source.config,
                                    np.load(FIXTURE / "input_ids.npy").shape,
                                    "an unquantized expert_dtype's logits")
