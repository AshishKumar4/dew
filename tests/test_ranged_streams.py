"""mHC's streams over a range of layers (`HyperConnections.hc_layers`), composed with what reads them.

A range is entered at its first layer as the stack enters its streams (`enter_streams`) and left at its
last by the head the stack's end would collapse them by (`leave_streams`), or, where the stack ends in
the range and no loop runs it again, by the stack's own collapse (`HyperConnections.ends_stack`). So a
range spanning the stack computes what streams over the whole stack do, whatever reads them: engram
layers, DSpark's targets, V4's prediction depths, a learned head and Single-Pass mHC. Each released
fixture's whole-stack decoder is the reference arm, check 1 against it in float64.
"""

import dataclasses
import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending
from reference_error import assert_as_exact

from dew.interop import Pretrained
from dew.nn.backbones.decoder_stack import Loop

FIXTURES = Path(__file__).parent / "fixtures" / "hf"

SPANNING = ("deepseek-v4-tiny", "deepseek-v4-dspark-tiny", "deepseek-v41-tiny", "qwen4-exp-tiny",
            "glm5-next-tiny")
"""The released fixtures streaming their whole stack: V4's weighted head and prediction depths, V4's
DSpark, V4.1's Single-Pass schedule, carried head, engram layers and DSpark, Qwen4-Exp's gated residual
and engram layers, and GLM-5.3-Flash's mean."""

SEEDS = {**dict.fromkeys(SPANNING, 8), **{f"{name} left by its last layer": 8 for name in SPANNING}}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` on armada."""


def _loaded(name: str) -> Pretrained:
    return Pretrained.load(FIXTURES / name, dtype="float32")


def _spanning(model):
    """`model` with its streams over the range of layers spanning its stack, [0, num_layers)."""
    hc = model.hyper_connections
    return model.clone(hyper_connections=dataclasses.replace(hc, hc_layers=(0, model.num_layers)))


def _drawn(loaded: Pretrained):
    """Check 1's draw: the fixture's weights and two rows of sixteen drawn ids."""
    vocab = loaded.model.vocab_size
    return lambda seed: (loaded.variables,
                         np.random.default_rng(seed).integers(0, vocab, (2, 16)).astype(np.int32))


def _read(model):
    """What a decoder streaming its layers hands its readers, jitted: its logits, V4's prediction depths'
    logits where it has depths (from the streams its trunk ends with), and DSpark's context where it
    drafts (its targets' streams)."""
    def run(variables, ids):
        prediction, logits = model.apply(variables, ids, method="states_and_logits")
        read = {"logits": logits}
        if model.mtp_hyper_connections is not None:
            read["depths"] = model.apply(variables, prediction, ids, method="mtp_logits")
        if model.dspark is not None:
            _, sown = model.apply(variables, ids, mutable=["prediction_inputs"])
            read["draft context"] = model.apply(variables, sown["prediction_inputs"], method="draft_context")
        return read
    return jax.jit(run)


def _head_moved(model, variables):
    """`variables` with the stack's head's weights (`hc_head`) moved to `model`'s last layer, which leaves
    the streams itself under a loop over a range ending there."""
    params = dict(variables["params"])
    if "hc_head" in params:
        last = f"layers_{model.num_layers - 1}"
        params[last] = {**params[last], "hc_head": params.pop("hc_head")}
    return {**variables, "params": params}


@attending("reference")
@pytest.mark.parametrize("name", SPANNING)
def test_streams_over_a_range_spanning_the_stack_compute_the_whole_stacks(name):
    """A released decoder's streams over the range of layers spanning its stack, entered by its first
    layer and left by the stack's own collapse, are on par with its streams over the whole stack (check
    1, against them in float64): its logits, its engram layers', learned head's and Single-Pass
    schedule's included, V4's prediction depths reading the streams the trunk ends with, and DSpark's
    context, its targets' streams."""
    loaded = _loaded(name)
    whole = loaded.model
    assert_as_exact(_read(_spanning(whole)), _read(whole), _drawn(loaded), f"{name} over a spanning range",
                    seeds=SEEDS[name], truth_fn=_read(whole.clone(dtype=jnp.float64)))


@attending("reference")
@pytest.mark.parametrize("name", [name for name in SPANNING if name != "deepseek-v4-tiny"])
def test_a_range_its_last_layer_leaves_collapses_as_the_stacks_head_does(name):
    """Under a loop, which runs the range again, the range's last layer leaves the streams itself, by the
    head the stack's end would collapse them by, which it holds (`hc_head`): V4's learned head,
    Qwen4-Exp's gated read, V4.1's carried pre or the mean. A loop of one pass computes the stack
    once, so the decoder is on par with its streams over the whole stack, the stack's head's weights
    moved to its last layer (check 1, against the whole stack in float64). DSpark, which reads beside
    a loop's residual, is left out of both, and V4's depths, which read the streams the trunk ends with,
    are refused under a loop."""
    loaded = _loaded(name)
    whole = loaded.model.clone(dspark=None)
    looped = _spanning(whole).clone(loop=Loop(1, step_norm=False))
    moved = functools.partial(_head_moved, whole)

    def logits(model, held=lambda variables: variables):
        return jax.jit(lambda variables, ids: model.apply(held(variables), ids))

    assert_as_exact(logits(looped, moved), logits(whole), _drawn(loaded), f"{name} left by its last layer",
                    seeds=SEEDS[f"{name} left by its last layer"],
                    truth_fn=logits(whole.clone(dtype=jnp.float64)))




def test_a_bf16_decoders_gated_head_reads_in_bf16_as_its_layers_sites_do():
    """Qwen4-Exp's gated head (`hyper_connections.stream_head`'s `GatedResidual`) of a decoder computing in
    bf16 over fp32 weights, as a run trains it, at the stack's end and left by a range's last layer under a
    loop, reads the streams in bf16, its decoder's compute dtype, as its layers' gated sites do: handed no
    dtype, its products promoted the bf16 streams to its fp32 weights, every array of its 4D-wide read and
    of its gradient fp32."""
    from flax import linen as nn

    from dew.nn.hyper_connections import GatedResidual

    loaded = Pretrained.load(FIXTURES / "qwen4-exp-tiny", dtype="bfloat16")
    whole = loaded.model.clone(dspark=None)
    looped = _spanning(whole).clone(loop=Loop(1, step_norm=False))

    def master(leaf):
        # Each float weight held in fp32, as a run's masters are, the decoder computing in bf16 over them.
        held = jnp.asarray(leaf)
        return held.astype(jnp.float32) if jnp.issubdtype(held.dtype, jnp.floating) else held

    masters = jax.tree.map(master, loaded.variables)
    ids = np.zeros((2, 16), np.int32)
    def read_dtypes(model, variables) -> dict[str, set]:
        # The dtype each gated site's read takes, the head's apart from the layers'.
        sites: dict[str, set] = {"head": set(), "layers": set()}

        def read(next_fun, args, kwargs, context):
            out = next_fun(*args, **kwargs)
            if isinstance(context.module, GatedResidual) and context.method_name == "__call__":
                sites["head" if context.module.name == "hc_head" else "layers"].add(str(out[0].dtype))
            return out

        with nn.intercept_methods(read):
            jax.eval_shape(model.apply, variables, ids)
        return sites

    for model, variables in ((whole, masters), (looped, _head_moved(whole, masters))):
        assert read_dtypes(model, variables) == {"head": {"bfloat16"}, "layers": {"bfloat16"}}
