"""What a layout's validation reports before a run's first step, read against the state the run then places.

`Trainer.validate` reads the state `fit` would place without placing anything: where each
leaf splits and the part each device holds, the bytes each device keeps between steps, the axes
a batch's rows split over, and the logical axes no rule names. Each claim is held to the arrays
`fit` then places on the eight simulated CPU devices, as is fit's own validation, and a capacity
those bytes overflow is refused, as a CPU mesh standing in for GPUs states it. The collectives it
says a step runs over each axis are the GPU's: each is held to a step compiled by XLA's CUDA backend
for compile-only GPUs on this CPU (tests/kernel_compile.py), whose partitioner sums a gradient into
shares as a GPU does, where XLA:CPU sums it whole.
"""


from collections.abc import Sequence

import jax
import numpy as np
import optax
import pytest
from flax import linen as nn
from jax.sharding import Mesh
from model_support import TINY_DECODER, memory_limited_to
from token_support import repeated_token_batch, token_rows

from dew.data.dataset import Loader
from dew.mesh import LayoutRefused, spec_axes
from dew.objectives.lm import LMObjective
from dew.registry import models
from dew.training import Layout, MeshSpec, Trainer

pytestmark = pytest.mark.mesh

# A vocabulary no other dimension of the tiny decoder shares, so a shard that holds it whole says so.
VOCAB = 96
SEQ_LEN = 16
BATCH = 8
TINY_SHARD = 256


def native(devices: Sequence | None = None) -> Mesh:
    """A mesh of its own axes over eight `devices`, this process's first by default: a replica axis
    beside two fsdp levels, all three splitting the rows."""
    return Mesh(np.asarray(jax.devices()[:8] if devices is None else devices).reshape(2, 2, 2),
                ("replica", "zero", "zero2"))


NATIVE = Layout(rules={"embed": ("zero", "zero2"), "mlp": "zero", "heads": "zero", "kv": "zero",
                       "vocab": "zero", "linear": "zero"},
                data_axes=("replica", "zero", "zero2"), min_shard=TINY_SHARD)

CASES = {
    # Between them the meshes place a state over fsdp alone, beside tensor, beside sequence (which
    # holds the state with fsdp) and beside pipeline stages, over a native mesh's own axes, with the
    # optimizer state and the EMA in pinned host memory, and with the gradient accumulator of two steps.
    "fsdp": (lambda: MeshSpec(fsdp=8), Layout(min_shard=TINY_SHARD), 1),
    "fsdp_tensor_accumulating": (lambda: MeshSpec(fsdp=4, tensor=2), Layout(min_shard=TINY_SHARD), 2),
    "fsdp_host_accumulating": (lambda: MeshSpec(fsdp=8),
                               Layout(min_shard=TINY_SHARD, host=("opt_state", "ema")), 2),
    "fsdp_sequence": (lambda: MeshSpec(fsdp=4, sequence=2), Layout(min_shard=TINY_SHARD), 1),
    "fsdp_stage": (lambda: MeshSpec(fsdp=2, stage=2), Layout(min_shard=TINY_SHARD), 1),
    "native_accumulating": (native, NATIVE, 2),
}


def fine_tune(mesh, layout, accumulation=1, optimizer=None):
    """A tiny decoder's fine-tune over `mesh`, its step's batch read whole (`FitPolicy.split`), one
    microbatch a pipeline stage where the mesh has stages."""
    model = models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2)
    return Trainer(LMObjective(model, SEQ_LEN, ema_decay=0.999), optimizer or optax.adam(1e-3),
                   key=jax.random.key(0), mesh=mesh, layout=layout,
                   accumulation=accumulation,
                   split=1)


def step_batch():
    return token_rows(VOCAB, BATCH, SEQ_LEN + 1)


@pytest.mark.mesh(devices=2)
def test_a_validation_names_every_parameter_the_shape_heuristic_places():
    """Rules that name none of a decoder's axes leave its matrices to the shape heuristic, and a validation
    names each it splits so (`by_shape`), once, with the axes it declared (`unruled`), apart from the norms'
    scales, which declare none (rows 21060, 21072). The default rules place each of those by its axes."""
    def validated(**rules):
        report = fine_tune(MeshSpec(fsdp=2), Layout(min_shard=TINY_SHARD, **rules)).validate()
        assert len({*report.by_shape}) == len(report.by_shape)
        return report, {f"variables/{path}": report.unruled.get(path) for path in report.by_shape}

    (own, by_shape), (_, by_default) = validated(rules={"tokens": "fsdp"}), validated()
    split = {path for path, leaf in own.leaves.items()
             if path.startswith("variables/params/") and "fsdp" in spec_axes(leaf.spec)}
    assert split and split <= {path for path, axes in by_shape.items() if axes}
    assert None in by_shape.values() and len([*own.shaped()]) == 2
    assert not split & by_default.keys()
    assert {"embed", "vocab"} <= own.unbound.keys()


INITIALIZED: list[bool] = []
"""One entry each time a `Watched` objective's initializer runs on the devices."""


class Watched(LMObjective):
    """An LM objective that notes each time its initializer runs on the devices (`INITIALIZED`), which
    tracing it for shapes never does."""

    def init(self, key, variables=None):
        jax.debug.callback(lambda: INITIALIZED.append(True))
        return nn.unbox(super().init(key, variables))


@pytest.mark.mesh(devices=8)
def test_a_fit_whose_whole_state_overflows_its_devices_is_refused_before_it_initializes_any():
    """`fit` reads its first batch before it places the state, and checks against it the whole state
    its steps keep (the accumulator its window pools beside the parameters, optimizer state and EMA):
    on devices that hold the state alone but not the whole, it is refused before the objective's
    initializer runs, not after the base is placed."""
    from dew.training.ahead import stand_in_gpus

    mesh, layout, accumulation = CASES["fsdp_tensor_accumulating"]
    whole = max(fine_tune(mesh(), layout, accumulation).validate(step_batch()).device_bytes.values())
    model = models.build("causal_transformer", vocab_size=VOCAB, **TINY_DECODER, num_kv_heads=2)
    run = Trainer(Watched(model, SEQ_LEN, ema_decay=0.999), optax.adam(1e-3), key=jax.random.key(0),
                  mesh=mesh(), layout=layout,
                  accumulation=accumulation,
                  split=1)
    INITIALIZED.clear()
    # The callback observing execution needs a live backend, even when fit only lowers the initializer.
    with stand_in_gpus(jax.devices(), memory_limited_to(whole - 1)), pytest.raises(LayoutRefused):
        run.fit(Loader(train=lambda partition: repeated_token_batch(VOCAB, BATCH, SEQ_LEN + 1), val=None,
                       records=None, batch=BATCH), steps=2 * accumulation)
    jax.effects_barrier()
    assert INITIALIZED == []
