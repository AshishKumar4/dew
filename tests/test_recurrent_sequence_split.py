"""A recurrent mixer split over the sequence axis, and its heads over the axes a split leaves them: the gated
delta net and Kimi delta attention, each shard running its slice from the memory it enters with, its
summary's composition over the earlier shards (`recurrence_chunk.entering_memory`), and its conv after the
real tokens before it (`linear.sequence_conv`), and Mamba-1, Mamba-2 and lightning, checked against the same
layer on one device (row 1437)."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kernel_matrix import product_params
from sequence_split_support import assert_as_on_one_device, assert_split_as_whole

from dew.nn.inputs import MixerCall
from dew.nn.kda import KimiDeltaAttention
from dew.nn.linear import GatedDeltaNet
from dew.nn.mixers.lightning import LightningAttention
from dew.nn.mixers.mamba import Mamba
from dew.nn.mixers.mamba2 import Mamba2
from dew.nn.mixers.mamba3 import Mamba3

WIDTH = 32
"""The hidden width every mixer here reads and writes."""

MIXERS = {
    "gated delta net": GatedDeltaNet(emb_features=WIDTH, num_k_heads=2, num_v_heads=4, head_k_dim=8,
                                     head_v_dim=8, chunk_size=4, dtype=jnp.float32),
    "kimi delta attention": KimiDeltaAttention(emb_features=WIDTH, num_heads=2, head_dim=8, conv_kernel=4,
                                               lower_bound=-5.0, chunk_size=4),
}
"""Each mixer at a small geometry: the gated delta net's queries and keys on half its value heads, chunks of
four tokens so a shard's slice of eight holds two."""

SEEDS = {"all_valid": 64, "packed": 64, "right_padded": 64, "empty_shard_packed": 64}
"""Each row's declared draws."""


@pytest.mark.mesh
@pytest.mark.parametrize("name,row", product_params({"name": sorted(MIXERS), "row": sorted(SEEDS)},
                                                    pairs=False))
def test_a_delta_rule_split_over_the_sequence_runs_its_rows_as_whole_ones(name, row):
    """Under a sequence axis of 4, the mixer runs each row as it runs it on one device: real tokens, packed
    documents (one continuing across a cut, one starting on a shard's first real token), right padding and
    an interior shard of padding, which the memory crosses unchanged (`assert_split_as_whole`)."""
    module = MIXERS[name]
    hidden = jnp.zeros((1, 32, WIDTH), jnp.float32)
    variables = jax.tree.map(lambda leaf: np.asarray(leaf), module.init(jax.random.key(7), hidden))
    assert_split_as_whole(module, variables, row, SEEDS[row], f"{name} split over the sequence, {row}",
                          width=WIDTH)


@pytest.mark.mesh
@pytest.mark.parametrize("row", ["packed", "empty_shard_packed"])
def test_two_shard_delta_rule_skips_unused_transfer_walk(row):
    """Under a 2-way sequence axis with zero initial state, E_0 = 0 and E_1 = Z_0 require no slice transfer
    matrix: packed rows match one-device outputs and gradients while lowering with only the conv-halo and
    write `ppermute`s and without `transferred()`'s extra transfer scan."""
    from dew.distributed.placement import MeshSpec
    from dew.nn import programs

    module = MIXERS["gated delta net"]
    hidden = jnp.zeros((1, 32, WIDTH), jnp.float32)
    variables = jax.tree.map(lambda leaf: np.asarray(leaf), module.init(jax.random.key(7), hidden))
    assert_split_as_whole(module, variables, row, SEEDS[row], f"gdn two-shard sequence split, {row}",
                          width=WIDTH, shards=2)
    if row != "packed":
        return
    mesh = MeshSpec(sequence=2).build(jax.devices("cpu")[:2])
    sample = jnp.ones((1, 32, WIDTH), jnp.float32)
    with jax.set_mesh(mesh):
        def fwd_bwd(params, x):
            out, pull = jax.vjp(lambda p, y: module.apply(p, y, MixerCall()), params, x)
            return out, pull(jnp.ones_like(out))
        closed = jax.make_jaxpr(fwd_bwd)(variables, sample)
    eqs = list(programs.equations(closed.jaxpr))
    ppermutes = [eq for eq in eqs if eq.primitive.name == "ppermute"]
    scans = [eq for eq in eqs if eq.primitive.name == "scan"]
    assert len(ppermutes) == 4, len(ppermutes)
    assert len(scans) == 8, len(scans)


DECODE_MIXERS = {
    **MIXERS,
    "mamba": Mamba(emb_features=WIDTH, intermediate_size=16, state_size=4, time_step_rank=2, chunk_size=4),
    "mamba2": Mamba2(emb_features=WIDTH, num_heads=4, head_dim=8, state_size=8, n_groups=1, chunk_size=4,
                     dtype=jnp.float32),
}
"""The recurrent mixers that split a training call over the sequence (`linear.sequence_split`)."""

WHOLE_MIXERS = {
    **DECODE_MIXERS,
    "mamba3": Mamba3(emb_features=WIDTH, num_heads=4, head_dim=8, state_size=8, mimo_rank=2, chunk_size=4,
                     dtype=jnp.float32),
}
"""The recurrent mixers whose decode call and call over forks run whole under a sequence axis
(`linear.sequence_split`): those that split a training call over it, and Mamba-3, which refuses one."""


LIGHTNING = LightningAttention(emb_features=WIDTH, num_heads=2, head_dim=8, slopes=(0.5, 0.25), layers=4,
                               chunk_size=4)
"""MiniMax's lightning layer at a small geometry, the second of a stack of four."""


def on_one_device(module, call: MixerCall, shape: tuple[int, int], seeds: int, site: str, *, shards: int = 4,
                  tensor: int = 1):
    """`module`, initialized here, called with `call` over hidden states of `shape` `[B, S]` and `WIDTH`
    wide on a sequence axis of `shards` beside a tensor axis of `tensor` as on one device
    (`assert_as_on_one_device`)."""
    depth = None if call.depth is None else jnp.ones((1, shape[1]), jnp.int32)
    variables = jax.tree.map(np.asarray, module.init(jax.random.key(7), jnp.zeros((1, shape[1], WIDTH)),
                                                     MixerCall(depth=depth)))
    assert_as_on_one_device(module, variables, call, (*shape, WIDTH), seeds, site, shards=shards,
                            tensor=tensor)


FORK_ROWS = [[3, 4, 5, 6, 7, 8, 9, 10, 11], [3, 4, 5, 6, 7, 8, 9, 12], [20, 21, 22, 23, 24]]
"""Two rows over one prompt of seven tokens, and a row of its own."""

FORK_SEEDS = 32
"""Each mixer's declared draws over forks under the axis."""


CHECK1_SHARDS = {
    "test_a_recurrent_mixer_reads_forks_under_a_sequence_axis_as_on_one_device[mamba3]": {"seeds": 32,
                                                                                         "per_task": 8},
}
"""The cells whose draws run as CI's map tasks (`check1_shards`), by node id: Mamba-3's 32 forked draws in one
task were past a task's budget (its forked walk's derivative spans traced and compiled, then 32 draws of each
order), 8 a task (row 11847)."""


def _fork_mixers() -> list:
    """`WHOLE_MIXERS`' names and the lightning layer's as parameters, each marked from `CHECK1_SHARDS`."""
    test = "test_a_recurrent_mixer_reads_forks_under_a_sequence_axis_as_on_one_device"
    marked = {name: [pytest.mark.check1_shards(**counts)] for name, counts in CHECK1_SHARDS.items()}
    return [pytest.param(name, id=name, marks=marked.get(f"{test}[{name}]", []))
            for name in [*sorted(WHOLE_MIXERS), "lightning"]]


@pytest.mark.mesh
@pytest.mark.parametrize("name", _fork_mixers())
def test_a_recurrent_mixer_reads_forks_under_a_sequence_axis_as_on_one_device(name):
    """Under a sequence axis of 4, a call over forks runs whole, each document continuing its parent's state
    across the axis (`linear.sequence_split`, rows 7400, 7424), where `held_scan`'s forked path and Mamba-3
    refused the axis (`on_one_device`)."""
    from dew.data.forked_rows import ForkedRows
    from dew.nn.inputs import AttentionMetadata

    module = LIGHTNING if name == "lightning" else WHOLE_MIXERS[name]
    forks = ForkedRows.pack(FORK_ROWS, 24)
    batch, length = forks.tokens.shape
    depth = jnp.ones((batch, length), jnp.int32) if name == "lightning" else None
    call = MixerCall(AttentionMetadata(coordinates=forks.coordinates), depth=depth)
    on_one_device(module, call, (batch, length), FORK_SEEDS,
                            f"{name} over forks under a sequence axis")


@pytest.mark.parametrize("per_key", [False, True], ids=["per-head", "per-key"])
def test_a_slices_transfer_matches_closed_form_value_and_vjp(per_key):
    """Independent closed-form witness for `recurrence_chunk.transferred` and its VJP: one no-reset
    width-2 token with `k = [0.5, 0]`, `beta = 0.5`, `g = 0` has `F = diag(0.875, 1.0)` and trace
    cotangents `dk = [-0.5, 0]`, `dg = [0.875, 1.0]` (`1.875` per-head), `dbeta = -0.25`, catching faults
    shared with `_walk_once`."""
    from dew.nn.kernels.recurrence_chunk import transferred

    q = jnp.zeros((1, 1, 1, 2), jnp.float32)
    v = jnp.zeros((1, 1, 1, 2), jnp.float32)
    k = jnp.asarray([[[[0.5, 0.0]]]], jnp.float32)
    g = jnp.zeros((1, 1, 1, 2) if per_key else (1, 1, 1), jnp.float32)
    beta = jnp.full((1, 1, 1), 0.5, jnp.float32)

    found, pull = jax.vjp(lambda key_, g_, beta_: transferred(q, key_, v, g_, beta_, chunk_size=1),
                          k, g, beta)
    dk, dg, dbeta = pull(jnp.eye(2, dtype=jnp.float32).reshape(1, 1, 2, 2))
    np.testing.assert_array_equal(np.asarray(found).reshape(2, 2),
                                  np.asarray([[0.875, 0.0], [0.0, 1.0]], np.float32))
    np.testing.assert_array_equal(np.asarray(dk).reshape(-1), np.asarray([-0.5, 0.0], np.float32))
    want_g = np.asarray([0.875, 1.0], np.float32) if per_key else np.asarray([1.875], np.float32)
    np.testing.assert_array_equal(np.asarray(dg).reshape(-1), want_g)
    np.testing.assert_array_equal(np.asarray(dbeta).reshape(-1), np.asarray([-0.25], np.float32))


HEADED_MIXERS = {
    "mamba": Mamba(emb_features=WIDTH, intermediate_size=16, state_size=4, time_step_rank=2, chunk_size=4),
    "mamba2": Mamba2(emb_features=WIDTH, num_heads=4, head_dim=8, state_size=8, n_groups=2, chunk_size=4,
                     dtype=jnp.float32),
}
"""Mamba-1 and -2 at a small geometry whose heads (channels) and groups a tensor axis of 2 divides."""


@pytest.mark.mesh
# Each mixer and each row once.
@pytest.mark.parametrize("name, row", [("mamba", "packed"), ("mamba2", "empty_shard_packed")],
                         ids=["mamba-packed", "mamba2-empty_shard_packed"])
def test_a_mamba_layer_split_over_the_sequence_and_its_heads_runs_its_rows_as_whole_ones(name, row):
    """Under a sequence axis of 2 beside a tensor axis of 2, which splits Mamba-1's channels and Mamba-2's
    heads and groups (each device its share of the conv's channels and taps and of the scan's, `Heads`),
    the layer runs packed rows as on one device (`assert_split_as_whole`): one starting a document at the
    cut, one carrying a document's conv and state across it past padding."""
    module = HEADED_MIXERS[name]
    hidden = jnp.zeros((1, 32, WIDTH), jnp.float32)
    variables = jax.tree.map(lambda leaf: np.asarray(leaf), module.init(jax.random.key(7), hidden))
    assert_split_as_whole(module, variables, row, SEEDS[row],
                          f"{name} split over the sequence and its heads, {row}", width=WIDTH, shards=2,
                          tensor=2)


@pytest.mark.mesh
def test_a_mamba2_conv_reaching_past_its_shard_reads_the_tokens_of_every_earlier_one():
    """A Mamba-2 whose conv reads 7 tokens behind each over rows of 16, every slot real, split four ways
    (4 tokens a shard): each shard's first tokens read the ones before them across the earlier shards, as
    on one device (`assert_as_on_one_device`), where the split was refused."""
    from dew.nn.inputs import AttentionMetadata

    module = Mamba2(emb_features=WIDTH, num_heads=4, head_dim=8, state_size=8, n_groups=2, chunk_size=4,
                    conv_kernel=8, dtype=jnp.float32)
    hidden = jnp.zeros((1, 16, WIDTH), jnp.float32)
    variables = jax.tree.map(np.asarray, module.init(jax.random.key(7), hidden))
    assert_as_on_one_device(module, variables, MixerCall(AttentionMetadata()), (8, 16, WIDTH), 16,
                            "mamba2 over shards shorter than its conv's reach", shards=4)
