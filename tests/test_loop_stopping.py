"""A looped decoder's stop over packed rows (`dew.nn.backbones.loop_stopping`): a row's exit gate pooling
each of its documents, and each later pass run over the documents still looping alone, each at its own slots,
repacked into the fewest rows of its device's (`compacted`)."""

import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from test_loop import VOCAB, tiny

from dew.layout import coordinates
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.protocols import EXIT_PASSES, EXITS

ROWS, DOCUMENT = 4, 4
"""Each row packs two documents of `DOCUMENT` tokens: one at its first slots, one at its last."""


def _bucket(count: int, rows: int) -> int:
    """The least halving of `rows` that holds `count` rows, as a compacted pass runs them."""
    return min(size for size in (rows >> shift for shift in range(rows.bit_length())) if size >= count)


@pytest.mark.parametrize("shared", [False, True], ids=["positions by document", "positions shared"])
@pytest.mark.parametrize("devices", [pytest.param(1, id="one device"),
                                     pytest.param(2, id="two devices", marks=pytest.mark.mesh(devices=2))])
def test_a_packed_rows_documents_stop_apart_and_loop_on_in_fewer_rows(devices, shared):
    """A looped decoder whose exit gate pools each document of its packed rows (`Loop.exit_by='row'`, its
    documents' tokens deciding none of another's passes), scoring at a threshold: each later pass runs over
    the documents still looping alone, each at its own slots, a row's first document and another row's last
    sharing one row, within each device's rows (`loop_stopping.compacted`), in fewer rows than the rows still
    looping hold (row 17536: a row whose one document kept looping ran every pass over its every document);
    its logits those of the call running every pass over every row (one opening a collection beside the exit
    passes, `compactable`): its positions each document's own, or one `[S]` vector every row shares, kept by
    slot."""
    from dew.mesh import DEFAULT_RULES
    from dew.training import MeshSpec

    loop = Loop(3, layers=(1, 3), step_norm=False, exit_gate=True, exit_by="row", exit_threshold=0.5)
    looped = tiny(num_layers=4, dtype="float32", loop=loop)
    ids = jnp.asarray(np.random.default_rng(0x17536).integers(0, VOCAB, (ROWS, 2 * DOCUMENT)), jnp.int32)
    segments = jnp.asarray([[1] * DOCUMENT + [2] * DOCUMENT] * ROWS)
    places = jnp.arange(2 * DOCUMENT) % DOCUMENT if shared else None
    packed = coordinates(segments=segments, positions=places, max_segments=2)
    drawn = looped.init(jax.random.key(0), ids, coordinates=packed)
    gate = np.random.default_rng(0x17537).normal(0, 2.0, (looped.emb_features + 1,))
    variables = {**drawn, "params": {**drawn["params"], "early_exit_gate": {
        "kernel": jnp.asarray(gate[:-1, None], jnp.float32), "bias": jnp.asarray(gate[-1:], jnp.float32)}}}
    # Each document's chance to exit at its first pass, its tokens' alike.
    _, sown = looped.apply(variables, ids, coordinates=packed, mutable=[EXITS])
    first = np.asarray(sown[EXITS]["logits"][0], np.float64)[..., 0]
    assert np.array_equal(first[:, :DOCUMENT], np.repeat(first[:, :1], DOCUMENT, axis=1))
    chances = 1 / (1 + np.exp(-first[:, ::DOCUMENT]))
    groups = np.split(np.arange(ROWS), devices)

    def widths(threshold: float) -> tuple[int, int]:
        # The rows a later pass runs over the documents not sure at the threshold: repacked, each group's
        # first and last documents pairing in one row; and kept in their rows.
        unsure = chances < threshold
        repacked = max(_bucket(int(unsure[rows].sum(axis=0).max()), len(rows)) for rows in groups)
        kept = max(_bucket(int(unsure[rows].any(axis=1).sum()), len(rows)) for rows in groups)
        return devices * repacked, devices * kept

    ordered = np.sort(chances.ravel())
    middles = [float(low + high) / 2 for low, high in itertools.pairwise(ordered)]
    threshold = next(middle for middle in middles if widths(middle)[0] < widths(middle)[1])
    expected, _ = widths(threshold)
    looped = looped.clone(loop=dataclasses.replace(looped.loop, exit_threshold=threshold))
    mesh = MeshSpec(fsdp=devices).build(jax.devices()[:devices])

    def scored(opened):
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
            return jax.jit(lambda values: looped.apply(values, ids, coordinates=packed,
                                                       mutable=opened))(variables)

    (logits, compacted), (whole, _) = scored([EXIT_PASSES]), scored([EXIT_PASSES, "intermediates"])
    (ran,) = compacted[EXIT_PASSES]["widths"]
    assert int(np.asarray(ran)[0]) == expected, (np.asarray(ran), expected)
    np.testing.assert_array_equal(np.asarray(logits), np.asarray(whole))


def test_a_stops_documents_repack_into_the_fewest_rows_their_slots_allow():
    """A compacted pass's plan (`loop_stopping.repacked`): documents of four rows at slots [0, 2), [2, 4),
    [4, 6) and [5, 7), at most two a source row, repack into two rows, each pair of disjoint documents one
    row whatever the source rows held, the least rows their overlap at one slot allows (row 17536's review:
    the source rows' bound on documents forced a third and fourth); rows each their one unit (no documents)
    keep their rows whole, those still looping first in their order."""
    from dew.nn.backbones.loop_stopping import repacked

    length = 8
    spans = [(0, 2), (2, 4), (4, 6), (5, 7)]
    looping = np.zeros((4, length), bool)
    heads = np.broadcast_to(np.arange(length), (4, length)).copy()
    for row, (start, end) in enumerate(spans):
        looping[row, start:end] = True
        heads[row, start:end] = start
        heads[row, end:] = end
    plan = repacked(jnp.asarray(looping), jnp.asarray(heads, jnp.int32), 2, 1)
    assert int(plan.used) == 2 and plan.segments == min(2 * 4 * 2 + 1, length)
    placed = np.asarray(plan.placed)[0]
    # First fit by start: the first three end to end in one row, the last overlapping the third in another.
    assert [int(placed[row, start]) for row, (start, _) in enumerate(spans)] == [0, 0, 0, 1]
    rows = repacked(jnp.asarray(np.array([[False] * length, [True] * length] * 2)), None, 1, 1)
    assert int(rows.used) == 2
    np.testing.assert_array_equal(np.asarray(rows.source)[0, :2, 0], [1, 3])


def test_a_call_given_its_attentions_visibility_keeps_each_row_one_unit():
    """A packed call whose attention is given its visibility (`AttentionMetadata.pairwise_mask`,
    `key_positions` or `key_runs`: each lets a token read any document's keys of its row) stops and
    compacts each row as one unit (`loop_stopping.call_units`), its documents read together as given; the
    same call without one, each document apart (row 17536's review: a document moved beside another's could
    read what it could not)."""
    from dew.nn.backbones.loop_stopping import call_units
    from dew.nn.inputs import AttentionMetadata

    packed = coordinates(segments=jnp.asarray([[1] * DOCUMENT + [2] * DOCUMENT] * ROWS), max_segments=2)
    alone = AttentionMetadata(coordinates=packed)
    assert call_units({"attention_metadata": alone})[1:] != (None, 1)
    shape = (ROWS, 2 * DOCUMENT, 2 * DOCUMENT)
    given = dataclasses.replace(alone, pairwise_mask=jnp.ones(shape, bool))
    assert call_units({"attention_metadata": given})[1:] == (None, 1)


def test_a_bf16_packed_stops_compacted_pass_attends_by_the_kernel_its_whole_call_takes():
    """A bf16 packed call's stop on an H100 (sm90, compile-only), its later passes compacted: each of its
    attentions routes to the kernel the call running every pass over every row takes, the packed rows'
    fused kernel, none refused for a mask of valid tokens (`_coordinates_repacked`: a hole of no document's
    slots its own document, row 17536's review: every compacted pass marked its valid tokens and fell from
    the fused kernel)."""
    from jax.sharding import Mesh

    from dew.nn.kernels import generation

    loop = Loop(3, layers=(1, 3), step_norm=False, exit_gate=True, exit_by="row", exit_threshold=0.5)
    looped = tiny(num_layers=4, dtype="bfloat16", loop=loop)
    ids = jnp.zeros((ROWS, 2 * DOCUMENT), jnp.int32)
    packed = coordinates(segments=jnp.asarray([[1] * DOCUMENT + [2] * DOCUMENT] * ROWS), max_segments=2)
    variables = jax.eval_shape(lambda: looped.init(jax.random.key(0), ids, coordinates=packed))
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")

    def kernels(opened) -> set[str]:
        with generation.assumed("sm90"), generation.routes() as routes, jax.sharding.use_abstract_mesh(mesh):
            jax.eval_shape(lambda values: looped.apply(values, ids, coordinates=packed, mutable=opened),
                           variables)
        return {route.kernel for route in routes if route.choice == "attention"}

    whole, compacted = kernels([EXIT_PASSES, "intermediates"]), kernels([EXIT_PASSES])
    assert whole and compacted == whole, (compacted, whole)
