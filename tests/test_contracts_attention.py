"""Float-range and nested-derivative contracts of attention seams (harness: `tests/contract_support.py`)."""


import contextlib
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import ahead_on_the_host
from contract_support import (
    INTERPRETED_REMAT,
    ORDER_SETS,
    REVERSE_ONLY,
    SCALES,
    assert_drawn_contract,
    normal_draw,
)
from flax import linen as nn
from reference_error import (
    FEWEST_SEEDS,
    as_given,
    assert_as_exact,
    assert_rows_near,
    assert_within_roundings,
    dew_path,
    with_gradients,
)

from dew.mesh import DEFAULT_RULES
from dew.nn import attention, attention_kernels, attention_masks, attention_quantized, kv_cache
from dew.nn.inspection import QK
from dew.nn.kernels import generation
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import CausalSelfAttention
from dew.nn.mla import MultiHeadLatentAttention
from dew.nn.paged_entries import shard_specs
from dew.nn.qsa import QSA
from dew.nn.rope import YarnScaling
from dew.nn.sharding import manual_map


def plain_attention(query, key, value):
    logits = jnp.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5
    return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(logits, axis=-1), value)


def attention_inputs(salt: int, shape: tuple):
    def inputs(seed: int, scale: float) -> tuple:
        return (normal_draw([salt, seed], shape, shape, shape, scale=scale),
                normal_draw([salt + 1, seed], shape, shape, shape, scale=scale),
                normal_draw([salt + 2, seed], shape)[0])

    return inputs


_ORDER_LIST = tuple(ORDER_SETS)
_ORDER_QUADS = [_ORDER_LIST[i:i + 4] for i in range(0, len(_ORDER_LIST), 4)]
_SPARSE_ORDERS = tuple(
    order for orders in ORDER_SETS.values() if set(orders) - set(INTERPRETED_REMAT) for order in orders)


@pytest.mark.parametrize(("implementation", "taken_group"),
                         [("tpu", None), *(("rime", group) for group in _ORDER_QUADS)],
                         ids=["tpu", *(f"rime-{'+'.join(group)}" for group in _ORDER_QUADS)])
def test_a_fused_attention_kernel_holds_every_order(implementation, taken_group):
    """Rime's attention and splash attention hold every derivative order."""
    def fused(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, implementation=implementation)

    shape = (1, 128, 2, 64) if implementation == "tpu" else (1, 16, 2, 16)
    taking = None if taken_group is None else tuple(o for name in taken_group for o in ORDER_SETS[name])
    seeds = None if implementation == "tpu" else FEWEST_SEEDS
    assert_drawn_contract(fused, attention_inputs(2657, shape), 1.0,
                          f"{implementation} attention", truth_fn=plain_attention,
                          plain_fn=plain_attention, seeds=seeds, taking=taking)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("layout", ["one device", "positions over a tensor pair", "rows over a tensor pair"])
@pytest.mark.parametrize("blocks", [False, True], ids=["causal", "bidirectional blocks"])
def test_an_attention_over_a_sequence_axis_of_one_device_computes_its_sequences_whole(blocks, layout):
    """An attention call whose operands and positions an Explicit mesh types split over its sequence axis of
    one device (`sequence_shards` 1), alone on their positions or with a tensor axis of two beside it, on
    their positions or on their rows: its kernel reads each sequence whole (`dew.mesh.sequence_whole`: the
    sequence axis off every operand, its other axes kept), the positions' tensor split gathered as every
    query reads every key (XLA refuses queries' and keys' logits split twice over one axis), the rows' kept
    with no gather; each computes what the call off any mesh does, bit for bit, causal or over bidirectional
    blocks."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.telemetry import hlo

    rng = np.random.default_rng(21065)
    query, key, value = (jnp.asarray(rng.normal(size=(2, 64, 2, 16)), jnp.bfloat16) for _ in range(3))
    segments = jnp.asarray(np.repeat([[1] * 40 + [2] * 24], 2, axis=0), jnp.int32)
    groups = jnp.asarray(np.repeat([np.arange(64) // 8], 2, axis=0), jnp.int32) if blocks else None

    def attended(query, key, value, segments, groups):
        return attention.scaled_dot_product_attention(query, key, value, causal=True, segment_ids=segments,
                                                      block_groups=groups, implementation='xla')

    alone = jax.jit(attended)(query, key, value, segments, groups)
    tensor = 1 if layout == "one device" else 2
    mesh = Mesh(np.asarray(jax.devices()[:tensor]).reshape(1, tensor), ("sequence", "tensor"),
                axis_types=(AxisType.Explicit, AxisType.Explicit))
    split = ("sequence", "tensor")
    along = NamedSharding(mesh, PartitionSpec(split) if layout == "rows over a tensor pair"
                          else PartitionSpec(None, split))
    with jax.set_mesh(mesh):
        placed = [jax.device_put(each, along) for each in (query, key, value)]
        ids = [None if each is None else jax.device_put(each, along) for each in (segments, groups)]
        found = jax.jit(attended)(*placed, *ids)
        (module,) = hlo.compiled_modules(jax.jit(attended).lower(*placed, *ids).compile())
    np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(alone, np.float32))
    if layout == "rows over a tensor pair":
        assert found.sharding.spec[0] == "tensor", found.sharding
        assert not any(op.opcode.startswith("all-gather") for op in hlo.instructions(module))


@pytest.mark.mesh(devices=2)
def test_a_whole_sequence_calls_key_rotation_reads_its_angles_as_its_keys_lie():
    """A causal call of whole sequences on XLA's route (`implementation="xla"`, which rotates before its
    product) on an Explicit mesh of a sequence axis of one device and a data axis of two, its queries'
    positions split over the data axis, its keys and values whole, and a key rotation (`rotation_prologue`)
    whose angles lie split over the data axis as the queries do: the angles read as the keys lie, whole,
    so the rotated keys stay whole beside the split queries, where the angles split them and their logits
    held the axis twice; it computes what the call off any mesh does, bit for bit."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.rope import rotation_prologue

    rng = np.random.default_rng(21065)
    query, key, value = (jnp.asarray(rng.normal(size=(2, 16, 2, 16)), jnp.float32) for _ in range(3))
    angles = np.arange(16)[:, None] * 0.1 * (np.arange(8) + 1)[None]
    cos, sin = jnp.asarray(np.cos(angles), jnp.float32), jnp.asarray(np.sin(angles), jnp.float32)

    def attended(query, key, value, cos, sin):
        return attention.scaled_dot_product_attention(query, key, value, causal=True, implementation="xla",
                                                      key_prologue=rotation_prologue(cos, sin, 16))

    alone = jax.jit(attended)(query, key, value, cos, sin)
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape(1, 2), ("sequence", "data"),
                axis_types=(AxisType.Explicit,) * 2)
    with jax.set_mesh(mesh):
        positions = NamedSharding(mesh, PartitionSpec("data"))
        found = jax.jit(attended)(jax.device_put(query, NamedSharding(mesh, PartitionSpec(None, "data"))),
                                  key, value, jax.device_put(cos, positions), jax.device_put(sin, positions))
    np.testing.assert_array_equal(np.asarray(found), np.asarray(alone), strict=True)


@pytest.mark.mesh(devices=2)
def test_a_whole_sequence_calls_separable_bias_reads_its_terms_as_its_queries_and_keys_lie():
    """A causal call of whole sequences on XLA's route on an Explicit mesh of a sequence axis of one device
    and a data axis of two, its queries', keys' and values' positions split over the data axis (which their
    logits would hold twice) and FoX's separable bias (`SeparableBias(prefix, -prefix)`) of a prefix split
    over the data axis as the tokens are: the bias's terms read as the queries and keys then lie, whole, by
    the bias's own statement of their positions (`SeparableBias.placed`), where its query and key terms
    written out held the axis on both; it computes what the call off any mesh does, bit for bit."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    rng = np.random.default_rng(21065)
    query, key, value = (jnp.asarray(rng.normal(size=(2, 16, 2, 16)), jnp.float32) for _ in range(3))
    prefix = jnp.asarray(np.cumsum(-np.abs(rng.normal(size=(2, 1, 16))), axis=-1), jnp.float32)

    def attended(query, key, value, prefix):
        return attention.scaled_dot_product_attention(query, key, value, causal=True, implementation="xla",
                                                      bias=attention.SeparableBias(prefix, -prefix))

    alone = jax.jit(attended)(query, key, value, prefix)
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape(1, 2), ("sequence", "data"),
                axis_types=(AxisType.Explicit,) * 2)
    with jax.set_mesh(mesh):
        tokens = NamedSharding(mesh, PartitionSpec(None, "data"))
        terms = NamedSharding(mesh, PartitionSpec(None, None, "data"))
        found = jax.jit(attended)(*(jax.device_put(each, tokens) for each in (query, key, value)),
                                  jax.device_put(prefix, terms))
    np.testing.assert_array_equal(np.asarray(found), np.asarray(alone), strict=True)


def test_a_band_bias_of_a_kind_of_its_own_writes_itself_out_past_its_placement():
    """A causal call on XLA's route of a band bias of a kind of its own, which writes itself out its own way
    (a `BandBias` whose `dense` doubles its band): its placement keeps its kind (`BandBias.placed`), so the
    call adds its own writing out, as the call given that writing out as a dense bias does, bit for bit."""
    rng = np.random.default_rng(21065)
    query, key, value = (jnp.asarray(rng.normal(size=(1, 8, 2, 16)), jnp.float32) for _ in range(3))
    values = jnp.asarray(rng.normal(size=(1, 2, 8, 3)), jnp.float32)
    origins = jnp.arange(8, dtype=jnp.int32)[None] - 2

    @jax.tree_util.register_dataclass
    @dataclasses.dataclass(frozen=True)
    class Doubled(attention.BandBias):
        def dense(self, keys: int) -> jax.Array:
            return 2 * super().dense(keys)

    def attended(bias):
        return attention.scaled_dot_product_attention(query, key, value, causal=True, implementation="xla",
                                                      bias=bias)

    found = jax.jit(lambda values, origins: attended(Doubled(values, origins)))(values, origins)
    written = jax.jit(lambda values, origins: attended(Doubled(values, origins).dense(8)))(values, origins)
    np.testing.assert_array_equal(np.asarray(found), np.asarray(written), strict=True)


@pytest.mark.mesh(devices=2)
def test_a_cached_calls_slots_over_rows_an_explicit_mesh_splits_are_each_rows_own():
    """The slots a cached call's tokens are stored at (`inputs.fork_slots`), its rows' validity split over an
    Explicit mesh's data axis of two: each row's count before its first slot is placed as its tokens are,
    so the slots compute as off any mesh, split as the rows are."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.layout import coordinates
    from dew.nn.inputs import AttentionMetadata, fork_slots

    valid = jnp.asarray([[1, 1, 0, 1, 1, 0], [0, 1, 1, 1, 0, 1]], bool)
    first = jnp.asarray([3, 7], jnp.int32)

    def slots(valid, first):
        return fork_slots(AttentionMetadata(coordinates=coordinates(valid=valid)), 2, 6, first)

    alone = jax.jit(slots)(valid, first)
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh):
        found = jax.jit(slots)(jax.device_put(valid, NamedSharding(mesh, PartitionSpec("data"))),
                               jax.device_put(first, NamedSharding(mesh, PartitionSpec("data"))))
    np.testing.assert_array_equal(np.asarray(found), np.asarray(alone), strict=True)
    assert found.sharding.spec[0] == "data", found.sharding


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("validity", ["every row's", "each head's"])
def test_an_attention_whose_positions_share_a_tensor_axis_reads_its_key_validity_whole(validity):
    """An attention call whose queries' and keys' positions an Explicit mesh splits over its sequence axis of
    one device and a tensor axis of two beside it, with a key validity placed as the keys' positions: every
    row's `[K]`, or each query head's own `[B, H, K]`. Its kernel reads every sequence whole, the validity's
    keys among them by its own rank (`attention_parallel.visibility_axes`: a `[K]` validity's one dimension,
    a `[B, H, K]` one's last), and computes what the call off any mesh does, bit for bit."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    rng = np.random.default_rng(21065)
    query, key, value = (jnp.asarray(rng.normal(size=(2, 64, 2, 16)), jnp.bfloat16) for _ in range(3))
    valid = (jnp.asarray(rng.random(64) < 0.75) if validity == "every row's"
             else jnp.asarray(rng.random((2, 2, 64)) < 0.75)).at[..., 0].set(True)

    def attended(query, key, value, valid):
        return attention.scaled_dot_product_attention(query, key, value, causal=True, key_valid=valid,
                                                      implementation='xla')

    alone = jax.jit(attended)(query, key, value, valid)
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape(1, 2), ("sequence", "tensor"),
                axis_types=(AxisType.Explicit, AxisType.Explicit))
    positions = ("sequence", "tensor")
    with jax.set_mesh(mesh):
        placed = [jax.device_put(each, NamedSharding(mesh, PartitionSpec(None, positions)))
                  for each in (query, key, value)]
        keys = PartitionSpec(positions) if validity == "every row's" else PartitionSpec(None, None, positions)
        found = jax.jit(attended)(*placed, jax.device_put(valid, NamedSharding(mesh, keys)))
    np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(alone, np.float32))


def _pulled_back(attended):
    """`attended(query, key, value, *ids)`'s output beside its pullback of that output to the query, key and
    value, over the same arguments."""
    def pulled(*arguments):
        out, pull = jax.vjp(lambda q, k, v: attended(q, k, v, *arguments[3:]), *arguments[:3])
        return out, *pull(out)

    return pulled


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("read", ["runs beside cross documents", "packed bits beside its own documents",
                                  "runs a tensor axis splits by rows", "causal runs beside cross documents",
                                  "windowed runs beside cross documents"])
def test_a_whole_sequence_calls_query_side_ids_stay_on_the_queries_it_keeps(read):
    """An xla attention call whose queries' and keys' positions an Explicit mesh splits over a tensor axis of
    two beside a sequence axis of one: the keys come whole and the queries keep their split, and so do the
    ids read at a query, its runs of keys `[B, Q, R, 2]`, its slots and its cross documents' query side, or
    its packed bits' words `[B, W, Q]` beside its own documents (`attention_parallel.query_axes`), never
    gathered whole beside the queries each device keeps: a call's documents as `segment_ids` beside the keys'
    own `key_segment_ids` are its cross documents too, paired before either is placed (here the keys' given
    whole, so a gather of documents is the queries'); and runs given split by their rows over that tensor
    axis come to their queries' split, the axis off their rows, never on two dimensions. A causal or windowed
    cross call of no slots places each query among its document's keys by its rank among the document's
    queries (`documents.query_ranks`), which reads every query's document of its row: those come whole for
    the ranks alone, laid back on the queries each device keeps, its runs never gathered. It computes what the
    call off any mesh does, forward and back."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.telemetry import hlo

    rng = np.random.default_rng(21259)
    query, key, value = (jnp.asarray(rng.normal(size=(2, 64, 2, 16)), jnp.float32) for _ in range(3))
    documents = jnp.asarray(np.repeat([[1] * 40 + [2] * 24], 2, axis=0), jnp.int32)
    places = np.arange(64)
    starts = np.where(places < 40, 0, 40)
    runs = jnp.asarray(np.broadcast_to(np.stack([starts, places + 1], -1)[None, :, None], (2, 64, 1, 2)),
                       jnp.int32)
    slots = jnp.asarray(np.broadcast_to(places, (2, 64)), jnp.int32)
    # The same runs packed: bit b of word w whether query q sees key 32 w + b.
    seen = (places[None, :] >= starts[:, None]) & (places[None, :] <= places[:, None])
    bits = np.sum(seen.reshape(64, 2, 32).astype(np.uint64) << np.arange(32, dtype=np.uint64), axis=-1)
    words = jnp.asarray(np.broadcast_to(bits.T.astype(np.uint32).view(np.int32), (2, 2, 64)))
    packed = read.startswith("packed")

    ranked = read.startswith(("causal", "windowed"))

    def attended(query, key, value, documents, keyed, runs, slots):
        return attention.scaled_dot_product_attention(
            query, key, value, segment_ids=documents, key_segment_ids=None if packed else keyed,
            key_runs=attention_masks.KeyBits(runs) if packed else runs,
            query_slots=None if packed or ranked else slots, causal=ranked,
            sliding_window=8 if read.startswith("windowed") else None, implementation="xla")

    pulled = _pulled_back(attended)

    read_runs = words if packed else runs
    alone = jax.jit(pulled)(query, key, value, documents, documents, read_runs, slots)
    mesh = Mesh(np.asarray(jax.devices()[:2]).reshape(1, 2), ("sequence", "tensor"),
                axis_types=(AxisType.Explicit, AxisType.Explicit))
    positions = ("sequence", "tensor")
    with jax.set_mesh(mesh):
        # Every operand's positions split as a step lays them: tokens, documents, runs or words, and slots.
        split = NamedSharding(mesh, PartitionSpec(None, positions))
        held = (*(jax.device_put(each, split) for each in (query, key, value, documents)),
                jax.device_put(documents, NamedSharding(mesh, PartitionSpec())))
        laid = {"runs a tensor axis splits by rows": NamedSharding(mesh, PartitionSpec("tensor")),
                "packed bits beside its own documents": NamedSharding(
                    mesh, PartitionSpec(None, None, positions))}.get(read, split)
        held = (*held, jax.device_put(read_runs, laid), jax.device_put(slots, split))
        step = jax.jit(pulled)
        found = step(*held)
        (module,) = hlo.compiled_modules(step.lower(*held).compile())
    for got, expected in zip(found, alone, strict=True):
        assert_rows_near(got, expected, "query-side ids kept on the queries", scaled=2e-6)
    assert found[0].sharding.spec[1] == "tensor", found[0].sharding
    gathered = [tuple(op.proto.shape.dimensions) for op in hlo.instructions(module)
                if op.opcode.startswith("all-gather")]
    queries_own = {words.shape} if packed else {runs.shape} if ranked else {runs.shape, documents.shape}
    assert not queries_own & set(gathered), gathered


_EXPLICIT_READS = {"documents every row shares beside each row's bits along data": ("data",),
                   "causal cross documents along data and sequence beside their runs": ("data", "sequence"),
                   "windowed places beside documents along sequence": ("sequence",),
                   "windowed places every row's beside rows along data by their lengths": ("data",)}


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("read", list(_EXPLICIT_READS))
def test_an_explicit_calls_documents_are_read_on_each_devices_own_rows_as_off_any_mesh(read):
    """An xla attention call on an Explicit mesh, its ids split as its tokens are or given whole: 64 queries
    of four rows along data, over documents `[1, K]` every row shares beside each row's own packed bits
    `[B, W, Q]` (a window of 8 (r + 1) keys behind each query of row r), which each device reads at its own
    rows, the shared documents laid out to them there (`sharding.row_shards`); 32 queries of one head over 64
    keys of two rows along data and sequence, causal, of cross documents (`segment_ids` beside
    `key_segment_ids`, each query's place among its document's keys read off the ids it lays,
    `attention_masks.spans`) and runs of keys `[B, Q, R, 2]`; a causal window over places `[B, S]` beside
    documents along sequence; and one over places given whole beside rows along data by their key lengths.
    A call's key side, its documents, its places and its keys' order without documents, is read whole over
    the keys at the queries' rows, where its sorts, searches and gathers in document order read along it
    (`attention_masks._sides_laid`, `_runs`). It computes what the call off any mesh does, forward and
    back."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    rng = np.random.default_rng(21466)
    axes = _EXPLICIT_READS[read]
    rows, queries, keys, heads = ((2, 32, 64, 1) if read.startswith("causal") else
                                  (4 if axes == ("data",) else 2, 64, 64, 2))
    query = jnp.asarray(rng.normal(size=(rows, queries, heads, 16)), jnp.float32)
    key, value = (jnp.asarray(rng.normal(size=(rows, keys, heads, 16)), jnp.float32) for _ in range(2))
    places = np.arange(keys)
    key_documents = np.where(places < 40, 1, 2)
    laid = PartitionSpec("data" if "data" in axes else None, *(("sequence",) if "sequence" in axes else ()))
    whole = PartitionSpec()
    named = {"causal": True}
    if read.startswith("documents"):
        # Bit b of word w of row r whether query q sees key 32 w + b: its own and the 8 (r + 1) - 1 before.
        behind = places[:, None] - places[None, :]
        seen = np.stack([(behind >= 0) & (behind < 8 * (r + 1)) for r in range(rows)])
        bits = np.sum(seen.reshape(rows, queries, 2, 32).astype(np.uint64) << np.arange(32, dtype=np.uint64),
                      axis=-1)
        ids = {"segment_ids": (key_documents[None], whole),
               "key_runs": (np.swapaxes(bits, 1, 2).astype(np.uint32).view(np.int32), laid)}
        named = {}
    elif read.startswith("causal"):
        query_documents = np.where(np.arange(queries) < 20, 1, 2)
        first = query_documents == 1
        bounds = np.stack([np.where(first, 0, 40), np.where(first, 40, keys)], -1)
        ids = {"segment_ids": (np.broadcast_to(query_documents, (rows, queries)), laid),
               "key_segment_ids": (np.broadcast_to(key_documents, (rows, keys)), laid),
               "key_runs": (np.broadcast_to(bounds[None, :, None], (rows, queries, 1, 2)), laid)}
    elif read.startswith("windowed places beside"):
        # Places two apart, so a window of eight places holds a query's own key and the three before it.
        ids = {"segment_ids": (np.broadcast_to(key_documents, (rows, keys)), laid),
               "query_places": (np.broadcast_to(2 * places, (rows, keys)), laid),
               "key_places": (np.broadcast_to(2 * places, (rows, keys)), laid)}
        named["sliding_window"] = 8
    else:
        # A window of 16 places past each row's last key still holds a key of it.
        ids = {"key_value_seq_lengths": (np.asarray([64, 62, 60, 58]), laid),
               "query_places": (np.broadcast_to(100 + places, (rows, keys)), whole),
               "key_places": (np.broadcast_to(100 + places, (rows, keys)), whole)}
        named["sliding_window"] = 16
    names = tuple(ids)

    def attended(query, key, value, *given):
        given = dict(zip(names, given, strict=True))
        if read.startswith("documents"):
            given["key_runs"] = attention_masks.KeyBits(given["key_runs"])
        if "query_places" in given:
            given["places"] = given.pop("query_places"), given.pop("key_places")
        return attention.scaled_dot_product_attention(query, key, value, **given, **named,
                                                      implementation="xla")

    pulled = _pulled_back(attended)
    arrays = tuple(jnp.asarray(each, jnp.int32) for each, _ in ids.values())
    alone = jax.jit(pulled)(query, key, value, *arrays)
    mesh = Mesh(np.asarray(jax.devices()[:2 ** len(axes)]).reshape((2,) * len(axes)), axes,
                axis_types=(AxisType.Explicit,) * len(axes))
    with jax.set_mesh(mesh):
        held = (*(jax.device_put(each, NamedSharding(mesh, laid)) for each in (query, key, value)),
                *(jax.device_put(each, NamedSharding(mesh, spec))
                  for each, (_, spec) in zip(arrays, ids.values(), strict=True)))
        found = jax.jit(pulled)(*held)
    for got, expected in zip(found, alone, strict=True):
        assert_rows_near(got, expected, read, scaled=2e-6)


@pytest.mark.mesh(devices=4)
def test_a_key_side_read_inside_an_auto_mesh_holds_each_devices_own_rows_and_queries_past_wider_keys():
    """A key side `[B, K]` read at each query's entries `[B, Q]` (`attention_masks._indexed`, a cross call's
    documents' order read at its queries' places), more keys than queries, inside an Auto mesh of data and
    sequence (row 21534): its rows and queries planned together at their widest, never at the widest leaf's,
    each device reads its own rows and queries, the read laid along both as the residual stream lays them,
    and equal to the read off any mesh."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.attention_masks import _indexed

    rng = np.random.default_rng(21534)
    order = jnp.asarray(np.stack([rng.permutation(64) for _ in range(2)]), jnp.int32)
    at = jnp.asarray(rng.integers(0, 64, size=(2, 16)), jnp.int32)
    alone = jax.jit(lambda order, at: _indexed(order, at, -1))(order, at)
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "sequence"),
                axis_types=(AxisType.Auto,) * 2)
    with jax.set_mesh(mesh):
        read = jax.jit(lambda order, at: _indexed(order, at, -1))(order, at)
    assert read.sharding.is_equivalent_to(NamedSharding(mesh, PartitionSpec("data", "sequence")), 2)
    np.testing.assert_array_equal(np.asarray(read), np.asarray(alone))


@pytest.mark.mesh(devices=8)
def test_a_cross_calls_keys_on_overlapping_axes_are_read_on_each_devices_own_rows_and_queries():
    """A causal cross call's key spans (`key_spans`) on an Explicit mesh of data, sequence and context, its
    key documents' rows split over data and sequence and its query documents' queries over sequence and
    context, and their reads (`dense`, `reads`): its bounds lie at one placement, each axis placing the first
    dimension that names it (the rows on data and sequence, the queries on the context the rows leave),
    which every read takes, each device reading its own rows and queries, as the call off any mesh does."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.documents import CrossDocuments

    rng = np.random.default_rng(21481)
    rows, queries, keys = 4, 8, 16
    query_documents = jnp.asarray(np.sort(rng.integers(1, 4, (rows, queries)), axis=1), jnp.int32)
    key_documents = jnp.asarray(np.sort(rng.integers(1, 4, (rows, keys)), axis=1), jnp.int32)

    def read(query_documents, key_documents):
        spans = attention_masks.key_spans(queries, keys, causal=True, sliding_window=None,
                                          segment_ids=CrossDocuments(query_documents, key_documents))
        return attention_masks.dense(spans), attention_masks.reads(spans)

    alone = read(query_documents, key_documents)
    mesh = jax.make_mesh((2, 2, 2), ("data", "sequence", "context"), (AxisType.Explicit,) * 3)
    by_query = NamedSharding(mesh, PartitionSpec(None, ("sequence", "context")))
    by_row = NamedSharding(mesh, PartitionSpec(("data", "sequence"), None))
    with jax.set_mesh(mesh):
        placed = jax.device_put(query_documents, by_query), jax.device_put(key_documents, by_row)
        found = jax.jit(read)(*placed)
    for got, expected in zip(found, alone, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
        assert got.sharding.is_equivalent_to(
            NamedSharding(mesh, PartitionSpec(("data", "sequence"), "context")), got.ndim), got.sharding


@pytest.mark.mesh(devices=4)
def test_a_group_table_split_unlike_the_documents_is_read_at_the_spans_one_placement():
    """Row 21503: a causal call's key spans (`key_spans`) on an Explicit mesh of data and sequence, its own
    documents' rows split over data and its block groups' rows over sequence: every coordinate laid at the
    spans' one placement (the rows on data, as the documents first split them), so each query's own key's
    group read at its place meets the query's own document bounds alike, and the mask and the reads are the
    call's off any mesh, placed as the documents are."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(21503)
    rows, length = 4, 16
    documents = jnp.asarray(np.sort(rng.integers(1, 4, (rows, length)), axis=1), jnp.int32)
    index = np.arange(length)
    groups = jnp.asarray(np.broadcast_to(np.where(index % 8 < 4, index // 8, -1), (rows, length)), jnp.int32)

    def read(documents, groups):
        spans = attention_masks.key_spans(length, length, causal=True, sliding_window=None,
                                          segment_ids=documents, block_groups=groups)
        return attention_masks.dense(spans), attention_masks.reads(spans)

    alone = read(documents, groups)
    mesh = jax.make_mesh((2, 2), ("data", "sequence"), (AxisType.Explicit,) * 2)
    with jax.set_mesh(mesh):
        placed = (jax.device_put(documents, NamedSharding(mesh, PartitionSpec("data", None))),
                  jax.device_put(groups, NamedSharding(mesh, PartitionSpec("sequence", None))))
        found = jax.jit(read)(*placed)
    for got, expected in zip(found, alone, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
        laid = NamedSharding(mesh, PartitionSpec("data"))
        assert got.sharding.is_equivalent_to(laid, got.ndim), got.sharding


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("layout", ["heads on an axis of their own", "heads on an axis the rows take too"])
def test_a_calls_validity_by_query_head_keeps_its_heads_split_beside_its_laid_documents(layout):
    """A causal call's key validity by query head `[B, H, K]` on an Explicit mesh of data, tensor and context,
    beside documents and a scalar key length: its rows split over data and its heads over tensor beside
    documents whose rows data splits, or its heads over tensor and context beside documents whose rows data
    and tensor split. The validity is laid at the spans' placement with its heads on the axes of theirs the
    plan's are not (context where the rows take tensor), so its mask by head (`visibility_mask`) keeps each
    head shard's own, and is the call's off any mesh."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(21503)
    rows, heads, length = 4, 4, 16
    documents = jnp.asarray(np.sort(rng.integers(1, 4, (rows, length)), axis=1), jnp.int32)
    valid = jnp.asarray(rng.random((rows, heads, length)) < 0.8)

    def read(documents, valid):
        return attention_masks.visibility_mask(length, length, causal=True, sliding_window=None,
                                               segment_ids=documents,
                                               key_value_seq_lengths=jnp.int32(12), key_valid=valid)

    alone = read(documents, valid)
    mesh = jax.make_mesh((2, 2, 2), ("data", "tensor", "context"), (AxisType.Explicit,) * 3)
    own = layout.endswith("own")
    by_rows, by_heads, laid = (
        (("data",), ("data", "tensor"), ("data", "tensor")) if own
        else ((("data", "tensor"),), (None, ("tensor", "context")), (("data", "tensor"), "context")))
    with jax.set_mesh(mesh):
        found = jax.jit(read)(jax.device_put(documents, NamedSharding(mesh, PartitionSpec(*by_rows))),
                              jax.device_put(valid, NamedSharding(mesh, PartitionSpec(*by_heads))))
    np.testing.assert_array_equal(np.asarray(found), np.asarray(alone))
    placed = NamedSharding(mesh, PartitionSpec(*laid))
    assert found.sharding.is_equivalent_to(placed, found.ndim), found.sharding


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("layout", ["every row's keys along data", "each row's keys along tensor"])
def test_a_calls_validity_of_either_rank_is_laid_at_the_spans_placement(layout):
    """Row 21518: a causal call's key validity every row shares `[K]` split over data, or each row's `[B, K]`
    with its keys split over tensor, beside documents whose rows data splits, on an Explicit mesh of data
    and tensor: the validity's keys are laid whole at the spans' placement (a key side's, by its rank), never
    a rows axis on its keys nor its keys taken as a head's, and its mask and the valid keys' ids it reads are
    the call's off any mesh, on each row's own devices."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(21518)
    rows, length = 4, 16
    documents = jnp.asarray(np.sort(rng.integers(1, 4, (rows, length)), axis=1), jnp.int32)
    shared = layout.startswith("every")
    valid = jnp.asarray(rng.random((length,) if shared else (rows, length)) < 0.8)

    def read(documents, valid):
        spans = attention_masks.key_spans(length, length, causal=True, sliding_window=None,
                                          segment_ids=documents, key_valid=valid)
        return attention_masks.dense(spans), spans.key_ids

    alone = read(documents, valid)
    mesh = jax.make_mesh((2, 2), ("data", "tensor"), (AxisType.Explicit,) * 2)
    spec = PartitionSpec("data") if shared else PartitionSpec(None, "tensor")
    with jax.set_mesh(mesh):
        found = jax.jit(read)(jax.device_put(documents, NamedSharding(mesh, PartitionSpec("data"))),
                              jax.device_put(valid, NamedSharding(mesh, spec)))
    # The mask, and the valid keys' ids it reads, on each row's own devices, the keys whole.
    laid = NamedSharding(mesh, PartitionSpec("data"))
    for got, expected in zip(found, alone, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
        assert got.sharding.is_equivalent_to(laid, got.ndim), got.sharding


@pytest.mark.parametrize("narrowing", ["causal", "causal window of 2", "window of 3"])
@pytest.mark.parametrize("read", ["key spans", "key spans over runs of every key", "the dense mask"])
def test_a_cross_calls_document_keys_count_in_index_order_past_other_keys_between_them(read, narrowing):
    """Row 21504: a cross call whose one document's four keys lie at 0, 2, 3 and 5, padding between them, its
    three queries the document's last three keys (`CrossDocuments`): under causality or a window each query
    sees the keys its rank among the document's reaches, counted in index order past the padding, by the
    spans (with runs of every key or none) and by the dense mask alike."""
    from dew.nn.documents import CrossDocuments, cross_document_mask

    documents = CrossDocuments(jnp.asarray([[1, 1, 1]], jnp.int32),
                               jnp.asarray([[1, 0, 1, 1, 0, 1]], jnp.int32))
    causal = narrowing.startswith("causal")
    window = {"causal": None, "causal window of 2": 2, "window of 3": 3}[narrowing]
    # The document's keys by rank, and each query's rank among them (the last three of four).
    keys, ranks = np.asarray([0, 2, 3, 5]), np.asarray([1, 2, 3])
    before, after = (window - 1, 0) if causal and window else (len(keys), 0) if causal else (window - 1,) * 2
    expected = np.zeros((1, 3, 6), bool)
    for query, rank in enumerate(ranks):
        expected[0, query, keys[max(rank - before, 0):rank + after + 1]] = True
    if read == "the dense mask":
        got = cross_document_mask(documents, causal=causal, sliding_window=window)[:, 0]
    else:
        runs = jnp.asarray([[0, 6]], jnp.int32) if read.endswith("every key") else None
        got = attention_masks.dense(attention_masks.key_spans(
            3, 6, causal=causal, sliding_window=window, segment_ids=documents, key_runs=runs))
    np.testing.assert_array_equal(np.asarray(got), expected)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("read", ["the dense mask", "the dense mask from its key starts", "an xla call",
                                  "an xla call from its key starts"])
def test_a_causal_cross_calls_dense_mask_takes_its_documents_rows_split_unlike(read):
    """Row 21506: a causal cross call of no runs (its mask dense, `documents.cross_document_mask`, as an xla
    call builds it) on an Explicit mesh of data and sequence, its query documents' rows split over data and
    its key documents' over sequence, or (row 21520) its tokens' and both documents' rows over data and its
    key starts' over sequence: the mask is the spans' own, the two sides and the starts laid at one
    placement (the dense route's mask and starts composed apart met on two splits), and it and the call
    compute what they do off any mesh."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.documents import CrossDocuments, cross_document_mask

    rng = np.random.default_rng(21506)
    rows, queries, keys = 4, 8, 16
    query_documents = jnp.asarray(np.sort(rng.integers(1, 4, (rows, queries)), axis=1), jnp.int32)
    key_documents = jnp.asarray(np.sort(rng.integers(1, 4, (rows, keys)), axis=1), jnp.int32)
    query = jnp.asarray(rng.normal(size=(rows, queries, 2, 16)), jnp.float32)
    key, value = (jnp.asarray(rng.normal(size=(rows, keys, 2, 16)), jnp.float32) for _ in range(2))

    starts = jnp.asarray([0, 2, 5, 1], jnp.int32)
    started = read.endswith("starts")

    def computed(query, key, value, query_documents, key_documents, starts):
        documents = CrossDocuments(query_documents, key_documents)
        if read == "the dense mask":
            return cross_document_mask(documents, causal=True, sliding_window=None)
        if read.startswith("the dense mask"):
            return cross_document_mask(documents, causal=True, sliding_window=None, starts=starts)
        return attention.scaled_dot_product_attention(
            query, key, value, segment_ids=query_documents, key_segment_ids=key_documents, causal=True,
            key_value_seq_starts=starts if started else None, implementation="xla")

    alone = computed(query, key, value, query_documents, key_documents, starts)
    mesh = jax.make_mesh((2, 2), ("data", "sequence"), (AxisType.Explicit,) * 2)
    with jax.set_mesh(mesh):
        by_data, by_sequence = (NamedSharding(mesh, PartitionSpec(axis)) for axis in ("data", "sequence"))
        # From its key starts: the tokens and both documents' rows along data, the starts' along sequence.
        tokens = (query, key, value)
        operands = (*((jax.device_put(x, by_data) for x in tokens) if started else tokens),
                    jax.device_put(query_documents, by_data),
                    jax.device_put(key_documents, by_data if started else by_sequence),
                    jax.device_put(starts, by_sequence))
        found = jax.jit(computed)(*operands)
    np.testing.assert_array_equal(np.asarray(found), np.asarray(alone))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("layout", ["groups along data, slots every row's",
                                    "groups along data and tensor, slots every row's",
                                    "groups along tensor, slots each row's along data"])
def test_a_group_table_beside_slots_is_read_on_each_devices_own_rows_and_queries(layout):
    """An xla attention call of 32 queries over 64 keys on an Explicit mesh of a data axis of two and a tensor
    axis of two beside a sequence axis of one, its rows split along data and its positions along tensor, its
    block groups `[B, K]` and query slots (each query's own key, `[1, Q]` every row's or `[B, Q]` each row's)
    given split otherwise (along data, along data and tensor, along tensor; the slots on the queries or
    along data). Every id is placed as the queries lie (`attention_parallel._id_placed`) and the call's
    bounds at one placement of its rows and queries (`attention_masks._query_plan`), so each device reads
    its own rows' groups at its own queries' slots (`_per_query`) and its own rows' and queries' mask and
    reads (`_on_shards`): never the group table gathered across data, nor any query-side array gathered
    across tensor. It computes what the call off any mesh does, forward and back."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.telemetry import hlo

    rng = np.random.default_rng(21383)
    query = jnp.asarray(rng.normal(size=(4, 32, 2, 16)), jnp.float32)
    key, value = (jnp.asarray(rng.normal(size=(4, 64, 2, 16)), jnp.float32) for _ in range(2))
    run = np.arange(64) // 8
    # Each row's blocks of eight, the odd ones in alternate rows and the even ones in the others.
    groups = jnp.asarray(np.stack([np.where(run % 2 == row % 2, run, -1) for row in range(4)]), jnp.int32)
    slots = 32 + jnp.arange(32, dtype=jnp.int32)[None]
    if layout.endswith("each row's along data"):
        slots = jnp.broadcast_to(slots, (4, 32))

    def attended(query, key, value, groups, slots):
        return attention.scaled_dot_product_attention(query, key, value, causal=True, block_groups=groups,
                                                      query_slots=slots, implementation="xla")

    pulled = _pulled_back(attended)

    alone = jax.jit(pulled)(query, key, value, groups, slots)
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 1, 2), ("data", "sequence", "tensor"),
                axis_types=(AxisType.Explicit,) * 3)
    positions = ("sequence", "tensor")
    grouped, slotted = {
        "groups along data, slots every row's": (PartitionSpec("data", positions),
                                                 PartitionSpec(None, positions)),
        "groups along data and tensor, slots every row's": (PartitionSpec(("data", "tensor")),
                                                            PartitionSpec(None, positions)),
        "groups along tensor, slots each row's along data": (PartitionSpec("tensor"), PartitionSpec("data")),
    }[layout]
    with jax.set_mesh(mesh):
        laid = NamedSharding(mesh, PartitionSpec("data", positions))
        held = (*(jax.device_put(each, laid) for each in (query, key, value)),
                jax.device_put(groups, NamedSharding(mesh, grouped)),
                jax.device_put(slots, NamedSharding(mesh, slotted)))
        step = jax.jit(pulled)
        found = step(*held)
        (module,) = hlo.compiled_modules(step.lower(*held).compile())
    for got, expected in zip(found, alone, strict=True):
        assert_rows_near(got, expected, layout, scaled=2e-6)
    assert tuple(found[0].sharding.spec)[:2] == ("data", "tensor"), found[0].sharding
    gathered = [tuple(op.proto.shape.dimensions) for op in hlo.instructions(module)
                if op.opcode.startswith("all-gather")]
    # A query-side array gathered across tensor holds every one of the 32 queries beside its rows.
    assert groups.shape not in gathered and not [shape for shape in gathered if shape[1:2] == (32,)], gathered


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("biased", ["[Q, K] over the data axis", "[K] replicated"])
@pytest.mark.parametrize("values", ["placed as the keys", "on no mesh"])
def test_an_attention_whose_queries_split_their_positions_over_an_axis_more_keeps_their_rows_on_it(
        values, biased):
    """An attention call on an Explicit mesh of a sequence axis of one device, a data axis of two and a
    tensor axis of two, its queries' positions split over all three and its keys' over the sequence and
    tensor axes, its values placed as the keys or on no mesh (a jit's closure's), with a dense bias `[Q, K]`
    its queries' positions split over the data axis, or `[K]` replicated (broadcast to the logits, its
    keys' positions alone): the tensor axis, which their logits would hold twice, comes off the keys' alone,
    and the queries keep every axis they split, data and tensor, and the bias its data axis, each device
    taking its own queries' rows, a value placed nowhere as it is; it computes what the call off any mesh
    does, bit for bit, its output split as its queries are, neither the queries nor the bias gathered."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.telemetry import hlo

    rng = np.random.default_rng(21065)
    query, key, value = (jnp.asarray(rng.normal(size=(2, 64, 2, 16)), jnp.bfloat16) for _ in range(3))
    segments = jnp.asarray(np.repeat([[1] * 40 + [2] * 24], 2, axis=0), jnp.int32)
    dense = biased == "[Q, K] over the data axis"
    bias = jnp.asarray(rng.normal(size=(64, 64) if dense else (64,)), jnp.float32)

    def attended(query, key, value, segments, bias):
        return attention.scaled_dot_product_attention(query, key, value, causal=True, segment_ids=segments,
                                                      bias=bias, implementation='xla')

    alone = jax.jit(attended)(query, key, value, segments, bias)
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(1, 2, 2), ("sequence", "data", "tensor"),
                axis_types=(AxisType.Explicit,) * 3)
    queries = NamedSharding(mesh, PartitionSpec(None, ("sequence", "data", "tensor")))
    keys = NamedSharding(mesh, PartitionSpec(None, ("sequence", "tensor")))
    with jax.set_mesh(mesh):
        held = (jax.device_put(query, queries), jax.device_put(key, keys),
                None if values == "on no mesh" else jax.device_put(value, keys),
                jax.device_put(segments, keys),
                jax.device_put(bias, NamedSharding(mesh, PartitionSpec("data" if dense else None))))
        step = jax.jit(lambda query, key, value_held, segments, bias: attended(
            query, key, value if value_held is None else value_held, segments, bias))
        found = step(*held)
        (module,) = hlo.compiled_modules(step.lower(*held).compile())
    np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(alone, np.float32))
    assert found.sharding.spec[1] == ("data", "tensor"), found.sharding
    gathered = [tuple(op.proto.shape.dimensions) for op in hlo.instructions(module)
                if op.opcode.startswith("all-gather")]
    # The bias whole, or a row's queries gathered over the tensor axis (each device's share of the data
    # axis's rows of positions, `[B, 32, H, D]`): neither.
    assert (64, 64) not in gathered and (2, 32, 2, 16) not in gathered, gathered


def test_the_paged_decode_kernel_holds_every_order(edge: str | None = None, bf16: bool = False):
    """`kv_cache.rime_paged` holds every derivative order, over 16-key pages in fp32 (CPU) and 64-key pages
    in bf16 (a GPU's cell)."""
    page = 64 if bf16 else 16
    with ahead_on_the_host(wherever=True):
        table = jnp.asarray([[2, 0], [0, 3]], jnp.int32)
        lengths = jnp.asarray([page + 5, 2 * page], jnp.int32)
    shapes = ((2, 4, 64), (2, 4, page, 64), (2, 4, page, 64), (4,))

    def inputs(seed: int, scale: float) -> tuple:
        primals = normal_draw([2660, seed], *shapes, scale=scale)
        direction = normal_draw([2661, seed], *shapes, scale=scale)
        (cotangent,) = normal_draw([2662, seed], shapes[0])
        if bf16:
            with ahead_on_the_host(wherever=True):
                primals, direction = ((*(x.astype(jnp.bfloat16) for x in drawn[:3]), drawn[3])
                                      for drawn in (primals, direction))
                cotangent = cotangent.astype(jnp.bfloat16)
        return primals, direction, cotangent

    def paged(query, key, value, sinks):
        def local(q_in, k_in, v_in, lens_in, tab_in, sinks_in):
            return kv_cache.rime_paged(None)(q_in, k_in, v_in, tab_in, lens_in, None, sinks_in)

        laid = shard_specs(query.shape, paged=True, groups=1)
        return manual_map(local, (laid.queries, laid.pools, laid.pools, laid.rows, laid.rows, laid.heads),
                          laid.queries)(query, key, value, lengths, table, sinks)

    def plain(query, key, value, sinks):
        keys, values = (jnp.repeat(jnp.moveaxis(pool[:, table], 0, 3).reshape(2, 2 * page, 2, 64), 2, axis=2)
                        for pool in (key, value))
        logits = jnp.einsum("rhd,rkhd->rhk", query, keys) * 64 ** -0.5
        logits = jnp.where(jnp.arange(keys.shape[1]) < lengths[:, None, None], logits, -jnp.inf)
        sunk = jnp.broadcast_to(sinks[None, :, None], (2, 4, 1))
        weights = jax.nn.softmax(jnp.concatenate([logits, sunk], axis=-1), axis=-1)[..., :-1]
        return jnp.einsum("rhk,rkhd->rhd", weights, values)

    for edge_name in (("normal",) if edge is None else (edge,)):
        assert_drawn_contract(paged, inputs, SCALES[edge_name],
                              f"the paged decode kernel {edge_name} {'bf16' if bf16 else 'fp32'}",
                              truth_fn=plain, plain_fn=plain, seeds=8)


def test_the_sparse_latent_kernel_holds_every_order():
    """`sparse_selection.rime_context` holds every non-interpreted-remat derivative order."""
    from dew.nn import sparse_selection

    shapes = ((1, 3, 2, 32), (1, 3, 2, 32), (1, 3, 32), (1, 3, 32))
    selected = jnp.asarray([[[0, -1], [1, 0], [2, 0]]], jnp.int32)
    scale = 64 ** -0.5

    def inputs(seed, size: float) -> tuple:
        primals, direction = (tuple(x.astype(jnp.bfloat16)
                                    for x in normal_draw([tag, seed], *shapes, scale=size))
                              for tag in (9023, 9024))
        (cotangent,) = normal_draw([9025, seed], (1, 3, 2, 32))
        return primals, direction, cotangent.astype(jnp.bfloat16)

    def sparse(absorbed, query_rot, latent, rot):
        return sparse_selection.rime_context(scale, None, 4)(absorbed, query_rot, latent, rot, selected)

    def plain(absorbed, query_rot, latent, rot):
        at = jnp.maximum(selected, 0)
        keys, rots = (jax.vmap(lambda rows, where: rows[where])(table, at) for table in (latent, rot))
        logits = (jnp.einsum("bqhr,bqkr->bqhk", absorbed, keys)
                  + jnp.einsum("bqhp,bqkp->bqhk", query_rot, rots)) * scale
        logits = jnp.where(selected[:, :, None, :] >= 0, logits, -jnp.inf)
        return jnp.einsum("bqhk,bqkr->bqhr", jax.nn.softmax(logits, axis=-1), keys)

    with generation.assumed("sm80"):
        assert_drawn_contract(sparse, inputs, 1.0, "the sparse latent kernel",
                              truth_fn=plain, plain_fn=plain, seeds=8, taking=_SPARSE_ORDERS)


def test_sparse_latent_prefill_keeps_its_large_query_batch_on_rime():
    from kernel_compile import lowered_for

    from dew.nn.sparse_selection import sparse_latent_attention
    from dew.telemetry import hlo

    def sparse(*args):
        return sparse_latent_attention(*args, scale=192 ** -0.5)

    rows, length, heads, rank = 16, 4096, 16, 128
    specs = [jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in (
        (rows, length, heads, 128), (rows, length, heads, 64), (rows, length, rank), (rows, length, 64),
        (rank, heads, 128), (rank, heads, 128))]
    table = jax.ShapeDtypeStruct((rows, length, 256), jnp.int32)
    with generation.routes() as routes:
        lowered = lowered_for(sparse, (*specs, table), "sm90")
    assert any(r.kernel == "rime" and r.choice == generation.Choice.SPARSE_ATTENTION for r in routes), routes
    module, = hlo.compiled_modules(lowered.compile())
    entry = {op.name: op for op in hlo.instructions(module) if op.entry}
    assert any(tuple(entry[name].proto.shape.dimensions) == (rows * length, table.shape[-1])
               for op in entry.values() if op.custom_call_target == "__rime$kernel" for name in op.operands)


def test_a_fused_attention_call_in_forward_mode_holds_every_order():
    """`attention.forward_differentiable` holds every derivative order."""
    shape = (1, 16, 2, 16)

    def fwd_diff(query, key, value):
        return attention.forward_differentiable(
            lambda q, k, v: attention.scaled_dot_product_attention(q, k, v, implementation="rime"),
            lambda q, k, v: attention.scaled_dot_product_attention(q, k, v, implementation="reference"),
            query, key, value)

    assert_drawn_contract(fwd_diff, attention_inputs(2654, shape), 1.0,
                          "a fused call in forward mode",
                          truth_fn=plain_attention, plain_fn=plain_attention, seeds=FEWEST_SEEDS)


def test_the_tpu_flash_fallback_holds_its_reverse_orders():
    """Reverse-only `attention_tpu.pallas_flash_attention` (upstream's flash kernel and its backward, which a
    bias sends a TPU call to, here a zero one), interpreted off a TPU forward and backward, holds contract
    reverse orders."""
    shape = (1, 128, 2, 64)
    bias = jnp.zeros((1, 2, 128, 128), jnp.float32)

    def flashed(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, implementation="tpu", bias=bias)

    assert_drawn_contract(flashed, attention_inputs(20942, shape), 1.0, "the tpu flash fallback",
                          truth_fn=plain_attention, plain_fn=plain_attention, seeds=FEWEST_SEEDS,
                          without=REVERSE_ONLY)


def test_a_quantized_attention_holds_every_order():
    """`attention_quantized.attend` (Rime's quantized forward, Qwix's straight-through rule's derivatives, its
    first-order reverse that rule's pullback) holds every order, forward mode among them."""
    shape = (1, 16, 2, 16)
    causal_spans = attention_masks.spans(16, 16, 1, causal=True)

    def plain_causal(query, key, value):
        causal = jnp.tril(jnp.ones((16, 16), bool))
        logits = jnp.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5
        return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(jnp.where(causal, logits, -jnp.inf), axis=-1),
                          value)

    def quantized(query, key, value):
        return attention_quantized.attend(query, key, value, causal_spans)

    assert_drawn_contract(quantized, attention_inputs(4858, shape), 1.0, "quantized attention",
                          truth_fn=plain_causal, plain_fn=plain_causal)


def test_quantized_mask_fill_weighs_hidden_values_and_their_gradients():
    """An int8 quantized model's attention under a zero fill of every logit (`mask_fill`), whose quantized
    launch runs with Qwix's dispatch suspended (`dew._cache.unintercepted`) and its reverse taken once the
    model's call returned: the rules its call answered are held within it, so it weighs the hidden values
    as the unmasked call does, forward and back; and so it does within another provider's module (an int8
    one Qwix quantizes directly, whose interception stands beside its own), the rules both answer held
    alike. An fp8 provider's rule is one Rime's quantized attention refuses (`AttentionCase.quantized`)."""
    qwix = pytest.importorskip("qwix")
    from dew.quantization import Quantization

    class Model(nn.Module):
        @nn.compact
        def __call__(self, value, causal):
            zeros = jnp.zeros_like(value)
            return attention.scaled_dot_product_attention(
                zeros, zeros, value, implementation="rime", causal=causal, mask_fill=0.0 if causal else None)

    class Around(nn.Module):
        inner: nn.Module

        @nn.compact
        def __call__(self, value, causal):
            return self.inner(value, causal)

    value = jnp.eye(16, dtype=jnp.bfloat16)[None, :, None, :]
    rule = qwix.QtRule(module_path=".*", weight_qtype=jnp.int8, act_qtype=jnp.int8)
    int8 = Quantization(dtype="int8").apply(Model())

    def runs(model):
        variables = model.init(jax.random.key(0), value, causal=False)

        def run(*, causal):
            out, pull = jax.vjp(lambda x: model.apply(variables, x, causal), value)
            return out, *pull(jnp.ones_like(out).at[:, 1:].set(0))

        return run(causal=True), run(causal=False)

    # Every logit is zero. A zero fill therefore gives exactly the unmasked scores.
    for model in (int8, qwix.quantize_model(Around(int8), qwix.QtProvider([rule]))):
        filled, unmasked = runs(model)
        for actual, expected in zip(filled, unmasked, strict=True):
            np.testing.assert_array_equal(actual, expected, strict=True)


def test_a_quantized_attention_step_is_taken_again_with_no_trace():
    """An int8 quantized model's attention (Rime's quantized launch under Qwix's rule) stepped through
    `dew.jit`: the rule the model's own provider answers within it (`dew.nn.qwix_rules.qwix_rule`) is its own,
    never the step's, where Qwix answers none, so the step's program is taken again at the next identical
    call with no trace (`executable_only`)."""
    pytest.importorskip("qwix")
    import dew
    from dew.quantization import Quantization
    from dew.telemetry.compiles import executable_only

    class Model(nn.Module):
        @nn.compact
        def __call__(self, value):
            zeros = jnp.zeros_like(value)
            return attention.scaled_dot_product_attention(zeros, zeros, value, implementation="rime",
                                                          causal=True)

    model = Quantization(dtype="int8").apply(Model())
    value = jnp.eye(16, dtype=jnp.bfloat16)[None, :, None, :]
    variables = model.init(jax.random.key(0), value)

    def stepped(x):
        out, pull = jax.vjp(lambda x: model.apply(variables, x), x)
        return out, pull(jnp.ones_like(out))[0]

    step = dew.jit(stepped)
    first = step(value)
    with executable_only():
        again = step(value)
    for one, other in zip(first, again, strict=True):
        np.testing.assert_array_equal(np.asarray(one), np.asarray(other), strict=True)


class _CausalOnValues(nn.Module):
    """Causal attention on Rime of zero queries and keys over `value`, its rows' cumulative means; and the
    pullback of a `cotangent` taken within the call (`pulled`)."""

    @nn.compact
    def __call__(self, value):
        zeros = jnp.zeros_like(value)
        return attention.scaled_dot_product_attention(zeros, zeros, value, implementation="rime", causal=True)

    def pulled(self, value, cotangent):
        _, pullback = jax.vjp(lambda held: self.__call__(held), value)
        return pullback(cotangent)[0]


class _DeclaredOnValues(_CausalOnValues):
    """`_CausalOnValues` whose call is a declared derivative's (`derivatives.declared_derivative`): its
    forward saves the values, its backward pulls its cotangent back through the call again, a vjp traced
    where the reverse runs, after the model's call returned."""

    @nn.compact
    def __call__(self, value):
        from dew.nn.derivative_kinds import Protected
        from dew.nn.derivatives import declared_derivative

        def causal(held):
            zeros = jnp.zeros_like(held)
            return attention.scaled_dot_product_attention(zeros, zeros, held, implementation="rime",
                                                          causal=True)

        def backward(saved, cotangent):
            return jax.vjp(causal, saved)[1](cotangent)

        return declared_derivative(Protected(), causal, lambda held: (causal(held), held), backward)(value)


def _launched(fn, *args) -> list:
    """The Rime launches `fn` of abstract `args` lowers to for an H100 (compile-only), each by its name and
    config, in program order."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls

    return [(call.name, call.config) for call in kernel_calls(lowered_for(fn, args, "sm90"))
            if call.kind == "rime"]


@pytest.mark.parametrize("kind", ["QtProvider", "QuantizationProvider"])
def test_a_direct_qwix_quantized_models_attention_takes_its_rule_as_dews_quantization_does(kind):
    """A model Qwix quantizes directly (`qwix.quantize_model`, which sets none of Dew's quantization
    contexts), its attention on Rime, lowered for an H100: the rule at its call takes it to Rime's quantized
    launch (`attention_quantized.quantizing`) as Dew's own quantization (`Quantization.apply`) does, the two
    lowering to the same launches, neither the plain model's; the rule, matching Dew's attention alone, is
    one its provider counts used (`get_unused_rules`); alike under Qwix's base provider, which intercepts its
    rule queries alone, never JAX's products."""
    qwix = pytest.importorskip("qwix")
    from dew.quantization import Quantization

    rule = qwix.QtRule(module_path=".*", weight_qtype=jnp.int8, act_qtype=jnp.int8)
    provider = getattr(qwix, kind)([rule])
    value = jax.ShapeDtypeStruct((1, 128, 2, 64), jnp.bfloat16)
    direct, wrapped, plain = (
        _launched(lambda x, model=model: model.apply({}, x), value)
        for model in (qwix.quantize_model(_CausalOnValues(), provider),
                      Quantization(dtype="int8").apply(_CausalOnValues()), _CausalOnValues()))
    assert direct == wrapped != plain, (direct, wrapped, plain)
    assert not provider.get_unused_rules()


@pytest.mark.parametrize("staged", ["vjp", "checkpointed", "declared", "declared, Qwix directly",
                                    "declared, within another provider", "declared plain, within a provider"])
def test_a_quantized_attentions_reverse_taken_past_its_call_is_its_calls_own(staged):
    """An int8 quantized model's attention (Rime's quantized launch under Qwix's rule, `Quantization.apply`,
    or Qwix's own `quantize_model`) whose reverse runs after the model's call returned (`jax.vjp` around it,
    a remat recomputing its forward there too, a declared derivative's backward pulling it back again once
    Qwix's interception ended with the call, `_DeclaredOnValues`: the rules its call held,
    `dew._cache.QWIX_RULES`; its pullback taken within another provider's module, whose rule quantizes
    nothing, alike), lowered for an H100: its forward and reverse launch what its call does within the
    provider (`pulled`), the quantized launch's forward and straight-through reverse, never a plain
    attention's that a rule asked past its provider takes."""
    qwix = pytest.importorskip("qwix")
    from dew.quantization import Quantization

    declared = _DeclaredOnValues() if staged.startswith("declared") else _CausalOnValues()
    rule = qwix.QtRule(module_path=".*", weight_qtype=jnp.int8, act_qtype=jnp.int8)
    direct = "Qwix" in staged or "another" in staged
    model = (declared if "plain" in staged
             else qwix.quantize_model(declared, qwix.QtProvider([rule])) if direct
             else Quantization(dtype="int8").apply(declared))
    value = jax.ShapeDtypeStruct((1, 128, 2, 64), jnp.bfloat16)

    def past(x, cotangent):
        called = functools.partial(model.apply, {})
        _, pullback = jax.vjp(jax.checkpoint(called) if staged == "checkpointed" else called, x)
        return pullback(cotangent)[0]

    taken = past
    if "another" in staged:
        class Pulling(nn.Module):
            # Its pullback of the int8 model taken within its own provider's module.
            @nn.compact
            def __call__(self, x, cotangent):
                return past(x, cotangent)

        none = qwix.QtRule(module_path="^none$", weight_qtype=jnp.int8, act_qtype=jnp.int8)
        pulling = qwix.quantize_model(Pulling(), qwix.QtProvider([none]))
        taken = functools.partial(pulling.apply, {})
    def pulled_plain(x, cotangent):
        # A plain model's pullback, made outside any provider, taken within an int8 one's module.
        _, pullback = jax.vjp(functools.partial(model.apply, {}), x)

        class Pulled(nn.Module):
            @nn.compact
            def __call__(self, cotangent):
                return pullback(cotangent)[0]

        return qwix.quantize_model(Pulled(), qwix.QtProvider([rule])).apply({}, cotangent)

    if "plain" in staged:
        taken = pulled_plain

    def within(x, cotangent):
        return model.apply({}, x, cotangent, method=_CausalOnValues.pulled)

    assert _launched(taken, value, value) == _launched(within, value, value)


def _quantized_attention(**call):
    """An int8 Qwix model's call on Rime's quantized launch (`attention_quantized`) and its variables at
    `query`, `key`, `value` and `valid`, the call's other arguments `call`."""
    pytest.importorskip("qwix")
    from dew.quantization import Quantization

    class Model(nn.Module):
        @nn.compact
        def __call__(self, query, key, value, valid):
            return attention.scaled_dot_product_attention(query, key, value, implementation="rime",
                                                          key_valid=valid, **call)

    return Quantization(dtype="int8").apply(Model())


def test_a_quantized_call_pulls_no_hidden_key_of_any_head_back():
    """An int8 Qwix model's call with a key validity of each query head's own (`[B, H, K]`), each head
    seeing every fourth key from its own: in its straight-through pullback no key a head hides takes a
    gradient through it (`attention_masks.by_key_head`), and every key it sees does, of its keys and of
    their values."""
    model = _quantized_attention()
    keys = jax.random.split(jax.random.key(20853), 4)
    query, key, value, cotangent = (jax.random.normal(each, (1, 64, 4, 64), jnp.bfloat16) for each in keys)
    valid = jnp.arange(64) % 4 == jnp.arange(4)[:, None]
    variables = model.init(jax.random.key(0), query, key, value, valid[None])
    _, pull = jax.vjp(lambda q, k, v: model.apply(variables, q, k, v, valid[None]), query, key, value)
    _, d_key, d_value = pull(cotangent)
    for gradient in (d_key, d_value):
        reached = np.abs(np.asarray(gradient[0], np.float32)).sum(-1).T
        assert not reached[~np.asarray(valid)].any() and reached[np.asarray(valid)].all(), reached


def test_a_quantized_call_reads_each_query_heads_key_validity_forward_and_back():
    """An int8 Qwix model's call on Rime's quantized launch, four query heads over two key heads, with a key
    validity of each query head's own (`[B, H, K]`): each head's output and query gradient are those of its
    own validity shared by every head, in its straight-through pullback as in its forward
    (`attention_masks.by_key_head`)."""
    model = _quantized_attention()
    keys = jax.random.split(jax.random.key(20806), 3)
    query = jax.random.normal(keys[0], (1, 64, 4, 64), jnp.bfloat16)
    key, value = (jax.random.normal(each, (1, 64, 2, 64), jnp.bfloat16) for each in keys[1:])
    at = jnp.arange(64)
    valid = (at % 4 == jnp.arange(4)[:, None]) | (at < 8)
    variables = model.init(jax.random.key(0), query, key, value, valid[None])

    def pulled(valid):
        def loss(query):
            out = model.apply(variables, query, key, value, valid)
            return jnp.sum(jnp.asarray(out, jnp.float32) ** 2), out

        (_, out), d_query = jax.value_and_grad(loss, has_aux=True)(query)
        return out, d_query

    out, d_query = jax.jit(pulled)(valid[None])
    for head in range(4):
        alone, d_alone = jax.jit(pulled)(valid[None, head])
        np.testing.assert_array_equal(out[:, :, head], alone[:, :, head], strict=True)
        np.testing.assert_array_equal(d_query[:, :, head], d_alone[:, :, head], strict=True)


_HEAD_VALIDITY = {
    "each head's bits": (2, 2, 2, "bits"), "four heads' bits over two": (4, 2, 4, "bits"),
    "one head's bits": (4, 2, 1, "bits"), "four heads' validity": (4, 2, 4, None),
    "four heads' validity beside runs": (4, 2, 4, "runs"), "the rows' shared bits": (4, 2, 0, "bits"),
}
"""Each key validity a call states, by its query heads, key heads, the heads its validity holds (none: the
rows' shared `[B, K]`) and what it is read beside: run bits, runs or neither."""


@pytest.mark.parametrize("held", list(_HEAD_VALIDITY))
def test_rimes_launch_takes_each_query_heads_key_validity_forward_and_back_on_a_b300(held):
    """A call on Rime's launch over a key validity of each query head's own (`[B, H, K]`, one head's broadcast
    to every head, or the rows' shared `[B, K]`), beside run bits, runs or neither, its query heads as many as
    its key heads or twice, compiled for a B300 forward and back: Rime plans, emits and differentiates it,
    declining none of its launches, and the executable runs Rime's native attention forward and backward
    (`kernel_compile.native_kernels` of its assembled launches)."""
    from kernel_compile import lowered_for, native_kernels

    from dew.nn.kernels import assembled
    from dew.telemetry.instrumentation import declined_launches

    heads, kv_heads, valid_heads, beside = _HEAD_VALIDITY[held]
    shape = jax.ShapeDtypeStruct
    query, key = shape((1, 64, heads, 64), jnp.bfloat16), shape((1, 64, kv_heads, 64), jnp.bfloat16)
    valid = shape((1, valid_heads, 64) if valid_heads else (1, 64), jnp.bool_)
    words = shape((1, 2, 64), jnp.int32)

    def pulled(query, key, value, valid, words, cotangent):
        runs = (attention_masks.KeyBits(words, reads=2) if beside == "bits" else
                jnp.asarray([[35, 36], [5, 6]], jnp.int32) if beside == "runs" else None)
        out, pull = jax.vjp(lambda *operands: attention.scaled_dot_product_attention(
            *operands, implementation="rime", key_valid=valid, key_runs=runs), query, key, value)
        return out, *pull(cotangent)

    with generation.routes() as routes:
        compiled = lowered_for(pulled, (query, key, key, valid, words, query), "sm103").compile()
    assert any(r.choice == generation.Choice.ATTENTION and r.kernel == "rime" for r in routes), routes
    assert not declined_launches(compiled)
    native = native_kernels(assembled.binaries(compiled))
    assert any("_attn_fwd" in each for each in native) and any("_attn_bwd" in each for each in native), native


def test_a_quantized_call_of_wider_values_keeps_its_output_and_value_gradient_wide():
    """An int8 Qwix model's call of bf16 queries and keys over fp32 values: its output and its
    straight-through pullback in the values' dtype (`attention_quantized`), so a query whose window holds its
    own key alone reads its value's code and its weight's, each 127 of 127.5, in fp32 whole: as exactly as
    the fp32 reference staging the contract's roundings (the column's scale `max |v| / 127.5`, its column
    `scale / 127.5`, the codes' product times it), against (1 + 2^-10) * (127 / 127.5)^2 in float64, never a
    bf16 rounding of it (2^-9 away); and the value's gradient is its cotangent, 1 + 2^-10, whole."""
    model = _quantized_attention(causal=True, sliding_window=1)
    query = key = jnp.ones((1, 16, 2, 64), jnp.bfloat16)
    wide = 1 + 2.0 ** -10
    variables = model.init(jax.random.key(0), query, key, jnp.full((1, 16, 2, 64), wide, jnp.float32), None)

    def draw(seed):
        del seed
        return (jnp.full((1, 16, 2, 64), wide, jnp.float32),)

    def staged(value):
        column = value * jnp.float32(1 / 127.5) * jnp.float32(1 / 127.5)
        return jnp.float32(127 * 127) * column

    def exact(value):
        return jnp.full(value.shape, wide * (127 / 127.5) ** 2, jnp.float64)

    assert_as_exact(lambda value: jnp.asarray(model.apply(variables, query, key, value, None)), staged, draw,
                    "a quantized call's fp32 values read whole", seeds=FEWEST_SEEDS, truth_fn=exact)
    value = draw(0)[0]
    out, pull = jax.vjp(lambda value: jnp.asarray(model.apply(variables, query, key, value, None)), value)
    assert out.dtype == jnp.float32, out.dtype
    np.testing.assert_array_equal(pull(value)[0], value, strict=True)


@pytest.mark.parametrize("exchange", [pytest.param("all-to-all", marks=pytest.mark.mesh(devices=2)),
                                      pytest.param("gather", marks=pytest.mark.mesh(devices=8))])
def test_each_query_heads_key_validity_splits_with_its_queries_through_a_sequence_exchange(exchange):
    """A key validity of each query head's own (`[B, H, K]`) splits with its queries' rows and heads through
    either sequence exchange (`attention_parallel._id_entries`): the call on a sequence mesh is on par with
    it on one device, forward and back. The all-to-all exchanges four query heads over two sequence shards;
    the gather takes six, which tensor times sequence does not divide, its rows and heads split."""
    from dew.nn.attention_parallel import exchanges_heads
    from dew.training import MeshSpec

    axes, heads = ({"sequence": 2}, 4) if exchange == "all-to-all" else (
        {"fsdp": 2, "tensor": 2, "sequence": 2}, 6)
    rows = axes.get("fsdp", 1)
    mesh = MeshSpec(**axes).build(jax.devices()[:int(np.prod(list(axes.values())))])

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 5)
        query = jax.random.normal(keys[0], (rows, 64, heads, 64), jnp.bfloat16)
        key, value = (jax.random.normal(each, (rows, 64, 2, 64), jnp.bfloat16) for each in keys[1:3])
        valid = jax.random.bernoulli(keys[3], 0.5, (rows, heads, 64)).at[..., 0].set(True)
        return query, key, value, valid, jax.random.normal(keys[4], query.shape, jnp.bfloat16)

    def pulled(implementation):
        def run(query, key, value, valid, cotangent):
            return with_gradients(lambda q, k, v: attention.scaled_dot_product_attention(
                q, k, v, causal=True, key_valid=valid, implementation=implementation))(query, key, value,
                                                                                     cotangent)
        return run

    traced = jax.jit(pulled("rime"))

    def on_the_mesh(*arguments):
        # The mesh set around the jitted call, never inside a trace (JAX's `set_mesh` refuses one).
        with jax.set_mesh(mesh):
            return traced(*arguments)

    with jax.set_mesh(mesh):
        query, key, *_ = draw(0)
        assert exchanges_heads(query, key, 2, masked=True) is (exchange == "all-to-all")
    assert_as_exact(as_given(on_the_mesh), jax.jit(pulled("rime")), draw,
                    f"each query head's key validity through the {exchange}", seeds=FEWEST_SEEDS,
                    truth_fn=pulled("reference"))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("axes", [{}, {"fsdp": 2}, {"tensor": 2}, {"sequence": 2}])
@pytest.mark.parametrize("held", ["other heads", "other rows"])
def test_a_key_validity_of_other_rows_or_heads_than_the_calls_is_refused_wherever_it_runs(axes, held):
    """Two heads' key validity `[B, 2, K]` beside four query heads, or two rows' beside four, holds no row or
    head of its own for half of the call's: the call refuses it before any route or split
    (`attention_parallel.check_rows`), on one device as on a mesh splitting the rows, the heads or the
    sequence, rather than read those rows' or heads' masks on every shard's."""
    from dew.training import MeshSpec

    rows, valid = ((1, jnp.ones((1, 2, 64), bool)) if held == "other heads"
                   else (4, jnp.ones((2, 4, 64), bool)))
    query, key = jnp.zeros((rows, 64, 4, 64), jnp.bfloat16), jnp.zeros((rows, 64, 2, 64), jnp.bfloat16)
    placed = jax.set_mesh(MeshSpec(**axes).build(jax.devices()[:2])) if axes else contextlib.nullcontext()
    with placed, pytest.raises(ValueError):
        jax.eval_shape(lambda: attention.scaled_dot_product_attention(
            query, key, key, causal=True, key_valid=valid, implementation="rime"))


SHARED_IDS = {
    "a key validity": {"key_valid": jnp.asarray([True, False])},
    "key places beside each row's query places": {
        "causal": True, "sliding_window": 2, "places": (jnp.asarray([[0, 5], [0, 5]]), jnp.asarray([0, 5]))},
    "the queries' documents beside each row's keys'": {
        "segment_ids": jnp.asarray([[1, 2]]), "key_segment_ids": jnp.asarray([[1, 2], [2, 1]])},
}


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("shared", list(SHARED_IDS))
def test_an_id_every_row_shares_is_read_whole_on_a_mesh_splitting_the_rows(shared):
    """An id every row shares beside two rows split over fsdp, each as long as the batch here: a `[K]` key
    validity, `[K]` key places beside `[B, Q]` query places (each leaf at its own rank), or one row's query
    documents beside each row's keys' (both sides over their common rows, `documents.document_ids`). Each
    shard reads the shared one whole (`attention_parallel.visibility_axes`), never as its rows' share of
    it, so the call on the mesh is on par with it on one device, and both with the reference, forward and
    back."""
    from dew.training import MeshSpec

    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        query, key, value, cotangent = (jax.random.normal(each, (2, 2, 2, 64), jnp.bfloat16) for each in keys)
        return query, key, value, cotangent

    def pulled(implementation):
        return with_gradients(lambda q, k, v: attention.scaled_dot_product_attention(
            q, k, v, implementation=implementation, **SHARED_IDS[shared]))

    traced = jax.jit(pulled("rime"))

    def on_the_mesh(*arguments):
        # The mesh set around the jitted call, never inside a trace (JAX's `set_mesh` refuses one).
        with jax.set_mesh(mesh):
            return traced(*arguments)

    assert_as_exact(as_given(on_the_mesh), jax.jit(pulled("rime")), draw,
                    f"{shared} every row shares beside rows split over fsdp", seeds=FEWEST_SEEDS,
                    truth_fn=pulled("reference"))


def _gated_attention(implementation, cos, sin, **options):
    from dew.nn.kernels.hooks import Hook, Kind, Side
    from dew.nn.mixers.attention import _gate_of
    from dew.nn.norms import RowNorm
    from dew.nn.rope import rotation_prologue

    def call(query, key, value, gate, query_weight, key_weight):
        rotate = functools.partial(rotation_prologue, cos, sin, query.shape[1],
                                   norm=RowNorm(1e-6, None, scale_offset=False, scale_after_cast=False))
        return attention.scaled_dot_product_attention(
            query, key, value, implementation=implementation, causal=True,
            query_prologue=rotate(weight=query_weight), key_prologue=rotate(weight=key_weight),
            output_hook=Hook(_gate_of("sigmoid"), (Side(gate, Kind.OUTPUT),)), **options)

    return with_gradients(call)


@pytest.mark.parametrize("dropping", [False, True], ids=["plain", "dropping"])
def test_a_gated_call_normed_and_rotated_takes_its_prologue_and_gate_in_rimes_launch(dropping):
    assert_gated_attention(64, dropping=dropping)


def assert_gated_attention(width: int, *, dropping: bool = False):
    """Check all six gradients, including a separate delta under dropout."""
    from dew.nn.rope import rotary_freqs

    tokens, heads = 64, 4
    cos, sin = rotary_freqs(jnp.arange(tokens), width, 10000.0, dtype=jnp.float32)
    dropped = ({"dropout_rate": 0.25, "dropout_rng": jax.random.key(3), "deterministic": False} if dropping
               else {})
    gated = functools.partial(_gated_attention, cos=cos, sin=sin, **dropped)

    def draw(seed):
        shape = (1, tokens, heads, width)
        keys = jax.random.split(jax.random.key(seed), 7)
        operands = [jax.random.normal(each, shape).astype(jnp.bfloat16) for each in keys[:4]]
        weights = [1.0 + 0.1 * jax.random.normal(each, (width,)) for each in keys[4:6]]
        return (*operands, *weights, jax.random.normal(keys[6], shape).astype(jnp.bfloat16))

    stated = _composites(jax.make_jaxpr(gated("rime"))(*draw(0)))
    by_direction = {each["direction"]: each for each in stated}
    assert {"forward", "delta", "backward"} <= set(by_direction), stated
    forward, backward = by_direction["forward"], by_direction["backward"]
    deltas = sorted((each.get("gate") or "", each.get("dropout") is not None) for each in stated
                    if each["direction"] == "delta")
    assert (forward["gate"], forward["query_norm"], forward["query_rope"]) == ("sigmoid", True, True), forward
    assert deltas == ([("", True), ("sigmoid", False)] if dropping else [("sigmoid", False)]), deltas
    assert (backward["query_rope"], backward["key_rope"]) == (True, True), backward
    assert_as_exact(jax.jit(gated("rime")), jax.jit(gated("reference" if dropping else "xla")), draw,
                    f"gated, normed and rotated rime {width}, {'dropping' if dropping else 'plain'}",
                    seeds=FEWEST_SEEDS)


def test_a_call_placed_on_a_compile_only_gpu_chooses_its_kernels_for_that_gpu():
    query = jax.ShapeDtypeStruct((1, 64, 4, 64), jnp.bfloat16)
    with jax.default_device(generation.compile_only_gpus("sm90", 1)[0]), generation.routes() as taken:
        assert generation.device_generation() == generation.lowering_generation() == "sm90"
        # An H100's reference (`attention_kernels.REFERENCES`): FlashAttention-3 takes a bf16 call.
        assert attention.resolve_implementation("auto", query, query, published=False).kernel == "flash"
        assert attention_kernels.cudnn_max_head_dim() == 256
        jax.eval_shape(lambda q: attention.scaled_dot_product_attention(q, q, q), query)
    assert taken and all(route.target == "sm90" for route in taken), taken


def _routed(implementation: str, query, key, **facts) -> str:
    from dew.nn.kernels.selection import Unlowerable

    try:
        return attention.resolve_implementation(implementation, query, key, published=False, **facts).kernel
    except Unlowerable as refused:
        return refused.kernel


@pytest.mark.parametrize(("target", "portable", "dtype", "rows", "queries", "width", "taken"), [
    ("sm90", False, jnp.bfloat16, 4, 1024, 128, "flash"),
    ("sm100", False, jnp.bfloat16, 8, 2048, 128, "cudnn"),
    ("sm103", False, jnp.bfloat16, 2, 8192, 256, "cudnn"),
    ("sm103", True, jnp.bfloat16, 2, 8192, 256, "rime"),
    ("sm80", False, jnp.bfloat16, 4, 1024, 64, "flash"), ("sm80", False, jnp.float32, 4, 1024, 64, "rime"),
    ("sm100", False, jnp.float32, 8, 2048, 128, "rime"), ("sm90", False, jnp.float32, 4, 1, 128, "rime"),
    ("sm120", False, jnp.bfloat16, 4, 1024, 128, "rime"),
    ("sm103", False, jnp.bfloat16, 2, 8192, "band", "rime"),
    ("sm103", False, jnp.bfloat16, 2, 8192, "dense", "cudnn"),
    ("sm103", False, jnp.bfloat16, 2, 8192, "documents", "rime"),
], ids=["h100 bf16", "b200 bf16", "b300 bf16", "any b300 bf16", "a100 bf16", "a100 fp32", "b200 fp32",
        "h100 decode", "sm12x bf16", "b300 band bias", "b300 dense bias", "b300 aligned documents"])
def test_auto_attention_takes_the_reference_rimes_launch_is_measured_behind_where_it_takes_the_call(
        target, portable, dtype, rows, queries, width, taken):
    """An auto call's route on a GPU (`attention_kernels.REFERENCES`): the reference Rime's launch
    is measured behind there where it takes the call, FlashAttention on an A100 and an H100 and cuDNN on a
    B200 and a B300 (bf16), a bias written out among them; Rime's where it refuses it (fp32), in a program
    for any GPU of the generation, which holds no cuDNN plan (`portable`), on a generation whose default
    stays Rime's (sm12x, `attention_kernels.RIME_KEPT`), and for a compact bias (a band of 256 keys a query)
    or another sequence's documents aligned to their last keys (`CrossDocuments`), which Rime's launch reads
    as stated and the reference written out `[B, H, Q, K]`; cuDNN named takes those documents still, as that
    mask."""
    from dew.nn.documents import CrossDocuments

    operand, width = (width, 128) if width in ("band", "dense", "documents") else (None, width)
    query = jax.ShapeDtypeStruct((rows, queries, 32, width), dtype)
    keys = 4096 if queries == 1 else queries
    key = jax.ShapeDtypeStruct((rows, keys, 8, width), dtype)
    facts = ({"key_value_seq_lengths": jax.ShapeDtypeStruct((rows,), jnp.int32)} if queries == 1
             else {"causal": True})
    if operand == "band":
        facts["bias"] = attention.BandBias(jax.ShapeDtypeStruct((rows, 32, queries, 256), jnp.float32),
                                           jax.ShapeDtypeStruct((rows, queries), jnp.int32))
    elif operand == "dense":
        facts["bias"] = jax.ShapeDtypeStruct((rows, 32, queries, keys), dtype)
    elif operand == "documents":
        facts["segment_ids"] = CrossDocuments(*(np.ones((rows, length), np.int32)
                                                for length in (queries, keys)))
    with generation.assumed(target, portable=portable):
        assert _routed("auto", query, key, **facts) == taken
        assert operand != "documents" or _routed("cudnn", query, key, **facts) == "cudnn"


@pytest.mark.parametrize(("target", "scope"), [("sm90", "forward mode"), ("sm103", "forward mode"),
                                               ("sm90", "plain")],
                         ids=["an H100 in forward mode", "a B300 in forward mode", "an H100's plain jvp"])
def test_a_forward_derivative_of_attention_walks_rimes_key_blocks_where_its_reference_is_reverse_only(
        target, scope):
    """A bf16 causal call (one row of 8192 queries, 8 heads of 128) differentiated forward, compiled for an
    H100 or a B300: within a forward derivative's block (`forward_mode_attention`, an sCM student's JVP)
    Rime's, its launch walking its keys a block at a time for its value and its tangent, never the reference
    the call takes outside it (FlashAttention-3, cuDNN); and a plain `jax.jvp` of the H100's FlashAttention,
    a kernel of a reverse-only rule, its tangent Rime's meaning walked the same way
    (`attention.forward_differentiable`'s `own_reverse`) where a custom VJP refused it: no compiled value
    holds the call's `[B, H, Q, K]` scores. Its reverse mode stays FlashAttention's own, its forward and
    backward launches, no walk of Rime's beside them."""
    import math

    from kernel_compile import lowered_for

    from dew.telemetry import hlo

    query = jax.ShapeDtypeStruct((1, 8192, 8, 128), jnp.bfloat16)
    within = attention.forward_mode_attention if scope == "forward mode" else contextlib.nullcontext
    with generation.assumed(target):
        assert _routed("auto", query, query, causal=True) == {"sm90": "flash", "sm103": "cudnn"}[target]
        with within():
            assert _routed("auto", query, query, causal=True) == ("rime" if scope == "forward mode" else
                                                                  "flash")

    def attended(q, k, v):
        return attention.scaled_dot_product_attention(q, k, v, causal=True)

    def tangent(q, k, v):
        with within():
            return jax.jvp(attended, (q, k, v), (q, k, v))[1]

    compiled = lowered_for(tangent, (query, query, query), target).compile()
    scores = 8 * 8192 * 8192
    held = [tuple(op.proto.shape.dimensions) for module in hlo.compiled_modules(compiled)
            for op in hlo.instructions(module) if math.prod(op.proto.shape.dimensions) >= scores]
    assert not held, held
    if scope == "plain":
        from jax.extend.mlir import ir

        from dew.nn.kernels.lowered import reached_operations, rime_launch

        def flash_call(operation):
            if operation.name != "stablehlo.custom_call":
                return None
            target = ir.StringAttr(operation.attributes["call_target_name"]).value
            return target if "flash" in target else None

        def loss(q, k, v):
            return jnp.sum(attended(q, k, v).astype(jnp.float32))

        forward = lowered_for(attended, (query, query, query), target)
        trained = lowered_for(jax.grad(loss, argnums=(0, 1, 2)), (query, query, query), target)
        launched = reached_operations(forward, flash_call)
        assert launched and len(reached_operations(trained, flash_call)) > len(launched), launched
        assert not reached_operations(trained, rime_launch), reached_operations(trained, rime_launch)


def test_a_b300_calls_cudnn_default_lowers_where_this_hosts_cudnn_plans_and_refuses_elsewhere():
    """A bf16 causal call on a compile-only B300, whose default is cuDNN's (`REFERENCES`): it lowers
    on cuDNN where this host's cuDNN plans with no device (`dew._cache.deviceless_cudnn` None), and elsewhere
    refuses, naming cuDNN and why (`selection.Unlowerable`, row 4616): Rime's launch never lowers in its
    place."""
    from kernel_compile import lowered_for

    from dew import _cache
    from dew.nn.kernels.selection import Unlowerable

    query = jax.ShapeDtypeStruct((2, 1024, 32, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, 1024, 8, 128), jnp.bfloat16)

    def attended(q, k, v):
        return attention.scaled_dot_product_attention(q, k, v, causal=True)

    with generation.routes() as routes:
        if (why := _cache.deviceless_cudnn()) is None:
            lowered_for(attended, (query, key, key), "sm103")
        else:
            with pytest.raises(Unlowerable) as refused:
                lowered_for(attended, (query, key, key), "sm103")
            assert (refused.value.kernel, refused.value.why) == ("cudnn", why), refused.value
    taken = {route.kernel for route in routes if route.choice == generation.Choice.ATTENTION}
    assert taken <= {"cudnn"}, routes


def test_a_call_of_values_wider_than_its_query_is_no_fixed_scale_kernels_own():
    """A bf16 call on an A100 whose values (128 wide) are wider than its queries and keys (64), as a model
    of a wider `value_head_dim` makes: a kernel whose one head width scales its logits refuses it by its
    values' width (`attention_kernels.VALUE_WIDTH`), a call naming FlashAttention refused so, its auto route
    another's (Rime's), which lowers it; cuDNN, which takes the query's own scale beside one head width
    (`attention.one_head_width`), takes it named, on an A100 and an H100 alike."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.selection import KernelRefused

    query = jax.ShapeDtypeStruct((4, 1024, 16, 64), jnp.bfloat16)
    value = jax.ShapeDtypeStruct((4, 1024, 16, 128), jnp.bfloat16)
    with generation.assumed("sm80"):
        with pytest.raises(KernelRefused) as refused:
            attention.resolve_implementation("flash", query, query, value=value, causal=True,
                                             published=False)
        assert _routed("auto", query, query, value=value, causal=True) == "rime"
        assert _routed("cudnn", query, query, value=value, causal=True) == "cudnn"
    with generation.assumed("sm90"):
        assert _routed("cudnn", query, query, value=value, causal=True) == "cudnn"
    assert refused.value.first.code == "value_width", refused.value

    def attended(q, k, v):
        return attention.scaled_dot_product_attention(q, k, v, causal=True)

    lowered_for(attended, (query, query, value), "sm80")


@pytest.mark.parametrize("widths", [(64, 128), (128, 64)], ids=["wider values", "narrower values"])
def test_one_head_width_at_the_querys_scale_is_the_unpadded_attention(widths):
    """A causal bf16 call of queries and keys of one width and values of another, padded out to one head
    width at the query's own scale (`attention.one_head_width`, cuDNN's adapter) and run by jax.nn's
    attention at that scale, the padded value columns cropped: its output and gradients on par with the
    unpadded call's reference (Check 1), forward and back."""
    query_width, value_width = widths

    def padded(query, key, value):
        q, k, v, scale = attention.one_head_width(query, key, value)
        out = jax.nn.dot_product_attention(q, k, v, scale=scale, is_causal=True, implementation="xla")
        return out[..., :value.shape[-1]]

    def reference(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, causal=True,
                                                      implementation="reference")

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        q, k = (jax.random.normal(at, (2, 64, 4, query_width), jnp.bfloat16) for at in keys[:2])
        v, cotangent = (jax.random.normal(at, (2, 64, 4, value_width), jnp.bfloat16) for at in keys[2:])
        return q, k, v, cotangent

    assert_as_exact(jax.jit(with_gradients(padded)), jax.jit(with_gradients(reference)), draw,
                    f"one head width of {query_width}-wide queries and {value_width}-wide values",
                    seeds=FEWEST_SEEDS)


@pytest.mark.parametrize("implementation", ["auto", "xla", "reference"])
@pytest.mark.parametrize("key_width", [32, 1, 96])
@pytest.mark.parametrize("entry", ["scaled_dot_product_attention", "attention_kernel"])
def test_keys_of_another_width_than_their_queries_are_refused_before_routing(entry, implementation,
                                                                             key_width):
    """Keys of another width than their 64-wide queries, a call no attention computes, are refused before
    it routes (`attention.attention_kernel`, every entry's dispatch: a model's call and a direct one),
    whatever its kernel: one head width padded a narrower key out to the queries' width and read its zero
    columns as theirs, and a 1-wide key broadcast through the reference's product (rows 21627, 21684)."""
    query = jax.ShapeDtypeStruct((2, 32, 4, 64), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, 32, 2, key_width), jnp.bfloat16)
    value = jax.ShapeDtypeStruct((2, 32, 2, 32), jnp.bfloat16)

    def attended(q, k, v):
        return getattr(attention, entry)(q, k, v, causal=True, implementation=implementation)

    with pytest.raises(ValueError):
        jax.eval_shape(attended, query, key, value)


@pytest.mark.mesh(devices=2)
def test_a_sequence_split_call_of_unlike_head_widths_is_refused_before_its_masks_or_route(monkeypatch):
    """A causal call of 64-wide queries beside 32-wide keys over a two-way sequence axis is refused before it
    plans its shards' visibility (`attention._sequence_sharded`) or a kernel for a materialized mask
    (`kernel_for_materialized_mask`): the body's first read refuses it, as the dispatch's does a direct call
    (row 21684)."""
    from jax.sharding import AxisType

    from dew.mesh import SEQUENCE_AXIS

    planned = []
    monkeypatch.setattr(attention, "_sequence_sharded", lambda *args, **kwargs: planned.append("visibility"))
    monkeypatch.setattr(attention, "kernel_for_materialized_mask",
                        lambda *args, **kwargs: planned.append("kernel"))
    query = jax.ShapeDtypeStruct((1, 32, 4, 64), jnp.bfloat16)
    narrow = jax.ShapeDtypeStruct((1, 32, 2, 32), jnp.bfloat16)
    mesh = jax.make_mesh((2,), (SEQUENCE_AXIS,), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    with jax.set_mesh(mesh), pytest.raises(ValueError):
        jax.eval_shape(lambda q, k, v: attention.scaled_dot_product_attention(q, k, v, causal=True), query,
                       narrow, narrow)
    assert not planned, planned


@pytest.mark.gpu
@pytest.mark.generations("sm90")
def test_a_cudnn_call_of_values_wider_than_its_queries_is_the_unpadded_attention():
    """An H100's bf16 causal call naming cuDNN, its queries and keys 64 wide and its values 128, as a model
    of a wider `value_head_dim` makes: cuDNN runs it at one head width and the query's scale
    (`attention.one_head_width`), its output and gradients on par with the unpadded call's reference
    (Check 1)."""
    def cudnn(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, causal=True, implementation="cudnn")

    def reference(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, causal=True,
                                                      implementation="reference")

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        q, k = (jax.random.normal(at, (2, 512, 8, 64), jnp.bfloat16) for at in keys[:2])
        v, cotangent = (jax.random.normal(at, (2, 512, 8, 128), jnp.bfloat16) for at in keys[2:])
        return q, k, v, cotangent

    assert_as_exact(jax.jit(with_gradients(cudnn)), jax.jit(with_gradients(reference)), draw,
                    "cuDNN over 64-wide queries and 128-wide values", seeds=FEWEST_SEEDS)


def test_a_padded_sliding_call_of_wider_values_takes_a_route_keeping_them():
    """A bf16 sliding-window call (128) on an A100 over right-padded rows (`local_attention`'s banded and
    masked paths), its values (128 wide) wider than its queries and keys (64): its early, local and
    materialized-mask selectors read the call's own values (`attention.mask_kernel`'s `value`), so no fused
    kernel a value's width refuses is chosen where the dispatch would refuse it: its routes Rime's, and it
    lowers."""
    from kernel_compile import lowered_for

    from dew.nn.local_attention import local_attention

    query = jax.ShapeDtypeStruct((4, 1024, 16, 64), jnp.bfloat16)
    value = jax.ShapeDtypeStruct((4, 1024, 16, 128), jnp.bfloat16)
    valid = jax.ShapeDtypeStruct((4, 1024), jnp.bool_)

    def attended(q, k, v, real):
        return local_attention(q, k, v, window=128, valid=real, right_padded=True)

    with generation.routes() as routes:
        lowered_for(attended, (query, query, value, valid), "sm80")
    taken = {route.kernel for route in routes if route.choice == generation.Choice.ATTENTION}
    assert taken == {"rime"}, routes


def test_a_mixer_under_a_callers_mask_of_wider_values_takes_a_route_keeping_them():
    """An attention layer of 128-wide values over 64-wide heads in bf16 on an A100, its call stating its
    visibility as a caller's pairwise mask (its mask kernel, `CausalSelfAttention._mask_kernel`, bound to the
    call's own values): no fused kernel its values' width refuses is chosen, and it lowers."""
    from kernel_compile import lowered_for

    from dew.layout import coordinates
    from dew.nn.inputs import AttentionMetadata, MixerCall

    layer = CausalSelfAttention(ctx=MixerContext(emb_features=512, num_heads=8, num_kv_heads=8, head_dim=64,
                                                 value_head_dim=128, max_seq_len=256, dtype=jnp.bfloat16))
    inputs = jax.ShapeDtypeStruct((2, 256, 512), jnp.bfloat16)
    variables = jax.eval_shape(layer.init, jax.random.key(0), inputs)
    seen = jnp.tril(jnp.ones((256, 256), bool))[None].repeat(2, axis=0)
    metadata = AttentionMetadata(coordinates=coordinates(positions=jnp.arange(256)[None].repeat(2, axis=0)),
                                 pairwise_mask=seen)

    def attended(variables, x):
        return layer.apply(variables, x, MixerCall(metadata=metadata))

    with generation.routes() as routes:
        lowered_for(attended, (variables, inputs), "sm80")
    taken = {route.kernel for route in routes if route.choice == generation.Choice.ATTENTION}
    assert taken and not taken & {"flash", "cudnn", "triton", "xla"}, routes


@pytest.mark.parametrize("target", ["sm90", "sm100"])
def test_a_bf16_attention_training_steps_launches_are_each_rimes_own(target):
    """Use bf16 dO at the default and keep the gated fp32 pullback in accurate arithmetic: Rime's launches,
    named where a reference is these GPUs' default (`attention_kernels.REFERENCES`)."""
    from dew._rime import rows_dispatch
    from dew._rime.composites import common
    from dew.nn.numerics import Numerics

    def packed(query, key, value, gate, qw, kw, cos, sin, segments, dout):
        return _gated_attention("rime", cos, sin, segment_ids=segments, max_segments=17)(
            query, key, value, gate, qw, kw, dout)

    def step(query, key, value):
        out, pull = jax.vjp(functools.partial(attention.scaled_dot_product_attention, causal=True,
                                              implementation="rime"), query, key, value)
        return pull(out)

    shape = jax.ShapeDtypeStruct
    q, k = (shape((2, 512, heads, 128), jnp.bfloat16) for heads in (32, 8))
    wide, kv = (shape((4, 6144, heads, 256), jnp.bfloat16) for heads in (16, 4))
    weight, angles = shape((256,), jnp.float32), shape((4, 6144, 32), jnp.float32)
    with generation.assumed(target):
        sm = rows_dispatch.target_sm()
        assert sm is not None
        with common.planned(sm) as verdicts:
            jax.eval_shape(lambda *xs: step(*xs), q, k, k)
        assert [why for name, why in verdicts if name == "rime.attention"] == [None] * 3, verdicts
        plain = jax.make_jaxpr(step)(q, k, k)
    with generation.assumed(target, rime=True), generation.routes() as taken:
        args = (wide, kv, kv, wide, weight, weight, angles, angles, shape((4, 6144), jnp.int32), wide)
        gated = jax.make_jaxpr(packed)(*args)
        with generation.run_precision(Numerics(forms="accurate")):
            accurate = jax.make_jaxpr(packed)(*args)
    for graph, dtype in ((plain, jnp.bfloat16), (gated, jnp.bfloat16), (accurate, jnp.float32)):
        launches = _composites(graph)
        phases = {each["direction"]: each for each in launches}
        assert len(launches) == 3 and set(phases) == {"forward", "delta", "backward"}, (dtype, *taken)
        assert phases["backward"]["inputs"][3].dtype == dtype
        if graph is not plain:
            assert phases["delta"]["gate"] == "sigmoid"
            backward = phases["backward"]
            assert backward["spans"] and backward["ids"] and backward["rotary_dim"] == 64
            assert backward["query_rope"] and backward["key_rope"]
    if target == "sm90":
        # Relocatable PTX assembly drops the warpgroup register handoff. Only the
        # executable can tell us if the actual packed step still fits in registers.
        from kernel_compile import lowered_for

        from dew.nn.kernels import assembled
        from dew.nn.kernels.axes import whole

        sm_facts = generation.gpu_target(target).multiprocessor
        for policy in (Numerics(), Numerics(forms="accurate")):
            with generation.run_precision(policy):
                program = lowered_for(packed, args, target).compile()
            entries = assembled.carried_entries(assembled.executable_thunks(program))
            kernels = [assembled.decoded_entry(b, elf) for b, elf in entries
                       if b.kernel.startswith("rime_s4_attn_bwd_")]
            assert kernels and all(b.frame == 0 for b in kernels), kernels
            # These launches dedicate one warpgroup to loading the tiles. Each
            # consumer must acquire its registers from this CTA's entry pool.
            for kernel in kernels:
                assert kernel.threads and kernel.decreased and kernel.raised, kernel
                groups, extra = divmod(kernel.threads, 4 * sm_facts.warp_threads)
                assert not extra and groups > 1, kernel
                pool = groups * whole(kernel.registers, sm_facts.register_step)
                assert kernel.decreased + (groups - 1) * kernel.raised <= pool, kernel


def test_a_launch_rimes_planner_declines_at_its_gpus_facts_is_refused_where_the_call_is_routed():
    """Use the actual shared memory and capacity when selecting or explicitly requesting Rime."""
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.kernels.targets import GpuTarget

    query = jax.ShapeDtypeStruct((2, 256, 8, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, 256, 2, 128), jnp.bfloat16)
    small = GpuTarget("sm90", "NVIDIA H100 80GB HBM3", shared_limit=4 * 1024, multiprocessors=132,
                      host_links={})
    # A capped call, which the H100's reference (FlashAttention-3, `REFERENCES`) takes none of:
    # Rime's where its planner takes it.
    with generation.assumed("sm90"):
        assert _routed("auto", query, key, causal=True, softcap=30.0) == "rime"
    with generation.assumed(small):
        assert _routed("auto", query, key, causal=True, softcap=30.0) != "rime"
        with pytest.raises(KernelRefused) as refused:
            attention.resolve_implementation("rime", query, key, causal=True, published=False)
    assert refused.value.first.code == "plan", refused.value
    # A capped call, which no other kernel of bounded memory takes (FlashAttention's, cuDNN's and XLA's take
    # no softcap), whose scores held whole would not fit the GPU either: its route is Rime's meaning
    # blockwise (`BLOCKWISE`), each declined launch's composite walked a block of keys at a time, never the
    # reference's whole scores.
    tight = GpuTarget("sm90", "NVIDIA H100 80GB HBM3", shared_limit=4 * 1024, multiprocessors=132,
                      memory=2**20, host_links={})
    with generation.assumed(tight):
        assert _routed("auto", query, key, causal=True, softcap=30.0) == "blockwise"
        # Lowering both forward and reverse under `BLOCKWISE` walks Rime's blockwise meaning
        # (`composites.meaning()`) without triggering `CompositeDeclined` or emitting `rime.*` launches.
        from dew.nn.kernels.lowered import kernel_calls

        def loss(q, k, v):
            return jnp.sum(attention.scaled_dot_product_attention(q, k, v, causal=True, softcap=30.0))

        lowered = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2))).lower(query, key, key)
        assert not [call for call in kernel_calls(lowered) if call.kind == "rime"]


def _scaled_output(out, scale):
    return out * scale


def test_a_call_on_rimes_launch_takes_an_entrywise_output_hook_that_is_no_gate_past_its_launch():
    """Apply an ungated scaling hook once after the Rime launch and compare all four gradients with XLA."""
    from dew.nn.kernels.hooks import Hook, Kind, Side, epilogue_hook

    hook = epilogue_hook(_scaled_output)

    def hooked(implementation):
        def call(query, key, value, scale):
            return attention.scaled_dot_product_attention(
                query, key, value, implementation=implementation, causal=True,
                output_hook=Hook(hook, (Side(scale, Kind.OUTPUT),)))
        return with_gradients(call)

    def draw(seed):
        return tuple(jax.random.normal(each, (1, 64, 4, 64)).astype(jnp.bfloat16)
                     for each in jax.random.split(jax.random.key(seed), 5))

    stated = _composites(jax.make_jaxpr(hooked("rime"))(*draw(0)))
    assert stated and not any(each.get("gate") for each in stated), stated
    assert_as_exact(jax.jit(hooked("rime")), jax.jit(hooked("xla")), draw, "rime under a scaling output hook",
                    seeds=FEWEST_SEEDS)


def _composites(program, *, include_decode=False) -> list[dict]:
    from dew.nn.programs import equations

    launches = [{"name": each.params["name"], "inputs": [var.aval for var in each.invars],
                 **{key: leaves[0] for key, leaves, _ in each.params["attributes"]}}
                for each in equations(program.jaxpr) if each.primitive.name == "composite"
                and each.params["name"].startswith("rime.attention")]
    if not include_decode:
        assert all(call["name"] == "rime.attention" for call in launches), launches
    return launches


@pytest.mark.parametrize("target, length, width", [
    ("sm103", 64, 64), ("sm100", 64, 128), ("sm103", 64, 256), ("sm100", 256, 64),
])
def test_a_one_token_window_compiles_the_attention_pullback(target, length, width, with_deterministic_ops):
    """A single visible key exercises the short key walk in both deterministic passes."""
    from kernel_compile import lowered_for

    from dew.telemetry.instrumentation import declined_launches

    call = functools.partial(attention.scaled_dot_product_attention, implementation="rime",
                             causal=True, sliding_window=1)
    operand = jax.ShapeDtypeStruct((1, length, 2, width), jnp.bfloat16)
    with generation.routes() as routes:
        compiled = lowered_for(with_gradients(call), (operand,) * 4, target).compile()
    assert any(r.choice == generation.Choice.ATTENTION and r.kernel == "rime" for r in routes), routes
    assert not declined_launches(compiled)


def test_only_visible_keys_contribute_to_each_grouped_query_head():
    """Four query heads share two key heads and two selected columns. They see 1, 2, 1 and 0 keys."""
    from kernel_compile import lowered_for

    from dew.telemetry.instrumentation import declined_launches

    def step(q, k, v, valid, dy):
        bits = jnp.broadcast_to(jnp.array([1 << 5, 1 << 3], jnp.int32)[None, :, None], (1, 2, 64))
        call = functools.partial(attention.scaled_dot_product_attention, implementation="rime",
                                 key_valid=valid, key_runs=attention_masks.KeyBits(bits, reads=2))
        return with_gradients(call)(q, k, v, dy)

    q = jnp.zeros((1, 64, 4, 64), jnp.bfloat16)
    k = jnp.zeros((1, 64, 2, 64), q.dtype).at[:, 35].set(1)
    v = (3 * k).at[:, 5].set(1)
    valid = jnp.zeros((1, 4, 64), bool).at[:, :2, 35].set(True).at[:, 1:3, 5].set(True)
    inputs = q, k, v, valid, jnp.zeros_like(q).at[..., 0].set(1)
    compiled = lowered_for(step, jax.tree.map(jax.ShapeDtypeStruct.like, inputs), "sm103").compile()
    assert not declined_launches(compiled)
    out, dq, dk, dv = jax.jit(step)(*inputs)
    expected_dv = np.zeros(k.shape, np.float32)
    expected_dv[0, 5, :, 0], expected_dv[0, 35, :, 0] = (32, 64), (96, 0)
    np.testing.assert_array_equal(out, np.broadcast_to(np.array([3, 2, 1, 0])[:, None], q.shape))
    np.testing.assert_array_equal(dq, np.broadcast_to(np.array([0, 0.0625, 0, 0])[:, None], q.shape))
    np.testing.assert_array_equal(dk, 0)
    np.testing.assert_array_equal(dv, expected_dv)


def test_one_visible_key_can_still_have_a_score_gradient():
    """Only a single-key softmax differentiated through its output alone has a constant weight."""
    from dew.nn import attention_rime

    shape = (1, 2, 1, 64)
    q = jnp.zeros(shape, jnp.bfloat16)
    k = jnp.ones_like(q)
    v = k.at[:, 1].set(3)
    window = attention_masks.spans(2, 2, 1, causal=True, sliding_window=1)

    def gradients(mode):
        def loss(q, k, v):
            out, lse = attention_rime.attend(
                q, k, v, window, scale=1.0, rounded=True,
                sinks=jnp.zeros((1,), jnp.float32) if mode == "sink" else None,
                fill=0.0 if mode == "fill" else None)
            if mode == "lse":
                return lse.sum()
            value = out[..., 0].sum()
            return value + lse.sum() if mode == "both" else value

        reverse = jax.grad(loss, argnums=(0, 1, 2))
        launches = _composites(jax.make_jaxpr(reverse)(q, k, v))
        backward, = (call for call in launches if call["direction"] == "backward")
        assert backward.get("output_only", False) == (mode == "output"), (mode, backward)
        dq, _, dv = jax.jit(reverse)(q, k, v)
        return np.asarray(dq, np.float32), np.asarray(dv, np.float32)

    for mode, score, value in (("output", [0, 0], 1), ("lse", [1, 1], 0), ("both", [1, 1], 1),
                               ("sink", [0.25, 0.75], 0.5), ("fill", [-0.5, 0.5], 1)):
        dq, dv = gradients(mode)
        np.testing.assert_array_equal(dq, np.broadcast_to(np.asarray(score)[None, :, None, None], shape))
        np.testing.assert_array_equal(dv[..., 0], value)


@pytest.mark.parametrize("staged", ["at once", "checkpointed", "scanned"])
@pytest.mark.parametrize("inner", ["fast", "accurate"])
def test_a_call_on_rimes_launch_states_its_calls_forms_forward_and_back(staged, inner):
    """Every phase of a call on Rime's launch (forward, delta, backward) states the forms its call stood
    in, its static causal window among its attributes, however its derivative is traced: at once, or past
    a checkpoint's or a loop's body, whose call stands in forms of its own under the other forms outside
    it, and whose rules JAX traces after the body's block has closed. Its 16-bit forward stores its output
    in the queries' dtype under the fast forms where no backward reads it; the accurate forms and a delta
    keep the fp32 output their walk sums."""
    from dew.nn.numerics import Numerics

    def attended(query, key, value):
        with generation.run_precision(Numerics(forms=inner)):
            return attention.scaled_dot_product_attention(query, key, value, implementation="rime",
                                                          causal=True, sliding_window=7)

    def loss(query, key, value):
        if staged == "checkpointed":
            out = jax.checkpoint(attended)(query, key, value)
        elif staged == "scanned":
            out = jax.lax.scan(lambda held, _: (held, attended(*held)), (query, key, value), length=1)[1]
        else:
            out = attended(query, key, value)
        return jnp.sum(out.astype(jnp.float32) ** 2)

    draw = jax.random.normal(jax.random.key(0), (3, 1, 16, 2, 16)).astype(jnp.bfloat16)
    with generation.run_precision(Numerics(forms="fast" if inner == "accurate" else "accurate")):
        stated = _composites(jax.make_jaxpr(jax.grad(loss, argnums=(0, 1, 2)))(*draw))
        alone = _composites(jax.make_jaxpr(loss)(*draw))
    assert {each["direction"] for each in stated} >= {"forward", "delta", "backward"}, stated
    assert all(each["accurate"] == (inner == "accurate") for each in stated), stated
    assert all(each.get("window_size") == 7 and not each.get("spans") for each in stated), stated
    assert not any(each.get("output_dtype") for each in stated), stated
    assert [each.get("output_dtype") for each in alone] == [None if inner == "accurate" else "bf16"], alone


def test_a_call_of_wider_values_than_its_queries_keeps_its_output_and_value_gradient_wide():
    """bf16 queries and keys over fp32 values: the route the call takes keeps its values' dtype (Rime's
    launch's meaning states no rounding of an output its caller does not round to the queries' dtype), so
    a query whose window holds its own key alone reads that key's value whole, 1 + 2^-10, and the value's
    gradient is its cotangent, each of which bf16 rounds to 1."""
    query = key = jnp.ones((1, 16, 2, 64), jnp.bfloat16)
    value = jnp.full((1, 16, 2, 64), 1 + 2.0 ** -10, jnp.float32)
    out, pull = jax.vjp(lambda value: attention.scaled_dot_product_attention(
        query, key, value, causal=True, sliding_window=1), value)
    np.testing.assert_array_equal(out, value, strict=True)
    np.testing.assert_array_equal(pull(value)[0], value, strict=True)


def test_every_kernel_of_one_dtype_refuses_wider_values_than_its_queries():
    """bf16 queries and keys over fp32 values: each kernel taking one dtype on all three, which would round
    the values to the queries' (FlashAttention's, tokamax's, cuDNN's, the TPU's, jax.nn's), refuses the call
    (`attention_kernels._one_dtype`), so the selector falls past them to a route keeping the values."""
    from dew.nn import attention_kernels

    query = key = jax.ShapeDtypeStruct((1, 64, 2, 64), jnp.bfloat16)
    case = attention.attention_case(query, key, value=jax.ShapeDtypeStruct(key.shape, jnp.float32),
                                    causal=True, planned=False)
    refused = {kernel.name: {each.code for each in kernel.refusals(case)}
               for kernel in attention_kernels.ATTENTION.kernels}
    assert all("one_dtype" in refused[name] for name in ("flash", "triton", "cudnn", "tpu", "xla")), refused
    assert not any("one_dtype" in refused[name] for name in ("rime", "blockwise", "reference")), refused


@pytest.mark.parametrize("queries, keys, memory, decoding, implementation", [
    (16, 64, None, False, "auto"), (1, 64, None, True, "auto"), (4096, 4096, 1 << 26, False, "auto"),
    (16, 1 << 16, 1 << 24, True, "auto"), (16, 1 << 16, 1 << 24, True, "xla"),
], ids=["prefill", "decode", "prefill past the device", "draft decode past the device",
        "draft decode past the device, xla named"])
def test_a_call_of_wider_values_than_its_queries_compiles_on_a_route_keeping_them_on_a_gpu(
        queries, keys, memory, decoding, implementation):
    """bf16 queries and keys over fp32 values planned for an sm90: Rime's planner, asked of the launches at
    the values' own dtype, declines them, its prefill and its decode step alike (`AttentionCase.declined`,
    `attention_rime.decode_declined`), and the call compiles on a route that keeps its values' dtype; one
    whose scores would not fit the device (an sm90 of that memory assumed, the call traced alone) takes Rime's
    meaning blockwise, a draft decode step's as a prefill's (`attention_kernels.DECODE`), one naming xla
    among them (xla hands it off)."""
    from kernel_compile import lowered_for

    query = jax.ShapeDtypeStruct((1, queries, 2, 64), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, keys, 2, 64), jnp.bfloat16)
    value = jax.ShapeDtypeStruct((1, keys, 2, 64), jnp.float32)
    lengths = jax.ShapeDtypeStruct((1,), jnp.int32)

    def call(query, key, value, lengths):
        return attention.scaled_dot_product_attention(query, key, value, causal=not decoding,
                                                      key_value_seq_lengths=lengths,
                                                      implementation=implementation)

    with generation.routes() as routes:
        if memory is None:
            lowered_for(call, (query, key, value, lengths), "sm90").compile()
        else:
            # Planned for an sm90 holding `memory` bytes, its route asked of the trace alone.
            with generation.assumed(generation.gpu_target("sm90").replace(memory=memory)):
                jax.jit(call).trace(query, key, value, lengths)
    chosen = generation.Choice.DECODE if decoding else generation.Choice.ATTENTION
    taken = [each.kernel for each in routes if each.choice == chosen]
    assert taken and "rime" not in taken, routes
    assert memory is None or taken == ["blockwise"], routes


def _doubled(tile, positions):
    del positions
    return tile * 2


@pytest.mark.parametrize("sites", ["query", "key", "another", "spans", "widths", "rows", "sine"])
def test_a_call_on_rimes_route_takes_the_prologues_it_has_and_any_other_before_its_launch(sites):
    from dew.nn.kernels.hooks import Hook
    from dew.nn.norms import RowNorm
    from dew.nn.rope import rotary_freqs, rotation_prologue

    mixed = sites in ("spans", "widths", "rows", "sine")
    tokens, heads, width = (64, 4, 64) if mixed else (32, 2, 32)
    batch = 2 if sites in ("rows", "sine") else 1
    positions = jnp.arange(tokens)
    full = sites in ("query", "key", "widths")
    angles = rotary_freqs(positions, width if full else 32, 10000.0, dtype=jnp.float32)
    norm = RowNorm(1e-6, None, scale_offset=False, scale_after_cast=False) if full else None
    key_positions = jnp.stack((positions, positions + 1)) if batch == 2 else positions
    cos, sin = rotary_freqs(key_positions, 32, 10000.0, dtype=jnp.float32)

    def routed(implementation):
        def call(query, key, value, weight):
            rotated = rotation_prologue(*angles, tokens, norm=norm, weight=weight)
            q, k = {"key": (None, rotated), "another": (Hook(_doubled), None)}.get(sites, (rotated, None))
            if mixed:
                k = rotation_prologue(cos[:1] if sites == "sine" else cos, sin, tokens,
                                      span="trailing" if sites == "spans" else "leading")
            return attention.scaled_dot_product_attention(query, key, value, implementation=implementation,
                                                           causal=True, query_prologue=q, key_prologue=k)
        return with_gradients(call)

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 5)
        shape = (batch, tokens, heads, width)
        x = [jax.random.normal(keys[i], shape).astype(jnp.bfloat16) for i in (0, 1, 2, 4)]
        return (*x[:3], 1.0 + 0.1 * jax.random.normal(keys[3], (width,)), x[3])

    with generation.assumed("sm90" if mixed else None):
        stated = _composites(jax.make_jaxpr(routed("rime"))(*draw(0)))
    assert_as_exact(jax.jit(routed("rime")), jax.jit(routed("xla")), draw,
                    f"rime's route, prologues: {sites}", seeds=FEWEST_SEEDS)
    backward, = [each for each in stated if each["direction"] == "backward"]
    if mixed:
        assert backward["key_rope"] and not backward["query_rope"] and backward["rotary_dim"] == 32


@pytest.mark.parametrize("case", ["narrow", "master", "weightless", "offset", "retyped"])
def test_a_bf16_query_norm_weighing_its_cast_rows_reaches_rimes_launch_as_its_model_norms_them(case):
    """At zero angles each scale gives exactly the model's bf16 rows. If a norm changes dtype,
    both sides must round before rotation and apply the rotation and scaling only once."""
    from dew.nn.kernels.hooks import NO_HOOK
    from dew.nn.norms import RowNorm
    from dew.nn.rope import rime_prologues, rotary_freqs, rotation_prologue

    tokens, width = 16, 32
    changed = case == "retyped"
    cos, sin = rotary_freqs(jnp.arange(tokens) if changed else jnp.zeros(tokens), width, 10000.0,
                            dtype=jnp.float32)
    a, b, c = jax.random.split(jax.random.key(0), 3)
    dtype = jnp.float32 if changed else jnp.bfloat16
    query, key = (jax.random.normal(seed, (2, tokens, 2, width)).astype(dtype) for seed in (a, b))
    scale = 1.0 + 0.1 * jax.random.normal(c, (width,))
    offset = case in ("weightless", "offset")
    norm = RowNorm(1e-6, None if case == "master" else "bfloat16", offset, case in ("narrow", "master"))
    weight = {"weightless": None, "offset": (scale - 1).astype(jnp.bfloat16),
              "master": scale}.get(case, scale.astype(jnp.bfloat16))
    scaling = {"scale": 0.5, "after": 1.5} if changed else {}
    hook = rotation_prologue(cos, sin, tokens, norm=norm, weight=weight, **scaling)
    launched = rime_prologues(hook, hook if changed else NO_HOOK, query, key)
    taken = launched.query if launched.prologue is None else launched.prologue.applied(launched.query)
    sides = [side.value for side in hook.sides]
    eager = hook.fn.whole(query, *sides)
    if changed:
        eager = eager.astype(dtype)
    assert taken.dtype == eager.dtype == query.dtype
    np.testing.assert_array_equal(taken * launched.factor, eager, strict=True)
    if changed:
        np.testing.assert_array_equal(launched.key, hook.fn.whole(key, *sides).astype(dtype), strict=True)
        assert launched.key_angles is None and not launched.keys_as_given
    else:
        gain = 1 + weight if offset and weight is not None else weight
        plain = dataclasses.replace(norm, scale_offset=False)
        np.testing.assert_array_equal(eager, plain(query, gain), strict=True)


@pytest.mark.parametrize(("heads", "kv_heads"), [(2, 2), (32, 8), (48, 1)],
                         ids=["heads", "grouped heads", "one key head"])
def test_a_decode_step_the_decode_selector_gives_rime_runs_rimes_decode_over_its_keys(heads, kv_heads):
    """A one-query step over a dense cache uses only the selected decode launches.
    Compare its output with XLA for equal heads, grouped queries and a single key head."""
    with ahead_on_the_host(wherever=True):
        lengths = jnp.asarray([9, 32], jnp.int32)

    def stepped(implementation):
        def call(query, key, value):
            with generation.assumed("sm90"), generation.chosen(decode=implementation):
                return attention.scaled_dot_product_attention(query, key, value,
                                                              key_value_seq_lengths=lengths)
        return call

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 3)
        return tuple(jax.random.normal(each, (2, tokens, width, 64)).astype(jnp.bfloat16)
                     for each, tokens, width in zip(keys, (1, 32, 32), (heads, kv_heads, kv_heads),
                                                    strict=True))

    with generation.routes() as taken:
        direct = jax.make_jaxpr(stepped("rime"))(*draw(0))
        names = {each["name"] for each in _composites(direct, include_decode=True)}
    assert {route.choice for route in taken if route.kernel == "rime"} == {generation.Choice.DECODE}, taken
    assert names and all(name.startswith("rime.attention_decode") for name in names), names
    assert_as_exact(jax.jit(stepped("rime")), jax.jit(stepped("xla")), draw, "rime's decode of a dense step",
                    seeds=FEWEST_SEEDS)

    # A fill weighs each hidden key, which no decode kernel weighs: the step is the attention selector's, and
    # the route it reports is the launch it runs, Rime's attention weighing the fill.
    def filled(query, key, value):
        with generation.assumed("sm90"), generation.chosen(decode="rime", attention="rime"):
            return attention.scaled_dot_product_attention(query, key, value, key_value_seq_lengths=lengths,
                                                          mask_fill=-1e4)

    with generation.routes() as routes:
        program = jax.make_jaxpr(filled)(*draw(0))
    choices = {route.choice for route in routes if route.kernel == "rime"}
    assert choices == {generation.Choice.ATTENTION}, routes
    assert {each["name"] for each in _composites(program, include_decode=True)} == {"rime.attention"}


MIXER_TOKENS = 64


def _mixer_ctx(**fields) -> MixerContext:
    return MixerContext(emb_features=128, num_heads=4, num_kv_heads=2, head_dim=32, max_seq_len=MIXER_TOKENS,
                        dtype=jnp.bfloat16, **fields)


MIXER_LAYERS = {
    "qwen3": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, scale_after_cast=True)),
    "gemma": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, scale_offset=True,
                                                    attention_scale=24.0 ** -0.5, rope_theta=1e6)),
    "weightless": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, scale_offset=True),
                                              qk_norm_weight=False),
    "qwen3.5": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, scale_offset=True, output_gate=True,
                                                      partial_rotary_factor=0.25,
                                                      partial_rotary_type="default")),
    # Two of 64 tokens' eight 8-key windows a query, its indexer's heads narrower than the layer's.
    "qsa": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, partial_rotary_factor=0.25,
                                                  partial_rotary_type="default"), qsa=QSA(2, 16, 16, 8)),
    "latent": lambda: MultiHeadLatentAttention(
        emb_features=128, num_heads=4, max_seq_len=MIXER_TOKENS, q_lora_rank=48, kv_lora_rank=32,
        qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32, rope_theta=10000.0, rope_interleave=False,
        rope_scaling=YarnScaling(factor=40.0, original_max_position_embeddings=16, mscale=1.0,
                                 mscale_all_dim=1.0),
        norm_eps=1e-6, attention_bias=False, dtype=jnp.bfloat16),
}
"""Mixers handing their heads' norm and rotation, and Qwen3.5's gate, to their attention's prologues and
output hook: Qwen3's, Gemma's, Qwen3.5's (a quarter of each head rotated), QSA's and MLA's."""


@pytest.mark.parametrize("family", MIXER_LAYERS)
def test_a_prologued_mixer_on_rimes_route_is_on_par_with_its_heads_taken_before_it(family):
    """Compare each mixer and its gradients with the same layer applying its QK hooks before attention."""
    from model_support import attending

    layer = MIXER_LAYERS[family]()
    x = jnp.zeros((2, MIXER_TOKENS, 128), jnp.bfloat16)
    params = nn.unbox(layer.init(jax.random.key(0), x))
    leaves, tree = jax.tree.flatten(params)
    params = tree.unflatten([leaf + 0.1 * jax.random.normal(k, leaf.shape, leaf.dtype)
                             for leaf, k in zip(leaves, jax.random.split(jax.random.key(1), len(leaves)),
                                                strict=True)])
    routes = ("rime", "xla")

    def probed(params, x):
        return layer.apply(params, x, mutable=[QK])[0]

    def on_routes(fn):
        calls = {route: attending(route)(with_gradients(fn)) for route in routes}
        return lambda *args: {route: run(*args) for route, run in calls.items()}

    wide = layer.clone(dtype=jnp.float64) if family == "latent" else layer.clone(
        ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
    truth = with_gradients(lambda params, x: wide.apply(params, x, mutable=[QK])[0])
    assert_as_exact(
        on_routes(layer.apply), dew_path(on_routes(probed)),
        lambda seed: (params, *(jax.random.normal(k, (2, MIXER_TOKENS, 128)).astype(jnp.bfloat16)
                                for k in jax.random.split(jax.random.key(seed)))),
        f"a prologued {family} mixer, rime and xla", seeds=8,
        truth_fn=lambda *args: dict.fromkeys(routes, truth(*args)))


def test_a_meanflow_step_differentiates_through_rimes_attention_as_through_the_references():
    """A MeanFlow step (`jax.jvp` inside `value_and_grad`) through Rime's attention, whose tangent its
    composite's decomposition declares, on par with the same step through the reference's attention (check 1,
    against the step replayed in float64 on XLA's)."""
    from float64_replay import float64_replay
    from model_support import attending, under_kernels

    from dew.diffusion import presets
    from dew.inputs import CharTable, Condition, Field, InputSpec
    from dew.nn.backbones import SimpleDiT
    from dew.objectives.base import Step
    from dew.objectives.diffusion.few_step import SMOOTH_TIME_SCALE, MeanFlowObjective

    # Heads 64 wide, as Rime's attention takes them.
    model = SimpleDiT(patch_size=2, emb_features=128, num_layers=1, num_heads=2, mlp_ratio=1,
                      interval=True, dtype="bfloat16", time_scale=SMOOTH_TIME_SCALE)
    inputs = InputSpec(Field("image", (4, 4, 3)),
                       {"textcontext": Condition(CharTable.from_pretrained("char_table"))})
    task = MeanFlowObjective(model, presets.MeanFlow()(), inputs, instantaneous=0.5, ema_decay=None)
    tokens = task.inputs.tokenize(["a", "b", "c", "d"])

    @attending("xla")
    @jax.jit
    def draw(seed):
        k_img, k_step, k_init, k_fill = jax.random.split(jax.random.PRNGKey(seed), 4)
        variables = task.init(k_init)
        tree = jax.tree.structure(variables["params"])
        fill_keys = jax.tree.unflatten(tree, list(jax.random.split(k_fill, tree.num_leaves)))
        params = jax.tree.map(
            lambda leaf, k: leaf if leaf.ndim < 2 else jnp.where(
                jnp.any(leaf != 0), leaf,
                (jax.random.normal(k, leaf.shape, leaf.dtype)
                 * (max(1, leaf.size // leaf.shape[-1]) ** -0.5)).astype(leaf.dtype)),
            variables["params"], fill_keys)
        return {**variables, "params": params}, jax.random.randint(
            k_img, (4, 4, 4, 3), 0, 256).astype(jnp.uint8), k_step

    def stepped(variables, pixels, key):
        batch = {"image": pixels, **tokens}
        step = Step(step=jnp.asarray(0), key=jnp.asarray(key), ema=None)
        return jax.value_and_grad(lambda p: task.scalar_loss({**variables, "params": p}, batch, step)[0])(
            variables["params"])

    with generation.routes() as found:
        attending("rime")(jax.eval_shape)(stepped, *draw(0))
    assert ("attention", "rime") in {(route.choice, route.kernel) for route in found}, found
    assert_as_exact(
        attending("rime")(jax.jit(stepped)), attending("reference")(jax.jit(stepped)), draw,
        "a MeanFlow step through rime's attention", seeds=64,
        truth_fn=under_kernels(attention="xla", grouped_matmul="xla")(float64_replay(stepped, compiled=True)))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("axes", [{}, {"sequence": 2}])
@pytest.mark.parametrize("clipped", [False, True])
def test_a_decoder_trains_one_step_alike_on_a_mesh_of_auto_or_explicit_axes(axes, clipped):
    """A causal decoder's first training step (`Trainer.fit`) on two devices under a mesh whose every axis is
    Explicit (`MeshSpec(explicit=MESH_AXES)`), its rows on the data axis or its tokens split over a sequence
    axis of two, under SGD or SGD clipped by QK-Clip (`scale_by_qk_clip`, which asks the step for its
    attention logits' maxima, `max_attention_logits`): its maxima's probe reads every query's keys whole along
    the sequence, so the step trains the variables the same devices' mesh of Auto axes trains (bit for bit on
    the data axis; within a few fp32 roundings over the sequence axis, whose exchange sums in its own order),
    where the probe's product of queries and keys each typed on the sequence axis placed its scores there
    twice and the step refused to trace."""
    import optax
    from test_causal_transformer import VOCAB, tiny

    from dew.data.dataset import Loader
    from dew.mesh import MESH_AXES
    from dew.objectives.lm import LMObjective
    from dew.optim import scale_by_qk_clip
    from dew.training import MeshSpec, Trainer

    rows = 2 * jax.device_count()
    text = jnp.asarray(np.random.default_rng(0).integers(0, VOCAB, (rows, 9)), jnp.int32)
    optimizer = optax.chain(optax.sgd(0.1), scale_by_qk_clip(1.0)) if clipped else optax.sgd(0.1)

    def trained(mesh: MeshSpec) -> list[np.ndarray]:
        # A clip bounds the logits of queries and keys no norm divides its scale back out of.
        model = tiny(qk_norm=False) if clipped else tiny()
        trainer = Trainer(LMObjective(model, 8), optimizer, key=jax.random.key(0), mesh=mesh)
        state = trainer.fit(Loader(train=lambda partition: iter([{"text": text}] * 2), val=None, records=rows,
                                   batch=rows), steps=1)
        return [np.asarray(leaf) for leaf in jax.tree.leaves(state.variables["params"])]

    explicit, auto = trained(MeshSpec(**axes, explicit=MESH_AXES)), trained(MeshSpec(**axes))
    for each, other in zip(explicit, auto, strict=True):
        if axes:
            assert_within_roundings(each, other, roundings=16, dtype=jnp.float32)
        else:
            np.testing.assert_array_equal(each, other)


@pytest.mark.mesh(devices=2)
def test_a_qk_maxima_probe_under_a_key_split_mask_reads_alike_on_an_explicit_sequence_mesh():
    """The QK-Clip probe (`max_attention_logits`) of queries split over an Explicit sequence axis of two,
    their keys split alike and a pairwise mask `[B, 1, Q, K]` split on its keys (as a call's visibility keeps
    its mask's placement), the mask hiding each row's largest logit: its maxima those of the same operands
    on one device, the hidden logit excluded, where its logits on the queries' shards met the mask on the
    keys' and the probe refused to trace (`whole_beside`)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.mesh import MESH_AXES
    from dew.nn.attention_masks import max_attention_logits
    from dew.training import MeshSpec

    rng = np.random.default_rng(17460)
    query, key = (jnp.asarray(rng.standard_normal((2, 8, 2, 4)), jnp.float32) for _ in range(2))
    logits = jnp.einsum("bqhd,bkhd->bhqk", query, key)
    # Each row's largest logit hidden, so its maxima tell a mask read in place from one dropped.
    largest = logits.max(axis=(1, 2, 3), keepdims=True)
    mask = ~(logits == largest).any(axis=1, keepdims=True)
    alone = jax.jit(lambda q, k, m: max_attention_logits(q, k, mask=m))(query, key, mask)
    assert not np.array_equal(np.asarray(alone), np.asarray(jax.jit(max_attention_logits)(query, key)))
    mesh = MeshSpec(sequence=2, explicit=MESH_AXES).build(jax.devices()[:2])
    with jax.set_mesh(mesh):
        rows = NamedSharding(mesh, PartitionSpec(None, "sequence", None, None))
        keyed = NamedSharding(mesh, PartitionSpec(None, None, None, "sequence"))
        placed = jax.jit(lambda q, k, m: max_attention_logits(q, k, mask=m))(
            jax.device_put(query, rows), jax.device_put(key, rows), jax.device_put(mask, keyed))
    np.testing.assert_array_equal(np.asarray(placed), np.asarray(alone))


DOCUMENTS = ((1,) * 30 + (2,) * 40 + (3,) * 20 + (0,) * 10, (4,) * 55 + (5,) * 45)
"""Two rows of 100 tokens packing their documents, the first's last ten padding."""

HEADS_EIGHT_WAYS = (("activation_heads", ("tensor", "expert")),)
KEY_HEAD_SPLITS = {
    "six key heads, split over tensor": (6, "tensor", (
        *HEADS_EIGHT_WAYS, ("activation_kv", ("tensor", "expert")), ("activation_kv", "tensor"),
        *DEFAULT_RULES), (), (), 64),
    "eight key heads, split over tensor": (8, "tensor", (
        *HEADS_EIGHT_WAYS, ("activation_kv", "tensor"), *DEFAULT_RULES), (), (), 8),
    "eight key heads, split the other way": (8, ("expert", "tensor"), (
        *HEADS_EIGHT_WAYS, ("activation_kv", ("expert", "tensor")), *DEFAULT_RULES),
        ("all-gather",), (("all-reduce", ("expert", "tensor")),), 8),
}
"""24 query heads split over `(tensor, expert)` beside key heads: six or eight split over `tensor` alone, or
eight split over `(expert, tensor)`, which the query heads do not lead, gathered once before the call's map
and their gradients all-reduced back; each with its logical rules, the moves and reductions it takes, and
check 1's declared seeds."""


def _shares_on_one_device(attend, heads: int, kv_heads: int, shards: int):
    """`attend`'s output and gradients as `shards` devices splitting its query heads compute them, on one
    device: each share of the query heads beside the key heads it reads, the keys' gradients summed."""
    share, group = heads // shards, heads // kv_heads

    def run(query, key, value, sinks, cotangent):
        parts = []
        for shard in range(shards):
            first = shard * share
            read = np.arange(first, first + share) // group
            out, d_query, d_key, d_value, d_sinks = with_gradients(attend)(
                query[:, :, first:first + share], key[:, :, read], value[:, :, read],
                sinks[first:first + share], cotangent[:, :, first:first + share])
            parts.append((read, out, d_query, d_key, d_value, d_sinks))
        d_key, d_value = jnp.zeros(key.shape, key.dtype), jnp.zeros(value.shape, value.dtype)
        for read, _, _, part_key, part_value, _ in parts:
            d_key, d_value = d_key.at[:, :, read].add(part_key), d_value.at[:, :, read].add(part_value)
        return (jnp.concatenate([part[1] for part in parts], axis=2),
                jnp.concatenate([part[2] for part in parts], axis=2), d_key, d_value,
                jnp.concatenate([part[5] for part in parts], axis=0))

    return run


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("split", KEY_HEAD_SPLITS)
def test_rimes_attention_runs_per_shard_where_tensor_and_expert_split_its_heads(split):
    """A causal call over packed documents, softcapped and with sinks, on Rime's route over a mesh of
    `(tensor, expert)` splitting its heads (`KEY_HEAD_SPLITS`): each device's share its query heads' own, as
    one device computes it, and the call's output and every gradient on par with the reference path's
    (check 1), its moves and reductions those it states."""
    from jax.sharding import Mesh, PartitionSpec
    from sharded import assert_runs_per_shard

    kv_heads, keys_split, rules, moves, reductions, seeds = KEY_HEAD_SPLITS[split]
    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("tensor", "expert"))
    heads, keys = PartitionSpec(None, None, ("tensor", "expert")), PartitionSpec(None, None, keys_split)
    documents = jnp.asarray(DOCUMENTS, jnp.int32)

    def called(implementation):
        def attend(query, key, value, sinks):
            return attention.scaled_dot_product_attention(
                query, key, value, implementation=implementation, sinks=sinks, causal=True,
                segment_ids=documents, softcap=0.5)
        return attend

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 5)
        # bf16 operands: Rime's attention multiplies fp32 ones in TF32, which a run of IEEE fp32 refuses.
        query, cotangent = (jax.random.normal(each, (2, 100, 24, 32)).astype(jnp.bfloat16)
                            for each in streams[::4])
        key, value = (jax.random.normal(each, (2, 100, kv_heads, 32)).astype(jnp.bfloat16)
                      for each in streams[1:3])
        return query, key, value, jax.random.normal(streams[3], (24,)), cotangent

    attend, truth = called("rime"), with_gradients(called("reference"))
    with nn.logical_axis_rules(rules):
        specs = [heads, keys, keys, PartitionSpec(("tensor", "expert")), heads]
        assert_runs_per_shard(with_gradients(attend), draw, specs, mesh, f"rime's attention, {split}",
                              seeds=seeds, truth_fn=truth, moves=moves, reductions=reductions,
                              arm=_shares_on_one_device(attend, 24, kv_heads, 8),
                              also=("the reference path", truth))
