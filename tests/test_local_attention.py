"""Bounded local attention (`local_attention`): sliding-window and chunked attention against Splash/MaxText
dense masks, memory scaling, packed documents, caller places, gradients, and GPU bf16 band parity."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import kept, traced_attention_terms
from reference_error import FEWEST_SEEDS, assert_as_exact, with_gradients

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.inputs import counted_places
from dew.nn.local_attention import local_attention

SEEDS = 8


def _on_rows(out, rows):
    return jnp.where(jnp.asarray(rows)[:, :, None, None], out, 0)


def _masked(keep, rows=None):
    mask = jnp.asarray(keep)[:, None]
    live = np.asarray(keep).any(-1) if rows is None else rows
    return lambda q, k, v: _on_rows(
        scaled_dot_product_attention(q, k, v, implementation="reference", mask=mask), live)


def _inputs(length, heads=4, kv_heads=2, width=16, batch=2, seed=0):
    keys = jax.random.split(jax.random.key(seed), 3)
    return (jax.random.normal(keys[0], (batch, length, heads, width), jnp.float32),
            jax.random.normal(keys[1], (batch, length, kv_heads, width), jnp.float32),
            jax.random.normal(keys[2], (batch, length, kv_heads, width), jnp.float32))


def _packed(length, cuts):
    segments, start = np.zeros(length, np.int32), 0
    for doc_id, stop in enumerate(cuts, start=1):
        segments[start:stop] = doc_id
        start = stop
    return segments


def packed_windowed_bf16_attention_runs_its_band_on_par(without_deterministic_ops):
    """GPU cell (`test_gpu_attention.py`): auto packed windowed bf16 band holds Check 1 vs xla band."""
    batch, length, heads, kv_heads, width, window = 1, 1024, 8, 2, 64, 256
    lengths = [300, 200, 380]
    segments = np.concatenate(
        [np.repeat(np.arange(1, 4), lengths), np.zeros(length - sum(lengths), int)])[None]
    segment_ids = np.asarray(segments, np.int32)

    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 4)
        return (jax.random.normal(streams[0], (batch, length, heads, width), jnp.bfloat16),
                jax.random.normal(streams[1], (batch, length, kv_heads, width), jnp.bfloat16),
                jax.random.normal(streams[2], (batch, length, kv_heads, width), jnp.bfloat16),
                jax.random.normal(streams[3], (batch, length, heads, width), jnp.bfloat16))

    def band(implementation):
        return jax.jit(with_gradients(lambda q, k, v: local_attention(
            q, k, v, window=window, segment_ids=segment_ids, implementation=implementation)))

    keep = kept(length, length, causal=True, sliding_window=window, segment_ids=segments)
    assert_as_exact(band("auto"), band("xla"), draw, "packed windowed band", seeds=FEWEST_SEEDS,
                    terms=lambda q, k, v, do: tuple(traced_attention_terms(q, k, v, do, keep)[:4]))


@pytest.mark.mesh(devices=2)
def test_a_row_with_padding_among_its_tokens_bands_its_window_over_a_sequence_axis():
    """Sequence-sharded row with padding holes keeps banded temporaries below 1/4 of dense."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.training import MeshSpec

    length, window, heads = 4096, 128, 4
    query, key, value = _inputs(length, heads=heads, kv_heads=heads, batch=1)
    valid = jnp.asarray(np.arange(length) % 7 != 3)[None]
    mesh = MeshSpec(sequence=2).build(jax.devices()[:2])
    with jax.set_mesh(mesh):
        placed = [jax.device_put(x, NamedSharding(mesh, PartitionSpec(None, "sequence")))
                  for x in (query, key, value, valid)]

        def temps(fn):
            return jax.jit(fn).lower(*placed).compile().memory_analysis().temp_size_in_bytes

        dense = temps(lambda q, k, v, vd: scaled_dot_product_attention(
            q, k, v, causal=True, sliding_window=window, mask=vd[:, None, None, :], implementation="xla"))
        banded = temps(lambda q, k, v, vd: local_attention(q, k, v, window=window, valid=vd,
                                                           implementation="xla"))
    assert banded * 4 < dense


def test_packed_documents_restart_their_windows_and_chunks():
    """Windows and chunks restart per packed document and skip invalid holes on both xla and template."""
    length = 29
    segments = _packed(length, (7, 18, 26))
    valid = np.ones((2, length), bool)
    valid[1, 3] = False
    rows = np.arange(length)
    base_keep = ((rows[None, :] <= rows[:, None]) & (segments[:, None] == segments[None, :])
                 & (segments[:, None] != 0))
    rank = np.cumsum(valid, axis=1) - 1
    starts = np.concatenate([[True], segments[1:] != segments[:-1]])
    places_np = rank - np.maximum.accumulate(np.where(starts[None], rank + 1 - valid, 0), axis=1)
    segment_ids = jnp.broadcast_to(segments, (2, length))

    def draw_packed(seed):
        return _inputs(length, seed=seed)

    for span in ({"window": 5}, {"chunk": 4}, {"window": 16}, {"chunk": 16}):
        if "window" in span:
            keep = base_keep[None] & (rank[:, :, None] - rank[:, None, :] < span["window"])
        else:
            keep = base_keep[None] & (
                places_np[:, :, None] // span["chunk"] == places_np[:, None, :] // span["chunk"])
        keep = keep & valid[:, None, :]
        real = (segments != 0) & valid & keep.any(-1)

        def ours(q, k, v, span=span, real=real):
            pl = counted_places(segment_ids, jnp.asarray(valid))
            return {impl: _on_rows(local_attention(
                q, k, v, **span, places=pl, segment_ids=segment_ids, valid=jnp.asarray(valid),
                implementation=impl), real) for impl in ("xla", "rime")}

        ref_fn = _masked(keep, real)
        assert_as_exact(
            jax.jit(ours),
            jax.jit(lambda q, k, v, r=ref_fn: dict.fromkeys(("xla", "rime"), r(q, k, v))),
                        draw_packed, f"packed {span}", seeds=SEEDS)


def test_chunks_count_tokens_from_the_place_a_caller_gives_their_first():
    """Chunk boundaries honor origin offsets, repeated places, 64-bit wide places, and int8 narrow places."""
    cases = (("origin", 12), ("origin", 8), ("repeated", 12), ("wide", 12), ("narrow", 12))
    for given, length in cases:
        chunk, origin = {"wide": (3, 2 ** 32 + 1), "narrow": (128, 0)}.get(given, (4, 2))
        rows = np.arange(length)
        places = rows + origin if given in ("origin", "wide") else rows
        keep = (rows[None, :] <= rows[:, None]) & (places[:, None] // chunk == places[None, :] // chunk)
        ref_fn = _masked(np.broadcast_to(keep, (2, length, length)))

        def ours(q, k, v, given=given, length=length, chunk=chunk, origin=origin):
            if given == "narrow":
                pl = jnp.arange(length, dtype=jnp.int8)
            else:
                positions = (jnp.arange(length) + origin if given in ("origin", "wide")
                             else jnp.zeros((length,), jnp.int32))
                pl = counted_places(positions=positions)
            return {impl: local_attention(q, k, v, chunk=chunk, places=pl, implementation=impl)
                    for impl in ("xla", "rime")}

        def draw_len(seed, length=length):
            return _inputs(length, seed=seed)

        with jax.enable_x64(given == "wide"):
            assert_as_exact(jax.jit(ours),
                            jax.jit(lambda q, k, v, r=ref_fn: dict.fromkeys(("xla", "rime"), r(q, k, v))),
                            draw_len, f"{given} places over {length}", seeds=SEEDS)


def test_gradients_match_the_dense_masked_kernel():
    """Window and chunk band gradients match dense masked attention on both xla and Rime (Check 1)."""
    length = 40
    rows = np.arange(length)

    def draw(seed):
        q, k, v = _inputs(length, seed=seed)
        return q, k, v, jax.random.normal(jax.random.fold_in(jax.random.key(0xC07), seed), q.shape)

    for span in ({"window": 6}, {"chunk": 8}):
        keep = rows[None, :] <= rows[:, None]
        if "window" in span:
            keep &= rows[:, None] - rows[None, :] < span["window"]
        else:
            keep &= rows[:, None] // span["chunk"] == rows[None, :] // span["chunk"]
        ref_g = with_gradients(_masked(np.broadcast_to(keep, (2, length, length))))
        arms = {impl: with_gradients(lambda q, k, v, sp=span, impl=impl: local_attention(
            q, k, v, **sp, implementation=impl)) for impl in ("xla", "rime")}
        assert_as_exact(jax.jit(lambda *xs, arms=arms: {impl: fn(*xs) for impl, fn in arms.items()}),
                        jax.jit(lambda *xs, r=ref_g: dict.fromkeys(("xla", "rime"), r(*xs))),
                        draw, f"local gradients {span}", seeds=SEEDS)


@pytest.mark.parametrize("padded", [False, True], ids=["whole rows", "padding among the tokens"])
def test_a_querys_own_sinks_band_with_it_as_the_dense_masked_call_takes_them(padded):
    """Projected sinks, a query's own `[B, S, H]` (`AttentionMixer(projected_sinks=True)`), through the
    banded window and chunk over 40 tokens, rows compacted where padding lies among their tokens: output and
    gradients, the sinks' too, on par with the dense masked call taking the same sinks (check 1), where a
    local layer holding them took the dense call."""
    length = 40
    rows = np.arange(length)
    valid = np.ones((2, length), bool)
    if padded:
        valid[:, 7:11] = False
    places = np.cumsum(valid, axis=1) - 1

    def draw(seed):
        q, k, v = _inputs(length, seed=seed)
        stream = jax.random.fold_in(jax.random.key(0x51C), seed)
        sinks, cotangent = (jax.random.normal(key, shape) for key, shape in
                            zip(jax.random.split(stream), ((2, length, 4), q.shape), strict=True))
        return q, k, v, sinks, cotangent

    for span in ({"window": 6}, {"chunk": 8}):
        near = (places[:, :, None] - places[:, None, :] < span["window"] if "window" in span
                else places[:, :, None] // span["chunk"] == places[:, None, :] // span["chunk"])
        keep = (rows[None, None, :] <= rows[None, :, None]) & near & valid[:, None, :] & valid[:, :, None]

        def dense(q, k, v, sinks, keep=keep):
            out = scaled_dot_product_attention(q, k, v, implementation="reference",
                                               mask=jnp.asarray(keep)[:, None], sinks=sinks)
            return _on_rows(out, valid)

        def banded(q, k, v, sinks, span=span):
            return _on_rows(local_attention(q, k, v, **span, valid=jnp.asarray(valid),
                                            places=jnp.asarray(places) if "chunk" in span else None,
                                            sinks=sinks, implementation="xla"), valid)

        assert_as_exact(jax.jit(with_gradients(banded)), jax.jit(with_gradients(dense)), draw,
                        f"local sinks {span}, padded={padded}", seeds=SEEDS)


@pytest.mark.mesh(devices=8)
def test_a_window_wider_than_a_sequence_shard_bands_over_the_shards_before_it():
    """A window of 24 over 64 tokens split eight ways (8 a shard): each shard's first block reads the 24 keys
    before it from the three shards holding them, on par with the dense masked call (check 1), and a window
    of 1536 over 8192 tokens split so (1024 a shard, each one block against the 1536 keys before it) keeps
    its temporaries at least half below dense, where a window wider than a shard's slice took the dense
    call."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.training import MeshSpec

    mesh = MeshSpec(sequence=8).build(jax.devices()[:8])
    rows = np.arange(64)
    keep = (rows[None, :] <= rows[:, None]) & (rows[:, None] - rows[None, :] < 24)

    def placed(*xs):
        return [jax.device_put(x, NamedSharding(mesh, PartitionSpec(None, "sequence"))) for x in xs]

    def draw(seed):
        q, k, v = _inputs(64, seed=seed)
        return (*placed(q, k, v), *placed(jax.random.normal(jax.random.fold_in(jax.random.key(0x5A), seed),
                                                            q.shape)))

    with jax.set_mesh(mesh):
        banded = jax.jit(with_gradients(lambda q, k, v: local_attention(q, k, v, window=24,
                                                                        implementation="xla")))
        assert_as_exact(banded, jax.jit(with_gradients(_masked(np.broadcast_to(keep, (2, 64, 64))))), draw,
                        "a window past its shard", seeds=SEEDS)
        wide = placed(*_inputs(8192, heads=4, kv_heads=4, batch=1))

        def temps(fn):
            return jax.jit(fn).lower(*wide).compile().memory_analysis().temp_size_in_bytes

        dense = temps(lambda q, k, v: scaled_dot_product_attention(q, k, v, causal=True, sliding_window=1536,
                                                                   implementation="xla"))
        assert temps(lambda q, k, v: local_attention(q, k, v, window=1536, implementation="xla")) * 2 < dense
