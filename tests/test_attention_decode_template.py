"""The template's decode (`attention_decode`): a decode step's attention through the template's forward over a
built work list, each query head of a key head's group a packed row, each row's keys cut into slices, merged.

Each case is held to the reference path's attention over the same keys (check 1): a step of one query position
and a verify block of four, grouped heads, rows of their own lengths and starts, sinks and a softcap, a row
past the fold's reach, and the builders' inverse (`unpacked` of `packed`) and the work list's slices exactly
covering each row's keys.
"""


import functools
import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import qkv
from generation_support import COMPILES_ON_CPU, INTERPRETS
from reference_error import assert_as_exact, equations

from dew.nn import programs
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_decode,
    attention_mosaic,
    attention_mosaic_forward,
    bundles,
    cost,
    emission,
    merged,
)
from dew.nn.kernels.templates.hooks import Hook, Side

KEYS = 256


SEEDS = 8


CALLS = {
    "one-query": (1, 8, 2),
    "verify-four": (4, 8, 2),
    "mha": (1, 4, 4),
}
"""Decode steps by query positions, query heads and key heads (grouped 4 over 1 and 2, and not)."""


HOOKS = ("plain", "sinks", "softcap")


LENGTHS, STARTS = (200, 37), (0, 16)
"""Two rows' keys: the first from 0 to 200, the second from 16 to 37, a window's."""


def _spans(positions: int) -> template.KeySpans:
    return template.spans(positions, KEYS, len(LENGTHS), lengths=jnp.asarray(LENGTHS, jnp.int32),
                          starts=jnp.asarray(STARTS, jnp.int32))


def _hooks(hook: str, heads: int, positions: int, sinks: jax.Array) -> template.Hooks | None:
    if hook == "sinks":
        return template.Hooks(initial=template.sinks(sinks, len(LENGTHS), positions, 64))
    if hook == "softcap":
        return template.Hooks(score=Hook(template.Capped(2.0)))
    return None


def _drawn(positions: int, heads: int, kv_heads: int, dtype, width: int = 64, value_width: int | None = None):
    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 4)
        query = jax.random.normal(streams[0], (len(LENGTHS), positions, heads, width), dtype)
        key, value = (jax.random.normal(stream, (len(LENGTHS), KEYS, kv_heads, wide), dtype)
                      for stream, wide in zip(streams[1:3], (width, value_width or width), strict=True))
        sinks = jax.random.normal(streams[3], (heads,), jnp.float32)
        return query, key, value, sinks

    return draw


def _pooled(cache: jax.Array, table: jax.Array, page: int) -> jax.Array:
    """`[B, K, KV, ...]` keys (or their per-key bounds, `[B, K, KV]`) as pools `[KV, P, page, ...]` holding
    each row's at the pages its `table` names, a dense permutation of the pages."""
    rows, keys = cache.shape[:2]
    pages = jnp.moveaxis(cache.reshape(rows * keys // page, page, *cache.shape[2:]), 2, 0)
    return pages[:, jnp.argsort(table.reshape(-1))]


def _one_query_draws(rows: int, heads: int, keys: int, kv_heads: int, dtype):
    """A draw of `rows` rows' one query of `heads` heads 64 wide, and their keys and values over `keys`."""
    return functools.partial(_normals, (rows, 1, heads, 64), (rows, keys, kv_heads, 64), dtype)


def _normals(query_shape: tuple[int, ...], kv_shape: tuple[int, ...], dtype, seed: int) -> tuple:
    """A seed's queries of `query_shape` and keys and values (or their pools) of `kv_shape`
    (`attention_oracle.qkv`)."""
    return qkv(query_shape, dtype, seed, kv_shape)


def _operands(query_shape: tuple[int, ...], keys: int):
    """A draw of bf16 queries `query_shape` `[rows, T, 8, 64]` and two rows' keys and values over `keys`, two
    heads 64 wide."""
    return functools.partial(_normals, query_shape, (2, keys, 2, 64), jnp.bfloat16)


def a_verify_block_through_the_route_is_on_par(drafts: int) -> None:
    """A GPU cell (tests/test_gpu_attention_kernels.py): a speculative verify block as the layer's cached call
    states it (`CrossDocuments` of its drafts over each row's held keys, causal), through the attention
    template's route, which runs a memory-bound inference call as the decode's work list
    (`attention_decode.serves`), 32 query heads over 8 key heads, rows of their own lengths over 4096 keys: on
    par with the reference path over the same documents (check 1)."""
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.documents import CrossDocuments

    rows, keys = 2, 4096
    # Host constants, so its GPU tier part's prepare computes nothing before its site (row 8074).
    held = np.asarray([keys - drafts, 1000], np.int32)
    documents = CrossDocuments(np.ones((rows, drafts), np.int32),
                               (np.arange(keys)[None] < (held + drafts)[:, None]).astype(np.int32))

    def attended(implementation):
        def attend(query, key, value):
            return scaled_dot_product_attention(query, key, value, causal=True, segment_ids=documents,
                                                implementation=implementation)
        return attend

    draw = functools.partial(_normals, (rows, drafts, 32, 128), (rows, keys, 8, 128), jnp.bfloat16)

    assert_as_exact(jax.jit(attended("template")), jax.jit(attended("reference")), draw,
                    f"verify block of {drafts} through the route", seeds=SEEDS)


def served_small_pages() -> tuple[int, ...]:
    """The pages fewer than a key tile holds whose decode this GPU's family serves
    (`attention_mosaic._pages_hold`): 16, 4 and 1 key where its loading warpgroup gathers a tile's rows
    through the table (`Transport.gathers_rows`), none where it does not."""
    family = bundles.of(generation.device_generation(), jnp.bfloat16)
    return (16, 4, 1) if family.gathers_rows else ()


def a_paged_decode_step_of_small_pages_is_on_par(page: int) -> None:
    """A GPU cell (tests/test_gpu_attention_kernels.py): a decode step over a paged pool of `page` keys a
    page, fewer than its key tile holds, compiled on this GPU, its tiles' rows gathered through the table by
    the loading warpgroup's cp.async copies (`gathered.Ring`, row 4772), 32 query heads over 8 key heads over
    4096 keys in a shuffled table: on par with the reference path over the pool gathered dense (check 1)."""
    keys, kv_heads = 4096, 8
    per_row = keys // page
    # Host constants and spans formed where its programs trace, so its GPU tier part's prepare computes
    # nothing before its site (row 8074).
    lengths = np.asarray([keys, keys - 77], np.int32)
    table = np.random.default_rng(page).permutation(2 * per_row).reshape(2, per_row).astype(np.int32)

    def gathered(pool):
        rows = pool[:, table]
        return jnp.transpose(rows, (1, 2, 3, 0, 4)).reshape(2, keys, kv_heads, pool.shape[-1])

    draw = functools.partial(_normals, (2, 1, 32, 128), (kv_heads, 2 * per_row, page, 128), jnp.bfloat16)

    def ours(query, key_pool, value_pool):
        spans = template.spans(1, keys, 2, lengths=lengths)
        return attention_decode.attend(query, key_pool, value_pool, spans, table=jnp.asarray(table))

    def reference(query, key_pool, value_pool):
        return template.reference(query, gathered(key_pool), gathered(value_pool),
                                  template.spans(1, keys, 2, lengths=lengths))

    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, f"paged decode of {page}-key pages on a GPU",
                    seeds=SEEDS)


PAGE = 128
"""A paged cache's keys a page: whole key tiles of the derived decode launch's."""


_PAGED_DECODE_BATCHES = [
    ("p128+p16-64", ((("sm90",), PAGE, 64, "verify-four"), (("sm90", "sm80"), 16, 64, "verify-four"))),
    ("p1+p4-64", ((("sm90", "sm80"), 1, 64, "verify-four"), (("sm80",), 4, 64, "verify-four"))),
    ("p16-128+one", ((("sm90",), 16, 128, "verify-four"), (("sm90",), 16, 64, "one-query"))),
]


@INTERPRETS
@pytest.mark.parametrize("batch", [cases for _, cases in _PAGED_DECODE_BATCHES],
                         ids=[label for label, _ in _PAGED_DECODE_BATCHES])
def test_a_paged_decode_step_through_the_template_is_on_par_interpreted(batch):
    """A decode step over a paged cache (pools `[KV, P, page, D]` and their page table, each row's pages in an
    order of its own, some the other row's neighbours), read by the template where its table maps each key
    tile, on par with the reference path over the cache gathered dense (check 1): pages of whole key tiles,
    and pages of 16, 4 and 1 keys, the docs' (docs/concepts/inference.md), several to a key tile, its rows
    gathered through the table a key at a time (`attention_mosaic_forward.paged_reads`, row 4772): an
    H100's by its loading warpgroup's ring, an A100's by its one warpgroup's cp.async copies in its
    pipeline's groups (`mosaic_sm80._Gathered`). Heads 64 wide, and an H100's 128 wide over 16-key
    pages, whose interpreted ring copies a key's row whole into its slot staged where layout inference lays
    it out, its load barrier awaiting those copies (`rings.piece_copies`; counted at a 128-byte swizzle's two
    a row, it awaited arrivals no copy made, row 13656)."""
    for devices, page, width, call in batch:
        positions, heads, kv_heads = CALLS[call]
        spans = _spans(positions)
        per_row = KEYS // page
        table = jnp.asarray(np.random.default_rng(page).permutation(2 * per_row).reshape(2, per_row),
                            jnp.int32)

        def gathered(pool, table=table, kv_heads=kv_heads):
            # [KV, P, page, D] at each row's pages: [B, K, KV, D].
            rows = pool[:, table]
            return jnp.transpose(rows, (1, 2, 3, 0, 4)).reshape(len(LENGTHS), KEYS, kv_heads, pool.shape[-1])

        def run_device(device: str, query, key_pool, value_pool, spans=spans, table=table):
            with generation.assumed(device):
                return attention_decode.attend(query, key_pool, value_pool, spans, interpret=True,
                                               table=table)

        def ours(query, key_pool, value_pool, devices=devices, run_device=run_device):
            return {device: run_device(device, query, key_pool, value_pool) for device in devices}

        def reference(query, key_pool, value_pool, devices=devices, gathered=gathered, spans=spans):
            return dict.fromkeys(devices, template.reference(query, gathered(key_pool), gathered(value_pool),
                                                             spans))

        def draw(seed: int, positions=positions, heads=heads, width=width, kv_heads=kv_heads,
                 per_row=per_row, page=page):
            streams = jax.random.split(jax.random.key(seed), 3)
            query = jax.random.normal(streams[0], (len(LENGTHS), positions, heads, width), jnp.bfloat16)
            pools = (jax.random.normal(stream, (kv_heads, 2 * per_row, page, width), jnp.bfloat16)
                     for stream in streams[1:])
            return query, *pools

        assert_as_exact(jax.jit(ours), jax.jit(reference), draw,
                        f"template paged decode {call} {page} {width} {'+'.join(devices)}", seeds=SEEDS)


QUANTIZED = [(device, page, stored) for stored in ("int8", "float8_e4m3fn")
             for device, page in (("sm90", "dense"), ("sm90", 16), ("sm80", "dense"), ("sm80", 16),
                                  ("sm80", 128))]
"""The quantized decode's devices, layouts and codes: dense, pages of 16 keys several to a key tile, their
rows gathered (`Transport.gathers_rows`), and on an A100 of whole key tiles; both int8 and FP8 on every GPU
(`mosaic.converts`, row 8549)."""


def _states(logits: jax.Array, values: jax.Array, cuts) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each slice's softmax state over its keys `cuts[s]` to `cuts[s + 1]`, and one more of no key: its output
    normalized `[B, S, Q, KV, Dv]`, its maximum and denominator `[B, KV, S, Q]`."""
    outs, maxima, totals = [], [], []
    for lo, hi in itertools.pairwise(cuts):
        part = logits[..., lo:hi]
        peak = jnp.max(part, axis=-1)
        weights = jnp.exp(part - peak[..., None])
        total = jnp.sum(weights, axis=-1)
        outs.append(jnp.einsum("bqhk,bqhkd->bqhd", weights, values[..., lo:hi, :]) / total[..., None])
        maxima.append(peak)
        totals.append(total)
    outs.append(jnp.zeros_like(outs[0]))
    maxima.append(jnp.full_like(maxima[0], -jnp.inf))
    totals.append(jnp.zeros_like(totals[0]))
    maximum, total = (jnp.transpose(jnp.stack(x, axis=1), (0, 3, 1, 2)) for x in (maxima, totals))
    return jnp.stack(outs, axis=1), maximum, total


@COMPILES_ON_CPU
def test_a_decode_step_launches_only_kernels_its_certification_held():
    """A decode step through the public route (`attention_route.attend`: fp16, one query row of four heads
    over two key heads 128 wide and 1024 keys) compiled for an H100 (`kernel_compile.compile_mosaic_kernels`):
    each Mosaic kernel it launches is one certification compiled alone and held (`report.certified`), its
    plan's config the one certified at the key tile its walk streams at, where the plan pinned its derived
    config uncertified and its kernels met the assembler first in the program's compile (row 7259)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates import attention_route

    query = jax.ShapeDtypeStruct((1, 1, 4, 128), jnp.float16)
    key = jax.ShapeDtypeStruct((1, 1024, 2, 128), jnp.float16)
    spans = template.spans(1, 1024, 1, causal=False)

    def decode(query, key, value):
        return attention_route.attend(query, key, value, spans, natural=False)

    with generation.assumed("sm90"):
        assert attention_decode.serves(query, key, None, natural=False, target=generation.gpu_target())
        case = KernelCase("decode", lambda: (decode, (query, key, key)))
        found = compile_mosaic_kernels([case], "sm90")
    assert not (failed := mosaic_failures(found)), "\n".join(failed)
    (record,) = found
    assert record["modules"] and record["modules"].items() <= record["certified"].items(), record


RESUMED = 1e38
"""A resumed state's maximum, finite, past fp32's largest in a raw fold's units at a scale of 1/8 (fp16's
decode 64 wide leaves its scale whole, `template.prescale`): audit A6's, infinite there unsaturated."""


def _resumed(maximum: jax.Array, acc: jax.Array) -> template.Initial:
    """A resumed state of `maximum` `[..., Q]` whose first row's is `RESUMED`, a denominator of 1 and the
    sums `acc`."""
    return template.Initial(maximum.at[0].set(RESUMED), jnp.ones_like(maximum), acc)


@COMPILES_ON_CPU
def test_a_decode_steps_price_reads_its_keys_and_a_paged_pool_walks_no_fewer_steps():
    """A decode step's price (`attention_decode.priced_step`: its launches' work as their emission counts it,
    `cost.seconds` its seconds) for one row of 8 query heads over 2 key heads 128 wide in bf16 on an H100:
    twice the keys read more device bytes, walk at least as many steps and take longer, and the same keys
    from a paged pool of 64-key pages walk no fewer steps than from a dense cache, every step's tile within a
    page (row 7420: a server's choice between the two reads what each costs)."""
    def priced(keys, page_size=None):
        return attention_decode.priced_step(generation.gpu_target("sm90"), rows=1, queries=1, keys=keys,
                                            heads=8, kv_heads=2, width=128, dtype=jnp.bfloat16,
                                            page_size=page_size)

    dense, longer, paged = priced(1024), priced(2048), priced(1024, page_size=64)
    assert dense is not None and longer is not None and paged is not None
    assert dense.kernels >= 1 and dense.device_bytes > 0
    assert longer.device_bytes > dense.device_bytes and longer.span >= dense.span
    assert paged.span >= dense.span
    # Its seconds on the device (`cost.seconds`), the server's comparison, grow with the keys it reads.
    target = generation.gpu_target("sm90")
    assert cost.seconds(longer, target) > cost.seconds(dense, target) > 0


SPLIT_SPANS = {
    "ten tiles in three": ("full", 64, 640, 1, "wgmma", 3, 4, (10, 10)),
    "a causal pair in two": ("causal", 256, 256, 2, "wgmma", 2, 3, (10, 10)),
}
"""Each split launch's spans' form, queries, keys, consumers a program and family, slices, the span its
longest program walks, and its consumers' steps a head beside its unsplit launch's: ten 64-key tiles a query
tile, split three ways, slices of 3, 3 and 4 tiles, ten steps either way; a causal 256 by 256 call at 64 by
64 tiles, two consumers a program, two slices, whose last pair's consumers reach 3 and 4 tiles, their
second slices [1, 3) and [2, 4), which its producer streams as one, [1, 4), each consumer walking its own
slices, 10 steps either way. A forward on a layout whose consumers feed their own rings (`TileWalk.common`)
takes one consumer (`MosaicForward.legal`), so no split launch's holders walk a common envelope."""


def _split_work(form: str, queries: int, keys: int, consumers: int, family: str, splits: int):
    """The work of a launch over `form`'s spans of `queries` and `keys` at 64 by 64 tiles, `consumers` a
    program on `family`'s walk, in `splits` slices, traced for an H100 as its costed launch counts it
    (`emission.work_of`): its walk's launch, beside the guard's natural rewalk
    (`attention_mosaic_forward.NATURAL_NAME`)."""
    query = jnp.zeros((1, queries, 2, 64), jnp.bfloat16)
    key = jnp.zeros((1, keys, 2, 64), jnp.bfloat16)
    spans = template.spans(queries, keys, 1, causal=form == "causal")
    with generation.assumed("sm90"):
        op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None, natural=False,
                                                  splits=splits, out_dtype=jnp.float32)
        tiles = attention_mosaic.Tiles(64, 64, 2, consumers, family=family)
        with tuning.pinned({attention_mosaic.MosaicForward: tiles}):
            # A split launch's slices keep their rows, which the step's merge reads (`attention_decode`).
            kept = template.Kept.OUTPUT if splits > 1 else template.Kept.NONE
            traced = jax.make_jaxpr(lambda *operands: op(*operands, residuals=kept, interpret=False))(*args)
    (work,) = [emission.work_of(equation) for equation in programs.equations(traced.jaxpr)
               if equation.primitive in programs.NATIVE_KERNELS
               and attention_mosaic_forward.NATURAL_NAME not in equation.params["name"]]
    assert work is not None
    return work


@pytest.mark.parametrize(("form", "queries", "keys", "consumers", "family", "splits", "span", "steps"),
                         SPLIT_SPANS.values(), ids=SPLIT_SPANS.keys())
def test_a_split_launchs_span_is_its_longest_slice(form, queries, keys, consumers, family, splits, span,
                                                   steps):
    """A split launch (`MosaicForward.splits`, `_Program._sliced`) traced for an H100 at 64 by 64 tiles: its
    work as its costed launch counts it (`_split_work`) spans its longest program's walk
    (`cost.Stated.longest`), where its programs' mean was 10/3 for ten tiles in three (row 8844), and issues
    its consumers' steps as the kernel slices and streams them: its
    walk's tensor products its unsplit launch's by their ratio to its steps
    (`attention_mosaic_program.walks`), and every other unit its body issues (`cost.ISSUED_UNITS`, its
    integer work among them, row 10793) no less than that share, each slice its own epilogue, staging and
    index arithmetic beside its walk: its exponentials too, its epilogue's normalizing division a MUFU each
    (`operation_work.MOSAIC_DIVISION`); a causal launch's integer work, its diagonal's masks, counted at all
    (row 12008: a share of none holds of none)."""
    split = _split_work(form, queries, keys, consumers, family, splits)
    unsplit = _split_work(form, queries, keys, consumers, family, 1)
    assert split.span == span
    # Each side of a share counted at all: a launch whose work dropped a unit held 0 >= 0 (row 12012).
    assert unsplit.flops > 0 and unsplit.exponentials > 0
    assert form != "causal" or min(split.integer_operations, unsplit.integer_operations) > 0
    for unit in cost.ISSUED_UNITS:
        shares = getattr(split, unit) * steps[1], getattr(unsplit, unit) * steps[0]
        assert shares[0] == shares[1] if unit == "flops" else shares[0] >= shares[1], unit


@COMPILES_ON_CPU
@pytest.mark.parametrize("generation_name", ["sm80", "sm90", "sm100", "sm120"])
def test_an_inference_forward_compiles_spill_free_whether_or_not_it_decides(generation_name):
    """A bf16 inference forward at widths 128 and 256 compiled for a compile-only A100, H100, B200 and
    RTX PRO 6000 (`kernel_compile.compile_mosaic_kernels`): every kernel spills nothing, whether its launch
    decides its scaled walk itself (`MosaicForward.decided`: the scaled walk's registers held at the
    unscaled walk's config, priced at them) or takes the fallback, the scaled op its own launch (row 5274)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    spans = template.spans(256, 2048, 1, causal=False)

    def make_case(width: int) -> KernelCase:
        query = jax.ShapeDtypeStruct((1, 256, 8, width), jnp.bfloat16)
        key = jax.ShapeDtypeStruct((1, 2048, 2, width), jnp.bfloat16)

        def forward(q, k, v):
            return attention_mosaic.forward(q, k, v, spans, natural=False)

        return KernelCase(f"inference-{width}", lambda: (forward, (query, key, key)))

    with generation.assumed(generation_name):
        found = compile_mosaic_kernels([make_case(128), make_case(256)], generation_name)
    assert not (failed := mosaic_failures(found)), "\n".join(failed)


@INTERPRETS
def test_an_fp32_decode_steps_programs_are_its_walks_grid_and_its_step_is_on_par_interpreted():
    """An fp32 decode step of 8 rows of 16 query heads over 8 key heads and 1024 keys on an H100: at an
    explicit tile its planner's programs a slice (`attention_decode.launch_programs`, a row's key head's
    packed query rows each, its parts stacked within their rows) times its slices are its walk's launch
    grid, 64 a slice, short of the device's 132, where counted with its parts the step filled it on paper;
    and the step as it plans itself is on par with the reference path (check 1)."""
    keys, heads, kv_heads = 1024, 16, 8
    spans = template.spans(1, keys, 8, lengths=jnp.full((8,), keys, jnp.int32))
    query = jnp.zeros((8, 1, heads, 64), jnp.float32)
    key = jax.ShapeDtypeStruct((8, keys, kv_heads, 64), jnp.float32)
    # The walk's columns its launch splits the value's 64 into (an fp32 step's parts' launch's).
    tiles = attention_mosaic.Tiles(64, 64, 2, 1, family="wgmma", columns=32)
    # Its parts' walk is the default precision's alone (`MosaicForward.refusal`); the suite runs at HIGHEST.
    with (generation.assumed("sm90"), tuning.pinned({attention_mosaic.MosaicForward: tiles}),
          jax.default_matmul_precision("default")):
        work, rows, *_ = attention_decode.planned(query, key, key, spans, template.Hooks())
        traced = jax.make_jaxpr(lambda q, k, v: attention_decode.attend(q, k, v, spans, interpret=True))(
            query, key, key).jaxpr
    # Each walk launch's programs, its mesh's grid (a Mosaic GPU launch's `mpmd_map`, `mesh.shape`'s grid
    # axes, its threads apart).
    walks = [math.prod(size for axis, size in equation.params["meshes"][0].shape.items()
                       if axis not in ("wg", "warp", "lane"))
             for equation in equations(traced) if "attention_forward" in str(equation.params.get("name"))]
    # One launch a column block of the values (`Tiles.columns`), each the same grid.
    assert walks and set(walks) == {attention_decode.launch_programs(rows, tiles) * work["plain"].slices}, (
        walks, work)
    assert attention_decode.launch_programs(rows, tiles) == 64

    eval_keys = 512
    eval_spans = template.spans(1, eval_keys, 1, lengths=jnp.full((1,), eval_keys, jnp.int32))
    draw = _one_query_draws(1, 4, eval_keys, 1, jnp.float32)

    def ours(query, key, value):
        with generation.assumed("sm90"), jax.default_matmul_precision("default"):
            return attention_decode.attend(query, key, value, eval_spans, interpret=True)

    def reference(query, key, value):
        return template.reference(query, key, value, eval_spans)

    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, "template fp32 decode of 512 keys", seeds=SEEDS)


def _query_gated(o, q_p):
    """An output hook of a `Kind.QUERY` parameter, its tile's `[rows, 1]` query values (row 5385's shape)."""
    assert o.ndim == 2 and q_p.ndim == 2 and q_p.shape == (o.shape[0], 1)
    return o * jax.nn.sigmoid(q_p[:, :1])


HOOKED_STEP_BATCHES = [
    ("sm80", ("single", "split")),
    ("sm90", ("single", "split", "single-head", "single-query")),
    ("sm100", ("single", "split")),
    ("sm120", ("single", "split")),
]
"""The hooked decode steps' compile batches, grouped per generation so shared compile-only setup and decode
planning caches run once per pair."""


def _gated(o, g):
    """A bf16 output gate (`Kind.OUTPUT`), row 5385's."""
    return o * jax.nn.sigmoid(g)


def _head_gated(o, h_p):
    """An output hook of a `Kind.HEAD` parameter, one value a head."""
    assert h_p.shape == ()
    return o * jax.nn.sigmoid(h_p)


def _hooked_step(step: str) -> tuple:
    """The hooked decode step `step` (`HOOKED_STEP_BATCHES`): its call, its operands and the output hook its
    merge's primitive carries where it splits (None where it walks whole)."""
    if step in ("single", "split"):
        batch, keys = (32, 256) if step == "single" else (1, 1024)
        q = jax.ShapeDtypeStruct((batch, 1, 8, 128), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((batch, keys, 2, 128), jnp.bfloat16)
        spans = template.spans(1, keys, batch, causal=False)
        sinks = jnp.zeros((8,), jnp.float32)

        def gated(q_in, k_in, v_in, g_in):
            hooks = template.Hooks(initial=template.sinks(sinks, batch, 1, 128),
                                   output=Hook(_gated, (Side(g_in, template.Kind.OUTPUT),)))
            return attention_decode.attend(q_in, k_in, v_in, spans, hooks, interpret=False)

        return gated, (q, k, k, q), _gated if step == "split" else None
    param, kind, mod = {"single-head": (jax.ShapeDtypeStruct((8,), jnp.float32), template.Kind.HEAD,
                                        _head_gated),
                        "single-query": (jax.ShapeDtypeStruct((32, 8, 1), jnp.bfloat16), template.Kind.QUERY,
                                         _query_gated)}[step]
    q = jax.ShapeDtypeStruct((32, 1, 8, 128), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((32, 256, 2, 128), jnp.bfloat16)
    spans = template.spans(1, 256, 32, causal=False)

    def deferred(q_in, k_in, v_in, p_in):
        hooks = template.Hooks(output=Hook(mod, (Side(p_in, kind),)))
        return attention_decode.attend(q_in, k_in, v_in, spans, hooks, interpret=False)

    return deferred, (q, k, k, param), mod


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "steps"), HOOKED_STEP_BATCHES,
                         ids=[f"{name}-{'+'.join(steps)}" for name, steps in HOOKED_STEP_BATCHES])
def test_a_decode_step_with_output_hooks_compiles_spill_free(generation_name, steps):
    """Row 5385: bf16 gated decode steps (`Kind.OUTPUT` bf16 gate + sinks) compile spill-free on
    sm80/sm90/sm100/sm120 for both batched single-slice and one-row split-KV, with split-KV carrying
    `output_mod` directly on the `merged_padded` primitive; an H100's head and query gates too (whose one
    query a merge of one slice finishes). Each case traces and compiles its own step alone, a split step
    certifying no config of the one-slice launch it never runs."""
    from fla_gdn_support import KernelCase
    from jax.core import ShapedArray
    from kernel_compile import compile_mosaic_kernels, mosaic_failures, runs

    from dew.nn import programs

    specs = [(step, *_hooked_step(step)) for step in steps]
    cases = []
    for step, call, operands, merged_mod in specs:
        def trace_evidence(traced, merged_mod=merged_mod):
            return [(eq.params.get("output_mod") is merged_mod, eq.invars[0].aval.shape[1]
                     if isinstance(eq.invars[0].aval, ShapedArray) else None)
                    for eq in programs.equations(traced.jaxpr.jaxpr)
                    if eq.primitive is merged.merged_padded_p]

        cases.append(KernelCase(step, lambda call=call, operands=operands: (call, operands),
                                trace_evidence=trace_evidence))
    with generation.assumed(generation_name):
        found = compile_mosaic_kernels(cases, generation_name)
    assert len(found) == len(specs) and not (failed := mosaic_failures(found)), "\n".join(failed)
    for record, (step, _, _, merged_mod) in zip(found, specs, strict=True):
        for run in runs([record]):
            merges = run["trace_evidence"]
            if merged_mod is not None:
                assert len(merges) == 1 and merges[0][0], (step, run["build"], merges)
            if step.startswith("single-"):
                assert merges[0][1] == 1, (step, run["build"], merges)
        if step == "split":
            # A split plan certifies its split walks alone (`_split` the last of a walk kernel's suffixes, a
            # scaled or natural one's too), no config of the one-slice launch it never runs.
            walks = [name.split("__")[0] for certified in record.get("certifications", [])
                     if certified["op"] == "MosaicForward" for name in certified["kernels"]]
            assert walks and all(name.endswith("_split") for name in walks), walks


def _softcap_or_windowed(case: str) -> tuple:
    """`test_softcap_and_windowed_decode_compile_spill_free`'s call `case` and its operands."""
    capped = template.Hooks(score=Hook(template.Capped(30.0)))
    if case == "softcap-d64-decode":
        spans = template.spans(1, 32768, 32, lengths=jnp.full((32,), 32768, jnp.int32))
        operands = (jax.ShapeDtypeStruct((32, 1, 32, 64), jnp.bfloat16),
                    *(jax.ShapeDtypeStruct((32, 32768, 8, 64), jnp.bfloat16),) * 2)
        return (lambda q, k, v: attention_decode.attend(q, k, v, spans, capped, interpret=False)), operands
    if case == "windowed-d128-decode":
        spans = template.spans(1, 4096, 128, lengths=jnp.full((128,), 4096, jnp.int32),
                               starts=jnp.full((128,), 3072, jnp.int32))
        operands = (jax.ShapeDtypeStruct((128, 1, 32, 128), jnp.bfloat16),
                    *(jax.ShapeDtypeStruct((128, 4096, 8, 128), jnp.bfloat16),) * 2)
        return (lambda q, k, v: attention_decode.attend(q, k, v, spans, None, interpret=False)), operands
    spans = template.spans(1024, 1024, 1, causal=True)
    operands = (jax.ShapeDtypeStruct((1, 1024, 16, 256), jnp.bfloat16),
                *(jax.ShapeDtypeStruct((1, 1024, 4, 256), jnp.bfloat16),) * 2)
    return (lambda q, k, v: attention_mosaic.forward(q, k, v, spans, capped, natural=False)), operands


SOFTCAP_OR_WINDOWED = [
    (name, tuple(case for case in ("softcap-d64-decode", "windowed-d128-decode", "softcap-d256-prefill")
                 if not (case == "softcap-d256-prefill" and name in ("sm90", "sm100"))))
    for name in ("sm80", "sm90", "sm100", "sm120")]
"""Its compile batches by generation; `sm90` and `sm100` `softcap-d256-prefill` are compiled in
`test_attention_mosaic_compile.FORWARD_GATE`."""


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "cases"), SOFTCAP_OR_WINDOWED,
                         ids=[name for name, _ in SOFTCAP_OR_WINDOWED])
def test_softcap_and_windowed_decode_compile_spill_free(generation_name, cases):
    """Row 4045: base-2 folded `Capped(30.0)` and statically unmasked interior decode tiles compile
    spill-free across sm80/sm90/sm100/sm120 on the softcap d64 (`32 x 32768`), windowed (`128 x 4096`,
    `starts=3072`), and d256 softcap prefill (`ET-PINSOFT`) shapes."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    built = []
    for case in cases:
        call, operands = _softcap_or_windowed(case)
        built.append(KernelCase(case, lambda call=call, operands=operands: (call, operands)))
    with generation.assumed(generation_name):
        found = compile_mosaic_kernels(built, generation_name)
    assert not (failed := mosaic_failures(found)), "\n".join(failed)


@COMPILES_ON_CPU
def test_decode_skips_query_pad_and_stats_transpose_with_exact_parity():
    """Single-position decode loads unpadded `[B, KV, G, D]` queries via `Family.pads_loaded` and hands
    batch-major `[B, 2, KV, S, R]` stats directly to `merged_padded`: matches `template.reference`
    interpreted and compiles spill-free across sm80/sm90/sm100/sm120 with no query `pad` and no stats
    `transpose` between the split walk and merge."""
    from fla_gdn_support import KernelCase
    from jax._src.pallas import mpmd
    from jax.core import ShapedArray
    from kernel_compile import compile_mosaic_kernels, mosaic_failures, runs

    from dew.nn.kernels.templates import assembled

    b, h, kv, keys, d = 2, 16, 4, 256, 64
    lengths = jnp.asarray([193, 256], jnp.int32)
    spans = template.spans(1, keys, b, lengths=lengths)

    def ours_interp(q, k, v):
        with generation.assumed("sm80"):
            return attention_decode.attend(q, k, v, spans, interpret=True)

    assert_as_exact(jax.jit(ours_interp), jax.jit(lambda q, k, v: template.reference(q, k, v, spans)),
                    functools.partial(_normals, (b, 1, h, d), (b, keys, kv, d), jnp.bfloat16),
                    "unpadded short-query decode", seeds=SEEDS)

    q_s = jax.ShapeDtypeStruct((8, 1, 32, 128), jnp.bfloat16)
    k_s = jax.ShapeDtypeStruct((8, 4096, 8, 128), jnp.bfloat16)
    lengths_s = jax.ShapeDtypeStruct((8,), jnp.int32)

    def call(q_, k_, v_, lens_):
        return attention_decode.attend(q_, k_, v_, template.spans(1, 4096, 8, lengths=lens_), interpret=False)

    def trace_evidence(traced):
        eqns = list(programs.equations(traced.jaxpr.jaxpr))
        split_q_shapes = [
            tuple(eq.invars[0].aval.shape) for eq in eqns
            if eq.primitive is mpmd.mpmd_map_p
            and assembled.kernel_of(eq.params["meshes"][0].kernel_name)[0].startswith("attention_forward")
            and isinstance(eq.invars[0].aval, ShapedArray)]
        merge_s_shapes = [
            tuple(eq.invars[1].aval.shape) for eq in eqns
            if eq.primitive is merged.merged_padded_p and isinstance(eq.invars[1].aval, ShapedArray)]
        pads = [tuple(eq.outvars[0].aval.shape) for eq in eqns
                if eq.primitive is jax.lax.pad_p and isinstance(eq.outvars[0].aval, ShapedArray)
                and eq.outvars[0].aval.dtype == jnp.bfloat16]
        # No fp32 transpose producing the 5D stacked stats tensor fed into `merged_padded`.
        stat_transposes = [
            tuple(eq.outvars[0].aval.shape) for eq in eqns
            if eq.primitive is jax.lax.transpose_p and isinstance(eq.outvars[0].aval, ShapedArray)
            and eq.outvars[0].aval.dtype == jnp.float32 and len(eq.outvars[0].aval.shape) == 5]
        return split_q_shapes, merge_s_shapes, pads, stat_transposes

    for gen in ("sm80", "sm90", "sm100", "sm120"):
        case = KernelCase(f"decode-zero-glue-{gen}", lambda: (call, (q_s, k_s, k_s, lengths_s)),
                          trace_evidence=trace_evidence)
        with generation.assumed(gen):
            found = compile_mosaic_kernels([case], gen)
        assert not (failed := mosaic_failures(found)), (gen, "\n".join(failed))
        for run in runs(found):
            split_q_shapes, merge_s_shapes, pads, stat_transposes = run["trace_evidence"]
            assert split_q_shapes and all(shape == (8, 8, 4, 128) for shape in split_q_shapes), (
                gen, split_q_shapes)
            assert merge_s_shapes and all(shape[:3] == (8, 2, 8) for shape in merge_s_shapes), (
                gen, merge_s_shapes)
            assert not pads, (gen, pads)
            assert not stat_transposes, (gen, stat_transposes)
