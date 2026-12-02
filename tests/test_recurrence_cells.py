"""A receipt's cells route the device generation and the geometry it timed alone
(`recurrence_chunk.PORT_CELLS`, `SCAN_CELLS`): every other call, and the same call on a sibling generation of
the same instruction family, takes the template (docs/design/kernel-templates.md: a declared cell is a
device generation's, never an instruction family's)."""

import contextlib
import dataclasses

import jax
import jax.numpy as jnp
import pytest
from test_recurrence_chunk import FORMED
from tool_support import load

from dew.nn.kernels import generation, recurrence_chunk
from dew.nn.kernels.recurrence_chunk import Chunk, chunk


def _measured_routes(choice, generation_name: str, run, *shapes, mesh=None) -> list:
    """The routes `choice`'s selector reports for `run` over operands of `shapes` traced
    (`jax.eval_shape`) on an assumed `generation_name`, under the abstract `mesh` where given: whether a
    receipt-backed cell (`Op.declared`) overrode its kernels' order, its route's refusal 'measured'."""
    with (generation.assumed(generation_name), generation.routes() as found,
          contextlib.nullcontext() if mesh is None else jax.sharding.use_abstract_mesh(mesh)):
        jax.eval_shape(run, *shapes)
    return [(route.kernel, route.refusal is not None and route.refusal.kind == 'measured')
            for route in found if route.choice == choice]


@pytest.mark.parametrize(('device', 'rows', 'tokens', 'product', 'packed', 'mesh', 'ported'), [
    ('sm100', 1, 4096, 'forward', False, None, True), ('sm100', 1, 4096, 'training', False, None, True),
    ('sm100', 2, 4096, 'forward', False, None, False), ('sm100', 1, 8192, 'forward', False, None, False),
    ('sm100', 1, 4096, 'forward', True, None, False), ('sm100', 2, 4096, 'forward', False, ('data', 2), True),
    ('sm100', 1, 4096, 'forward', False, ('tensor', 2), False),
    ('sm103', 1, 4096, 'forward', False, None, False)],
    ids=['timed forward', 'timed training', 'two rows', 'longer', 'packed', 'two rows split', 'heads split',
         'timed forward on a B300'])
def test_a_b200s_port_cell_overrides_only_the_extent_its_receipt_timed(device, rows, tokens, product, packed,
                                                                     mesh, ported):
    """A bf16 gated delta net of Qwen3.5-27B's heads (16 key heads, 48 value heads, 128 wide) on a B200,
    whose forward and training a receipt timed on fla's port at one unpacked row of 4096 tokens
    (`recurrence_chunk.PORT_CELLS`, `TIMED`): the delta rule's selector runs the port by that receipt where
    each launch's shard computes that (two rows split over two devices among them), and for more rows,
    other tokens, packed documents or heads split apart no receipt overrides its kernels' order, where
    every length, batch and split at those heads took the port (row 8991): the template's, as a B300's
    (sm103, the same family's) at the timed shape: a declared cell is a device generation's."""
    # A training step's mesh, its axes automatic: the rules place each operand (`sharding.grouped_heads`).
    mesh = None if mesh is None else jax.sharding.AbstractMesh((mesh[1],), (mesh[0],),
                                                               axis_types=(jax.sharding.AxisType.Auto,))
    gates = (jax.ShapeDtypeStruct((rows, tokens, 48), jnp.float32),
             jax.ShapeDtypeStruct((rows, tokens, 48), jnp.bfloat16))
    shapes = [jax.ShapeDtypeStruct((rows, tokens, heads, 128), jnp.bfloat16) for heads in (16, 16, 48)]
    starts = [jax.ShapeDtypeStruct((rows, tokens), jnp.bool_)] if packed else []

    def forward(query, key, value, g, beta, *starts):
        given = starts[0] if starts else None
        return recurrence_chunk.chunk_gated_delta_rule(query, key, value, g, beta, starts=given)[0]

    run = forward if product == 'forward' else jax.grad(lambda *o: forward(*o).astype(jnp.float32).sum(),
                                                        argnums=(0, 1, 2))
    found = _measured_routes(recurrence_chunk.GATED_DELTA.choice, device, run, *shapes, *gates, *starts,
                             mesh=mesh)
    assert all(measured == ported for _, measured in found) and found, found
    assert {kernel for kernel, _ in found} == {'fla' if ported else 'mosaic_gpu'}, found


@pytest.mark.parametrize(('device', 'receipt', 'changed', 'keys', 'output', 'declared'), [
    ('sm80', '4b', {}, 'bfloat16', 'float32', 'pallas'),
    ('sm80', '4b', {}, 'bfloat16', 'bfloat16', 'mosaic_gpu'),
    ('sm80', '30b', {}, 'bfloat16', 'float32', 'mosaic_gpu'),
    ('sm80', '30b', {}, 'bfloat16', 'bfloat16', 'mosaic_gpu'),
    ('sm80', '4b', {}, 'float32', 'float32', None),
    ('sm80', '4b', {'batch': 2}, 'bfloat16', 'float32', 'mosaic_gpu'),
    ('sm80', '4b', {'length': 2048}, 'bfloat16', 'float32', 'mosaic_gpu'),
    ('sm80', '4b', {'packed': True}, 'bfloat16', 'float32', 'mosaic_gpu'),
    ('sm80', '4b', {'value_width': 96}, 'bfloat16', 'float32', 'mosaic_gpu'),
    ('sm80', '30b', {'value_heads': 32}, 'bfloat16', 'float32', 'mosaic_gpu'),
    ('sm80', '30b', {'chunk': 256}, 'bfloat16', 'float32', 'mosaic_gpu'),
    *[(sibling, '4b', {}, 'bfloat16', 'float32', None) for sibling in ('sm86', 'sm89')],
    ('sm120', '4b', {}, 'bfloat16', 'float32', 'mosaic_gpu')],
    ids=['4B', '4B of a bf16 output', '30B', '30B of a bf16 output', '4B of float32 keys', '4B of two rows',
         '4B shorter', '4B packed', 'heads padded to 4B\'s', 'another head count', 'another chunk',
         '4B on an A10', '4B on an L4', '4B on an RTX PRO 6000'])
def test_an_a100s_ssd_port_cells_override_only_the_geometries_their_receipt_timed(device, receipt, changed,
                                                                                keys, output, declared):
    """An SSD's bf16 training on an A100, whose receipt timed mamba_ssm's port faster than the template on
    Nemotron-H 4B's (tools/benchmark_recurrence.py's `SHAPES`, the one statement of a receipt's geometry;
    `recurrence_chunk.SCAN_CELLS`; 30B's the template's since M-JS-271b-a100 timed it the faster): the rated
    scan's selector runs the port (`declared`) by that receipt on those calls alone, and on another row
    count, length, chunk or head count, packed documents, heads only padded to the port's width as 4B's are
    (96 wide), or an output in the operands' bf16, which the receipt timed none of (`ScanCell.wide`, row
    11812), the template, no receipt overriding its kernels' order (row 8991); float32 keys the portable
    math (None). Another mma.sync generation at 4B's timed shape takes no receipt either: a declared cell is
    a device generation's, never an instruction family's; an RTX PRO 6000's the template whole, an A10's and
    an L4's (None) their kernels' order, its products the template's and the port's."""
    shape = dataclasses.replace(load("benchmark_recurrence").SHAPES[f"nemotron-h-{receipt}-ssd"],
                                **{name: value for name, value in changed.items() if name != 'packed'})
    rows, heads = (shape.batch, shape.length), shape.value_heads

    def loss(x, B, C, dt, A, D, *starts):
        operands = Chunk(C, B, x, beta=dt, rate=A, skip=D, starts=starts[0] if starts else None)
        return chunk(FORMED[4], operands, chunk_size=shape.chunk, dtype=output)[0].astype(jnp.float32).sum()

    shapes = (jax.ShapeDtypeStruct((*rows, heads, shape.value_width), jnp.bfloat16),
              *[jax.ShapeDtypeStruct((*rows, shape.key_heads, shape.key_width), keys)] * 2,
              jax.ShapeDtypeStruct((*rows, heads), jnp.float32),
              *[jax.ShapeDtypeStruct((heads,), jnp.float32)] * 2,
              *([jax.ShapeDtypeStruct(rows, jnp.bool_)] if changed.get('packed') else []))
    found = _measured_routes(recurrence_chunk.SCAN.choice, device, jax.grad(loss, argnums=(0, 1, 2, 3)),
                             *shapes)
    kernels = {kernel for kernel, _ in found}
    assert any(measured for _, measured in found) == (declared == 'pallas'), found
    assert declared is None or (declared in kernels if declared == 'pallas' else kernels == {declared}), found


def test_paired_multiblock_output_prices_triangular_value_products():
    """A paired call walking multiple row blocks (`Call.pair_blocks > 1`, row 14426) lowers and prices only
    the lower triangle of `blocks * (blocks + 1) // 2` local value products per chunk on `sm90`."""
    import functools

    import numpy as np

    from dew.nn.kernels import lowered
    from dew.nn.kernels.templates.recurrence import template

    shape = load("benchmark_recurrence").SHAPES["nemotron-h-30b-ssd"]
    length = 512
    target = generation.gpu_target("sm90")
    q = jax.ShapeDtypeStruct((1, length, shape.key_heads, shape.key_width), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, length, shape.key_heads, shape.key_width), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, length, shape.value_heads, shape.value_width), jnp.bfloat16)
    g = jax.ShapeDtypeStruct((1, length, shape.value_heads), jnp.float32)
    beta = jax.ShapeDtypeStruct((1, length, shape.value_heads), jnp.bfloat16)
    bound = template.MOSAIC.bind(q, k, v, g, beta, delta=False, rounded=True, values_gated=False)
    mesh = generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed(target), jax.sharding.use_abstract_mesh(mesh):
        tiles = template.MOSAIC.derived(bound, target)
        program = jax.jit(functools.partial(
            template.mosaic_rule, delta=False, rounded=True, values_gated=False, tiles=tiles,
        )).trace(q, k, v, g, beta).lower(lowering_platforms=("cuda",))
    assert tiles.chunk > 64, tiles
    blocks = tiles.chunk // 64
    paired = blocks * (blocks + 1) // 2
    output_calls = [call for call in lowered.kernel_calls(program)
                    if call.kind == "mosaic_gpu" and call.name.split("__")[0] == "recurrence_alone_output"]
    assert len(output_calls) == 1, output_calls
    expected = ((2 * 64 * 64 * paired * (shape.key_width + shape.value_width)
                 + 2 * tiles.chunk * shape.key_width * shape.value_width)
                * (length // tiles.chunk) * shape.value_heads)
    assert output_calls[0].model_flops == expected, (output_calls[0], expected, tiles)
    assert tiles.output_block == shape.value_width, tiles
    assert output_calls[0].flops == expected, (output_calls[0], expected, tiles)


def test_aligned_and_fla_site_arrays_trace_under_eval_shape():
    """GPU prepare traces draw functions under `jax.eval_shape` to learn shapes; `_aligned` and
    `fla_sites.Site.arrays` must not convert JAX tracers with `np.asarray` and fall back to concrete draws."""
    import fla_sites
    from test_recurrence_chunk import KEY_HEADS, KEY_WIDTH, LENGTH, ROWS, VALUE_WIDTH
    from test_recurrence_stability import RATED_HEADS, SITES, stressed

    (traced,) = jax.eval_shape(lambda: stressed(SITES['rated'], 'aligned keys', 0, value_heads=RATED_HEADS))
    assert traced.key.shape == (ROWS, LENGTH, KEY_HEADS, KEY_WIDTH)
    assert traced.value.shape == (ROWS, LENGTH, RATED_HEADS, VALUE_WIDTH)
    site_traced = jax.eval_shape(lambda: fla_sites.sites()['lightning'].arrays(0))
    assert site_traced['q'].shape == (ROWS, LENGTH, KEY_HEADS, KEY_WIDTH)
