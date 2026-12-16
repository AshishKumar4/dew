"""The recurrence's routes: a receipt's cells route the device generation and the geometry it timed alone
(`recurrence_chunk.PORT_CELLS`): every other call, and the same call on a sibling generation of
the same instruction family, takes the template (docs/design/kernel-templates.md: a declared cell is a
device generation's, never an instruction family's); and inside a `shard_map` that checks varying axes
(`recurrence_chunk._varying`) each route takes the call on its own kernel natively, its launches typing
their results as its operands vary and its operands varying alike before it
(`recurrence_chunk._per_product`), the replicated parameters' gradients summed over the map by their
varying casts' transposes; interpreted, a named kernel refuses it."""


import contextlib
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_FOR_TPU
from jax.sharding import PartitionSpec as P
from kernel_compile import _device, _tpu_device, compiling_for, lower_tpu_case
from tool_support import load

from dew.nn.kernels import generation, recurrence_chunk, recurrence_selective
from dew.nn.kernels.diagonal import diagonal_scan
from dew.nn.kernels.generation import Choice
from dew.nn.kernels.rwkv4 import wkv4
from dew.nn.kernels.selection import KernelRefused
from dew.nn.mixers import mamba
from dew.nn.mixers.mamba2 import chunk_ssd


def _measured_routes(choice, generation_name: str, run, *shapes, mesh=None) -> list:
    """The routes `choice`'s selector reports for `run` over operands of `shapes` traced
    (`jax.eval_shape`) on an assumed `generation_name`, under the abstract `mesh` where given: whether a
    receipt-backed cell (`Op.declared`) overrode its kernels' order, its route's refusal 'measured'."""
    with (generation.assumed(generation_name), generation.routes() as found,
          contextlib.nullcontext() if mesh is None else jax.sharding.use_abstract_mesh(mesh)):
        jax.eval_shape(run, *shapes)
    return [(route.kernel, route.refusal is not None and route.refusal.kind == 'measured')
            for route in found if route.choice == choice]


PORTED, TEMPLATE = {('fla', True)}, {('mosaic_gpu', False)}
"""A call's routes where its receipt's cell runs it on the port (measured), and where the template does."""


def _delta_rule(product: str):
    """The chunked delta rule's `product` over its operands (`chunk_gated_delta_rule`; `starts` its last where
    given): its output, or a training step's gradient of its queries, keys and values."""
    def forward(query, key, value, g, beta, *starts):
        given = starts[0] if starts else None
        return recurrence_chunk.chunk_gated_delta_rule(query, key, value, g, beta, starts=given)[0]

    return forward if product == 'forward' else jax.grad(
        lambda *operands: forward(*operands).astype(jnp.float32).sum(), argnums=(0, 1, 2))


@pytest.mark.parametrize(('device', 'rows', 'tokens', 'product', 'packed', 'mesh', 'routes'), [
    ('sm100', 1, 4096, 'forward', False, None, PORTED),
    ('sm100', 1, 4096, 'training', False, None, PORTED | TEMPLATE),
    ('sm100', 2, 4096, 'forward', False, None, TEMPLATE),
    ('sm100', 1, 8192, 'forward', False, None, TEMPLATE),
    ('sm100', 1, 4096, 'forward', True, None, TEMPLATE),
    ('sm100', 2, 4096, 'forward', False, ('data', 2), PORTED),
    ('sm100', 1, 4096, 'forward', False, ('tensor', 2), TEMPLATE),
    ('sm103', 1, 4096, 'forward', False, None, TEMPLATE)],
    ids=['timed forward', 'timed training', 'two rows', 'longer', 'packed', 'two rows split', 'heads split',
         'timed forward on a B300'])
def test_a_b200s_port_cell_overrides_only_the_extent_its_receipt_timed(device, rows, tokens, product, packed,
                                                                     mesh, routes):
    """A bf16 gated delta net of Qwen3.5-27B's heads (16 key heads, 48 value heads, 128 wide) on a B200,
    whose forward a receipt timed on fla's port at one unpacked row of 4096 tokens, its training the
    template's (the port's ran past a B200's tensor memory) (`recurrence_chunk.PORT_CELLS`, `TIMED`): the
    delta rule's selector runs the port by that receipt where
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
    found = _measured_routes(recurrence_chunk.GATED_DELTA.choice, device, _delta_rule(product), *shapes,
                             *gates, *starts, mesh=mesh)
    assert set(found) == routes, found


@pytest.mark.parametrize('product', ['forward', 'training'])
def test_kimi_delta_attention_on_a_b200_takes_the_template(product):
    """Kimi Linear's delta attention (32 heads of 128, a decay a key dimension) at one bf16 row of 4096
    tokens on a B200, a cell a receipt once routed to fla's port: the template, whose forward and training
    ran there in 0.61 and 2.31 ms against the port's 1.10 and 4.84 (REC-b200-port-cells-162e05ab), no
    declared cell overriding its kernels' order (`recurrence_chunk.PORT_CELLS`)."""
    shapes = [jax.ShapeDtypeStruct((1, 4096, 32, 128), jnp.bfloat16) for _ in range(3)]
    gates = (jax.ShapeDtypeStruct((1, 4096, 32, 128), jnp.float32),
             jax.ShapeDtypeStruct((1, 4096, 32), jnp.bfloat16))
    found = _measured_routes(recurrence_chunk.GATED_DELTA.choice, 'sm100', _delta_rule(product), *shapes,
                             *gates)
    assert set(found) == TEMPLATE, found


PORTABLE = {('xla', True)}
"""A selective scan's route where its receipt's cell runs it on the portable math (measured)."""


@pytest.mark.parametrize(('device', 'rows', 'tokens', 'product', 'routes'), [
    ('sm100', 8, 1, 'forward', PORTABLE),
    ('sm100', 8, 16, 'training', TEMPLATE | PORTABLE),
    ('sm100', 8, 8, 'forward', TEMPLATE),
    ('sm100', 8, 64, 'training', TEMPLATE),
    ('sm100', 1, 1, 'forward', TEMPLATE),
    ('sm90', 8, 1, 'forward', TEMPLATE),
    ('sm103', 8, 16, 'training', TEMPLATE)],
    ids=['timed decode', 'timed short training', 'longer decode', 'longer training', 'one row', 'on an H100',
         'on a B300'])
def test_a_b200s_portable_selective_cells_override_only_what_their_receipt_timed(device, rows, tokens,
                                                                                product, routes):
    """Mamba-1 2.8B's bf16 selective scan (8 rows, 5120 channels, 16 states) on a B200, whose decode step's
    one token and training steps of 1 to 32 tokens a receipt timed faster on the portable math
    (`recurrence_selective.PORTABLE_CELLS`): the selector runs the portable math there, its route's refusal
    'measured' (a training step's forward of 16 tokens the template's, as it timed), and the template at
    more tokens, at other rows and on another generation, the same family's B300 among them."""
    shapes = (jax.ShapeDtypeStruct((rows, tokens, 5120), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((5120, 16), jnp.float32),
        *(jax.ShapeDtypeStruct((rows, tokens, 16), jnp.bfloat16),) * 2,
        jax.ShapeDtypeStruct((5120,), jnp.float32))
    run = _selective if product == 'forward' else jax.grad(
        lambda *operands: _selective(*operands).astype(jnp.float32).sum(), argnums=(0, 1))
    found = _measured_routes(Choice.SELECTIVE_SCAN, device, run, *shapes)
    assert set(found) == routes, found


def test_paired_multiblock_output_prices_triangular_value_products():
    """A paired call walking multiple row blocks (`Call.pair_blocks > 1`, row 14426) lowers and prices only
    the lower triangle of `blocks * (blocks + 1) // 2` local value products per chunk on `sm90`."""
    import functools

    from dew.nn.kernels import lowered
    from dew.nn.kernels.templates.recurrence import mainloop, template

    shape = load("benchmark_recurrence").SHAPES["nemotron-h-30b-ssd"]
    target = generation.gpu_target("sm90")
    family = template.bundle(target)
    assert family is not None
    pair = family.role_rows
    blocks = 2
    chunk = blocks * pair
    length = 4 * chunk
    q = jax.ShapeDtypeStruct((1, length, shape.key_heads, shape.key_width), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, length, shape.key_heads, shape.key_width), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, length, shape.value_heads, shape.value_width), jnp.bfloat16)
    g = jax.ShapeDtypeStruct((1, length, shape.value_heads), jnp.float32)
    beta = jax.ShapeDtypeStruct((1, length, shape.value_heads), jnp.bfloat16)
    bound = template.MOSAIC.bind(q, k, v, g, beta, delta=False, rounded=True, values_gated=False)
    tiles = mainloop.Tiles(block_v=shape.value_width, stages=1, block_o=shape.value_width, chunk=chunk)
    mesh = generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed(target), jax.sharding.use_abstract_mesh(mesh):
        assert template.MOSAIC.legal(bound, tiles, target), tiles
        program = jax.jit(functools.partial(
            template.mosaic_rule, delta=False, rounded=True, values_gated=False, tiles=tiles,
        )).trace(q, k, v, g, beta).lower(lowering_platforms=("cuda",))
    paired = blocks * (blocks + 1) // 2
    output_calls = [call for call in lowered.kernel_calls(program)
                    if call.kind == "mosaic_gpu" and call.name.split("__")[0] == "recurrence_alone_output"]
    assert len(output_calls) == 1, output_calls
    expected = ((2 * pair * pair * paired * (shape.key_width + shape.value_width)
                 + 2 * chunk * shape.key_width * shape.value_width)
                * (length // chunk) * shape.value_heads)
    assert output_calls[0].model_flops == expected, (output_calls[0], expected, tiles)
    assert output_calls[0].flops == expected, (output_calls[0], expected, tiles)


def test_aligned_and_fla_site_arrays_trace_under_eval_shape():
    """GPU prepare learns shapes via `_first_draws` without `ConcreteDraws`, while preserving aligned keys."""
    import warnings

    import fla_sites
    from arm_store import ConcreteDraws, _first_draws
    from test_recurrence_chunk import KEY_HEADS, KEY_WIDTH, LENGTH, ROWS, VALUE_WIDTH, draw, hosted
    from test_recurrence_stability import RATED_HEADS, SITES, _aligned_key, stressed

    def aligned_draw(seed: int):
        return stressed(SITES['rated'], 'aligned keys', seed, value_heads=RATED_HEADS)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConcreteDraws)
        (first,) = _first_draws(aligned_draw, [0, 1], "aligned keys")
        (site_first,) = _first_draws(fla_sites.sites()['lightning'].arrays, [0, 1], "lightning")
    assert not [w for w in caught if issubclass(w.category, ConcreteDraws)], caught
    (operands,) = first
    assert operands.key.shape == (ROWS, LENGTH, KEY_HEADS, KEY_WIDTH)
    assert operands.value.shape == (ROWS, LENGTH, RATED_HEADS, VALUE_WIDTH)
    (plain,) = draw(SITES['rated'], packed=False, seed=0, value_heads=RATED_HEADS)
    expected = hosted(_aligned_key(np.asarray(plain.key), np.random.default_rng([0, 99]).standard_normal))
    np.testing.assert_array_equal(np.asarray(operands.key), np.asarray(expected))
    assert not np.array_equal(np.asarray(operands.key), np.asarray(plain.key))
    assert site_first['q'].shape == (ROWS, LENGTH, KEY_HEADS, KEY_WIDTH)


@pytest.mark.parametrize('value_width', [16, 18], ids=['unpadded', 'padded'])
def test_skip_pullback_preserves_range_and_nan_propagation(value_width):
    """Two-band skip reduction (`recurrence_algebra.skipped_bands`) keeps alternating large-magnitude rows
    finite and never hides a row's NaN behind another row's infinity on either unpadded or padded paths."""

    from dew.nn.kernels.templates.recurrence import mainloop, template

    length, key_width = 128, 16
    zeros_qk = jnp.zeros((1, length, 1, key_width), jnp.bfloat16)
    values = jnp.ones((1, length, 1, value_width), jnp.bfloat16)
    log_decay = jnp.zeros((1, length, 1), jnp.float32)
    beta = jnp.ones((1, length, 1), jnp.bfloat16)
    skip = jnp.ones((1,), jnp.float32)
    tiles = mainloop.Tiles(block_v=16, stages=1, chunk=64)

    def forward(skip_param):
        return template.mosaic_rule(zeros_qk, zeros_qk, values, log_decay, beta, tiles=tiles, delta=False,
                                    rounded=True, values_gated=False, wide=True, skip=skip_param)

    _, pull = jax.vjp(forward, skip)
    final_grad = jnp.zeros((1, 1, key_width, value_width), jnp.float32)

    # Single row exceeding the per-row band guard (`peak > f32_max / cols`): falls back to unbanded `hi`
    # with `lo == 0`, preserving exact finite sums without order-dependent cancellation.
    out_grad = np.zeros((1, length, 1, value_width), dtype=np.float32)
    out_grad[0, 0, 0, 0] = 2.0 ** 127
    out_grad[0, 0, 0, 1] = 2.0 ** 126
    (dskip_range,) = pull((jnp.asarray(out_grad), final_grad))
    assert np.isfinite(np.asarray(dskip_range)).all(), dskip_range
    assert float(np.asarray(dskip_range)[0]) == np.float32(3.0 * (2.0 ** 126))
    # 128 tokens each passing the row guard with 2**121 and -2**117: high words alone sum to 2**128 (+inf),
    # while joining each row's bands before the head reduction totals 2**128 - 2**124 exactly.
    across_tokens = np.zeros((1, length, 1, value_width), dtype=np.float32)
    across_tokens[0, :, 0, 0] = 2.0 ** 121
    across_tokens[0, :, 0, 1] = -(2.0 ** 117)
    (dskip_tokens,) = pull((jnp.asarray(across_tokens), final_grad))
    assert np.isfinite(np.asarray(dskip_tokens)).all(), dskip_tokens
    assert float(np.asarray(dskip_tokens)[0]) == np.float32(2.0 ** 128 - 2.0 ** 124)
    # One row with NaN and another row with +inf: dskip must propagate NaN rather than return +inf.
    nan_inf = np.zeros((1, length, 1, value_width), dtype=np.float32)
    nan_inf[0, 0, 0, 0] = np.nan
    nan_inf[0, 1, 0, 0] = np.inf
    (dskip_nan,) = pull((jnp.asarray(nan_inf), final_grad))
    assert np.isnan(np.asarray(dskip_nan)).all(), dskip_nan


def test_a_b200s_port_refuses_a_gated_delta_nets_gradient_its_tensor_memory_cannot_hold():
    """Qwen3.5-27B's bf16 gated delta net on a B200 with the port of fla's kernels named: its forward runs
    on the port, and its gradient, whose dq/dk/dw/dg launch asked 960 of the B200's 512 columns of tensor
    memory and failed to run (row 16783), is refused as it is traced rather than launched."""

    shapes = [jax.ShapeDtypeStruct((1, 4096, heads, 128), jnp.bfloat16) for heads in (16, 16, 48)]
    gates = (jax.ShapeDtypeStruct((1, 4096, 48), jnp.float32),
             jax.ShapeDtypeStruct((1, 4096, 48), jnp.bfloat16))

    def forward(*operands):
        with generation.chosen(gated_delta_rule='fla'):
            return recurrence_chunk.chunk_gated_delta_rule(*operands)[0]

    found = _measured_routes(recurrence_chunk.GATED_DELTA.choice, 'sm100', forward, *shapes, *gates)
    assert {kernel for kernel, _ in found} == {'fla'}, found
    with pytest.raises(KernelRefused), generation.assumed('sm100'):
        jax.eval_shape(jax.grad(lambda *o: forward(*o).astype(jnp.float32).sum(), argnums=(0, 1, 2)),
                       *shapes, *gates)


S, BF, F32 = jax.ShapeDtypeStruct, jnp.bfloat16, jnp.float32
ROWS = P("data")


def _gated_delta(query, key, value, g, beta):
    return recurrence_chunk.chunk_gated_delta_rule(query, key, value, g, beta)[0]


def _rated(x, dt, rate, b, c, skip):
    return chunk_ssd(x, dt, rate, b, c, skip, chunk_size=64)[0]


def _selective(x, dt, rate, b, c, skip, starts=None):
    return recurrence_selective.selective_scan(x, dt, rate, b, c, skip, None, starts,
                                               portable=mamba.selective_scan)[0]


def _diagonal(x, g, starts=None):
    return diagonal_scan(x, g, starts=starts)[0]


def _wkv4(time_decay, time_first, key, value, starts=None):
    return wkv4(time_decay, time_first, key, value, None, starts)[0]


GATED = ((S((1, 256, 2, 128), BF), S((1, 256, 2, 128), BF), S((1, 256, 4, 128), BF), S((1, 256, 4), F32),
          S((1, 256, 4), BF)), (ROWS,) * 5)
RATED = ((S((1, 256, 4, 64), BF), S((1, 256, 4), F32), S((4,), F32), S((1, 256, 1, 64), BF),
          S((1, 256, 1, 64), BF), S((4,), F32)), (ROWS, ROWS, P(), ROWS, ROWS, P()))
CHANNELS = ((S((1, 256, 256), BF), S((1, 256, 256), BF), S((256, 16), F32), S((1, 256, 16), BF),
             S((1, 256, 16), BF), S((256,), F32)), (ROWS, ROWS, P(), ROWS, ROWS, P()))
STARTS = S((1, 256), jnp.bool_)
ROUTES = {
    "gated delta net, template": (_gated_delta, GATED, Choice.GATED_DELTA_RULE, "mosaic_gpu"),
    "gated delta net, port": (_gated_delta, GATED, Choice.GATED_DELTA_RULE, "fla"),
    "rated scan, template": (_rated, RATED, Choice.SSD, "mosaic_gpu"),
    "rated scan, port": (_rated, RATED, Choice.SSD, "pallas"),
    "selective scan": (_selective, CHANNELS, Choice.SELECTIVE_SCAN, "xla"),
    "diagonal scan": (_diagonal, ((S((1, 256, 256), BF), S((1, 256, 256), F32)), (ROWS, ROWS)),
                      Choice.DIAGONAL_SCAN, "mosaic_gpu"),
    "rwkv4": (_wkv4, ((S((256,), F32), S((256,), F32), S((1, 256, 256), BF), S((1, 256, 256), BF)),
                      (P(), P(), ROWS, ROWS)), Choice.WKV4, "mosaic_gpu"),
    "selective scan, rows' documents alone": (_selective, ((*CHANNELS[0], STARTS), (P(),) * 6 + (ROWS,)),
                                               Choice.SELECTIVE_SCAN, "xla"),
    "diagonal scan, rows' documents alone": (_diagonal, ((S((1, 256, 256), BF), S((1, 256, 256), F32),
                                                         STARTS), (P(), P(), ROWS)),
                                              Choice.DIAGONAL_SCAN, "mosaic_gpu"),
    "rwkv4, rows' documents alone": (_wkv4, ((S((256,), F32), S((256,), F32), S((1, 256, 256), BF),
                                              S((1, 256, 256), BF), STARTS), (P(),) * 4 + (ROWS,)),
                                     Choice.WKV4, "mosaic_gpu"),
}
"""Each route through a `varying` requirement: its call, its operands and their placement over the map's rows
(a rate's, a skip's and RWKV4's decays replicated), and the kernel it names: the selective scan's portable
math, whose template's backward takes refs no Mosaic GPU launch takes varying. A channel walk's documents
alone may vary over the rows, its signals replicated: the walk varies with them."""


def _training(call, shapes, specs, mesh, choice: Choice, kernel: str):
    """A training step's value and every float operand's gradient of `call`'s summed output inside a
    `shard_map` over `mesh`'s rows that checks varying axes, `call` on `choice`'s `kernel`."""
    def loss(*operands):
        with generation.chosen(**{choice.value: kernel}):
            return jax.lax.psum(call(*operands).astype(F32).sum(), "data")

    mapped = jax.shard_map(loss, mesh=mesh, in_specs=specs, out_specs=P(), check_vma=True)
    floats = tuple(index for index, shape in enumerate(shapes) if jnp.issubdtype(shape.dtype, jnp.floating))
    return jax.value_and_grad(mapped, argnums=floats)


def _routes(found) -> set:
    return {(each.choice, each.kernel) for each in found}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_checked_maps_call_trains_on_its_kernel_natively(route):
    """A call of each route inside a checked `shard_map`, its forward and every operand's gradient, lowered
    for a compile-only H100: on the kernel it names, natively, where every route once took the portable math
    there; a replicated parameter's gradient (the rated and selective scans' rate and skip, RWKV4's
    decays) its varying cast's transpose sums, where each kernel's pullback formed each shard's own and JAX
    refused it as the parameter's type, and a zero state or a buffer a launch writes enters varying as
    the call's operands do, which JAX refused as a pullback's type, the portable selective scan's carry
    too, which JAX refused as its scan's. A channel walk whose documents alone vary over the rows varies its
    replicated signals with them, their gradients summed over the map, where its starts were left out of
    the operands varied alike and JAX refused the signals' rows' own gradients as their type."""
    call, (shapes, specs), choice, kernel = ROUTES[route]
    mesh = _device("sm90")
    with compiling_for("sm90", mesh), generation.routes() as found:
        jax.jit(_training(call, shapes, specs, mesh, choice, kernel)).trace(*shapes).lower()
    assert _routes(found) == {(choice, kernel)}, found


@COMPILES_FOR_TPU
def test_a_checked_maps_gated_delta_net_trains_on_the_template_on_a_tpu_core():
    """The gated delta net inside a checked `shard_map`, its forward and every operand's gradient, lowered for
    a compile-only v5e: on the recurrence template's TPU core bundle, natively."""
    shapes, specs = GATED
    step = _training(_gated_delta, shapes, specs, _tpu_device("v5e"), Choice.GATED_DELTA_RULE, "mosaic_gpu")
    with generation.routes() as found:
        lower_tpu_case(step, shapes, "v5e")
    assert _routes(found) == {(Choice.GATED_DELTA_RULE, "mosaic_gpu")}, found


@pytest.mark.mesh(devices=2)
def test_an_interpreted_checked_maps_call_refuses_the_template_named():
    """The gated delta net with the template named inside a checked `shard_map` over two CPU devices' rows,
    interpreted: refused for its varying operands (`_varying`), as Pallas's interpreter traces a launch's body
    apart from the map, where the axes its values vary over are bound to none."""
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("data",))
    shapes, specs = GATED
    operands = [jnp.zeros((2, *shape.shape[1:]), shape.dtype) for shape in shapes]
    with generation.assumed("sm90", interpreted=True), pytest.raises(KernelRefused) as refused:
        step = _training(_gated_delta, shapes, specs, mesh, Choice.GATED_DELTA_RULE, "mosaic_gpu")
        jax.jit(step)(*operands)
    assert refused.value.first.code == "varying", refused.value


def test_a_scoreboard_command_naming_an_arm_its_shape_lacks_is_refused_before_it_draws(monkeypatch, capsys):
    """tools/benchmark_recurrence.py's commands that name no run (`selected`): JAX mode's `hand` on Mamba-3,
    which has no kernel of its own beside the template, torch mode's `mamba_ssm` on it, torch mode naming
    no arm, and an arm of the other mode over every shape (`jax --arm fla`, `torch --arm xla`), each refused
    naming the valid choices before an operand is drawn (rows 17189, 17201: each ran nothing and exited 0);
    'all' still runs each shape whose arms list the one named, the rest left out."""
    bench = load("benchmark_recurrence")

    def drawn(shape):
        raise AssertionError(f"{shape} drawn for a refused command")

    monkeypatch.setattr(bench, "operands", drawn)
    for argv, named in ((["jax", "--shape", "mamba3-siso", "--arm", "hand"], "['template', 'mosaic', 'xla']"),
                        (["torch", "--shape", "mamba3-siso", "--arm", "mamba_ssm"], "its arms there are []"),
                        (["torch", "--shape", "mamba3-siso"], "['fla', 'flashqla', 'mamba_ssm']"),
                        (["jax", "--arm", "fla"], "'template', 'mosaic', 'hand', 'xla', 'native'"),
                        (["torch", "--arm", "xla"], "['fla', 'flashqla', 'mamba_ssm']")):
        with pytest.raises(SystemExit) as ended:
            bench.main(argv)
        assert ended.value.code == 2, argv
        assert named in capsys.readouterr().err, argv
    hands = dict(bench.selected("jax", "all", "hand"))
    assert "mamba3-siso" not in hands and hands["qwen3.5-27b-gdn"] == ("hand",), hands


def test_a_timed_arm_failing_at_a_stage_keeps_the_stages_before_it(monkeypatch, capsys):
    """A scoreboard arm whose forward plus backward raises a ValueError no message prefix names (a TPU's
    `NoKernels`, `dew.telemetry.benchmark`) after its forward was timed: its row keeps the forward's time
    and names the stage that failed, written before the run exits nonzero (row 17192: the error escaped past
    the row, the forward's time lost)."""
    from dew.telemetry import benchmark

    bench = load("benchmark_recurrence")
    calls = []

    class Timed:
        def kernels(self, compiled, *operands):
            calls.append(len(operands))
            if len(operands) > 2:  # the forward plus backward's, its cotangents first
                raise benchmark.NoKernels("no kernel of the call was read")
            return [benchmark.KernelTime("short_conv", 1.5)]

    monkeypatch.setattr(benchmark, "device_time", lambda: contextlib.nullcontext(Timed()))
    with pytest.raises(SystemExit) as ended:
        bench.main(["jax", "--shape", "qwen3.5-9b-conv", "--arm", "hand", "--length", "64", "--warmup", "1",
                    "--repeats", "2"])
    assert ended.value.code, "a failed arm's run exits nonzero"
    (row,) = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert row["fwd_ms"] == 1.5 and row["fwd_bwd_ms"] is None, row
    assert row["failed_stage"] == "fwd_bwd_ms" and row["error"].startswith("NoKernels"), row
    assert calls == [2, 2, 2, 3], calls
