"""The recurrence's routes: a B200's gated delta nets and Kimi delta attention take the template, no receipt
routing a cell to fla's port; a selective scan's receipt-backed cells route the device generation and the
geometry they timed alone (`recurrence_selective.PORTABLE_CELLS`); and inside a `shard_map` that checks
varying axes (`recurrence_chunk._varying`) each route takes the call on its own kernel natively, its launches
typing their results as its operands vary and its operands varying alike before it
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


def test_a_skips_pullback_joins_its_rows_bands_and_keeps_a_nan(accurate_forms):
    """Under the accurate forms a skip's gradient sums its rows in two bands
    (`recurrence_algebra.skipped_bands`, `mainloop_backward._summed_skip`): over padded values, rows whose
    high words alone pass fp32's range sum to their exact finite total, and a row's NaN is never hidden behind
    another's infinity."""
    from dew.nn.kernels.templates.recurrence import mainloop, template

    length, width, heads = 128, 18, (1, 128, 1)
    keys = jnp.zeros((*heads, 16), jnp.bfloat16)
    tiles = mainloop.Tiles(block_v=16, stages=1, chunk=64)

    def forward(skip):
        return template.mosaic_rule(keys, keys, jnp.ones((*heads, width), jnp.bfloat16),
                                    jnp.zeros(heads, jnp.float32), jnp.ones(heads, jnp.bfloat16), tiles=tiles,
                                    delta=False, rounded=True, values_gated=False, wide=True, skip=skip)

    _, pull = jax.vjp(forward, jnp.ones((1,), jnp.float32))

    def gradient(rows):
        final = jnp.zeros((1, 1, 16, width), jnp.float32)
        return np.asarray(pull((jnp.asarray(rows, jnp.float32), final))[0])

    across = np.zeros((*heads, width), np.float32)
    across[..., 0], across[..., 1] = 2.0 ** 121, -(2.0 ** 117)
    assert gradient(across)[0] == np.float32(length * (2.0 ** 121 - 2.0 ** 117))
    mixed = np.zeros((*heads, width), np.float32)
    mixed[0, 0, 0, 0], mixed[0, 1, 0, 0] = np.nan, np.inf
    assert np.isnan(gradient(mixed)).all()


def test_a_b200s_port_trains_a_gated_delta_net_whose_reverse_steps_past_its_tensor_memory():
    """Qwen3.5-27B's bf16 gated delta net on a B200 with the port of fla's kernels named: its forward and its
    gradient both take the port, the gradient's dq/dk/dw/dg launch (`fla_gdn.ChunkBwdDqkwg`) stepping past
    any config whose kernel asks more of the B200's 512 columns of tensor memory than it holds (960 at 32-wide
    value blocks; row 19543, where row 16783's port refused the gradient whole)."""

    shapes = [jax.ShapeDtypeStruct((1, 4096, heads, 128), jnp.bfloat16) for heads in (16, 16, 48)]
    gates = (jax.ShapeDtypeStruct((1, 4096, 48), jnp.float32),
             jax.ShapeDtypeStruct((1, 4096, 48), jnp.bfloat16))

    def forward(*operands):
        with generation.chosen(gated_delta_rule='fla'):
            return recurrence_chunk.chunk_gated_delta_rule(*operands)[0]

    def trained(*operands):
        return jax.grad(lambda *o: forward(*o).astype(jnp.float32).sum(), argnums=(0, 1, 2))(*operands)

    for fn in (forward, trained):
        found = _measured_routes(recurrence_chunk.GATED_DELTA.choice, 'sm100', fn, *shapes, *gates)
        assert {kernel for kernel, _ in found} == {'fla'}, (fn.__name__, found)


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
