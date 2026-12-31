"""The recurrence's routes: inside a `shard_map` that checks varying axes (`recurrence_chunk._varying`) each
route takes the call on its own kernel natively, its launches typing their results as its operands vary and
its operands varying alike before it (`recurrence_chunk._per_product`), the replicated parameters' gradients
summed over the map by their varying casts' transposes; interpreted, a named kernel refuses it."""


import contextlib
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P
from kernel_compile import _device, compiling_for
from tool_support import load

from dew.nn.kernels import generation, recurrence_chunk, recurrence_selective
from dew.nn.kernels.diagonal import diagonal_scan
from dew.nn.kernels.generation import Choice
from dew.nn.kernels.recurrence_chunk import Chunk
from dew.nn.kernels.selection import KernelRefused
from dew.nn.mixers import mamba
from dew.nn.mixers.mamba2 import SSD, chunk_ssd


def _measured_routes(choice, generation_name: str | generation.GpuTarget, run, *shapes, mesh=None) -> list:
    """The routes `choice`'s selector reports for `run` over operands of `shapes` traced
    (`jax.eval_shape`) on an assumed `generation_name`, under the abstract `mesh` where given: whether a
    which evidence (`Op.declared`) overrode the normal kernel order, if any."""
    with (generation.assumed(generation_name), generation.routes() as found,
          contextlib.nullcontext() if mesh is None else jax.sharding.use_abstract_mesh(mesh)):
        jax.eval_shape(run, *shapes)
    return [(route.kernel, None if route.refusal is None else route.refusal.code)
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


@pytest.mark.parametrize(("key_heads", "per_key", "measured"),
                         [(16, False, set()), (32, True, {("fla", "reference")})])
def test_a_measured_delta_walk_tracks_its_device_and_yields_to_a_named_kernel(key_heads, per_key, measured):
    """Only an H100's forward and training of a decay a key dimension's (Kimi delta attention's) follow the
    reference measurement, fla's port; a decay a head's runs on Rime there (measurements.md M-REC-H100-2).
    An explicit kernel owns both products."""
    args = _delta_operands(key_heads, 32, per_key)

    def choices(device, run):
        return set(_measured_routes(Choice.GATED_DELTA_RULE, device, run, *args))

    hopper = generation.gpu_target("NVIDIA H100 80GB HBM3")
    gh200 = generation.gpu_target("NVIDIA GH200 480GB")
    for call in (_gated_delta, _delta_gradients):
        assert choices(hopper, call) == (measured or {("rime", None)})
    for call in (_gated_delta, _delta_gradients):
        assert choices("sm86", call) == choices(gh200, call) == {("rime", None)}
        with generation.chosen(gated_delta_rule="fla"):
            assert choices("sm86", call) == {("fla", None)}
        with generation.chosen(gated_delta_rule="rime"):
            assert choices(hopper, call) == {("rime", None)}


def test_a_named_handoff_does_not_force_a_tpu_scan_on_a_gpu():
    """An fp32 linear scan at highest precision needs whole products. Only a direct request for
    the TPU kernel may run it off a TPU. Naming Rime must not force that second kernel too."""
    from dew.nn.kernels.recurrence import Hooks

    tokens = S((2, 128, 4, 32), F32)
    gates = S(tokens.shape[:-1], F32)
    hooks = Hooks(decay="scalar", delta=False, write_gate=True)

    def scan(q, k, v, decay, gate):
        return recurrence_chunk.chunk(hooks, Chunk(q, k, v, log_decay=decay, beta=gate))

    def chosen(device, kernel):
        with generation.chosen(gated_delta_rule=kernel):
            found = _measured_routes(Choice.GATED_DELTA_RULE, device, scan,
                                     tokens, tokens, tokens, gates, gates)
        return {name for name, _ in found}

    with jax.default_matmul_precision("highest"):
        assert chosen("sm90", "rime") == {"xla"}
        assert chosen("sm90", "tpu") == chosen("v6e", "tpu") == {"tpu"}


def test_a_b200s_port_trains_a_gated_delta_net_whose_reverse_steps_past_its_tensor_memory():
    """Qwen3.5-27B's bf16 gated delta net on a B200 with the port of fla's kernels named: its forward and its
    gradient both take the port, the gradient's dq/dk/dw/dg launch (`fla_gdn.ChunkBwdDqkwg`) stepping past
    any config whose kernel asks more of the B200's 512 columns of tensor memory than it holds (960 at 32-wide
    value blocks; row 19543, where row 16783's port refused the gradient whole)."""

    args = _delta_operands(16, 48, per_key=False)
    with generation.chosen(gated_delta_rule="fla"):
        for run in (_gated_delta, _delta_gradients):
            found = _measured_routes(Choice.GATED_DELTA_RULE, "sm100", run, *args)
            assert {kernel for kernel, _ in found} == {"fla"}, (run.__name__, found)


S, BF, F32 = jax.ShapeDtypeStruct, jnp.bfloat16, jnp.float32
ROWS = P("data")


def _delta_operands(key_heads, value_heads, per_key):
    key = S((1, 4096, key_heads, 128), BF)
    value = S((1, 4096, value_heads, 128), BF)
    decay = S(value.shape if per_key else value.shape[:-1], F32)
    return key, key, value, decay, S(value.shape[:-1], BF)


def _gated_delta(query, key, value, g, beta):
    return recurrence_chunk.chunk_gated_delta_rule(query, key, value, g, beta)[0]


def _delta_gradients(*operands):
    return jax.grad(lambda *x: _gated_delta(*x).astype(F32).sum(), argnums=(0, 1, 2))(*operands)


def _rated(x, dt, rate, b, c, skip):
    return chunk_ssd(x, dt, rate, b, c, skip, chunk_size=64)[0]


def _rated_narrow(x, dt, rate, b, c, skip):
    """The rated scan with its output in its operands' dtype, as the Mamba-2 layer reads it, the form Rime's
    linear rule writes (`recurrence_chunk.RIME_SCAN`'s 'wide')."""
    operands = Chunk(c, b, x, beta=dt, rate=rate, skip=skip)
    return recurrence_chunk.chunk(SSD, operands, chunk_size=64, dtype=x.dtype)[0]


def _selective(x, dt, rate, b, c, skip, starts=None):
    return recurrence_selective.selective_scan(x, dt, rate, b, c, skip, None, starts,
                                               portable=mamba.selective_scan)[0]


def _diagonal(x, g, starts=None):
    return diagonal_scan(x, g, starts=starts)[0]


GATED = ((S((1, 256, 2, 128), BF), S((1, 256, 2, 128), BF), S((1, 256, 4, 128), BF), S((1, 256, 4), F32),
          S((1, 256, 4), BF)), (ROWS,) * 5)
RATED = ((S((1, 256, 4, 64), BF), S((1, 256, 4), F32), S((4,), F32), S((1, 256, 1, 64), BF),
          S((1, 256, 1, 64), BF), S((4,), F32)), (ROWS, ROWS, P(), ROWS, ROWS, P()))
CHANNELS = ((S((1, 256, 256), BF), S((1, 256, 256), BF), S((256, 16), F32), S((1, 256, 16), BF),
             S((1, 256, 16), BF), S((256,), F32)), (ROWS, ROWS, P(), ROWS, ROWS, P()))
STARTS = S((1, 256), jnp.bool_)
ROUTES = {
    "gated delta net, rime": (_gated_delta, GATED, Choice.GATED_DELTA_RULE, "rime"),
    "gated delta net, port": (_gated_delta, GATED, Choice.GATED_DELTA_RULE, "fla"),
    "selective scan": (_selective, CHANNELS, Choice.SELECTIVE_SCAN, "rime"),
    "diagonal scan": (_diagonal, ((S((1, 256, 256), BF), S((1, 256, 256), F32)), (ROWS, ROWS)),
                      Choice.DIAGONAL_SCAN, "rime"),
    "selective scan, rows' documents alone": (_selective, ((*CHANNELS[0], STARTS), (P(),) * 6 + (ROWS,)),
                                               Choice.SELECTIVE_SCAN, "rime"),
    "diagonal scan, rows' documents alone": (_diagonal, ((S((1, 256, 256), BF), S((1, 256, 256), F32),
                                                         STARTS), (P(), P(), ROWS)),
                                              Choice.DIAGONAL_SCAN, "rime"),
}
"""Each route through a `varying` requirement: its call, its operands and their placement over the map's rows
(a rate's and a skip's replicated), and the kernel it names. A channel walk's documents alone
may vary over the rows, its signals replicated: the walk varies with them. The rated scan trains on Rime's
linear rule nowhere until its launches give each step's decay gradient its own (ledger 21335): its forward
alone (`test_a_checked_maps_rated_scan_runs_its_forward_on_rime_and_is_refused_its_training`)."""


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
    there; a replicated parameter's gradient (the rated and selective scans' rate and skip) its varying
    cast's transpose sums, where each kernel's pullback formed each shard's own and JAX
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


@pytest.mark.parametrize("call", [_rated_narrow, _rated], ids=["narrow", "read wide"])
def test_a_checked_maps_rated_scan_runs_its_forward_on_rime_and_is_refused_its_training(call):
    """The rated scan inside a checked `shard_map` naming Rime's linear rule, lowered for a compile-only H100
    (`RATED`, its rate and skip replicated): its forward on Rime's launches natively, their results typed
    as its operands vary, and a training step refused its gradient (`recurrence_chunk._trains_decay`,
    ledger 21335), never handed Rime's known-wrong one."""
    shapes, specs = RATED
    mesh = _device("sm90")

    def forward(*operands):
        with generation.chosen(ssd="rime"):
            return jax.lax.psum(call(*operands).astype(F32).sum(), "data")

    mapped = jax.shard_map(forward, mesh=mesh, in_specs=specs, out_specs=P(), check_vma=True)
    with compiling_for("sm90", mesh), generation.routes() as found:
        jax.jit(mapped).trace(*shapes).lower()
    assert _routes(found) == {(Choice.SSD, "rime")}, found
    with compiling_for("sm90", mesh), pytest.raises(KernelRefused) as refused:
        jax.jit(_training(call, shapes, specs, mesh, Choice.SSD, "rime")).trace(*shapes).lower()
    assert refused.value.first.code == "gradient", refused.value


@pytest.mark.mesh(devices=2)
def test_an_interpreted_checked_maps_call_refuses_rime_named():
    """The gated delta net with Rime's launches named inside a checked `shard_map` over two CPU devices' rows,
    interpreted: refused for its varying operands (`_varying`), as off a GPU a launch's body is traced apart
    from the map, where the axes its values vary over are bound to none."""
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("data",))
    shapes, specs = GATED
    operands = [jnp.zeros((2, *shape.shape[1:]), shape.dtype) for shape in shapes]
    with generation.assumed("sm90", interpreted=True), pytest.raises(KernelRefused) as refused:
        step = _training(_gated_delta, shapes, specs, mesh, Choice.GATED_DELTA_RULE, "rime")
        jax.jit(step)(*operands)
    assert refused.value.first.code == "varying", refused.value


def _rime_launches(program) -> set[str]:
    """The Rime launches a traced program makes, each its composite's name (`composites.common._emit`)."""
    from dew.nn.programs import equations

    return {each.params["name"] for each in equations(program.jaxpr)
            if each.primitive.name == "composite" and each.params["name"].startswith("rime.")}


@pytest.mark.parametrize(("name", "arm", "choice", "kernel", "trains_on_rime"), [
    ("nemotron-h-4b-ssd", "dew", Choice.SSD, "rime", False),
    ("nemotron-h-30b-ssd", "dew", Choice.SSD, "rime", False),
    ("kimi-linear-kda", "hand", Choice.GATED_DELTA_RULE, "fla", False),
    ("qwen3-next-gdn", "hand", Choice.GATED_DELTA_RULE, "fla", False),
])
def test_the_benchmark_runs_the_layers_kernel_from_host_operands(name, arm, choice, kernel, trains_on_rime):
    """Each benchmark cell's arm on an H100 from host operands: its forward's route `kernel` (the named port's
    for a hand arm, the automatic choice's for Dew's), and its differentiated program read as it runs, apart
    from the forward's choice (`recurrence_chunk._per_product` selects the forward first): Rime's launches
    in it only where Rime trains the call (`trains_on_rime`; Mamba-2's rated scan on the portable math until
    Rime's launches give each step's decay gradient its own, ledger 21335, row 21361)."""
    import dataclasses

    bench = load("benchmark_recurrence")
    cell = bench.SHAPES[name]
    shape = dataclasses.replace(cell, length=cell.chunk + 3)
    with generation.assumed("sm90"):
        with jax.transfer_guard_host_to_device("disallow_explicit"):
            arms, refusals, inputs, cotangents = bench.jax_parts(shape, host=True)
        assert not refusals.get(arm)
        with generation.routes() as routes:
            program, (outputs, grads) = jax.make_jaxpr(
                bench.forward_backward(arms[arm]), return_shape=True)(cotangents, *inputs)
        assert (choice, kernel) in _routes(routes)
        assert bool(_rime_launches(program)) == trains_on_rime, _rime_launches(program)
        if kernel == "rime":
            assert {"rime.recurrence_chunk_h", "rime.recurrence_chunk_o"} <= _rime_launches(
                jax.make_jaxpr(arms[arm])(*inputs))
        if shape.kind == "kda":
            # Kimi's lower bound avoids a mask the size of all key decays,
            # in both the forward clamp and its transpose.
            from jax.core import ShapedArray

            from dew.nn.programs import equations

            masks = [result.aval.shape for eqn in equations(program.jaxpr) for result in eqn.outvars
                     if isinstance(result.aval, ShapedArray) and result.aval.dtype == jnp.bool_]
            assert inputs[3].shape not in masks
    for found, supplied in ((outputs, cotangents), (grads, inputs)):
        assert [(x.shape, x.dtype) for x in found] == [(x.shape, x.dtype) for x in supplied]



def test_a_scoreboard_of_fast_and_accurate_sweeps_in_one_receipt_reads_each_forms_apart():
    """tools/benchmark_recurrence.py's scoreboard (`markdown`) of one receipt holding a fast and an accurate
    sweep of one shape and device: a board each forms its JAX arms ran under, each reading its own arms'
    times (a receipt's row from before `--forms`, the fast ones'), never the other's, and the Torch arm's
    beside every one, marked; a receipt of the accurate sweep alone a board of it alone, and one of the Torch
    arm alone a board of that, no forms named."""
    bench = load("benchmark_recurrence")
    device = "NVIDIA H100 80GB HBM3"
    common = {"shape": "kimi-linear-kda", "length": bench.SHAPES["kimi-linear-kda"].length, "device": device}
    legacy, fast, accurate, torch = (
        {**common, "arm": "dew", "fwd_ms": 1.25, "fwd_bwd_ms": 3.5},
        {**common, "arm": "xla", "forms": "fast", "fwd_ms": 2.25, "fwd_bwd_ms": 6.5},
        {**common, "arm": "dew", "forms": "accurate", "fwd_ms": 1.75, "fwd_bwd_ms": 4.5},
        {**common, "arm": "fla", "fwd_ms": 0.75, "fwd_bwd_ms": 2.5})

    def boards(*rows):
        named = {}
        for line in bench.markdown(list(rows), "sha"):
            board = line.split("**")[1].rsplit(", ", 1)[1]
            named[board] = [*named.get(board, []), line]
        return named

    both = boards(legacy, fast, accurate, torch)
    assert sorted(both) == ["accurate forms", "fast forms"], both
    assert all(len(lines) == 1 for lines in both.values()), both
    (fast_board,), (accurate_board,) = both["fast forms"], both["accurate forms"]
    assert "dew 1.250" in fast_board and "xla 2.250" in fast_board and "1.750" not in fast_board, fast_board
    assert ("dew 1.750" in accurate_board and "xla not run" in accurate_board
            and "1.250" not in accurate_board), accurate_board
    assert all("fla (Torch, its own numbers) 0.750" in board for board in (fast_board, accurate_board)), both
    alone = boards(accurate, torch)
    assert list(alone) == ["accurate forms"], alone
    assert "fla (Torch, its own numbers) 0.750" in alone["accurate forms"][0], alone
    (torch_board,), = boards(torch).values()
    assert "Torch arms alone" in torch_board and "dew not run" in torch_board, torch_board


def test_a_scoreboard_command_naming_an_arm_its_shape_lacks_is_refused_before_it_draws(monkeypatch):
    """tools/benchmark_recurrence.py's commands that name no run (`selected`): JAX mode's `hand` on Mamba-3,
    which has no kernel of its own beside its route's, torch mode's `mamba_ssm` on it, torch mode naming
    no arm, and an arm of the other mode over every shape (`jax --arm fla`, `torch --arm xla`), each refused
    naming the valid choices before an operand is drawn (rows 17189, 17201: each ran nothing and exited 0);
    'all' still runs each shape whose arms list the one named, the rest left out."""
    bench = load("benchmark_recurrence")

    def drawn(shape):
        raise AssertionError(f"{shape} drawn for a refused command")

    monkeypatch.setattr(bench, "operands", drawn)
    for argv in (["jax", "--shape", "mamba3-siso", "--arm", "hand"],
                 ["torch", "--shape", "mamba3-siso", "--arm", "mamba_ssm"],
                 ["torch", "--shape", "mamba3-siso"],
                 ["jax", "--arm", "fla"], ["torch", "--arm", "xla"]):
        with pytest.raises(SystemExit) as ended:
            bench.main(argv)
        assert ended.value.code == 2, argv
    hands = dict(bench.selected("jax", "all", "hand"))
    assert "mamba3-siso" not in hands and hands["qwen3.5-27b-gdn"] == ("hand",), hands


def test_a_scoreboard_command_of_several_shapes_runs_each_shape_and_arm_apart(monkeypatch):
    """tools/benchmark_recurrence.py run over several shapes runs each shape and arm in a process of its own,
    whether it names its arm or not, so no arm reads another's peak memory as its own (a process's never
    falls), and hands each the length it was given, zero among them; a command of one shape and arm runs it
    where it is (`jax --arm native` over every conv shape ran them in one process, the 8,192-channel forward
    reading the 10,240-channel training step's high water)."""
    import subprocess

    bench = load("benchmark_recurrence")
    spawned = []

    def spawn(command, check):
        spawned.append(tuple(command[command.index(flag) + 1] for flag in ("--shape", "--arm", "--length")))
        return subprocess.CompletedProcess(command, 0)

    def in_process(*_):
        raise AssertionError("an arm of a several-shape command ran in the command's process")

    monkeypatch.setattr(bench.subprocess, "run", spawn)
    monkeypatch.setattr(bench, "jax_arms", in_process)
    for arm in ("native", None):
        spawned.clear()
        bench.main(["jax", *([] if arm is None else ["--arm", arm]), "--length", "0"])
        selected = bench.selected("jax", "all", arm)
        expected = [(name, each, "0") for name, arms in selected for each in arms]
        assert sorted(spawned) == sorted(expected) and len(expected) > 1, (arm, spawned)


def test_a_timed_arm_failing_at_a_stage_keeps_the_stages_before_it(monkeypatch, capsys):
    """A scoreboard arm whose forward plus backward raises a ValueError no message prefix names (a TPU's
    `NoKernels`, `dew.telemetry.benchmark`) after its forward was timed: its row keeps the forward's time
    and names the stage that failed, written before the run exits nonzero (row 17192: the error escaped past
    the row, the forward's time lost)."""
    import dataclasses

    from dew.nn.kernels.short_conv import xla_conv1d
    from dew.telemetry import benchmark

    bench = load("benchmark_recurrence")
    name = "qwen3.5-9b-conv"
    shape = dataclasses.replace(bench.SHAPES[name], length=64)
    _, _, inputs, cotangent = bench.jax_parts(shape)

    @jax.jit
    def reference(x, taps, seed):
        output, backward = jax.vjp(xla_conv1d, x, taps)
        return output, backward(seed)

    expected = reference(*inputs, cotangent)
    forward, trained = [], []

    class Timed:
        def kernels(self, compiled, *operands):
            result = jax.device_get(compiled(*operands))
            if isinstance(result, tuple):
                trained.append(result)
                raise benchmark.NoKernels("no kernel of the call was read")
            forward.append(result)
            return [benchmark.KernelTime("short_conv", 1.5)]

    monkeypatch.setattr(benchmark, "device_time", lambda: contextlib.nullcontext(Timed()))
    with pytest.raises(SystemExit) as ended:
        bench.main(["jax", "--shape", name, "--arm", "hand", "--length", str(shape.length), "--warmup", "1",
                    "--repeats", "2"])
    assert ended.value.code, "a failed arm's run exits nonzero"
    (row,) = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert row["fwd_ms"] == 1.5 and row["fwd_bwd_ms"] is None, row
    assert row["failed_stage"] == "fwd_bwd_ms" and row["error"], row
    assert forward
    for result in forward:
        np.testing.assert_array_equal(result, expected[0])
    (training,) = trained

    def matches(actual, target):
        assert actual.dtype == target.dtype and np.any(actual)
        np.testing.assert_array_equal(actual, target)

    jax.tree.map(matches, training, expected)
