"""The recurrences on the GPU (G14: no unit tests on GPUs): each native recurrence route's
cases the CPU does not interpret, run in one process (`gpu_flow`), each cell its own file's property:

- The portable backward as a GPU compiles it, and the rated scan's forward and gradient on Rime's linear
  rule, finite and on par under every regime (test_recurrence_stability).
- The selective scan's accurate forms natively, the least-normal states a fast backward rounds away kept
  exact (test_selective_template).
- Log-linear attention's bf16 fast levels compiled for the GPU against fla-core's own (log_linear_sites).
- Each recurrence layer trained on its port's kernels, natively (`PORT_KERNELS`): a gated delta net on the
  FLA GDN kernels and a Kimi delta attention layer on FLA KDA's chunk_kda, packed rows, forward and every
  gradient on par from float64 with the portable rule's; their training step the same bit for bit each
  run on the port; and the port on par with fla's own in fp32 and mixed dtypes (test_fla_gdn), fla run in
  the reference interpreter DEW_FLA_PYTHON names, which a GPU job provides to a file naming it.
- The decode launches as a server runs them (test_linear_attention): the step kernel leaving an idle row's
  state and output alone, bit for bit; the fused step's bits the same however its launches are timed; and
  a layer choosing the fused step decoding over two GPUs, its rows or its heads split, as on one device.
- The check-1 matrices of the recurrence's choices (tests/kernel_matrix.py): the chunked op on each kernel
  against its form's port (recurrence_matrix), the short conv against XLA's (short_conv_matrix), the
  selective scan against recorded mamba_ssm (selective_matrix), the channel walk (walk_matrix), and the
  decode tokens on each decode kernel against the portable step (delta_decode_matrix), every cell on its own
  GPU (`cells_on`), the one place they run.

Each recurrence's chunked op, short conv and decode on its default kernels at a model's widths are the model
flows' (tests/test_gpu_flows.py, row 5461's covering set).
"""

import functools

import gpu_flow
import jax
import jax.numpy as jnp
import kernel_matrix
import numpy as np
import pytest
import test_fla_gdn as fla_gdn
import test_recurrence_stability as stability
import test_selective_template as selective_template
from delta_rule_support import fused_step
from gpu_flow import Cell, covering, parted, run_cells
from jax.sharding import NamedSharding, PartitionSpec
from model_support import decode_through
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, with_gradients
from test_linear_attention import decode_operands, fused_case, fused_inputs

from dew._cache import donated_state
from dew.layout import coordinates
from dew.nn.inputs import AttentionMetadata, MixerCall
from dew.nn.kda import KimiDeltaAttention
from dew.nn.kernels import generation
from dew.nn.linear import GatedDeltaNet, decode_gated_delta_rule, recurrent_gated_delta_rule
from dew.training import MeshSpec

pytestmark = pytest.mark.gpu(reason="each recurrence route's native kernel at the cases no model flow "
                                    "reaches: Rime's launches and the ports")


RECURRENCE_PARTS = 3
"""The recurrence matrix's parts (`in_parts_on_its_gpus`), so each part's cells, their first lifts on an
emulated GPU among them, end within a part's bound."""

SHORT_CONV_PARTS = 2
"""The short conv matrix's parts (`in_parts`), as the recurrence matrix's (`RECURRENCE_PARTS`)."""

PORT_KERNELS = {
    "fla": ("fla_gdn: kkt_solve, recompute_w_u, chunk_fwd_h, chunk_fwd_o, chunk_bwd_dv_local, chunk_bwd_dhu, "
            "chunk_bwd_dqkwg, prepare_wy_repr_bwd"),
    "kda": ("fla_kda: intra_rows, intra_solve, recompute_w_u, chunk_fwd_o, bwd_dav, bwd_wy_dqkg, bwd_intra; "
            "fla_gdn: chunk_fwd_h, chunk_bwd_dhu"),
}
"""The port kernels each layer's training cell runs natively, by the layer's port (`trains_on_its_port`)."""

ROWS, TOKENS, WIDTH = 2, 256, 256
"""A layer cell's rows, their tokens (four 64-token chunks) and the layers' model width."""


def gated_delta_net():
    return GatedDeltaNet(emb_features=WIDTH, num_k_heads=2, num_v_heads=4, head_k_dim=128, head_v_dim=128,
                         dtype=jnp.bfloat16)


def kimi_delta_attention():
    return KimiDeltaAttention(emb_features=WIDTH, num_heads=2, head_dim=128, dtype=jnp.bfloat16)


def named(fn, **kernels: str):
    """`fn` with the recurrence's selectors named to `kernels` (`generation.chosen`)."""
    def run(*args):
        with generation.chosen(**kernels):
            return fn(*args)
    return run


def _port_draw(layer):
    """Draw `(params, x, cotangent)` for `trains_on_its_port` with a jitted `layer.init`: eager init ran the
    whole XLA recurrence forward pass every seed and left ~291 MiB/seed of cyclic-ref buffers in Python GC,
    exhausting the 6.98 GiB A100 lane before KDA ran (row 14212); jitting DCEs the unused forward pass."""
    init = jax.jit(named(layer.init, gated_delta_rule="xla"))

    def draw(seed):
        x = jax.random.normal(jax.random.key(seed), (ROWS, TOKENS, WIDTH)).astype(jnp.bfloat16)
        params = init(jax.random.key(1000 + seed), x)
        cotangent = jax.random.normal(jax.random.key(2000 + seed), x.shape).astype(jnp.bfloat16)
        return params, x, cotangent

    return draw


def trains_on_its_port(make):
    """A layer over two rows of two packed documents each, its forward and the gradients of its input and
    every parameter under a drawn cotangent on its port (`PORT_KERNELS`, named), on par from float64 with
    the portable rule's (check 1, the layer in float64 the truth)."""
    layer = make()

    def packed():
        # Formed in the programs that read it: formed before the site, a GPU tier's prepare ran it on its
        # compile-only device, which runs no program, and left the site unprepared (rows 8057, 11633).
        return MixerCall(AttentionMetadata(coordinates=coordinates(
            segments=jnp.asarray([[1] * 150 + [2] * 106, [1] * 90 + [2] * 166]), max_segments=2)))

    def apply(params, x):
        return layer.apply(params, x, packed())

    def truth(params, x, cotangent):
        wide = layer.clone(dtype=jnp.float64)
        return with_gradients(lambda params, x: wide.apply(params, x, packed()))(params, x, cotangent)

    assert_as_exact(named(with_gradients(apply), gated_delta_rule="fla"),
                    named(with_gradients(apply), gated_delta_rule="xla"), _port_draw(layer),
                    f"{type(layer).__name__} trained on its port", seeds=FEWEST_SEEDS, truth_fn=truth)


def repeats_bit_for_bit(make, kernel: str):
    """A layer's training step on `kernel`, the same program on the same inputs, run twice, compiled afresh
    the second time: every gradient the same bit for bit (the kernels sum in a fixed order)."""
    layer = make()
    x = jax.random.normal(jax.random.key(5), (ROWS, TOKENS, WIDTH)).astype(jnp.bfloat16)
    params = jax.jit(named(layer.init, gated_delta_rule="xla"))(jax.random.key(6), x)
    step = jax.jit(named(jax.grad(lambda params, x: jnp.sum(layer.apply(params, x).astype(jnp.float32) ** 2),
                                  argnums=(0, 1)), gated_delta_rule=kernel))
    gpu_flow.repeats_bit_for_bit(step, params, x)


IDLE_ROWS = np.asarray([True, False, True, True, False, False, True, False])
"""The decode step's drawing rows beside idle ones (`the_decode_kernel_leaves_an_idle_row_alone`)."""


def _drawing_rows(step):
    """`step`'s output and state at the drawing rows (`IDLE_ROWS`) alone."""
    def rows(*operands):
        out, final = step(*operands)
        return out[IDLE_ROWS], final[IDLE_ROWS]
    return rows


def _idle_draw(seed: int) -> tuple:
    """A decode token's operands at Qwen3.5-0.8B's 16 heads 128 wide (`decode_operands`) and the rows that
    draw (`IDLE_ROWS`), the mask an operand: the masked program reads it at run time."""
    drawn = decode_operands(np.random.default_rng(1 + seed), IDLE_ROWS.size, 16, 128)
    return (*drawn, jnp.asarray(IDLE_ROWS))


def the_decode_kernel_leaves_an_idle_row_alone():
    """A serving step holds every slot, drawing or not: a row the step kernel (`decode_gated_delta_rule`)
    marks idle, at Qwen3.5-0.8B's 16 heads 128 wide, keeps its state bit for bit, unread and unwritten, and
    outputs zeros."""
    *operands, active = _idle_draw(0)
    got, got_state = jax.jit(decode_gated_delta_rule)(*operands, active)
    np.testing.assert_array_equal(np.asarray(got)[~IDLE_ROWS], 0)
    np.testing.assert_array_equal(np.asarray(got_state)[~IDLE_ROWS], np.asarray(operands[-1])[~IDLE_ROWS])


def the_donated_decode_kernel_steps_in_place_as_apart():
    """The step kernel (`decode_gated_delta_rule`) in a program that donates its state (`donated_state`: its
    launch reads and writes the state in place), at Qwen3.5-0.8B's 16 heads 128 wide with idle rows beside
    drawing ones, gives the output and state bits of the same step whose next state is an output of its own:
    an idle row's state untouched, a drawing row's stepped alike (row 14174)."""
    *operands, active = _idle_draw(0)
    apart = jax.tree.map(np.asarray, jax.jit(decode_gated_delta_rule)(*operands, active))
    with donated_state():
        stepped = jax.jit(decode_gated_delta_rule, donate_argnums=(5,))
        in_place = jax.tree.map(np.asarray, stepped(*operands[:5], jnp.array(operands[5]), active))
    for got, want in zip(in_place, apart, strict=True):
        np.testing.assert_array_equal(got, want)


def the_decode_kernels_drawing_rows_step_beside_idle_ones_as_with_none():
    """The step kernel's (`decode_gated_delta_rule`) drawing rows beside idle ones, at Qwen3.5-0.8B's 16
    heads 128 wide, on par (check 1) with the same step's every row active, the recurrence in float64 the
    truth: a runtime mask's program and the unmasked one's, whose arithmetic need not round alike, so no
    bits are compared (row 13548)."""
    masked = jax.jit(decode_gated_delta_rule)
    assert_as_exact(_drawing_rows(masked), _drawing_rows(lambda *given: masked(*given[:-1])), _idle_draw,
                    "the decode step's drawing rows beside idle ones", seeds=FEWEST_SEEDS,
                    truth_fn=_drawing_rows(lambda *given: recurrent_gated_delta_rule(*given[:-1])))


def the_fused_decode_step_gives_the_same_bits_however_its_launches_are_timed():
    """The fused decode step (`fused_step`) at Qwen3.5-0.8B's widths, a bf16 state, run 20 times, each run
    beside a large matmul that holds most of the GPU or alone, gives the same output, history and state bits
    every run: no value head reads a history or state another program is writing, whatever order they run
    in."""
    layer, variables, cache, token = fused_case(16, 128, 4, jnp.bfloat16, jnp.bfloat16)
    operands = fused_inputs(layer, variables, cache, token)
    load = jnp.ones((8192, 8192), jnp.bfloat16)
    busy = jax.jit(lambda a: a @ a)
    run = jax.jit(functools.partial(fused_step, layer._fused_hooks(layer.dtype), dtype=jnp.bfloat16))
    first = jax.tree.map(np.asarray, run(*operands))
    for repeat in range(20):
        if repeat % 2:
            busy(load)
        for mine, theirs in zip(jax.tree.leaves(run(*operands)), jax.tree.leaves(first), strict=True):
            np.testing.assert_array_equal(np.asarray(mine), theirs, err_msg=f"run {repeat}")


def a_layer_choosing_the_fused_step_decodes_on_a_mesh_as_on_one_device(axis: str):
    """A gated delta net choosing the fused step (`generation.chosen`) over two GPUs, its rows (`axis`
    'data') or its heads ('tensor') split two ways (`_fused_token`: each shard's channels its heads'
    queries, keys and values): 9 decode tokens after a 3-token prefill on par (check 1) with the same
    layer's on one device, from the float64 parallel forward, over drawn hidden states and weights."""
    module = GatedDeltaNet(emb_features=64, num_k_heads=2, num_v_heads=4, head_k_dim=32, head_v_dim=32,
                           dtype=jnp.float32)
    # The data axis takes the devices the others leave.
    mesh = MeshSpec(**({} if axis == "data" else {axis: 2})).build(jax.devices()[:2])

    init = jax.jit(module.init)

    def draw(seed):
        hidden = jax.random.normal(jax.random.key(13 + 2 * seed), (2, 12, 64), jnp.float32)
        return init(jax.random.key(14 + 2 * seed), hidden[:, :1]), hidden
    def decoded(variables, hidden):
        return decode_through(module, variables, hidden, prefill=3)[0]

    split_run = jax.jit(named(decoded, delta_decode="fused"))

    @as_given
    def split(variables, hidden):
        with jax.set_mesh(mesh):
            return split_run(variables, jax.device_put(hidden, NamedSharding(mesh, PartitionSpec())))

    assert_as_exact(split, named(decoded, delta_decode="fused"), draw,
                    f"a layer choosing the fused step, decoding split over {axis}", seeds=FEWEST_SEEDS,
                    truth_fn=module.clone(dtype=jnp.float64).apply)


STRESS = "a stress regime a model's draws do not reach"
"""Why a cell keeps its regime on the GPU: the rated scan's stress inputs, where the GPU's own rounding (TF32,
`ex2.approx`) meets a regime a flow's ordinary draws never show, every one of them."""

USERS_PRODUCTS = "the portable math's state products at a user's process's precision"
"""Why the portable backward's cells stay on the GPU, every one: in a user's process its state products take
the run's precision (`recurrence_algebra.state_precision`), TF32 under the fast forms, held there to fla's
port, the delta rule's reference class, and IEEE float32 under the accurate forms, held to the recurrence's
exact sums; neither the interpreter, exact, nor the suite's process, at 'highest', shows the first."""

RACES = "a race or an asynchronous order the interpreter's one schedule cannot show"
"""Why a repeat-bitwise cell stays on the GPU: the interpreter runs one schedule
(a build's register reuse differed run to run on a GH200 while every CPU check passed)."""

PACKED_PORT = "the FLA port's packed training, which no flow packs"
"""Why a port's packed training stays on the GPU: no model flow packs documents."""


def portable_cells() -> list[Cell]:
    """The portable backward as a GPU compiles it in a user's process (`USERS`): its products at the
    precision a user's run gives them (`USERS_PRODUCTS`), under the fast forms as exact as fla's port's,
    under the accurate forms as exact as the recurrence's."""
    held = {"as exact as fla's port": stability.the_portable_gradient_is_as_exact_as_flas_port,
            "under the accurate forms as exact as the recurrence's":
                stability.the_accurate_portable_gradient_is_as_exact_as_the_recurrences}
    return [Cell(f"the portable backward as a GPU compiles it is {claim}: {name} {regime}",
                 functools.partial(check, name, regime), fault=USERS_PRODUCTS)
            for claim, check in held.items() for name, regime in stability.ACCELERATED]


def rime_ssd_cells() -> list[Cell]:
    """The rated scan's forward and gradient on Rime's linear rule under every regime, held to mamba_ssm."""
    return [
        *(Cell(f"the Rime SSD scan stays finite and exact where chunked forms break: {regime}",
               functools.partial(stability.the_rime_ssd_scan_stays_finite_and_exact_where_chunked_forms_break,
                                 regime), fault=STRESS)
          for regime in stability.REGIMES),
        *(Cell(f"the Rime SSD scan's gradient is as exact as the recurrence's: {regime}",
               functools.partial(stability.the_rime_ssd_scans_gradient_is_as_exact_as_the_recurrences,
                                 regime),
               fault=STRESS)
          for regime in stability.REGIMES),
    ]


def selective_cells() -> list[Cell]:
    """The selective scan's accurate forms natively on an H100 and an A100: the least-normal states a fast
    backward rounds away, kept exact through the public route, on the kernel the selector takes there."""
    return [Cell(f"the selective scan's accurate forms hold the fast backward's least-normal states natively "
                 f"on an {target}",
                 selective_template.the_accurate_forms_hold_the_fast_backwards_least_normal_states,
                 target, at_run=BITWISE)
            for target in ("sm90", "sm80")]


BITWISE = ("a bitwise check of its programs' runs on its GPU, no check-1 site: a GPU tier's prepare ran "
           "them on its compile-only device, which runs no program (rows 8057, 11633)")
"""Why a cell compiles at its run (`Cell.at_run`): its property its programs' bits on its GPU."""


def _port_layer_cells(make, port: str, label: str, repeat_kernels: tuple[str, ...]) -> list[Cell]:
    """One recurrence layer trained on its port's kernels and repeating bit for bit on `repeat_kernels`."""
    return [
        Cell(f"{label} trains on its port on par with the portable rule ({PORT_KERNELS[port]})",
             functools.partial(trains_on_its_port, make), fault=PACKED_PORT),
        *(Cell(f"a {make.__name__} training step on {kernel} repeats bit for bit",
               functools.partial(repeats_bit_for_bit, make, kernel), fault=RACES, at_run=BITWISE)
          for kernel in repeat_kernels),
    ]


def gdn_port_cells() -> list[Cell]:
    """GatedDeltaNet trained on its port and repeating bit for bit on fla."""
    return _port_layer_cells(gated_delta_net, "fla", "a gated delta net", ("fla",))


def kda_port_cells() -> list[Cell]:
    """KimiDeltaAttention trained on its port and repeating bit for bit on fla."""
    return _port_layer_cells(kimi_delta_attention, "kda", "a Kimi delta attention layer", ("fla",))


def fla_port_cells() -> list[Cell]:
    """The GDN and KDA ports held directly against fla's own implementation across dtypes."""
    return [Cell(f"the port is as exact as fla's own: {'kda' if per_key else 'gdn'} {dtypes}",
                 functools.partial(fla_gdn.the_port_is_as_exact_as_fla, per_key, dtypes),
                 native={"kernel": "kda" if per_key else "gdn", "dtypes": dtypes})
            for per_key in (False, True) for dtypes in fla_gdn.FLA_DTYPES]


def decode_cells() -> list[Cell]:
    """The decode launches as a server runs them."""
    return [
        # Each its rows' check, so the covering keeps both (`gpu_flow.covering`: a cell no native value
        # distinguishes is dropped).
        Cell("the decode kernel leaves an idle row alone", the_decode_kernel_leaves_an_idle_row_alone,
             native={"launch": "decode step", "rows": "idle"}, at_run=BITWISE),
        Cell("the donated decode kernel steps in place as apart",
             the_donated_decode_kernel_steps_in_place_as_apart,
             native={"launch": "decode step", "rows": "donated"}, at_run=BITWISE),
        Cell("the decode kernel's drawing rows step beside idle ones as with none",
             the_decode_kernels_drawing_rows_step_beside_idle_ones_as_with_none,
             native={"launch": "decode step", "rows": "drawing"}),
        Cell("the fused decode step gives the same bits however its launches are timed",
             the_fused_decode_step_gives_the_same_bits_however_its_launches_are_timed, fault=RACES,
             at_run=BITWISE),
    ]


def log_linear_cells() -> list[Cell]:
    """Log-linear attention's bf16 fast levels, the default route of a bf16 call that packs no document (fla's
    chunked arithmetic in XLA, `log_linear._fla_levels`), compiled for the GPU and held to fla-core's own
    `chunk_log_linear_attn` run on it (`log_linear_sites.fla_block`), the bar its CPU site holds recorded."""
    from log_linear_sites import the_fast_levels_are_as_exact_as_fla

    return [Cell("log-linear attention's bf16 fast levels are as exact as fla",
                 functools.partial(the_fast_levels_are_as_exact_as_fla, "fast levels/one sequence",
                                   live=True),
                 native={"route": "log-linear fast levels"})]


FAMILIES = {"log-linear fast levels": log_linear_cells, "portable": portable_cells,
            "Rime SSD scan": rime_ssd_cells, "selective scan": selective_cells,
            "port training: gdn": gdn_port_cells, "port training: kda": kda_port_cells,
            "port against fla": fla_port_cells, "decode": decode_cells}
"""The recurrence cells by family, each family a test of its own: the planner times and packs each, and one
family's failure hides no other's (a single flow of every family ran past a GPU job's time limit). Port
training (GDN, KDA, fla-port) and decode run as separate families so `conftest.release()` frees compiled
executables and device memory between layers (row 14212)."""

USERS = {"portable"}
"""The families whose claim is what a user's process computes, run in a process computing as a user's does
(`users_process`, tests/conftest.py) and not in the suite's, whose JAX_DEFAULT_MATMUL_PRECISION=highest
(tests/lane_environment.py) gives every product that states no precision IEEE float32: the portable math's
state products, stating none, ran there exact and in a user's A100 process as TF32, far past the fp32
recurrence's distance from float64, which no cell saw."""


PINNED = {"selective scan": ("sm80", "sm90")}
"""The families with cells pinned to a generation, and to which, beside those of any GPU."""


@pytest.mark.parametrize("family", [
    pytest.param(family, marks=[*([pytest.mark.users_process] if family in USERS else []), *(
        [pytest.mark.generations(*PINNED[family], beside=True)] if family in PINNED else [])])
    for family in FAMILIES])
def test_the_recurrences_run_on_this_gpu(family):
    """A family's recurrence cells on this GPU (`gpu_flow.run_cells`) a GPU runs (`gpu_flow.covering`: each
    kept for a GPU-only fault by name, the fewest others covering its native axes, every other the CPU's,
    interpreted and through the compile gate), each one's failure kept and all raised together. Every
    compiled program and held trace released after each family (`conftest.release`: JAX's, the float64
    terms walk's and Dew's own programs'): a prepare runs a group's families in one process, which kept
    every one's (row 12881)."""
    import conftest

    try:
        run_cells(covering(FAMILIES[family]()))
    finally:
        conftest.release()


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("axis", ["data", "tensor"])
def test_a_layer_choosing_the_fused_step_decodes_on_two_gpus_as_on_one(axis):
    a_layer_choosing_the_fused_step_decodes_on_a_mesh_as_on_one_device(axis)


@kernel_matrix.in_parts_on_its_gpus("recurrence", RECURRENCE_PARTS)
def test_the_recurrence_matrix_holds_on_this_gpu(part):
    """The recurrence's check-1 matrix (`recurrence_matrix`): the chunked op's training step, its kernel
    named, on par with its form's port's, or the portable math's where no port takes it, every cell on
    its own GPU, a part of them each (`RECURRENCE_PARTS`)."""
    run_cells(parted(kernel_matrix.cells_on("recurrence", "gpu"), part, RECURRENCE_PARTS))


@kernel_matrix.in_parts_on_its_gpus("short_conv", SHORT_CONV_PARTS)
def test_the_short_conv_matrix_holds_on_this_gpu(part):
    """The short conv's check-1 matrix (`short_conv_matrix`): a delta net's conv at its training shapes on the
    kernels, on par with XLA's conv, every cell on its own GPU, a part of them each (`SHORT_CONV_PARTS`)."""
    run_cells(parted(kernel_matrix.cells_on("short_conv", "gpu"), part, SHORT_CONV_PARTS))


@kernel_matrix.on_its_gpus("selective_scan")
def test_the_selective_scan_matrix_holds_on_this_gpu():
    """The selective scan's check-1 matrix (`selective_matrix`): the scan as exact as recorded
    mamba_ssm, every cell on its own GPU."""
    run_cells(kernel_matrix.cells_on("selective_scan", "gpu"))


WALK_PARTS = 4
"""Separate the four Hopper cells of each matrix. Each walk compiles a token-by-token reverse
and each decode layer builds its own prefill and cache."""


@kernel_matrix.in_parts_on_its_gpus("channel_walk", WALK_PARTS)
def test_the_channel_walk_matrix_holds_on_this_gpu(part):
    """The channel walk's training step, each cell on its own GPU."""
    run_cells(parted(kernel_matrix.cells_on("channel_walk", "gpu"), part, WALK_PARTS))


@kernel_matrix.in_parts_on_its_gpus("delta_decode", WALK_PARTS)
def test_the_delta_decode_matrix_holds_on_this_gpu(part):
    """Decode tokens on each recurrent kernel on par with the portable step."""
    run_cells(parted(kernel_matrix.cells_on("delta_decode", "gpu"), part, WALK_PARTS))
