"""The recurrences on the GPU (G14: no unit tests on GPUs): each native recurrence route's
cases the CPU does not interpret, run in one process (`gpu_flow`), each cell its own file's property:

- The template finite and on par where chunked forms break, every form, regime and product
  (test_recurrence_template_stability).
- The portable backward as a GPU compiles it, and the SSD port's forward and gradient, finite and on par
  under every regime (test_recurrence_stability).
- An A100's Nemotron-H 30B SSD training on the template, natively as exact as interpreted at its production
  widths, forward and every gradient: its cutover's check (testing.md, GPU landing; test_mamba_ssd).
- A Mamba layer under the template's selective scan, packed and from a held state, as exact as under the
  portable scan, on an H100; the template against mamba_ssm run live, one sequence, packed documents and its
  backward's hardest regimes, and over a forked call against the portable scan, on an H100 and an A100
  (test_selective_template).
- A two-role walk's training on an H100, its two consumers a launch no flow's widths reach
  (test_recurrence_mosaic_gradient).
- The template over a forked call, its walks taking each document's memory from the call's table and storing
  the finals later documents take (test_recurrence_chunk), and, in a user's process, its fp32 forward at the
  default precision on each GPU's instruction family, its training on an H100's (test_recurrence_mosaic, its
  gradient's).
- Each recurrence layer trained on its port's kernels, natively (`PORT_KERNELS`): a gated delta net on the
  FLA GDN kernels and a Kimi delta attention layer on FLA KDA's chunk_kda, packed rows, forward and every
  gradient on par from float64 with the portable rule's; their training step the same bit for bit each
  run, on the port and on the template; and the port on par with fla's own in fp32 and mixed dtypes
  (test_fla_gdn), fla run in the reference interpreter DEW_FLA_PYTHON names, which a GPU job provides to a
  file naming it.
- The decode launches as a server runs them (test_linear_attention): the step kernel leaving an idle row's
  state and output alone, bit for bit; the fused step's bits the same however its launches are timed; and
  a layer choosing the fused step decoding over two GPUs, its rows or its heads split, as on one device.

- The gated delta net's solve on mma.sync (an A100's, an RTX PRO 6000's), its merges issued of their
  supports' instructions alone: a merge bit for bit the whole product (test_supported_products), and the
  template's training step at Qwen3.5-27B's widths on par with fla's (recurrence_matrix).

- The check-1 matrices of the recurrence's choices (tests/kernel_matrix.py): the chunked op on each kernel
  against its form's port (recurrence_matrix), the short conv against XLA's (short_conv_matrix), the
  selective scan against recorded mamba_ssm (selective_matrix), and the decode tokens on each decode kernel
  against the portable step (delta_decode_matrix), each at the cases a red found on a GPU
  (`kernel_matrix.seeded_cells`); their other pairs are the CPU's, interpreted.

The Mosaic mainloop's forward and gradient, and each recurrence's chunked op, short conv and decode on its
default kernels at a model's widths, are the model flows' (tests/test_gpu_flows.py, row 5461's covering
set); their shapes and hooks past these are the CPU's, interpreted and through the compile gate.
"""

import functools

import generation_support
import gpu_flow
import jax
import jax.numpy as jnp
import kernel_matrix
import numpy as np
import pytest
import recurrence_matrix
import test_fla_gdn as fla_gdn
import test_lightning_template as lightning
import test_mamba_ssd as mamba_ssd
import test_recurrence_chunk as chunked
import test_recurrence_mosaic as forward
import test_recurrence_mosaic_gradient as gradient
import test_recurrence_stability as stability
import test_recurrence_template_stability as template_stability
import test_selective_template as selective_template
import test_supported_products as supported_products
from delta_rule_support import fused_step
from gpu_flow import Cell, covering, run_cells, when
from jax.sharding import NamedSharding, PartitionSpec
from model_support import decode_through
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, with_gradients
from test_linear_attention import decode_operands, fused_case, fused_inputs

from dew.layout import coordinates
from dew.nn.inputs import AttentionMetadata, MixerCall
from dew.nn.kda import KimiDeltaAttention
from dew.nn.kernels import generation
from dew.nn.kernels.templates.recurrence.step import donated_state
from dew.nn.linear import GatedDeltaNet, decode_gated_delta_rule, recurrent_gated_delta_rule
from dew.training import MeshSpec

pytestmark = pytest.mark.gpu(reason="each recurrence route's native kernel no model flow reaches: the ports, "
                                    "the template at its edges")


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
    the second time: every gradient the same bit for bit (the kernels sum in a fixed order). The gated delta
    net's on an A100, once refused (row 6860), the template takes (rows 15367, 15368)."""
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
"""Why a cell keeps its regime on the GPU: the template's and the SSD port's stress inputs,
where the GPU's own rounding (TF32, `ex2.approx`) meets a regime a flow's ordinary draws never show, every
one of them. Natively the template's 120 fill a tier part; interpreted, their gradients' declared draws
would cost the suite many CPU-hours a run, and a long sequence's and
a fading memory's are past a task, so the CPU interprets each form's forward in its ordinary regimes alone
(test_recurrence_template_stability's sharded twins)."""

USERS_PRODUCTS = "the portable math's state products at a user's process's precision"
"""Why the portable backward's cells stay on the GPU, every one: in a user's A100 process its state products,
stating no precision, ran in TF32, far past the fp32 recurrence's distance from float64, which the
interpreter, exact, and the suite's process, at 'highest', never show."""

RACES = "a race or an asynchronous order the interpreter's one schedule cannot show"
"""Why a repeat-bitwise cell stays on the GPU: the interpreter runs one schedule
(a build's register reuse differed run to run on a GH200 while every CPU check passed)."""

PACKED_PORT = "the FLA port's packed training, which no flow packs"
"""Why a port's packed training stays on the GPU: no model flow packs documents."""

FORKED = "a forked call's walk over its table, which no flow forks"
"""Why a forked call stays on the GPU: its walks take each document's memory up from the call's table and
store the finals later documents take, across launches whose order the interpreter's one schedule fixes,
and no model flow forks a call."""

NATIVE_ROUNDING = "an fp32 call's products and exponentials at the GPU's own rounding"
"""Why an fp32 call at the default precision stays on the GPU: its products round as each instruction family
rounds an fp32 operand (mma.sync's TF32 'rna', a warpgroup MMA's TF32 read; the run's fast forms,
TF32 by default) and its exponentials are ex2.approx's, which the interpreter computes exactly: a cell each
GPU kind runs, its family's own."""


def template_stability_cells(site: str, product: str) -> list[Cell]:
    """The template finite and on par where chunked forms break, one form's (`site`) every regime, its
    forward or its gradient (`product`)."""
    finite = template_stability.the_template_stays_finite_and_on_par_where_chunked_forms_break
    return [Cell(f"the template stays finite and on par where chunked forms break: {name} {regime} {product}"
                 f"{'' if forms is None else f' ({forms} forms)'}",
                 functools.partial(finite, name, regime, product, forms), fault=STRESS)
            for name, regime, taken, forms in template_stability.CASES if (name, taken) == (site, product)]


def kimi_floor_cells() -> list[Cell]:
    """KDA's 512-seed `FLOOR_GATES` gradient check on the template."""
    return [Cell("Kimi delta attention under tiny gates at the floor is as exact as fla",
                 template_stability.kimis_unit_keys_under_tiny_gates_at_the_floor_are_as_exact_as_fla,
                 fault=STRESS)]


def portable_cells() -> list[Cell]:
    """The portable backward as a GPU compiles it in a user's process (`USERS`): its products at the
    precision a user's run gives them, JAX's default unless they state one."""
    exact = stability.test_the_chunked_ops_gradient_is_as_exact_as_the_recurrences
    label = "the portable backward as a GPU compiles it is as exact as the recurrence's"
    return [Cell(f"{label}: {name} {regime}", functools.partial(exact, name, regime), fault=USERS_PRODUCTS)
            for name, regime in stability.ACCELERATED]


def ssd_port_cells() -> list[Cell]:
    """The SSD port's forward and gradient under every regime, and the SSD on the template against
    mamba_ssm."""
    return [
        *(Cell(f"the SSD port stays finite and exact where chunked forms break: {regime}",
               functools.partial(stability.the_ssd_port_stays_finite_and_exact_where_chunked_forms_break,
                                 regime), fault=STRESS)
          for regime in stability.REGIMES),
        Cell("the SSD on the template under the fast forms is as exact as mamba_ssm",
             mamba_ssd.the_template_is_as_exact_as_mamba_ssm, native={"launch": "ssd template"}),
        Cell("the SSD's training on the template at Nemotron-H 30B's widths is as exact natively as "
             "interpreted on an A100",
             mamba_ssd.the_template_at_nemotron_h_30bs_widths_is_as_exact_natively_as_interpreted_on_an_a100,
             "sm80", mosaic=True, native={"launch": "ssd template"},
             fault="an A100's Nemotron-H 30B SSD training cut over to the template ("
                   "row 13995)"),
        *(Cell(f"the SSD port's gradient is as exact as the recurrence's: {regime}",
               functools.partial(stability.the_ssd_ports_gradient_is_as_exact_as_the_recurrences, regime),
               fault=STRESS)
          for regime in stability.REGIMES),
    ]


def selective_cells() -> list[Cell]:
    """A Mamba layer under the template's selective scan."""
    return [
        *(Cell(f"a Mamba layer is as exact under the template: packed {packed}"
               f"{f', a held state {held}' if held else ''}",
               functools.partial(selective_template.the_layer_is_as_exact_under_the_template, packed, held),
               "sm90", native={"documents": "packed" if packed else "one", "state": str(held)})
          for packed, held in ((False, None), (True, None), (False, "through the template"))),
        # A decode cache's steps, each call its own chunk and its training step's backward the derivation's
        # (the channel walk's where it prices below the blocked one, `selective.walked_backward`).
        Cell("a Mamba layer is as exact under the template: packed False, a held state through the template, "
             "decode steps",
             functools.partial(selective_template.the_layer_is_as_exact_under_the_template, packed=False,
                               held="through the template", length=selective_template.DECODE_STEPS),
             "sm90", native={"documents": "one", "state": "through the template", "tokens": "decode steps"}),
        # A forked call: its documents' states taken from and stored to its table across a program's chunks,
        # each read back by threads other than its writers' (`Family.kept`, `mosaic.synced`), held to the
        # portable scan, as no upstream forks a call; its decays libdevice's expf
        # (`selective.Scan.approx_math`: the hardware's ex2.approx put its gradients past the portable
        # scan's distance on both). Kept by name on an H100 and an A100, as no
        # covering's axis holds a fork.
        *(Cell(f"the selective template is as exact over a forked call on an {target}: {layout}",
               functools.partial(selective_template.the_template_is_as_exact_over_a_forked_call, layout),
               target, mosaic=True, fault=FORKED)
          for target in ("sm90", "sm80") for layout in selective_template.FORKED),
        # An unforked call natively, its decays mamba_ssm's own ex2.approx, held to mamba_ssm run live
        # (`selective_template.held_to`, a packed row's documents each a call from a zero state): one
        # sequence, packed documents and the backward's hardest regimes in fp32, on an H100 and an A100
        # (row 14282).
        *(Cell(f"the selective template is as exact as mamba_ssm on an {target}: "
               f"{'packed documents' if packed else 'one sequence'}",
               functools.partial(selective_template.the_template_is_as_exact_as_its_reference, "interpreted",
                                 packed),
               target, mosaic=True, fault=NATIVE_ROUNDING)
          for target in ("sm90", "sm80") for packed in (False, True)),
        *(Cell(f"the selective template holds its hardest regime as mamba_ssm does on an {target}: {regime}",
               functools.partial(selective_template.the_template_holds_its_hardest_regime, regime),
               target, mosaic=True, fault=NATIVE_ROUNDING)
          for target in ("sm90", "sm80") for regime in selective_template.REGIMES),
        *(Cell(f"the selective template's split scan walks a ragged length's last token natively on an "
               f"{target}",
               selective_template.the_split_scan_walks_a_ragged_lengths_last_token,
               target, mosaic=True, at_run=BITWISE)
          for target in ("sm90", "sm80")),
        *(Cell(f"the selective scan's accurate forms hold the fast backward's least-normal states natively "
               f"on an {target}",
               selective_template.the_accurate_forms_hold_the_fast_backwards_least_normal_states,
               target, at_run=BITWISE)
          for target in ("sm90", "sm80")),
    ]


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
    """GatedDeltaNet trained on its port and repeating bit for bit on fla and mosaic_gpu."""
    return _port_layer_cells(gated_delta_net, "fla", "a gated delta net", ("fla", "mosaic_gpu"))


def kda_port_cells() -> list[Cell]:
    """KimiDeltaAttention trained on its port and repeating bit for bit on fla."""
    return _port_layer_cells(kimi_delta_attention, "kda", "a Kimi delta attention layer", ("fla",))


def fla_port_cells() -> list[Cell]:
    """The GDN and KDA ports held directly against fla's own implementation across dtypes."""
    return [Cell(f"the port is as exact as fla's own: {'kda' if per_key else 'gdn'} {dtypes}",
                 functools.partial(fla_gdn.the_port_is_as_exact_as_fla, per_key, dtypes),
                 native={"kernel": "kda" if per_key else "gdn", "dtypes": dtypes})
            for per_key in (False, True) for dtypes in fla_gdn.FLA_DTYPES]


TURNED_TAKEN = ("sm90", "sm100")
"""The generations whose template takes a turned state's forked training (an sm80's refuses it at its
backward's eligibility, `template.Mosaic.trains`, under either precision; an sm90's and an sm100's take
it)."""


def forked_cells(hooks) -> list[Cell]:
    """One forked form per prepare: each compiles its batched walk and its per-document reference."""
    check = functools.partial(chunked.the_templates_forked_documents_are_as_exact_as_each_alone, hooks)
    return [Cell(f"the template's forked documents are as exact as each alone: {hooks}", check, target,
                 fault=FORKED) for target in (TURNED_TAKEN if hooks.turns else (None,))]


FORKED_FAMILIES = {f'forked template: {name}': functools.partial(forked_cells, hooks)
                   for name, hooks in chunked.FORKED_TEMPLATE_FORMS}


def fp32_template_cells() -> list[Cell]:
    """The template's fp32 forward and training step at the default precision (the fast forms, `formed`'s) on
    each GPU's instruction family, in a user's process (`USERS`), where the default precision is JAX's own:
    its products round as each family rounds an fp32 operand (mma.sync's TF32 'rna', a warpgroup MMA's TF32
    read; TF32 by default) and its exponentials are ex2.approx's, which the interpreter computes
    exactly."""
    return [
        # The fp32 forward each instruction family takes at a GPU's widths (an sm80's, an sm90's, an sm100's),
        # its training an sm90's alone.
        Cell("the template's fp32 forward at the default precision is as exact as fla's: one sequence",
             functools.partial(forward.the_mosaic_forward_is_as_exact_as_its_reference, "one sequence",
                               jnp.float32), fault=NATIVE_ROUNDING),
        Cell("the template's fp32 training step at the default precision is as exact as fla's: one sequence",
             functools.partial(gradient.the_mosaic_gradient_is_as_exact_as_its_reference, "one sequence",
                               jnp.float32, "kept"), "sm90", fault=NATIVE_ROUNDING),
    ]


def walk_cells() -> list[Cell]:
    """A two-role walk's training on an H100 (`Tiles.walkers`): its two consumers' synchronization and stores,
    which the derivation gives a call whose walks fill more than a wave, a launch no flow's widths reach."""
    walk = gradient.test_a_walk_of_two_roles_is_as_exact_as_its_reference
    return [Cell(f"a walk of two roles is as exact as its reference: {name}",
                 functools.partial(walk, *values), "sm90", fault="two consumer roles' synchronization")
            for name, values in forward.native(gradient.WALK_GRID, gradient.INTERPRETED_WALKS)]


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
        *(Cell(f"a layer choosing the fused step decodes on a mesh as on one device: {axis}",
               when(jax.device_count() >= 2, "needs two GPUs", functools.partial(
                   a_layer_choosing_the_fused_step_decodes_on_a_mesh_as_on_one_device, axis)),
               fault="two GPUs")
          for axis in ("data", "tensor")),
    ]


SKIPPED_PRODUCTS = "mma.sync's instructions a product's support skips, which an interpreter issues whole"
"""Why the gated delta net's solve on mma.sync stays on the GPU: its merges issue the instructions their
supports' terms fall in alone natively (`operands.Issuer.supports`); interpreted, every product is whole."""

MMA_SYNC = ("sm80", "sm120")
"""The generations whose solve issues its merges of their supports (mma.sync's): an A100's, an RTX PRO
6000's."""


def mma_sync_solve_cells() -> list[Cell]:
    """The gated delta net's solve on each mma.sync GPU: a merge of its support bit for bit the whole
    product, and the template's training step at a model's widths on par with fla's (check 1)."""
    on_par = recurrence_matrix.a_gated_delta_nets_training_step_at_a_models_widths_is_on_par
    return [each for name in MMA_SYNC for each in (
        Cell(f"a product of its support is the whole product bit for bit on an {name}",
             supported_products.a_product_of_its_support_is_the_whole_product_bit_for_bit, name, mosaic=True,
             fault=SKIPPED_PRODUCTS, at_run=BITWISE),
        Cell(f"a gated delta net's training step on the template at Qwen3.5-27B's widths is on par with fla's"
             f" on an {name}", functools.partial(on_par, name), name, mosaic=True, fault=SKIPPED_PRODUCTS))]


def lightning_cells() -> list[Cell]:
    """Lightning attention's fast forms on the template held to fla's own `chunk_simple_gla`
    (`simple_gla_support.fla_simple_gla`), the bar its CPU cell states in JAX."""
    from simple_gla_support import fla_simple_gla

    return [Cell("lightning attention's fast forms on the template are as exact as fla",
                 functools.partial(lightning.lightning_fast_forms_are_as_exact_as, as_given(fla_simple_gla)),
                 native={"launch": "lightning template"})]


def log_linear_cells() -> list[Cell]:
    """Log-linear attention's bf16 fast levels, the default route of a bf16 call that packs no document (fla's
    chunked arithmetic in XLA, `log_linear._fla_levels`), compiled for the GPU and held to fla-core's own
    `chunk_log_linear_attn` run on it (`log_linear_sites.fla_block`), the bar its CPU site holds recorded."""
    from log_linear_sites import the_fast_levels_are_as_exact_as_fla

    return [Cell("log-linear attention's bf16 fast levels are as exact as fla",
                 functools.partial(the_fast_levels_are_as_exact_as_fla, "fast levels/one sequence",
                                   live=True),
                 native={"route": "log-linear fast levels"})]


FAMILIES = {"two-role walk": walk_cells,
            **{f"template stability: {site} {product}":
               functools.partial(template_stability_cells, site, product)
               for site, product in dict.fromkeys((name, product) for name, _, product, _ in
                                                  template_stability.CASES)},
            "template stability: Kimi at the floor": kimi_floor_cells, "lightning": lightning_cells,
            "log-linear fast levels": log_linear_cells,
            "solve on mma.sync": mma_sync_solve_cells,
            "portable": portable_cells, "SSD port": ssd_port_cells, "selective scan": selective_cells,
            **FORKED_FAMILIES, "fp32 template": fp32_template_cells,
            "port training: gdn": gdn_port_cells, "port training: kda": kda_port_cells,
            "port against fla": fla_port_cells, "decode": decode_cells}
"""The recurrence cells by family, each family a test of its own: the planner times and packs each, and one
family's failure hides no other's (a single flow of every family ran past a GPU job's time limit). The
template's stability a family a form and product: every form's in one held an sm90 tier's dry prepare past its
container's memory; a form's forward and gradient together the longest, two such past a prepare group's time
(row 12429). Port training (GDN, KDA, fla-port) and decode run as separate families so `conftest.release()`
frees compiled executables and device memory between layers (row 14212). The Mosaic mainloop's forward and
gradient on a GPU are the model flows' (tests/test_gpu_flows.py: Kimi's delta attention, Qwen3-Next's gated
delta net, MiniMax's lightning attention), its cases the CPU's, interpreted and through the compile gate (row
5461)."""

USERS = {"portable", "fp32 template", *FORKED_FAMILIES}
"""The families whose claim is what a user's process computes, run in a process computing as a user's does
(`users_process`, tests/conftest.py) and not in the suite's, whose JAX_DEFAULT_MATMUL_PRECISION=highest
(tests/lane_environment.py) gives every product that states no precision IEEE float32: the portable math's
state products, stating none, ran there exact and in a user's A100 process as TF32, far past the fp32
recurrence's distance from float64, which no cell saw."""


@pytest.mark.parametrize("family", [
    pytest.param(family, marks=pytest.mark.users_process if family in USERS else ()) for family in FAMILIES])
def test_the_recurrences_run_on_this_gpu(family):
    """A family's recurrence cells on this GPU (`gpu_flow.run_cells`) a GPU runs (`gpu_flow.covering`: each
    kept for a GPU-only fault by name, the fewest others covering its native axes, every other the CPU's,
    interpreted and through the compile gate), each one's failure kept and all raised together. Every
    compiled program and held trace released after each family (`conftest.release`: JAX's, the float64
    terms walk's and Dew's own programs'): a dry prepare runs a group's families in one process, which kept
    every one's (a process of four template stability families killed for memory in its fifth; clearing
    JAX's caches after each, none; row 12881)."""
    import conftest

    try:
        run_cells(covering(FAMILIES[family]()))
    finally:
        conftest.release()


def test_the_recurrence_matrix_holds_on_this_gpu():
    """The recurrence's check-1 matrix (tests/kernel_matrix.py): the chunked op's training step, its kernel
    named, on par with its form's port's, or the portable math's where no port takes it, at each case a
    GPU-only red seeded (`kernel_matrix.seeded_cells`), each cell on its own GPU; its other pairs are the
    CPU's."""
    run_cells(kernel_matrix.seeded_cells("recurrence"))


@pytest.mark.gpu(reason="a Mosaic launch's exp2 flushes a subnormal natively; interpreted it keeps it anyway")
@pytest.mark.compiles_at_run(reason="its memory's bits on its GPU, no check-1 site")
def test_an_accurate_inference_keeps_a_decay_below_fp32s_least_normal():
    """Kimi delta attention's bf16 inference on the template under the accurate forms: 32 tokens of key decays
    e^-3 and no writes from a memory of ones leave it e^-96, a subnormal, which the accurate forms' exact
    exponents keep where the fast forms' one exp2 a decay flushes it (`mainloop.Call.plain_decays`)."""
    from dew.nn.kernels import recurrence_chunk
    from dew.nn.numerics import Numerics

    rows, length, heads, width = 1, 32, 2, 64
    tokens = jnp.ones((rows, length, heads, width), jnp.bfloat16)
    key = tokens * jnp.bfloat16(width ** -0.5)
    decay = jnp.full((rows, length, heads, width), -3.0, jnp.float32)
    state = jnp.ones((rows, heads, width, width), jnp.float32)
    accurate = generation.run_precision(Numerics(forms="accurate"))
    with accurate, generation.chosen(gated_delta_rule="mosaic_gpu"):
        _, final = jax.jit(recurrence_chunk.chunk_gated_delta_rule)(
            tokens, key, tokens, decay, jnp.zeros((rows, length, heads), jnp.bfloat16), state)
    # e^-96 is below fp32's least normal, 2^-126: kept, every key's memory a subnormal, none flushed to zero.
    held = np.asarray(final)
    assert (held > 0).all() and (held < np.finfo(np.float32).tiny).all(), held.min()


@pytest.mark.gpu(reason="the generated score tile has to hold on the native compiler, not only the CPU")
@pytest.mark.generations("sm90")
@generation_support.pinned("sm90")
def test_the_generated_recurrence_score_tile_holds_on_the_gpu():
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.algebra import recurrence_cases, recurrence_cases_derived
    from dew.nn.kernels.templates import bundles

    form = recurrence_cases.SCORES
    assert bundles.of("sm90", jnp.bfloat16) is not None
    shape = (64, 64)

    def call(component):
        def scores(products, decays, scales, out, product_tile, decay_tile, column, staged, ready):
            # The family taken where the kernel is traced: a bundle instance has no statement, and an arm
            # closing over one runs unprepared (a native run then compiled all three arms on its GPU).
            family = bundles.of("sm90", jnp.bfloat16)
            for source, tile in ((products, product_tile), (decays, decay_tile), (scales, column)):
                plgpu.copy_gmem_to_smem(source, tile, ready)
            plgpu.barrier_wait(ready)
            values = component(family.tile_of(product_tile), family.tile_of(decay_tile),
                               family.columns_of(column))
            plgpu.store(staged, values, optimized=False)
            plgpu.commit_smem()
            plgpu.copy_smem_to_gmem(staged, out)
            plgpu.wait_smem_to_gmem(0)

        tile = plgpu.SMEM(shape, jnp.float32)
        scratch = (tile, tile, plgpu.SMEM((64,), jnp.float32), tile, plgpu.Barrier(num_arrivals=3))
        return jax.jit(plgpu.kernel(scores, out_type=jax.ShapeDtypeStruct(shape, jnp.float32),
                                   num_threads=1, thread_name="wg", scratch_types=scratch))

    def draw(seed):
        rng = np.random.default_rng(seed)
        return tuple(rng.uniform(-0.5, 0.5, dims).astype(np.float32) for dims in (shape, shape, (64,)))

    assert_as_exact(call(recurrence_cases_derived.scores), call(form.function), draw,
                    "Mosaic recurrence scores, generated or traced", seeds=8, truth_fn=jax.jit(form.truth))


def test_the_short_conv_matrix_holds_on_this_gpu():
    """The short conv's check-1 matrix: a delta net's conv at its training shapes on the kernels, on par with
    XLA's conv, at each case a GPU-only red seeded (`kernel_matrix.seeded_cells`); its other pairs are the
    CPU's."""
    run_cells(kernel_matrix.seeded_cells("short_conv"))
