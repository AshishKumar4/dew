"""The models' GPU flow (G14: no unit tests on GPUs): each model that runs a GPU kernel
of its own, run through it in one process (`gpu_flow`), each cell its own file's property:

- A bf16 causal transformer, in one flow, trains a packed batch through a layer naming cuDNN (its
  documents the kernel's mask, logits and every gradient), reads a cached prompt as the uncached forward
  whatever kernel the GPU takes, decodes plain steps through cuDNN and prefills a padded batch
  (test_causal_transformer).
- A float32 decoder under a run's accurate precision policy is as exact as transformers' float32 on a
  GPU, its logits and every parameter's gradient from one program, JAX's TF32 default cleared
  (test_hf_decoders).
- ModernBERT's states in bf16 on the kernels it selects, cuDNN on its global layers
  (test_hf_modernbert).
- A weight push whose replica refuses its join aborts its NCCL group (test_rollout_servers).
- A packed window decides each row as the row alone on the joint arm, its float64 truth at model size,
  and a bf16 joint head on flash reads each packed row alone (test_decision_packing).
- The paged BF16 decode kernel's value and derivatives are the gathered attention's, every width, window,
  softcap and sink, and a softcapped model decodes a paged cache on par with its compact one, one flow on
  sm80 or later (test_kv_cache).
- A VAE encoder and its VJP on par with Diffusers on the host, and a strided convolution's every
  linearization on par with the host compiler's (test_models).
- The MoE router's launch (Rime's) chooses and weighs on par with XLA's router, its gradients too, every
  cell of the GPU's generation (router_matrix).
- The MoE routed sums on the rows' launches gather and combine a token's routes on par with XLA's, their
  gradients too, every cell of the GPU's generation (routed_sum_matrix).
- A gathered loop's experts train over NCCL, each step on par with one GPU's (test_loop): over FSDP on two
  GPUs each bank gathered once in bf16 and its gradient reduce-scattered once in fp32, an expert exchange's
  ragged all-to-all on two, and on four an exchange of a copy gathered whole over the expert axis.
"""

import functools

import kernel_matrix
import pytest
import test_causal_transformer as causal
import test_decision_packing as decision_packing
import test_hf_decoders as decoders
import test_hf_modernbert as modernbert
import test_kv_cache as kv_cache
import test_loop as loop
import test_models as models
import test_rollout_servers as rollout
from gpu_flow import BF16_PRODUCTS, Cell, by_turn, in_parts, on_two_gpus, parted, run_cells, when

from dew.nn.kernels.generation import bf16_dot_runs

pytestmark = pytest.mark.gpu(reason="each model's own GPU kernels: flash, cuDNN, TF32 products, NCCL")


MODEL_PARTS = {
    "a packed window's joint arm": lambda flags: [
        Cell("a packed window decides each row as the row alone: the joint arm",
             functools.partial(decision_packing.packed_rows_decided_alone, "joint"))],
    "a bf16 joint head on flash": lambda flags: [
        Cell("a bf16 joint head on flash reads each packed row alone",
             functools.partial(decision_packing.a_bf16_joint_head_on_flash_reads_each_packed_row_alone,
                               flags))],
    "the paged decode and an NCCL push": lambda flags: [
        Cell("a push whose replica refuses its join aborts its NCCL group",
             rollout.a_push_whose_replica_refuses_its_join_aborts_its_group_rather_than_waiting,
             at_run="a real NCCL group on the GPU, which a prepare's compile-only device opens none of, and "
                    "no check-1 site (row 11788)"),
        Cell("a softcapped model decodes a paged cache on par with its compact cache",
             when(bf16_dot_runs, BF16_PRODUCTS,
                  kv_cache.a_softcapped_model_decodes_a_paged_cache_on_par_with_its_compact_cache))],
    **{f"paged decode width {width} softcap {cap}": lambda flags, width=width, cap=cap: [
        Cell(f"paged decode width {width} softcap {cap}",
             when(bf16_dot_runs, BF16_PRODUCTS, functools.partial(
                 kv_cache.the_paged_decode_kernel_decodes_on_par_with_the_gathered_attention, width, cap)))]
       for width in (64, 256) for cap in (None, 0.5)},
}
"""The model flow's parts (`in_parts`), each its own task, given the process's deterministic-ops flags: a
prepare's compile of the flow whole set a train's wall (row 15254)."""


@in_parts(list(MODEL_PARTS), lambda part: MODEL_PARTS[part](None))
def test_the_models_run_their_gpu_kernels(part, without_deterministic_ops):
    """Prepare each paged head width and cap separately, retaining windowed and full reads."""
    run_cells(MODEL_PARTS[part](without_deterministic_ops))


def test_the_models_keep_their_hosts_precision_on_the_gpu(without_deterministic_ops):
    """The model cells above whose compiled programs keep their host's precision on a GPU, a compiler not
    the host's, under the suite's XLA flags as the test above (`without_deterministic_ops`, row 5491): a VAE
    encoder and its VJP at two batches, and a strided convolution's every linearization (row 12439)."""
    run_cells([
        *(Cell(f"VAE encoder against Diffusers: batch {batch}, {'vjp' if backward else 'encode'}",
               functools.partial(models.test_a_vae_encoder_is_as_exact_as_diffusers, batch, backward))
          for batch in (1, 4) for backward in (False, True)),
        *(Cell(f"a strided convolution's {transform} keeps its host's precision",
               functools.partial(models.strided_convolution_linearizations_keep_host_precision, transform))
          for transform in ("jvp", "transpose", "forward_over_reverse", "reverse_over_forward")),
    ])


@pytest.mark.users_process
def test_the_models_run_their_gpu_kernels_as_a_users_process_does():
    """The model cells above whose properties are a user's process's, in a process of their own under a
    user's XLA flags (`users_process`: no deterministic ops, JAX's own matmul precision), which XLA reads
    once, at the process's first compile (row 5491): the GPU's attention kernels at their default schedules,
    and the accurate precision policy clearing JAX's own TF32 default, each one's failure kept and all
    raised together."""
    run_cells([
        Cell("a bf16 decoder trains on a packed batch and serves its cache through the GPU's kernels",
             causal.a_bf16_decoder_trains_and_serves_through_its_gpu_kernels),
        *(Cell(f"a float32 {fixture}'s logits and gradients under the accurate policy are as exact as "
               "transformers",
               functools.partial(
                   decoders.a_float32_decoder_under_the_accurate_policy_is_as_exact_as_transformers_on_a_gpu,
                   fixture))
          for fixture in ("qwen3-tiny", "llama-tiny")),
        Cell("ModernBERT's states in bf16 on its GPU kernels",
             modernbert.modernbert_states_in_bf16_on_the_gpu_kernels),
    ])


@pytest.mark.mesh(devices=2)
def test_the_gpus_train_a_gathered_loops_experts_over_nccl():
    """A gathered loop's experts over the GPUs' NCCL (`test_loop.gathered_matrices_move_once`): FSDP's narrow
    gathers and their reduce-scatters, and an expert exchange's ragged all-to-all."""
    run_cells([
        Cell("a gathered loop's experts over FSDP on two GPUs",
             on_two_gpus(functools.partial(loop.gathered_matrices_move_once, {"fsdp": 2}, 2))),
        Cell("an expert exchange on two GPUs",
             on_two_gpus(functools.partial(loop.gathered_matrices_move_once, {"expert": 2}, 2,
                                           seeds=loop.EXCHANGE_SEEDS))),
    ])


@pytest.mark.mesh(devices=4)
@pytest.mark.compiles_at_run(reason="the GPUs' own exchange (NCCL), which no CPU compiles ahead")
def test_a_gathered_loops_expert_exchange_moves_a_whole_copy_over_four_gpus():
    loop.gathered_matrices_move_once({"expert": 2, "fsdp": 2}, 4, seeds=loop.EXCHANGE_SEEDS)


ROUTER_PARTS = 2
"""The router flow's parts (`by_turn`), each its own task: a prepare's compile of its cells
whole set a train's wall (row 15254)."""


CONTRACT_AT_RUN = ("a derivative contract runs its programs at every order and holds them to each other, no "
                   "check-1 site its prepare compiles ahead (run in an sm90 prepare, it reached for the "
                   "compile-only device's executable)")
"""Why the fused router's contract cells compile at their run (`Cell.at_run`)."""


def _router_cells() -> list[Cell]:
    """The router flow's cells: its matrix's (`router_matrix`), each on its own GPU, and its derivative
    contract at every order, its rematerialized ones among them, which the interpreter's ordered callbacks
    take on no CPU (`contract_support.INTERPRETED_REMAT`), on each of the matrix's GPUs. New cells go last
    (`parted`: a cell's part is its place's)."""
    return [*kernel_matrix.cells_on("router", "gpu"),
            Cell("the fused router holds every order", _the_fused_router_holds_every_order,
                 at_run=CONTRACT_AT_RUN)]


def _the_fused_router_holds_every_order() -> None:
    import test_contracts_gemm as contracts_gemm

    contracts_gemm.test_the_fused_router_holds_every_order()


@in_parts(*by_turn(ROUTER_PARTS, _router_cells), *kernel_matrix.AXES["router"]["generation"])
def test_the_router_matrix_holds_on_this_gpu(part):
    """The router launch's check-1 matrix run natively (`router_matrix`), every cell on its own GPU: a decode
    step's choice and weights and their derivatives on the kernel on par with XLA's router; and its derivative
    contract at every order (`_router_cells`), a part of them each (`ROUTER_PARTS`). The router's selector
    gives a GPU's calls the kernel, which only this run checks natively."""
    run_cells(parted(_router_cells(), part, ROUTER_PARTS))


@kernel_matrix.on_its_gpus("routed_sum")
def test_the_routed_sum_matrix_holds_on_this_gpu():
    """The routed sums' check-1 matrix run natively (`routed_sum_matrix`), every cell on its own GPU:
    a token's routes gathered into the experts' order, and their rows weighed and summed back, on the rows'
    launches on par with XLA's, their gradients too. The routed sums' selector gives a GPU's whole routes the
    launches, which only this run checks natively."""
    run_cells(kernel_matrix.cells_on("routed_sum", "gpu"))

