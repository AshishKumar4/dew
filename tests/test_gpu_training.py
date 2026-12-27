"""A run's training on the GPU (G14: no unit tests on GPUs): each property of a training
step that only a GPU shows, run in one process (`gpu_flow`), each cell its own file's property, each with a
directory, rung records and data cache of its own:

- A step compiled ahead for this GPU's generation, saved and loaded, runs in the run's place; a run handed it
  trains from it, refusing another program's; a run on two GPUs traces with the links it was compiled with;
  a live run takes the saved offline split before it loads the executable; a watched run handed its step and
  sampled step compiles neither (test_compile_ahead).
- A recorded plan settles its kernel launches without lowering the step for them; a step guided by its
  profile is the step the run takes, as exact; a step under its room without recomputation plans a step
  that fits there (test_plan).
- A CUDA LM repeats and resumes bit for bit under deterministic ops; a convolution model trains to the bit
  again after another run measured kernels into its cache (test_trainer).
- An accumulating step updates the optimizer in its commit alone (test_training_transactions).
- An LM run measures its kernel launches as set (test_run_option_matrix).
- A clocked run with a cooldown trains from its step compiled ahead, compiling no other (test_compile_ahead);
  the attention forms a run names on its command line reach its step (option_witness, ledger 2639).
- A program on this GPU is admitted against the room its pool left outside XLA's pool (test_communicators).
- A program loaded from the compilation cache is admitted from its kept communicators (test_communicators).
- A staged commit holds two layers of host-resident moments at once (test_staging).
- A diffusion run at 256 pixels trains, saves, resumes and draws (test_diffusion_run_sources; row 295).
- A convolution trained under quantized gradients and served quantized computes Qwix's own integer products,
  taken in float32 chunks on a GPU (test_quantization).
"""

import dataclasses

import kernel_matrix
import option_witness
import pytest
import test_communicators as communicators
import test_compile_ahead as compile_ahead
import test_diffusion_run_sources as diffusion_runs
import test_plan as plan
import test_quantization as quantization
import test_run_option_matrix as run_option_matrix
import test_staging as staging
import test_trainer as trainer
import test_training_transactions as transactions
from gpu_flow import Cell, cells_of, isolated, run_cells
from model_support import attending

pytestmark = pytest.mark.gpu(reason="each property a training step shows on a GPU alone")
AT_RUN = "a training run's behavior on this GPU, its steps steering what it compiles next: no check-1 site"
"""Why a cell here compiles at its run (`Cell.at_run`): its part's prepare passes it by."""


@attending("xla")
def test_a_runs_training_reads_this_gpu(tmp_path_factory):
    """Training properties common to every GPU, each with its own data, cache and records."""
    in_own = isolated(tmp_path_factory)

    saved, handed, split, clocked, watched, untuned = (
        compile_ahead.a_step_compiled_ahead_and_saved_runs_on_its_gpu_in_the_run_s_place,
        compile_ahead.a_run_handed_its_step_compiled_ahead_trains_from_it_on_its_gpu,
        compile_ahead.a_run_takes_the_saved_offline_split_before_loading_its_executable,
        compile_ahead.a_clocked_run_with_a_cooldown_trains_from_its_step_compiled_ahead_compiling_no_other,
        compile_ahead.a_watched_run_handed_its_steps_compiled_ahead_compiles_neither,
        compile_ahead.a_run_handed_an_untuned_file_by_its_command_compiles_its_own)
    settled, guided, half, failed = (
        plan.a_recorded_plan_settles_its_kernel_launches_without_lowering_the_step_for_them,
        plan.a_step_guided_by_its_profile_is_the_step_the_run_takes_and_trains_as_exactly,
        plan.a_step_under_its_room_without_recomputation_plans_a_step_that_fits_there,
        plan.a_step_that_fails_on_its_first_run_states_the_room_outside_xla_s_pool)
    admitted = communicators.a_program_on_this_gpu_is_admitted_against_the_room_its_pool_left
    loaded = communicators.a_program_loaded_from_the_compilation_cache_is_admitted_from_its_kept_communicators
    conv = trainer.a_conv_model_trains_to_the_bit_again_after_another_run_measured_kernels_into_its_cache
    run_cells([
        Cell("a step compiled ahead and saved runs on its GPU in the run's place",
             in_own(saved, "saved"), at_run=AT_RUN),
        Cell("a run handed its step compiled ahead trains from it on its GPU",
             in_own(handed, "handed"), at_run=AT_RUN),
        Cell("a run takes the saved offline split before loading its executable",
             in_own(split, "split"), at_run=AT_RUN),
        Cell("a watched run handed its steps compiled ahead compiles neither",
             in_own(watched, "watched"), at_run=AT_RUN),
        Cell("a recorded plan settles its kernel launches without lowering the step for them",
             in_own(settled, "settled"), at_run=AT_RUN),
        Cell("a step guided by its profile is the step the run takes and trains as exactly",
             in_own(guided, "guided")),
        Cell("a step under its room without recomputation plans a step that fits there",
             in_own(half, "half"), at_run=AT_RUN),
        Cell("a step that fails on its first run states the room outside XLA's pool",
             in_own(failed, "failed"), at_run=AT_RUN),
        *_repeat_cells(in_own),
        Cell("a conv model trains to the bit again after another run measured kernels into its cache",
             in_own(conv, "conv"), at_run=AT_RUN),
        Cell("a 256-pixel diffusion run trains, saves, resumes and draws",
             in_own(diffusion_runs.a_256_pixel_diffusion_run_trains_saves_resumes_and_draws, "large-images"),
             at_run=AT_RUN),
        Cell("an accumulating step updates the optimizer in its commit alone",
             in_own(transactions.an_accumulating_step_updates_the_optimizer_in_its_commit_alone, "commit"),
             at_run=AT_RUN),
        Cell("an LM run measures its kernel launches as set",
             in_own(run_option_matrix.an_lm_run_measures_its_kernel_launches_as_set, "launches"),
             at_run=AT_RUN),
        Cell("an LM run whose launches are tokamax's refuses to tune",
             in_own(run_option_matrix.an_lm_run_whose_launches_are_tokamaxs_refuses_to_tune, "untunable"),
             at_run=AT_RUN),
        Cell("a clocked run with a cooldown trains from its step compiled ahead, compiling no other",
             in_own(clocked, "clocked"), at_run=AT_RUN),
        Cell("a run handed an untuned file by its command compiles its own",
             in_own(untuned, "untuned"), at_run=AT_RUN),
        Cell("a program on this GPU is admitted against the room its pool left",
             in_own(admitted, "admitted"), at_run=AT_RUN),
        Cell("a program loaded from the compilation cache is admitted from its kept communicators",
             in_own(loaded, "loaded"), at_run=AT_RUN),
        Cell("a quantized convolution trains and serves on this GPU as Qwix computes it on the CPU",
             quantization.a_quantized_convolution_trains_and_serves_on_this_gpu_as_qwix_computes_it_on_the_cpu),
        Cell("a staged commit holds two layers of host-resident moments at once",
             in_own(staging.a_staged_commit_holds_two_layers_of_host_resident_moments_at_once, "staged"),
             at_run=AT_RUN),
    ])


def _repeat_cells(in_own):
    repeats = trainer.a_cuda_lm_repeats_and_resumes_bit_exactly_with_deterministic_ops
    return [dataclasses.replace(cell, run=in_own(cell.run, f"repeats-{index}"), at_run=AT_RUN)
            for index, cell in enumerate(cells_of(repeats))]


@attending("xla")
@pytest.mark.mesh(devices=2)
@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_two_gpus_repeat_and_resume_the_same_training_state(tmp_path_factory):
    """The same fp32 and bf16 transactions across devices, including the optimizer and restored cursor."""
    run_cells(_repeat_cells(isolated(tmp_path_factory)))


@pytest.mark.generations("sm90")
@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_the_attention_forms_a_run_names_reach_its_step(tmp_path):
    """Hopper distinguishes the two attention forms on the default route."""
    run_cells([Cell("the attention forms a run names reach its step",
                    lambda: option_witness.the_attention_forms_a_run_names_reach_its_step(tmp_path),
                    generation="sm90", at_run=AT_RUN)])


@kernel_matrix.on_its_gpus("narrow_copies")
def test_the_narrow_copies_matrix_holds_on_this_gpu():
    """The narrow copies' check-1 matrix (`narrow_copies_matrix`): a decoder's training run on its narrow
    copies on par, every cell on its own GPU."""
    run_cells(kernel_matrix.cells_on("narrow_copies", "gpu"))


@attending("xla")
@pytest.mark.mesh(devices=2)
@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_a_run_on_two_gpus_traces_with_the_links_its_step_was_compiled_with(tmp_path):
    compile_ahead.a_run_handed_a_step_compiled_ahead_traces_with_the_links_it_was_compiled_with(tmp_path)
