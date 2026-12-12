"""Compare dense and MoE source gradients to Transformers, kill a run mid-accumulation and resume.
The resume must load every program, match each uninterrupted state leaf exactly and export matching logits.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import qualification_worker as worker
import torch
from process_support import ProcessGroup, output, owned, terminate
from token_support import encoded_token_fixture
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
TOKENIZER = FIXTURES / "tokenizers" / "tiny-tools"


def spawn(directory: Path, mode: str) -> subprocess.Popen:
    """One run of the worker as a group its owner holds (`process_support.owned`), so a kill takes its
    children too, and a test killed while the run blocks takes the run with it. It inherits the session's
    platform and the lane's flags (tests/lane_environment.py), which on CUDA make the reductions
    repeatable."""
    return owned([sys.executable, str(Path(worker.__file__)), str(directory), mode],
                 {**os.environ, "PYTHONPATH": str(ROOT / "src")})


def finish(process: subprocess.Popen, mode: str) -> None:
    try:
        log = output(process, 900)
    except subprocess.TimeoutExpired:
        terminate([process])
        pytest.fail(f"the {mode} run did not finish within 900s\n{output(process)}")
    assert process.returncode == 0, f"the {mode} run exited {process.returncode}\n{log}"


def kill_when_ready(process: subprocess.Popen, marker: Path) -> None:
    """SIGKILL the interrupted run once it is blocked past its checkpoint."""
    deadline = time.monotonic() + 900
    while not marker.exists():
        if process.poll() is not None or time.monotonic() >= deadline:
            terminate([process])
            pytest.fail(f"the interrupted run never blocked\n{output(process)}")
        time.sleep(0.05)
    assert int(marker.read_text()) == process.pid
    os.killpg(process.pid, signal.SIGKILL)
    assert process.wait(timeout=60) == -signal.SIGKILL, "the run was not killed"


def source_gradients(directory: Path) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    """transformers' fp32 loss and per-tensor gradient on the baseline's probe batch."""
    reference = AutoModelForCausalLM.from_pretrained(directory / "source", dtype=torch.float32,
                                                     attn_implementation="eager",
                                                     local_files_only=True).eval()
    with np.load(directory / "baseline" / "reference.npz") as recorded:
        ids = torch.from_numpy(recorded["ids"]).long()
    routed = getattr(reference.config, "num_experts", 0) > 0
    output = reference(ids, output_router_logits=True) if routed else reference(ids)
    # A top-2 pick that a rounding could flip would show as a gradient mismatch, not as a tie.
    for router in output.router_logits if routed else ():
        picks = torch.topk(router.detach(), 3, dim=-1).values
        assert float((picks[:, 1] - picks[:, 2]).min()) > 1e-4, "a token's router nearly ties at its 2nd pick"
    logits = output.logits[:, :-1]
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
    loss.backward()
    gradients = {}
    for name, parameter in reference.named_parameters():
        gradient = parameter.grad.numpy()
        # transformers 5 holds a MoE layer's experts fused; the checkpoint, and Dew's export, one tensor each.
        if name.endswith(".experts.gate_up_proj"):
            gate, up = np.split(gradient, 2, axis=1)
            for expert in range(gradient.shape[0]):
                gradients[name.replace("gate_up_proj", f"{expert}.gate_proj.weight")] = gate[expert]
                gradients[name.replace("gate_up_proj", f"{expert}.up_proj.weight")] = up[expert]
        elif name.endswith(".experts.down_proj"):
            for expert in range(gradient.shape[0]):
                gradients[name.replace("down_proj", f"{expert}.down_proj.weight")] = gradient[expert]
        else:
            gradients[name] = gradient
    return loss.detach(), gradients


def source_model(kind: str, vocab: int):
    """Both sources have the same decoder geometry. Each MoE layer routes to two of four experts."""
    fields = {"vocab_size": vocab, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
              "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": worker.SEQUENCE,
              "tie_word_embeddings": False}
    if kind == "dense":
        return LlamaForCausalLM(LlamaConfig(**fields))
    return Qwen3MoeForCausalLM(Qwen3MoeConfig(
        **fields, moe_intermediate_size=64, head_dim=16, num_experts=4, num_experts_per_tok=2,
        decoder_sparse_step=1, norm_topk_prob=True))


def prepared(directory: Path, kind: str) -> Path:
    """`directory` holding what the runs read: the corpus's tokens, and a source of `kind` with its
    tokenizer, the same from the same seed in any process."""
    directory.mkdir(parents=True)
    encoded_token_fixture(directory / "tokens", [(FIXTURES / "qualification_corpus.txt").read_text()],
                          tokenizer=str(TOKENIZER), val_fraction=0.1)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    torch.manual_seed(13)
    source_model(kind, len(tokenizer)).save_pretrained(directory / "source")
    tokenizer.save_pretrained(directory / "source")
    return directory


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_a_loaded_source_resumes_mid_accumulation_and_exports_as_transformers_reads_it(kind, tmp_path):
    """Run all three processes on one host and judge their artifacts in place."""
    directory = prepared(tmp_path / "qualification", kind)
    with ProcessGroup() as started:
        # The uninterrupted run beside the interrupted one and then its resume, each on a core of its own.
        started.running.append(baseline := spawn(directory, "baseline"))
        started.running.append(interrupted := spawn(directory, "interrupted"))
        kill_when_ready(interrupted, directory / "ready-to-kill")
        started.running.append(resumed := spawn(directory, "resumed"))
        finish(resumed, "resumed")
        finish(baseline, "baseline")
    assert_resumed_onto_every_leaf_of_the_uninterrupted_run(directory)
    assert_the_loaded_sources_loss_and_gradients_are_transformers(directory)
    for run in ("baseline", "restarted"):
        assert_the_runs_export_reads_in_transformers_as_its_trained_logits(directory, run)


def assert_resumed_onto_every_leaf_of_the_uninterrupted_run(qualified: Path) -> None:
    """The run killed mid-accumulation resumes onto every leaf of the uninterrupted run, bit for bit, with
    every program loaded from the interrupted run's cache."""
    baseline, resumed = (json.loads((qualified / run / "result.json").read_text())
                         for run in ("baseline", "restarted"))
    assert (resumed["restored_step"], resumed["restored_updates"]) == (worker.CHECKPOINT_STEP,
                                                                       worker.CHECKPOINT_STEP // 2)
    for field in ("position", "state_structure", "step", "microstep", "updates"):
        assert resumed[field] == baseline[field], field
    # A restored leaf that entered the step in another layout or sharding would be another program.
    assert baseline["cache_misses"] > 0, baseline
    assert resumed["cache_hits"] > 0 and resumed["cache_misses"] == 0, resumed
    assert baseline["final_loss"] < baseline["initial_loss"], "training did not lower the probe's loss"
    with (np.load(qualified / "baseline" / "state.npz") as left,
          np.load(qualified / "restarted" / "state.npz") as right):
        assert set(left.files) == set(right.files)
        for name in left.files:
            assert left[name].dtype == right[name].dtype, name
            np.testing.assert_array_equal(left[name], right[name], err_msg=name)


def assert_the_loaded_sources_loss_and_gradients_are_transformers(qualified: Path) -> None:
    """The baseline's fp32 loss and every source tensor's gradient are transformers'."""
    loss, gradients = source_gradients(qualified)
    with np.load(qualified / "baseline" / "reference.npz") as recorded:
        np.testing.assert_allclose(loss.numpy(), recorded["loss"], atol=1e-4, rtol=0)
        assert {"gradient/" + name for name in gradients} == set(recorded.files) - {"ids", "loss"}
        for name, wanted in gradients.items():
            gap = np.abs(recorded["gradient/" + name] - wanted).max() / max(1.0, np.abs(wanted).max())
            assert gap <= 1e-4, f"{name}: {gap}"


def assert_the_runs_export_reads_in_transformers_as_its_trained_logits(qualified: Path, run: str) -> None:
    """Run `run`'s export, read by transformers, gives its trained logits."""
    exported = AutoModelForCausalLM.from_pretrained(qualified / run / "export", dtype=torch.float32,
                                                    attn_implementation="eager",
                                                    local_files_only=True).eval()
    with np.load(qualified / run / "export_logits.npz") as recorded, torch.no_grad():
        actual = exported(torch.from_numpy(recorded["ids"]).long()).logits.numpy()
        np.testing.assert_allclose(actual, recorded["logits"], atol=1e-4, rtol=0)
