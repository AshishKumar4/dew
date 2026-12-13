"""Every example runs end to end on stub data: train, evaluate, export.

The older three are called in process, with a stub dataset built here. The
end-to-end four ship their own `--smoke` mode over the repo's fixtures, and
run the way a reader runs them: their own process, their own command line,
one artifact each to show they got to the end.
"""

import builtins
import json
import os
import subprocess
import symtable
import sys
from pathlib import Path

import numpy as np
import pytest
from lane_environment import outside_suite
from diffusion_stubs import RES, TOKENS
from model_support import attending
from PIL import Image
from test_inference import make_run
from tool_support import load

from dew.artifacts import uint8_pixels
from dew.diffusion.presets import Flow
from dew.inference import TextToImage

REPO_ROOT = Path(__file__).resolve().parents[1]


def single_device(offline=True, devices=1) -> dict[str, str]:
    """One CPU device by default, or an isolated mesh for the MoE example.
    `HF_HUB_OFFLINE` keeps a fixture path from becoming a download.
    A harness suite reads its documents from the Hub, so that one
    run asks for the network and carries the marker. No smoke reaches a paid
    endpoint, so none is handed the caller's OpenAI key.
    """
    return {**{key: value for key, value in outside_suite(os.environ).items() if key != "OPENAI_API_KEY"},
            "PYTHONPATH": str(REPO_ROOT / "src"),
            "XLA_FLAGS": f"--xla_force_host_platform_device_count={devices}",
            "HF_HUB_OFFLINE": "1" if offline else "0",
            "TOKENIZERS_PARALLELISM": "false"}


def smoke(name, out, *arguments, offline=True, script=None, smoke_args=True, devices=1):
    """Run an example's smoke mode or existing small controls in an isolated CPU process."""
    finished = subprocess.run(
        [sys.executable, str(script or REPO_ROOT / "examples" / f"{name}.py"),
         *(["--smoke", "--out", str(out)] if smoke_args else []), *arguments],
        cwd=REPO_ROOT, env=single_device(offline, devices), capture_output=True, text=True, timeout=900)
    assert finished.returncode == 0, (
        f"{name} --smoke exited {finished.returncode}\n"
        f"--- stdout ---\n{finished.stdout}\n--- stderr ---\n{finished.stderr}")
    return finished


@attending("reference")
def test_text_to_image_example_records_requested_seeds_and_their_real_pixels(tmp_path, monkeypatch):
    """A trained local DiT and real tiny CLIP render the manifest's prompts and keys."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    run, out = tmp_path / "run", tmp_path / "samples"
    make_run(run, Flow(), encoder="clip_text", checkpoint=str(REPO_ROOT / "tests/fixtures/clip/tiny"),
             steps=1)
    example = load("sample_text_to_image", "examples")
    config = example.Config(model=str(run), out=out, prompts=("a bird", "a flower"),
                            seeds=(3, 17), samplers=("heun40",), negative="a cat")
    example.main(config)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["model"] == str(run) and manifest["negative"] == "a cat"
    assert [(batch["seed"], batch["images"]) for batch in manifest["batches"]] == [(3, 2), (17, 2)]
    pipe = TextToImage.from_run(str(run))
    solver, steps, guidance = example.SAMPLERS["heun40"]
    for index, seed in enumerate(config.seeds):
        prepared = pipe.prepare(config.prompts, key=seed, steps=steps, unconditional=config.negative)
        images = pipe(prepared, key=seed, steps=steps, solver=solver, guidance=guidance).host().images
        pixels = uint8_pixels(images)
        for row, prompt in enumerate(config.prompts):
            record = manifest["images"][2 * index + row]
            assert record == {"file": f"heun40/p{row}_s{seed}.png", "prompt": prompt, "seed": seed,
                              "sampler": "Heun", "steps": 40, "guidance": 5.0,
                              "guidance_interval": [0.0, 1.0]}
            np.testing.assert_array_equal(np.asarray(Image.open(out / record["file"])), pixels[row])
    assert (out / "heun40/p0_s3.png").read_bytes() != (out / "heun40/p0_s17.png").read_bytes()


def test_every_landing_cell_reads_only_the_names_it_binds():
    """A landing cell runs alone, as the page shows it (the live pool, Colab, a visitor's copy), so it reads
    no name framework.py binds around its function: 2026-12-13, grpo and profile read TrainerAdvanced from
    framework.py's own imports, the smoke of their functions passed, and the live pool's preparation of main
    failed on the cells themselves (NameError)."""
    sys.path.insert(0, str(REPO_ROOT / "site/snippets"))
    import cells

    def unbound(code: str) -> set[str]:
        top = symtable.symtable(code, "cell", "exec")
        bound = {symbol.get_name() for symbol in top.get_symbols()
                 if symbol.is_assigned() or symbol.is_imported()}
        read, tables = set(), [top]
        while tables:
            table = tables.pop()
            read |= {symbol.get_name() for symbol in table.get_symbols()
                     if symbol.is_referenced() and (table is top or symbol.is_global())}
            tables += table.get_children()
        return read - bound - set(dir(builtins))

    names = [*cells.CELLS["pool"], *cells.CELLS["colab"]]
    assert {name: unbound(cells.cell(name)) for name in names} == {name: set() for name in names}


@pytest.mark.parametrize("section", ["reliability"])
def test_landing_snippet_runs(section, tmp_path):
    """Each landing cell runs, offline from small fixtures, and does what it shows."""
    smoke("landing", tmp_path, "--section", section,
          script=REPO_ROOT / "site/snippets/framework.py")
    result = json.loads((tmp_path / "result.json").read_text())
    assert result
    assert result["bit_exact"] and result["resumed_step"] == 3


def _batches(batch, classes=None, size=RES):
    """Endless captioned batches of noise images; labels when `classes` is set."""
    def stream():
        rng = np.random.RandomState(0)
        while True:
            record = {"image": rng.randint(0, 256, (batch, size, size, 3), np.uint8),
                      "text": {"input_ids": np.ones((batch, TOKENS), np.int32),
                               "attention_mask": np.ones((batch, TOKENS), np.int32)}}
            if classes is not None:
                record["label"] = rng.randint(0, classes, (batch,), np.int32)
            yield record
    return stream


# ---------------------------------------------------------------------------------
# The end-to-end scripts, run the way their docstrings say to run them
# ---------------------------------------------------------------------------------


def test_sft_diffusion_gemma_puts_each_assistant_turn_alone_on_the_canvases(tmp_path):
    """The example's rows, as its objective reads them: one per assistant
    turn, the template's render of the conversation before the turn as the
    clean prompt (its tail, past `prompt_tokens`), and the turn's completion
    then EOS as the only canvas targets. Packed windows split at a fixed
    prompt length put user and template ids on the canvases and cut turns
    apart."""
    from transformers import AutoTokenizer

    example = load("sft_diffusion_gemma", "examples")
    config = example.smoke_config(example.Config(smoke=True, out=tmp_path))
    _, objective = example.adapted_objective(config)
    from dew.data.sources import source

    # One pass over the conversations in their order, batch by batch.
    batches = list(example.chat_rows(config, objective, source(config.chat)))
    template = AutoTokenizer.from_pretrained(config.model)
    expected = []
    for turns in example.CONVERSATIONS:
        for index in range(1, len(turns), 2):
            prompt = template.apply_chat_template(turns[:index], add_generation_prompt=True,
                                                  tokenize=True, return_dict=False)
            whole = template.apply_chat_template(turns[:index + 1], tokenize=True, return_dict=False)
            expected.append((prompt[:objective.prompt_length], whole[len(prompt):]))

    batch = {name: np.concatenate([np.asarray(part[name]) for part in batches])
             for name in ("text", "canvas_mask")}
    _, tokens, response, _, valid, targets, _ = objective._row(batch)
    assert len(batch["text"]) == len(expected) == 4
    for row, (prompt, completion) in enumerate(expected):
        head = np.asarray(tokens[row, :objective.prompt_length])
        assert head[np.asarray(valid[row, :objective.prompt_length])].tolist() == prompt
        scored = np.asarray(response[row])[np.asarray(targets[row])].tolist()
        closing = -len(completion) % objective.canvas_size
        assert scored == completion + [template.eos_token_id] * closing


def test_sft_gemma4_smoke_trains_on_chat_rows_and_exports_the_decoder(tmp_path):
    """Full-weight SFT over packed conversations: the run record `dew.pipeline`
    reads, and the Hugging Face directory `Pretrained.from_run(...).save(...)` writes beside it."""
    smoke("sft_gemma4", tmp_path)

    export = tmp_path / "export"
    assert {entry.name for entry in export.iterdir()} >= {
        "config.json", "generation_config.json", "model.safetensors"}
    run = tmp_path / "checkpoints" / tmp_path.name
    objective = json.loads((run / "run.json").read_text())["fields"]["objective"]
    assert objective["name"] == "dew.objectives.lm.objective:LMObjective"
    assert (export / "tokenizer_config.json").is_file()
    assert "tokenizer_name" not in json.loads((export / "generation_config.json").read_text())


def commits_both_updates_one_behind(example, tmp_path, summary, *arguments):
    """`example`'s smoke, then its `summary` file's account: both updates committed, the second on draws
    submitted one update earlier."""
    smoke(example, tmp_path, *arguments)
    written = json.loads((tmp_path / summary).read_text())
    assert written["updates"] == 2 and written["max_lag"] == 1


def test_train_rlvr_smoke_commits_every_update_one_behind(tmp_path):
    """The smoke's completions all run out of their eight tokens, so a run
    that masked truncations would commit nothing and never push. The
    example scores them: both updates commit, and the second trains on
    draws submitted one update earlier."""
    commits_both_updates_one_behind("train_rlvr", tmp_path, "rewards.json")


def test_train_rlvr_turns_smoke_trains_through_environment_source(tmp_path):
    """`--turns 2` runs its sessions through EnvironmentSource and commits both updates, one behind.
    The tiny model's attempts end on the token budget, so the feedback path
    is the next test's."""
    commits_both_updates_one_behind("train_rlvr", tmp_path, "rewards.json", "--turns", "2")


def test_train_harbor_smoke_trains_on_gateway_recorded_harness_calls(tmp_path):
    """Two updates of Harbor trials whose model calls the stand-in gateway records from the policy's
    own draws; the second trains on sessions submitted one update earlier."""
    commits_both_updates_one_behind("train_harbor", tmp_path, "summary.json")


BURGERS_PIECES = """
import importlib.util, json, sys
import jax, jax.numpy as jnp, numpy as np

spec = importlib.util.spec_from_file_location("pinn_burgers_under_test", sys.argv[1])
burgers = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = burgers
spec.loader.exec_module(burgers)
model = burgers.Profile(pyramid=0, width=5, depth=3)
profile = burgers.BurgersProfile(model)
variables = profile.fresh_variables(jax.random.key(0), None)
value, slope = jax.value_and_grad(lambda at: profile.equation(variables, at))(jnp.float64(0.0))
print(json.dumps({"zero": [float(value), float(slope)]}))
"""
"""The Burgers example's residual and its slope at eta = 0."""


def test_the_burgers_residual_is_finite_where_its_points_start(tmp_path):
    """The profile equation and its derivative are finite at eta = 0, inside the points' [0, c), where
    the tail's factored form gave a negative power of zero times zero (row 1993)."""
    script = tmp_path / "burgers_pieces.py"
    script.write_text(BURGERS_PIECES)
    finished = smoke("pinn_burgers", tmp_path, str(REPO_ROOT / "examples" / "pinn_burgers.py"), script=script,
                     smoke_args=False)
    pieces = json.loads(finished.stdout.strip().splitlines()[-1])
    assert np.isfinite(pieces["zero"]).all()
