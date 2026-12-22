"""Hub sources beside a load's weights, over a Hub on the loopback (tests/local_hub.py), which keeps every
request it answers: a load an option of refuses fetches no weight, and a run records its backbone's commit."""

import json
import subprocess
import sys
from pathlib import Path

import ml_dtypes
import numpy as np
from local_hub import LocalHub, hub_environment
from safetensors.numpy import save_file

FIXTURE = Path(__file__).parent / "fixtures" / "hf" / "llama-tiny"
REFUSED = """
import sys
from dew.interop import Pretrained
try:
    Pretrained.load(sys.argv[1], dtype="float32", packed_weights=True)
except ValueError:
    sys.exit(0)
sys.exit("the load was not refused")
"""
"""A packed load in a process of its own, which reads `HF_ENDPOINT` as it imports the Hub client."""


def test_packed_weights_whose_inputs_would_round_twice_are_refused_off_their_headers(tmp_path):
    """Packed weights computing in float32, of a Hub source that quantizes its inputs, are refused by the
    ranges of its weights' headers: the Hub never sends the file, which the refusal once waited for."""
    stem = "model.layers.0.mlp.down_proj."
    save_file({stem + "weight": np.zeros((64, 64), np.uint8),
               stem + "weight_scale": np.ones((64, 8), ml_dtypes.float8_e4m3fn),
               stem + "weight_scale_2": np.asarray(0.01, np.float32),
               stem + "input_scale": np.asarray(0.002, np.float32)},
              tmp_path / "model.safetensors", metadata={"format": "pt"})
    (tmp_path / "config.json").write_text(json.dumps({
        **json.loads((FIXTURE / "config.json").read_text()), "quantization_config": {
            "quant_method": "modelopt", "quant_algo": "NVFP4",
            "producer": {"name": "modelopt", "version": "0.47.0"}}}))
    files = {name: tmp_path / name for name in ("config.json", "model.safetensors")}
    with LocalHub({"local/packed": files}) as hub:
        done = subprocess.run([sys.executable, "-c", REFUSED, "local/packed"], capture_output=True, text=True,
                              env=hub_environment(hub, tmp_path), check=False)
        assert done.returncode == 0, done.stderr[-3000:]
        read = hub.sent("local/packed", "model.safetensors")
        assert read and all(served.asked is not None for served in read), read


TRAIN_DECISION = """
import functools
import sys
from dew.data import Files, Loading
from dew.decision import decisions
from dew.decision.config import DecisionRunConfig
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.registry import ModelConfig

table, root = sys.argv[1:3]
rows = Files(table, format="csv").pipe(decisions, question="team").read("memory").batch(8)
DecisionRunConfig.cli(["--pretrained", "local/chat", "--trainer.name", "run",
                       "--trainer.checkpoint-dir", root, "--trainer.steps", "1",
                       "--trainer.compilation-cache-dir", "None", "--trainer.multi-host", "False",
                       "--trainer.eval-every", "None",
                       "--trainer.checkpoint-every", "1", "--no-calibrate"],
                      default=DecisionRunConfig(
                          data=rows.loading(Loading(workers=0)),
                          model=ModelConfig(functools.partial(CausalTransformer,
                                                              dtype="float32")))).run()
"""
"""A recorded decision run over a Hub backbone, through the command line, in a process of its own: the
rows' table and the runs' root."""


def recorded(script: str, data: str, root, environment) -> dict:
    """The fields the run `script` records in its run.json under `root`, run over `data` in a process of
    its own under `environment`."""
    done = subprocess.run([sys.executable, "-c", script, data, str(root)], env=environment,
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads((root / "run" / "run.json").read_text())["fields"]


def test_a_decision_run_records_its_hub_backbone_at_its_commit_online_and_from_the_cache_offline(tmp_path):
    """A decision run whose `--pretrained` names a Hub repo alone (a chat backbone and its tokenizer), run
    from the command line, writes the commit the Hub serves into its run.json as its backbone's
    `revision`; with the Hub gone and none of Dew's recorded answers, the same command records the
    same commit from the Hub cache's ref the online run wrote."""
    import csv
    import shutil

    import transformers

    config = json.loads((FIXTURE / "config.json").read_text())
    tokenizer = Path(__file__).parent / "fixtures" / "tokenizers" / "tiny-chat"
    # The tokenizer's 286 ids and its own end token over a backbone of that vocabulary.
    backbone = transformers.LlamaForCausalLM(transformers.LlamaConfig(**{
        **config, "vocab_size": 288, "eos_token_id": 0, "bos_token_id": None, "pad_token_id": None}))
    backbone.save_pretrained(tmp_path / "chat", safe_serialization=True)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(tokenizer / name, tmp_path / "chat" / name)
    files = {path.name: path for path in (tmp_path / "chat").iterdir() if path.is_file()}
    table = tmp_path / "tickets.csv"
    with table.open("w", newline="") as file:
        csv.writer(file).writerows([("text", "label"), *[("charged twice", "billing"),
                                                         ("the site is down", "technical")] * 4])

    def ran(name, environment):
        return recorded(TRAIN_DECISION, str(table), tmp_path / name, environment)["revision"]

    with LocalHub({"local/chat": files}) as hub:
        commit = hub.commit("local/chat")
        assert ran("online", hub_environment(hub, tmp_path)) == commit
    gone = {**hub_environment(None, tmp_path, offline=True), "DEW_HUB_ANSWERS": str(tmp_path / "no-answers")}
    assert ran("offline", gone) == commit
