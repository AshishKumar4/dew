"""Hub sources beside a load's weights, over a Hub on the loopback (tests/local_hub.py), which keeps every
request it answers: a load an option of refuses fetches no weight, and a run records its backbone's commit."""

import json
import subprocess
import sys
from pathlib import Path

from local_hub import LocalHub, hub_environment

FIXTURE = Path(__file__).parent / "fixtures" / "hf" / "llama-tiny"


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
