"""Hub sources beside a load's weights, over a Hub on the loopback (tests/local_hub.py), which keeps every
request it answers: a load an option of refuses fetches no weight, and a run records its backbone's commit."""

import contextlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from local_hub import LocalHub, hub_environment

FIXTURE = Path(__file__).parent / "fixtures" / "hf" / "llama-tiny"


def test_a_gguf_headers_shapes_are_its_tensors(tmp_path, monkeypatch):
    """Every tensor is stated by its file's header in the shape and dtype it loads in: in each storage
    llama.cpp writes, floats and blocks, and through what a load undoes of its converter's, Llama's row order,
    Gemma's norm offset and an MoE's stacked experts. No codec runs for a header (row 19549), one read off a
    stream leaves no file of its own mapped, which Windows and NFS would not let it delete. A storage is
    refused by a header, as by a load, exactly where gguf-py decodes none of it, whatever its module names
    (row 19568)."""
    import gguf
    from test_gguf import hf_tensors, stacked_experts, write_gguf

    from dew.interop.gguf import described, read

    def stated_by(path):
        with path.open("rb") as stream:
            return described(stream).shapes()

    def values_of(path):
        return read(path).tensors()

    rng = np.random.default_rng(0)
    cases = [*(("llama", form, False) for form in ("F32", "F16", "BF16", "Q8_0", "Q4_K")),
             ("gemma2", "Q8_0", False), ("llama", "Q8_0", True), ("qwen2moe", "Q8_0", True)]
    for number, (architecture, form, moe) in enumerate(cases):
        path = tmp_path / f"{number}.gguf"
        tensors = {name: value for name, value in hf_tensors(architecture, rng).items()
                   if not (moe and ".mlp." in name)}
        write_gguf(path, architecture, gguf.GGMLQuantizationType[form], tensors, rng,
                   experts=stacked_experts(rng, shared=architecture == "qwen2moe") if moe else None)
        with monkeypatch.context() as undecoded:
            undecoded.setattr(gguf, "dequantize", None)
            stated = stated_by(path)
        assert "header.gguf" not in Path("/proc/self/maps").read_text()
        shapes, loaded = ({name: (held.shape, held.dtype) for name, held in tree.items()}
                          for tree in (stated, values_of(path)))
        assert shapes == loaded and (".experts.1." in "".join(shapes)) == moe
    for kind in gguf.GGMLQuantizationType:
        monkeypatch.setattr(gguf.quants, kind.name, getattr(gguf.quants, kind.name, None), raising=False)
        block, path = np.zeros(gguf.GGML_QUANT_SIZES[kind][1], np.uint8), tmp_path / f"{kind.name}.gguf"
        write_gguf(path, "llama", kind, {}, rng, raw={"model.norm.weight": block})
        try:
            gguf.dequantize(block, kind)
            decoded = True
        except NotImplementedError:
            decoded = False
        for load in (stated_by, values_of):
            with contextlib.nullcontext() if decoded else pytest.raises(ValueError):
                load(path)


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
