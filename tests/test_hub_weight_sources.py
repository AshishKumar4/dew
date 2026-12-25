"""Hub sources beside a load's weights, over a Hub on the loopback (tests/local_hub.py), which keeps every
request it answers: a load an option of refuses fetches no weight, and a run records its backbone's commit."""

import contextlib
import json
import subprocess
import sys
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
from local_hub import LocalHub, hub_environment
from safetensors.numpy import save_file

FIXTURE = Path(__file__).parent / "fixtures" / "hf" / "llama-tiny"
REFUSED = """
import json
import sys
from dew.interop import Pretrained
from dew.nn.dex import DifferentialExtension
for options in json.loads(sys.argv[2]):
    dex = DifferentialExtension(options.pop("dex")) if "dex" in options else None
    try:
        Pretrained.load(sys.argv[1], dtype="float32", dex=dex, **options)
    except ValueError:
        continue
    sys.exit(f"{options} was not refused")
"""
"""Loads each refused, in a process of its own, which reads `HF_ENDPOINT` as it imports the Hub client."""


def refused(hub: LocalHub, repo: str, root: Path, *options: dict) -> None:
    done = subprocess.run([sys.executable, "-c", REFUSED, repo, json.dumps(options)], capture_output=True,
                          text=True, env=hub_environment(hub, root), check=False)
    assert done.returncode == 0, done.stderr[-3000:]


def _modelopt_w4a4() -> tuple[Path, dict, dict]:
    """A ModelOpt NVFP4 Linear quantizing its input: its fixture, quantization and tensors."""
    stem = "model.layers.0.mlp.down_proj."
    return FIXTURE, {"quant_method": "modelopt", "quant_algo": "NVFP4",
                     "producer": {"name": "modelopt", "version": "0.47.0"}}, {
        stem + "weight": np.zeros((64, 64), np.uint8),
        stem + "weight_scale": np.ones((64, 8), ml_dtypes.float8_e4m3fn),
        stem + "weight_scale_2": np.asarray(0.01, np.float32),
        stem + "input_scale": np.asarray(0.002, np.float32)}


def _mxfp4_experts() -> tuple[Path, dict, dict]:
    """GPT OSS's MXFP4 experts, weight-only (no input scale): its fixture, quantization and an expert bank's
    blocks `[experts, out, groups, 16]` and scales."""
    stem = "model.layers.0.mlp.experts.down_proj"
    return FIXTURE.parent / "gpt-oss-tiny", {"quant_method": "mxfp4"}, {
        stem + "_blocks": np.full((4, 32, 2, 16), 0x22, np.uint8),
        stem + "_scales": np.full((4, 32, 2), 127, np.uint8)}


@pytest.mark.parametrize("source", [_modelopt_w4a4, _mxfp4_experts], ids=["modelopt w4a4", "mxfp4 experts"])
def test_packed_weights_computing_in_float32_are_refused_off_their_headers(tmp_path, source):
    """Packed weights computing in float32 (their products read their rows in bfloat16), of a Hub source's
    Linears quantizing their inputs or its MXFP4 experts, are refused by the ranges of its weights' headers
    (row 19905): the Hub never sends the file, which the refusal once waited for."""
    fixture, quantization, tensors = source()
    save_file(tensors, tmp_path / "model.safetensors", metadata={"format": "pt"})
    (tmp_path / "config.json").write_text(json.dumps({
        **json.loads((fixture / "config.json").read_text()), "quantization_config": quantization}))
    files = {name: tmp_path / name for name in ("config.json", "model.safetensors")}
    with LocalHub({"local/packed": files}) as hub:
        refused(hub, "local/packed", tmp_path, {"packed_weights": True})
        read = hub.sent("local/packed", "model.safetensors")
        assert read and all(served.asked is not None for served in read), read


def test_a_hub_gguf_files_header_alone_refuses_what_it_cannot_serve(tmp_path):
    """Packed weights, or an extension over a layer or a head the model lacks, are refused of a GGUF file on
    the Hub by its header's ranges, its tensors left there, and a load without weights reads their shapes and
    dtypes and the file's tokenizer off the same (row 19530: it fetched the file); a load it serves fetches
    it, and reads the model and the weights the file read off this disk holds. The file's tensors start a
    whole read of the stream (`SourceReference.streamed`) past its first byte, so no range the header is read
    by reaches them (row 19552: the first held every tensor)."""
    import gguf
    import jax
    from test_gguf import hf_tensors, write_gguf

    from dew.interop import Pretrained

    file, rng = tmp_path / "model.gguf", np.random.default_rng(0)
    write_gguf(file, "llama", gguf.GGMLQuantizationType.Q8_0, hf_tensors("llama", rng), rng,
               alignment=1 << 20)
    tensors_start = gguf.GGUFReader(file).data_offset
    selected = {"gguf_file": file.name}
    with LocalHub({"local/gguf": {file.name: file}}) as hub:
        refused(hub, "local/gguf", tmp_path, {**selected, "packed_weights": True},
                {**selected, "dex": [[64, [0]]]}, {**selected, "dex": [[0, [64]]]})
        done = subprocess.run([sys.executable, "-c", LOADED, "local/gguf", file.name, str(tmp_path / "out")],
                              capture_output=True, text=True, env=hub_environment(hub, tmp_path), check=False)
        assert done.returncode == 0, done.stderr[-3000:]
        *headers, whole = [served.asked for served in hub.sent("local/gguf", file.name)]
    # The load with weights fetched the file, last; every request before it read the header.
    assert whole is None and headers
    assert all(asked is not None and asked[1] <= tensors_start for asked in headers), (headers, tensors_start)
    held = Pretrained.load(tmp_path, gguf_file=file.name, dtype="float32")
    with np.load(tmp_path / "out.npz") as fetched:
        leaves = jax.tree.leaves(held.variables)
        assert len(fetched.files) == len(leaves)
        for name, leaf in zip(fetched.files, leaves, strict=True):
            np.testing.assert_array_equal(fetched[name], leaf)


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
        if sys.platform == "linux":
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


LOADED = """
import sys
import jax
import numpy as np
from huggingface_hub import try_to_load_from_cache
from dew.interop import Pretrained
stated, left = (Pretrained.load(sys.argv[1], gguf_file=sys.argv[2], dtype="float32", weights=False),
                try_to_load_from_cache(sys.argv[1], sys.argv[2]))
held = Pretrained.load(sys.argv[1], gguf_file=sys.argv[2], dtype="float32")
shapes, loaded = (jax.tree.map(lambda leaf: (leaf.shape, leaf.dtype), bundle.variables)
                  for bundle in (stated, held))
assert left is None and shapes == loaded
words = [np.asarray(bundle.processor("the llama reads lollo").tokens) for bundle in (stated, held)]
np.testing.assert_array_equal(*words)
np.savez(sys.argv[3], *map(np.asarray, jax.tree.leaves(held.variables)))
"""
"""A Hub GGUF file loaded in a process of its own, without its weights and then with them, its leaves in
order."""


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
