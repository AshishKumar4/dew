"""A joint-head release's own code on fixed requests, for dew.decision's parity tests.

The release's code is its joint_schema_model.py at the repo and revision
tests/fixtures/joint_checkpoint/tiny/source.json records (`model` names its
model class there), read from the Hub, beside transformers 5.16.1. Its backbone here is the tiny
Qwen 3.5 of tests/fixtures/hf/qwen38-dense-tiny (two Gated DeltaNet layers
and a full-attention one at width 32, with Qwen's chat tokens), and its head
a `JointSchemaHead` of width 24 with every tensor scattered. For each request
of tests/fixtures/laya/cases.json this runs what the release's `systemone`
runs, `encode_record`, `collate_records` and its model's `forward`, in fp32
and again in float64, and writes to tests/fixtures/joint_checkpoint/tiny:

- joint_head_config.json and joint_head.safetensors, the head as the
  release stores it;
- layouts.json: each request's token ids, and each question's instruction
  span, option spans and option ids, which Dew's `SegmentLayout.joint_row` must
  reproduce exactly;
- states.npz: the backbone's fp32 last hidden states per request, which the
  head-alone references read;
- logits.npz: each question's option logits in the release's option order, from
  the head alone on the fp32 states (fp32 under `<case>/<id>`, float64 under
  `<case>/<id>/head64`) and end to end in float64 (`<case>/<id>/f64`).

A choice whose criteria are a list is given to the release's code as a
mapping of each option to None, which is what the list means and what that
code reads.

With `--parity-fla <fla python>`, on a CUDA GPU, it records the release end to end where its Gated DeltaNet
runs fla's own chunked rule: the reference Dew's model is held to where its delta rule runs on its port,
fla's algorithm (tests/test_release_parity.py's `joint fla`). That is parity_fla.npz, its site `joint` over
the requests parity.npz's `joint` site laid out, whose inputs the test reads from there, so it keeps each
draw's outputs and input digest alone. `<fla python>`, the "fla" cohort's interpreter
(tools/reference_releases.py), answers each seed (`--fla-answers`): the release's fp32 run on the GPU on
fla's rule at the upstream's own default precision, no switch set (testing.md: a port is held to its
upstream; fla's Triton dots and its intra-chunk solve take an fp32 product as one TF32 as Dew's port does at
the default precision), and its float64 twin on the host on the release's own torch rule. The recording's
provenance states that arithmetic (`upstream_precision`).

With `--parity`, it reads that head back and records the release over check 1's seeds
(`recorded_references.record_case`), each seed's requests drawn (`drawn_requests`: states plain or
structured, choice, score and noul questions of varied counts and options), for the release-parity
harness (row 4485): parity.npz, its sites `joint` (the release end to end), `joint_head` (its head alone
on the backbone's fp32 states, recorded as the input `states`) and `joint_images` (end to end with each
request's drawn pictures, the input `images` and its `image_counts`), each seed's laid-out requests as
inputs (`tokens`, `lengths`, `options`, `spans`, `question_spans`) and its option logits in the release's
option order as `scores`, 0 where a question has no such option (check 1 judges finite values alone, so
`options` marks the real ones); and requests.json, each seed's wire
requests, a joint_images seed's with its pictures, the input `images`, besides.

    PYTHONPATH=src:tools python tools/joint_checkpoint_reference.py [--parity | --parity-fla <fla python>]
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

COHORT = "fla"
"""The reference releases this tool runs against (tools/reference_releases.py), and the environment
tools/check_tool_types.py checks it in."""

ROOT = Path(__file__).resolve().parents[1]
BACKBONE = ROOT / "tests" / "fixtures" / "hf" / "qwen38-dense-tiny"
OUT = ROOT / "tests" / "fixtures" / "joint_checkpoint" / "tiny"
HEAD = {"hidden_size": 32, "width": 24, "routing_layers": 2, "layers": 2, "heads": 2, "feedforward": 40}


def upstream_module():
    """joint_schema_model.py as the release the fixtures reproduce publishes it
    (source.json: its repo and revision), and its model class (`model`)."""
    from huggingface_hub import hf_hub_download
    from reference_source import loaded

    source = json.loads((OUT / "source.json").read_text())
    module = loaded("joint_schema_model",
                    hf_hub_download(source["repo"], "joint_schema_model.py", revision=source["revision"]))
    return module, getattr(module, source["model"])


def as_upstream(request: dict) -> dict:
    questions = {name: ({**question, "criteria": dict.fromkeys(question["criteria"])}
                        if question["type"] == "choice" and isinstance(question["criteria"], list)
                        else question)
                 for name, question in request["questions"].items()}
    return {**request, "questions": questions}


def joint_twin(model_class, upstream, backbone, head, head_config: dict):
    """The joint model's float64 truth: the backbone's and the head's each their float64 twin
    (`_dew_torch.precision.float64_twin`), the backbone read from its fixture at float64 and the head built
    from its config, each holding the float32 model's weights. Run it inside `float64` too."""
    from transformers import Qwen3_5ForConditionalGeneration

    from _dew_torch.precision import float64_twin

    wide_backbone = float64_twin(backbone, lambda: Qwen3_5ForConditionalGeneration.from_pretrained(
        BACKBONE, dtype=torch.float64, attn_implementation="eager"))
    wide_head = float64_twin(head, lambda: upstream.JointSchemaHead(**head_config))
    return model_class(wide_backbone, wide_head).eval()


def main() -> None:
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    from _dew_torch.precision import float64
    from dew.interop.verify import scatter_weights

    upstream, model_class = upstream_module()
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(BACKBONE, dtype=torch.float32,
                                                               attn_implementation="eager").eval()
    torch.manual_seed(0)
    head = upstream.JointSchemaHead(**HEAD).eval()
    scatter_weights(head, 1234)
    with torch.no_grad():
        head.prior_logit_scale.fill_(0.7)
        head.joint_logit_scale.fill_(1.3)
        head.residual_gate.fill_(-0.4)
    exact = joint_twin(model_class, upstream, backbone, head, HEAD)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "joint_head_config.json").write_text(json.dumps(HEAD, indent=1) + "\n")
    save_file({name: tensor.contiguous() for name, tensor in head.state_dict().items()},
              OUT / "joint_head.safetensors")

    cases = json.loads((ROOT / "tests" / "fixtures" / "laya" / "cases.json").read_text())
    layouts, states, logits = {}, {}, {}
    table = backbone.lm_head.weight
    for case, request in cases.items():
        encoded = upstream.encode_record(tokenizer, as_upstream(request))
        layouts[case] = {"ids": list(encoded.input_ids), "questions": [
            {"id": question.question_id, "type": question.question_type,
             "span": list(question.question_span), "options": [list(span) for span in question.option_spans],
             "option_ids": list(question.option_ids)}
            for question in encoded.questions]}
        batch = upstream.collate_records([encoded], tokenizer.pad_token_id, torch.device("cpu"))
        text = backbone.model.language_model
        with torch.no_grad():
            hidden = text(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                          use_cache=False).last_hidden_state
            head_logits = head(hidden, batch["input_ids"], batch["attention_mask"], batch["records"],
                               table)[0]
        with float64(), torch.no_grad():
            exact_table = exact.language_model.get_output_embeddings().weight
            head64 = exact.head(hidden.double(), batch["input_ids"], batch["attention_mask"],
                                batch["records"], exact_table)[0]
            whole64 = exact(batch)[0]
        states[case] = hidden[0].numpy()
        answers = zip(encoded.questions, head_logits, head64, whole64, strict=True)
        for question, fp32, on_fp32, whole in answers:
            logits[f"{case}/{question.question_id}"] = fp32.numpy()
            logits[f"{case}/{question.question_id}/head64"] = on_fp32.double().numpy()
            logits[f"{case}/{question.question_id}/f64"] = whole.double().numpy()
    (OUT / "layouts.json").write_text(json.dumps(layouts) + "\n")
    np.savez(OUT / "states.npz", allow_pickle=False, **states)
    np.savez(OUT / "logits.npz", allow_pickle=False, **logits)


def fla_answers() -> None:
    """`--fla-answers <out> <count> <first pilot> <pilots>`, in the "fla" cohort's interpreter on a CUDA GPU:
    seeds 0 to `count` - 1 of `drawn_requests` and the `pilots` from `first pilot` on (check 1's sizing
    draws, `dew.parity.SIZING_FROM`), each through the release end to end, its fp32 run on the GPU with HF's
    Qwen 3.5 Gated DeltaNet on fla's own chunked rule at the upstream's default precision, and its float64
    twin on the host on the release's own torch rule, which fla does not compute. Written to `out`, stacked
    over the seeds (`seeds`): each seed's laid-out inputs (`input.<name>`, `laid`), the fp32 run's scores
    (`reference`) and the twin's (`truth`), beside the run's `precision` (`upstream_precision`) and
    `device`."""
    import inspect

    from reference_releases import require
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5 import modeling_qwen3_5

    from _dew_torch.precision import float64

    out, (count, first, pilots) = Path(sys.argv[2]), map(int, sys.argv[3:6])
    seeds = [*range(count), *range(first, first + pilots)]
    require("fla")
    switched = [name for name in ("TRITON_F32_DEFAULT", "FLA_TRIL_PRECISION") if name in os.environ]
    if switched:
        raise SystemExit(f"unset {', '.join(switched)}: the upstream runs at its own default precision")
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    accepted, ran = inspect.signature(chunk_gated_delta_rule).parameters, {"fla": 0, "torch": 0}
    # HF's own torch rule, under the kernel lookup that wraps it, which takes fla's for inputs on the host
    # too where fla imports.
    own = inspect.unwrap(modeling_qwen3_5.torch_chunk_gated_delta_rule)
    assert own.__module__ == modeling_qwen3_5.__name__, own

    def rule(query, *args, **kwargs):
        # HF's Gated DeltaNet calls its chunked rule by this module name: the fp32 run's is fla's, on the
        # arguments fla's signature takes; the float64 twin's is HF's own torch rule.
        if query.dtype == torch.float64:
            assert query.device.type == "cpu", query.device
            ran["torch"] += 1
            return own(query, *args, **kwargs)
        ran["fla"] += 1
        return chunk_gated_delta_rule(query, *args, **{name: value for name, value in kwargs.items()
                                                       if name in accepted})

    modeling_qwen3_5.torch_chunk_gated_delta_rule = rule
    torch.set_num_threads(1)
    tokenizer, (upstream, _, _, model, exact) = AutoTokenizer.from_pretrained(BACKBONE), released()
    gpu, host, pad = torch.device("cuda"), torch.device("cpu"), tokenizer.pad_token_id
    model = model.to(gpu)
    stacked: dict[str, list[np.ndarray]] = {}
    for seed in seeds:
        records = [upstream.encode_record(tokenizer, as_upstream(request))
                   for request in drawn_requests(seed)]
        before = dict(ran)
        with torch.no_grad():
            reference = scored(model(upstream.collate_records(records, pad, gpu)))
        on_fla, between = ran["fla"] > before["fla"] and ran["torch"] == before["torch"], dict(ran)
        assert on_fla, f"seed {seed}'s fp32 run took the chunked rules {ran} from {before}: not fla's alone"
        with float64(), torch.no_grad():
            truth = scored(exact(widened(upstream.collate_records(records, pad, host))))
        on_torch = ran["torch"] > between["torch"] and ran["fla"] == between["fla"]
        assert on_torch, f"seed {seed}'s float64 twin took the chunked rules {ran} from {between}"
        answered = {**{f"input.{name}": value for name, value in laid(records, pad).items()},
                    "reference": reference, "truth": truth}
        for name, value in answered.items():
            stacked.setdefault(name, []).append(value)
    np.savez(out, allow_pickle=False, **{name: np.stack(values) for name, values in stacked.items()},
             seeds=np.asarray(seeds, np.int64), precision=upstream_precision(),
             device=torch.cuda.get_device_name())


def fla_parity() -> None:
    """`--parity-fla <fla python>`: the release where its Gated DeltaNet runs fla's rule, recorded over check
    1's seeds as parity_fla.npz's site `joint` (`record_case`). A verdict seed's draw is the inputs
    parity.npz's `joint` site recorded, which the test reads from there (`store_inputs=False`); a sizing
    draw's, which no test reads, is the fla run's own (as many as a sizing to `MOST_SEEDS` takes, unpaired:
    four times its count). The answers are `fla_answers`' in `<fla python>`, whose own layout of the verdict
    seeds' requests is held to parity.npz's inputs."""
    import subprocess
    import tempfile

    from recorded_references import provenance, record_case, save
    from reference_error import recording
    from reference_source import git_head

    from dew.parity import MOST_SEEDS, SIZING_FROM

    python, prefix = sys.argv[2], "joint.input."
    drawn = {name.removeprefix(prefix): value for name, value in recording(OUT / "parity.npz").items()
             if name.startswith(prefix)}
    count = len(drawn["tokens"])
    with tempfile.TemporaryDirectory() as scratch:
        written = Path(scratch) / "answers.npz"
        subprocess.run([python, str(Path(__file__).resolve()), "--fla-answers", str(written),
                        *map(str, (count, SIZING_FROM, 4 * MOST_SEEDS))],
                       check=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": os.pathsep.join(
                           [str(ROOT / "src"), str(ROOT / "tools")])})
        with np.load(written) as stored:
            answers = {name: stored[name] for name in stored.files}
    row = {int(seed): index for index, seed in enumerate(answers["seeds"])}
    for name, value in drawn.items():
        np.testing.assert_array_equal(answers[f"input.{name}"][:count], value,
                                      err_msg=f"the fla run laid out {name}")
    current = {}

    def draw(seed: int) -> dict[str, np.ndarray]:
        if seed not in row:
            raise IndexError(f"check 1 draws seed {seed}, which the fla run did not answer")
        current["seed"] = seed
        if seed < count:
            return {name: value[seed] for name, value in drawn.items()}
        return {name: answers[f"input.{name}"][row[seed]] for name in drawn}

    def evaluate(inputs):
        return ({"scores": answers["reference"][row[current["seed"]]]},
                {"scores": answers["truth"][row[current["seed"]]]})

    recorded = record_case("joint", draw, evaluate, store_inputs=False)
    source = json.loads((OUT / "source.json").read_text())
    recorded["provenance"] = provenance(
        f"{source['repo']}@{source['revision']}", git_head(ROOT), str(answers["device"]),
        "PYTHONPATH=src:tools python tools/joint_checkpoint_reference.py --parity-fla <fla python>",
        backbone=BACKBONE.relative_to(ROOT).as_posix(), precision=str(answers["precision"]),
        truth="the release's float64 twin on the host, on its own torch rule")
    save(OUT / "parity_fla.npz", recorded, reference=f"https://huggingface.co/{source['repo']}",
         license="apache-2.0")


def upstream_precision() -> str:
    """What a recording of fla's run records of its matmuls (`recorded_matmuls`), fla's two triangular
    solves among them, under `UPSTREAM_DEFAULT`, the mark of an upstream at its own default precision."""
    from fla.ops.gated_delta_rule import chunk_fwd
    from fla.ops.utils.solve_tril import FLA_TRIL_PRECISION

    from _dew_torch.precision import UPSTREAM_DEFAULT, recorded_matmuls

    solve = chunk_fwd.SOLVE_TRIL_DOT_PRECISION
    modes = recorded_matmuls(FLA_TRIL_PRECISION=FLA_TRIL_PRECISION,
                             **{"the intra-chunk solve": str(getattr(solve, "value", solve))})
    return f"{UPSTREAM_DEFAULT}: {modes}"


def released():
    """The release read from OUT over its backbone: the release's module, the backbone, the joint head, the
    model they make and its float64 twin (`joint_twin`)."""
    from safetensors.torch import load_file
    from transformers import Qwen3_5ForConditionalGeneration

    upstream, model_class = upstream_module()
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(BACKBONE, dtype=torch.float32,
                                                               attn_implementation="eager").eval()
    head_config = json.loads((OUT / "joint_head_config.json").read_text())
    head = upstream.JointSchemaHead(**head_config).eval()
    head.load_state_dict(load_file(OUT / "joint_head.safetensors"), strict=True)
    return (upstream, backbone, head, model_class(backbone, head).eval(),
            joint_twin(model_class, upstream, backbone, head, head_config))


def widened(batch: dict) -> dict:
    """A collated batch as the float64 twin reads it: its media's floating tensors in float64."""
    return {**batch, "media": {key: value.double() if value.is_floating_point() else value
                               for key, value in batch["media"].items()}}


ROWS, QUESTIONS, OPTIONS, WIDTH = 2, 3, 5, 1536
"""A parity seed's requests, the most questions a request asks and options a question offers, and the
tokens a laid-out request is padded to."""
PICTURES, SIDE = 2, 64
"""The most pictures a joint_images request carries, and their side in pixels."""
WORDS = ("refund", "charged", "twice", "outage", "login", "invoice", "urgent", "cancel", "upgrade", "late",
         "broken", "café", "plan", "renewal", "shipping", "password")
NAMES = ("billing", "technical", "sales", "legal", "security", "account", "other")


def drawn_requests(seed: int) -> list[dict]:
    """Seed `seed`'s wire requests: a plain or structured state, and one to `QUESTIONS` questions, each a
    noul, a score of two to `OPTIONS` levels or a choice of one to `OPTIONS` options, its criteria a list
    or a mapping to their descriptions."""
    rng = np.random.default_rng(seed)

    def text(low: int, high: int) -> str:
        return " ".join(rng.choice(WORDS, int(rng.integers(low, high))).tolist())

    def question(kind: str) -> dict:
        if kind == "noul":
            return {"type": "noul", "instructions": text(3, 7)}
        if kind == "score":
            return {"type": "score", "instructions": text(3, 7),
                    "criteria": [text(1, 3) for _ in range(int(rng.integers(2, OPTIONS + 1)))]}
        names = rng.choice(NAMES, int(rng.integers(1, OPTIONS + 1)), replace=False).tolist()
        return {"type": "choice", "instructions": text(3, 7),
                "criteria": {name: text(1, 3) for name in names} if rng.random() < 0.5 else names}

    requests = []
    for _ in range(ROWS):
        state = (text(3, 16) if rng.random() < 0.5 else
                 {"event": text(2, 5), "notes": [text(1, 4) for _ in range(int(rng.integers(1, 3)))]})
        kinds = rng.choice(("noul", "choice", "score"), int(rng.integers(1, QUESTIONS + 1)))
        requests.append({"state": state, "questions": {f"q{index}": question(str(kind))
                                                       for index, kind in enumerate(kinds)}})
    return requests


def drawn_pictures(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Seed `seed`'s pictures `[ROWS, PICTURES, SIDE, SIDE, 3]` and how many of them each request carries."""
    rng = np.random.default_rng((seed, 1))
    return (rng.integers(0, 256, (ROWS, PICTURES, SIDE, SIDE, 3), np.uint8),
            rng.integers(1, PICTURES + 1, ROWS).astype(np.int32))


def laid(encoded, pad: int) -> dict[str, np.ndarray]:
    """The release's layout of a seed's encoded requests as the harness reads it: the tokens padded to
    `WIDTH`, their counts, and each question's span and its options' spans, `options` marking the real
    ones."""
    tokens = np.full((ROWS, WIDTH), pad, np.int32)
    options = np.zeros((ROWS, QUESTIONS, OPTIONS), bool)
    spans = np.zeros((ROWS, QUESTIONS, OPTIONS, 2), np.int32)
    question_spans = np.zeros((ROWS, QUESTIONS, 2), np.int32)
    for row, record in enumerate(encoded):
        if len(record.input_ids) > WIDTH:
            raise ValueError(f"a drawn request lays out {len(record.input_ids)} tokens, over {WIDTH}")
        tokens[row, :len(record.input_ids)] = record.input_ids
        for index, question in enumerate(record.questions):
            question_spans[row, index] = question.question_span
            for option, span in enumerate(question.option_spans):
                spans[row, index, option] = span
                options[row, index, option] = True
    return {"tokens": tokens, "lengths": np.asarray([len(record.input_ids) for record in encoded], np.int32),
            "options": options, "spans": spans, "question_spans": question_spans}


def scored(found) -> np.ndarray:
    """The release's per-request, per-question option logits as `[ROWS, QUESTIONS, OPTIONS]`, 0 past a
    question's options and its request's questions, which `laid`'s `options` leaves out."""
    scores = np.zeros((ROWS, QUESTIONS, OPTIONS))
    for row, questions in enumerate(found):
        for index, logits in enumerate(questions):
            scores[row, index, :logits.shape[0]] = logits.double().cpu().numpy()
    return scores


def parity() -> None:
    from PIL import Image
    from recorded_references import provenance, record_case, save
    from reference_releases import require
    from reference_source import git_head
    from transformers import AutoProcessor

    from _dew_torch.precision import float64

    require("transformers")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    processor, (upstream, backbone, head, model, exact) = AutoProcessor.from_pretrained(BACKBONE), released()
    tokenizer, pad = processor.tokenizer, processor.tokenizer.pad_token_id
    table = backbone.lm_head.weight
    with float64():
        exact_table = exact.language_model.get_output_embeddings().weight
    cpu = torch.device("cpu")
    # The seed's encoded requests, which `draw` lays out and its site's `evaluate` runs.
    held: dict[str, list] = {}

    def encoded(seed: int, *, pictures: bool) -> list:
        requests = [as_upstream(request) for request in drawn_requests(seed)]
        if not pictures:
            return [upstream.encode_record(tokenizer, request) for request in requests]
        images, counts = drawn_pictures(seed)
        return [upstream.encode_record(tokenizer, {**request, "images": [
            Image.fromarray(picture) for picture in images[row, :counts[row]]]}, processor=processor)
                for row, request in enumerate(requests)]

    def whole(*, pictures: bool):
        def draw(seed: int) -> dict[str, np.ndarray]:
            held["records"] = encoded(seed, pictures=pictures)
            inputs = laid(held["records"], pad)
            if pictures:
                inputs["images"], inputs["image_counts"] = drawn_pictures(seed)
            return inputs

        def evaluate(inputs):
            batch = upstream.collate_records(held["records"], pad, cpu)
            with torch.no_grad():
                found = model(batch)
            with float64(), torch.no_grad():
                truth = exact(widened(batch))
            return {"scores": scored(found)}, {"scores": scored(truth)}
        return draw, evaluate

    def head_draw(seed: int) -> dict[str, np.ndarray]:
        held["records"] = encoded(seed, pictures=False)
        inputs = laid(held["records"], pad)
        batch = upstream.collate_records(held["records"], pad, cpu)
        with torch.no_grad():
            hidden = backbone.model.language_model(input_ids=batch["input_ids"],
                                                   attention_mask=batch["attention_mask"],
                                                   use_cache=False).last_hidden_state
        states = np.zeros((ROWS, WIDTH, hidden.shape[-1]), np.float32)
        states[:, :hidden.shape[1]] = hidden.numpy()
        return {**inputs, "states": states}

    def head_evaluate(inputs):
        batch = upstream.collate_records(held["records"], pad, cpu)
        hidden = torch.from_numpy(inputs["states"][:, :batch["input_ids"].shape[1]])
        with torch.no_grad():
            found = head(hidden, batch["input_ids"], batch["attention_mask"], batch["records"], table)
        with float64(), torch.no_grad():
            truth = exact.head(hidden.double(), batch["input_ids"], batch["attention_mask"], batch["records"],
                               exact_table)
        return {"scores": scored(found)}, {"scores": scored(truth)}

    recorded = {}
    for site, (draw, evaluate) in {"joint": whole(pictures=False), "joint_head": (head_draw, head_evaluate),
                                   "joint_images": whole(pictures=True)}.items():
        recorded.update(record_case(site, draw, evaluate))
    seeds = max(len(value) for name, value in recorded.items() if name.endswith(".input.tokens"))
    source = json.loads((OUT / "source.json").read_text())
    recorded["provenance"] = provenance(
        f"{source['repo']}@{source['revision']}", git_head(ROOT), "cpu",
        "PYTHONPATH=src:tools python tools/joint_checkpoint_reference.py --parity",
        backbone=BACKBONE.relative_to(ROOT).as_posix())
    save(OUT / "parity.npz", recorded, reference=f"https://huggingface.co/{source['repo']}",
         license="apache-2.0")
    (OUT / "requests.json").write_text(json.dumps([drawn_requests(seed) for seed in range(seeds)],
                                                  ensure_ascii=False) + "\n")


if __name__ == "__main__":
    {"--parity": parity, "--parity-fla": fla_parity, "--fla-answers": fla_answers}.get(
        next(iter(sys.argv[1:]), ""), main)()
