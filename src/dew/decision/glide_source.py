"""fastino GLiDE's decision release: a native decoder beside `decision_config.json`, its readout's codes,
attention, pooling, prompt and recurrence, and `readout.safetensors`, the codes' rows (fastino/GLiDE-9B at
ab54df5acba0eebf7df45560ffdaacd64e32df3b, its glide/model.py, prompt.py and recurrent.py the release's
engine, read as its semantics)."""

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path

from flax import linen as nn

from dew import _records
from dew.data.text import HFTokenizer
from dew.interop.composite import CompositeSource, HeadComponent, NativeComponent, SourceKind
from dew.interop.pretrained import Pretrained
from dew.registry import dtype_name, import_path

from .calibration import Calibration, Temperatures
from .head import CodeReadout, Head
from .layout import Framing, Instructions, Labels, OptionLines, SegmentLayout, State, Text
from .model import DecisionModel
from .sources import PretrainedDecision, head_axes

DECISION_CONFIG = "decision_config.json"
READOUT = "readout.safetensors"
FORMAT_VERSION = 1
PROMPT_FORMAT = "quick-empty-think-medium-v1"
"""The one prompt the release's engine writes (glide/prompt.py `Prompter`), as its config names it."""
WINDOW = 40000
"""The tokens a prompt holds at most (glide/model.py `DEFAULT_MAX_LEN`)."""
BODY_TAIL = "\n\nThink it through briefly, then answer with the option letter only."
ANSWER = "\n</think>\n\nAnswer: ("
"""The assistant's turn past its opened thought: the empty thought closed, and the answer's cue, whose
last token the readout reads (glide/prompt.py `Prompter.post`)."""
_PATHS = {"weight": ("rows",)}


def _path(name: str) -> tuple[str, ...] | None:
    return _PATHS.get(name)


@dataclasses.dataclass(frozen=True)
class DecisionConfig:
    """A GLiDE release's `decision_config.json`, as its engine reads it: its codes and their token ids,
    in the readout's row order; its temperature; and its recurrence (`midloop`) as Dew's loop record
    (`Loop`), None where it runs each layer once. Its attention (`noncausal_full_attention`: full
    attention reads the whole row both ways, the linear-attention layers their causal recurrence), its
    pooling (`last`: the final token's state) and its prompt (`PROMPT_FORMAT`) are the engine's one
    each, any other refused; a field the engine reads none of (its name, a block's `a` and `b` beside
    `blocks`, `gamma`) is read as it reads it, not at all."""

    codes: tuple[str, ...]
    token_ids: tuple[int, ...]
    temperature: float = 1.0
    loop: Mapping[str, object] | None = None

    @classmethod
    def read(cls, fields: Mapping[str, object]) -> "DecisionConfig":
        stated = {"format_version": FORMAT_VERSION, "attention_mode": "noncausal_full_attention",
                  "pooling": "last", "prompt_format": PROMPT_FORMAT}
        for name, value in stated.items():
            if fields.get(name) != value:
                raise ValueError(f"{DECISION_CONFIG}'s {name} is {fields.get(name)!r}; the release's engine "
                                 f"reads {value!r} alone")
        if "loop" in fields:
            raise ValueError(f"{DECISION_CONFIG}'s 'loop' is no recurrence the release's engine runs")
        codes = _records.strings(fields["codes"], "codes")
        ids = _records.integers(fields["token_ids"], "token_ids")
        if len(codes) != len(ids) or len(set(codes)) != len(codes) or len(set(ids)) != len(ids):
            raise ValueError(f"{DECISION_CONFIG} pairs each of its codes with a token id of its own")
        temperature = float(_records.number(fields.get("temperature", 1.0), "temperature"))
        if temperature <= 0:
            raise ValueError(f"a release's temperature divides its logits, so it is positive, got "
                             f"{temperature}")
        midloop = fields.get("midloop")
        return cls(codes, ids, temperature,
                   None if midloop is None else _loop(_records.record(midloop, "midloop")))


def _loop(midloop: Mapping[str, object]) -> Mapping[str, object] | None:
    """The release's `midloop` as Dew's loop record, None where it runs each layer once: its damped Euler
    passes (`Loop.euler`, the first among them; no step norm), each of its blocks of inclusive layers
    `[a, b]` once as Dew's `[a, b + 1)`, in the order the engine runs them, by their last layer
    (glide/recurrent.py `resolve`). Another strategy, a gated or low-rank recurrence, is refused."""
    if midloop.get("strategy", "euler") != "euler" or midloop.get("conv", "A") != "A":
        raise ValueError(f"the release's recurrence is {dict(midloop)}; its engine runs strategy 'euler' "
                         "with conv 'A' alone")
    if _records.integer(midloop.get("n_gate") or 0, "n_gate") or _records.integer(
            midloop.get("n_lora") or 0, "n_lora"):
        raise ValueError("the release's engine runs the parameter-free recurrence alone "
                         "(n_gate = n_lora = 0)")
    passes = _records.integer(midloop.get("passes") or 1, "passes")
    stated = midloop.get("blocks") or [[midloop["a"], midloop["b"]]]
    inclusive = sorted((tuple(_records.integers(block, "midloop.blocks")) for block in
                        _records.listed(stated, "midloop.blocks", read=lambda value, _: value,
                                        what="a list of [first, last] layers")), key=lambda block: block[1])
    if passes < 1 or any(len(block) != 2 or not 0 <= block[0] <= block[1] for block in inclusive):
        raise ValueError(f"the release's recurrence runs at least one pass over blocks [first, last], got "
                         f"{passes} over {inclusive}")
    if passes == 1:
        return None
    return {"steps": passes, "blocks": [[first, last + 1] for first, last in inclusive], "euler": True,
            "step_norm": False}


def layout(labels: Labels, prefill: str, *, max_len: int = WINDOW) -> SegmentLayout:
    """The release's prompt (glide/prompt.py `Prompter`): the user's turn alone (an empty system message
    renders nothing at this effort), `Context:` and the state (JSON where not text), the question's
    instructions (an object a `key: value` line each), its options a `({code}) {key}: {description}` line
    each (`({code}) {key}` where the description is the key, or a choice's none; a noul's `true` and
    `false`, Yes and No where its criteria give none or a falsy one; a score's levels from 0; a noul's and
    a score's descriptions Python's `str` of them, a choice's JSON where not text), the last stripped of
    trailing whitespace, and the instruction to answer; its thought opened by the template
    and closed empty (`prefill`), the answer's cue last, its final token the state the readout reads. Every
    token of the row reads every other: the full-attention layers read it whole both ways
    (`SegmentLayout.split` "whole"), as the engine's mask holds every non-pad token."""
    return SegmentLayout.state_first_row(
        max_len=max_len, labels=labels, unit="whole", blocks=True, split="whole",
        framing=Framing(system="", prefill=prefill, thinking=True, options={"reasoning_effort": "medium"}),
        segments=(Text("Context:\n"), State(render="json", keep="all"), Text("\n\nQuestion: "),
                  Instructions({"choice": "{}", "noul": "{}", "score": "{}"}, render="fields"),
                  Text("\n\nOptions:\n"),
                  OptionLines(line="({label}) {name}: {text}", bare="({label}) {name}", render="plain",
                              level="{}", noul=("true", "false"), criteria={"true": "Yes", "false": "No"},
                              exact=True, kind_render={"noul": "text", "score": "text"},
                              falsy_criteria=True, rstrip=True),
                  Text(BODY_TAIL)))


def prefill(tokenizer: HFTokenizer) -> str:
    """The assistant's turn the release's engine writes past the template's generation prompt: a thought
    opened where the template's prompt does not end in one and the vocabulary holds `<think>`
    (glide/prompt.py `Prompter._opener`), then the empty thought closed and the cue (`ANSWER`)."""
    _, after = Framing(system="", prefill="", thinking=True,
                       options={"reasoning_effort": "medium"}).around(tokenizer)
    opened = after.rstrip().endswith("<think>") or "<think>" not in tokenizer.tokenizer.get_vocab()
    return ("" if opened else "<think>\n") + ANSWER


@dataclasses.dataclass(frozen=True)
class CodeHeadSource(HeadComponent):
    """The release's readout, its codes' rows over the backbone's final states (`CodeReadout`)."""

    def axes(self, head: nn.Module, backbone: Pretrained) -> dict[tuple[str, ...], tuple[str | None, ...]]:
        return head_axes(head, backbone)

    def build(self, backbone: Pretrained | None, dtype: str, *,
              shapes: Mapping[str, tuple[int, ...]] | None) -> Head:
        if backbone is None:
            raise ValueError("a GLiDE readout reads its native backbone's final states")
        width, compute = DecisionModel.head_size(backbone.model)
        held = _records.record(self.record, "head")
        fields = _records.record(held["fields"], "head.fields")
        codes = len(_records.integers(fields["label_ids"], "label_ids"))
        if shapes is not None and shapes != {"weight": (codes, width)}:
            raise ValueError(f"{READOUT} holds one `weight` of [{codes}, {width}], its codes' rows over the "
                             f"backbone's states, got {dict(shapes)}")
        return Head.from_record(_records.json_value({**held, "fields": {
            **fields, "dtype": None if compute is None else dtype_name(compute)}}, "head"), width)


class GlideSource(SourceKind):
    """A GLiDE release: `decision_config.json` (`format_version` 1) and `readout.safetensors` beside a
    native decoder whose checkpoint keeps no vocabulary head, read as a decision bundle: its decoder as its
    family reads it, keeping no head and no prediction depth, its full attention reading each row whole
    both ways and its recurrence its loop (`modeling_overrides`); its readout's rows (`CodeReadout`) under
    its codes, which its tokenizer writes as their own token ids; its prompt (`layout`) and its
    temperature. A save of it is refused: no release format holds its readout yet."""

    @staticmethod
    def describe(directory: Path, overrides: Mapping[str, object] | None = None) -> CompositeSource | None:
        path = directory / DECISION_CONFIG
        # Its sidecar and config alone: a load's first snapshot holds no weights, which its readout's
        # (`weight_file`) and its decoder's own fetch read once it is recognized.
        if not path.is_file() or not (directory / "config.json").is_file():
            return None
        read = DecisionConfig.read(_records.record(json.loads(path.read_text()), DECISION_CONFIG))
        config = _records.record(json.loads((directory / "config.json").read_text()), "config.json")
        if "modeling_overrides" in config:
            raise ValueError("a GLiDE release states its decoder's attention, loop and head in "
                             f"{DECISION_CONFIG}, and its config.json states modeling_overrides too")
        native = {"attention": {"full_attention": "block_bidirectional"}, "head": "none",
                  **({} if read.loop is None else {"loop": read.loop})}
        tokenizer = HFTokenizer(str(directory), local_files_only=True)
        labels = Labels(variants=("{}",), names=read.codes)
        if labels.ids(tokenizer, len(read.codes)) != tuple((token,) for token in read.token_ids):
            raise ValueError(f"{DECISION_CONFIG}'s codes are not its tokenizer's tokens of their ids")
        head = CodeHeadSource({"class": import_path(CodeReadout),
                               "fields": {"label_ids": list(read.token_ids)}},
                              _path, weight_file=READOUT)
        # The release's temperature as its engine applies it, held within no narrower bounds.
        temperatures = Temperatures(default=read.temperature,
                                    lowest=min(Temperatures.lowest, read.temperature),
                                    highest=max(Temperatures.highest, read.temperature))
        # The engine reads the trunk's final states alone (glide/model.py `Qwen3_5TextModel`): no
        # prediction depth, which the release's config may count and its checkpoint holds none of.
        decoder = {**config, "mtp_num_hidden_layers": 0, "modeling_overrides": native}
        return CompositeSource(NativeComponent(decoder), head,
                               PretrainedDecision.from_components, "",
                               {"layout": layout(labels, prefill(tokenizer)),
                                "calibration": Calibration(temperatures), "strict_specials": False})
