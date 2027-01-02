"""fastino GLiDE's decision release: a native decoder beside `decision_config.json`, its readout's codes,
attention, pooling, prompt and recurrence, and `readout.safetensors`, the codes' rows (fastino/GLiDE-9B at
ab54df5acba0eebf7df45560ffdaacd64e32df3b, its glide/model.py, prompt.py and recurrent.py the release's
engine, read as its semantics)."""

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from dew import _records
from dew.data.text import HFTokenizer
from dew.interop.composite import CompositeSource, NativeComponent, SourceKind
from dew.registry import import_path

from .calibration import Calibration, Temperatures
from .head import CodeReadout
from .layout import Framing, Instructions, Labels, OptionLines, SegmentLayout, State, Text
from .sources import DecisionHeadSource, PretrainedDecision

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
_PATHS = {"weight": ("rows",), "readout": ("rows",)}
"""The readout's rows, under either name a release stores them by."""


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
    inclusive = _records.listed(stated, "midloop.blocks", read=_records.integers,
                               what="a list of [first, last] layers")
    if passes < 1 or any(len(block) != 2 or not 0 <= block[0] <= block[1] for block in inclusive):
        raise ValueError(f"the release's recurrence runs at least one pass over blocks [first, last], got "
                         f"{passes} over {inclusive}")
    if passes == 1:
        return None
    return {"steps": passes, "blocks": [[a, b + 1] for a, b in sorted(inclusive, key=lambda pair: pair[1])],
            "euler": True, "step_norm": False}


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


def _code_rows(fields: Mapping[str, object], width: int, shapes: Mapping[str, tuple[int, ...]] | None
               ) -> None:
    codes = len(_records.integers(fields["label_ids"], "label_ids"))
    if shapes is not None and shapes not in ({name: (codes, width)} for name in _PATHS):
        raise ValueError(f"{READOUT} holds one weight of [{codes}, {width}], got {dict(shapes)}")


class GlideSource(SourceKind):
    """A GLiDE release: `decision_config.json` (`format_version` 1) and `readout.safetensors` beside a
    native decoder whose checkpoint keeps no vocabulary head, read as a decision bundle (`readout_release`):
    its prompt (`layout`) and its temperature. A sidecar naming another format (a `format_id`,
    `dew.decision.mobius_source`) is no GLiDE release's. A save of it is refused: no release format holds
    its readout yet."""

    @staticmethod
    def describe(directory: Path, overrides: Mapping[str, object] | None = None) -> CompositeSource | None:
        path = directory / DECISION_CONFIG
        # Its sidecar and config alone: a load's first snapshot holds no weights, which its readout's
        # (`weight_file`) and its decoder's own fetch read once it is recognized.
        if not path.is_file() or not (directory / "config.json").is_file():
            return None
        fields = _records.record(json.loads(path.read_text()), DECISION_CONFIG)
        if "format_id" in fields:
            return None
        read = DecisionConfig.read(fields)
        # The release's temperature as its engine applies it, held within no narrower bounds.
        temperatures = Temperatures(default=read.temperature,
                                    lowest=min(Temperatures.lowest, read.temperature),
                                    highest=max(Temperatures.highest, read.temperature))
        return readout_release(directory, read.codes, read.token_ids, read.loop, temperatures,
                               lambda labels, tokenizer: layout(labels, prefill(tokenizer)))


def readout_release(directory: Path, codes: Sequence[str], token_ids: Sequence[int],
                    loop: Mapping[str, object] | None, temperatures: Temperatures,
                    laid: Callable[[Labels, HFTokenizer], SegmentLayout]) -> CompositeSource:
    """A decision release of a native decoder and a readout of its `codes` beside it (`READOUT`, their rows,
    `CodeReadout`), read as a decision bundle: its decoder as its family reads it, a media wrapper's language
    model alone (`NativeComponent.text_only`), keeping no head and no prediction depth (the trunk's final
    states alone, which the release's config may count depths beside and its checkpoint holds none of), its
    full attention reading each row whole both ways and its recurrence its `loop` (`modeling_overrides`);
    its codes its tokenizer's own tokens of `token_ids`, its prompt `laid` over their labels, and its
    `temperatures`."""
    config = _records.record(json.loads((directory / "config.json").read_text()), "config.json")
    if "modeling_overrides" in config:
        raise ValueError(f"a decision release states its decoder's attention, loop and head in "
                         f"{DECISION_CONFIG}, and its config.json states modeling_overrides too")
    native = {"attention": {"full_attention": "block_bidirectional"}, "head": "none",
              **({} if loop is None else {"loop": loop})}
    tokenizer = HFTokenizer(str(directory), local_files_only=True)
    labels = Labels(variants=("{}",), names=tuple(codes))
    if labels.ids(tokenizer, len(codes)) != tuple((token,) for token in token_ids):
        raise ValueError(f"{DECISION_CONFIG}'s codes are not its tokenizer's tokens of their ids")
    head = DecisionHeadSource({"class": import_path(CodeReadout), "fields": {"label_ids": list(token_ids)}},
                              _PATHS.get, weight_file=READOUT, bind_shapes=_code_rows)
    # A media wrapper's decoder under its text_config, its language model taken alone.
    held = config.get("text_config")
    wrapped = isinstance(held, Mapping)
    text = {**(held if isinstance(held, Mapping) else config), "mtp_num_hidden_layers": 0,
            "modeling_overrides": native}
    return CompositeSource(NativeComponent({**config, "text_config": text} if wrapped else text,
                                           text_only=wrapped),
                           head, PretrainedDecision, PretrainedDecision.from_components, "",
                           {"layout": laid(labels, tokenizer), "calibration": Calibration(temperatures),
                            "strict_specials": False})
