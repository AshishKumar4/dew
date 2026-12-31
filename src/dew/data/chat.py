"""Supervised fine-tuning data: conversations with a role on every token.

The sft preset (`dew.data.presets.sft`) reads conversations from any store, a parquet file, a JSONL
file or a Hub dataset among them, and renders each with the tokenizer's chat template
(`template`). Every token gets the role of the message that wrote it, so
`LMObjective` with `loss_role=Role.ASSISTANT` trains on assistant tokens
only.

The rendered conversations are packed by the token pipeline's plan over
the whole corpus (`dew.data.packing.plan_windows`), with `text_roles` as
one more per-token field. Each batch holds `text` and `text_roles`,
aligned, and the windows' documents as `text_coordinates`. The training
stream's position is a global window count, so a run can resume on any
number of processes.

Block diffusion reads a prompt and the canvases after it instead, so its
canvas preset (`dew.data.presets.canvas`) lays each assistant turn out as a row of its own,
unpacked: the conversation before the turn, then the turn on whole canvases.

A `Message` holds the fields the Hugging Face chat-template contract reads:
a role; content that is a string, a list of typed parts, or nothing; an
assistant's `tool_calls`; a tool response's `tool_call_id` and `name`; and
any further keys the template wants, such as `reasoning_content` or
`thinking`, unchanged. A `Conversation` adds the `tools` schemas that the
template renders into its system block. The stored messages keep their typed
content. When a text tokenizer renders them, each message's text parts are
joined into one string, and any other part type is refused because it needs
a processor. Tool-call fields and message metadata reach the template
unchanged.
"""

from __future__ import annotations

import bisect
import dataclasses
import functools
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Literal

import grain.python as grain
import numpy as np
from jinja2 import TemplateError

from dew._records import JSON
from dew.data.facts import removed, unshaped
from dew.data.text import HFTokenizer, SavedTokenizer, tokenizer_name
from dew.data.tokens import common_prefix

if TYPE_CHECKING:
    from transformers import BatchEncoding, PreTrainedTokenizerBase

    from dew.batch import Batch
    from dew.data.steps.text import LengthPolicy

ROLES_KEY = "text_roles"
"""Batch key the chat pipeline packs `[B, seq_len + 1]` int8 roles under."""


class Role(int, Enum):
    """Who wrote a token of a rendered conversation.

    The values are what the `text_roles` column stores. 0 marks padding, and
    every other value is the role of the message whose span contains the
    token. An assistant turn's opening header is in no span, so it reads as
    padding and only the completion counts as assistant tokens. `DEVELOPER`
    is the Harmony instruction role. A template that does not know it renders
    the message to no tokens, and the renderer refuses that.
    """

    PAD = 0
    SYSTEM = 1
    USER = 2
    ASSISTANT = 3
    TOOL = 4
    DEVELOPER = 5

    def setting_record(self) -> int:
        """The role as an objective's training record states it (`dew._records.RecordedSetting`): the value
        its `text_roles` column stores."""
        return int(self)


def _role(raw: object, where: str) -> Role:
    if not isinstance(raw, str):
        raise ValueError(f"{where}: a message names its role as a string, got {raw!r}")
    try:
        role = Role[raw.upper()]
    except KeyError:
        role = Role.PAD
    if role is Role.PAD:
        names = ", ".join(member.name.lower() for member in Role if member is not Role.PAD)
        raise ValueError(f"{where}: unknown role {raw!r}; the roles are {names}")
    return role


_KINDS = {str: "a string", Mapping: "an object"}
"""What a message's field is said to be where it is something else (`_typed`)."""


def _typed[T](raw: object, kind: type[T], name: str, where: str) -> T:
    """`raw`, a message's field `name`, as the `kind` it has to be, or refused at `where`."""
    if not isinstance(raw, kind):
        raise ValueError(f"{where}: {name} is {_KINDS[kind]}, got {raw!r}")
    return raw


def _records(raw: object, name: str, where: str) -> list[Mapping[str, object]]:
    """`raw` as a list of objects, parsing it first when it is JSON text.

    Parquet carries a structured column as JSON text when its schema varies
    across rows. Every array this file reads is an array of objects, messages,
    content parts, tool calls and tool schemas alike, so the entries are
    narrowed here and the readers below take a record rather than an unknown.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: {name} is not JSON: {exc}") from None
    if not isinstance(raw, list):
        raise ValueError(f"{where}: {name} is a list, got {raw!r}")
    return [_typed(entry, Mapping, f"an entry of {name}", where) for entry in raw]


@dataclasses.dataclass(frozen=True)
class ContentPart:
    """One typed block of a message's content.

    `type` names the kind of block, and `fields` holds the block's other keys
    as they were: `text` for a text block, or a url or a path for media.
    Rendering with a text tokenizer accepts only text parts, but media parts
    are kept in the stored conversation.
    """

    type: str
    fields: Mapping[str, object]

    @classmethod
    def parse(cls, part: Mapping[str, object], where: str) -> ContentPart:
        kind = _typed(part.get("type"), str, "a content part's type", where)
        fields = {key: value for key, value in part.items() if key != "type"}
        if kind == "text":
            _typed(fields.get("text"), str, "a text part's text", where)
        return cls(kind, fields)

    def as_template(self) -> Mapping[str, object]:
        return {"type": self.type, **self.fields}

    @property
    def needs_processor(self) -> bool:
        """Whether this part needs processing beyond a text tokenizer."""
        return self.type != "text"


@dataclasses.dataclass(frozen=True)
class ToolCall:
    """One function call that an assistant message requests.

    `arguments` is the parsed object. A source may store it as a JSON string,
    because parquet cannot hold a struct whose fields differ from call to
    call, while the Hugging Face contract gives templates a mapping. So a
    string is parsed here, and one that is not a JSON object raises
    `ValueError`. `id` matches the call to its response's `tool_call_id`, for
    templates that use ids. `type` is `"function"`, as the contract defines
    it. A source may write the call flat (`{name, arguments}`) or nested
    under `function`; both parse to the same call.
    """

    name: str
    arguments: Mapping[str, object]
    id: str | None = None
    type: str = "function"

    @classmethod
    def parse(cls, call: Mapping[str, object], where: str) -> ToolCall:
        outer = {key: value for key, value in call.items() if value is not None}
        function = outer.pop("function", None)
        if function is not None:
            body = dict(_typed(function, Mapping, "a tool call's function", where))
            body = {key: value for key, value in body.items() if value is not None}
        else:
            body = {key: outer.pop(key) for key in ("name", "arguments") if key in outer}
        kind = outer.pop("type", "function")
        call_id = outer.pop("id", None)
        if outer:
            raise ValueError(
                f"{where}: a tool call carries id, type and function; "
                f"unknown fields {sorted(outer)}")
        name = _typed(body.pop("name", None), str, "a tool call's name", where)
        arguments = body.pop("arguments", None)
        if body:
            raise ValueError(
                f"{where}: a tool call's function carries name and arguments; "
                f"unknown fields {sorted(body)}")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{where}: tool call {name!r} has arguments that are not JSON: "
                    f"{exc}") from None
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            raise ValueError(
                f"{where}: tool call {name!r} has arguments that are not an "
                f"object, got {arguments!r}")
        return cls(
            name, dict(arguments),
            None if call_id is None else _typed(call_id, str, "a tool call's id", where),
            _typed(kind, str, "a tool call's type", where))

    def as_template(self) -> Mapping[str, object]:
        call: dict[str, object] = {
            "type": self.type,
            "function": {"name": self.name, "arguments": dict(self.arguments)},
        }
        if self.id is not None:
            call["id"] = self.id
        return call


@dataclasses.dataclass(frozen=True)
class Message:
    """One turn of a conversation, in the shape the chat template reads.

    `content` is the text, the typed parts, or None when the turn consists
    only of tool calls. None is passed to the template as None, which is how
    tool loops send such a turn. `tool_calls` belong to assistant turns and
    `tool_call_id` to tool responses, and `parse` refuses either on any other
    role. `name` is the function a tool response answers, or a participant's
    name on other roles. `extra` holds every other key unchanged, so keys
    such as `reasoning_content` or `thinking` reach the templates that read
    them. An optional key whose value is None counts as absent, because that
    is how parquet stores a field a row does not have.
    """

    role: Role
    content: str | tuple[ContentPart, ...] | None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None
    extra: Mapping[str, object] = dataclasses.field(default_factory=dict)

    @classmethod
    def parse(cls, message: Mapping[str, object], where: str) -> Message:
        role = _role(message.get("role"), where)
        content = message.get("content")
        if isinstance(content, str) or content is None:
            parts = content
        else:
            parts = tuple(ContentPart.parse(part, where)
                          for part in _records(content, "content", where))
        calls = message.get("tool_calls")
        if calls is not None and role is not Role.ASSISTANT:
            raise ValueError(
                f"{where}: only an assistant message calls tools, "
                f"this one is {role.name.lower()}")
        tool_calls = () if calls is None else tuple(
            ToolCall.parse(call, where) for call in _records(calls, "tool_calls", where))
        call_id = message.get("tool_call_id")
        if call_id is not None and role is not Role.TOOL:
            raise ValueError(
                f"{where}: only a tool response carries tool_call_id, "
                f"this one is {role.name.lower()}")
        name = message.get("name")
        extra = {key: value for key, value in message.items()
                 if key not in RESERVED and value is not None}
        return cls(
            role, parts, tool_calls,
            None if call_id is None else _typed(call_id, str, "tool_call_id", where),
            None if name is None else _typed(name, str, "name", where),
            extra)

    def as_template(self) -> Mapping[str, object]:
        """Return the message as the Hugging Face template dict, with its
        content parts and metadata.

        `Conversation.text_rows` converts these dicts for text tokenizers.
        """
        if isinstance(self.content, tuple):
            content: object = [part.as_template() for part in self.content]
        else:
            content = self.content
        row: dict[str, object] = {"role": self.role.name.lower(), "content": content}
        if self.tool_calls:
            row["tool_calls"] = [call.as_template() for call in self.tool_calls]
        if self.tool_call_id is not None:
            row["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            row["name"] = self.name
        row.update(self.extra)
        return row


RESERVED = tuple(field.name for field in dataclasses.fields(Message) if field.name != "extra")
"""The message keys the boundary types (`Message`'s fields); every other key rides in `extra`."""


@dataclasses.dataclass(frozen=True)
class Conversation:
    """The messages of one row and the tool schemas its template renders.

    `tools` are the JSON schemas `apply_chat_template` takes; a source may
    hold them as a JSON string. With none, the template renders its plain
    system block.
    """

    messages: tuple[Message, ...]
    tools: tuple[Mapping[str, object], ...] = ()

    @classmethod
    def parse(cls, messages: object, tools: object = None,
              where: str = "conversation") -> Conversation:
        """Parse one row's messages and tool schemas as a parquet column
        stores them.

        Each is a list or, when the column's schema varies across rows, the
        JSON text of one. A malformed row or an empty conversation raises
        `ValueError`.
        """
        if not isinstance(messages, (str, list)):
            raise ValueError(
                f"{where}: messages are a list of turns or the JSON text of one, "
                f"got {messages!r}")
        if tools is not None and not isinstance(tools, (str, list)):
            raise ValueError(
                f"{where}: tools are a list of schemas or the JSON text of one, "
                f"got {tools!r}")
        parsed = tuple(Message.parse(message, f"{where} message {index}")
                       for index, message in enumerate(_records(messages, "messages", where)))
        if not parsed:
            raise ValueError(f"{where} holds an empty conversation, which has no tokens to train on")
        schemas = () if tools is None else tuple(_records(tools, "tools", where))
        return cls(parsed, schemas)

    def rows(self) -> list[Mapping[str, object]]:
        return [message.as_template() for message in self.messages]

    def text_rows(self, where: str) -> list[Mapping[str, object]]:
        """Return the messages as text-tokenizer input, with each message's
        text parts joined in order.

        The stored messages and `rows` keep their structured content. A part
        that is not text raises `ValueError`, because media needs a processor
        to turn its payload into model inputs. A text tokenizer cannot do
        that, even if its template emits a marker for the media.
        """
        rows = []
        for index, (message, row) in enumerate(zip(self.messages, self.rows(), strict=True)):
            if not isinstance(message.content, tuple):
                rows.append(row)
                continue
            texts: list[str] = []
            for part in message.content:
                at = f"{where} message {index}"
                if part.needs_processor:
                    raise ValueError(
                        f"{at}: content part {part.type!r} requires a processor; "
                        "text tokenizers accept only text parts")
                texts.append(_typed(part.fields.get("text"), str, "a text part's text", at))
            rows.append({**row, "content": "".join(texts)})
        return rows


def _token_ids(tokenizer: PreTrainedTokenizerBase, rows, tools: Sequence[Mapping[str, object]],
               generation_prompt: bool, where: str, thinking: bool | None = None) -> list[int]:
    """Renders `rows`, the messages' template dicts, to token ids.

    `thinking` sets a reasoning template's `enable_thinking` variable
    (Qwen3's switch); None leaves the template's default, and templates
    without the variable ignore it.

    A template that refuses the messages, or reads a key they lack, fails
    here with `where` and the template's own message.

    `rows` carries no annotation. Transformers declares the conversation as
    string-valued dicts while its contract reads lists under `tool_calls` and
    `content`, so the honest type has no spelling the checker accepts.
    """
    rendered = _rendered(tokenizer, rows, tools, generation_prompt=generation_prompt, where=where,
                         thinking=thinking, tokenize=True)
    if not isinstance(rendered, list):
        raise ValueError(
            f"tokenizer {where!r} answered the chat template with "
            f"{type(rendered).__name__}, not token ids")
    ids: list[int] = []
    for token in rendered:
        if not isinstance(token, int):
            raise ValueError(
                f"tokenizer {where!r} answered the chat template with a "
                f"non-id {token!r}")
        ids.append(token)
    return ids


THINKING = "enable_thinking"
"""The column a row of conversations states its reasoning template's thinking in (`RenderChat`), named as
the templates name it."""

DEW_CONTROLS = frozenset({THINKING})
"""The template call's controls Dew owns beside the renderer's own (`renderer_controls`): thinking, which
`_rendered` switches."""


def renderer_controls(renderer: inspect.Signature) -> frozenset[str]:
    """The keywords the template call whose signature is `renderer` owns, which a template's variables
    (`options`) never set: its own named parameters, as the bound renderer declares them, and Dew's
    (`DEW_CONTROLS`)."""
    named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return frozenset(name for name, parameter in renderer.parameters.items()
                     if parameter.kind in named) | DEW_CONTROLS


def template_options(options: Mapping[str, JSON], *, where: str,
                     renderer: inspect.Signature | None = None) -> Mapping[str, JSON]:
    """`options` as a chat template's own variables, refused (ValueError) where one names a keyword
    the template call owns: Dew's (`DEW_CONTROLS`), checked as a run is configured, and with the
    renderer's signature (`renderer`) its own (`renderer_controls`), checked where it renders, so an
    option never overrides one silently or collides with it."""
    owned = sorted(set(options) & (DEW_CONTROLS if renderer is None else renderer_controls(renderer)))
    if owned:
        raise ValueError(f"{where}: {owned} are the chat template call's own controls, not template "
                         "variables; set them through their own fields")
    return options


def _rendered(tokenizer: PreTrainedTokenizerBase, rows, tools: Sequence[Mapping[str, object]], *,
              generation_prompt: bool, where: str, thinking: bool | None, tokenize: bool,
              chat_template: str | None = None, options: Mapping[str, JSON] | None = None
              ) -> str | list[int] | list[str] | list[list[int]] | BatchEncoding:
    """The chat template's rendering of `rows`, as token ids (`tokenize`) or as text: `chat_template`
    in place of the tokenizer's own where given, and `options` the variables the template reads beside
    the messages; `thinking` and a refusal as `_token_ids` says."""
    try:
        render = functools.partial(
            tokenizer.apply_chat_template, rows, tools=[dict(tool) for tool in tools] or None,
            tokenize=tokenize, return_dict=False, add_generation_prompt=generation_prompt,
            **({} if chat_template is None else {"chat_template": chat_template}),
            **({} if not options else template_options(
                options, where=where, renderer=inspect.signature(tokenizer.apply_chat_template))))
        return render() if thinking is None else render(enable_thinking=thinking)
    except (TemplateError, TypeError) as exc:
        raise ValueError(f"{where}: the chat template refused the conversation: {exc}") from exc


CONTENT = "\x00content\x00"
"""The stand-in for a turn's content that `framed` renders and splits the conversation at: no
template's own markup holds it, and none trims or escapes it."""


def framed(tokenizer: PreTrainedTokenizerBase, system: str, *, where: str, thinking: bool | None = None,
           chat_template: str | None = None, options: Mapping[str, JSON] | None = None) -> tuple[str, str]:
    """The text a chat template renders around one user turn's content: a system message and the
    user's turn up to its content, then the rest of the turn and the assistant's opening (the
    generation prompt), as `tokenizer`'s own template writes them, with `thinking` its
    `_token_ids`' switch, `chat_template` in place of its own and `options` the template's other
    variables (`_rendered`). A row that frames its own content between the two is the conversation the
    template renders, its markup the template's own tokens, whatever the backbone's family; the
    content is placed as written, never re-rendered, so its tokens and spans are the caller's."""
    rows = [{"role": "system", "content": system}, {"role": "user", "content": CONTENT}]
    text = _rendered(tokenizer, rows, (), generation_prompt=True, where=where, thinking=thinking,
                     tokenize=False, chat_template=chat_template, options=options)
    if not isinstance(text, str) or text.count(CONTENT) != 1:
        raise ValueError(f"{where}: the chat template does not render a user turn's content once, as written")
    before, after = text.split(CONTENT)
    return before, after


def framed_turn(tokenizer: PreTrainedTokenizerBase, system: str, content: str, *, where: str,
                thinking: bool | None = None, chat_template: str | None = None,
                options: Mapping[str, JSON] | None = None) -> tuple[str, int, int, int]:
    """One user turn's `content` rendered by `tokenizer`'s chat template as `framed` renders the turn
    around it, its own content in place, so the template's transformations of it are its own: the
    rendered text, where in it the content stands, how many of its leading characters the template
    left out, and how many it holds. The template holds the content as written or trimmed (`|trim`,
    `str.strip`), once; a template that changes it otherwise has no character map to the content's
    spans, and is refused (ValueError)."""
    rows = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    text = _rendered(tokenizer, rows, (), generation_prompt=True, where=where, thinking=thinking,
                     tokenize=False, chat_template=chat_template, options=options)
    if not isinstance(text, str):
        raise ValueError(f"{where}: the chat template renders no text")
    kept = content.strip()
    for held, dropped in ((content, 0), (kept, len(content) - len(content.lstrip()))):
        if text.count(held) == 1:
            return text, text.index(held), dropped, len(held)
    raise ValueError(f"{where}: the chat template does not hold a user turn's content once, as written or "
                     "trimmed")


def image_text(processor, *, where: str) -> str:
    """The text one image stands as in a user's turn, as `processor`'s own chat template writes an
    image part: the turn rendered with an image before its text, less the same turn without it.
    Qwen-VL's processors write `<|vision_start|><|image_pad|><|vision_end|>`, Llama 4's `<|image|>`;
    the processor expands it to the image's tokens."""
    def before(parts: list[dict[str, str]]) -> str:
        rows = [{"role": "user", "content": [*parts, {"type": "text", "text": CONTENT}]}]
        text = _rendered(processor, rows, (), generation_prompt=False, where=where, thinking=None,
                         tokenize=False)
        if not isinstance(text, str) or text.count(CONTENT) != 1:
            raise ValueError(f"{where}: the chat template does not render a user turn's text once, "
                             "as written")
        return text.split(CONTENT)[0]

    plain, seen = before([]), before([{"type": "image"}])
    if not seen.startswith(plain) or seen == plain:
        raise ValueError(f"{where}: the chat template writes no image part of its own before a turn's text")
    return seen[len(plain):]


def render_prompt(tokenizer: PreTrainedTokenizerBase, conversation: Conversation,
                  where: str, thinking: bool | None = None) -> list[int]:
    """Tokenizes a text conversation with the next assistant header.

    SFT and prompt sampling use the same message conversion and tool schemas.
    All-text parts concatenate in order; nontext parts require a processor.
    `thinking` is `_token_ids`'s.
    """
    return _token_ids(tokenizer, conversation.text_rows(where), conversation.tools,
                      generation_prompt=True, where=where, thinking=thinking)


def render_conversation(tokenizer: PreTrainedTokenizerBase, conversation: Conversation,
                        where: str, thinking: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Token ids and per-token roles for one conversation.

    Message k's span comes from prefix rendering. An assistant turn is exact:
    `messages[:k]` with the generation prompt against `messages[:k+1]`
    without it, and both must be prefixes of the whole render. The completion
    the loss counts is then the completion the model will see. A template
    that renders the turn differently once later messages follow it, or whose
    generation prompt is not the turn's header, fails here with the message
    index rather than mis-masking it.

    Every other turn spans from where the previous turn's render ended to
    where its own render stops agreeing with the whole. That is what a
    template needs when it re-segments a run of tool responses into one
    block. A turn that renders to no tokens, or rewrites an earlier turn's
    tokens, fails. What a template emits before any message, a tools block
    for one, has no message of its own and counts as the first message's
    span. A turn whose prefix the template refuses, as Qwen 3.5's and later's refuse any conversation
    that names no user query yet (a system message's), ends where the next message's markup opens: past
    its own content (where a render with that content stood in for, `CONTENT`, agrees with the whole
    again to its end), at the second of the whole's special tokens (`_Tokenized`'s anchors) before the
    next message's content (where a render with that content stood in for first differs), the first
    closing the turn; a template that writes fewer between them refuses it still. A run of consecutive
    tool messages a template orders its own way (Qwen 4's sorts them by `tool_call_id`) is one span of tool
    tokens, each of its members held to read in the render (`_tool_run_end`).

    Through a fast tokenizer's own Jinja template (`_templated`), the whole render is tokenized once
    and a prefix's render only from the last special token it shares with the whole
    (`_Tokenized.ids_of`), its ids the same as its own tokenization's, so a conversation of many
    turns costs its length, not its turns times its length; any other renderer tokenizes each
    prefix's render itself.

    `where` names the tokenizer and the row for those refusals, and `thinking`
    is `_token_ids`'s. The arrays are int32 ids and int8 roles.
    """
    rows = conversation.text_rows(where)
    tools = conversation.tools

    def text(count: int, *, prompt: bool, stood: int | None = None) -> str:
        # The first `count` messages' render, message `stood`'s content stood in for (`CONTENT`).
        messages = rows[:count] if stood is None else [
            *rows[:stood], {**rows[stood], "content": CONTENT}, *rows[stood + 1:count]]
        rendered = _rendered(tokenizer, messages, tools, generation_prompt=prompt,
                             where=where, thinking=thinking, tokenize=False)
        if not isinstance(rendered, str):
            raise ValueError(f"tokenizer {where!r} answered the chat template with "
                             f"{type(rendered).__name__}, not text")
        return rendered

    def ids_of(count: int, *, prompt: bool) -> _Ids:
        if whole is None:
            return _Ids(0, _token_ids(tokenizer, rows[:count], tools, generation_prompt=prompt, where=where,
                                      thinking=thinking))
        # The whole conversation's own render is the whole's, rendered once.
        return whole.ids_of(whole.text if count == len(rows) and not prompt else text(count, prompt=prompt))

    def turn(index: int) -> _Ids:
        # The first `index + 1` messages' render, or the whole's up to where the next message's opens.
        try:
            return ids_of(index + 1, prompt=False)
        except ValueError as refused:
            if whole is None or conversation.messages[index].role is Role.ASSISTANT or index + 1 == len(rows):
                raise
            try:
                own, following = (text(len(rows), prompt=False, stood=at) for at in (index, index + 1))
            except ValueError as stand_in:
                raise refused from stand_in
            ended = len(whole.text) - _shared_text(own[::-1], whole.text[::-1])
            between = [begin for begin, _, _ in whole.anchors
                       if ended <= begin < _shared_text(following, whole.text)]
            if len(between) < 2:
                raise
            return whole.ids_of(whole.text[:between[1]])

    def rendered(member: int) -> bool:
        # Whether the whole's render reads message `member`: it changes where a content not its own (a
        # string for a structured one too) stands in for the member's.
        marker = CONTENT if rows[member].get("content") != CONTENT else CONTENT * 2
        stood = [*rows[:member], {**rows[member], "content": marker}, *rows[member + 1:]]
        if whole is None:
            return _token_ids(tokenizer, stood, tools, generation_prompt=False, where=where,
                              thinking=thinking) != full
        return _rendered(tokenizer, stood, tools, generation_prompt=False, where=where, thinking=thinking,
                         tokenize=False) != whole.text

    whole = _Tokenized(tokenizer, text(len(rows), prompt=False)) if _templated(tokenizer) else None
    full = ids_of(len(rows), prompt=False).tail if whole is None else whole.ids
    roles = np.zeros(len(full), np.int8)
    agreed = index = 0
    messages = conversation.messages
    while index < len(messages):
        message, last = messages[index], index
        if message.role is Role.TOOL:
            while last + 1 < len(messages) and messages[last + 1].role is Role.TOOL:
                last += 1
            start, end = agreed, _tool_run_end(full, turn, rendered, index, last, agreed, where)
        elif message.role is Role.ASSISTANT:
            if index == 0:
                raise ValueError(
                    f"{where}: the first message is an assistant turn, so its "
                    "opening header cannot be separated from its completion "
                    "through the template; start the conversation with a system "
                    "or user message")
            start, end = _completion_span(full, ids_of(index, prompt=True), turn(index), agreed,
                                          index, where)
        else:
            start = agreed
            end = _turn_end(full, turn(index), agreed, message.role, index, where)
        roles[start:end] = message.role.value
        agreed, index = end, last + 1
    return np.asarray(full, np.int32), roles


@dataclasses.dataclass(frozen=True)
class _Ids:
    """A render's token ids: the whole conversation's first `shared`, then `tail`."""

    shared: int
    tail: list[int]

    def __len__(self) -> int:
        return self.shared + len(self.tail)

    def agreeing(self, full: Sequence[int]) -> int:
        """How many leading ids the render shares with the whole conversation's, `full`."""
        return self.shared + common_prefix(self.tail, full[self.shared:self.shared + len(self.tail)])

    def ids(self, full: Sequence[int]) -> list[int]:
        """The render's ids, the whole conversation's being `full`."""
        return [*full[:self.shared], *self.tail]


class _Tokenized:
    """A conversation's whole render (`text`) tokenized once (`ids`), with the special tokens in it
    that every render of its first messages shares (`anchors`: each one's characters and its index).

    A fast tokenizer splits its text at its added tokens before anything else reads it and tokenizes
    each piece between them on its own. So a render that agrees with `text` through one of those tokens
    tokenizes as `ids` up to it, then as the rest of its own text from that token on (`ids_of`), where
    the token is matched whole, unstripped and unnormalized, and no other added token holds its text:
    then no match the render's later text makes reaches back over it, and a render that is `text` up to
    one of those tokens, or whole, is `ids` up to it. A tokenizer that splits its special tokens as text
    anchors nothing, and each render is tokenized whole."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, text: str):
        self.tokenizer, self.text, self.read = tokenizer, text, {}
        encoded = _encoding(tokenizer, text, offsets=True)
        self.ids: list[int] = list(encoded["input_ids"])
        self.anchors: list[tuple[int, int, int]] = []
        if not tokenizer.split_special_tokens:
            added, seen = tokenizer.added_tokens_decoder, set(self.ids)
            contents = [token.content for token in added.values()]
            # Matched as written (unstripped, unnormalized, not held to word boundaries), in no other
            # added token's text: then the token splits every text holding it, whatever follows.
            whole = {index: token.content for index, token in added.items() if index in seen and not (
                token.lstrip or token.rstrip or token.normalized or token.single_word
                or sum(token.content in other for other in contents) > 1)}
            offsets = encoded["offset_mapping"]
            self.anchors = [(begin, end, int(position))
                            for position in np.flatnonzero(np.isin(self.ids, list(whole)))
                            for begin, end in [offsets[position]]
                            if text[begin:end] == whole[self.ids[position]]]
        self.ends = [end for _, end, _ in self.anchors]
        self.begun = {begin: position for begin, _, position in self.anchors} | {len(text): len(self.ids)}

    def ids_of(self, text: str) -> _Ids:
        """The ids `text`, another render of the conversation, tokenizes to, as the tokenizer's own
        tokenization of it gives them: this render's up to the last anchor both share whole, then
        `text`'s own from that token on."""
        agreed = len(text) if self.text.startswith(text) else _shared_text(text, self.text)
        if agreed == len(text) and agreed in self.begun:
            return _Ids(self.begun[agreed], [])
        last = bisect.bisect_right(self.ends, agreed) - 1
        if last >= 0:
            begin, _, position = self.anchors[last]
            tail = self.encoded(text[begin:])
            if tail[:1] == self.ids[position:position + 1]:
                return _Ids(position, tail)
        return _Ids(0, self.encoded(text))

    def encoded(self, text: str) -> list[int]:
        # Each text once: every assistant turn's header, its generation prompt, is one text a conversation.
        if text not in self.read:
            self.read[text] = list(_encoding(self.tokenizer, text)["input_ids"])
        return self.read[text]


def _templated(tokenizer: PreTrainedTokenizerBase) -> bool:
    """Whether `tokenizer` renders a conversation through transformers' own Jinja template and
    tokenizes that text as `_encoding` does, with each id's characters: a fast tokenizer whose class
    keeps `apply_chat_template` as transformers writes it. A renderer of its own (Mistral's common
    backend encodes a chat natively) tokenizes each render itself."""
    from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

    return (isinstance(tokenizer, PreTrainedTokenizerFast)
            and type(tokenizer).apply_chat_template is PreTrainedTokenizerBase.apply_chat_template)


def _encoding(tokenizer: PreTrainedTokenizerBase, text: str, *, offsets: bool = False) -> BatchEncoding:
    """`text` tokenized as `apply_chat_template` tokenizes its render, with each id's characters where
    `offsets`."""
    return tokenizer(text, add_special_tokens=False, padding=False, truncation=False, max_length=None,
                     return_offsets_mapping=offsets)


def _shared_text(first: str, second: str) -> int:
    """How many leading characters `first` and `second` share, by halving: slices compare in C."""
    low, high = 0, min(len(first), len(second))
    while low < high:
        middle = (low + high + 1) // 2
        if first[:middle] == second[:middle]:
            low = middle
        else:
            high = middle - 1
    return low


def _completion_span(full: Sequence[int], prefix: _Ids, following: _Ids, agreed: int, index: int,
                     where: str) -> tuple[int, int]:
    """Where assistant message `index`'s completion begins and ends in `full`.

    The generation prompt over the messages before it (`prefix`) is that turn's
    opening header, so the completion is what follows it up to the turn's own
    render (`following`). Both renders have to be prefixes of the whole
    conversation, or the span the loss counts is not the span the model will see.
    """
    if prefix.agreeing(full) != len(prefix) or len(prefix) < agreed:
        raise ValueError(
            f"tokenizer {where!r} does not render incrementally at message "
            f"{index} (assistant): the generation prompt tokenizes to "
            f"{prefix.ids(full)[-8:]}, the conversation to "
            f"{full[max(0, len(prefix) - 8):len(prefix)]}")
    if following.agreeing(full) != len(following):
        raise ValueError(
            f"tokenizer {where!r} renders message {index} (assistant) "
            "differently once later messages follow it, so its completion "
            "cannot be masked from the whole conversation")
    return len(prefix), len(following)


def _turn_end(full: Sequence[int], following: _Ids, agreed: int, role: Role,
              index: int, where: str) -> int:
    """Where message `index`'s span ends in `full`, for a turn that is not
    an assistant's.

    The span runs from where the previous turn ended to where this turn's own
    render (`following`) stops agreeing with the whole conversation. A turn that
    rewrites an earlier turn's tokens, or renders to none of its own, fails here.
    """
    end = following.agreeing(full)
    if end < agreed:
        raise ValueError(
            f"tokenizer {where!r} rewrites message {index - 1}'s tokens when "
            f"message {index} ({role.name.lower()}) follows it")
    if end == agreed:
        raise ValueError(
            f"tokenizer {where!r} renders message {index} ({role.name.lower()}) "
            "to no tokens; the template does not read this role or content")
    return end


def _tool_run_end(full: Sequence[int], turn: Callable[[int], _Ids], rendered: Callable[[int], bool],
                  first: int, last: int, agreed: int, where: str) -> int:
    """Where a run of consecutive tool messages, `first` to `last`, ends in `full` (`render_conversation`):
    each member's turn where each agrees with the whole further than the one before it; else, its template
    ordering the run its own way (Qwen 4's sorts consecutive tool responses by their `tool_call_id`, so a
    member's prefix renders the run apart from the whole), the whole run's end (`_turn_end` of its last),
    every member of it held to read in the whole's render (`rendered`), as each turn is held to render some
    tokens of its own. A lone tool message is any turn (`_turn_end`)."""
    reached = agreed
    for member in range(first, last + 1):
        if (end := turn(member).agreeing(full)) <= reached:
            break
        reached = end
    else:
        return reached
    if first == last:
        return _turn_end(full, turn(first), agreed, Role.TOOL, first, where)
    end = _turn_end(full, turn(last), agreed, Role.TOOL, last, where)
    dropped = next((member for member in range(first, last + 1) if not rendered(member)), None)
    if dropped is not None:
        raise ValueError(f"tokenizer {where!r} renders message {dropped} (tool) to no tokens; the template "
                         "does not read this role or content")
    return end


@dataclasses.dataclass(frozen=True)
class RenderChat(grain.MapTransform):
    """The conversation in `column` rendered through the chat template of the
    tokenizer `tokenizer` names: token ids under "text", each token's speaker
    under "text_roles"; a row's "enable_thinking", where it holds one, its
    reasoning template's thinking (`render_conversation`), the template's
    default where it holds none."""

    tokenizer: str
    column: str = "messages"

    @functools.cached_property
    def vocabulary(self) -> HFTokenizer:
        """The tokenizer and its template, resolved once as `Tokenize.vocabulary`."""
        return HFTokenizer(self.tokenizer)

    def dependencies(self) -> Mapping[str, object]:
        return {"tokenizer": self.vocabulary.dependencies()}

    def declared(self, facts: Mapping[str, object]) -> Mapping[str, object]:
        """Token ids under "text" and their speakers under "text_roles", each conversation's
        length, from `tokenizer`'s template, in place of its turns."""
        rendered = unshaped(removed(facts, self.column, "prompt", "tools", THINKING), "text", ROLES_KEY)
        return {**rendered, "tokenizer": self.tokenizer}

    def map(self, element: Batch) -> Batch:
        messages = element.get(self.column, element.get("prompt"))
        conversation = Conversation.parse(messages, element.get("tools"), self.tokenizer)
        thinking = None if (asked := element.get(THINKING)) is None else bool(asked)
        ids, roles = render_conversation(self.vocabulary.tokenizer, conversation, self.tokenizer, thinking)
        kept = {key: value for key, value in element.items()
                if key not in (self.column, "prompt", "tools", THINKING)}
        return {**kept, "text": ids, "text_roles": roles}


def template(tokenizer: str | SavedTokenizer, *, messages: str = "messages") -> RenderChat:
    """A record step that renders the conversation in `messages` through the
    tokenizer's chat template to token ids under "text" and each token's
    speaker under "text_roles", which an assistant-only loss reads.
    `tokenizer` is a Hub repo or directory, or a transformers tokenizer."""
    return RenderChat(tokenizer_name(tokenizer), messages)


def fit_length(length: int, *, long: Literal["truncate", "drop"] = "truncate") -> LengthPolicy:
    """A record step that keeps a rendered conversation within `length`
    tokens, cutting its end (or dropping it, counted) and its roles alike."""
    from dew.data.steps.text import LengthPolicy

    return LengthPolicy(length, long=long, aligned=(ROLES_KEY,))
